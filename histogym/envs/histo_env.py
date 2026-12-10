"""
gym-histo: OpenSlide DeepZoom Gymnasium Environment

从 legacy/gymhisto.py (gym 0.19) 迁移而来。**只改 API，不改 RL 逻辑**：
reward、动作定义、观测、边界处理全部与老代码逐行一致。
已知的逻辑疑点记在 records/2026-09-15-env-rebuild.md 的"遇到的坑"，不在这里修。

原作者: Zhi-Bo Liu
"""

import math
import os
import sys
import warnings
from collections import OrderedDict

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import openslide
from gymnasium import spaces
from openslide.deepzoom import DeepZoomGenerator
from shapely.ops import unary_union

from histogym.data.feature_store import FeatureStore
from histogym.data.windows import flatten_windows, load_windows_csv
from histogym.utils import coordination as Coor


# ---------------- 金字塔几何：只读 DeepZoom 元数据的纯函数（v0.3.0，任务书 26-D） ----------------
# _build_bundle 不再借 self 存中间量；scripts/extract_features.py 也调这几个。

def init_level(dz, tile_size):
    """z_init：第一个「tile 数 > 1 且两个方向像素都 > tile_size」的层（v0.1 起的定义）。"""
    for i, (dim, size) in enumerate(zip(dz.level_tiles, dz.level_dimensions)):
        if (dim[0] > 1 or dim[1] > 1) and (size[0] > tile_size and size[1] > tile_size):
            return i
    return None


def whole_level(dz):
    """z_whole（v0.3.0，06 §15.4 G2）：整张切片装进**一块** tile 的最深层，
    max{z : dz.level_tiles[z] == (1, 1)}（level 0 是 1×1 px，一定存在）。
    z_init 要求两个方向都 > tile_size，所以 z_whole ≤ z_init − 1；长条切片
    z_init − 1 仍是 1×2 块，z_whole = z_init − 2。"""
    z_whole = 0
    for z, (n_x, n_y) in enumerate(dz.level_tiles):
        if n_x == 1 and n_y == 1:
            z_whole = z
    return z_whole


def level_bounds(dz, tile_size, z_lo, z_init):
    """每层的分数上界 {z: (max_x, max_y)}（z_lo .. z_max），例 {9: (0.42, 0.04), ...}。
    右下 tile 不满 tile_size 时上界减去缺的比例（v0.1 起）。z < z_init 的层（start=whole
    用）只有一列 / 一行 tile 时会算出负数，夹到 0；z ≥ z_init 的层两个方向都 ≥ 2 块，
    不夹，与 v0.2.8 逐位相同。"""
    bound = {}
    for z in range(z_lo, len(dz.level_tiles)):
        max_x, max_y = dz.level_tiles[z]
        max_x -= 1
        max_y -= 1
        rd_tile = dz.get_tile(z, (max_x, max_y))  # right down tile
        if rd_tile.size[0] < tile_size:
            max_x = round(max_x - ((tile_size - rd_tile.size[0]) / tile_size), 2)
        if rd_tile.size[1] < tile_size:
            max_y = round(max_y - ((tile_size - rd_tile.size[1]) / tile_size), 2)
        if z < z_init:
            max_x, max_y = max(max_x, 0), max(max_y, 0)
        bound[z] = (max_x, max_y)
    return bound


class LazySlide:
    """OpenSlide 句柄 + DeepZoomGenerator，**按需打开**（v0.3.0，任务书 26-D）。

    元数据（level_tiles / level_dimensions / level_count）打开一次后常驻；`get_tile`
    时句柄没开就重开。句柄的打开 / 关闭由 env 的 LRU（`bundle_cache`，06 §12）管：
    同时打开的句柄最多 bundle_cache 个，淘汰时 `close()`（OpenSlide.close）。
    切片的几何（多边形、并集、bound、贴边尺寸）不随句柄淘汰，重开只花一次 OpenSlide
    打开（c16 上 ≈ 30 ms），不重建多边形（0.1–4 s）。feature 模式在贴边尺寸缓存
    命中后根本不解码 tile，句柄被淘汰也不会再打开。"""

    def __init__(self, path, tile_size, on_open=None):
        self.path = path
        self.tile_size = tile_size
        self._on_open = on_open
        self.slide = None
        self._dz = None
        self.n_opens = 0
        self._open()
        self.level_tiles = self._dz.level_tiles
        self.level_dimensions = self._dz.level_dimensions
        self.level_count = self._dz.level_count

    def _open(self):
        self.slide = openslide.OpenSlide(self.path)
        self._dz = DeepZoomGenerator(osr=self.slide, tile_size=self.tile_size,
                                     overlap=1, limit_bounds=False)
        self.n_opens += 1
        if self._on_open is not None:
            self._on_open(self)

    @property
    def is_open(self):
        return self.slide is not None

    def get_tile(self, level, address):
        if self._dz is None:
            self._open()
        elif self._on_open is not None:
            self._on_open(self)          # LRU：最近用过
        return self._dz.get_tile(level, address)

    def close(self):
        if self.slide is not None:
            self.slide.close()
        self.slide = None
        self._dz = None


class HistoEnv(gym.Env):
    """
    Description:
        Goal is to mimic how doctors see Whole Slide Images.
        Environment is a Whole Slide Image(WSI). Agent starts at the center
        of an WSI at certain level. Actions include going up, down, right
        and left, zoom in & zoom out.
    Tile Position & Image Shape
        Deepzoom tile position: (Depth, Col, Row) or (z,x,y)
        Image Shape:
                PIL: shape(H,W,C)
                Pytorch: (batch_size, channels, height, width)
                SB3: Box(0, 255, [3, height, width]), dtype=np.uint8 for RGB pixels
    Observation (v0.2.1 起, docs/04-env-diagnosis.md §4.1):
        Dict{"image": Box(0, 255, (3, obs_size, obs_size), uint8),   # obs_size 默认 = tile_size
             "pos":   Box(0., 1., (3,), float32)}   # (z_norm, x_norm, y_norm)
        obs_mode="feature"（v0.2.5, 04 §8.4）：image 换成冻结编码器的预提特征
        Dict{"feature": Box(-inf, inf, (D,), float32), "pos": 同上}，只支持 levels ≤ 7
        obs_context="afterstate"（v0.2.8, 06 §13.2，只 feature 模式）：再加
        "context": Box(-inf, inf, (6·D,), float32) = 六个非 STAY 动作
        (UP, DOWN, LEFT, RIGHT, ZOOM_IN, ZOOM_OUT) 各自落点 transition(pos, a) 的特征，
        按动作序拼接；边界 no-op 的动作落点 = 当前 tile，那一段 = feature
    Actions:
        Discrete(7): 0 up, 1 down, 2 left, 3 right, 4 zoom in, 5 zoom out, 6 stay
        zoom_children=4（v0.3.13，= action_set="quad"）：Discrete(10)，0–3 同上，
        4–7 zoom in 到左上 / 右上 / 左下 / 右下子格，8 zoom out，9 stay
    Reward (v0.2.2 起, docs/04-env-diagnosis.md §5.2):
        sparse: success_reward * 1[success] - step_penalty
        success := z == z_target and overlap_ratio >= tau   (overlap 每层都算)
        dense (v0.2.3, 04 §6): sparse + shaping_weight * (gamma_shaping*Phi(s') - Phi(s))，
        终止态 Phi(s') := 0。v0.2.6（06 §5）起 gamma_shaping 默认 1.0，
        on(s) / d_z 用 tile box 与肿瘤并集的相交 / 距离（原来用 tile 中心点）
    Starting State:
        窗口的根 tile (z_s, x0, y0)；levels=None 时 = (z_init, 0, 0)（start="legacy"，默认）
        或 (z_whole, 0, 0)（start="whole"，v0.3.0，06 §15.4 G2）：z_whole = 整张切片装进
        **一块** tile 的最深层（dz.level_tiles[z] == (1, 1)），full 从整张缩略图起步；
        L_full = z_target − z_whole + 1。levels 为数字时 start 无影响。
    Levels = 窗口 L (v0.2.7 改义, docs/06-benchmark-design.md §3.1):
        z_target = z_max − target_offset，**不随 levels 变**（target_offset 默认 0）
        z_s = z_target − levels + 1（levels=None → z_s = z_init，窗口 = 整张切片）
        窗口在第 z 层的范围 = [x0·2^k, (x0+1)·2^k − 1]²，k = z − z_s
        zoom out 的上界 = z_s，zoom in 的上界 = z_target；bound / pos 归一化 / Φ 的
        lvl 分母都按窗口。**levels=None 时一切与 v0.2.6 逐位相同**（06 §3.1）。
        reset 时窗口来自 options={"window": (z_s,x0,y0)} > eval_windows 表 >
        windows_csv 可解窗口表里均匀抽 > 整张切片。
    Episode Termination:
        terminated = success；truncated when count >= max_step
    """

    metadata = {"render_modes": ["human", "rgb_array", "save"], "render_fps": 4}

    # Define Actions:
    UP = 0
    DOWN = 1
    LEFT = 2
    RIGHT = 3
    ZOOM_IN = 4
    ZOOM_OUT = 5
    STAY = 6

    # 势函数 shaping 的折扣，v0.2.6 起是 __init__ 参数 gamma_shaping，默认 1.0
    # （06 §5 / 04 §12.2 第 1 条）：gamma_s < 1 时「原地不动」的 shaping
    # w(1−gamma_s)|Phi| >= c，净收益 >= 0，dense 会学成停在浅层。代价是不再严格
    # 满足 Ng 1999「与 agent 的 gamma 相同」的前提（有限步 episodic 任务的常见做法）。
    DEFAULT_GAMMA_SHAPING = 1.0

    # 06 §4：目标层固定后只有一个 tau（v0.2.4 的 tau_by_levels 作废）
    DEFAULT_TAU = 0.25
    # v0.2.8：tau_by_class 的类别。v0.3.10（任务书 36-C）起**只是文档性的默认示例**
    # （Camelyon+ 里有病灶的三类），不再用于校验：tau_by_class 接受任意字符串类名
    # （PANDA 用 lo / mid / hi），slide 的标签不在其中时仍退回单值 tau 并 warn 一次
    TAU_CLASSES = ("macro", "micro", "itc")
    # afterstate 的动作序（context 的六段）
    CONTEXT_ACTIONS = (0, 1, 2, 3, 4, 5)   # UP, DOWN, LEFT, RIGHT, ZOOM_IN, ZOOM_OUT

    # 04 §8.3：缓存默认位置（v0.2.7 起 feature 模式不再限制 levels，
    # 缓存覆盖 z_init..z_target，窗口的层都在里面）
    DEFAULT_FEATURE_ROOT = "~/data/features/historl"

    # v0.3.0（06 §12）：同时打开的 OpenSlide 句柄上限（LRU）
    DEFAULT_BUNDLE_CACHE = 16
    # v0.3.0：每张切片记忆 check_overlap 结果的位置数上限（_compute_reward）
    OVERLAP_MEMO = 200_000

    def __init__(self, img_path=None, xml_path=None, tile_size=128, result_path=None,
                 render_mode=None, max_step=50, verbose=0, slides=None,
                 success_reward=10.0, step_penalty=0.05, tau=None,
                 reward_mode="dense", shaping_weight=5.0, shaping_dist_cap=16,
                 gamma_shaping=None,
                 levels=None, target_offset=0, obs_size=None,
                 obs_mode="pixel", feature_root=None, encoder="resnet50",
                 windows_csv=None, eval_windows=None,
                 obs_context=None, tau_by_class=None, labels=None, start="legacy",
                 bundle_cache=None, feature_zero=False, shaping_noise_sigma=None,
                 random_start=False, action_set="seven", terminate_on="touch",
                 window_sampler=None, max_step_by_levels=None,
                 feature_store_mode="ram", zoom_children=1,
                 obs_cls=False, cls_root="results/classifiers", **kwargs):
        super().__init__()

        if "tau_by_levels" in kwargs:
            raise ValueError("tau_by_levels 已随 v0.2.7 的窗口定义作废（06 §4）："
                             "目标层固定，tau 是单值，请从 config 里删掉这个键")
        if kwargs:
            raise TypeError(f"unexpected kwargs: {sorted(kwargs)}")

        # v0.3.0（06 §15.4 G2）：levels=None 时窗口根取哪一层；legacy 守四份黄金
        if start not in ("legacy", "whole"):
            raise ValueError(f"start must be 'legacy' or 'whole', got {start!r}")
        self.start = start

        # ---- v0.3.5（任务书 32）：消融用的参数，全部默认旧行为，四份黄金不动 ----
        # feature_zero：feature 模式下把 feature / context 置零，只剩 pos（位置泄漏防线，32-D）
        self.feature_zero = bool(feature_zero)
        if self.feature_zero and obs_mode != "feature":
            raise ValueError("feature_zero 只支持 obs_mode='feature'")
        # random_start（06 §15.3 F6，32-G）：full 窗口下 reset 时在 z_init 层的前景 tile 里
        # 均匀抽一块起步（窗口、bound、pos 归一化、Φ 都不变，只换起点）
        self.random_start = bool(random_start)
        if self.random_start and levels is not None:
            raise ValueError("random_start 只用于 levels=None（full）")
        # action_set（06 §15.3 F12，32-H）：seven = Discrete(7)（默认）；quad = Discrete(10)，
        # 四象限 zoom-in 落到指定子格的整数位置，zoom-out 回父格整数位置
        # zoom_children（v0.3.13，任务书 40-C）：放大动作拆成几个子格。1 = 一个 ZOOM_IN（默认，
        # 与 v0.3.12 逐位相同）；4 = 四个 ZOOM_IN_{TL,TR,BL,BR}，动作表
        # [up, down, left, right, zoom_in_TL, zoom_in_TR, zoom_in_BL, zoom_in_BR, zoom_out, stay]，
        # afterstate = 当前 tile + 九个落点 = (10, D)。这正是 32-H 的 action_set="quad"，
        # zoom_children=4 只是它的别名（同一份运动学，不另写一套）
        if zoom_children not in (1, 4):
            raise ValueError(f"zoom_children must be 1 or 4, got {zoom_children!r}")
        if zoom_children == 4:
            action_set = "quad"
        if action_set not in ("seven", "quad"):
            raise ValueError(f"action_set must be 'seven' or 'quad', got {action_set!r}")
        self.zoom_children = 4 if action_set == "quad" else 1
        self.action_set = action_set
        if action_set == "quad":
            # 动作号：0–3 同 seven；4–7 = ZOOM_IN_TL / TR / BL / BR；8 = ZOOM_OUT；9 = STAY
            self.ZOOM_INS = (4, 5, 6, 7)
            self.ZOOM_IN = 4            # 「放大到左上子格」，给只认 ZOOM_IN 的旧代码
            self.ZOOM_OUT = 8
            self.STAY = 9
            self.CONTEXT_ACTIONS = tuple(range(9))   # afterstate：九个非 STAY 动作的落点
        # terminate_on（06 §15.3 F13，32-I）：touch = 踩到成功态即成功（默认）；declare = 在
        # z_target 执行 STAY 才算声明，声明处 overlap ≥ τ 成功终止，否则失败终止
        if terminate_on not in ("touch", "declare"):
            raise ValueError(f"terminate_on must be 'touch' or 'declare', got {terminate_on!r}")
        self.terminate_on = terminate_on
        self.declared = False
        self.touched = False
        # window_sampler（06 §15.3 F14，32-E2）：histogym.curriculum.WindowSampler；给了就在
        # 训练 reset 时由它定 (slide, levels, window)，episode 结束回报成败。levels 因此逐
        # episode 变，max_step 按 max_step_by_levels[L] 取（没给就用 max_step）
        self.window_sampler = window_sampler
        self.max_step_by_levels = dict(max_step_by_levels or {})
        self._sampled_key = None

        if obs_mode not in ("pixel", "feature"):
            raise ValueError(f"obs_mode must be 'pixel' or 'feature', got {obs_mode!r}")
        self.obs_mode = obs_mode
        # v0.2.8（06 §13.2）：动作后态观测，只 feature 模式（pixel 要多解 6 张 tile，太贵）
        if obs_context not in (None, "afterstate"):
            raise ValueError(f"obs_context must be None or 'afterstate', got {obs_context!r}")
        if obs_context == "afterstate" and obs_mode != "feature":
            raise ValueError("obs_context='afterstate' 只支持 obs_mode='feature'"
                             "（pixel 模式的 afterstate 不做，06 §13.2）")
        self.obs_context = obs_context
        # v0.3.16（任务书 43-A）：obs_cls = 观测加 "cls"（1 + 落点数,）= 当前 tile 与 afterstate
        # 各落点的分类器 P(下面有肿瘤)（sigmoid(线性打分)；深度 d = z_target − z 取 DepthScorers，
        # 与 classifier-descent 同一套模型）。只用 agent 已收到特征的那些 tile；背景 tile 与撞墙落点 = 0
        self.obs_cls = bool(obs_cls)
        self._cls_scorers = None
        if self.obs_cls:
            if obs_context != "afterstate":
                raise ValueError("obs_cls 需要 obs_context='afterstate'")
            from histogym.policies.classifiers import DepthScorers
            self._cls_scorers = DepthScorers(cls_root, encoder)
        self.encoder = encoder
        self.feature_root = (self.DEFAULT_FEATURE_ROOT if feature_root is None
                             else feature_root)
        # v0.2.7：缓存目录带 tile / offset 后缀（feature_store.cache_dir_name）
        # v0.3.8（任务书 34-B）：feature_store_mode = ram（默认，旧行为）| mmap
        self.feature_store = (FeatureStore(self.feature_root, encoder,
                                           int(tile_size), int(target_offset),
                                           mode=feature_store_mode)
                              if obs_mode == "feature" else None)

        # 窗口 L（06 §3.1）：None = 整张切片；L = 窗口跨的层数，z_s = z_target − L + 1
        if levels is not None:
            levels = int(levels)
            if levels < 2:
                raise ValueError(f"levels must be None or >= 2, got {levels}")
        self.levels = levels
        # 可解窗口表（训练 reset 随机抽）与固定评估窗口表（按表轮询）
        self.windows = load_windows_csv(windows_csv) if windows_csv else {}
        self.windows_csv = windows_csv
        self.eval_windows_csv = eval_windows
        self.eval_windows = None    # _use_slide(0) 之后按 self.slides 过滤（见下）
        self._eval_idx = 0
        self._warned_no_window = set()
        # 目标层偏移（06 §1）：z_target 最深不超过 z_max − target_offset。
        # 0 = v0.2.5 行为（z_target 最深 = z_max）；v0.3 用 1（≈ 20×）
        target_offset = int(target_offset)
        if target_offset < 0:
            raise ValueError(f"target_offset must be >= 0, got {target_offset}")
        self.target_offset = target_offset
        tau = self.DEFAULT_TAU if tau is None else tau
        # v0.2.8（06 §4、§13.4 D2）：τ 按 slide 的病灶类别取值；没给就用单值 tau（黄金走这条）
        if tau_by_class is not None:
            tau_by_class = {str(k): float(v) for k, v in dict(tau_by_class).items()}
        self.tau_by_class = tau_by_class
        self.labels = dict(labels or {})
        self._tau_default = float(tau)
        self._warned_no_label = set()

        # 1.Init Args
        self.tile_size = tile_size
        self.result_path = result_path
        self.render_mode = render_mode
        self.verbose = verbose
        self.plt_size = 10

        # 两种入口（v0.3.0 整理，任务书 26-D）：slides=[(img_path, xml_path), ...]，或只给
        # img_path / xml_path（= 单 slide）；给了 slides 就忽略 img_path / xml_path，
        # 内部一律走 self.slides。每张 slide 的几何（标注 / bound / 贴边尺寸 ...）打包成
        # 一个 bundle，第一次被 reset() 抽到时才建，之后常驻 self._bundles（key 是
        # img_path）；bundle 里的 OpenSlide 句柄按需打开，同时打开的最多 bundle_cache 个
        # （LRU，06 §12），淘汰时 close()。
        if slides is None:
            if img_path is None or xml_path is None:
                raise ValueError("give slides=[(img, xml), ...] or img_path + xml_path")
            slides = [(img_path, xml_path)]
        self.slides = list(slides)
        self._bundles = {}
        self.bundle_cache = int(self.DEFAULT_BUNDLE_CACHE if bundle_cache is None
                                else bundle_cache)
        if self.bundle_cache < 1:
            raise ValueError(f"bundle_cache must be >= 1, got {bundle_cache}")
        self._open_slides = OrderedDict()   # img_path -> LazySlide，打开着的句柄（LRU 序）

        # 观测边长（06 §1）：None = tile_size（v0.2.5 行为）；256 tile 缩到 128 喂 CNN 时给 128
        self.obs_size = int(self.tile_size if obs_size is None else obs_size)
        self.OBS_W, self.OBS_H = self.obs_size, self.obs_size

        # 2.Define action and observation space
        self.n_actions = 10 if self.action_set == "quad" else 7
        self.action_space = spaces.Discrete(self.n_actions)
        self.observation_space = None  # _use_slide(0) 之后按 obs_mode 定（feature 维度读缓存）
        self.state = None
        self.count = 0  # count step within episode
        self.max_step = max_step
        # 成功终止 + 稀疏奖励（04 §5.1–5.3）；tau / max_step / step_penalty 的取值依据
        # 见 docs/decisions.md v0.2.2（tau 按 levels 查表见 v0.2.4）
        self.success_reward = success_reward
        self.step_penalty = step_penalty
        self.tau = float(tau)
        self.success = False
        # 势函数 shaping（04 §6）；取值依据见 docs/decisions.md v0.2.3
        # v0.3.5（32-B）：random = 随机奖励对照，shaping 项换成 N(0, shaping_noise_sigma)，
        # 成功奖励与步长惩罚保留（06 §3.2 位置泄漏防线）
        if reward_mode not in ("sparse", "dense", "random"):
            raise ValueError("reward_mode must be 'sparse', 'dense' or 'random', "
                             f"got {reward_mode!r}")
        if reward_mode == "random" and shaping_noise_sigma is None:
            raise ValueError("reward_mode='random' 需要 shaping_noise_sigma")
        self.shaping_noise_sigma = (None if shaping_noise_sigma is None
                                    else float(shaping_noise_sigma))
        self.reward_mode = reward_mode
        self.shaping_weight = shaping_weight
        self.shaping_dist_cap = shaping_dist_cap
        self.gamma_shaping = float(self.DEFAULT_GAMMA_SHAPING if gamma_shaping is None
                                   else gamma_shaping)
        self._phi = 0.0
        self.shaping = 0.0

        self._use_slide(0)  # 建好第一张 slide 的 bundle，构造完就能直接用

        # 固定评估窗口表：只留**这个 env 自己的 slide** 那些行（06 §3.2；
        # 同一张表同时给 train / val env 用，各自只取自己那份）
        if eval_windows:
            mine = {os.path.splitext(os.path.basename(p))[0] for p, _ in self.slides}
            table = load_windows_csv(eval_windows)
            self.eval_windows = [(n, w) for n, w in flatten_windows(table, levels)
                                 if n in mine]
            if not self.eval_windows:
                warnings.warn(f"{eval_windows}: 没有 levels={levels} 且属于本 env 的窗口，"
                              f"reset 退回随机 / 整张")

        pos_space = spaces.Box(low=0.0, high=1.0, shape=(3,), dtype=np.float32)
        if self.obs_mode == "pixel":
            self.observation_space = spaces.Dict({
                "image": spaces.Box(low=0, high=255, shape=(3, self.OBS_H, self.OBS_W),
                                    dtype=np.uint8),
                "pos": pos_space,
            })
        else:
            dim = self.feature_store.feature_dim(self._slide_name())
            obs_spaces = {
                "feature": spaces.Box(low=-np.inf, high=np.inf, shape=(dim,),
                                      dtype=np.float32),
                "pos": pos_space,
            }
            if self.obs_context == "afterstate":
                obs_spaces["context"] = spaces.Box(
                    low=-np.inf, high=np.inf, shape=(len(self.CONTEXT_ACTIONS) * dim,),
                    dtype=np.float32)
            if self.obs_cls:
                obs_spaces["cls"] = spaces.Box(
                    low=0.0, high=1.0, shape=(1 + len(self.CONTEXT_ACTIONS),),
                    dtype=np.float32)
            self.observation_space = spaces.Dict(obs_spaces)

        try:
            if self.result_path is not None and not os.path.exists(self.result_path):
                os.makedirs(self.result_path)
        except OSError as e:
            print(e)
            sys.exit(1)

        if self.verbose:
            print("\n%s\nimage path: %s\nxml path: %s\nimage save path: %s"
                  "\nObservation size: (%s, %s)\nInitial DeepZoom Level: %s"
                  "\nInitial State Size: (%s, %s)\nMin Level: %s\nInit Position: %s\n%s\n"
                  % ("#" * 70, self.img_path, self.xml_path, self.result_path,
                     self.OBS_W, self.OBS_H, self.dz_level, self.STATE_W,
                     self.STATE_H, self.STATE_D, self.agent_pos, "#" * 70))

    def reset(self, *, seed=None, options=None):
        """
        Gymnasium API: returns (observation, info).

        窗口（06 §3.2）优先级：
          1. options={"window": (z_s, x0, y0)}（同时可给 "slide": 名字）
          2. eval_windows 表：按表轮询（slide 和窗口都由表定，评估用）
          3. windows_csv 的可解窗口表：先均匀抽 slide，再在它的可解窗口里均匀抽
          4. 都没有：整张切片（窗口 = (z_s, 0, 0)）
        """
        super().reset(seed=seed)
        options = options or {}
        window = options.get("window")
        slide_name = options.get("slide")

        if window is not None or slide_name is not None:
            idx = self._slide_index(slide_name) if slide_name else self._slide_idx
            self._use_slide(idx)
            if window is not None:
                self._set_window(tuple(window))
        elif self.eval_windows:
            name, w = self.eval_windows[self._eval_idx % len(self.eval_windows)]
            self._eval_idx += 1
            self._use_slide(self._slide_index(name))
            self._set_window(w)
        elif self.window_sampler is not None:
            # v0.3.5（32-E2，SFL）：采样器定 (slide, levels, window)；levels 逐 episode 变
            name, lv, w = self.window_sampler.sample(self.np_random)
            self._sampled_key = (name, lv, tuple(w))
            self.levels = lv
            if lv in self.max_step_by_levels:
                self.max_step = int(self.max_step_by_levels[lv])
            self._use_slide(self._slide_index(name))
            self._set_window(w)
        else:
            idx = int(self.np_random.integers(len(self.slides)))
            self._use_slide(idx)
            self._set_window(self._sample_window())

        if self.random_start:
            self._place_random_start()
        self.declared = False
        self.touched = False

        self._context_tiles = ()
        self.state = self._get_state()
        self.count = 0
        # 06 §9：episode 里访问过的不同 tile (z, floor(x), floor(y)) 数
        self._visited = {self._tile_id()}
        # v0.3.2（任务书 29 §5 F1，06 §15.3 F1）：tiles_observed = 脚踩 ∪ afterstate 六个落点
        self._observed = set(self._visited)
        self._observed.update(self._context_tiles)
        info = {"pos": tuple(self.agent_pos), "overlap": 0.0, "slide": self._slide_name(),
                "z_target": self.z_target, "levels": self.levels, "window": self.window,
                "tiles_viewed": len(self._visited), "tau": self.tau}
        info.update(self._tile_counts())
        return self.state, info

    def _tile_counts(self):
        """v0.3.2（06 §15.3 F1）：`tiles_stepped` = 脚踩过的不同 (z, x, y)（= 旧 tiles_viewed，
        后者保留为别名一版）；`tiles_observed` = 脚踩 ∪ afterstate 六个落点（obs_context=
        afterstate 时；否则两者相等），去重。"""
        return {"tiles_stepped": len(self._visited), "tiles_observed": len(self._observed)}

    def observe_tiles(self, tiles):
        """v0.3.2：把 env 之外「看过」的 tile 计入 tiles_observed（参照策略打分过的格、
        31 的绝对跳转途经格）。tiles = [(z, x, y), ...]，x / y 取 floor。"""
        for z, x, y in tiles:
            self._observed.add((int(z), int(math.floor(x)), int(math.floor(y))))
        return len(self._observed)

    def _slide_index(self, name):
        for i, (img, _) in enumerate(self.slides):
            if os.path.splitext(os.path.basename(img))[0] == name:
                return i
        raise KeyError(f"slide {name!r} not in this env's slides")

    def _sample_window(self):
        """训练 reset：可解窗口表里均匀抽；表里没有该 slide（或 levels=None）→ 整张。"""
        if self.levels is None:
            return self._default_window()
        ws = self.windows.get(self._slide_name(), {}).get(self.levels)
        if not ws:
            if self.windows_csv and self._slide_name() not in self._warned_no_window:
                self._warned_no_window.add(self._slide_name())
                warnings.warn(f"{self._slide_name()}: {self.windows_csv} 里没有 levels="
                              f"{self.levels} 的可解窗口，退回整张切片的根 tile")
            return self._default_window()
        return ws[int(self.np_random.integers(len(ws)))]

    def step(self, action):
        self.count += 1

        # v0.2.6（任务书 20-B）：运动学全部在 transition 里，step 只负责状态与奖励
        agent_pos = self.transition(list(self.agent_pos), action)
        self.agent_pos = agent_pos
        self._context_tiles = ()
        self.state = self._get_state()
        self._visited.add(self._tile_id())
        self._observed.add(self._tile_id())
        self._observed.update(self._context_tiles)

        if self.terminate_on == "declare":
            reward, terminated = self._compute_reward_declare(agent_pos, action)
        else:
            reward = self._compute_reward(agent_pos)
            terminated = self.success
        phi_next = self._phi
        truncated = self.count >= self.max_step

        info = {
            "pos": (self.agent_pos[0], self.agent_pos[1], self.agent_pos[2]),
            "overlap": self.overlap_ratio,
            "slide": self._slide_name(),
            # sb3 EvalCallback 看到这个 key 会记 eval/success_rate
            "is_success": self.success,
            # 本步 shaping 项（sparse 模式下照算但不加进 reward）与 Phi(s')
            "shaping": self.shaping,
            "phi": phi_next,
            # 06 §9：RL 的核心卖点，访问过的不同 tile 数；window 供 Monitor 记账
            "tiles_viewed": len(self._visited),
            "window": self.window,
            # v0.2.8：当前 slide 的成功阈值（tau_by_class 时随 slide 变）
            "tau": self.tau,
        }
        info.update(self._tile_counts())
        if self.terminate_on == "declare":
            info["declared"] = self.declared
            info["touched"] = self.touched
        if self._sampled_key is not None and (terminated or truncated):
            self.window_sampler.update(self._sampled_key, self.success)
            self._sampled_key = None

        if self.render_mode == "human":
            self.render()

        return self.state, reward, terminated, truncated, info

    def _tile_id(self):
        """当前观测到的 tile 的整数地址 (z, floor(x), floor(y))，tiles_viewed 按它去重。"""
        z, x, y = self.agent_pos
        return (int(z), int(math.floor(x)), int(math.floor(y)))

    def transition(self, pos, action):
        """纯运动学：(pos, action) -> new_pos，不碰 self.agent_pos、不算奖励、不取观测
        （v0.2.6，任务书 20-B；06 §1）。BFS 作弊策略和窗口测量都只用它。

        逻辑与 v0.2.5 的 step() 逐字相同：_move / _zoom 之后把 x、y round 到 2 位。
        贴边时 _move 仍会调 dz.get_tile（判断边角 tile 是否非矩形），这一条没改。
        """
        pos = list(pos)
        if self.action_set == "quad":
            return self._transition_quad(pos, action)
        if action in (self.UP, self.DOWN, self.LEFT, self.RIGHT):
            pos = self._move(pos, action)
        if action in (self.ZOOM_IN, self.ZOOM_OUT):
            pos = self._zoom(pos, action)
        if action == self.STAY:
            pos = pos
        pos[2] = round(pos[2], 2)
        pos[1] = round(pos[1], 2)
        return pos

    def _transition_quad(self, pos, action):
        """action_set="quad"（v0.3.5，06 §15.3 F12）的运动学。平移同 seven（_move）。
        ZOOM_IN_{TL,TR,BL,BR}（4–7）：(z, x, y) -> (z+1, 2·floor(x)+dx, 2·floor(y)+dy)，
        (dx, dy) = (0,0) / (1,0) / (0,1) / (1,1)——落到指定子格的**整数**位置，不再是半格；
        ZOOM_OUT（8）：(z, x, y) -> (z−1, floor(x)//2, floor(y)//2)，回父格整数位置。
        两者都按窗口在新层的范围夹（上界用分数 bound，同 seven 的 _zoom）。"""
        if action in (self.UP, self.DOWN, self.LEFT, self.RIGHT):
            pos = self._move(pos, action)
        elif action in self.ZOOM_INS:
            if pos[0] < self.z_target:
                k = action - self.ZOOM_INS[0]
                pos = self._clamp_window([pos[0] + 1,
                                          2 * math.floor(pos[1]) + (k % 2),
                                          2 * math.floor(pos[2]) + (k // 2)])
        elif action == self.ZOOM_OUT:
            if pos[0] > self.window[0]:
                pos = self._clamp_window([pos[0] - 1, math.floor(pos[1]) // 2,
                                          math.floor(pos[2]) // 2])
        pos[2] = round(pos[2], 2)
        pos[1] = round(pos[1], 2)
        return pos

    def _clamp_window(self, pos):
        x_lo, x_hi, y_lo, y_hi = self._window_range(pos[0], frac=True)
        pos[1] = min(max(pos[1], x_lo), x_hi)
        pos[2] = min(max(pos[2], y_lo), y_hi)
        return pos

    def _move(self, agent_pos, action):
        """UP / DOWN / LEFT / RIGHT：原地挪一格，处理边界和非矩形边角 tile。
        transition() 的内部实现；bound 取自传进来的 agent_pos，不读 self.agent_pos。"""
        tile_size = self.tile_size
        x_lo, y_lo = self._get_min_bound(agent_pos)   # v0.2.7：窗口左 / 上界（整张时 0, 0）
        if action == self.UP:
            # Almost Reach the Boundary
            if agent_pos[2] - 1 < y_lo:
                agent_pos[2] = y_lo
            else:
                agent_pos[2] -= 1
                agent_pos[2] = round(agent_pos[2], 2)
        if action == self.DOWN:
            # Almost Reach bound and tile is not rectangle:
            if agent_pos[2] + 1 >= self._get_bound(agent_pos)[2]:
                agent_pos[2] = self._get_bound(agent_pos)[2]
                h = self._edge_tile_size(agent_pos, 1)
                if h < tile_size:
                    agent_pos[2] = self._edge_pull(agent_pos[2], h)
            elif agent_pos[2] + 2 > self._get_bound(agent_pos)[2]:
                agent_pos[2] += 1
                h = self._edge_tile_size(agent_pos, 1)
                if h < tile_size:
                    agent_pos[2] = self._edge_pull(agent_pos[2], h)
            else:
                agent_pos[2] += 1
                agent_pos[2] = round(agent_pos[2], 2)
        if action == self.LEFT:
            # Almost Reach the Boundary
            if agent_pos[1] - 1 < x_lo:
                agent_pos[1] = x_lo
            else:
                agent_pos[1] -= 1
                agent_pos[1] = round(agent_pos[1], 2)
        if action == self.RIGHT:
            # Almost Reach bound and tile is not rectangle:
            if agent_pos[1] + 1 >= self._get_bound(agent_pos)[1]:
                agent_pos[1] = self._get_bound(agent_pos)[1]
                w = self._edge_tile_size(agent_pos, 0)
                if w < tile_size:
                    agent_pos[1] = self._edge_pull(agent_pos[1], w)
            elif agent_pos[1] + 2 > self._get_bound(agent_pos)[1]:
                agent_pos[1] += 1
                w = self._edge_tile_size(agent_pos, 0)
                if w < tile_size:
                    agent_pos[1] = self._edge_pull(agent_pos[1], w)
            else:
                agent_pos[1] += 1
                agent_pos[1] = round(agent_pos[1], 2)
        return agent_pos

    def _edge_pull(self, t, size):
        """贴边且最后一块 tile 不满时往回拉，使 tile 右 / 下沿对齐切片边（v0.1 起）：
        round(t − (T − size) / T, 2)。v0.3.0：结果夹到 ≥ 0 —— 只在「该方向只有一块
        tile」的层（z < z_init，start=whole 才走得到）会算出负数（例 1×2 块的层右移到
        x = −0.25，下一步贴边解码 get_tile 地址非法）；z ≥ z_init 的层该方向 ≥ 2 块，
        结果 ≥ n − 2 ≥ 0，max 不起作用，与 v0.2.8 逐位相同。"""
        return max(round(t - ((self.tile_size - size) / self.tile_size), 2), 0)

    def _edge_tile_size(self, pos, axis):
        """pos 处 tile 在 axis（0 = 宽, 1 = 高）上的实际像素数，_move 判断边角是否非矩形用。

        v0.2.7：位置 t ≤ n − 2（n = 该层该方向的 tile 数）时，DeepZoom 的 tile 一定
        铺满 `tile_size`（层宽 > T·(n−1)，所以 min(T, z_lim − T·t) = T），直接返回
        tile_size，不解码。只有最后一格那一带（t > n − 2）才 `get_tile` —— 与 v0.2.6
        的返回值逐位相同，但窗口内部边界不再每步解一张 tile（BFS 会慢几十倍）。

        v0.3.0（任务书 26-D，06 §14.4 D10）：解码结果按 (z, axis, t) 缓存进 bundle
        （t = pos[1 + axis]）。DeepZoom 的 tile 尺寸在 axis 方向只取决于该方向的地址 t
        （`min(T, z_lim − T·t)` 加两侧 overlap），与另一方向无关；贴边那一带 t 只有几个
        取值，所以每张切片每层每方向最多解几次，之后 L=None 的贴边也不再解码。"""
        z = int(pos[0])
        n = self.dz.level_tiles[z][axis]
        t = pos[1 + axis]
        if t <= n - 2:
            return self.tile_size
        cache = self._edge_cache
        key = (z, axis, t)
        size = cache.get(key)
        if size is None:
            size = self.dz.get_tile(z, (pos[1], pos[2])).size[axis]
            cache[key] = size
        return size

    def _zoom(self, agent_pos, action):
        """ZOOM_IN / ZOOM_OUT：换 dz level，坐标换算成 fractional 位置。"""
        n = 1
        if action == self.ZOOM_IN:
            # NOTE: output is fractional. eg [11,2,3] -> [12, 4.5, 6.5]
            if agent_pos[0] < self._get_bound(agent_pos)[0]:
                pos_in = self._get_pos_in(agent_pos, n)
                x_lo, x_hi, y_lo, y_hi = self._window_range(pos_in[0], frac=True)
                if pos_in[1] > x_hi:
                    pos_in[1] = x_hi
                if pos_in[2] > y_hi:
                    pos_in[2] = y_hi
                if pos_in[1] < x_lo:
                    pos_in[1] = x_lo
                if pos_in[2] < y_lo:
                    pos_in[2] = y_lo
                agent_pos = pos_in

        if action == self.ZOOM_OUT:
            # NOTE: output is fractional. eg [11,2,3] -> [10, x.5, y.5]
            # v0.2.7：zoom out 的上界是窗口根所在层 z_s（levels=None 时 = z_init）
            init_z = self.window[0]
            if agent_pos[0] > init_z:
                pos_out = self._get_pos_out(agent_pos, n)
                x_lo, x_hi, y_lo, y_hi = self._window_range(pos_out[0], frac=True)
                if pos_out[1] < x_lo:
                    pos_out[1] = x_lo
                if pos_out[2] < y_lo:
                    pos_out[2] = y_lo
                if pos_out[1] > x_hi:
                    pos_out[1] = x_hi
                if pos_out[2] > y_hi:
                    pos_out[2] = y_hi
                agent_pos = pos_out
        return agent_pos

    def _compute_reward(self, agent_pos):
        """04 §5.1–5.2：overlap 每层都算（terminated 判定和 v0.2.3 shaping 要用）；
        success = (z == z_target) and (overlap_ratio >= tau)；
        reward = success_reward * success - step_penalty。"""
        self._overlap_at(agent_pos)
        z = agent_pos[0]
        self.success = bool(z == self.z_target and self.overlap_ratio >= self.tau)
        r = self.success_reward * float(self.success) - self.step_penalty

        # 04 §6.1：shaping = w * (gamma * Phi(s') - Phi(s))，终止态 Phi(s') = 0。
        # sparse 模式也算（写进 info），但不加进 r：sparse 路径的 r 与 v0.2.2 逐位相同。
        phi_prev = self._phi
        phi_next = 0.0 if self.success else self._potential(agent_pos)
        self.shaping = self.shaping_weight * (self.gamma_shaping * phi_next - phi_prev)
        self._phi = phi_next
        if self.reward_mode == "dense":
            r += self.shaping
        elif self.reward_mode == "random":
            r += self._reward_noise()
        return r

    def _reward_noise(self):
        """reward_mode="random"（v0.3.5，32-B）：代替 shaping 项的 N(0, σ) 噪声。
        info["shaping"] 仍是真实 shaping（不进 reward），便于对照。"""
        return float(self.np_random.normal(0.0, self.shaping_noise_sigma))

    def _compute_reward_declare(self, agent_pos, action):
        """terminate_on="declare"（v0.3.5，06 §15.3 F13）-> (reward, terminated)。
        在 z == z_target 执行 STAY = 声明：声明处 overlap ≥ τ → 成功终止（+R_succ）；否则失败
        终止（−R_succ/2，该步不给 shaping——终止态 Φ := 0 会让「乱声明」白拿 w·|Φ(s)|）。
        踩到成功态但不声明不算成功（self.touched 记下，漏声明率用）；其余步的 r 同 touch：
        −c + shaping。"""
        self._overlap_at(agent_pos)
        z = agent_pos[0]
        on_target = bool(z == self.z_target and self.overlap_ratio >= self.tau)
        self.touched = self.touched or on_target
        self.declared = bool(action == self.STAY and z == self.z_target)
        self.success = self.declared and on_target
        r = self.success_reward * float(self.success) - self.step_penalty
        phi_prev = self._phi
        if self.declared and not self.success:
            r -= self.success_reward / 2.0
            self.shaping = 0.0
            return r, True
        phi_next = 0.0 if self.success else self._potential(agent_pos)
        self.shaping = self.shaping_weight * (self.gamma_shaping * phi_next - phi_prev)
        self._phi = phi_next
        if self.reward_mode == "dense":
            r += self.shaping
        elif self.reward_mode == "random":
            r += self._reward_noise()
        return r, self.declared

    def _overlap_at(self, agent_pos):
        """算 agent_pos 处的 overlap，写进 self.if_overlap / overlap_seg_index / overlap_ratio。"""
        z = agent_pos[0]
        # v0.3.0（任务书 26-D）：check_overlap 的结果只取决于 (slide, z, x, y)，按位置记忆在
        # bundle 里（逐位相同，只是不重算）。粗层的 tile 盖住整片肿瘤时
        # union ∩ box 要对上千个顶点的多边形求交（≈ 4 ms / 次），start=whole 的 full
        # 窗口里随机策略大量停在粗层，不记忆时整步 > 3.5 ms。每张切片最多记 OVERLAP_MEMO 个位置。
        key = (z, agent_pos[1], agent_pos[2])
        memo = self._overlap_memo
        got = memo.get(key)
        if got is None:
            got = Coor.check_overlap(self.segment_dz_all[z], agent_pos[1],
                                     agent_pos[2], self.tile_size,
                                     union=self.tumor_union_dz_all[z])
            if len(memo) < self.OVERLAP_MEMO:
                memo[key] = got
        self.if_overlap, self.overlap_seg_index, self.overlap_ratio = got

    def _dist_tiles(self, pos):
        """06 §5 / 04 §12.2 第 2 条 d_z(s)：**tile box** 到 tumor_union_dz_all[z]
        的距离 / T（tile 为单位）。box 与并集相交时 shapely 返回 0，于是
        on(s) := (d_z == 0) 与成功判定、作弊策略的「tile 相交」口径一致
        （v0.2.5 用的是 tile 中心点，口径不一致，任务书 20-C 改）。
        该层并集为空时返回 inf（dist 截断成 1）。"""
        z, x, y = pos
        T = self.tile_size
        u = self.tumor_union_dz_all[z]
        if u.is_empty:
            return float("inf")
        return u.distance(Coor.get_tile_box(x, y, T)) / T

    def _potential(self, pos):
        """04 §6.2（v0.2.6 的 d_z 见 _dist_tiles）：
        on(s) := d_z == 0（tile box 与该层肿瘤并集相交）
        dist = min(d_z, D_cap) / D_cap
        lvl  = (z_target - z) / (z_target - z_s)  if on(s)  else 1   （06 §3.1：分母按窗口）
        Phi  = -(dist + lvl)  ∈ [-2, 0]"""
        d = self._dist_tiles(pos)
        dist = min(d, self.shaping_dist_cap) / self.shaping_dist_cap
        if d == 0:
            lvl = (self.z_target - pos[0]) / max(self.z_target - self.window[0], self.POS_EPS)
        else:
            lvl = 1.0
        return -(dist + lvl)

    def render(self):
        """
        Gymnasium API: mode 由 __init__ 的 render_mode 决定。
        - human: matplotlib 窗口
        - rgb_array: 返回 (H,W,C) ndarray
        - save: 存 png 到 result_path
        """
        if self.render_mode is None:
            gym.logger.warn("render() called with render_mode=None; nothing to do.")
            return None
        assert self.render_mode in self.metadata["render_modes"]

        # feature 模式观测里没有像素：单独取 tile 画图，不走观测（任务书 18 §2.3）
        image = self.state["image"] if self.obs_mode == "pixel" else self._get_image()
        if self.render_mode == "rgb_array":
            return image.transpose(1, 2, 0)  # (c,h,w) -> (h,w,c)

        plt.imshow(image.transpose(1, 2, 0))
        if self.render_mode == "save":
            path = "%s/obs_level_%s_pos_%s_%s_size_%s.png" % (
                self.result_path, self.agent_pos[0], self.agent_pos[1],
                self.agent_pos[2], self.tile_size)
            plt.savefig(path)
            if self.verbose:
                print("image saved at %s" % path)
        elif self.render_mode == "human":
            plt.suptitle("step %s, (%s,%s,%s)" % (
                self.count, self.agent_pos[0], self.agent_pos[1],
                self.agent_pos[2]), fontsize=20)
            plt.pause(.5)
            plt.draw()
        return None

    def close(self):
        for bundle in self._bundles.values():
            bundle["slide"].close()
        self._bundles = {}
        self._open_slides = OrderedDict()
        self.slide = None
        if self.feature_store is not None:
            self.feature_store.close()

    def _slide_name(self):
        return self._name

    def _check_feature_cache(self, bundle):
        """feature 模式：该 slide 的缓存要和 env 同 tile_size / z_init，且覆盖
        z_init..z_target（start="whole" 时 z_whole..z_target，v0.3.0）。"""
        name, fs = self._name, self.feature_store
        a = fs.attrs(name)
        z_init = bundle["init_pos"][0]
        if int(a["tile_size"]) != self.tile_size or int(a["z_init"]) != z_init:
            raise ValueError(f"{fs.path(name)}: cache tile_size/z_init "
                             f"{a['tile_size']}/{a['z_init']} != env {self.tile_size}/{z_init}")
        # v0.2.6：target_offset 也要一致（老缓存没这条 attr，按 0 算）
        cached_offset = int(a.get("target_offset", 0))
        if cached_offset != self.target_offset:
            raise ValueError(f"{fs.path(name)}: cache target_offset {cached_offset} != env "
                             f"{self.target_offset}; 重提特征（scripts/extract_features.py "
                             f"--target_offset {self.target_offset}）")
        z_lo = bundle["z_whole"] if self.start == "whole" else z_init
        missing = [z for z in range(z_lo, self.z_target + 1) if not fs.has_level(name, z)]
        if missing:
            raise ValueError(f"{fs.path(name)}: no feature levels {missing}")

    def _use_slide(self, idx):
        """把 self.slides[idx] 切成当前 slide：第一次用到就建 bundle 并缓存，
        之后只是把 bundle 里的字段赋回 self，其余代码不用改。"""
        self._slide_idx = idx
        img_path, xml_path = self.slides[idx]
        if img_path not in self._bundles:
            self._bundles[img_path] = self._build_bundle(img_path, xml_path)
        bundle = self._bundles[img_path]

        self.img_path = img_path
        self.xml_path = xml_path
        self.slide = bundle["slide"]
        self.dz = bundle["dz"]
        self._edge_cache = bundle["edge_size"]
        self._overlap_memo = bundle["overlap"]
        self.dz_level = bundle["dz_level"]
        self.STATE_W, self.STATE_H = bundle["STATE_W"], bundle["STATE_H"]
        self.coor_dz_all = bundle["coor_dz_all"]
        self.segment_dz_all = bundle["segment_dz_all"]
        self.tumor_union_dz_all = bundle["tumor_union_dz_all"]
        self.bound = bundle["bound"]
        self.STATE_D = bundle["init_pos"][0]  # minimal level = z_init, for set bound
        self.z_whole = bundle["z_whole"]      # v0.3.0：整张切片装进一块 tile 的最深层
        self.z_target = self._z_target_for(bundle)
        self._name = os.path.splitext(os.path.basename(img_path))[0]
        self.tau = self._tau_for(self._name)
        if self.feature_store is not None and not bundle.get("feature_checked"):
            self._check_feature_cache(bundle)
            bundle["feature_checked"] = True
        self._set_window(self._default_window())

    def _tau_for(self, name):
        """v0.2.8（06 §4）：tau_by_class 给了就按 slide 的病灶类别取 τ；
        slide 没有标签 / 标签不在 tau_by_class 里 → 退回单值 tau 并 warn 一次。"""
        if self.tau_by_class is None:
            return self._tau_default
        label = self.labels.get(name)
        if label in self.tau_by_class:
            return self.tau_by_class[label]
        if name not in self._warned_no_label:
            self._warned_no_label.add(name)
            warnings.warn(f"{name}: 标签 {label!r} 不在 tau_by_class {self.tau_by_class} 里，"
                          f"退回 tau={self._tau_default}")
        return self._tau_default

    def _z_target_for(self, bundle):
        """06 §1：z_target = z_max − target_offset，**不随 levels 变**（v0.2.7）。"""
        z_max, z_init = bundle["z_max"], bundle["init_pos"][0]
        z_cap = z_max - self.target_offset
        if z_cap <= z_init:
            raise ValueError(f"{os.path.basename(self.img_path)}: z_max {z_max} - "
                             f"target_offset {self.target_offset} = {z_cap} <= z_init {z_init}")
        return z_cap

    def _z_s(self):
        """06 §3.1：窗口根所在的层。levels=None → z_init（start="whole" 时 z_whole，
        06 §15.4 G2）；层数不够时夹到最浅的根层并 warn：legacy 夹到 z_init（v0.2.7 行为），
        whole 夹到 z_whole（v0.3.0：L=9 在 L_full=10 的切片上根层是 z_init − 1，
        只有 L > L_full 才夹，06 §15.4 G3 的难度曲线要用）。"""
        z_floor = self.z_whole if self.start == "whole" else self.STATE_D
        if self.levels is None:
            return z_floor
        z_s = self.z_target - self.levels + 1
        if z_s < z_floor:
            bundle = self._bundles[self.img_path]
            if not bundle.get("warned_clip"):
                warnings.warn(f"{os.path.basename(self.img_path)}: z_target {self.z_target} - "
                              f"levels {self.levels} + 1 = {z_s} < {z_floor} "
                              f"({'z_whole' if self.start == 'whole' else 'z_init'}); "
                              f"z_s clipped")
                bundle["warned_clip"] = True
            z_s = z_floor
        return z_s

    def _default_window(self):
        return (self._z_s(), 0, 0)

    def _set_window(self, window):
        """定窗口并把 agent 放到窗口根 tile；重置 overlap / success / 势函数。"""
        z_s, x0, y0 = int(window[0]), int(window[1]), int(window[2])
        want = self._z_s()
        if z_s != want:
            raise ValueError(f"{self._name}: window z_s {z_s} != z_target {self.z_target} "
                             f"- levels {self.levels} + 1 = {want}")
        n_x, n_y = self.dz.level_tiles[z_s]
        if not (0 <= x0 < n_x and 0 <= y0 < n_y):
            raise ValueError(f"{self._name}: window ({z_s},{x0},{y0}) out of level "
                             f"{z_s} grid {n_x}x{n_y}")
        self.window = (z_s, x0, y0)
        self.agent_pos = [z_s, x0, y0]  # (z,x,y)
        self.if_overlap, self.overlap_seg_index, self.overlap_ratio = False, None, 0
        self.success = False
        # reset() 经这里重置势函数：self._phi = Phi(窗口根)
        self._phi = self._potential(self.agent_pos)
        self.shaping = 0.0

    def _place_random_start(self):
        """random_start（v0.3.5，32-G）：把 agent 从窗口根挪到 z_init 层一块随机前景 tile
        （整数位置，按该层分数 bound 夹）。前景 = 特征缓存里存了的格（feature 模式；饱和度
        ≥ 阈值或落在标注内）；pixel 模式没有缓存，退回该层全部 tile。窗口不变。"""
        z = self.STATE_D
        if self.window[0] >= z:
            return
        bundle = self._bundles[self.img_path]
        cells = bundle.get("fg_init")
        if cells is None:
            n_x, n_y = self.dz.level_tiles[z]
            if self.feature_store is not None:
                _, idx = self.feature_store.level_arrays(self._name, z)
                ys, xs = np.nonzero(idx >= 0)
            else:
                ys, xs = np.nonzero(np.ones((n_y, n_x), dtype=bool))
            if len(xs) == 0:
                ys, xs = np.nonzero(np.ones((n_y, n_x), dtype=bool))
            cells = bundle["fg_init"] = list(zip(xs.tolist(), ys.tolist()))
        x, y = cells[int(self.np_random.integers(len(cells)))]
        bx, by = self.bound[z]
        self.agent_pos = [z, min(x, bx), min(y, by)]
        self._phi = self._potential(self.agent_pos)

    def _window_range(self, z, frac=False):
        """06 §3.1：窗口在第 z 层的允许范围 (x_lo, x_hi, y_lo, y_hi)。
        上界基准 frac=False 用整数网格 `dz.level_tiles[z] − 1`（_move 用，与 v0.2.6 一致），
        frac=True 用 `self.bound[z]`（右/下边界不满 tile 的分数上界，_zoom 用）。
        **levels=None 时 = 整层**，两种基准都与 v0.2.6 逐位相同。"""
        z = int(z)
        if frac:
            lim_x, lim_y = self.bound[z]
        else:
            n_x, n_y = self.dz.level_tiles[z]
            lim_x, lim_y = n_x - 1, n_y - 1
        if self.levels is None:
            return 0, lim_x, 0, lim_y
        z_s, x0, y0 = self.window
        s = 2 ** max(z - z_s, 0)
        return (x0 * s, min((x0 + 1) * s - 1, lim_x),
                y0 * s, min((y0 + 1) * s - 1, lim_y))

    def _touch_slide(self, handle):
        """LazySlide 打开 / 取 tile 时回调：维护「打开着的句柄」LRU，超过 bundle_cache
        就关掉最久没用的那个（06 §12；当前这个在队尾，不会被关）。"""
        key = handle.path
        lru = self._open_slides
        if key in lru:
            lru.move_to_end(key)
            return
        lru[key] = handle
        while len(lru) > self.bundle_cache:
            _, old = lru.popitem(last=False)
            old.close()

    def _build_bundle(self, img_path, xml_path):
        """一张切片的几何与句柄。v0.3.0：只用局部变量与纯函数（init_level / whole_level /
        level_bounds），不再借 self.dz / self.STATE_D 存中间量（任务书 26-D）。"""
        dz = LazySlide(img_path, self.tile_size, on_open=self._touch_slide)
        z_init = init_level(dz, self.tile_size)
        init_pos = [z_init, 0, 0]
        state_w, state_h = dz.level_tiles[z_init]
        z_whole = whole_level(dz)
        # legacy：bound 的 key 仍从 z_init 起（黄金测试按 min(bound) 取 z_init，逐位不动）；
        # whole：从 z_whole 起（根层在 z_init 之上）
        bound = level_bounds(dz, self.tile_size,
                             z_whole if self.start == "whole" else z_init, z_init)

        coor_xml = Coor.parse_xml(xml_path)
        coor_dz_all = Coor.get_dz_coor_all(dz, coor_xml)
        segment_dz_all = Coor.get_segment_all(coor_dz_all)
        # 每层肿瘤并集，建 bundle 时算一次（v0.2.3 距离计算、measure_slides 用）
        tumor_union_dz_all = {z: unary_union(segs) for z, segs in enumerate(segment_dz_all)}

        return {
            "slide": dz, "dz": dz, "dz_level": init_pos[0], "edge_size": {}, "overlap": {},
            "STATE_W": state_w, "STATE_H": state_h,
            "coor_dz_all": coor_dz_all, "segment_dz_all": segment_dz_all,
            "tumor_union_dz_all": tumor_union_dz_all,
            "bound": bound, "init_pos": init_pos, "z_whole": z_whole,
            "z_max": len(dz.level_tiles) - 1,
        }

    def _get_state_wh(self):
        """
        Get state width height from self.dz_level. eg 13 -> (23, 17)
        """
        STAT_W, STATE_H = self.dz.level_tiles[self.dz_level]
        return STAT_W, STATE_H

    def _get_state(self):
        """Dict 观测：image 与 v0.1 逐字节相同，pos 见 _pos_vec。
        feature 模式：image 换成缓存里 floor(x), floor(y) 那格的特征（04 §8.3）。"""
        if self.obs_mode == "feature":
            z, x, y = self.agent_pos
            feat = self.feature_store.get(self._name, z, x, y)
            obs = {"feature": feat, "pos": self._pos_vec()}
            if self.obs_context == "afterstate":
                obs["context"] = self._afterstate_context(feat)
                if self.obs_cls:
                    obs["cls"] = self._cls_obs(feat, obs["context"])
            if self.feature_zero:       # v0.3.5（32-D pos-only）：只留位置
                obs = {k: (v if k == "pos" else np.zeros_like(v)) for k, v in obs.items()}
            return obs
        return {"image": self._get_image(), "pos": self._pos_vec()}

    def _afterstate_context(self, feat=None):
        """06 §13.2：六个非 STAY 动作各自落点的特征，按 CONTEXT_ACTIONS 顺序拼成 (6·D,)。
        落点用纯函数 transition 算，不动 self.agent_pos；落点与当前 tile 查的是同一格
        （floor 相同）时直接复用 feat，结果与再查一次逐位相同。"""
        pos = self.agent_pos
        name = self._name
        cur = (int(pos[0]), math.floor(pos[1]), math.floor(pos[2]))
        parts = []
        landed = []
        for a in self.CONTEXT_ACTIONS:
            nz, nx, ny = self.transition(list(pos), a)
            landed.append((int(nz), math.floor(nx), math.floor(ny)))
            if feat is not None and (int(nz), math.floor(nx), math.floor(ny)) == cur:
                parts.append(feat)
            else:
                parts.append(self.feature_store.get(name, nz, nx, ny))
        self._context_tiles = tuple(landed)     # v0.3.2：tiles_observed 用
        return np.concatenate(parts).astype(np.float32, copy=False)

    def _cls_prob(self, feat, z):
        """一个 tile 的 P(下面有肿瘤)；背景（特征全 0）= 0。"""
        if not feat.any():
            return 0.0
        sc = float(self._cls_scorers.for_depth(self.z_target - int(z)).score(feat[None])[0])
        return float(1.0 / (1.0 + math.exp(-sc))) if sc > -700 else 0.0

    def _cls_obs(self, feat, context):
        """(1 + 落点数,) float32：[当前 tile, 各落点（CONTEXT_ACTIONS 顺序）]。
        须在 _afterstate_context 之后调用（用它记下的落点层号）。"""
        D = feat.shape[0]
        zs = [int(self.agent_pos[0])] + [t[0] for t in self._context_tiles]
        feats = [feat] + [context[i * D:(i + 1) * D] for i in range(len(self.CONTEXT_ACTIONS))]
        pos = self.agent_pos
        cur = (int(pos[0]), math.floor(pos[1]), math.floor(pos[2]))
        out = np.zeros(len(feats), dtype=np.float32)
        out[0] = self._cls_prob(feats[0], zs[0])
        for i, t in enumerate(self._context_tiles):
            if t != cur:                        # 撞墙 / 到不了（落回当前 tile）= 0
                out[1 + i] = self._cls_prob(feats[1 + i], zs[1 + i])
        return out

    POS_EPS = 1e-6

    def _pos_vec(self):
        """(z_norm, x_norm, y_norm)，04 §4.1 + 06 §3.1（按**窗口**归一化）：
        z_norm = (z - z_s) / (z_target - z_s)
        x_norm = (x - x_lo) / max(x_hi - x_lo, eps)，y 同理；clip 到 [0, 1] 兜底。
        levels=None 时 z_s = z_init、(x_lo, x_hi) = (0, bound[z][0])，与 v0.2.6 逐位相同。"""
        z, x, y = self.agent_pos
        z_s = self.window[0]
        x_lo, x_hi, y_lo, y_hi = self._window_range(z, frac=True)
        eps = self.POS_EPS
        vec = np.array([(z - z_s) / max(self.z_target - z_s, eps),
                        (x - x_lo) / max(x_hi - x_lo, eps),
                        (y - y_lo) / max(y_hi - y_lo, eps)], dtype=np.float32)
        return np.clip(vec, 0.0, 1.0)

    def _get_image(self):
        """
        Position: [z, x, y]
        """
        tile = self.dz.get_tile(self.agent_pos[0], (self.agent_pos[1], self.agent_pos[2]))
        tile = tile.resize((self.OBS_W, self.OBS_H))  # resize to obs shape
        tile = np.array(tile.convert("RGB")).transpose(2, 0, 1)  # (h,w,c) -> (c,h,w)
        return np.ascontiguousarray(tile, dtype=np.uint8)

    def _get_bound(self, pos=None):
        """
        Dynamically get the max bound of state
            Input: pos (z,x,y)，默认 self.agent_pos   Output: (max_z, max_x, max_y)
        v0.2.6：加 pos 参数，transition 才能是纯函数（step 里 pos 就是 self.agent_pos，
        行为不变）。v0.2.7：max_x / max_y 按**窗口**夹取（levels=None 时 = 整层，不变）。
        """
        min_z = self.window[0]
        z, x, y = self.agent_pos if pos is None else pos
        max_z = self.z_target  # 最深层 = z_target（不随 levels 变，06 §1）
        if z > max_z:
            z = max_z
        if z < min_z:
            z = min_z
        _, max_x, _, max_y = self._window_range(z)
        return max_z, max_x, max_y

    def _get_min_bound(self, pos):
        """窗口在 pos 所在层的左 / 上界（levels=None 时是 0, 0，与 v0.2.6 一致）。"""
        z = min(max(int(pos[0]), self.window[0]), self.z_target)
        x_lo, _, y_lo, _ = self._window_range(z)
        return x_lo, y_lo

    def _get_whole_level(self):
        """= whole_level(self.dz)（v0.3.0；保留方法名给外部脚本）。"""
        return whole_level(self.dz)

    def _get_all_bound(self, z_lo=None):
        """= level_bounds(self.dz, ...)，从 z_lo（默认 z_init）起（v0.3.0 起是纯函数的包装）。"""
        return level_bounds(self.dz, self.tile_size,
                            self.STATE_D if z_lo is None else min(int(z_lo), self.STATE_D),
                            self.STATE_D)

    def _get_pos_in(self, agent_pos=None, n=1):
        """
        Zoom in one level. eg [12,4,3] -> [13, 8.5, 6.5]
        """
        if agent_pos is None:
            agent_pos = self.agent_pos
        z = agent_pos[0] + n
        x = agent_pos[1] * (2 ** n)
        y = agent_pos[2] * (2 ** n)

        pos_in = []
        for i in range(2 ** n):
            for j in range(2 ** n):
                pos_in.append([z, x + i, y + j])
        pos = [z, pos_in[0][1] + 0.5, pos_in[0][2] + 0.5]
        return pos

    def _get_pos_out(self, agent_pos=None, n=1):
        """
        Zoom out one level. eg [12,4,3] -> [11, 1.75, 1.25]
        """
        if agent_pos is None:
            agent_pos = self.agent_pos
        z = agent_pos[0] - n
        x = (agent_pos[1] - 0.5) / (2 ** n)
        y = (agent_pos[2] - 0.5) / (2 ** n)
        return [z, x, y]

    def _get_init_position(self):
        """
        Get initial position: first deepzoom level that has >1 tile and
        dimensions bigger than tile_size. Output [init_z, 0, 0]
        （v0.3.0 起是 init_level 的包装；extract_features 旧用法传 SimpleNamespace 也能用）
        """
        return [init_level(self.dz, self.tile_size), 0, 0]
