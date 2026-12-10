"""
一道题一段视频（任务书 25-D；06 §14.4 D8）。

用法:
    CUDA_VISIBLE_DEVICES=1 python scripts/render_episode.py --config configs/exp_m1b_l5.yaml \\
        --split val --window "tumor_101 13 20 31" --policy model \\
        --model runs/<run>/checkpoint/<name>_final.zip --deterministic --out videos/x.mp4
    # 或 --window_index N：取评估窗口表（config 的 eval_windows，按 split 过滤、按 slide 排序）第 N 个
    # --policy {model,bfs,greedy,random}；--levels 覆盖 config

每帧（matplotlib 14×6 in，dpi 100）：
  左：整张切片缩略图，绿线肿瘤、灰框窗口、红框当前视野；左下角小图 = 窗口根 tile 放大
      （同样画肿瘤和红框；L=None 时窗口即整张，不画小图）
  中：agent 此刻看到的 tile（env._get_image()），放大到 256 px
  右：六个动作落点的 tile（UP DOWN LEFT RIGHT ZOOM_IN ZOOM_OUT，各 96 px）+ 七个动作的
      策略概率横条（model 策略；其余策略只高亮所选动作）
  底：step t/max · level z (k/L) · action · reward · Φ → Φ' · overlap · tiles_viewed
第 t 帧 = 执行第 t 个动作**之前**的状态，底栏写这一步选了什么、拿到多少奖励；最后一帧是终态，
标 SUCCESS / FAIL (max_step)。超过 40 帧时等距抽 40 帧（保留首尾）。
mp4 用 imageio + imageio-ffmpeg 写；ffmpeg 不可用退回 gif（同名 .gif）。

v0.3.9（任务书 35-B；下面全部是新参数，不给时与旧行为相同）：
  --policy 另接受 `classifier-descent`（29 的有监督下钻；先用 run_policy.run_planner 跑出动作
      序列，再逐帧重放）与任意 SB3 zip 的路径（= --policy model --model <zip>，dagger 用）；
  --actions "4 4 0 …"：按给定动作序列重放（sto 口径导出的某一条轨迹；有 model 时概率条照画）；
  --side_panel：换版式——左 agent 视野，中 六个落点 + 概率条，右 侧栏：整张缩略图（肿瘤轮廓、
      窗口框、视野框）+ 窗口放大图（轮廓、视野框、**已走轨迹折线**；full 时两者合一）；
      底栏写 step / action / reward / shaping / Φ / k / overlap；
  --thumb_level：侧栏缩略图取 DeepZoom 哪一层拼（默认 `z_whole` = 一块 tile；可写 `z_whole+2` 或数字）；
  --max_frames（默认 40）；--frames_png <png>：起点 / 关键转折（首次到达本条最深层）/ 终点三帧拼图；
  --title：帧标题里的策略名；--set KEY=VALUE、--encoder：覆盖 config。
"""

import argparse
import os
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

from histogym.data.slide_dataset import dataset_for  # noqa: E402
from histogym.data.windows import parse_levels  # noqa: E402
from histogym.envs.histo_env import HistoEnv  # noqa: E402
from histogym.policies import BFSPolicy, GreedyPolicy  # noqa: E402

ENV_KEYS = ("max_step", "success_reward", "step_penalty", "tau",
            "reward_mode", "shaping_weight", "shaping_dist_cap", "gamma_shaping",
            "levels", "target_offset", "obs_size",
            "obs_mode", "feature_root", "encoder", "obs_context", "tau_by_class",
            "start", "bundle_cache",
            # v0.3.9：与 eval_model 对齐（config 里没有这些键时无影响）
            "feature_zero", "action_set", "terminate_on", "feature_store_mode",
            # 任务书 45-B：四子格 / 分类器分数观测的回放（config 里没有这些键时无影响）
            "zoom_children", "obs_cls", "cls_root")
ACTION_NAMES = ["UP", "DOWN", "LEFT", "RIGHT", "ZOOM_IN", "ZOOM_OUT", "STAY"]
MAX_FRAMES = 40


def build_env(cfg, split):
    kwargs = {k: cfg[k] for k in ENV_KEYS if k in cfg}
    if cfg.get("eval_windows"):
        kwargs["eval_windows"] = cfg["eval_windows"]
    ds = dataset_for(cfg, split)
    img, xml = ds[0]
    return HistoEnv(img, xml, cfg["tile_size"], cfg["result_path"], verbose=0,
                    slides=list(ds), labels=ds.labels, **kwargs)


def polygons(union):
    if union.is_empty:
        return []
    geoms = getattr(union, "geoms", [union])
    return [np.asarray(g.exterior.coords) for g in geoms if hasattr(g, "exterior")]


class Renderer:
    def __init__(self, env, thumb_size=1024):
        self.env = env
        self._thumbs = {}
        self.thumb_size = thumb_size

    def thumb(self):
        e = self.env
        name = e._slide_name()
        if name not in self._thumbs:
            self._thumbs[name] = np.asarray(e.slide.get_thumbnail(
                (self.thumb_size, self.thumb_size)).convert("RGB"))
        return self._thumbs[name]

    def _scale(self, z, w_img):
        """dz 第 z 层像素 → 宽 w_img 的图像素。"""
        return w_img / self.env.dz.level_dimensions[int(z)][0]

    def _box(self, ax, z, x, y, s, **kw):
        T = self.env.tile_size
        ax.add_patch(mpatches.Rectangle((x * T * s, y * T * s), T * s, T * s, fill=False, **kw))

    def _tile(self, pos, size):
        z, x, y = pos
        t = self.env.dz.get_tile(int(z), (x, y)).convert("RGB").resize((size, size))
        return np.asarray(t)

    def frame(self, t, probs, chosen, text, final=None):
        e = self.env
        fig = plt.figure(figsize=(14, 6), dpi=100)
        gs = fig.add_gridspec(3, 6, height_ratios=[1, 1, 0.22], width_ratios=[2.2, 2.2, 1, 1, 1, 2.2],
                              left=0.02, right=0.98, top=0.93, bottom=0.02,
                              wspace=0.12, hspace=0.25)
        z, x, y = e.agent_pos
        # 左：缩略图
        ax = fig.add_subplot(gs[0:2, 0:2])
        th = self.thumb()
        ax.imshow(th)
        s_t = self._scale(e.z_target, th.shape[1])
        for c in polygons(e.tumor_union_dz_all[e.z_target]):
            ax.plot(c[:, 0] * s_t, c[:, 1] * s_t, color="lime", lw=0.8)
        zs, x0, y0 = e.window
        if e.levels is not None:
            self._box(ax, zs, x0, y0, self._scale(zs, th.shape[1]), ec="0.4", lw=1.2)
        self._box(ax, z, x, y, self._scale(z, th.shape[1]), ec="red", lw=1.5)
        ax.set_title(f"{e._slide_name()}  window {zs} {x0} {y0}", fontsize=10)
        ax.axis("off")
        if e.levels is not None:   # 窗口根放大的小图
            ins = ax.inset_axes([0.0, 0.0, 0.45, 0.45])
            T = e.tile_size
            root = self._tile((zs, x0, y0), 256)
            ins.imshow(root, extent=(x0 * T, (x0 + 1) * T, (y0 + 1) * T, y0 * T))
            k = 2 ** (e.z_target - zs)
            for c in polygons(e.tumor_union_dz_all[e.z_target]):
                ins.plot(c[:, 0] / k, c[:, 1] / k, color="lime", lw=0.8)
            f = 2.0 ** (z - zs)
            ins.add_patch(mpatches.Rectangle((x * T / f, y * T / f), T / f, T / f,
                                             fill=False, ec="red", lw=1.5))
            ins.set_xlim(x0 * T, (x0 + 1) * T)
            ins.set_ylim((y0 + 1) * T, y0 * T)
            ins.set_xticks([]), ins.set_yticks([])
            for sp in ins.spines.values():
                sp.set_edgecolor("0.4")
        # 中：当前 tile
        ax = fig.add_subplot(gs[0:2, 2:5])
        img = e._get_image().transpose(1, 2, 0)
        ax.imshow(img, extent=(0, 256, 256, 0))
        ax.set_title(f"agent view  z={z}  ({x:g}, {y:g})", fontsize=10)
        ax.axis("off")
        # 右：六个落点 + 概率条
        sub = gs[0:2, 5].subgridspec(4, 3, hspace=0.35, wspace=0.08,
                                     height_ratios=[1, 1, 0.1, 1.5])
        for i, a in enumerate(e.CONTEXT_ACTIONS):
            axi = fig.add_subplot(sub[i // 3, i % 3])
            np_ = e.transition(list(e.agent_pos), a)
            axi.imshow(self._tile(np_, 96))
            axi.set_xticks([]), axi.set_yticks([])
            col = "red" if a == chosen else "0.7"
            for sp in axi.spines.values():
                sp.set_edgecolor(col)
                sp.set_linewidth(2.5 if a == chosen else 0.8)
            axi.set_title(ACTION_NAMES[a], fontsize=7, color=col if a == chosen else "black")
        axb = fig.add_subplot(sub[3, :])
        vals = probs if probs is not None else np.array(
            [1.0 if a == chosen else 0.0 for a in range(e.n_actions)])
        colors = ["red" if a == chosen else "0.6" for a in range(e.n_actions)]
        axb.barh(range(e.n_actions), vals, color=colors)
        axb.set_yticks(range(e.n_actions))
        axb.set_yticklabels(ACTION_NAMES, fontsize=7)
        axb.invert_yaxis()
        axb.set_xlim(0, 1)
        axb.tick_params(axis="x", labelsize=7)
        axb.set_title("policy probs" if probs is not None else "chosen action", fontsize=8)
        # 底：文字
        axt = fig.add_subplot(gs[2, :])
        axt.axis("off")
        axt.text(0.0, 0.5, text, fontsize=11, family="monospace", va="center")
        if final is not None:
            fig.suptitle(final, fontsize=16, color="green" if final == "SUCCESS" else "red",
                         fontweight="bold")
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
        plt.close(fig)
        return buf


class SideRenderer(Renderer):
    """--side_panel 的版式（任务书 35-B 步骤 3）。trail = 已走过的位置 [(z, x, y), ...]。"""

    def __init__(self, env, thumb_level="z_whole", title=""):
        super().__init__(env)
        self.thumb_level = thumb_level
        self.title = title
        self._mosaics = {}

    def _level(self):
        e, tl = self.env, str(self.thumb_level)
        if tl.startswith("z_whole"):
            z = e.z_whole + int(tl[len("z_whole"):] or 0)
        else:
            z = int(tl)
        return int(min(max(z, 0), e.z_target))

    def mosaic(self, z, x_lo, x_hi, y_lo, y_hi):
        """第 z 层 [x_lo, x_hi] × [y_lo, y_hi] 的 tile 拼成一张图（每段视频只解码一次）。"""
        e = self.env
        key = (e._slide_name(), z, x_lo, x_hi, y_lo, y_hi)
        if key not in self._mosaics:
            T = e.tile_size
            n_x, n_y = e.dz.level_tiles[z]
            canvas = np.full(((y_hi - y_lo + 1) * T, (x_hi - x_lo + 1) * T, 3), 255, np.uint8)
            for ty in range(y_lo, min(y_hi, n_y - 1) + 1):
                for tx in range(x_lo, min(x_hi, n_x - 1) + 1):
                    t = np.asarray(e.dz.get_tile(z, (tx, ty)).convert("RGB"))
                    # DeepZoom overlap = 1：非首行 / 首列的 tile 左 / 上多 1 px
                    t = t[(1 if ty > 0 else 0):, (1 if tx > 0 else 0):][:T, :T]
                    oy, ox = (ty - y_lo) * T, (tx - x_lo) * T
                    canvas[oy:oy + t.shape[0], ox:ox + t.shape[1]] = t
            self._mosaics[key] = canvas
        return self._mosaics[key]

    def _map(self, ax, zv, x_lo, x_hi, y_lo, y_hi, trail, draw_trail, window_box,
             whole=False):
        """在 ax 上画第 zv 层的一块区域 + 肿瘤轮廓 + 视野框（+ 轨迹折线 / 窗口框）。
        坐标 = 第 zv 层像素；第 z 层的 (x, y) 乘 T·2^(zv−z)。"""
        e = self.env
        T = e.tile_size
        img = self.mosaic(zv, x_lo, x_hi, y_lo, y_hi)
        ext = (x_lo * T, (x_hi + 1) * T, (y_hi + 1) * T, y_lo * T)
        ax.imshow(img, extent=ext)
        k = 2.0 ** (zv - e.z_target)
        for c in polygons(e.tumor_union_dz_all[e.z_target]):
            ax.plot(c[:, 0] * k, c[:, 1] * k, color="lime", lw=0.9)
        if window_box and e.levels is not None:
            zs, x0, y0 = e.window
            f = T * 2.0 ** (zv - zs)
            ax.add_patch(mpatches.Rectangle((x0 * f, y0 * f), f, f, fill=False, ec="0.25",
                                            lw=1.3, ls="--"))
        if draw_trail and len(trail) > 1:
            pts = np.array([[(p[1] + 0.5) * T * 2.0 ** (zv - p[0]),
                             (p[2] + 0.5) * T * 2.0 ** (zv - p[0])] for p in trail])
            ax.plot(pts[:, 0], pts[:, 1], "-", color="#1f6feb", lw=1.3, alpha=0.9)
            ax.scatter(pts[:-1, 0], pts[:-1, 1], s=10, color="#1f6feb", zorder=3)
            ax.scatter(pts[:1, 0], pts[:1, 1], s=36, marker="s", color="white",
                       edgecolors="#1f6feb", zorder=4)
        z, x, y = e.agent_pos
        f = T * 2.0 ** (zv - z)
        # 视野框太小（< 图宽的 1.5%）时再套一个圈，免得看不见
        ax.add_patch(mpatches.Rectangle((x * f, y * f), f, f, fill=False, ec="red", lw=1.6,
                                        zorder=5))
        if f < 0.015 * (ext[1] - ext[0]):
            ax.scatter([(x + 0.5) * f], [(y + 0.5) * f], s=160, facecolors="none",
                       edgecolors="red", lw=1.2, zorder=5)
        if whole:       # 整层：裁到切片真实尺寸（网格右 / 下缘是空的）
            w, h = e.dz.level_dimensions[zv]
            ax.set_xlim(0, w)
            ax.set_ylim(h, 0)
        else:
            ax.set_xlim(ext[0], ext[1])
            ax.set_ylim(ext[2], ext[3])
        ax.set_xticks([]), ax.set_yticks([])

    def frame(self, t, probs, chosen, text, final=None, trail=()):
        e = self.env
        full = e.levels is None
        fig = plt.figure(figsize=(16, 6.2), dpi=100)
        gs = fig.add_gridspec(3, 8, height_ratios=[1, 1, 0.2],
                              width_ratios=[2.4, 2.4, 0.9, 0.9, 0.9, 0.25, 3.2, 4.2],
                              left=0.015, right=0.985, top=0.92, bottom=0.02,
                              wspace=0.1, hspace=0.25)
        z, x, y = e.agent_pos
        zs, x0, y0 = e.window
        ax = fig.add_subplot(gs[0:2, 0:2])
        ax.imshow(e._get_image().transpose(1, 2, 0), extent=(0, 256, 256, 0))
        ax.set_title(f"agent view  z={z}  ({x:g}, {y:g})  k={int(z) - zs}", fontsize=10)
        ax.axis("off")
        sub = gs[0:2, 2:5].subgridspec(4, 3, hspace=0.35, wspace=0.08,
                                       height_ratios=[1, 1, 0.1, 1.5])
        for i, a in enumerate(e.CONTEXT_ACTIONS[:6]):
            axi = fig.add_subplot(sub[i // 3, i % 3])
            axi.imshow(self._tile(e.transition(list(e.agent_pos), a), 96))
            axi.set_xticks([]), axi.set_yticks([])
            col = "red" if a == chosen else "0.7"
            for sp in axi.spines.values():
                sp.set_edgecolor(col)
                sp.set_linewidth(2.5 if a == chosen else 0.8)
            axi.set_title(ACTION_NAMES[a], fontsize=7, color=col if a == chosen else "black")
        axb = fig.add_subplot(sub[3, :])
        vals = probs if probs is not None else np.array(
            [1.0 if a == chosen else 0.0 for a in range(e.n_actions)])
        axb.barh(range(e.n_actions), vals,
                 color=["red" if a == chosen else "0.6" for a in range(e.n_actions)])
        axb.set_yticks(range(e.n_actions))
        axb.set_yticklabels(ACTION_NAMES[:e.n_actions], fontsize=7)
        axb.invert_yaxis()
        axb.set_xlim(0, 1)
        axb.tick_params(axis="x", labelsize=7)
        axb.set_title("policy probs" if probs is not None else "chosen action", fontsize=8)
        # 侧栏：整张缩略图（+ 窗口放大图）
        zt = self._level()
        n_x, n_y = e.dz.level_tiles[zt]
        if full:
            ax = fig.add_subplot(gs[0:2, 6:8])
            self._map(ax, zt, 0, n_x - 1, 0, n_y - 1, trail, True, False, whole=True)
            ax.set_title(f"{e._slide_name()}  whole slide (thumb z={zt})  "
                         f"green = tumour, red = view, blue = path", fontsize=9)
        else:
            ax = fig.add_subplot(gs[0:2, 6])
            self._map(ax, zt, 0, n_x - 1, 0, n_y - 1, trail, False, True, whole=True)
            f = e.tile_size * 2.0 ** (zt - zs)      # 窗口在缩略图上太小就圈出来
            if f < 0.05 * n_x * e.tile_size:
                ax.scatter([(x0 + 0.5) * f], [(y0 + 0.5) * f], s=260, facecolors="none",
                           edgecolors="0.25", lw=1.2, ls="--")
            ax.set_title(f"{e._slide_name()}  (thumb z={zt})", fontsize=9)
            ax = fig.add_subplot(gs[0:2, 7])
            zv = int(min(zs + 2, e.z_target))
            s = 2 ** (zv - zs)
            self._map(ax, zv, x0 * s, (x0 + 1) * s - 1, y0 * s, (y0 + 1) * s - 1,
                      trail, True, False)
            ax.set_title(f"window {zs} {x0} {y0}  (L={e.levels}; shown at z={zv})", fontsize=9)
        axt = fig.add_subplot(gs[2, :])
        axt.axis("off")
        axt.text(0.0, 0.5, text, fontsize=10.5, family="monospace", va="center")
        head = self.title
        if final is not None:
            head = f"{head}   {final}" if head else final
        if head:
            fig.suptitle(head, fontsize=14, fontweight="bold",
                         color=("black" if final is None
                                else "green" if final == "SUCCESS" else "red"))
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
        plt.close(fig)
        return buf


def write_frames_png(path, frames, idx, width=384, colors=32):
    """起点 / 关键转折 / 终点三帧竖排成一张 PNG。width / colors 给了就缩小并做调色板量化
    （进报告附件的小图，≈ 55 KB）；都给 None 则原尺寸真彩（留在 videos/ 里给论文用）。"""
    from PIL import Image
    ims = [Image.fromarray(frames[i]) for i in idx]
    if width is None:
        out = Image.fromarray(np.concatenate([np.asarray(im) for im in ims], axis=0))
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        out.save(path, optimize=True)
        return
    ims = [im.resize((width, round(im.height * width / im.width)), Image.LANCZOS) for im in ims]
    out = Image.new("RGB", (width, sum(im.height for im in ims)), "white")
    y = 0
    for im in ims:
        out.paste(im, (0, y))
        y += im.height
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    out.quantize(colors=colors, method=Image.MEDIANCUT, dither=Image.NONE).save(path,
                                                                                 optimize=True)


def planner_actions(env, args, name, window):
    """classifier-descent：用 run_policy 的驱动跑一遍，拿到动作序列（之后重放着画）。"""
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from run_policy import make_planner, run_planner
    ns = argparse.Namespace(policy=args.policy, cls_root=args.cls_root,
                            encoder=env.encoder, lam=2.0, seed=args.seed,
                            abmil_model=None, k=5)
    env.reset(seed=args.seed, options={"slide": name, "window": window})
    trace = {}
    run_planner(env, make_planner(env, ns), window, trace)
    return list(trace["actions"])


def choose_window(env, args):
    if args.window:
        parts = args.window.split()
        return parts[0], tuple(int(v) for v in parts[1:4])
    if args.window_index is None:
        raise SystemExit("需要 --window 或 --window_index")
    wins = list(env.eval_windows or [])
    return wins[args.window_index]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--levels", default=None, help="3 / 5 / 7 / null，覆盖 config")
    p.add_argument("--split", choices=["train", "val"], default="val")
    p.add_argument("--window", default=None, help='"<slide> <z> <x> <y>"')
    p.add_argument("--window_index", type=int, default=None)
    p.add_argument("--policy", default="model",
                   help="model | bfs | greedy | random | classifier-descent | <SB3 zip 路径>")
    p.add_argument("--model", default=None)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--deterministic", dest="deterministic", action="store_true", default=True)
    g.add_argument("--stochastic", dest="deterministic", action="store_false")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fps", type=float, default=1.5)
    p.add_argument("--device", default="auto")
    # ---- v0.3.9（任务书 35-B）：以下参数不给时与旧行为相同 ----
    p.add_argument("--side_panel", action="store_true", help="侧栏版式（见文件头）")
    p.add_argument("--thumb_level", default="z_whole",
                   help="侧栏缩略图的 DeepZoom 层：z_whole（默认）/ z_whole+N / 数字")
    p.add_argument("--actions", default=None, help="空格分隔的动作号：按它重放")
    p.add_argument("--max_frames", type=int, default=MAX_FRAMES)
    p.add_argument("--frames_png", default=None, help="起点 / 关键转折 / 终点三帧拼图")
    p.add_argument("--title", default="", help="--side_panel 帧标题里的策略名")
    p.add_argument("--encoder", default=None, help="覆盖 config 的 encoder")
    p.add_argument("--cls_root", default="results/classifiers")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    if args.policy.endswith(".zip"):
        args.policy, args.model = "model", args.policy
    if args.policy not in ("model", "bfs", "greedy", "random", "classifier-descent"):
        p.error(f"--policy {args.policy!r} 不认识")

    t_start = time.perf_counter()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    if args.levels is not None:
        cfg["levels"] = parse_levels(args.levels)
    if args.encoder:
        cfg["encoder"] = args.encoder
    for item in args.set:
        key, _, val = item.partition("=")
        cfg[key.strip()] = yaml.safe_load(val)
    env = build_env(cfg, args.split)
    name, window = choose_window(env, args)
    forced = [int(a) for a in args.actions.split()] if args.actions else None
    if args.policy == "classifier-descent" and forced is None:
        forced = planner_actions(env, args, name, window)
    obs, _ = env.reset(seed=args.seed, options={"slide": name, "window": window})
    env.action_space.seed(args.seed)

    model = policy = None
    if args.policy == "model":
        from stable_baselines3 import PPO
        model = PPO.load(args.model, device=args.device)
        model.set_random_seed(args.seed)
    elif args.policy == "bfs":
        policy = BFSPolicy(env)
    elif args.policy == "greedy":
        policy = GreedyPolicy(env)

    rend = (SideRenderer(env, args.thumb_level, args.title) if args.side_panel
            else Renderer(env))
    frames, t, done, success = [], 0, False, False
    L = env.levels
    kmax = env.z_target - env.window[0]
    tiles, overlap = 1, 0.0
    trail = [tuple(env.agent_pos)]
    while not done and (forced is None or t < len(forced)):
        probs = None
        if model is not None:
            import torch
            with torch.no_grad():
                ot, _ = model.policy.obs_to_tensor(obs)
                probs = model.policy.get_distribution(ot).distribution.probs[0].cpu().numpy()
            a, _ = model.predict(obs, deterministic=args.deterministic)
            a = int(a)
            if forced is not None:
                a = forced[t]
        elif forced is not None:
            a = forced[t]
        elif policy is not None:
            a = int(policy.act(obs))
        else:
            a = int(env.action_space.sample())
        z = int(env.agent_pos[0])
        phi0 = env._phi
        pos0 = tuple(env.agent_pos)
        # 先画当前状态（渲染不改 env），再执行动作
        obs, r, term, trunc, info = env.step(a)
        t += 1
        text = (f"step {t}/{env.max_step} · level {z} (k={z - env.window[0]}/{kmax}"
                f"{'' if L is None else f', L={L}'}) · action {ACTION_NAMES[a]} · "
                f"reward {r:+.3f} · Φ {phi0:+.3f} → {info['phi']:+.3f} · "
                f"overlap {info['overlap']:.3f} (τ={env.tau}) · tiles_viewed {info['tiles_viewed']}")
        # 帧画的是 pos0（动作前）：暂时把 agent_pos 放回去
        cur = list(env.agent_pos)
        env.agent_pos = list(pos0)
        if args.side_panel:
            text = (f"step {t}/{env.max_step} · action {ACTION_NAMES[a]:8s} · "
                    f"reward {r:+.3f} · shaping {info['shaping']:+.3f} · "
                    f"Φ {phi0:+.3f} → {info['phi']:+.3f} · k={z - env.window[0]}/{kmax} · "
                    f"overlap {info['overlap']:.3f} (τ={env.tau}) · tiles {info['tiles_viewed']}")
            frames.append(rend.frame(t - 1, probs, a, text, trail=list(trail)))
        else:
            frames.append(rend.frame(t - 1, probs, a, text))
        env.agent_pos = cur
        trail.append(tuple(cur))
        done = term or trunc
        success = bool(info["is_success"])
        tiles, overlap = info["tiles_viewed"], info["overlap"]
    z = int(env.agent_pos[0])
    final = "SUCCESS" if success else "FAIL (max_step)"
    end_text = (f"end after {t} steps · level {z} · overlap {overlap:.3f} "
                f"(τ={env.tau}) · tiles_viewed {tiles} · {final}")
    if args.side_panel:
        frames.append(rend.frame(t, None, None, end_text, final=final, trail=list(trail)))
    else:
        frames.append(rend.frame(t, None, None, end_text, final=final))
    if args.frames_png:
        zmax = max(int(p[0]) for p in trail)
        key = next(i for i, p in enumerate(trail) if int(p[0]) == zmax)
        key = min(max(key, 1), len(frames) - 2) if len(frames) > 2 else 0
        write_frames_png(args.frames_png, frames, [0, key, len(frames) - 1])
        write_frames_png(os.path.splitext(args.out)[0] + ".frames.png", frames,
                         [0, key, len(frames) - 1], width=None, colors=None)
    if len(frames) > args.max_frames:
        keep = np.unique(np.linspace(0, len(frames) - 1, args.max_frames).round().astype(int))
        frames = [frames[i] for i in keep]

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    import imageio.v2 as imageio
    out = args.out
    try:
        import imageio_ffmpeg  # noqa: F401
        imageio.mimwrite(out, frames, fps=args.fps, codec="libx264", quality=7,
                         macro_block_size=1)
    except Exception as ex:   # ffmpeg 不可用 → gif
        out = os.path.splitext(out)[0] + ".gif"
        print(f"[render] mp4 写失败（{ex!r}），改写 gif")
        imageio.mimwrite(out, frames, duration=1.0 / args.fps)
    if not args.frames_png:      # 旧行为；给了 --frames_png 就不再另存 9 MB 的 npy
        np.save(os.path.splitext(out)[0] + ".frames.npy",
                np.stack([frames[0], frames[len(frames) // 2], frames[-1]]))
    print(f"[render] {name} {window} policy={args.policy} steps={t} success={success} "
          f"frames={len(frames)} -> {out} ({time.perf_counter() - t_start:.1f}s)")
    env.close()


if __name__ == "__main__":
    main()
