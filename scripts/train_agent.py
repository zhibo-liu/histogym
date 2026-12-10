"""训练入口（任务书 29 步骤 3，v0.3.2）：`--algo {ppo, dqn, qrdqn, rppo}`。

env 构建、callback（`WindowEvalCallback`、CSV logger、tiles_viewed / 熵记录）、`_final.zip`
的保存逻辑四个算法共用；`scripts/train_ppo.py` 是 `--algo ppo` 的薄壳（旧命令照旧可用，
PPO 的行为与 v0.3.1 逐项相同）。

配置：`--config` 给环境 + PPO 的 yaml（`configs/ppo_l*.yaml`、`exp_*.yaml`）；
`--algo` 不是 ppo 时再读 `--algo_config`（默认 `configs/algo_<algo>.yaml`），**只放算法特有键**，
合并进 cfg；模型只收该算法的键（`ALGO_KEYS`），PPO 的 n_steps / batch_size / lr 等不会漏给
DQN（后者的 `n_steps` 是 n-step return，意思完全不同）。没写的超参一律 SB3 默认。

算法：
  - ppo   : sb3 `PPO("MultiInputPolicy")`，键同 v0.3.1；
  - dqn   : sb3 `DQN("MultiInputPolicy")`；
  - qrdqn : sb3-contrib `QRDQN("MultiInputPolicy")`（06 §15.3 F10 替换 A2C）；
  - rppo  : sb3-contrib `RecurrentPPO("MultiInputLstmPolicy")`。
DQN / QR-DQN 没有策略熵：进度表里看 `rollout/exploration_rate`（SB3 自带）；
`rollout/policy_entropy`（最近动作的经验分布熵）四个算法都记。评估的 stochastic 口径对
DQN / QR-DQN = ε-greedy（ε = 0.05，`histogym.eval.DQN_STO_EPS`）。

用法:
    CUDA_VISIBLE_DEVICES=0 python scripts/train_agent.py --algo dqn --config configs/ppo_l5.yaml \\
        --total_timesteps 20000 --name 29-smoke-dqn
训练结束（`_final.zip` 存好之后）在 run 目录写 `.done`（benchmark.py 续跑按它判完成）。
"""
import argparse
import csv
import os
import time
import warnings
from collections import deque

import numpy as np
import yaml
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.results_plotter import load_results, ts2xy

from histogym.data.slide_dataset import dataset_for
from histogym.envs.histo_env import HistoEnv
from histogym.eval import EPISODE_FIELDS, evaluate_windows, summarize
from histogym.nets import EXTRACTORS

ALGOS = ("ppo", "dqn", "qrdqn", "rppo")

# 终止 / 奖励 / 窗口 / 观测模式相关的键（04 §5–§8，06 §3、§7），config 里有才传
ENV_KEYS = ("max_step", "success_reward", "step_penalty", "tau",
            "reward_mode", "shaping_weight", "shaping_dist_cap", "gamma_shaping",
            "levels", "target_offset", "obs_size",
            "obs_mode", "feature_root", "encoder", "obs_context",
            "tau_by_class", "start", "bundle_cache",
            # v0.3.5（任务书 32）：消融参数，config 里没有就是 env 默认（旧行为）
            "feature_zero", "shaping_noise_sigma", "random_start", "action_set",
            "terminate_on", "obs_cls", "cls_root",
            # v0.3.8（任务书 34-B）：ram（默认）| mmap
            "feature_store_mode",
            # v0.3.13（任务书 40-C）：1（默认）| 4 = action_set quad 的别名
            "zoom_children")

# 各算法构造函数收的 cfg 键（除 policy_kwargs / seed / verbose 外）
ALGO_KEYS = {
    "ppo": ("learning_rate", "n_steps", "batch_size", "n_epochs", "gamma", "gae_lambda",
            "clip_range"),
    "dqn": ("buffer_size", "learning_starts", "train_freq", "target_update_interval",
            "exploration_fraction", "exploration_initial_eps", "exploration_final_eps",
            "dqn_learning_rate", "dqn_batch_size", "dqn_gamma"),
    "qrdqn": ("buffer_size", "learning_starts", "train_freq", "target_update_interval",
              "exploration_fraction", "exploration_initial_eps", "exploration_final_eps",
              "dqn_learning_rate", "dqn_batch_size", "dqn_gamma"),
    "rppo": ("rppo_n_steps", "rppo_learning_rate", "rppo_batch_size", "rppo_n_epochs"),
}
# algo yaml 里带前缀的键 -> 构造函数参数名（避免与 PPO 的同名键混）
KEY_ALIAS = {"dqn_learning_rate": "learning_rate", "dqn_batch_size": "batch_size",
             "dqn_gamma": "gamma", "rppo_n_steps": "n_steps",
             "rppo_learning_rate": "learning_rate", "rppo_batch_size": "batch_size",
             "rppo_n_epochs": "n_epochs"}


class SaveOnBestTrainingRewardCallback(BaseCallback):
    """每 check_freq 步看一次 Monitor 日志，训练回报创新高就存模型。"""

    def __init__(self, check_freq: int, log_dir: str, save_dir: str, save_name: str, verbose=1):
        super().__init__(verbose)
        self.check_freq = check_freq
        self.log_dir = log_dir
        self.save_path = os.path.join(save_dir, save_name)
        self.best_mean_reward = -np.inf

    def _init_callback(self) -> None:
        os.makedirs(self.log_dir, exist_ok=True)

    def _on_step(self) -> bool:
        if self.n_calls % self.check_freq == 0:
            x, y = ts2xy(load_results(self.log_dir), "timesteps")
            if len(x) > 0:
                mean_reward = np.mean(y[-100:])
                if self.verbose > 0:
                    print(f"Num timesteps: {self.num_timesteps}")
                    print(f"Best mean reward: {self.best_mean_reward:.2f} "
                          f"- Last mean reward per episode: {mean_reward:.2f}")
                if mean_reward > self.best_mean_reward:
                    self.best_mean_reward = mean_reward
                    if self.verbose > 0:
                        print(f"Saving new best model to {self.save_path}.zip")
                    self.model.save(self.save_path)
        return True


class RolloutDiagCallback(BaseCallback):
    """v0.2.7（任务书 22-A）：每 log_freq 步记诊断指标进 progress.csv。

    - `rollout/policy_entropy`：最近 `window` 个动作的**经验分布**熵（上界 ln 7 ≈ 1.95），
      用来看策略有没有过早锁死（06 §9）。与 sb3 的 `train/entropy_loss`（当前策略分布的
      解析熵）不是一回事，两个都留着。DQN / QR-DQN 也记（它们没有解析熵）。
    - `rollout/tiles_viewed_mean`：最近 100 个训练 episode 的 tiles_viewed 均值；
      v0.3.2 起另记 `rollout/tiles_stepped_mean`、`rollout/tiles_observed_mean`（F1）。
    """

    def __init__(self, log_freq: int, window: int, n_actions: int = 7, verbose=0):
        super().__init__(verbose)
        self.log_freq = log_freq
        self.n_actions = n_actions
        self.actions = deque(maxlen=window)

    def _on_step(self) -> bool:
        a = self.locals.get("actions")
        if a is not None:
            self.actions.extend(np.asarray(a).reshape(-1).tolist())
        if self.n_calls % self.log_freq == 0 and self.actions:
            counts = np.bincount(np.asarray(self.actions, dtype=int),
                                 minlength=self.n_actions).astype(float)
            p = counts / counts.sum()
            p = p[p > 0]
            self.logger.record("rollout/policy_entropy", float(-(p * np.log(p)).sum()))
            for key in ("tiles_viewed", "tiles_stepped", "tiles_observed"):
                tv = [ep[key] for ep in self.model.ep_info_buffer if key in ep]
                if tv:
                    self.logger.record(f"rollout/{key}_mean", float(np.mean(tv)))
        return True


class SamplerLogCallback(BaseCallback):
    """v0.3.5（任务书 32-E2）：每 log_freq 步把 WindowSampler 的各 L 抽样比例 / 份额 / 成功率
    追加进 `<log_dir>/sfl_weights.csv`。"""

    def __init__(self, sampler, log_freq: int, out_csv: str, verbose=0):
        super().__init__(verbose)
        self.sampler = sampler
        self.log_freq = log_freq
        self.out_csv = out_csv
        self._header = False

    def _on_step(self) -> bool:
        if self.n_calls % self.log_freq == 0:
            row = {"timesteps": self.num_timesteps}
            row.update(self.sampler.log_row())
            with open(self.out_csv, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(row))
                if not self._header:
                    w.writeheader()
                    self._header = True
                w.writerow(row)
        return True


class SaveAtCallback(BaseCallback):
    """v0.3.8（任务书 34-F）：`save_at: [500000, 1000000]` —— 步数第一次 ≥ 该值的那一步把当前
    权重存成 `<save_dir>/<save_name>_t<N>.zip`（SFL 1.5M 的 500k / 1M 时刻离线评 full 用）。
    config 里没有这个键就不挂（旧行为）。"""

    def __init__(self, save_at, save_dir: str, save_name: str, verbose=0):
        super().__init__(verbose)
        self.pending = sorted(int(t) for t in save_at)
        self.save_dir, self.save_name = save_dir, save_name

    def _on_step(self) -> bool:
        while self.pending and self.num_timesteps >= self.pending[0]:
            t = self.pending.pop(0)
            path = os.path.join(self.save_dir, f"{self.save_name}_t{t}")
            self.model.save(path)
            print(f"[train_agent] save_at {t}: t={self.num_timesteps} -> {path}.zip", flush=True)
        return True


class WindowEvalCallback(BaseCallback):
    """固定窗口表上的评估（06 §3.2、§9，任务书 22-A）。

    起点固定 ⇒ deterministic 时每个 (slide, window) 只有一条轨迹，成功率的分母是**窗口数**。
    stochastic 时每个窗口采 `n_repeat` 条，除成功率外还给 success@k（同一窗口 k 条里
    至少一条成功的窗口比例）。逐 episode 结果追加进 `<log_dir>/<prefix>_episodes.csv`，
    供报告按病灶类别分层。log 前缀 `eval_det/` 或 `eval_sto/`。
    v0.3.2：summarize 多出 success@N / pass^k / partial / tiles_observed 等（F8）。
    """

    def __init__(self, eval_env, prefix: str, deterministic: bool, eval_freq: int,
                 n_repeat: int = 1, out_csv: str = None, verbose=0):
        super().__init__(verbose)
        self.env = eval_env
        self.prefix = prefix
        self.deterministic = deterministic
        self.eval_freq = eval_freq
        self.n_repeat = n_repeat
        self.out_csv = out_csv
        self.windows = list(getattr(eval_env, "eval_windows", None) or [])
        if not self.windows:
            raise ValueError("WindowEvalCallback 需要 eval_env 带 eval_windows 表（06 §3.2）")
        self._fields = EPISODE_FIELDS
        if out_csv:
            with open(out_csv, "w", newline="") as f:
                csv.DictWriter(f, fieldnames=self._fields).writeheader()

    def _run(self, timesteps):
        # 25-B：评估逻辑在 histogym/eval.py，scripts/eval_model.py 调同一段
        rows, per_window = evaluate_windows(self.model, self.env, self.windows,
                                            self.deterministic, self.n_repeat,
                                            timesteps=timesteps)
        if self.out_csv:
            with open(self.out_csv, "a", newline="") as f:
                csv.DictWriter(f, fieldnames=self._fields,
                               extrasaction="ignore").writerows(rows)
        return rows, summarize(rows, per_window, self.n_repeat, max_step=self.env.max_step)

    def _evaluate(self):
        rows, out = self._run(self.num_timesteps)
        for key, v in out.items():
            self.logger.record(f"{self.prefix}/{key}", v)
        if self.verbose:
            print(f"[{self.prefix}] t={self.num_timesteps} "
                  f"success_rate={out['success_rate']:.3f} n={len(rows)}", flush=True)

    def _on_step(self) -> bool:
        if self.eval_freq > 0 and self.n_calls % self.eval_freq == 0:
            self._evaluate()
        return True

    def evaluate_final(self):
        """v0.3.0（任务书 26 §5.4，06 §15.2 E3）：learn() 结束后在**最终**权重上再评一次
        （同一个 evaluate_windows、同参数），记进 progress.csv 的 `eval_final/<det|sto>_*`
        列，逐 episode 追加进同一个 episodes csv（timesteps = 最终步数）。之后才存
        `_final.zip`，于是这一行与 `eval_model.py` 离线评 `_final.zip` 是同一组权重。"""
        rows, out = self._run(self.model.num_timesteps)
        mode = self.prefix.split("_")[-1]          # eval_det -> det
        for key, v in out.items():
            self.model.logger.record(f"eval_final/{mode}_{key}", v)
        print(f"[eval_final/{mode}] t={self.model.num_timesteps} "
              f"success_rate={out['success_rate']:.3f} n={len(rows)}", flush=True)
        return out


def parse_args(default_algo=None):
    p = argparse.ArgumentParser()
    p.add_argument("--algo", choices=ALGOS, default=default_algo or "ppo")
    p.add_argument("--config", type=str, default="configs/ppo_smoke.yaml")
    p.add_argument("--algo_config", type=str, default=None,
                   help="算法特有键的 yaml；默认 configs/algo_<algo>.yaml（ppo 不读）")
    # 任何 config 键都可以用 --key value 覆盖
    p.add_argument("--total_timesteps", type=int, default=None)
    p.add_argument("--n_steps", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--tile_size", type=int, default=None)
    p.add_argument("--reward_mode", type=str, default=None, choices=["sparse", "dense"])
    p.add_argument("--obs_mode", type=str, default=None, choices=["pixel", "feature"])
    p.add_argument("--obs_context", type=str, default=None, choices=["afterstate", "none"],
                   help="none = 去掉 afterstate（pixel 模式必须）")
    p.add_argument("--encoder", type=str, default=None)
    p.add_argument("--levels", type=str, default=None, help="3 / 5 / 7 / null|full")
    p.add_argument("--max_step", type=int, default=None)
    p.add_argument("--eval_freq", type=int, default=None)
    p.add_argument("--learning_rate", type=float, default=None)
    p.add_argument("--ent_coef", type=float, default=None)
    p.add_argument("--name", type=str, default=None,
                   help="run 名字，输出目录是 runs/<date>-<name>/")
    # v0.3.5（任务书 32）
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="覆盖任意 config 键，VALUE 按 yaml 解析（可多次），例 --set step_penalty=0")
    p.add_argument("--init_from", type=str, default=None,
                   help="从这个 zip 载入策略与优化器参数后再训练（课程接力，32-E1）")
    return p.parse_args()


def load_config(args):
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    if args.algo != "ppo":
        path = args.algo_config or os.path.join("configs", f"algo_{args.algo}.yaml")
        with open(path) as f:
            algo_cfg = yaml.safe_load(f) or {}
        cfg.update(algo_cfg)
    for k, v in vars(args).items():
        if k in ("config", "algo_config", "levels", "obs_context", "set") or v is None:
            continue
        cfg[k] = v
    for item in args.set:
        key, _, val = item.partition("=")
        cfg[key.strip()] = yaml.safe_load(val)
    if args.levels is not None:
        cfg["levels"] = None if args.levels in ("null", "full", "None") else int(args.levels)
    if args.obs_context is not None:
        if args.obs_context == "none":
            cfg.pop("obs_context", None)
        else:
            cfg["obs_context"] = args.obs_context
    # v0.2.8（任务书 23-C）：评估按固定窗口表的窗口数（22-A 起），n_eval_episodes 已无人读
    if cfg.pop("n_eval_episodes", None) is not None:
        warnings.warn("config 键 n_eval_episodes 已作废（评估按 eval_windows 的窗口数），忽略")
    cfg["algo"] = args.algo
    return cfg


def build_envs(cfg, log_dir):
    """-> (train env（Monitor 包好）, eval_env_det, eval_env_sto)；与 v0.3.1 train_ppo 相同。"""
    env_kwargs = {k: cfg[k] for k in ENV_KEYS if k in cfg}
    # v0.2.7：训练 env 从可解窗口表随机抽窗口，eval env 按固定评估窗口表轮询（06 §3.2）
    train_kwargs = dict(env_kwargs)
    if cfg.get("windows_csv"):
        train_kwargs["windows_csv"] = cfg["windows_csv"]
    eval_kwargs = dict(env_kwargs)
    if cfg.get("eval_windows"):
        eval_kwargs["eval_windows"] = cfg["eval_windows"]
    if "data_root" in cfg:
        # 多 slide：config 没有 img_path/xml_path，走 SlideDataset（split_csv 优先）
        train_ds = dataset_for(cfg, "train")
        img_path, xml_path = train_ds[0]
        if cfg.get("sfl"):
            # v0.3.5（任务书 32-E2）：SFL 可学习性采样——训练 reset 由 WindowSampler 定
            # (slide, L, window)，八档 L 的可解窗口都在池里；max_step 按 L 查表
            from histogym.curriculum import WindowSampler
            from histogym.data.windows import load_windows_csv, parse_levels
            sfl = dict(cfg["sfl"]) if isinstance(cfg["sfl"], dict) else {}
            train_kwargs["window_sampler"] = WindowSampler(
                load_windows_csv(cfg["windows_csv"]), slides=train_ds.names,
                # v0.3.8（任务书 34-F）：sfl.levels 给了就只留这些档（窗口表 34-C 起多了
                # L=2 的行；34-F 要与 32 的八档 3…9 + full 同池）。不给 = 表里全部档（旧行为）
                levels=([parse_levels(v) for v in sfl["levels"]] if sfl.get("levels") else None),
                k=int(sfl.get("k", 8)), mix=float(sfl.get("mix", 0.0)),
                auto_mix=sfl.get("auto_mix", 0.05))
            train_kwargs["max_step_by_levels"] = {
                parse_levels(k): int(v) for k, v in (cfg.get("max_step_by_levels") or {}).items()}
            train_kwargs.pop("windows_csv", None)
        env = HistoEnv(img_path, xml_path, cfg["tile_size"], cfg["result_path"],
                       verbose=cfg.get("verbose", 1), slides=list(train_ds),
                       labels=train_ds.labels, **train_kwargs)
    else:
        env = HistoEnv(cfg["img_path"], cfg["xml_path"], cfg["tile_size"],
                       cfg["result_path"], verbose=cfg.get("verbose", 1),
                       **env_kwargs)
    # info_keywords：monitor.csv 每个 episode 记下 slide 名（04 §2.6）、
    # tiles_viewed 与窗口（06 §9，任务书 22-A）；v0.3.2 加 tiles_stepped / tiles_observed
    env = Monitor(env, log_dir, info_keywords=("slide", "tiles_viewed", "window",
                                               "tiles_stepped", "tiles_observed"))

    # v0.2.7（任务书 22-A）：两个口径各建一个 eval env，互不打扰轮询状态
    eval_env_det = eval_env_sto = None
    val_ds = dataset_for(cfg, "val") if "data_root" in cfg else None
    if val_ds is not None:
        v_img, v_xml = val_ds[0]
        eval_env_det = HistoEnv(v_img, v_xml, cfg["tile_size"], cfg["result_path"],
                                verbose=0, slides=list(val_ds), labels=val_ds.labels,
                                **eval_kwargs)
        eval_env_sto = HistoEnv(v_img, v_xml, cfg["tile_size"], cfg["result_path"],
                                verbose=0, slides=list(val_ds), labels=val_ds.labels,
                                **eval_kwargs)
        # 28-B：det / sto 两个 eval env 共用一个 FeatureStore（只读缓存，同一组 h5，
        # 结果逐位不变）——每个 run 少一份 val 特征的内存。
        if eval_env_det.feature_store is not None:
            eval_env_sto.feature_store.close()
            eval_env_sto.feature_store = eval_env_det.feature_store
    return env, eval_env_det, eval_env_sto


def build_model(cfg, env):
    """按 cfg["algo"] 建模型；只传 ALGO_KEYS 里的键，其余 SB3 默认。"""
    algo = cfg["algo"]
    # 28-A / 28-F：`policy_kwargs`（如 {net_arch: [256, 256]}）从 config 读；
    # `features_extractor: simba` 换成 histogym.nets 的 SimBa 头（只存档对照用，PPO）。
    policy_kwargs = dict(cfg.get("policy_kwargs") or {})
    if cfg.get("features_extractor"):
        policy_kwargs["features_extractor_class"] = EXTRACTORS[cfg["features_extractor"]]
        policy_kwargs["features_extractor_kwargs"] = dict(cfg.get("features_extractor_kwargs") or {})
    common = dict(verbose=cfg.get("verbose", 1), seed=cfg.get("seed"),
                  policy_kwargs=policy_kwargs or None)
    if algo == "ppo":
        # Dict 观测 {image, pos} / {feature, pos}：MultiInputPolicy 自带 CombinedExtractor
        # （image 走 NatureCNN，feature / pos 走 flatten；04 §4.2、§8.4）
        return PPO("MultiInputPolicy", env,
                   ent_coef=float(cfg.get("ent_coef", 0.0)),
                   learning_rate=cfg["learning_rate"],
                   n_steps=cfg["n_steps"],
                   batch_size=cfg["batch_size"],
                   n_epochs=cfg["n_epochs"],
                   gamma=cfg["gamma"],
                   gae_lambda=cfg["gae_lambda"],
                   clip_range=cfg["clip_range"], **common)
    kw = {KEY_ALIAS.get(k, k): cfg[k] for k in ALGO_KEYS[algo] if k in cfg}
    if algo == "dqn":
        return DQN("MultiInputPolicy", env, **kw, **common)
    if algo == "qrdqn":
        from sb3_contrib import QRDQN
        return QRDQN("MultiInputPolicy", env, **kw, **common)
    if algo == "rppo":
        from sb3_contrib import RecurrentPPO
        return RecurrentPPO("MultiInputLstmPolicy", env, **kw, **common)
    raise ValueError(algo)


def algo_of_zip(path):
    """zip 里 `data` 的 policy_class.__module__ -> "ppo" | "dqn" | "qrdqn" | "rppo"。"""
    import json
    import zipfile
    with zipfile.ZipFile(path) as z:
        data = json.loads(z.read("data").decode())
    mod = str((data.get("policy_class") or {}).get("__module__", ""))
    if "recurrent" in mod:
        return "rppo"
    if "qrdqn" in mod:
        return "qrdqn"
    if "dqn" in mod:
        return "dqn"
    return "ppo"


def load_model(path, device="auto"):
    """按 zip 里存的策略类载入四种模型之一（eval_model.py / benchmark.py 用）。"""
    algo = algo_of_zip(path)
    if algo == "rppo":
        from sb3_contrib import RecurrentPPO as cls
    elif algo == "qrdqn":
        from sb3_contrib import QRDQN as cls
    elif algo == "dqn":
        cls = DQN
    else:
        cls = PPO
    return cls.load(path, device=device)


def main(default_algo=None):
    args = parse_args(default_algo)
    cfg = load_config(args)
    print("config:", cfg)

    run_name = cfg.get("name") or os.path.splitext(os.path.basename(args.config))[0]
    run_dir = os.path.join("runs", f"{time.strftime('%Y-%m-%d-%H%M')}-{run_name}")
    os.makedirs(run_dir, exist_ok=False)
    log_dir = os.path.join(run_dir, "log")
    checkpoint_dir = os.path.join(run_dir, "checkpoint")
    for d in (log_dir, checkpoint_dir, cfg["result_path"]):
        os.makedirs(d, exist_ok=True)
    print("run_dir:", run_dir)
    with open(os.path.join(run_dir, "config.yaml"), "w") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)

    env, eval_env_det, eval_env_sto = build_envs(cfg, log_dir)

    algo = cfg["algo"]
    # 保存名：PPO 与 v0.3.1 相同（historl_ppo_...），其他算法换前缀
    save_name = "historl_%s_obs_size_%s_timesteps_%s" % (
        algo, cfg["tile_size"], cfg["total_timesteps"])
    callback = SaveOnBestTrainingRewardCallback(
        check_freq=cfg["check_freq"], log_dir=log_dir, save_dir=checkpoint_dir,
        save_name=save_name)
    eval_freq = cfg.get("eval_freq", 10_000)
    diag_window = cfg.get("n_steps", 128) if algo == "ppo" else 128
    callbacks = [callback, RolloutDiagCallback(log_freq=eval_freq, window=diag_window,
                                               n_actions=int(env.action_space.n))]
    if cfg.get("save_at"):
        callbacks.append(SaveAtCallback(cfg["save_at"], checkpoint_dir, save_name))
    sampler = env.unwrapped.window_sampler
    if sampler is not None:
        callbacks.append(SamplerLogCallback(sampler, log_freq=int(cfg.get("sfl_log_freq", 10_000)),
                                            out_csv=os.path.join(log_dir, "sfl_weights.csv")))
        print(f"[train_agent] SFL window pool: {len(sampler.items)} windows, "
              f"tiers {[sampler.tier_name(t) for t in sampler.tiers]}", flush=True)
    if eval_env_det is not None:
        n_rep = int(cfg.get("eval_repeat_sto", 8))
        for e in (eval_env_det, eval_env_sto):
            e.reset(seed=cfg.get("seed"))
        callbacks.append(WindowEvalCallback(
            eval_env_det, prefix="eval_det", deterministic=True, eval_freq=eval_freq,
            n_repeat=1, out_csv=os.path.join(log_dir, "eval_det_episodes.csv"),
            verbose=cfg.get("verbose", 1)))
        callbacks.append(WindowEvalCallback(
            eval_env_sto, prefix="eval_sto", deterministic=False, eval_freq=eval_freq,
            n_repeat=n_rep, out_csv=os.path.join(log_dir, "eval_sto_episodes.csv"),
            verbose=cfg.get("verbose", 1)))

    model = build_model(cfg, env)
    if cfg.get("init_from"):
        # v0.3.5（任务书 32-E1）：课程接力——策略与优化器参数接上一段的 _final.zip；
        # 观测空间与 L 无关（pos 按窗口归一化），接不上会在这里抛错（任务书 32 §3 #3）
        model.set_parameters(cfg["init_from"], exact_match=True)
        print(f"[train_agent] init_from {cfg['init_from']}", flush=True)
    model.set_logger(configure(log_dir, ["stdout", "csv", "tensorboard"]))

    t0 = time.perf_counter()
    model.learn(total_timesteps=cfg["total_timesteps"], callback=callbacks)
    dt = time.perf_counter() - t0
    print(f"[train_agent] {algo} total wall time: {dt:.1f}s "
          f"({cfg['total_timesteps'] / dt:.2f} steps/s overall)")
    # v0.3.0（任务书 26 §5.4，06 §15.2 E3）：learn() 实际停在 n_steps 的整数倍
    # （如 500,096），callback 最后一次评估在 eval_freq 的整数倍（500,000）——两者不是
    # 同一组权重。这里在最终权重上用同一段 evaluate_windows 再评一次（det + sto×n），
    # 写进 progress.csv 最后一行（eval_final/* 列），**然后**存 _final.zip。
    finals = [c for c in callbacks if isinstance(c, WindowEvalCallback)]
    if finals:
        for c in finals:
            c.evaluate_final()
        model.logger.record("eval_final/timesteps", model.num_timesteps)
        model.logger.record("time/total_timesteps", model.num_timesteps)
        model.logger.record("time/train_seconds", dt)
        model.logger.dump(step=model.num_timesteps)
    model.save(os.path.join(checkpoint_dir, save_name + "_final"))
    try:
        import torch
        if torch.cuda.is_available():
            print(f"[train_agent] cuda max_memory_allocated "
                  f"{torch.cuda.max_memory_allocated() / 2**20:.1f} MiB", flush=True)
    except Exception:  # noqa: BLE001 —— 只是日志
        pass
    with open(os.path.join(run_dir, ".done"), "w") as f:
        f.write(f"{time.strftime('%F %T')} timesteps={model.num_timesteps} "
                f"train_seconds={dt:.1f}\n")


if __name__ == "__main__":
    main()
