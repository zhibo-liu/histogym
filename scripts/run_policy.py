"""
在 config 的 train / val slide 上跑参照策略（greedy / bfs / random），输出每个 episode 的
步数、return、是否成功（docs/tasks/15-termination.md 步骤 1、3；06 §6）。

用法:
    python scripts/run_policy.py --config configs/ppo_multi.yaml --policy greedy \\
        --episodes 1 --split train --out <csv>
    python scripts/run_policy.py --config configs/ppo_multi.yaml --policy bfs \\
        --episodes 1 --split train --out <csv>
    python scripts/run_policy.py --config configs/ppo_multi.yaml --policy random \\
        --episodes 100 --split train --out <csv>

每张 slide 单独建一个单 slide 的 HistoEnv（reset 不再随机抽 slide），跑 N 个 episode。
success 以 env 的 `info["is_success"]` 为准；另外对 env 还没有终止条件的版本兼容：
`z == z_target and overlap ≥ tau` 也算成功。episode 在首次成功（或 terminated /
truncated）时结束，`steps` 就是首次成功的步数。

CSV 列：slide, split, episode, steps, return, success, n_shaping_nonneg
（n_shaping_nonneg：本 episode 里 info["shaping"] ≥ 0 的步数，v0.2.3 起；
 `--reward_mode` 可覆盖 config 的 reward_mode）
v0.2.4 起：`--levels 3|5|7|null` 覆盖 config 的 levels；CSV 多 levels, z_target, tau 三列。
v0.2.7 起：`levels` 是窗口 L（06 §3.1）。`--eval_windows <csv>` 按固定评估窗口表逐条跑
（一行一个 episode，slide 和窗口都由表定）；不给就每张 slide 各跑 --episodes 个
（窗口来自 `--windows_csv` 的可解窗口表，没有就整张切片的根 tile）。
v0.2.7 起：CSV 多 tiles_viewed 列（06 §9）；`--repeat N` 把每个评估窗口跑 N 条
（random 的 8 条/窗口）。
v0.2.6 起：`oracle` 改名 `greedy`（旧名仍接受）；新增 `bfs`（transition 图上的最短路，
06 §6 的上界），CSV 多 bfs_states_expanded, bfs_states_seen, bfs_seconds, bfs_plan_len
四列（非 bfs 策略留空）。`--bfs_max_states` 覆盖 BFSPolicy 的 500k 状态上限。
v0.3.7（任务书 31）：`--policy llm --provider <qwen|deepseek|kimi|minimax>`——VLM 当策略
（`histogym/policies/llm_policy.py`；pixel 取图，密钥从环境变量读，先 source keys.env）；
`--interface step|jump`、`--prompt`、`--layout`、`--temperature`。批量并发评估用
`scripts/run_vlm.py`，这里是单线程的同一条策略。
"""

import argparse
import csv
import os

import numpy as np
import yaml

from histogym.data.slide_dataset import dataset_for
from histogym.data.windows import load_windows_csv
from histogym.envs.histo_env import HistoEnv
from histogym.policies import BFSPolicy, GreedyPolicy


def trajectory_steps(*a, **kw):
    """scripts/eval_model.py 的同名函数（延迟 import：eval_model 要 sb3）。"""
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from eval_model import trajectory_steps as f
    return f(*a, **kw)

# --policy bfs 才有值的 CSV 列
BFS_COLS = ("bfs_states_expanded", "bfs_states_seen", "bfs_seconds", "bfs_plan_len")

# config 里有就传给 HistoEnv 的键
ENV_KEYS = ("max_step", "success_reward", "step_penalty", "tau",
            "reward_mode", "shaping_weight", "shaping_dist_cap", "gamma_shaping",
            "levels", "target_offset", "obs_size", "windows_csv",
            # v0.2.8：obs_context=afterstate 只允许 feature 模式，观测相关的键一起传
            "obs_mode", "feature_root", "encoder", "obs_context",
            "tau_by_class", "start", "bundle_cache",
            # v0.3.5（任务书 32）
            "feature_zero", "shaping_noise_sigma", "random_start", "action_set",
            "terminate_on",
            # v0.3.8（任务书 34-B）：ram（默认）| mmap
            "feature_store_mode",
            # v0.3.13（任务书 40-C）：1（默认）| 4 = action_set quad 的别名
            "zoom_children")


def make_env(cfg, img_path, xml_path, overrides, labels=None):
    kwargs = {k: cfg[k] for k in ENV_KEYS if k in cfg}
    kwargs.update({k: v for k, v in overrides.items() if v is not None})
    # v0.2.8：--tau 显式给了单值就不再按类取 τ
    if overrides.get("tau") is not None:
        kwargs.pop("tau_by_class", None)
    return HistoEnv(img_path, xml_path, cfg["tile_size"], cfg["result_path"],
                    verbose=0, slides=[(img_path, xml_path)], labels=labels, **kwargs)


def make_policy(env, policy_name, bfs_max_states=None):
    if policy_name in ("greedy", "oracle"):
        return GreedyPolicy(env)
    if policy_name == "bfs":
        return BFSPolicy(env, max_states=bfs_max_states)
    return None  # random


# v0.3.2（任务书 29）：自己驱动整条 episode 的参照策略（run(env, window) -> dict）
PLANNERS = ("exhaustive", "classifier-descent", "surprise-scan", "abmil",
            # v0.3.11（任务书 37-A）
            "exhaustive-level", "classifier-beam")
# planner 返回值里原样进 CSV 的附加列（37-A）
PLANNER_COLS = ("k_eff", "n_scored_level", "candidates_tried", "over_budget",
                "picks", "first_pick_success", "beam_final",
                # v0.3.7（任务书 31）：llm
                "partial", "n_calls", "tokens_in", "tokens_cached", "tokens_out", "usd",
                "n_illegal", "n_illegal_jump", "n_refused", "error", "latency_mean", "why")


def make_planner(env, args):
    if args.policy == "llm":
        from histogym.policies.llm_policy import LLMPolicy, VLMClient
        if getattr(args, "_vlm_client", None) is None:      # 一次运行共用一个客户端 / 缓存
            args._vlm_client = VLMClient(args.provider)
        return LLMPolicy(args._vlm_client, args.interface, args.prompt, args.layout,
                         args.temperature)
    store = env.feature_store
    if args.policy == "exhaustive":
        from histogym.policies.classifiers import model_path
        from histogym.policies.exhaustive import ExhaustivePolicy
        return ExhaustivePolicy(model_path(args.cls_root, args.encoder, "tile"), store)
    if args.policy == "classifier-descent":
        from histogym.policies.classifier_descent import ClassifierDescentPolicy
        return ClassifierDescentPolicy(args.cls_root, args.encoder, store)
    if args.policy == "exhaustive-level":
        from histogym.policies.exhaustive_level import ExhaustiveLevelPolicy
        return ExhaustiveLevelPolicy(args.cls_root, args.encoder, store, k=args.k,
                                     budget=args.tile_budget)
    if args.policy == "classifier-beam":
        from histogym.policies.classifier_beam import ClassifierBeamPolicy
        return ClassifierBeamPolicy(args.cls_root, args.encoder, store, beam=args.beam)
    if args.policy == "surprise-scan":
        from histogym.policies.surprise_scan import SurpriseScanPolicy
        return SurpriseScanPolicy(store, lam=args.lam, seed=args.seed)
    if args.policy == "abmil":
        from histogym.policies.abmil import AbmilPolicy
        return AbmilPolicy(args.abmil_model, store, k=args.k)
    raise ValueError(args.policy)


def run_planner(env, planner, window, trace=None):
    """trace（v0.3.9，任务书 35-B）：给一个 dict 就把逐步 positions / actions / rewards /
    overlaps / shapings / phis 记进去——临时包一层 env.step（planner 自己驱动 episode，
    没有别的钩子），跑完还原；不给时与旧行为逐位相同。"""
    import time
    base = env.unwrapped if hasattr(env, "unwrapped") else env
    if trace is not None:
        trace.update({"positions": None, "actions": [], "rewards": [],
                      "overlaps": [], "shapings": [], "phis": []})
        orig_step, orig_reset = base.step, base.reset

        def reset(*a, **kw):
            out = orig_reset(*a, **kw)
            trace["positions"] = [tuple(base.agent_pos)]
            for k in ("actions", "rewards", "overlaps", "shapings", "phis"):
                trace[k] = []
            return out

        def step(a):
            out = orig_step(a)
            info = out[4]
            trace["positions"].append(tuple(info["pos"]))
            trace["actions"].append(int(a))
            trace["rewards"].append(float(out[1]))
            trace["overlaps"].append(float(info["overlap"]))
            trace["shapings"].append(float(info.get("shaping", 0.0)))
            trace["phis"].append(float(info.get("phi", 0.0)))
            return out

        base.step, base.reset = step, reset
    t0 = time.perf_counter()
    try:
        out = planner.run(env, window)
    finally:
        if trace is not None:
            del base.step, base.reset       # 去掉实例属性，回到类方法
    out["seconds"] = time.perf_counter() - t0
    return out


def traj_record(policy, split, name, env, ep, label, success, trace):
    return {"run": policy, "split": split, "mode": "ref", "slide": name,
            "window": "%d %d %d" % tuple(env.window), "rep": ep, "label": label,
            "success": int(success), "levels": env.levels,
            "start": list(map(float, trace["positions"][0])),
            "steps": trajectory_steps(trace["positions"], trace["actions"], trace["rewards"],
                                      trace["overlaps"], trace["shapings"], trace["phis"],
                                      z_s=env.window[0])}


def run_episode(env, policy_name, seed, bfs_max_states=None, window=None, trace=None):
    """trace（v0.3.8，任务书 34-A）：给一个 dict 就把逐步 positions / actions / rewards /
    overlaps / shapings / phis 记进去（--trajectories 用），不影响任何返回值。"""
    obs, info = env.reset(seed=seed, options={"window": window} if window else None)
    if trace is not None:
        trace.update({"positions": [tuple(env.agent_pos)], "actions": [], "rewards": [],
                      "overlaps": [], "shapings": [], "phis": []})
    tau = env.tau   # v0.2.8：reset 之后取（tau_by_class 时随 slide 变）
    env.action_space.seed(seed)
    policy = make_policy(env, policy_name, bfs_max_states)
    ret, steps, success, n_nonneg, tiles = 0.0, 0, False, 0, 1
    tiles_obs = 1
    while True:
        a = policy.act(obs) if policy is not None else int(env.action_space.sample())
        obs, r, term, trunc, info = env.step(a)
        ret += float(r)
        steps += 1
        if trace is not None:
            trace["positions"].append(tuple(info["pos"]))
            trace["actions"].append(int(a))
            trace["rewards"].append(float(r))
            trace["overlaps"].append(float(info["overlap"]))
            trace["shapings"].append(float(info.get("shaping", 0.0)))
            trace["phis"].append(float(info.get("phi", 0.0)))
        n_nonneg += int(info.get("shaping", 0.0) >= 0)
        tiles = int(info.get("tiles_viewed", 0))
        tiles_obs = int(info.get("tiles_observed", tiles))   # v0.3.2（F1）
        z = info["pos"][0]
        success = bool(info.get("is_success")) or (
            env.terminate_on == "touch" and z == env.z_target and info["overlap"] >= tau)
        if success or term or trunc:
            extra = {}
            if policy_name == "bfs":
                extra = {"bfs_states_expanded": policy.states_expanded,
                         "bfs_states_seen": policy.states_seen,
                         "bfs_seconds": round(policy.seconds, 3),
                         "bfs_plan_len": policy.plan_len}
            extra["tiles_observed"] = tiles_obs
            return steps, ret, success, n_nonneg, tiles, extra


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/ppo_l5.yaml")
    p.add_argument("--split_csv", default=None, help="覆盖 config 的 split_csv")
    p.add_argument("--data_root", default=None, help="覆盖 config 的 data_root（v0.3.0，c17-eval 用）")
    p.add_argument("--policy", choices=["greedy", "oracle", "bfs", "random", "llm"]
                   + list(PLANNERS),
                   required=True, help="oracle 是 greedy 的旧名（v0.2.6 改名，仍接受）；"
                   "exhaustive / classifier-descent / surprise-scan / abmil 见任务书 29")
    p.add_argument("--encoder", default=None,
                   help="覆盖 config 的 encoder（v0.3.2 的参照策略按它查特征与分类器）")
    p.add_argument("--cls_root", default="results/classifiers",
                   help="exhaustive / classifier-descent 的分类器目录（train_classifiers.py）")
    p.add_argument("--lam", type=float, default=2.0, help="surprise-scan 的阈值 μ + λσ")
    p.add_argument("--abmil_model", default=None, help="abmil 的模型文件（train_abmil.py）")
    p.add_argument("--k", type=int, default=5,
                   help="abmil@k 的 top-k；exhaustive-level 的 k（在 z_target − k 层穷举，37-A）")
    p.add_argument("--beam", type=int, default=4, help="classifier-beam 的束宽 b（37-A）")
    p.add_argument("--tile_budget", type=int, default=2000,
                   help="exhaustive-level 重试的 tiles_observed 上限（37-A）")
    p.add_argument("--provider", default=None, help="llm 的 provider（任务书 31）")
    p.add_argument("--interface", choices=["step", "jump"], default="step")
    p.add_argument("--prompt", default="navigate-7")
    p.add_argument("--layout", choices=["separate", "montage"], default=None)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--episodes", type=int, default=1)
    p.add_argument("--repeat", type=int, default=1,
                   help="每个评估窗口重复跑几条（random 用 8，确定性策略用 1）")
    p.add_argument("--split", choices=["train", "val", "all"], default="all")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tau", type=float, default=None,
                   help="成功阈值；默认 config 的 tau，没有就用 env 默认 0.25")
    p.add_argument("--eval_windows", default=None,
                   help="固定评估窗口表 csv（给了就按表逐条跑，覆盖 --episodes）")
    p.add_argument("--windows_csv", default=None, help="可解窗口表 csv（随机抽窗口）")
    p.add_argument("--levels", default=None,
                   help="3 / 5 / 7 / null，覆盖 config 的 levels")
    p.add_argument("--max_step", type=int, default=None, help="覆盖 config 的 max_step")
    p.add_argument("--reward_mode", choices=["sparse", "dense"], default=None,
                   help="覆盖 config 的 reward_mode")
    p.add_argument("--bfs_max_states", type=int, default=None,
                   help="BFSPolicy 的状态上限，默认 BFSPolicy.MAX_STATES = 500k")
    p.add_argument("--obs_mode", choices=["pixel", "feature"], default=None,
                   help="覆盖 config 的 obs_mode（参照策略不看观测；pixel 不需要特征缓存，"
                        "同时去掉 obs_context）。v0.3.0")
    p.add_argument("--action_set", choices=["seven", "quad"], default=None,
                   help="覆盖 config 的 action_set（v0.3.5，任务书 32-H）")
    p.add_argument("--terminate_on", choices=["touch", "declare"], default=None,
                   help="覆盖 config 的 terminate_on（v0.3.5，任务书 32-I）")
    p.add_argument("--trajectories", default=None,
                   help="逐步轨迹 JSONL（v0.3.8，任务书 34-A；格式同 eval_model.py "
                        "--trajectories；v0.3.9 起参照策略 exhaustive / "
                        "classifier-descent / surprise-scan / abmil 也记）")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="覆盖任意 config 键（yaml 解析，可多次；v0.3.9，同 eval_model --set）")
    p.add_argument("--out", required=True, help="输出 CSV 路径")
    args = p.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    for item in args.set:
        key, _, val = item.partition("=")
        cfg[key.strip()] = yaml.safe_load(val)
    overrides = {"max_step": args.max_step, "reward_mode": args.reward_mode, "tau": args.tau,
                 "action_set": args.action_set, "terminate_on": args.terminate_on}
    if args.levels is not None:  # levels=None 本身是合法值，直接写回 cfg
        cfg["levels"] = None if args.levels in ("null", "full") else int(args.levels)
    if args.obs_mode is not None:
        cfg["obs_mode"] = args.obs_mode
        if args.obs_mode == "pixel":
            cfg.pop("obs_context", None)

    # v0.3.2（任务书 29 §5 F1）：参照策略不看观测，也不开 afterstate——它们「只脚踩」，
    # tiles_observed = tiles_stepped
    if args.policy in ("greedy", "oracle", "bfs", "random") + PLANNERS:
        cfg.pop("obs_context", None)
    if args.encoder:
        cfg["encoder"] = args.encoder
    if args.policy in PLANNERS:
        cfg["obs_mode"] = "feature"     # 参照策略按 env 的 FeatureStore 查特征
    if args.policy == "llm":            # v0.3.7：VLM 直接看像素，不需要特征缓存
        if not args.provider:
            p.error("--policy llm 需要 --provider")
        cfg["obs_mode"] = "pixel"
        cfg.pop("obs_context", None)
    self_driven = PLANNERS + ("llm",)
    if args.split_csv:
        cfg["split_csv"] = args.split_csv
    if args.data_root:
        cfg["data_root"] = args.data_root
    if args.windows_csv:
        cfg["windows_csv"] = args.windows_csv
    eval_table = load_windows_csv(args.eval_windows) if args.eval_windows else None

    splits = ["train", "val"] if args.split == "all" else [args.split]
    rows, trajs = [], []
    for split in splits:
        ds = dataset_for(cfg, split)
        if ds is None:
            continue
        for name, (img_path, xml_path) in zip(ds.names, ds):
            env = make_env(cfg, img_path, xml_path, overrides, labels=ds.labels)
            if eval_table is not None:
                windows = eval_table.get(name, {}).get(env.levels, [])
            else:
                windows = [None] * args.episodes
            windows = [w for w in windows for _ in range(args.repeat)]
            planner = make_planner(env, args) if args.policy in self_driven else None
            for ep, w in enumerate(windows):
                if planner is not None:
                    if w is None:
                        w = env._default_window()
                    trace = {} if args.trajectories else None
                    out = run_planner(env, planner, w, trace)
                    steps, ret, success = out["steps"], out["return"], out["success"]
                    if trace is not None:
                        trajs.append(traj_record(args.policy, split, name, env, ep,
                                                 ds.label(name) or "", success, trace))
                    n_nonneg, tiles = 0, out["tiles_stepped"]
                    extra = {"tiles_observed": out["tiles_observed"],
                             "seconds": round(out["seconds"], 4)}
                    if "whys" in out:
                        out["why"] = " | ".join(out["whys"])
                    extra.update({c: out[c] for c in PLANNER_COLS if c in out})
                else:
                    trace = {} if args.trajectories else None
                    steps, ret, success, n_nonneg, tiles, extra = run_episode(
                        env, args.policy, args.seed + ep, args.bfs_max_states, w, trace)
                    if trace is not None:
                        trajs.append(traj_record(args.policy, split, name, env, ep,
                                                 ds.label(name) or "", success, trace))
                row = {"slide": name, "split": split, "label": ds.label(name) or "",
                       "levels": env.levels,
                       "z_target": env.z_target, "tau": env.tau, "episode": ep,
                       "window": "" if w is None else "%d %d %d" % tuple(env.window),
                       "steps": steps, "return": round(ret, 6),
                       "success": int(success), "n_shaping_nonneg": n_nonneg,
                       "tiles_viewed": tiles, "tiles_stepped": tiles}
                row.update({k: "" for k in BFS_COLS})
                row.update(extra)
                rows.append(row)
            if not windows:
                print(f"{split:5s} {name}: 评估窗口表里没有 levels={env.levels} 的窗口，跳过",
                      flush=True)
                env.close()
                continue
            tau = env.tau
            env.close()
            sub = [r for r in rows if r["slide"] == name]
            print(f"{split:5s} {name}: success {np.mean([r['success'] for r in sub]):.2f}"
                  f"  steps mean {np.mean([r['steps'] for r in sub]):.1f}"
                  f"  return mean {np.mean([r['return'] for r in sub]):.3f}", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["slide", "split", "label", "levels", "z_target", "tau",
                                          "episode", "window", "steps",
                                          "return", "success", "n_shaping_nonneg",
                                          "tiles_viewed", "tiles_stepped",
                                          "tiles_observed", "seconds"]
                                         + list(BFS_COLS)
                                         + [c for c in PLANNER_COLS
                                            if any(c in r for r in rows)],
                                extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    if args.trajectories:
        import json
        os.makedirs(os.path.dirname(os.path.abspath(args.trajectories)), exist_ok=True)
        with open(args.trajectories, "w") as f:
            for t in trajs:
                f.write(json.dumps(t) + "\n")
        print("wrote", args.trajectories)

    frac = sum(r["n_shaping_nonneg"] for r in rows) / sum(r["steps"] for r in rows)
    print(f"[{args.policy}] reward_mode={env.reward_mode} shaping>=0 frac={frac:.3f}")
    print(f"[{args.policy}] tau(last slide)={tau} episodes={len(rows)} "
          f"success_rate={np.mean([r['success'] for r in rows]):.3f} "
          f"steps_mean={np.mean([r['steps'] for r in rows]):.1f} "
          f"return_mean={np.mean([r['return'] for r in rows]):.3f}")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
