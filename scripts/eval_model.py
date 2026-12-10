"""
离线评估一个训好的模型（任务书 25-B；v0.3.2 起 PPO / DQN / QR-DQN / RecurrentPPO 都行，
按 zip 里的策略类自动选，`train_agent.load_model`）：固定评估窗口表上逐 episode 输出。

评估逻辑与训练时的 `WindowEvalCallback` 是同一段代码（`histogym.eval.evaluate_windows`）；
env 的构造与 `scripts/train_ppo.py` 的 eval env 相同（config 的环境键 + eval_windows），
只是 `--split train` 时名单换成 train 切片（固定窗口表的 train 行）。

用法:
    CUDA_VISIBLE_DEVICES=1 python scripts/eval_model.py --config configs/exp_m1b_l5.yaml \\
        --model runs/<run>/checkpoint/<name>_final.zip --split val \\
        --eval_windows splits/mini32-eval-windows.csv --levels 5 --stochastic --repeat 8 \\
        --seed 0 --run m1b-l5-s0 --out <csv>

输出列 = m1-rerun2 的 `eval-*-final-episodes.csv`
（timesteps, slide, window, rep, success, steps, return, tiles_viewed, run, levels, key,
label, bfs_steps）+ `split`, `mode`, `actions`（空格分隔的动作号）, `positions`
（`z,x,y` 用 `;` 分隔，含起点）。
v0.3.2（任务书 29 §5 F8 / F15 / F17）：多 `tiles_stepped, tiles_observed, partial, seconds,
policy_seconds, env_seconds, max_step` 列；`--max_step_mult {1,2,4}`、`--sticky_eps 0.05`
（det 口径下的 sticky det，mode 列记 `sticky`）、`--trajectories <jsonl>`。
"""

import argparse
import csv
import os
import time

import numpy as np
import yaml
import json
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_agent import load_model  # noqa: E402

from histogym.data.slide_dataset import dataset_for
from histogym.data.windows import parse_levels
from histogym.envs.histo_env import HistoEnv
from histogym.eval import evaluate_windows, summarize

# 与 train_ppo.py 的 env_kwargs 同一组键
ENV_KEYS = ("max_step", "success_reward", "step_penalty", "tau",
            "reward_mode", "shaping_weight", "shaping_dist_cap", "gamma_shaping",
            "levels", "target_offset", "obs_size",
            "obs_mode", "feature_root", "encoder", "obs_context", "tau_by_class",
            "start", "bundle_cache",
            # v0.3.5（任务书 32）
            "feature_zero", "shaping_noise_sigma", "random_start", "action_set",
            "terminate_on", "obs_cls", "cls_root",
            # v0.3.8（任务书 34-B）：ram（默认）| mmap
            "feature_store_mode",
            # v0.3.13（任务书 40-C）：1（默认）| 4 = action_set quad 的别名
            "zoom_children")

COLUMNS = ["timesteps", "slide", "window", "rep", "success", "steps", "return",
           "tiles_viewed", "run", "levels", "key", "label", "bfs_steps",
           "split", "mode", "actions", "positions",
           # v0.3.2（任务书 29 §5 F1 / F8）
           "tiles_stepped", "tiles_observed", "partial", "seconds", "policy_seconds",
           "env_seconds", "max_step"]


def build_eval_env(cfg, split, eval_windows):
    kwargs = {k: cfg[k] for k in ENV_KEYS if k in cfg}
    kwargs["eval_windows"] = eval_windows
    ds = dataset_for(cfg, split)
    img, xml = ds[0]
    env = HistoEnv(img, xml, cfg["tile_size"], cfg["result_path"], verbose=0,
                   slides=list(ds), labels=ds.labels, **kwargs)
    return env, ds


def bfs_steps_table(path):
    out = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            key = (r["slide"], parse_levels(r["levels"]),
                   "%s %s %s" % (r["z_s"], r["x0"], r["y0"]))
            out[key] = int(r["bfs_steps"])
    return out


def evaluate_model(cfg, model, split, eval_windows, deterministic, n_repeat, seed=0,
                   sticky_eps=0.0, run=""):
    """-> (rows, summary)：rows 已补齐 COLUMNS 的列（actions / positions 转成字符串前的 list
    另存在 `_actions` / `_positions` / `_rewards` / `_overlaps` 里，轨迹 JSONL 用）。
    benchmark.py --collect 调同一段。"""
    env, ds = build_eval_env(cfg, split, eval_windows)
    env.reset(seed=seed)
    windows = list(env.eval_windows or [])
    if not windows:
        env.close()
        raise SystemExit(f"{eval_windows} 里没有 {split} 切片 levels={env.levels} 的窗口")
    model.set_random_seed(seed)
    rng = np.random.default_rng(seed) if sticky_eps > 0 else None
    rows, per_window = evaluate_windows(model, env, windows, deterministic, n_repeat,
                                        timesteps=int(model.num_timesteps),
                                        sticky_eps=sticky_eps, rng=rng)
    bfs = bfs_steps_table(eval_windows)
    lv = "null" if env.levels is None else env.levels
    mode = ("det" if sticky_eps <= 0 else "sticky") if deterministic else "sto"
    for r in rows:
        r.update({"run": run, "levels": lv,
                  "key": f"{r['slide']}|{lv}|{r['window']}",
                  "label": ds.label(r["slide"]) or "",
                  "bfs_steps": bfs.get((r["slide"], env.levels, r["window"]), ""),
                  "split": split, "mode": mode, "max_step": env.max_step,
                  "_actions": r["actions"], "_positions": r["positions"],
                  "_rewards": r["rewards"], "_overlaps": r["overlaps"],
                  "_shapings": r.get("shapings"), "_phis": r.get("phis"),
                  "actions": " ".join(str(a) for a in r["actions"]),
                  "positions": ";".join("%d,%g,%g" % tuple(pp) for pp in r["positions"])})
    s = summarize(rows, per_window, n_repeat, max_step=env.max_step)
    s["n_windows"] = len(windows)
    env.close()
    return rows, s


def trajectory_steps(positions, actions, rewards, overlaps, shapings=None, phis=None,
                     z_s=None):
    """逐步记录（JSONL 的 steps）。z / x / y 是**动作之后**的位置。v0.3.8（任务书 34-A）
    给了 shapings / phis 时多出 shaping、phi（Φ(s')）、k（动作**之前**所在层相对窗口根的
    层深 z_prev − z_s）、on（动作之后 tile 是否压着肿瘤：overlap > 0）、moved（位置是否变了）。"""
    steps = []
    for i, (p, a, rw, ov) in enumerate(zip(positions[1:], actions, rewards, overlaps)):
        st = {"z": int(p[0]), "x": float(p[1]), "y": float(p[2]), "action": int(a),
              "reward": round(float(rw), 6), "overlap": round(float(ov), 6)}
        if shapings is not None:
            prev = positions[i]
            st.update({"shaping": round(float(shapings[i]), 6),
                       "phi": round(float(phis[i]), 6),
                       "k": int(prev[0]) - int(z_s if z_s is not None else positions[0][0]),
                       "on": bool(ov > 0),
                       "moved": bool(tuple(map(float, prev)) != tuple(map(float, p)))})
        steps.append(st)
    return steps


def write_trajectories(path, rows):
    """06 §15.3 F8：逐步 (z, x, y, action, reward, overlap) 一行一个 episode 的 JSONL；
    v0.3.8 起每步另有 shaping / phi / k / on / moved（见 trajectory_steps）。"""
    with open(path, "a") as f:
        for r in rows:
            steps = trajectory_steps(r["_positions"], r["_actions"], r["_rewards"],
                                     r["_overlaps"], r.get("_shapings"), r.get("_phis"),
                                     z_s=int(str(r["window"]).split()[0]))
            f.write(json.dumps({"run": r["run"], "split": r["split"], "mode": r["mode"],
                                "slide": r["slide"], "window": r["window"], "rep": r["rep"],
                                "label": r["label"], "success": r["success"],
                                "start": list(map(float, r["_positions"][0])),
                                "steps": steps}) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--model", required=True, help="PPO / DQN / QR-DQN / RecurrentPPO 的 zip")
    p.add_argument("--split", choices=["train", "val"], default="val")
    p.add_argument("--eval_windows", default=None, help="默认 config 的 eval_windows")
    p.add_argument("--levels", default=None, help="3 / 5 / 7 / null，默认 config 的 levels")
    p.add_argument("--encoder", default=None, help="覆盖 config 的 encoder")
    p.add_argument("--repeat", type=int, default=None,
                   help="每个窗口几条；默认 det 1、sto 8")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--deterministic", dest="deterministic", action="store_true", default=True)
    g.add_argument("--stochastic", dest="deterministic", action="store_false")
    p.add_argument("--max_step_mult", type=int, choices=[1, 2, 4], default=1,
                   help="评估时 max_step × 倍数（06 §15.3 F15）；主表默认 1")
    p.add_argument("--sticky_eps", type=float, default=0.0,
                   help="det 口径下每步以此概率换成随机动作（F17 sticky det，主表用 0.05）")
    p.add_argument("--trajectories", default=None,
                   help="逐步轨迹 JSONL 输出路径（F8；进报告目录的只留 val）")
    p.add_argument("--seed", type=int, default=0, help="env reset 与策略采样的种子")
    p.add_argument("--run", default="", help="写进 run 列的名字")
    p.add_argument("--device", default="auto")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="覆盖任意 config 键（yaml 解析，可多次；v0.3.8，同 train_agent --set）")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    if args.levels is not None:
        cfg["levels"] = parse_levels(args.levels)
    if args.encoder:
        cfg["encoder"] = args.encoder
    for item in args.set:
        key, _, val = item.partition("=")
        cfg[key.strip()] = yaml.safe_load(val)
    if args.max_step_mult != 1:
        cfg["max_step"] = int(cfg["max_step"]) * args.max_step_mult
    if args.sticky_eps > 0 and not args.deterministic:
        p.error("--sticky_eps 只用于 det 口径")
    eval_windows = args.eval_windows or cfg["eval_windows"]
    n_repeat = args.repeat or (1 if args.deterministic else 8)

    model = load_model(args.model, device=args.device)
    t0 = time.perf_counter()
    rows, s = evaluate_model(cfg, model, args.split, eval_windows, args.deterministic,
                             n_repeat, seed=args.seed, sticky_eps=args.sticky_eps,
                             run=args.run)
    dt = time.perf_counter() - t0
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    if args.trajectories:
        write_trajectories(args.trajectories, rows)
    mode = rows[0]["mode"]
    print(f"[eval_model] {args.run} {args.split} {mode} max_step={rows[0]['max_step']} "
          f"episodes={len(rows)} " + " ".join(f"{k}={v:.3f}" if isinstance(v, float)
                                             else f"{k}={v}" for k, v in s.items())
          + f" ({dt:.1f}s)")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
