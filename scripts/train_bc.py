"""`bc-bfs` / `dagger-bfs` 参照（任务书 29 §5 F2，06 §15.3 F2）。

  - 策略网络 = 与 PPO **同结构**：直接建 SB3 `PPO("MultiInputPolicy")`（net_arch 同 28 的
    [256, 256]，观测同 PPO：feature + afterstate context + pos），只训 actor（交叉熵），
    存成 PPO 格式的 `_final.zip`——`eval_model.py` / `benchmark.py --collect` 原样能评，
    评估口径与 RL 完全相同（det 1 + sto 8 / 窗口，tiles_observed）。
  - bc：c16 train 该档 L 的**全部可解窗口**（`windows_csv`）各跑 1 条 `bfs`（字典序最小最短路，
    = 多个最优时取 transition 顺序第一个），收集 (obs, action)；10 epoch。
  - dagger：从 BC 起，每轮学生（按自己的策略**采样**动作）在全部可解窗口各走 1 条，每个
    经过的状态向 `bfs` 要标签（学生状态的 BFS 上限 `--dagger_max_states` 默认 100k 状态，
    超限的状态不标、计数进 `dagger/unlabelled_states`），按状态去重并入数据集（重复 = 权重 +1），在聚合数据上接着训
    10 epoch；共 4 轮，每轮末在 c16 val 固定窗口评一次。
  - 超参（不调）：Adam lr = config 的 learning_rate（3e-4），batch 256，10 epoch / 轮。

输出 `runs/<date>-<name>/`：`log/progress.csv`（每轮一行：bc_loss / bc_acc / n_states /
eval_det/* / eval_sto/*；最后一行 eval_final/*，同 train_agent）、`checkpoint/*_final.zip`、
`.done`。

用法:
    CUDA_VISIBLE_DEVICES=1 python scripts/train_bc.py --expert bfs --config configs/ppo_l5.yaml \\
        --encoder virchow2 --seed 0 [--dagger_rounds 4] --name bc-bfs-virchow2-l5-s0
"""
import argparse
import csv
import os
import sys
import time

import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_agent import ENV_KEYS, build_envs, build_model  # noqa: E402

from histogym.eval import EPISODE_FIELDS, evaluate_windows, summarize  # noqa: E402
from histogym.policies.bc import (BFSLabeler, StateDataset, default_workers,  # noqa: E402
                                  state_key, train_policy)


def solvable_windows(env, levels):
    """env.windows（windows_csv）里本 env 切片、该档 L 的全部可解窗口 -> [(slide, w)]。"""
    mine = {os.path.splitext(os.path.basename(p))[0] for p, _ in env.slides}
    out = []
    for slide in sorted(env.windows):
        if slide in mine:
            out.extend((slide, w) for w in env.windows[slide].get(levels, []))
    return out


def rollout(env, model, slide, window, rng, sample=True):
    """学生走一条（sample=True 时按策略分布采样）；返回经过的 [(key, obs)]（不含终态）。"""
    obs, _ = env.reset(options={"slide": slide, "window": tuple(window)})
    out = []
    while True:
        key = (slide, tuple(window), state_key(env.agent_pos))
        out.append((key, obs))
        a, _ = model.predict(obs, deterministic=not sample)
        obs, r, term, trunc, info = env.step(int(a))
        if term or trunc:
            return out


def expert_episode(env, slide, window, memo):
    """按 memo 里的专家动作重放一条（BC 收集）：返回 [(key, obs)]。"""
    obs, _ = env.reset(options={"slide": slide, "window": tuple(window)})
    out = []
    for _ in range(10 ** 4):
        key = (slide, tuple(window), state_key(env.agent_pos))
        a = memo.get(key)
        if a is None:
            break
        out.append((key, obs))
        obs, r, term, trunc, info = env.step(int(a))
        if term or trunc:
            break
    return out


def evaluate(model, envs, cfg, timesteps, log_dir, tag):
    """det 1 + sto n / 窗口（同 train_agent 的 WindowEvalCallback），逐 episode 追加进 csv。"""
    res = {}
    for mode, env, det, n in (("det", envs[0], True, 1),
                              ("sto", envs[1], False, int(cfg.get("eval_repeat_sto", 8)))):
        rows, pw = evaluate_windows(model, env, list(env.eval_windows), det, n,
                                    timesteps=timesteps)
        path = os.path.join(log_dir, f"eval_{mode}_episodes.csv")
        new = not os.path.exists(path)
        with open(path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=EPISODE_FIELDS, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerows(rows)
        for k, v in summarize(rows, pw, n, max_step=env.max_step).items():
            res[f"{tag}{mode}_{k}" if tag == "eval_final/" else f"eval_{mode}/{k}"] = v
        print(f"[bc eval {mode}] t={timesteps} success_rate={np.mean([r['success'] for r in rows]):.3f}",
              flush=True)
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--expert", choices=["bfs"], default="bfs")
    p.add_argument("--config", required=True)
    p.add_argument("--encoder", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dagger_rounds", type=int, default=0, help="0 = bc；4 = dagger（F2）")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--workers", type=int, default=None, help="BFS 标签进程数")
    p.add_argument("--dagger_max_states", type=int, default=100_000,
                   help="DAgger 学生状态的 BFS 状态上限（超限不标、不进训练；BC 的根搜索仍 500k）")
    p.add_argument("--no_eval_rounds", action="store_true", help="dagger 每轮末不评（调试用）")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="覆盖任意 config 键（同 train_agent --set；46 用 feature_store_mode=mmap）")
    p.add_argument("--name", required=True)
    args = p.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    if args.encoder:
        cfg["encoder"] = args.encoder
    for item in args.set:
        key, _, val = item.partition("=")
        cfg[key.strip()] = yaml.safe_load(val)
    cfg["seed"] = args.seed
    cfg["algo"] = "ppo"
    cfg["verbose"] = 0
    method = "dagger-bfs" if args.dagger_rounds > 0 else "bc-bfs"
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    run_dir = os.path.join("runs", f"{time.strftime('%Y-%m-%d-%H%M')}-{args.name}")
    os.makedirs(run_dir, exist_ok=False)
    log_dir, ckpt_dir = os.path.join(run_dir, "log"), os.path.join(run_dir, "checkpoint")
    os.makedirs(log_dir)
    os.makedirs(ckpt_dir)
    cfg_out = dict(cfg, method=method, dagger_rounds=args.dagger_rounds, epochs=args.epochs,
                   bc_batch_size=args.batch_size)
    with open(os.path.join(run_dir, "config.yaml"), "w") as f:
        yaml.safe_dump(cfg_out, f, allow_unicode=True, sort_keys=False)
    print("run_dir:", run_dir, flush=True)

    menv, eval_det, eval_sto = build_envs(cfg, log_dir)
    env = menv.unwrapped
    levels = env.levels
    windows = solvable_windows(env, levels)
    geo_kwargs = {k: cfg[k] for k in ENV_KEYS if k in cfg and k not in
                  ("obs_mode", "feature_root", "encoder", "obs_context", "obs_size")}
    geo_kwargs["tile_size"] = cfg["tile_size"]
    geo_kwargs["max_step"] = 10 ** 6
    labeler = BFSLabeler(geo_kwargs, env.slides, env.labels,
                         workers=args.workers or default_workers())
    model = build_model(cfg, menv)
    device = model.device
    policy = model.policy
    t0 = time.perf_counter()
    labeler.label([(s, w, state_key(w)) for s, w in windows])
    print(f"[bc] {len(windows)} windows (L={levels}) root plans {time.perf_counter() - t0:.0f}s",
          flush=True)

    data = StateDataset()
    n_fail = 0
    for s, w in windows:
        ep = expert_episode(env, s, w, labeler.memo)
        if not ep:
            n_fail += 1
        for key, obs in ep:
            data.add(key, obs)
    print(f"[bc] expert states {len(data)} (windows without plan: {n_fail}) "
          f"{time.perf_counter() - t0:.0f}s", flush=True)

    prog_path = os.path.join(log_dir, "progress.csv")
    prog_rows = []

    def write_prog():
        cols = []
        for r in prog_rows:
            cols.extend(k for k in r if k not in cols)
        with open(prog_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(prog_rows)

    total_states = len(data)   # 「步数」轴：累计专家标注过的状态（去重前）
    label_none_total = 0       # DAgger：BFS 超上限、没拿到标签的学生状态数（去重前）
    for rnd in range(args.dagger_rounds + 1):
        if rnd > 0:
            t1 = time.perf_counter()
            visited = []
            for s, w in windows:
                visited.extend(rollout(env, model, s, w, rng))
            labeler.label([k for k, _ in visited], max_states=args.dagger_max_states)
            n_none = sum(labeler.memo.get(k) is None for k, _ in visited)
            label_none_total += n_none
            for key, obs in visited:
                data.add(key, obs)
            total_states += len(visited)
            print(f"[dagger] round {rnd}: rollouts {len(windows)} states {len(visited)} "
                  f"-> dataset {len(data)} unique ({time.perf_counter() - t1:.0f}s)", flush=True)
        arrays = data.arrays(labeler.memo)
        hist = train_policy(policy, arrays, args.epochs, args.batch_size,
                            float(cfg["learning_rate"]), device, args.seed * 100 + rnd)
        row = {"round": rnd, "time/total_timesteps": total_states,
               "bc/n_unique_states": len(arrays[3]), "bc/loss": hist[-1]["loss"],
               "bc/acc": hist[-1]["acc"], "time/seconds": time.perf_counter() - t0,
               "dagger/unlabelled_states": label_none_total}
        last = rnd == args.dagger_rounds
        if not last and not args.no_eval_rounds:
            row.update(evaluate(model, (eval_det, eval_sto), cfg, total_states, log_dir, ""))
        if last:
            row.update(evaluate(model, (eval_det, eval_sto), cfg, total_states, log_dir,
                                "eval_final/"))
            row["eval_final/timesteps"] = total_states
        prog_rows.append(row)
        write_prog()
    labeler.close()
    model.num_timesteps = total_states
    save_name = f"historl_{method.replace('-', '_')}_obs_size_{cfg['tile_size']}"
    model.save(os.path.join(ckpt_dir, save_name + "_final"))
    with open(os.path.join(run_dir, ".done"), "w") as f:
        f.write(f"{time.strftime('%F %T')} states={total_states} "
                f"seconds={time.perf_counter() - t0:.1f}\n")
    print(f"[bc] done {time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
