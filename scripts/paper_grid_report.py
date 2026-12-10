"""任务书 37-B 的汇总：L=7 超参网格表（B1）、最佳组合 vs 默认（B2）、full 1M 的 500k / 1M 两点（B3）。

    python scripts/paper_grid_report.py --stage b1 --out records/<date>-paper-gaps
    python scripts/paper_grid_report.py --stage final --out records/<date>-paper-gaps

--stage b1 ：读 18 个 `paper-B1-*` run 的 progress.csv，判据 = callback 最后一次评估（100k）的
             `eval_sto/success_rate`；写 grid-b1.csv，打印最佳组合与默认 {3e-4, 128, 0} 的差
             （> 0.05 才跑 B2，任务书 §2.B.2 / §3 #3）。
--stage final：对 B2 / B3 的 `_final.zip`（以及 B3 的 `save_at` 500k 检查点）做与主表相同的离线评估
             （`eval_model.evaluate_model`：det 1 + sto 8 / 窗口，seed 0；缓存 `eval-final.csv` /
             `eval-at500000.csv`），用 `paper_stats.stats` 给均值 [分层自助 CI]，与默认配置的同档
             主表 run（`--baseline_l7` / `--baseline_full`）并排；写 grid-b2b3.csv。
"""
import argparse
import csv
import glob
import os
import sys

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import benchmark as B  # noqa: E402
import paper_stats as PS  # noqa: E402


def last_valid(df, col):
    x = df[["time/total_timesteps", col]].dropna()
    return (float(x[col].iloc[-1]), int(x["time/total_timesteps"].iloc[-1])) if len(x) else (
        float("nan"), -1)


def stage_b1(grid, out):
    rows = []
    for r in B.expand(grid):
        if r["group"] != "B1":
            continue
        d = B.find_done(r)
        row = {"run": r["name"], "learning_rate": r["set"]["learning_rate"],
               "n_steps": r["set"]["n_steps"], "ent_coef": r["set"]["ent_coef"],
               "done": int(d is not None)}
        if d:
            df = pd.read_csv(os.path.join(d, "log", "progress.csv"))
            row["sto_100k"], row["eval_t"] = last_valid(df, "eval_sto/success_rate")
            row["det_100k"], _ = last_valid(df, "eval_det/success_rate")
            row["final_sto"], _ = last_valid(df, "eval_final/sto_success_rate")
            row["final_det"], _ = last_valid(df, "eval_final/det_success_rate")
            row["rollout_success_last"], _ = last_valid(df, "rollout/success_rate")
            row["policy_entropy_last"], _ = last_valid(df, "rollout/policy_entropy")
            row["fps"], _ = last_valid(df, "time/fps")
        rows.append(row)
    df = pd.DataFrame(rows)
    path = os.path.join(out, "grid-b1.csv")
    df.to_csv(path, index=False, float_format="%.4f")
    print(df.drop(columns=["run"]).to_string(index=False, float_format="%.3f"))
    dflt = df[(df.learning_rate == 3e-4) & (df.n_steps == 128) & (df.ent_coef == 0.0)].iloc[0]
    best = df.sort_values("sto_100k", ascending=False).iloc[0]
    print(f"\n默认 {{3e-4, 128, 0}} sto@100k = {dflt.sto_100k:.4f}；最佳 "
          f"{{{best.learning_rate:g}, {int(best.n_steps)}, {best.ent_coef:g}}} = {best.sto_100k:.4f}；"
          f"差 = {best.sto_100k - dflt.sto_100k:+.4f} → "
          f"{'跑 B2' if best.sto_100k - dflt.sto_100k > 0.05 else '跳过 B2'}")
    print("wrote", path)


def eval_zip(run, d, zip_path, out):
    """与 benchmark.eval_one 相同的离线评估，但可指定 zip（B3 的 500k 检查点）。"""
    if os.path.exists(out):
        return out
    from eval_model import COLUMNS, evaluate_model
    from train_agent import load_model
    with open(os.path.join(d, "config.yaml")) as f:
        cfg = yaml.safe_load(f)
    cfg["encoder"], cfg["levels"] = run["feature_encoder"], run["levels"]
    model = load_model(zip_path, device="cpu")
    rows = []
    for mode, det, n, eps in B.MODES[:2]:
        r, _ = evaluate_model(cfg, model, "val", cfg["eval_windows"], det, n, seed=0,
                              sticky_eps=eps, run=run["name"])
        rows.extend(r)
    with open(out + ".partial", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    os.replace(out + ".partial", out)
    return out


def scores(path):
    df = pd.read_csv(path)
    return {m: g.groupby("key")["success"].mean() for m, g in df.groupby("mode")}


def group_stats(label, files, reps, rng):
    rows = []
    for mode in ("sto", "det"):
        by = {i: scores(f)[mode] for i, f in enumerate(files)}
        s = PS.stats(PS.matrix(by), reps, rng)
        seeds = [float(v.mean()) for v in by.values()]
        rows.append(dict({"group": label, "mode": mode,
                          "seeds": " / ".join(f"{v:.3f}" for v in seeds)}, **s))
    return rows


def stage_final(grid, out, args):
    rng = np.random.default_rng(0)
    runs = B.expand(grid)
    rows = []

    def base_files(pat, seeds=(0, 1, 2)):
        return [sorted(glob.glob(f"runs/*-{pat.format(seed=s)}/eval-final.csv"))[-1] for s in seeds]

    for group, label in (("B2", "B2 最佳组合 L=7 500k"), ("B3", "B3 full ent 0.01 1M")):
        rs = [r for r in runs if r["group"] == group]
        ds = [B.find_done(r) for r in rs]
        if not rs or any(d is None for d in ds):
            print(f"[{group}] 未跑或未完成（{sum(d is not None for d in ds)}/{len(rs)}），跳过")
            continue
        finals = []
        for r, d in zip(rs, ds):
            z = sorted(glob.glob(os.path.join(d, "checkpoint", "*_final.zip")))[-1]
            finals.append(eval_zip(r, d, z, os.path.join(d, "eval-final.csv")))
        rows += group_stats(label, finals, args.reps, rng)
        if group == "B3":
            mids = []
            for r, d in zip(rs, ds):
                z = [p for p in sorted(glob.glob(os.path.join(d, "checkpoint", "*.zip")))
                     if "500000" in os.path.basename(p)]
                if z:
                    mids.append(eval_zip(r, d, z[-1], os.path.join(d, "eval-at500000.csv")))
            if len(mids) == len(rs):
                rows += group_stats("B3 同一批 run 的 500k 检查点", mids, args.reps, rng)
    rows += group_stats("默认 L=7 500k（main-ppo-virchow2-l7 s0–2，ent 0）",
                        base_files(args.baseline_l7), args.reps, rng)
    rows += group_stats("L=7 500k ent 0.01（gap-D-ent-l7 s0–2）",
                        base_files("gap-D-ent-l7-s{seed}"), args.reps, rng)
    rows += group_stats("full 500k ent 0.01（gap-D-ent-lfull s0–2）",
                        base_files(args.baseline_full), args.reps, rng)
    df = pd.DataFrame(rows)[["group", "mode", "n_seeds", "n_windows", "mean", "ci_lo", "ci_hi",
                             "seed_ci_lo", "seed_ci_hi", "seed_min", "seed_max", "seeds"]]
    path = os.path.join(out, "grid-b2b3.csv")
    df.to_csv(path, index=False, float_format="%.4f")
    print(df.to_string(index=False, float_format="%.3f"))
    print("wrote", path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--grid", default="configs/benchmark-paper.yaml")
    p.add_argument("--stage", choices=["b1", "final"], required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--baseline_l7", default="main-ppo-virchow2-l7-s{seed}")
    p.add_argument("--baseline_full", default="gap-D-ent-lfull-s{seed}")
    p.add_argument("--reps", type=int, default=10000)
    a = p.parse_args()
    grid = B.load_grid(a.grid)
    os.makedirs(a.out, exist_ok=True)
    (stage_b1 if a.stage == "b1" else stage_final)(grid, a.out, *(() if a.stage == "b1" else (a,)))


if __name__ == "__main__":
    main()
