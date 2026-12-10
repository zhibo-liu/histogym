"""跨中心评估（任务书 32 步骤 1 = 32-A；06 §9「泛化 gap」、§15.3 F11）：主表的 PPO `_final.zip`
在 c17-eval 固定窗口上推理（det 1 + sto 8 / 窗口，seed 0），与同一模型在 c16 val 上的
`eval-final.csv`（30 的主表数字）并排。

    CUDA_VISIBLE_DEVICES=1 python scripts/eval_cross_center.py --grid configs/benchmark-main.yaml \\
        --workers 4 --out_dir results

逐 episode 结果缓存 `runs/<dir>/eval-c17.csv`（已有就不重算）。输出：
  ablations-A-gap.csv     编码器 × L：c16 val / c17-eval 的 sto、det 成功率（seed 均值）、gap、c17 的 IQM / CI
  ablations-A-center.csv  编码器 × 中心 × L：sto / det 成功率与窗口数（报告只列 E*）
  ablations-A-class.csv   编码器 × 数据集 × 类 × L
  ablations-A-runs.csv    逐 run（seed）一行
"""
import argparse
import csv
import glob
import os
import sys
import time

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

C17 = {"data_root": "data/camelyon17-eval", "split_csv": "splits/c17-eval.csv",
       "eval_windows": "splits/c17-eval-eval-windows.csv"}


def eval_one(args):
    run, d, force = args
    out = os.path.join(d, "eval-c17.csv")
    if os.path.exists(out) and not force:
        return out, 0.0
    from eval_model import COLUMNS, evaluate_model
    from train_agent import load_model
    with open(os.path.join(d, "config.yaml")) as f:
        cfg = yaml.safe_load(f)
    cfg.update(C17)
    cfg["encoder"] = run["feature_encoder"]
    cfg["levels"] = run["levels"]
    zips = sorted(glob.glob(os.path.join(d, "checkpoint", "*_final.zip")))
    model = load_model(zips[-1], device="cpu")
    t0 = time.perf_counter()
    rows = []
    for det, n in ((True, 1), (False, 8)):
        r, _ = evaluate_model(cfg, model, "val", cfg["eval_windows"], det, n, seed=0,
                              run=run["name"])
        rows.extend(r)
    tmp = out + ".partial"
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, out)
    return out, time.perf_counter() - t0


def main():
    import multiprocessing as mp
    import benchmark as bm
    p = argparse.ArgumentParser()
    p.add_argument("--grid", default="configs/benchmark-main.yaml")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--best", default="virchow2", help="E*（按中心表只在报告里列它）")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--reps", type=int, default=10000)
    p.add_argument("--force", action="store_true")
    p.add_argument("--out_dir", default="results")
    args = p.parse_args()

    grid = bm.load_grid(args.grid)
    seeds = {int(s) for s in args.seeds.split(",")}
    runs = [r for r in bm.expand(grid)
            if r["algo"] == "ppo" and r["obs_mode"] is None and r["seed"] in seeds]
    done = [(r, bm.find_done(r)) for r in runs]
    miss = [r["name"] for r, d in done if d is None]
    if miss:
        raise SystemExit(f"主表 run 未完成：{miss}")
    print(f"[cross-center] {len(done)} 个 PPO 模型 × c17-eval", flush=True)
    todo = [(r, d, args.force) for r, d in done]
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for (out, dt), (r, d, _) in zip(pool.imap(eval_one, todo), todo):
            if dt:
                print(f"[cross-center] {r['name']} -> {out} ({dt:.0f}s)", flush=True)

    centers = pd.read_csv(C17["split_csv"]).set_index("slide")["center"]
    frames = []
    for r, d in done:
        for ds, f in (("c16-val", "eval-final.csv"), ("c17-eval", "eval-c17.csv")):
            x = pd.read_csv(os.path.join(d, f))
            x = x[x["mode"].isin(["det", "sto"])].copy()
            x["dataset"], x["encoder"], x["seed"] = ds, r["encoder"], r["seed"]
            x["L"] = str(bm.lname(r["levels"]))
            x["center"] = x["slide"].map(centers).fillna("c16")
            frames.append(x[["dataset", "encoder", "L", "seed", "mode", "slide", "center", "label",
                             "key", "success", "steps", "tiles_observed", "bfs_steps"]])
    ep = pd.concat(frames, ignore_index=True)
    os.makedirs(args.out_dir, exist_ok=True)

    def agg(keys):
        # 先每 seed 求成功率，再对 seed 求均值；n_windows = 不同窗口数
        s = ep.groupby(keys + ["seed"])["success"].mean().groupby(keys).agg(["mean", "min", "max"])
        n = ep.groupby(keys)["key"].nunique().rename("n_windows")
        return s.join(n).reset_index()

    runs_df = ep.groupby(["dataset", "encoder", "L", "seed", "mode"])["success"].mean().reset_index()
    runs_df.to_csv(os.path.join(args.out_dir, "ablations-A-runs.csv"), index=False,
                   float_format="%.4f")
    a = agg(["encoder", "L", "mode", "dataset"])
    wide = a.pivot_table(index=["encoder", "L", "mode"], columns="dataset",
                         values=["mean", "n_windows"]).reset_index()
    wide.columns = ["_".join(c).strip("_") for c in wide.columns]
    wide["gap"] = wide["mean_c16-val"] - wide["mean_c17-eval"]
    # c17 的 IQM / CI（单位 (seed, window)）
    iq = []
    for (enc, L, mode), g in ep[ep["dataset"] == "c17-eval"].groupby(["encoder", "L", "mode"]):
        m = g.groupby(["seed", "key"])["success"].mean().unstack("key")
        est, lo, hi = bm.iqm_ci(m.to_numpy(dtype=float), reps=args.reps)
        iq.append({"encoder": enc, "L": L, "mode": mode, "c17_iqm": est, "c17_ci_lo": lo,
                   "c17_ci_hi": hi})
    wide = wide.merge(pd.DataFrame(iq), on=["encoder", "L", "mode"])
    wide.to_csv(os.path.join(args.out_dir, "ablations-A-gap.csv"), index=False,
                float_format="%.4f")
    agg(["encoder", "center", "L", "mode"]).to_csv(
        os.path.join(args.out_dir, "ablations-A-center.csv"), index=False, float_format="%.4f")
    agg(["encoder", "dataset", "label", "L", "mode"]).to_csv(
        os.path.join(args.out_dir, "ablations-A-class.csv"), index=False, float_format="%.4f")
    sto = wide[wide["mode"] == "sto"]
    print(sto.to_string(index=False, float_format=lambda v: "%.3f" % v))
    print("wrote", os.path.join(args.out_dir, "ablations-A-{gap,center,class,runs}.csv"))


if __name__ == "__main__":
    main()
