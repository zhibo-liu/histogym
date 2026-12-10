"""任务书 37-A：把 `scripts/paper_references.sh` 的逐 episode CSV 汇总成 `references-new.csv`
（列同 `results/references.csv`，前面多一列 `dataset`，后面多几列新策略的附加统计），
并把 c16 val 的新点并进 33 的帕累托点表、重画 `pareto-with-new.png`。

    python scripts/paper_references_collect.py --dir records/<date>-paper-gaps

方法名：`exhaustive-level@k<k>`、`classifier-beam@b<b>`；c17-eval 另有 `classifier-descent`。
参照策略确定性、无 seed：IQM / CI 列按窗口自助（与 references.csv 的 ref 行同口径）。
"""
import argparse
import glob
import os
import subprocess
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import benchmark as B  # noqa: E402

SETS = {"c16val": ("c16-val", "splits/c16-eval-windows.csv"),
        "c17eval": ("c17-eval", "splits/c17-eval-eval-windows.csv")}
MAX_STEP = {"3": 20, "5": 20, "7": 36, "full": 48}
EXTRA = ("k_eff", "n_scored_level", "candidates_tried", "over_budget", "picks",
         "first_pick_success")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", required=True)
    p.add_argument("--base_points",
                   default="records/2026-10-03-human-reference/pareto-points-virchow2-human.csv")
    p.add_argument("--reps", type=int, default=10000)
    a = p.parse_args()
    ref_cols = list(pd.read_csv("results/references.csv", nrows=0).columns)
    wts = {k: B.load_windows(v[1]) for k, v in SETS.items()}
    rows = []
    for path in sorted(glob.glob(os.path.join(a.dir, "policies", "*.csv"))):
        base = os.path.basename(path)[:-4]
        sk = "c16val" if "-c16val-" in base else "c17eval"
        head, rest = base.split(f"-{sk}-")
        parts = rest.split("-")
        L = "full" if parts[0][1:] in ("null", "None", "full") else parts[0][1:]
        method = head[:-len("-virchow2")]
        if len(parts) > 1:
            method = f"{method}@{parts[1]}"
        df = B.attach_windows(pd.read_csv(path), None if L == "full" else int(L), wts[sk])
        df["mode"] = "ref"
        s = B.summarize_episodes(df, MAX_STEP[L])["ref"]
        score = df.groupby("key")["success"].mean().to_numpy(dtype=float)[None, :]
        iqm, lo, hi = B.iqm_ci(score, reps=a.reps)
        row = {"dataset": SETS[sk][0], "kind": "ref", "algo": method, "encoder": "virchow2",
               "L": L, "mode": "ref", "max_step_mult": 1, "n_seeds": 1,
               "score_mean": float(score.mean()), "iqm": iqm, "ci_lo": lo, "ci_hi": hi}
        row.update(s)
        row["tiles_observed_median"] = float(df["tiles_observed"].median())
        row["tiles_observed_max"] = float(df["tiles_observed"].max())
        for c in EXTRA:
            row[c + "_mean"] = float(df[c].mean()) if c in df else np.nan
        rows.append(row)
    cols = ["dataset"] + ref_cols + ["tiles_observed_median", "tiles_observed_max"] + [
        c + "_mean" for c in EXTRA]
    out = pd.DataFrame(rows)
    out["_L"] = out["L"].map({"3": 0, "5": 1, "7": 2, "full": 3})
    out = out.sort_values(["dataset", "algo", "_L"]).reindex(columns=cols)
    path = os.path.join(a.dir, "references-new.csv")
    out.to_csv(path, index=False, float_format="%.4f")
    print("wrote", path, len(out), "rows")

    new = out[(out["dataset"] == "c16-val")]
    pts = pd.concat([pd.read_csv(a.base_points),
                     pd.DataFrame({"method": new["algo"], "encoder": "virchow2", "L": new["L"],
                                   "success": new["success_rate"],
                                   "tiles_observed": new["tiles_observed_mean"]})],
                    ignore_index=True)
    pp = os.path.join(a.dir, "pareto-points-with-new.csv")
    pts.to_csv(pp, index=False, float_format="%.4f")
    subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                 "plot_pareto.py"), "--points", pp,
                    "--encoder", "virchow2", "--out", os.path.join(a.dir, "pareto-with-new.png")],
                   check=True)
    show = out[["dataset", "algo", "L", "success_rate", "tiles_observed_mean",
                "tiles_observed_median", "mean_ep_length", "over_budget_mean",
                "first_pick_success_mean", "k_eff_mean"]]
    print(show.to_string(index=False, float_format="%.3f"))


if __name__ == "__main__":
    main()
