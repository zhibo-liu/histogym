"""任务书 40 的汇总：A（tuned 整片 1M 步）与 C（四子格放大对照 zoom_children=4）。

    python scripts/close_gaps_report.py --stage eval500k            # close-A 的 save_at 500k 检查点离线评估
    python scripts/close_gaps_report.py --stage report --curve <paper-ci-curve.csv> \\
        --tuned_ladder records/2026-10-14-tuned-ladder-vlm-fill/tuned-ladder.csv \\
        --out records/<date>-close-gaps

只读（eval500k 只写 runs/*-close-A-*/eval-at500000.csv）：
  - 各 run 的 `eval-final.csv`（`benchmark.py --collect`：det 1 + sto 8 / 窗口，seed 0）与 `log/progress.csv`；
  - 均值与 95% CI 取 `paper_stats.py` 写的 paper-ci-curve.csv（分层自助，同 37-E）：
    ppo-tuned（38）、ppo-tuned-1M（`--tail_curve`）、ppo-tuned-z4（`--tail_curve`）、
    random / bfs / classifier-descent、random-z4 / bfs-z4（`--tail_refs`）；
  - 500k 检查点的 CI 现算（`paper_stats.stats`，同口径，rng seed 0）。
产出（`--out`）：
  tuned-1m.csv      38 的 500k run / 本书 run 的 500k 检查点 / 本书 1M，各 seed + 汇总行
  tuned-ladder.csv  38 的 tuned-ladder.csv 原样 + `ppo-tuned-1M,full` 一行
  tuned-1m-val.png  callback val sto 曲线（本书三 seed 0–1M，38 三 seed 0–500k 虚线）
  zoom4-ladder.csv  L ∈ {5, 7, full} × {ppo-tuned, ppo-tuned-z4, random, random-z4, bfs, bfs-z4,
                    classifier-descent}
stdout 打印两张表。
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paper_stats as PS  # noqa: E402

A_RUN = "close-A-lfull-1m"
C_RUN = {"5": "close-C-z4-l5", "7": "close-C-z4-l7", "full": "close-C-z4-lfull"}
T_RUN = {"5": "tuned-A-l5", "7": "paper-B2-lr1e-4-n2048-e0", "full": "tuned-A-lfull"}
LS = ["5", "7", "full"]


def run_dir(name, seed):
    hits = [d for d in sorted(glob.glob(os.path.join("runs", f"20*-{name}-s{seed}")))
            if os.path.basename(d)[16:] == f"{name}-s{seed}"]
    return hits[-1] if hits else None


def ep_stats(path):
    ev = pd.read_csv(path)
    sto, det = ev[ev["mode"] == "sto"], ev[ev["mode"] == "det"]
    pw = sto.groupby("key")["success"]
    return {"sto": sto["success"].mean(), "det": det["success"].mean(),
            "pass8": float((pw.min() == 1).mean()), "success_at_8": float((pw.max() == 1).mean()),
            "tiles_observed": sto["tiles_observed"].mean(), "steps": sto["steps"].mean(),
            "n_windows": int(sto["key"].nunique()), "n_sto": len(sto), "n_det": len(det)}


def prog_stats(d, upto=None):
    p = pd.read_csv(os.path.join(d, "log", "progress.csv"))
    if upto is not None:
        p = p[p["time/total_timesteps"] <= upto]
    out = {}
    ent = p["rollout/policy_entropy"].dropna() if "rollout/policy_entropy" in p else []
    out["policy_entropy"] = float(ent.iloc[-1]) if len(ent) else np.nan
    cb = p["eval_sto/success_rate"].dropna() if "eval_sto/success_rate" in p else []
    out["callback_sto_peak"] = float(cb.max()) if len(cb) else np.nan
    out["callback_sto_last"] = float(cb.iloc[-1]) if len(cb) else np.nan
    out["wall_h"] = float(p["time/time_elapsed"].dropna().iloc[-1]) / 3600
    out["progress_rows"] = len(p)
    return out


def scores(path):
    df = pd.read_csv(path)
    return {m: g.groupby("key")["success"].mean() for m, g in df.groupby("mode")}


def stage_eval500k():
    from paper_grid_report import eval_zip
    for s in range(3):
        d = run_dir(A_RUN, s)
        z = sorted(glob.glob(os.path.join(d, "checkpoint", "*_t500000.zip")))
        if not z:
            raise SystemExit(f"{d}: 没有 500k 检查点")
        run = {"name": f"{A_RUN}-s{s}", "feature_encoder": "virchow2", "levels": None}
        print(eval_zip(run, d, z[-1], os.path.join(d, "eval-at500000.csv")), flush=True)


def tuned_1m(rng):
    rows, groups = [], [("38 tuned-A-lfull 500k", "tuned-A-lfull", "eval-final.csv", None),
                        ("40 close-A 500k ckpt", A_RUN, "eval-at500000.csv", 500_000),
                        ("40 close-A 1M", A_RUN, "eval-final.csv", None)]
    for label, name, fn, upto in groups:
        by = {"sto": {}, "det": {}}
        per = []
        for s in range(3):
            d = run_dir(name, s)
            f = os.path.join(d, fn) if d else None
            if f is None or not os.path.exists(f):
                continue
            r = {"group": label, "run": f"{name}-s{s}", "seed": s, **ep_stats(f),
                 **prog_stats(d, upto)}
            per.append(r)
            sc = scores(f)
            for m in by:
                by[m][s] = sc[m]
        rows += per
        if per:
            agg = {"group": label, "run": f"{name}-s0..2", "seed": "mean"}
            pf = pd.DataFrame(per)
            for k in pf.columns:
                if k not in ("group", "run", "seed"):
                    agg[k] = float(pf[k].mean())
            for m in ("sto", "det"):
                st = PS.stats(PS.matrix(by[m]), 10000, rng)
                agg[f"{m}_ci_lo"], agg[f"{m}_ci_hi"] = st["ci_lo"], st["ci_hi"]
            agg["seed_min"], agg["seed_max"] = float(pf["sto"].min()), float(pf["sto"].max())
            rows.append(agg)
    return pd.DataFrame(rows)


def val_figure(out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8.0, 4.2), dpi=120)
    colors = ["#4a3aa7", "#e34948", "#2a9d8f"]
    for s in range(3):
        for name, ls, lab in ((A_RUN, "-", "1M run"), ("tuned-A-lfull", "--", "38 run (500k)")):
            d = run_dir(name, s)
            if d is None:
                continue
            p = pd.read_csv(os.path.join(d, "log", "progress.csv"))
            x = p[["time/total_timesteps", "eval_sto/success_rate"]].dropna()
            ax.plot(x.iloc[:, 0] / 1e3, x.iloc[:, 1], color=colors[s], ls=ls, lw=1.6 if ls == "-" else 1.1,
                    alpha=1.0 if ls == "-" else 0.7, label=f"seed {s} · {lab}")
    ax.axvline(500, color="#b5b4ab", lw=0.8)
    ax.set_xlabel("training steps (k)", fontsize=9, color="#55554f")
    ax.set_ylabel("callback val success (stochastic)", fontsize=9)
    ax.set_title("tuned PPO · whole slide (L=full) · CAMELYON16 val · virchow2", fontsize=10, loc="left")
    ax.grid(axis="y", color="#e6e5df", lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(fontsize=7.5, frameon=False, ncol=2, loc="upper left")
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)
    print("wrote", out_png, os.path.getsize(out_png) // 1024, "KB")


def curve_row(curve, method, L, mode):
    c = curve[(curve["method"] == method) & (curve["L"].astype(str) == L) & (curve["mode"] == mode)]
    if method == "classifier-descent":
        c = c[c["encoder"].isin(["virchow2", "—"])]
    return c.iloc[0] if len(c) else None


def zoom4(curve):
    rows = []
    for L in LS:
        for method, runs in (("ppo-tuned", T_RUN), ("ppo-tuned-z4", C_RUN)):
            per = []
            for s in range(3):
                d = run_dir(runs[L], s)
                if d and os.path.exists(os.path.join(d, "eval-final.csv")):
                    per.append({**ep_stats(os.path.join(d, "eval-final.csv")), **prog_stats(d)})
            pf = pd.DataFrame(per)
            for mode in ("sto", "det"):
                cr = curve_row(curve, method, L, mode)
                r = {"method": method, "L": L, "mode": mode, "runs": f"{runs[L]}-s0..2",
                     "n_seeds_done": len(per)}
                if cr is not None:
                    r.update({k: cr[k] for k in ("mean", "ci_lo", "ci_hi", "n_seeds", "n_windows",
                                                 "seed_min", "seed_max")})
                if len(pf) and mode == "sto":
                    for k in ("tiles_observed", "steps", "pass8", "success_at_8", "policy_entropy",
                              "callback_sto_peak", "callback_sto_last", "wall_h"):
                        r[k] = float(pf[k].mean())
                rows.append(r)
        for method, pol in (("random", None), ("random-z4", "results/close-C/random-z4"),
                            ("bfs", None), ("bfs-z4", "results/close-C/bfs-z4"),
                            ("classifier-descent", None)):
            cr = curve_row(curve, method, L, "ref")
            r = {"method": method, "L": L, "mode": "ref"}
            if cr is not None:
                r.update({k: cr[k] for k in ("mean", "ci_lo", "ci_hi", "n_seeds", "n_windows")})
            src = None
            if pol:
                src = f"{pol}-c16val-L{'null' if L == 'full' else L}.csv"
            elif method in ("random", "bfs"):
                src = (f"records/2026-09-29-scale/policies/{method}-c16val-L"
                       f"{'null' if L == 'full' else L}.csv")
            if src and os.path.exists(src):
                df = pd.read_csv(src)
                col = "tiles_observed" if "tiles_observed" in df else "tiles_viewed"
                r["tiles_observed"] = float(df[col].mean())
                r["steps"] = float(df["steps"].mean())
                if method.startswith("bfs"):
                    zs = df["window"].astype(str).str.split().str[0].astype(int)
                    lm1 = df["z_target"] - zs
                    r["bfs_steps_eq_Lm1"] = float((df["steps"] == lm1).mean())
                    r["bfs_steps_minus_Lm1_max"] = int((df["steps"] - lm1).max())
                r["source"] = src
            rows.append(r)
    cols = ["method", "L", "mode", "mean", "ci_lo", "ci_hi", "n_seeds", "n_windows", "seed_min",
            "seed_max", "pass8", "success_at_8", "tiles_observed", "steps", "policy_entropy",
            "callback_sto_peak", "callback_sto_last", "wall_h", "bfs_steps_eq_Lm1",
            "bfs_steps_minus_Lm1_max", "runs", "n_seeds_done", "source"]
    return pd.DataFrame(rows).reindex(columns=cols)


def ladder_row(curve, t1m):
    agg = t1m[(t1m["group"] == "40 close-A 1M") & (t1m["seed"] == "mean")]
    cs, cd = curve_row(curve, "ppo-tuned-1M", "full", "sto"), curve_row(curve, "ppo-tuned-1M", "full", "det")
    r = {"family": "ppo-tuned-1M", "L": "full"}
    if cs is not None:
        r.update(sto=cs["mean"], ci_lo=cs["ci_lo"], ci_hi=cs["ci_hi"], n_seeds=cs["n_seeds"],
                 n_windows=cs["n_windows"], seed_min=cs["seed_min"], seed_max=cs["seed_max"])
    if cd is not None:
        r["det"] = cd["mean"]
    if len(agg):
        a = agg.iloc[0]
        r.update(tiles_observed=a["tiles_observed"], steps=a["steps"],
                 policy_entropy_end=a["policy_entropy"], callback_sto_peak=a["callback_sto_peak"],
                 callback_sto_last=a["callback_sto_last"], wall_h=a["wall_h"])
    r["runs"] = f"{A_RUN}-s0..2"
    r["n_seeds_done"] = int(((t1m["group"] == "40 close-A 1M") & (t1m["seed"] != "mean")).sum())
    return r


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["eval500k", "report"], required=True)
    p.add_argument("--curve")
    p.add_argument("--tuned_ladder")
    p.add_argument("--out")
    a = p.parse_args()
    if a.stage == "eval500k":
        stage_eval500k()
        return
    os.makedirs(a.out, exist_ok=True)
    curve = pd.read_csv(a.curve, dtype={"L": str})
    rng = np.random.default_rng(0)
    t1m = tuned_1m(rng)
    t1m.round(4).to_csv(os.path.join(a.out, "tuned-1m.csv"), index=False)
    print(t1m.round(3).to_string(index=False))
    lad = pd.read_csv(a.tuned_ladder, dtype={"L": str})
    lad = pd.concat([lad, pd.DataFrame([ladder_row(curve, t1m)])], ignore_index=True)
    lad.round(4).to_csv(os.path.join(a.out, "tuned-ladder.csv"), index=False)
    val_figure(os.path.join(a.out, "tuned-1m-val.png"))
    z = zoom4(curve)
    z.round(4).to_csv(os.path.join(a.out, "zoom4-ladder.csv"), index=False)
    print(z.drop(columns=["runs", "source"]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
