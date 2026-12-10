"""
三条 PPO 线的难度梯子：默认 {lr 3e-4, n_steps 128, ent 0}、ent_coef 0.01、tuned {lr 1e-4, n_steps
2048, ent 0}（任务书 38-A；06 §20 N2）。

    python scripts/plot_tuned_ladder.py --curve <paper-ci-curve.csv> --out_dir records/<date>-tuned-ladder-vlm-fill

只读：
  - 均值与 95% CI 取 `paper_stats.py` 写的 paper-ci-curve.csv（分层自助：按 seed 分层、层内重抽窗口）：
    ppo ent 0（seed_set all）、ppo ent 0.01、ppo-tuned；random / classifier-descent 参照行；
  - 每个 run 的 `runs/*-<run>/eval-final.csv`（各 seed 的 sto 均值 = 图上空心点；sto 的 tiles_observed）
    与 `log/progress.csv`（训练末 rollout/policy_entropy、time/time_elapsed、callback eval_sto 峰值）。

产出（`<out_dir>/`）：tuned-ladder.csv（长表：family × L）、tuned-ladder.png（三线梯子图）；stdout 打印
markdown 表。
"""
import argparse
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

LS = ["2", "3", "4", "5", "6", "7", "8", "9", "full"]
# 起点视野边长 ≈ 2^(L−1) 块 × 124 µm（同 plot_second_organ.py 的取整）
VIEW_MM = {"2": "0.25 mm", "3": "0.5 mm", "4": "1 mm", "5": "2 mm", "6": "4 mm", "7": "8 mm",
           "8": "16 mm", "9": "32 mm"}
# run 名（不带 -s<seed>）与 seeds：与 configs/benchmark-gap2.yaml、benchmark-tuned.yaml 一致
FAMILIES = {
    "ppo-ent0": {
        "label": "PPO default (lr 3e-4, n_steps 128, ent 0)",
        "csv": ("ppo", 0.0, "all"),
        "runs": {"2": ("gap-C-l2", 3), "3": ("main-ppo-virchow2-l3", 5), "4": ("abl-F-l4", 5),
                 "5": ("main-ppo-virchow2-l5", 5), "6": ("abl-F-l6", 5),
                 "7": ("main-ppo-virchow2-l7", 5), "8": ("abl-F-l8", 5), "9": ("gap-C-l9", 3),
                 "full": ("main-ppo-virchow2-lfull", 5)},
    },
    "ppo-ent0.01": {
        "label": "PPO ent_coef 0.01",
        "csv": ("ppo", 0.01, "all"),
        "runs": {**{L: (f"gap2-A-ent-l{L}", 3) for L in ("2", "3", "4", "5", "8", "9")},
                 **{L: (f"gap-D-ent-l{L}", 3) for L in ("6", "7", "full")}},
    },
    "ppo-tuned": {
        "label": "PPO tuned (lr 1e-4, n_steps 2048, ent 0)",
        "csv": ("ppo-tuned", 0.0, "all"),
        "runs": {**{L: (f"tuned-A-l{L}", 3) for L in LS if L != "7"},
                 "7": ("paper-B2-lr1e-4-n2048-e0", 3)},
    },
}
# 颜色：scripts/plot_pareto.py 的 FAMILY_COLOR / NEUTRAL（ppo #4a3aa7、classifier-descent #eb6834、
# random #6b6b6b）；tuned 取同一调色板里的 #e34948（「other」那格）以和默认 PPO 分开
STYLE = {"ppo-ent0": ("#4a3aa7", "-", "o"), "ppo-ent0.01": ("#4a3aa7", "--", "s"),
         "ppo-tuned": ("#e34948", "-", "o"),
         "classifier-descent": ("#eb6834", "-", "D"), "random": ("#6b6b6b", ":", "x")}
REF_LABEL = {"classifier-descent": "classifier-descent (supervised)", "random": "random"}


def run_dir(name, seed):
    hits = [d for d in sorted(glob.glob(os.path.join("runs", f"20*-{name}-s{seed}")))
            if os.path.basename(d)[16:] == f"{name}-s{seed}"]
    return hits[-1] if hits else None


def run_stats(name, seed):
    d = run_dir(name, seed)
    if d is None or not os.path.exists(os.path.join(d, "eval-final.csv")):
        return None
    ev = pd.read_csv(os.path.join(d, "eval-final.csv"),
                     usecols=["mode", "success", "tiles_observed", "steps"])
    sto, det = ev[ev["mode"] == "sto"], ev[ev["mode"] == "det"]
    out = {"seed": seed, "sto": sto["success"].mean(), "det": det["success"].mean(),
           "tiles_observed": sto["tiles_observed"].mean(), "steps": sto["steps"].mean()}
    pr = os.path.join(d, "log", "progress.csv")
    if os.path.exists(pr):
        p = pd.read_csv(pr)
        ent = p["rollout/policy_entropy"].dropna() if "rollout/policy_entropy" in p else []
        out["policy_entropy_end"] = float(ent.iloc[-1]) if len(ent) else np.nan
        out["wall_h"] = float(p["time/time_elapsed"].dropna().iloc[-1]) / 3600
        cb = p["eval_sto/success_rate"].dropna() if "eval_sto/success_rate" in p else []
        out["callback_sto_peak"] = float(cb.max()) if len(cb) else np.nan
        out["callback_sto_last"] = float(cb.iloc[-1]) if len(cb) else np.nan
    return out


def build(curve):
    rows, seeds = [], []
    for fam, spec in FAMILIES.items():
        method, ent, sset = spec["csv"]
        c = curve[(curve["method"] == method) & (curve["ent_coef"].astype(str) == str(ent))
                  & (curve["seed_set"] == sset)]
        for L in LS:
            name, n = spec["runs"][L]
            per = [s for s in (run_stats(name, k) for k in range(n)) if s is not None]
            for s in per:
                seeds.append({"family": fam, "L": L, **s})
            cs = c[(c["L"].astype(str) == L) & (c["mode"] == "sto")]
            cd = c[(c["L"].astype(str) == L) & (c["mode"] == "det")]
            r = {"family": fam, "L": L, "runs": f"{name}-s0..{n - 1}", "n_seeds_done": len(per)}
            if len(cs):
                r.update(sto=float(cs["mean"].iloc[0]), ci_lo=float(cs["ci_lo"].iloc[0]),
                         ci_hi=float(cs["ci_hi"].iloc[0]), n_seeds=int(cs["n_seeds"].iloc[0]),
                         n_windows=int(cs["n_windows"].iloc[0]))
            if len(cd):
                r["det"] = float(cd["mean"].iloc[0])
            if per:
                pf = pd.DataFrame(per)
                for k in ("tiles_observed", "steps", "policy_entropy_end", "wall_h",
                          "callback_sto_peak", "callback_sto_last"):
                    if k in pf:
                        r[k] = float(pf[k].mean())
                r["seed_min"], r["seed_max"] = float(pf["sto"].min()), float(pf["sto"].max())
            rows.append(r)
    for ref in ("classifier-descent", "random"):
        c = curve[(curve["method"] == ref) & (curve["mode"] == "ref")]
        if ref == "classifier-descent":
            c = c[c["encoder"].isin(["virchow2", "—"])]
        for L in LS:
            cs = c[c["L"].astype(str) == L]
            if len(cs):
                rows.append({"family": ref, "L": L, "sto": float(cs["mean"].iloc[0]),
                             "ci_lo": float(cs["ci_lo"].iloc[0]),
                             "ci_hi": float(cs["ci_hi"].iloc[0]), "n_seeds": 1,
                             "n_windows": int(cs["n_windows"].iloc[0])})
    return pd.DataFrame(rows), pd.DataFrame(seeds)


def figure(t, seeds, ws, out_png):
    fig, ax = plt.subplots(figsize=(9.6, 4.9), dpi=120)
    xs = {L: i for i, L in enumerate(LS)}
    xs["full"] = len(LS) - 1 + 0.35
    order = ["random", "classifier-descent", "ppo-ent0", "ppo-ent0.01", "ppo-tuned"]
    offs = {"ppo-ent0": -0.09, "ppo-ent0.01": 0.0, "ppo-tuned": 0.09}
    handles = []
    for fam in order:
        g = t[t["family"] == fam].set_index("L").reindex(LS).dropna(subset=["sto"])
        if g.empty:
            continue
        color, ls, mk = STYLE[fam]
        x = [xs[L] for L in g.index]
        lw = 2.4 if fam == "ppo-tuned" else 1.8
        (h,) = ax.plot(x, g["sto"], color=color, ls=ls, lw=lw, marker=mk, ms=6,
                       markeredgecolor=color if mk == "x" else "white", markeredgewidth=1.0,
                       zorder=3, label=FAMILIES[fam]["label"] if fam in FAMILIES
                       else REF_LABEL[fam])
        handles.append(h)
        if fam in FAMILIES or fam == "classifier-descent":
            ax.fill_between(x, g["ci_lo"], g["ci_hi"], color=color,
                            alpha=0.10 if fam != "ppo-tuned" else 0.16, lw=0)
        if fam in FAMILIES and len(seeds):
            s = seeds[seeds["family"] == fam]
            ax.scatter([xs[L] + offs[fam] for L in s["L"]], s["sto"], s=15, facecolors="none",
                       edgecolors=color, linewidths=0.9, zorder=2)
    ticks = []
    for L in LS:
        tiles = float(ws.loc[L, "target_tiles_per_window"])
        if L == "full":
            ticks.append(f"full\n(whole slide)\n{tiles:,.0f} tiles")
        else:
            ticks.append(f"L={L}\n{VIEW_MM[L]}\n{tiles:,.0f} tiles")
    ax.set_xticks([xs[L] for L in LS])
    ax.set_xticklabels(ticks, fontsize=8)
    ax.set_xlim(-0.35, xs["full"] + 0.35)
    ax.set_ylim(-0.03, 1.03)
    ax.grid(axis="y", color="#e6e5df", lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#b5b4ab")
    ax.tick_params(colors="#55554f")
    ax.set_xlabel("window L · start field of view · target-level tiles in the window",
                  fontsize=9, color="#55554f")
    ax.set_ylabel("success rate (stochastic policy, mean; band = 95% CI)", fontsize=9)
    ax.set_title("CAMELYON16 val (47 slides) · virchow2 · 500k steps", fontsize=10, loc="left")
    ax.legend(handles=handles, fontsize=8, frameon=False, loc="upper right")
    fig.text(0.5, 0.005, "Hollow points: individual seeds (default PPO: 5 seeds at L=3–8 and "
             "full, 3 at L=2/9; others 3). bfs = 1.0 everywhere, not drawn.",
             ha="center", fontsize=7.5, color="#55554f")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out_png)
    plt.close(fig)
    print("wrote", out_png, os.path.getsize(out_png) // 1024, "KB")


def fmt(r, k="sto"):
    if pd.isna(r.get(k, np.nan)):
        return "—"
    return f"{r[k]:.3f} [{r['ci_lo']:.3f}, {r['ci_hi']:.3f}]"


def markdown(t):
    fams = list(FAMILIES)
    idx = {(r["family"], r["L"]): r for _, r in t.iterrows()}
    head = ("| L | " + " | ".join(f"{f} sto [95% CI]" for f in fams) + " | "
            + " | ".join(f"{f} det" for f in fams) + " | "
            + " | ".join(f"{f} tiles_obs" for f in fams) + " | "
            + " | ".join(f"{f} H_end" for f in fams) + " | "
            + " | ".join(f"{f} wall h" for f in fams) + " | cd sto | random sto |")
    lines = [head, "|" + "---|" * (1 + 5 * len(fams) + 2)]
    for L in LS:
        cells = [L]
        cells += [fmt(idx[(f, L)]) if (f, L) in idx else "—" for f in fams]
        for k, nd in (("det", 3), ("tiles_observed", 1), ("policy_entropy_end", 3),
                      ("wall_h", 2)):
            cells += [f"{idx[(f, L)][k]:.{nd}f}" if (f, L) in idx and not pd.isna(
                idx[(f, L)].get(k, np.nan)) else "—" for f in fams]
        for ref in ("classifier-descent", "random"):
            cells.append(f"{idx[(ref, L)]['sto']:.3f}" if (ref, L) in idx else "—")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--curve", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--window_stats",
                   default="records/2026-10-08-visuals-probes/windows/window-stats.csv")
    a = p.parse_args()
    curve = pd.read_csv(a.curve, dtype={"L": str})
    t, seeds = build(curve)
    os.makedirs(a.out_dir, exist_ok=True)
    cols = ["family", "L", "sto", "ci_lo", "ci_hi", "det", "n_seeds", "n_windows", "seed_min",
            "seed_max", "tiles_observed", "steps", "policy_entropy_end", "callback_sto_peak",
            "callback_sto_last", "wall_h", "runs", "n_seeds_done"]
    t.reindex(columns=cols).round(4).to_csv(os.path.join(a.out_dir, "tuned-ladder.csv"),
                                            index=False)
    ws = pd.read_csv(a.window_stats, dtype={"L": str}).set_index("L")
    if "2" not in ws.index:
        ws.loc["2"] = np.nan
        ws.loc["2", "target_tiles_per_window"] = 4
    figure(t, seeds, ws, os.path.join(a.out_dir, "tuned-ladder.png"))
    print(markdown(t))
    tu = t[(t["family"] == "ppo-tuned")].set_index("L").reindex(LS)
    cliff = next((L for L in LS if not pd.isna(tu.loc[L, "sto"]) and tu.loc[L, "sto"] < 0.3), None)
    print(f"\ntuned：首个 sto < 0.3 的 L = {cliff}；full sto = {tu.loc['full', 'sto']}")


if __name__ == "__main__":
    main()
