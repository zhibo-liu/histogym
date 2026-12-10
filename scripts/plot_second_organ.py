"""
第二器官（PANDA）与 C16 并排的难度曲线、汇总表（任务书 36-H；06 §19.2 L6、§19.3）。

    python scripts/plot_second_organ.py --out_dir records/<date>-panda-subset

只读：PPO run 的 `runs/*-<name>/eval-final.csv`（`benchmark.py --collect` 写的离线评估，
det 1 + sto 8 / 窗口）、参照策略的 run_policy CSV、dagger-bfs run 的训练末评估。
不改任何已有结果文件。

统计口径（06 §19.2 L6）：主数 = sto 均值；95% CI = 分层自助，单位 (seed, 窗口)——每个
窗口内对 seed 重采样（与 benchmark.py 的 rliable 口径同一种分层）。只有 1 个 seed 的方法
（参照策略、dagger-bfs s0）seed 维没有可采的，改为对窗口重采样，`ci_kind` 列标明。
IQM 只进 CSV。

产出（`<out_dir>/`）：
  second-organ-curve.png        双栏：左 C16、右 PANDA，同 y 轴、同图例
  panda-by-tier.png             PANDA 三档（lo / mid / hi）× L 的 PPO sto 成功率
  tables/second-organ-curve.csv 两个数据集 × 方法 × L 的长表（图的数据）
  tables/second-organ-seeds.csv 各 seed 的 sto 均值（图上的空心点）
  tables/panda-main.csv         PANDA：方法 × L（sto 均值 [CI]、IQM、det、tiles_observed）
  tables/panda-by-tier.csv      PANDA：三档 × L（PPO 两条线与 classifier-descent）
  tables/panda-by-cancer-frac.csv  PANDA：按 cancer_frac 绝对分箱（<1% / 1–5% / …）× L × 方法
  tables/panda-vs-c16.csv       同 L 并排：PPO / cd / random / bfs 步数中位 / 可解窗口数
  results/references-panda.csv  PANDA 参照策略的汇总行（不进仓库）
"""

import argparse
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

LS = ["3", "4", "5", "6", "full"]
VIEW_MM = {"3": "0.5 mm", "4": "1 mm", "5": "2 mm", "6": "4 mm"}   # 4^(L−1) 块 × 124 µm
POLICY_DIRS = ["records/*/policies", "results/policies-panda"]

DATASETS = {
    "c16": {
        "title": "CAMELYON16 lymph node (val 47 slides)",
        "ppo": {"3": "main-ppo-virchow2-l3", "4": "abl-F-l4", "5": "main-ppo-virchow2-l5",
                "6": "abl-F-l6", "full": "main-ppo-virchow2-lfull"},
        "ppo_ent": {"3": "gap2-A-ent-l3", "4": "gap2-A-ent-l4", "5": "gap2-A-ent-l5",
                    "6": "gap-D-ent-l6", "full": "gap-D-ent-lfull"},
        "ref": "{policy}-c16val-L{L}.csv",
        "dagger": "dagger-bfs-virchow2-l{L}",
        "window_stats": "records/2026-10-08-visuals-probes/windows/window-stats.csv",
        "eval_windows": "splits/c16-eval-windows.csv", "split_csv": "splits/c16.csv",
        "tiers": ("macro", "micro", "itc"),
    },
    "panda": {
        "title": "PANDA prostate biopsy, Radboud (val 150 slides)",
        "ppo": {L: f"panda-base-l{L}" for L in LS},
        "ppo_ent": {L: f"panda-ent-l{L}" for L in LS},
        "ref": "{policy}-pandaval-L{L}.csv",
        "dagger": "dagger-bfs-panda-l{L}",
        "window_stats": "{out_dir}/windows/panda-window-stats.csv",
        "eval_windows": "splits/panda-eval-windows.csv", "split_csv": "splits/panda.csv",
        "tiers": ("lo", "mid", "hi"),
    },
}
# 图例顺序固定；颜色跟着方法走（PPO 两条线同色、线型区分；random 是中性灰的下界）
METHODS = [("ppo", "PPO, ent_coef 0", "#2a78d6", "-", "o"),
           ("ppo_ent", "PPO, ent_coef 0.01", "#2a78d6", "--", "s"),
           ("classifier-descent", "classifier-descent (supervised)", "#eb6834", "-", "D"),
           ("dagger-bfs", "dagger-bfs (imitation)", "#1baf7a", "-", "^"),
           ("random", "random", "#8a8a85", ":", "x")]


def run_dirs(name):
    """runs/<date>-<hhmm>-<name>-s<k> 里已完成评估的 -> {seed: dir}（同名取最新）。"""
    out = {}
    for d in sorted(glob.glob(os.path.join("runs", f"20*-{name}-s*"))):
        base = os.path.basename(d)
        if base[16:].rsplit("-s", 1)[0] != name:
            continue
        out[int(base.rsplit("-s", 1)[1])] = d
    return out


def load_ppo(name):
    frames = []
    for seed, d in sorted(run_dirs(name).items()):
        f = os.path.join(d, "eval-final.csv")
        if not os.path.exists(f):
            continue
        x = pd.read_csv(f, usecols=lambda c: c not in ("actions", "positions"))
        x["seed"] = seed
        frames.append(x)
    return pd.concat(frames, ignore_index=True) if frames else None


def load_dagger(name):
    frames = []
    for seed, d in sorted(run_dirs(name).items()):
        if not os.path.exists(os.path.join(d, ".done")):
            continue
        for mode in ("det", "sto"):
            f = os.path.join(d, "log", f"eval_{mode}_episodes.csv")
            if not os.path.exists(f):
                continue
            x = pd.read_csv(f)
            x = x[x["timesteps"] == x["timesteps"].max()].copy()   # 最后一轮 = 最终策略
            x["mode"], x["seed"] = mode, seed
            x["key"] = x["slide"] + "|" + x["window"].astype(str)
            frames.append(x)
    return pd.concat(frames, ignore_index=True) if frames else None


def load_ref(pattern, policy, L):
    name = pattern.format(policy=policy, L="null" if L == "full" else L)
    hits = sorted(h for d in POLICY_DIRS for h in glob.glob(os.path.join(d, name)))
    if not hits:
        return None, None
    x = pd.read_csv(hits[-1])
    x["mode"], x["seed"] = "sto", 0
    x["key"] = x["slide"] + "|" + x["window"].astype(str)
    if "tiles_observed" not in x or x["tiles_observed"].isna().all():
        x["tiles_observed"] = x["tiles_viewed"]
    return x, hits[-1]


def mean_ci(df, reps=5000, seed=0):
    """sto 逐 episode 行 -> 均值、分层自助 95% CI、IQM、各 seed 均值。"""
    from scipy import stats
    m = df.pivot_table(index="seed", columns="key", values="success", aggfunc="mean")
    m = m.dropna(axis=1).to_numpy(float)                       # (n_seed, n_window)
    n_s, n_w = m.shape
    rng = np.random.default_rng(seed)
    if n_s > 1:
        kind = "seeds within window"
        idx = rng.integers(n_s, size=(reps, n_s, n_w))
        bs = np.take_along_axis(np.broadcast_to(m, (reps, n_s, n_w)), idx, 1).mean((1, 2))
    else:
        kind = "windows (1 seed)"
        bs = m[0][rng.integers(n_w, size=(reps, n_w))].mean(1)
    return {"sto": float(m.mean()), "ci_lo": float(np.percentile(bs, 2.5)),
            "ci_hi": float(np.percentile(bs, 97.5)), "ci_kind": kind,
            "sto_iqm": float(stats.trim_mean(m.ravel(), 0.25)),
            "n_seeds": n_s, "n_windows": n_w, "seed_means": m.mean(1).tolist()}


def summarize(df, method, L, source=""):
    sto = df[df["mode"] == "sto"]
    row = {"method": method, "L": L, **mean_ci(sto)}
    det = df[df["mode"] == "det"]
    row["det"] = float(det["success"].mean()) if len(det) else float("nan")
    row["tiles_observed"] = float(sto["tiles_observed"].mean())
    row["steps_mean"] = float(sto["steps"].mean())
    row["source"] = source
    return row


def collect(ds_name, out_dir):
    """-> (汇总行, 各 seed 行, 逐 episode sto 帧 {(method, L): df})。"""
    ds = DATASETS[ds_name]
    rows, seeds, frames = [], [], {}
    for L in LS:
        for method in ("ppo", "ppo_ent"):
            df = load_ppo(ds[method][L])
            if df is None:
                continue
            r = summarize(df, method, L, ds[method][L])
            frames[(method, L)] = df[df["mode"] == "sto"]
            rows.append(r)
        for policy, method in (("random", "random"), ("bfs", "bfs"),
                               ("classifier-descent-virchow2", "classifier-descent")):
            df, src = load_ref(ds["ref"], policy, L)
            if df is None:
                continue
            frames[(method, L)] = df
            rows.append(summarize(df, method, L, src))
        df = load_dagger(ds["dagger"].format(L=L))
        if df is not None:
            frames[("dagger-bfs", L)] = df[df["mode"] == "sto"]
            rows.append(summarize(df, "dagger-bfs", L, ds["dagger"].format(L=L)))
    for r in rows:
        r["dataset"] = ds_name
        for k, v in enumerate(r.pop("seed_means")):
            seeds.append({"dataset": ds_name, "method": r["method"], "L": r["L"],
                          "seed_rank": k, "sto": v})
    return rows, seeds, frames


def window_info(ds_name, out_dir):
    ds = DATASETS[ds_name]
    ws = pd.read_csv(ds["window_stats"].format(out_dir=out_dir), dtype={"L": str})
    ws = ws.set_index("L")
    ew = pd.read_csv(ds["eval_windows"])
    val = set(pd.read_csv(ds["split_csv"]).query("split == 'val'")["slide"])
    ew = ew[ew["slide"].isin(val)]
    l_full = float(ew[pd.to_numeric(ew["levels"], errors="coerce").isna()]["L_full"].median())
    return ws, l_full


def figure(table, seeds, info, out_png):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.9), dpi=120, sharey=True)
    xs = {L: i for i, L in enumerate(LS)}
    xs["full"] = len(LS) - 1 + 0.35          # full 与数字档之间留一点空：它不是「L=7」
    for ax, ds_name in zip(axes, ("c16", "panda")):
        ws, l_full = info[ds_name]
        t = table[table["dataset"] == ds_name]
        for method, label, color, ls, mk in METHODS:
            g = t[t["method"] == method].set_index("L").reindex(LS).dropna(subset=["sto"])
            if g.empty:
                continue
            x = [xs[L] for L in g.index]
            ax.plot(x, g["sto"], color=color, ls=ls, lw=2, marker=mk, ms=6,
                    markeredgecolor=color if mk == "x" else "white", markeredgewidth=1.0,
                    zorder=3)
            if method.startswith("ppo"):
                ax.fill_between(x, g["ci_lo"], g["ci_hi"], color=color, alpha=0.13, lw=0)
                s = seeds[(seeds["dataset"] == ds_name) & (seeds["method"] == method)]
                off = -0.07 if method == "ppo" else 0.07
                ax.scatter([xs[L] + off for L in s["L"]], s["sto"], s=16, facecolors="none",
                           edgecolors=color, linewidths=0.9, zorder=2)
        ticks = []
        for L in LS:
            if L == "full":
                ticks.append(f"full\n(median L {l_full:g})\n"
                             f"{float(ws.loc[L, 'target_tiles_per_window']):,.0f} tiles")
            else:
                ticks.append(f"L={L}\n{VIEW_MM[L]}\n{4 ** (int(L) - 1):,} tiles")
        ax.set_xticks([xs[L] for L in LS])
        ax.set_xticklabels(ticks, fontsize=8.5)
        ax.set_xlim(-0.3, xs["full"] + 0.3)
        ax.set_ylim(-0.03, 1.03)
        ax.set_title(DATASETS[ds_name]["title"], fontsize=10.5, loc="left")
        ax.grid(axis="y", color="#e6e5df", lw=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color("#b5b4ab")
        ax.tick_params(colors="#55554f")
        ax.set_xlabel("window L · start field of view · target-level tiles in the window",
                      fontsize=9, color="#55554f")
    axes[0].set_ylabel("success rate (stochastic policy, mean; band = 95% CI)", fontsize=9.5)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=c, ls=ls, lw=2, marker=mk, ms=6,
                markeredgecolor=c if mk == "x" else "white") for _, _, c, ls, mk in METHODS]
    lab = [m[1] for m in METHODS]
    fig.legend(h, lab, loc="upper center", ncol=len(h), fontsize=8.8, frameon=False,
               bbox_to_anchor=(0.5, 1.0))
    fig.text(0.5, 0.005, "Same target-level pixel size (0.486 µm/px) and tile (124 µm) in both; "
             "bfs (shortest path) = 1.0 everywhere, not drawn. Hollow points: individual seeds.",
             ha="center", fontsize=8, color="#55554f")
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    fig.savefig(out_png)
    plt.close(fig)
    print("wrote", out_png, os.path.getsize(out_png) // 1024, "KB")


def tier_table(frames, tiers, split_csv):
    label = dict(pd.read_csv(split_csv)[["slide", "class"]].values)
    rows = []
    for (method, L), df in frames.items():
        if method not in ("ppo", "ppo_ent", "classifier-descent", "random"):
            continue
        tier = df["slide"].map(label)
        for c in tiers:
            g = df[tier == c]
            if len(g):
                rows.append({"tier": c, "L": L, "method": method,
                             "sto": round(float(g["success"].mean()), 4),
                             "n_windows": int(g["key"].nunique()), "n_episodes": len(g)})
    return pd.DataFrame(rows)


def tier_figure(tt, tiers, out_png):
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4), dpi=120, sharey=True)
    colors = {"lo": "#86b6ef", "mid": "#3987e5", "hi": "#104281"}   # 有序档：同色相由浅到深
    for ax, (method, title) in zip(axes, (("ppo", "PPO, ent_coef 0"),
                                          ("ppo_ent", "PPO, ent_coef 0.01"))):
        for c in tiers:
            g = tt[(tt["method"] == method) & (tt["tier"] == c)].set_index("L").reindex(LS)
            ax.plot(range(len(LS)), g["sto"], color=colors[c], lw=2, marker="o", ms=6,
                    markeredgecolor="white", label=f"{c} (cancer area tertile)")
        ax.set_xticks(range(len(LS)))
        ax.set_xticklabels([f"L={L}" if L != "full" else "full" for L in LS])
        ax.set_ylim(-0.03, 1.03)
        ax.set_title(title, fontsize=10, loc="left")
        ax.grid(axis="y", color="#e6e5df", lw=0.8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("success rate (sto mean, 3 seeds)", fontsize=9)
    axes[1].legend(fontsize=8, frameon=False)
    fig.suptitle("PANDA: success by cancer-area tier", fontsize=10.5, x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)
    print("wrote", out_png)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", required=True)
    a = p.parse_args()
    tdir = os.path.join(a.out_dir, "tables")
    os.makedirs(tdir, exist_ok=True)
    rows, seeds, frames, info = [], [], {}, {}
    for ds_name in DATASETS:
        r, s, f = collect(ds_name, a.out_dir)
        rows += r
        seeds += s
        frames[ds_name] = f
        info[ds_name] = window_info(ds_name, a.out_dir)
    cols = ["dataset", "method", "L", "sto", "ci_lo", "ci_hi", "ci_kind", "sto_iqm", "det",
            "tiles_observed", "steps_mean", "n_seeds", "n_windows", "source"]
    table = pd.DataFrame(rows)[cols]
    seeds = pd.DataFrame(seeds)
    table.round(4).to_csv(os.path.join(tdir, "second-organ-curve.csv"), index=False)
    seeds.round(4).to_csv(os.path.join(tdir, "second-organ-seeds.csv"), index=False)
    panda = table[table["dataset"] == "panda"].drop(columns=["dataset"])
    panda.round(4).to_csv(os.path.join(tdir, "panda-main.csv"), index=False)
    os.makedirs("results", exist_ok=True)
    panda[~panda["method"].str.startswith("ppo")].round(4).to_csv(
        "results/references-panda.csv", index=False)

    tt = tier_table(frames["panda"], DATASETS["panda"]["tiers"], DATASETS["panda"]["split_csv"])
    tt.to_csv(os.path.join(tdir, "panda-by-tier.csv"), index=False)

    # 按绝对面积比例分箱（三分位的档把 < 5% 的片都并进了 lo；任务书原定切点 1% / 5% 单列）
    frac = dict(pd.read_csv(DATASETS["panda"]["split_csv"])[["slide", "cancer_frac"]].values)
    bins, names = [0, 0.01, 0.05, 0.185, 0.371, 1.0], ["<1%", "1-5%", "5-18%", "18-37%", ">37%"]
    rows_b = []
    for (method, L), df in frames["panda"].items():
        if method not in ("ppo", "ppo_ent", "classifier-descent", "dagger-bfs", "random"):
            continue
        b = pd.cut(df["slide"].map(frac), bins, labels=names)
        for name in names:
            g = df[b == name]
            if len(g):
                rows_b.append({"cancer_frac_bin": name, "L": L, "method": method,
                               "sto": round(float(g["success"].mean()), 4),
                               "n_slides": int(g["slide"].nunique()), "n_episodes": len(g)})
    pd.DataFrame(rows_b).to_csv(os.path.join(tdir, "panda-by-cancer-frac.csv"), index=False)

    both = []
    for L in LS:
        row = {"L": L}
        for ds_name in ("panda", "c16"):
            ws, l_full = info[ds_name]
            t = table[(table["dataset"] == ds_name) & (table["L"] == L)].set_index("method")
            for m in ("ppo", "ppo_ent", "classifier-descent", "dagger-bfs", "random", "bfs"):
                row[f"{ds_name}_{m}"] = round(float(t.loc[m, "sto"]), 4) if m in t.index else ""
            row[f"{ds_name}_bfs_steps_median"] = ws.loc[L, "bfs_median_eval"]
            row[f"{ds_name}_n_solvable_val"] = ws.loc[L, "n_solvable"]
            row[f"{ds_name}_n_eval_windows"] = ws.loc[L, "n_eval"]
            row[f"{ds_name}_target_tiles"] = ws.loc[L, "target_tiles_per_window"]
            row[f"{ds_name}_L_full_median"] = l_full
        both.append(row)
    pd.DataFrame(both).to_csv(os.path.join(tdir, "panda-vs-c16.csv"), index=False)

    figure(table, seeds, info, os.path.join(a.out_dir, "second-organ-curve.png"))
    if not tt.empty and (tt["method"] == "ppo").any():
        tier_figure(tt, DATASETS["panda"]["tiers"], os.path.join(a.out_dir, "panda-by-tier.png"))
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(table.drop(columns=["source", "ci_kind"]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
