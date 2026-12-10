"""任务书 32 步骤 3 的两张图。

    python scripts/plot_ablations.py --cells results/ablations-cells.csv --out_dir records/<date>-ablations

  difficulty-curve.png  PPO × E* 在 L ∈ {3, …, 8, full} 的 sto / det / pass^8（3 seeds 均值，sto 带 seed
                        最小–最大），横轴 = 目标层要搜的 tile 数 4^(L−1)（对数）；下面一格并排该档评估
                        窗口的 bfs 最短步数分布（中位数 + 四分位 + 范围）。full 画在 L_full 中位数处。
  sfl-shares.png        E2（SFL）各档 L 被抽到的比例随训练步数的变化（3 seeds 均值，每 10k 步一个点），
                        堆叠面积；颜色 = 单一色相由浅到深（L 是有序量）。
同时写出两张图的数据 csv（difficulty-curve.csv / sfl-shares.csv）。

v0.3.8（任务书 34-C / 34-E）：`--gap_table results/gap-table.csv --cells results/gap-cells.csv` 时改画
  difficulty-curve.png       L = 2 … 9 + full（L=4/6/8 与主表四档 5 seeds，L=2/9 3 seeds）：sto 均值与
                             IQM 两条线、各 seed 散点、random 参照；横轴每档标 tile 数 / 起点视野 / 等效倍率
  difficulty-curve-quad.png  quad vs seven 两条曲线同图（各 3 seeds）
v0.3.9（任务书 35-A）：`--gap_group A --gap_table results/gap2-table.csv --cells results/gap2-cells.csv`
  时 difficulty-curve.png 画两条线：`ent_coef 0`（group 里的 `l<L>`，实线）与 `ent_coef 0.01`
  （`ent-l<L>`，虚线），都是 sto IQM + 95% CI（rliable，分层自助），各 seed 的 sto 均值作散点；
  difficulty-curve.csv 多出 ent_* 列。group 里没有 `ent-l*` 时与 34 的图相同。
"""
import argparse
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#104281", "#0d366b"]


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def difficulty(cells, windows_csv, out_dir):
    c = cells[(cells["group"] == "F")]
    wt = pd.read_csv(windows_csv)
    val = set(pd.read_csv("splits/c16.csv").query("split == 'val'")["slide"])
    wt = wt[wt["slide"].isin(val)]
    lv = pd.to_numeric(wt["levels"], errors="coerce")
    l_full = float(wt[lv.isna()]["L_full"].median())
    rows = []
    for L in ["3", "4", "5", "6", "7", "8", "full"]:
        x = c[c["L"].astype(str) == L]
        if x.empty:
            continue
        s = x[x["mode"] == "sto"].iloc[0]
        d = x[x["mode"] == "det"].iloc[0]
        b = wt[lv.isna()]["bfs_steps"] if L == "full" else wt[lv == int(L)]["bfs_steps"]
        Ln = l_full if L == "full" else int(L)
        rows.append({"L": L, "tiles": 4 ** (Ln - 1), "sto": s["success_rate"],
                     "sto_seed_min": s["seed_min"], "sto_seed_max": s["seed_max"],
                     "sto_iqm": s["iqm"], "sto_ci_lo": s["ci_lo"], "sto_ci_hi": s["ci_hi"],
                     "det": d["success_rate"], "pass8": s["pass^8"], "success_at_8": s["success_at_8"],
                     "n_windows": int(s["n_windows"]), "max_step": int(s["max_step"]),
                     "bfs_median": float(b.median()), "bfs_q1": float(b.quantile(0.25)),
                     "bfs_q3": float(b.quantile(0.75)), "bfs_min": int(b.min()),
                     "bfs_max": int(b.max()), "steps_mean": s["mean_ep_length"],
                     "tiles_observed": s["tiles_observed_mean"]})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "difficulty-curve.csv"), index=False, float_format="%.4f")

    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(7.2, 6.2), sharex=True,
                                  gridspec_kw={"height_ratios": [3, 1.4], "hspace": 0.12})
    fig.patch.set_facecolor(SURFACE)
    x = df["tiles"].to_numpy(float)
    style(ax)
    ax.fill_between(x, df["sto_seed_min"], df["sto_seed_max"], color=BLUE, alpha=0.15, linewidth=0)
    for col, color, name in (("sto", BLUE, "sto（8 条 / 窗口的均值）"), ("det", ORANGE, "det（argmax）"),
                             ("pass8", AQUA, "pass^8（8 条全成功）")):
        ax.plot(x, df[col], color=color, linewidth=2, marker="o", markersize=7,
                markeredgecolor=SURFACE, markeredgewidth=2, label=name)
    for xi, yi in zip(x, df["sto"]):
        ax.annotate("%.2f" % yi, (xi, yi), textcoords="offset points", xytext=(0, 9),
                    ha="center", fontsize=9, color=INK)
    ax.set_ylim(-0.03, 1.05)
    ax.set_ylabel("成功率（c16 val，3 seeds 均值）", color=MUTED, fontsize=10)
    ax.legend(frameon=False, fontsize=9, loc="upper right", labelcolor=INK)
    ax.set_title("难度曲线：PPO × virchow2，窗口跨的层数 L 从 3 到 full", color=INK, fontsize=11,
                 loc="left")
    style(ax2)
    ax2.vlines(x, df["bfs_min"], df["bfs_max"], color=GRID, linewidth=2)
    ax2.vlines(x, df["bfs_q1"], df["bfs_q3"], color=MUTED, linewidth=5)
    ax2.plot(x, df["bfs_median"], linestyle="none", marker="o", markersize=7, color=INK,
             markeredgecolor=SURFACE, markeredgewidth=2)
    ax2.plot(x, df["max_step"], linestyle="none", marker="_", markersize=14, color=ORANGE)
    ax2.annotate("max_step", (x[-1], df["max_step"].iloc[-1]), textcoords="offset points",
                 xytext=(-8, -3), ha="right", fontsize=8, color=MUTED)
    ax2.set_ylabel("bfs 最短步数", color=MUTED, fontsize=10)
    ax2.set_xscale("log")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"L={r.L}\n{int(r.tiles):,}" for r in df.itertuples()], fontsize=9)
    ax2.minorticks_off()
    ax2.set_xlabel("目标层要搜的 tile 数 4^(L−1)（对数；full 画在 L_full 中位数 %d 处）" % l_full,
                   color=MUTED, fontsize=10)
    fig.savefig(os.path.join(out_dir, "difficulty-curve.png"), dpi=110, bbox_inches="tight",
                facecolor=SURFACE)
    plt.close(fig)
    print(df.to_string(index=False, float_format=lambda v: "%.3f" % v))


def sfl(out_dir):
    frames = []
    for d in sorted(glob.glob("runs/*-abl-E-sfl-s*")):
        f = os.path.join(d, "log", "sfl_weights.csv")
        if os.path.exists(f) and os.path.exists(os.path.join(d, ".done")):
            x = pd.read_csv(f)
            x["seed"] = int(d.rsplit("-s", 1)[1])
            frames.append(x)
    if not frames:
        print("no sfl runs")
        return
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(os.path.join(out_dir, "sfl-weights-all-seeds.csv"), index=False, float_format="%.4f")
    m = df.groupby("timesteps").mean(numeric_only=True).reset_index()
    tiers = [c[len("drawn_L"):] for c in m.columns if c.startswith("drawn_L")]
    m.to_csv(os.path.join(out_dir, "sfl-shares.csv"), index=False, float_format="%.4f")
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    fig.patch.set_facecolor(SURFACE)
    style(ax)
    ys = [m[f"drawn_L{t}"].to_numpy() for t in tiers]
    ax.stackplot(m["timesteps"], ys, colors=RAMP[:len(tiers)], edgecolor=SURFACE, linewidth=1.2)
    top = np.cumsum([y[-1] for y in ys])
    bottom = top - np.array([y[-1] for y in ys])
    # 标签位置：先取各层中点，自上而下保证间距 ≥ 0.05、不超出 1（小份额的几档挤在顶上）
    mids = list((bottom + top) / 2)
    ceil = 0.99
    for i in range(len(mids) - 1, -1, -1):
        mids[i] = min(mids[i], ceil)
        ceil = mids[i] - 0.05
    for t, lo, hi, mid in zip(tiers, bottom, top, mids):
        ax.annotate(f"L={t}  {hi - lo:.1%}", (m["timesteps"].iloc[-1], mid),
                    textcoords="offset points", xytext=(6, -3), fontsize=9, color=INK,
                    annotation_clip=False)
    ax.set_xlim(m["timesteps"].min(), m["timesteps"].max())
    ax.set_ylim(0, 1)
    ax.set_xlabel("训练步数", color=MUTED, fontsize=10)
    ax.set_ylabel("该 10k 步区间内被抽到的 episode 占比", color=MUTED, fontsize=10)
    ax.set_title("SFL 采样：各档 L 被抽到的比例（3 seeds 均值）", color=INK, fontsize=11, loc="left")
    fig.savefig(os.path.join(out_dir, "sfl-shares.png"), dpi=110, bbox_inches="tight",
                facecolor=SURFACE)
    plt.close(fig)
    cols = ["timesteps"] + [f"drawn_L{t}" for t in tiers] + [f"p_L{t}" for t in tiers] + ["mix"]
    print(m[cols].iloc[[0, len(m) // 4, len(m) // 2, -1]].to_string(index=False,
                                                                     float_format=lambda v: "%.3f" % v))


# ---------------- v0.3.8（任务书 34-C / 34-E）：完整难度曲线 L = 2 … 9 + full，quad 对照 ----------------

# docs/09-paper-facts.md §3：起点视野边长 / 起点等效倍率
PHYS = {"2": ("0.25 mm", "10×"), "3": ("0.5 mm", "5×"), "4": ("1 mm", "2.5×"),
        "5": ("2 mm", "1.25×"), "6": ("4 mm", "0.6×"), "7": ("8 mm", "0.3×"),
        "8": ("16 mm", "0.15×"), "9": ("32 mm", "0.08×"), "full": ("整片", "缩略图")}
GAP_LS = ["2", "3", "4", "5", "6", "7", "8", "9", "full"]


def _ref_rate(pattern, L):
    """参照策略 CSV（run_policy 输出）的成功率均值；多个目录里取最后一个存在的。"""
    name = pattern.format(L="null" if L == "full" else L)
    hits = sorted(glob.glob(os.path.join("records", "*", "policies", name)))
    if not hits:
        return np.nan, np.nan
    x = pd.read_csv(hits[-1])
    return float(x["success"].mean()), float(x["tiles_viewed"].mean())


def _l_full(windows_csv):
    wt = pd.read_csv(windows_csv)
    val = set(pd.read_csv("splits/c16.csv").query("split == 'val'")["slide"])
    wt = wt[wt["slide"].isin(val)]
    lv = pd.to_numeric(wt["levels"], errors="coerce")
    return float(wt[lv.isna()]["L_full"].median())


def _xticks(ax, df, l_full):
    ax.set_xscale("log")
    ax.set_xticks(df["tiles"].to_numpy(float))
    ax.set_xticklabels([f"L={r.L}\n{int(r.tiles):,}\n{PHYS[r.L][0]}\n{PHYS[r.L][1]}"
                        for r in df.itertuples()], fontsize=8.5)
    ax.minorticks_off()
    ax.set_xlabel("窗口 L · 目标层要搜的 tile 数 4^(L−1)（对数；full 画在 L_full 中位数 %d 处）"
                  " · 起点视野边长 · 起点等效倍率" % l_full, color=MUTED, fontsize=9.5)


def difficulty_gap(cells, table, windows_csv, out_dir, group="C"):
    """difficulty-curve.png：group C（L=2、9 新跑 3 seeds；4 / 6 / 8 为 5 seeds；3 / 5 / 7 / full 主表
    5 seeds）。sto 均值与 IQM 两条线、各 seed 散点、random 参照。
    group 里有 `ent-l<L>` 变体（v0.3.9，35-A）时改画 ent_coef 0 / 0.01 两条 IQM 线。"""
    c = cells[cells["group"] == group]
    t = table[(table["group"] == group) & (table["mode"] == "sto")]
    two = c["variant"].astype(str).str.startswith("ent-l").any()
    l_full = _l_full(windows_csv)
    rows, seeds = [], []
    for L in GAP_LS:
        x = c[c["variant"] == "l" + L]
        if x.empty:
            continue
        s, d = x[x["mode"] == "sto"].iloc[0], x[x["mode"] == "det"].iloc[0]
        tiles = 4 ** ((l_full if L == "full" else int(L)) - 1)
        rnd, _ = _ref_rate("random-c16val-L{L}.csv", L)
        rows.append({"L": L, "tiles": tiles, "view": PHYS[L][0], "magnification": PHYS[L][1],
                     "n_seeds": int(s["n_seeds"]), "sto": s["success_rate"], "sto_iqm": s["iqm"],
                     "sto_ci_lo": s["ci_lo"], "sto_ci_hi": s["ci_hi"],
                     "sto_seed_min": s["seed_min"], "sto_seed_max": s["seed_max"],
                     "det": d["success_rate"], "pass8": s["pass^8"],
                     "success_at_8": s["success_at_8"], "n_windows": int(s["n_windows"]),
                     "max_step": int(s["max_step"]), "steps_mean": s["mean_ep_length"],
                     "success_steps_mean": s.get("success_steps_mean", np.nan),
                     "tiles_observed": s["tiles_observed_mean"], "random": rnd,
                     "entropy_rollout": s.get("entropy_rollout", np.nan)})
        for r in t[t["variant"] == "l" + L].itertuples():
            seeds.append({"L": L, "tiles": tiles, "seed": r.seed, "sto": r.success_rate})
        e = c[c["variant"] == "ent-l" + L]
        if two and not e.empty:
            es, ed = e[e["mode"] == "sto"].iloc[0], e[e["mode"] == "det"].iloc[0]
            rows[-1].update({"ent_n_seeds": int(es["n_seeds"]), "ent_sto": es["success_rate"],
                             "ent_sto_iqm": es["iqm"], "ent_sto_ci_lo": es["ci_lo"],
                             "ent_sto_ci_hi": es["ci_hi"], "ent_sto_seed_min": es["seed_min"],
                             "ent_sto_seed_max": es["seed_max"], "ent_det": ed["success_rate"],
                             "ent_pass8": es["pass^8"],
                             "ent_entropy_rollout": es.get("entropy_rollout", np.nan)})
            for r in t[t["variant"] == "ent-l" + L].itertuples():
                seeds.append({"L": L, "tiles": tiles, "seed": r.seed, "ent_sto": r.success_rate})
    df, sd = pd.DataFrame(rows), pd.DataFrame(seeds)
    df.to_csv(os.path.join(out_dir, "difficulty-curve.csv"), index=False, float_format="%.4f")
    sd.to_csv(os.path.join(out_dir, "difficulty-curve-seeds.csv"), index=False, float_format="%.4f")

    if two:
        _two_curves(df, sd, l_full, out_dir)
        print(df.to_string(index=False, float_format=lambda v: "%.3f" % v))
        return
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    fig.patch.set_facecolor(SURFACE)
    style(ax)
    x = df["tiles"].to_numpy(float)
    ax.plot(x, df["random"], color=MUTED, linewidth=1.4, linestyle=(0, (4, 3)), marker="s",
            markersize=4, label="random（8 条 / 窗口）")
    ax.plot(x, df["sto_iqm"], color=ORANGE, linewidth=2, marker="D", markersize=5.5,
            markeredgecolor=SURFACE, markeredgewidth=1.5, label="PPO sto IQM")
    ax.plot(x, df["sto"], color=BLUE, linewidth=2.2, marker="o", markersize=7,
            markeredgecolor=SURFACE, markeredgewidth=2, label="PPO sto 均值（seed 均值）")
    ax.scatter(sd["tiles"], sd["sto"], s=16, facecolor="none", edgecolor=BLUE, linewidth=1.0,
               alpha=0.75, zorder=3, label="各 seed")
    top = np.fmax(np.fmax(df["sto"], df["sto_seed_max"]), df["sto_iqm"]).to_numpy(float)
    for xi, yi, yt, n in zip(x, df["sto"], top, df["n_seeds"]):
        ax.annotate("%.2f\n(n=%d)" % (yi, n), (xi, yt), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=8.5, color=INK)
    ax.set_ylim(-0.04, 1.12)
    ax.set_ylabel("成功率（c16 val 固定窗口）", color=MUTED, fontsize=10)
    ax.legend(frameon=False, fontsize=9, loc="upper right", labelcolor=INK)
    ax.set_title("难度曲线：PPO × virchow2，L = 2 … 9 + full", color=INK, fontsize=11, loc="left")
    _xticks(ax, df, l_full)
    fig.savefig(os.path.join(out_dir, "difficulty-curve.png"), dpi=110, bbox_inches="tight",
                facecolor=SURFACE)
    plt.close(fig)
    print(df.to_string(index=False, float_format=lambda v: "%.3f" % v))


def _two_curves(df, sd, l_full, out_dir):
    """35-A：ent_coef 0（实线）与 0.01（虚线）两条 sto IQM 线 + 95% CI 带；细线 = sto 均值，
    散点 = 各 seed 的 sto 均值（IQM 在两端会贴 1 / 0，均值线保留中间档的差别）。"""
    fig, ax = plt.subplots(figsize=(9.0, 5.2))
    fig.patch.set_facecolor(SURFACE)
    style(ax)
    x = df["tiles"].to_numpy(float)
    ax.plot(x, df["random"], color=MUTED, linewidth=1.3, linestyle=(0, (1, 2)), marker="s",
            markersize=3.5, label="random（8 条 / 窗口）")
    for pre, color, ls, mk, name, dx in (
            ("", BLUE, "-", "o", "PPO，ent_coef 0（主表默认）", 0.93),
            ("ent_", ORANGE, (0, (5, 3)), "D", "PPO，ent_coef 0.01", 1.075)):
        y = df[pre + "sto_iqm"].to_numpy(float)
        ok = ~np.isnan(y)
        lo, hi = df[pre + "sto_ci_lo"].to_numpy(float), df[pre + "sto_ci_hi"].to_numpy(float)
        ax.fill_between(x[ok], lo[ok], hi[ok], color=color, alpha=0.16, linewidth=0)
        ax.plot(x[ok], y[ok], color=color, linewidth=2.2, linestyle=ls, marker=mk, markersize=6.5,
                markeredgecolor=SURFACE, markeredgewidth=1.6, label=name + " · sto IQM，带 = 95% CI")
        ym = df[pre + "sto"].to_numpy(float)
        ax.plot(x[ok] * dx, ym[ok], color=color, linewidth=1.0, alpha=0.55, linestyle=ls,
                label="sto 均值（seed 均值，细线）" if pre == "" else None)
        col = pre + "sto"
        if col in sd:
            q = sd.dropna(subset=[col])
            ax.scatter(q["tiles"] * dx, q[col], s=15, facecolor="none", edgecolor=color,
                       linewidth=1.0, alpha=0.8, zorder=3,
                       label="各 seed 的 sto 均值" if pre == "" else None)
        n = df[pre + "n_seeds"].to_numpy(float)
        for xi, yi, ni in zip(x[ok], y[ok], n[ok]):
            ax.annotate("%.2f (n=%d)" % (yi, ni), (xi, yi), textcoords="offset points",
                        xytext=(0, 9 if pre == "" else -15), ha="center", fontsize=7.6, color=color)
    ax.set_ylim(-0.08, 1.12)
    ax.set_ylabel("成功率（c16 val 固定窗口，sto 8 条 / 窗口）", color=MUTED, fontsize=10)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right", labelcolor=INK)
    ax.set_title("难度曲线：PPO × virchow2，ent_coef 0 与 0.01，L = 2 … 9 + full", color=INK,
                 fontsize=11, loc="left")
    _xticks(ax, df, l_full)
    fig.savefig(os.path.join(out_dir, "difficulty-curve.png"), dpi=110, bbox_inches="tight",
                facecolor=SURFACE)
    plt.close(fig)


def difficulty_quad(cells, table, windows_csv, out_dir):
    """difficulty-curve-quad.png：group E，quad vs seven 同图（各 3 seeds 均值 + seed 范围）。"""
    c = cells[(cells["group"] == "E") & (cells["mode"] == "sto")]
    d = cells[(cells["group"] == "E") & (cells["mode"] == "det")]
    l_full = _l_full(windows_csv)
    rows = []
    for L in ["3", "4", "5", "6", "7", "full"]:
        row = {"L": L, "tiles": 4 ** ((l_full if L == "full" else int(L)) - 1)}
        for a in ("seven", "quad"):
            x, y = c[c["variant"] == f"{a}-l{L}"], d[d["variant"] == f"{a}-l{L}"]
            if x.empty:
                continue
            s = x.iloc[0]
            pat = "random-c16val-L{L}.csv" if a == "seven" else "random-quad-c16val-L{L}.csv"
            bfs = "bfs-c16val-L{L}.csv" if a == "seven" else "bfs-quad-c16val-L{L}.csv"
            hits = sorted(glob.glob(os.path.join("records", "*", "policies",
                                                 bfs.format(L="null" if L == "full" else L))))
            b = pd.read_csv(hits[-1]) if hits else None
            row.update({f"{a}_sto": s["success_rate"], f"{a}_iqm": s["iqm"],
                        f"{a}_seed_min": s["seed_min"], f"{a}_seed_max": s["seed_max"],
                        f"{a}_det": y.iloc[0]["success_rate"] if len(y) else np.nan,
                        f"{a}_success_steps": s.get("success_steps_mean", np.nan),
                        f"{a}_tiles_observed": s["tiles_observed_mean"],
                        f"{a}_random": _ref_rate(pat, L)[0],
                        f"{a}_bfs_success": float(b["success"].mean()) if b is not None else np.nan,
                        f"{a}_bfs_steps": float(b[b["success"] > 0]["steps"].mean())
                        if b is not None else np.nan})
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "difficulty-curve-quad.csv"), index=False, float_format="%.4f")
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    fig.patch.set_facecolor(SURFACE)
    style(ax)
    x = df["tiles"].to_numpy(float)
    for a, color, name in (("seven", BLUE, "seven（Discrete(7)，主表）"),
                           ("quad", ORANGE, "quad（四象限 zoom，Discrete(10)）")):
        if f"{a}_sto" not in df:
            continue
        ax.fill_between(x, df[f"{a}_seed_min"], df[f"{a}_seed_max"], color=color, alpha=0.15,
                        linewidth=0)
        ax.plot(x, df[f"{a}_sto"], color=color, linewidth=2.2, marker="o", markersize=7,
                markeredgecolor=SURFACE, markeredgewidth=2, label="PPO " + name)
        ax.plot(x, df[f"{a}_random"], color=color, linewidth=1.2, linestyle=(0, (4, 3)),
                marker="s", markersize=3.5, alpha=0.8, label="random · " + a)
        off = 9 if a == "seven" else -15
        for xi, yi in zip(x, df[f"{a}_sto"]):
            if not np.isnan(yi):
                ax.annotate("%.2f" % yi, (xi, yi), textcoords="offset points", xytext=(0, off),
                            ha="center", fontsize=8.5, color=color)
    ax.set_ylim(-0.06, 1.08)
    ax.set_ylabel("sto 成功率（c16 val，3 seeds 均值；带 = seed 范围）", color=MUTED, fontsize=10)
    ax.legend(frameon=False, fontsize=9, loc="upper right", labelcolor=INK)
    ax.set_title("动作空间对照：四象限 zoom vs 七动作，L = 3 … 7 + full", color=INK, fontsize=11,
                 loc="left")
    _xticks(ax, df, l_full)
    fig.savefig(os.path.join(out_dir, "difficulty-curve-quad.png"), dpi=110, bbox_inches="tight",
                facecolor=SURFACE)
    plt.close(fig)
    print(df.to_string(index=False, float_format=lambda v: "%.3f" % v))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cells", default="results/ablations-cells.csv")
    p.add_argument("--gap_table", default=None,
                   help="给了就画 34 的两张图（--cells 传 results/gap-cells.csv，这里传 gap-table.csv）："
                        "difficulty-curve.png（L=2…9 + full）与 difficulty-curve-quad.png")
    p.add_argument("--gap_group", default="C",
                   help="--gap_table 时难度曲线取哪个 group（34 = C；35-A 的 gap2 = A）")
    p.add_argument("--windows", default="splits/c16-eval-windows.csv")
    p.add_argument("--out_dir", required=True)
    args = p.parse_args()
    for font in ("Noto Sans CJK SC", "Noto Sans CJK JP", "WenQuanYi Zen Hei", "SimHei"):
        if any(font in f.name for f in matplotlib.font_manager.fontManager.ttflist):
            plt.rcParams["font.sans-serif"] = [font, "DejaVu Sans"]
            break
    plt.rcParams["axes.unicode_minus"] = False
    os.makedirs(args.out_dir, exist_ok=True)
    if args.gap_table:
        cells, table = pd.read_csv(args.cells), pd.read_csv(args.gap_table)
        difficulty_gap(cells, table, args.windows, args.out_dir, group=args.gap_group)
        if (cells["group"] == "E").any():
            difficulty_quad(cells, table, args.windows, args.out_dir)
        return
    difficulty(pd.read_csv(args.cells), args.windows, args.out_dir)
    sfl(args.out_dir)


if __name__ == "__main__":
    main()
