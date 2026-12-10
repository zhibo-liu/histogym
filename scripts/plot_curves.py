"""读若干 run 的 progress.csv，画某一指标的学习曲线（任务书 19 步骤 4）。

--runs 给的一组 run 画成一条「均值 ± 标准差」曲线（按 time/total_timesteps 对齐，
只取该指标非空的行）；--extra 的每个 run 各画一条单独的线（例如 pixel 对照），
v0.2.7 起每条 extra 一个颜色。
v0.2.8（任务书 24-C）起 --metric 可给多个：每个指标一组「均值 ± 标准差」+ extra 线，
同一指标同色，extra 用虚线；图例标签带指标名。

用法:
    python scripts/plot_curves.py --runs runs/<...>-s0 runs/<...>-s1 runs/<...>-s2 \\
        --label "feature (3 seeds)" --extra runs/<...>-pixel --extra_label "pixel (seed 0)" \\
        --metric eval/success_rate --out records/<date>-m1/success-rate.png
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def load(run, metric):
    df = pd.read_csv(os.path.join(run, "log", "progress.csv"))
    df = df[["time/total_timesteps", metric]].dropna()
    return df["time/total_timesteps"].to_numpy(), df[metric].to_numpy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", default=None)
    p.add_argument("--grid", default=None,
                   help="v0.3.2（任务书 29-E）：benchmark 网格 yaml；按 L 每档一张图（--out 是目录），"
                        "每个 算法 × 编码器 一条「均值 ± 标准差」带（只画已完成的 run）")
    p.add_argument("--label", default="PPO")
    p.add_argument("--extra", nargs="*", default=[])
    p.add_argument("--extra_label", nargs="*", default=[])
    p.add_argument("--metric", nargs="+", default=["eval/success_rate"])
    p.add_argument("--out", required=True)
    p.add_argument("--title", default=None)
    a = p.parse_args()
    if a.grid:
        return plot_grid(a)
    if not a.runs:
        p.error("--runs 或 --grid 至少给一个")

    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=100)
    multi = len(a.metric) > 1
    base_colors = ["#1f5fbf", "#d9731a", "#2e8b57", "#8b3ba0"]
    extra_colors = ["#d9731a", "#2e8b57", "#8b3ba0", "#b02a2a", "#6b6b6b"]
    labels = a.extra_label + [os.path.basename(r) for r in a.extra[len(a.extra_label):]]
    for mi, metric in enumerate(a.metric):
        tag = f" [{metric.split('/')[0]}]" if multi else ""
        c = base_colors[mi % len(base_colors)]
        curves = [load(r, metric) for r in a.runs]
        n = min(len(x) for x, _ in curves)
        x = curves[0][0][:n]
        ys = np.stack([y[:n] for _, y in curves])
        m, s = ys.mean(0), ys.std(0)
        ax.plot(x, m, color=c, lw=2, label=f"{a.label} mean (n={len(curves)}){tag}")
        ax.fill_between(x, m - s, m + s, color=c, alpha=0.2, lw=0,
                        label=None if multi else "± std")
        for xi, yi in curves:
            ax.plot(xi, yi, color=c, lw=0.6, alpha=0.4)
        for i, (r, lab) in enumerate(zip(a.extra, labels)):
            xe, ye = load(r, metric)
            ec = c if multi else extra_colors[i % len(extra_colors)]
            ax.plot(xe, ye, color=ec, lw=1.5, ls=["--", ":", "-."][i % 3], label=lab + tag)
    ax.set_xlabel("timesteps")
    ax.set_ylabel(" / ".join(a.metric))
    if all("success_rate" in m for m in a.metric):
        ax.set_ylim(-0.03, 1.03)
    ax.grid(alpha=0.3)
    ax.legend(loc="best", fontsize=8)
    ax.set_title(a.title or " / ".join(a.metric), fontsize=10)
    fig.tight_layout()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    fig.savefig(a.out)
    print(f"saved {a.out} ({os.path.getsize(a.out) / 1024:.1f} KB)")


# 类别色按固定顺序分配（不循环复用）；超过 8 条就只画前 8 条并在标题注明
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7",
          "#e34948"]


def plot_grid(a):
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import benchmark
    grid = benchmark.load_grid(a.grid)
    runs = benchmark.expand(grid)
    metric = a.metric[0]
    os.makedirs(a.out, exist_ok=True)
    by_L = {}
    for r in runs:
        d = benchmark.find_done(r)
        if d:
            by_L.setdefault(benchmark.lname(r["levels"]), {}).setdefault(
                (r["algo"], r["encoder"]), []).append(d)
    for L, groups in by_L.items():
        fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=100)
        # v0.3.3（任务书 30-C）：颜色 = 算法、线型 = 编码器（pixel 灰色点线），13 组也画得下
        algos = [x for x in grid["algos"] if any(k[0] == x for k in groups)]
        encs = list(grid["encoders"])
        styles = ["-", "--", "-."]

        def order(k):
            return (algos.index(k[0]) if k[0] in algos else 99,
                    encs.index(k[1]) if k[1] in encs else 99)
        keys = sorted(groups, key=order)
        for key in keys:
            curves = [load(d, metric) for d in groups[key]]
            curves = [c for c in curves if len(c[0])]
            if not curves:
                continue
            n = min(len(x) for x, _ in curves)
            x = curves[0][0][:n]
            ys = np.stack([y[:n] for _, y in curves])
            m, sd = ys.mean(0), ys.std(0)
            if key[1] == "pixel":
                c, ls = "#6b6b6b", ":"
            else:
                c = SERIES[algos.index(key[0]) % len(SERIES)] if key[0] in algos else SERIES[-1]
                ls = styles[encs.index(key[1]) % 3] if key[1] in encs else "-"
            ax.plot(x, m, color=c, ls=ls, lw=1.6, label=f"{key[0]} · {key[1]} (n={len(curves)})")
            ax.fill_between(x, m - sd, m + sd, color=c, alpha=0.08, lw=0)
        ax.set_xlabel("timesteps")
        ax.set_ylabel(metric)
        if "success" in metric:
            ax.set_ylim(-0.03, 1.03)
        ax.grid(alpha=0.3)
        ax.legend(loc="best", fontsize=7)
        extra = ""
        ax.set_title(f"{grid['name']} · L={L} · {metric}{extra}", fontsize=10)
        fig.tight_layout()
        out = os.path.join(a.out, f"curves-{grid['name']}-L{L}.png")
        fig.savefig(out)
        plt.close(fig)
        print(f"saved {out} ({os.path.getsize(out) / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
