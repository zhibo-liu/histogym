"""任务书 37-B 的两张学习曲线（callback 的 val sto 成功率，每 10k 步一次；小图并排，同一纵轴）：
  左 L=7：B2 最佳组合（3 seeds）vs 默认配置（main-ppo-virchow2-l7 s0–2）vs ent_coef 0.01（gap-D-ent-l7）
  右 full：B3 ent_coef 0.01 跑到 1M（3 seeds）vs 同配置 500k（gap-D-ent-lfull）
细线 = 各 seed，粗线 = seed 均值。

    python scripts/plot_paper_grid.py --out records/<date>-paper-gaps/grid-curves.png
"""
import argparse
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

C = ["#2a78d6", "#eb6834", "#1baf7a"]
INK, MUTED = "#1a1a19", "#6b6b6b"
PANELS = [
    ("L = 7 (8 mm), 500k steps", [
        ("tuned: lr 1e-4, n_steps 2048, ent 0 (B2)", "paper-B2-lr1e-4-n2048-e0-s{s}", C[0]),
        ("default: lr 3e-4, n_steps 128, ent 0", "main-ppo-virchow2-l7-s{s}", C[1]),
        ("default + ent_coef 0.01", "gap-D-ent-l7-s{s}", C[2])]),
    ("L = full (whole slide), ent_coef 0.01", [
        ("1M steps (B3)", "paper-B3-ent-lfull-1m-s{s}", C[0]),
        ("500k steps (34-D)", "gap-D-ent-lfull-s{s}", C[1])]),
]


def curve(run):
    d = sorted(glob.glob(f"runs/*-{run}"))[-1]
    df = pd.read_csv(os.path.join(d, "log", "progress.csv"))
    x = df[["time/total_timesteps", "eval_sto/success_rate"]].dropna()
    x["t"] = (x["time/total_timesteps"] / 10000).round() * 10000
    return x.groupby("t")["eval_sto/success_rate"].last()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    a = p.parse_args()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), dpi=110, sharey=True)
    for ax, (title, groups) in zip(axes, PANELS):
        for label, pat, col in groups:
            cs = [curve(pat.format(s=s)) for s in range(3)]
            for c in cs:
                ax.plot(c.index / 1e3, c.values, color=col, lw=0.8, alpha=0.45)
            m = pd.concat(cs, axis=1).mean(axis=1)
            ax.plot(m.index / 1e3, m.values, color=col, lw=2, label=label)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.set_xlabel("training steps (thousands)", fontsize=9, color=MUTED)
        ax.grid(axis="y", color="#e6e6e3", lw=0.7)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color("#c9c9c4")
        ax.tick_params(colors=MUTED, labelsize=8)
        ax.legend(fontsize=8, frameon=False, loc="upper left", labelcolor=INK)
    axes[0].set_ylabel("val success rate (sto, 8 samples / window)", fontsize=9, color=MUTED)
    axes[0].set_ylim(-0.02, 0.6)
    fig.tight_layout()
    fig.savefig(a.out)
    print("saved", a.out, f"{os.path.getsize(a.out) / 1024:.0f} KB")


if __name__ == "__main__":
    main()
