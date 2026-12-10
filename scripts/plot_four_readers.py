"""任务书 42-C：「同一张片，四种看法」草稿图 + 并排视频。

只读 `export_four_readers.py` 的产出（thumb-*.png、geometry.json、viewed-tiles.csv.gz、
episodes.csv），不读 tif，论文会话在 Mac 上也能跑：

    python scripts/plot_four_readers.py --dir records/2026-11-10-four-readers \\
        --slides test_104 test_090 test_064 --width_in 7.16
    python scripts/plot_four_readers.py --dir ... --video videos/four-readers-test_104.mp4

每格 = 缩略图（灰度、60% 不透明）+ 肿瘤轮廓（绿）+ 该方法看过的 tile（半透明方块，颜色按等效倍率
≤2.5× / 5× / 10× / 20× 的顺序色带）+ 脚踩路径（细线连各步中心，起点方块、终点成功星 / 失败叉；
医生没有逐步中心，不画路径）+ 左上一行字。
4 格版：医生 · coarse + descent · DAgger · PPO tuned。5 格版：医生拆成年资 > 10 年与住院医两格。
医生的选法（两版同一条规则）：该组里 reached_loose = 1 的阅读中，tiles_observed 最接近该片全部医生
阅读 tiles_observed 中位数的那一次（4 格版的组 = E1 全体）；组里没有 reached_loose = 1 时退到该组任意阅读。
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.collections import PatchCollection  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

MAG_COLORS = ["#fee391", "#fe9929", "#cc4c02", "#662506"]     # ≤2.5× · 5× · 10× · 20×
MAG_LABELS = ["≤ 2.5×", "5×", "10×", "20×"]
GREEN = "#00a000"
MAG_ALPHA = [0.22, 0.45, 0.6, 0.75]
NAMES = {"coarse-descent-k2": "coarse + descent", "dagger": "DAgger", "ppo-tuned": "PPO tuned",
         "ppo-tuned-sto": "PPO tuned (sampled)", "beam-b2": "beam b2", "ppo-defaults": "PPO defaults",
         "bfs": "shortest path"}


def mag_bin(m):
    return 0 if m <= 2.5 else 1 if m <= 5 else 2 if m <= 10 else 3


def pick_reader(ep, slide, group):
    """group = 'E1' | '>10' | 'resident'。"""
    h = ep[(ep.slide == slide) & (ep.method == "human")]
    med = h.tiles_observed.median()
    if group == "E1":
        c = h[h.reader.str.startswith("E1")]
    else:
        c = h[h.experience == group]
    ok = c[c.reached_loose == 1]
    c = ok if len(ok) else c
    if c.empty:
        return None
    return c.iloc[(c.tiles_observed - med).abs().argsort().iloc[0]]


def draw_panel(ax, thumb, geo, rows, title, success=None, upto_step=None, upto_t=None, path=True):
    ax.imshow(thumb, alpha=0.6, cmap="gray", vmin=0, vmax=255, interpolation="lanczos")
    r = rows
    if upto_step is not None:
        r = r[r.step <= upto_step]
    if upto_t is not None:
        r = r[r.t_s <= upto_t]
    f = r[r.first_seen == 1].sort_values("z", kind="stable")
    if len(f):
        patches = [Rectangle((a, b), c - a, d - b) for a, b, c, d in
                   zip(f.px0, f.py0, f.px1, f.py1)]
        cols = [to_rgba(MAG_COLORS[mag_bin(m)], MAG_ALPHA[mag_bin(m)]) for m in f.mag]
        ax.add_collection(PatchCollection(patches, facecolor=cols, edgecolor="none", zorder=2))
    for poly in geo["tumour_polygons"]:
        p = np.asarray(poly)
        ax.plot(p[:, 0], p[:, 1], color=GREEN, lw=0.7, zorder=4)
    st = r[r.role == "stepped"].sort_values("step", kind="stable")
    if path and len(st):
        cx = ((st.px0 + st.px1) / 2).values
        cy = ((st.py0 + st.py1) / 2).values
        ax.plot(cx, cy, "-", color="#222", lw=0.6, alpha=0.9, zorder=5)
        ax.scatter(cx[:1], cy[:1], s=14, marker="s", c="white", edgecolors="#222", linewidths=0.6,
                   zorder=6)
        if success is not None and (upto_step is None or len(st) and st.step.max() >= upto_step):
            ax.scatter(cx[-1:], cy[-1:], s=40 if success else 28, marker="*" if success else "X",
                       c="#d00000" if success else "#222", edgecolors="white", linewidths=0.4,
                       zorder=7)
    ax.set_xlim(0, geo["thumb_w"])
    ax.set_ylim(geo["thumb_h"], 0)
    ax.set_xticks([]), ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_linewidth(0.4)
    ax.text(0.03, 0.995, title, transform=ax.transAxes, fontsize=5.2, va="top", ha="left",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85), zorder=9)


def panels_for(slide, ep, vt, five):
    """-> [(title, rows, success, path)]。"""
    out = []

    def human(group, label):
        h = pick_reader(ep, slide, group)
        if h is None:
            return None
        rows = vt[(vt.slide == slide) & (vt.method == "human") & (vt.reader == h.reader)]
        t = f"{label} {h.reader} ({h.experience}) · {int(h.tiles_observed)} tiles\n" + (
            "found tumour" if h.reached_loose == 1 else "missed")
        return (t, rows, None, False, h)

    if five:
        for g, lab in (("> 10", "Senior"), ("resident", "Resident")):
            p = human(g, lab)
            if p:
                out.append(p)
    else:
        out.append(human("E1", "Pathologist"))
    for m in ("coarse-descent-k2", "dagger", "ppo-tuned"):
        e = ep[(ep.slide == slide) & (ep.method == m)].iloc[0]
        rows = vt[(vt.slide == slide) & (vt.method == m)]
        t = f"{NAMES[m]} · {int(e.tiles_observed)} tiles\n" + ("success" if e.success else "fail")
        if m == "ppo-tuned" and not e.success:
            alt = ep[(ep.slide == slide) & (ep.method == "ppo-tuned-sto")]
            t += " (det.)"
        out.append((t, rows, bool(e.success), True, e))
    return out


def figure(slide, d, five, width_in, geo, ep, vt, out):
    thumb = np.asarray(Image.open(os.path.join(d, f"thumb-{slide}.png")).convert("L"))
    ps = [p for p in panels_for(slide, ep, vt, five) if p]
    n = len(ps)
    ar = geo["thumb_h"] / geo["thumb_w"]
    pw = width_in / n
    fig, axes = plt.subplots(1, n, figsize=(width_in, pw * ar + 0.35), dpi=220)
    for ax, (t, rows, succ, path, _) in zip(np.atleast_1d(axes), ps):
        draw_panel(ax, thumb, geo, rows, t, succ, path=path)
    fig.legend(handles=[Patch(fc=c, alpha=0.6, label=l) for c, l in zip(MAG_COLORS, MAG_LABELS)]
               + [plt.Line2D([], [], color=GREEN, lw=1, label="tumour")],
               loc="lower center", ncol=5, fontsize=5.5, frameon=False, handlelength=1.2)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.07, wspace=0.03)
    fig.savefig(out)
    plt.close(fig)
    Image.open(out).convert("RGB").quantize(256, method=Image.Quantize.MEDIANCUT, dither=Image.NONE).save(out, optimize=True)
    return [p[4] for p in ps]


def video(slide, d, geo, ep, vt, out, frames=90, fps=6, width_in=7.16):
    import imageio.v2 as imageio
    thumb = np.asarray(Image.open(os.path.join(d, f"thumb-{slide}.png")).convert("L"))
    ps = [p for p in panels_for(slide, ep, vt, False) if p]
    ar = geo["thumb_h"] / geo["thumb_w"]
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    w = imageio.get_writer(out, fps=fps, codec="libx264", macro_block_size=2, quality=7)
    for f in range(frames):
        frac = f / (frames - 1)
        fig, axes = plt.subplots(1, len(ps), figsize=(width_in, width_in / len(ps) * ar + 0.1),
                                 dpi=110)
        for ax, (t, rows, succ, path, e) in zip(axes, ps):
            if path:      # agent：按步数等比
                k = int(round(frac * int(e.steps)))
                draw_panel(ax, thumb, geo, rows, t, succ, upto_step=k, path=True)
                ax.text(0.97, 0.995, f"step {k}", transform=ax.transAxes, fontsize=5, va="top",
                        ha="right", zorder=9)
            else:         # 医生：按 t_s 等比
                tt = frac * float(e.dwell_total_s)
                draw_panel(ax, thumb, geo, rows, t, None, upto_t=tt, path=False)
                ax.text(0.97, 0.995, f"{tt:.0f} s", transform=ax.transAxes, fontsize=5, va="top",
                        ha="right", zorder=9)
        fig.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005, wspace=0.03)
        fig.canvas.draw()
        w.append_data(np.asarray(fig.canvas.buffer_rgba())[..., :3])
        plt.close(fig)
    w.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", required=True)
    p.add_argument("--slides", nargs="+", default=["test_104", "test_090", "test_064"])
    p.add_argument("--width_in", type=float, default=7.16)
    p.add_argument("--video", default=None, help="只出 --slides 第一张的并排视频到这个路径")
    a = p.parse_args()
    geo = json.load(open(os.path.join(a.dir, "geometry.json")))
    ep = pd.read_csv(os.path.join(a.dir, "episodes.csv"))
    vt = pd.read_csv(os.path.join(a.dir, "viewed-tiles.csv.gz"), low_memory=False)
    if a.video:
        video(a.slides[0], a.dir, geo[a.slides[0]], ep, vt, a.video, width_in=a.width_in)
        print("[C] video", a.video)
        return
    for s in a.slides:
        for five in (False, True):
            out = os.path.join(a.dir, f"draft-{s}-{5 if five else 4}.png")
            chosen = figure(s, a.dir, five, a.width_in, geo[s], ep, vt, out)
            who = [f"{c.reader}({c.experience},{int(c.tiles_observed)} tiles)"
                   for c in chosen if "reader" in c.index and isinstance(c.reader, str)]
            print(f"[C] {out}: humans {who}")


if __name__ == "__main__":
    main()
