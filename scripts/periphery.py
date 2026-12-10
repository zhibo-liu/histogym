"""
外周检查：各策略与病理医生的轨迹离组织边界有多近（任务书 35-G；06 §18 K2「被膜下窦」假设）。

    python scripts/periphery.py --traj_dir results/traj35 \\
        --report_dir records/<date>-visuals-probes/periphery --map_slides test_001 test_033

1. 每张 c16 val 切片在 z_c = z_target − 3（≈ 2.5×，一格 ≈ 1 mm；`--mask_offset 1` 换成
   z_target − 1，一格 ≈ 0.25 mm，输出加 `--tag` 后缀）取组织掩膜 = 特征缓存的前景格
   （`L<z>_index ≥ 0`：饱和度阈值 ∪ 标注内强制格，与观测用的前景同一口径）。每个前景格的
   d = 到最近背景格的 Chebyshev 格距（紧贴背景的前景格 d = 1；切片外算背景）；背景格 d = 0。
2. 一步 / 一个视口 → z_c 层的格：取当前 tile（视口）**与切片相交部分**的中心点落在的格（粗层 tile、
   低倍视口都比切片大，几何中心常在切片外）。中心落在背景 → d = 0（任务书 §3 #5：视口大，中心在
   背景说明在看边界）；agent 同样处理。
3. 统计「外周比例」= d ≤ 2 的步占比（另给 d ≤ 1、d = 0）：
     - agent（export_trajectories.sh 的 JSONL；PPO sto ×8 / dagger det / classifier-descent / bfs /
       random ×8；L = 7 与 full）：动作之前所在的状态。两个取步口径：`k<=2`（任务书原文：相对窗口根
       的层深 ≤ 2）与 `<=5x`（z ≤ z_target − 2，和人类同一个倍率口径）；
     - 人类（S = c16 val 的 46 张）：≤ 5× 的视口（等效层 z ≤ z_target − 2）。主口径
       `human (viewport centre)` 用 33 的逐样本表 `pathogaze-samples.csv.gz` 的视口矩形中心
       （按不同视口数 / 按停留时间加权）；副口径 `human (grid centre tile)` 用任务书写的
       `pathogaze-grid.csv`（等效层上的中心 tile 再取中心格——粗层被量化到整块 tile，仅作对照）；
     - 「到达前」：人类 = 首次到达（`human-episodes.csv` 的 time_to_reach_loose_s）之前的段，
       没到达的 episode 全算；agent 的 episode 在成功那一步就结束，所以到达前 = 全部；
     - 基线 `uniform-fg`：该切片全部前景格里 d ≤ 2 的占比（= 在组织上均匀撒点的外周比例）；
       `tumor-cells`：子树含成功位置的前景格里 d ≤ 2 的占比（肿瘤本身离边界多近）。
   按 macro / micro / itc 分层；比例先在切片内合并再对切片取均值（`mean_slide`），另给全部步合并的
   `pooled`。
4. 两张切片的图：组织边界 + 人类 / PPO / bfs 轨迹。
"""

import argparse
import collections
import csv
import json
import os
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from value_map import cached_success_positions as success_positions  # noqa: E402
from value_map import build_env  # noqa: E402

from histogym.data.windows import subtree_positive  # noqa: E402

THR = (0, 1, 2)


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def masks(env, names, offset=3):
    from scipy.ndimage import distance_transform_cdt
    out = {}
    for name in names:
        env.reset(options={"slide": name})
        z_c = env.z_target - offset
        _, idx = env.feature_store.level_arrays(name, z_c)
        fg = idx >= 0
        d = distance_transform_cdt(np.pad(fg, 1), metric="chessboard")[1:-1, 1:-1]
        sx, sy = success_positions(env)
        n_y, n_x = fg.shape
        out[name] = {"z_c": z_c, "z_target": env.z_target, "fg": fg, "d": d.astype(int),
                     "tumor": subtree_positive(sx, sy, offset, n_x, n_y) & fg,
                     "label": env.labels.get(name, "")}
    return out


def d_at(m, z, x, y):
    """tile (z, x, y)（x, y 可为半格）**与切片相交部分**的中心点在 z_c 层的格 -> d。
    （粗层 tile 比切片大：根 tile 的几何中心常在切片外，所以先裁到切片范围再取中心。）"""
    s = 2.0 ** (m["z_c"] - z)
    n_y, n_x = m["fg"].shape
    x0, x1 = min(max(x * s, 0), n_x), min(max((x + 1) * s, 0), n_x)
    y0, y1 = min(max(y * s, 0), n_y), min(max((y + 1) * s, 0), n_y)
    cx = min(max(int((x0 + x1) / 2), 0), n_x - 1)
    cy = min(max(int((y0 + y1) / 2), 0), n_y - 1)
    return int(m["d"][cy, cx]), (cx, cy)


class Acc:
    """(group, filter, class) -> 每张切片的 [n, n_d<=0, n_d<=1, n_d<=2]（可带权）。"""

    def __init__(self):
        self.data = collections.defaultdict(lambda: collections.defaultdict(lambda: np.zeros(4)))

    def add(self, key, slide, d, w=1.0):
        a = self.data[key][slide]
        a[0] += w
        for i, t in enumerate(THR):
            a[1 + i] += w * (d <= t)

    def rows(self, labels):
        out = []
        for (group, filt), per in sorted(self.data.items()):
            for cls in ("macro", "micro", "itc", "all"):
                sl = [s for s in per if cls == "all" or labels.get(s) == cls]
                if not sl:
                    continue
                arr = np.array([per[s] for s in sl])
                arr = arr[arr[:, 0] > 0]
                if not len(arr):
                    continue
                row = {"group": group, "filter": filt, "class": cls, "n_slides": len(arr),
                       "n": round(float(arr[:, 0].sum()), 1)}
                for i, t in enumerate(THR):
                    row[f"d<={t}_mean_slide"] = round(float((arr[:, 1 + i] / arr[:, 0]).mean()), 4)
                    row[f"d<={t}_pooled"] = round(float(arr[:, 1 + i].sum() / arr[:, 0].sum()), 4)
                out.append(row)
        return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/ppo_l7.yaml")
    p.add_argument("--traj_dir", default="results/traj35")
    p.add_argument("--human_grid", default="results/human/pathogaze-grid.csv")
    p.add_argument("--human_episodes", default="results/human/human-episodes.csv")
    p.add_argument("--human_samples", default="results/human/pathogaze-samples.csv.gz")
    p.add_argument("--human_slides", default="results/human/pathogaze-slides.csv")
    p.add_argument("--report_dir", required=True)
    p.add_argument("--map_slides", nargs="*", default=[])
    p.add_argument("--thumb_level", default="z_whole+2")
    p.add_argument("--mask_offset", type=int, default=3,
                   help="组织掩膜取 z_target − N 层（默认 3 ≈ 一格 1 mm；1 ≈ 一格 0.25 mm）")
    p.add_argument("--tag", default="", help="输出文件名后缀（periphery<tag>.csv）")
    args = p.parse_args()
    os.makedirs(args.report_dir, exist_ok=True)
    cfg = yaml.safe_load(open(args.config))
    cfg["encoder"] = "virchow2"
    env, ds = build_env(cfg, "val")
    M = masks(env, ds.names, args.mask_offset)
    labels = {n: M[n]["label"] for n in M}
    acc = Acc()

    # 基线
    for name, m in M.items():
        fg_d = m["d"][m["fg"]]
        a = acc.data[("uniform-fg", "all fg cells")][name]
        a[:] = [len(fg_d)] + [(fg_d <= t).sum() for t in THR]
        tu = m["d"][m["tumor"]]
        if len(tu):
            a = acc.data[("tumor-cells", "fg cells with tumour below")][name]
            a[:] = [len(tu)] + [(tu <= t).sum() for t in THR]

    # agent
    tracks = collections.defaultdict(list)   # (group, slide) -> list of [(cx, cy)]
    for L in ("7", "full"):
        for group, tag in (("ppo", f"ppo-l{L}-sto"), ("dagger", f"dagger-l{L}-det"),
                           ("classifier-descent", f"classifier-descent-l{L}"),
                           ("bfs", f"bfs-l{L}"), ("random", f"random-l{L}")):
            for t in load_jsonl(os.path.join(args.traj_dir, tag + ".jsonl")):
                m = M[t["slide"]]
                pos = [tuple(t["start"])] + [(s["z"], s["x"], s["y"]) for s in t["steps"]]
                z0 = int(pos[0][0])
                tr = []
                for z, x, y in pos[:-1]:
                    d, cell = d_at(m, z, x, y)
                    tr.append(cell)
                    if z - z0 <= 2:
                        acc.add((f"{group} L={L}", "k<=2"), t["slide"], d)
                    if z <= m["z_target"] - 2:
                        acc.add((f"{group} L={L}", "<=5x"), t["slide"], d)
                    acc.add((f"{group} L={L}", "all steps"), t["slide"], d)
                tracks[(f"{group} L={L}", t["slide"])].append(tr)

    # 人类
    reach = {}
    for r in csv.DictReader(open(args.human_episodes)):
        key = (r["experiment"], r["reader"], r["slide"], r["session"])
        reach[key] = float(r["time_to_reach_loose_s"]) if r["time_to_reach_loose_s"] else None
    # 人类 · 主口径：逐样本的视口矩形（裁到切片范围）中心，按停留时间与按不同视口数
    import pandas as pd
    sm = pd.read_csv(args.human_samples)
    sm = sm[sm["slide"].isin(M)].sort_values(["experiment", "reader", "slide", "session", "t_ms"],
                                             kind="stable")
    dims = {r["slide"]: (float(r["width"]), float(r["height"]), int(r["z_max"]))
            for r in csv.DictReader(open(args.human_slides))}
    n_v = 0
    for (ex, rd, slide, ses), g in sm.groupby(["experiment", "reader", "slide", "session"],
                                               sort=False):
        m = M[slide]
        W, H, z_max = dims[slide]
        f = env.tile_size * 2.0 ** (z_max - m["z_c"])        # level-0 像素 / z_c 格
        n_y, n_x = m["fg"].shape
        x0, x1 = g["vx"].clip(0, W), (g["vx"] + g["vw"]).clip(0, W)
        y0, y1 = g["vy"].clip(0, H), (g["vy"] + g["vh"]).clip(0, H)
        cx = ((x0 + x1) / 2 / f).astype(int).clip(0, n_x - 1).to_numpy()
        cy = ((y0 + y1) / 2 / f).astype(int).clip(0, n_y - 1).to_numpy()
        d = m["d"][cy, cx]
        t = g["t_ms"].to_numpy(float)
        dwell = np.diff(np.append(t, max(float(g["t_end_ms"].iloc[0]), t[-1]))) / 1000.0
        rect = g[["vx", "vy", "vw", "vh"]].to_numpy()
        new = np.ones(len(g), bool)
        new[1:] = np.any(rect[1:] != rect[:-1], axis=1)
        low = g["z"].to_numpy() <= m["z_target"] - 2
        t_reach = reach.get((ex, rd, slide, str(ses)))
        pre = np.ones(len(g), bool) if t_reach is None else (t / 1000.0 < t_reach)
        for filt, mask, w in (("<=5x, per distinct viewport", low & new, None),
                              ("<=5x, dwell-weighted", low, dwell),
                              ("<=5x, before first reach, per distinct viewport",
                               low & new & pre, None),
                              ("all magnifications, per distinct viewport", new, None)):
            a = acc.data[("human (viewport centre)", filt)][slide]
            ww = np.ones(len(g)) if w is None else w
            a[0] += ww[mask].sum()
            for i, th in enumerate(THR):
                a[1 + i] += (ww[mask] * (d[mask] <= th)).sum()
        sel = low & new
        n_v += int(sel.sum())
        tracks[("human", slide)].append(list(zip(cx[sel].tolist(), cy[sel].tolist())))
    print(f"[periphery] human ≤5× distinct viewports on val slides: {n_v}")

    # 人类 · 副口径：33 的网格表（等效层上的中心 tile，再取该 tile 的中心格；粗层量化到整块 tile）
    n_h = 0
    for r in csv.DictReader(open(args.human_grid)):
        if r["slide"] not in M:
            continue
        m = M[r["slide"]]
        z = int(r["z"])
        d, cell = d_at(m, z, float(r["x"]), float(r["y"]))
        key = (r["experiment"], r["reader"], r["slide"], r["session"])
        if z <= m["z_target"] - 2:
            n_h += 1
            dw = float(r["dwell_s"] or 0)
            acc.add(("human (grid centre tile)", "<=5x, per segment"), r["slide"], d)
            acc.add(("human (grid centre tile)", "<=5x, dwell-weighted"), r["slide"], d, dw)
            t_reach = reach.get(key)
            if t_reach is None or float(r["t"]) < t_reach:
                acc.add(("human (grid centre tile)", "<=5x, before first reach, per segment"),
                        r["slide"], d)
        acc.add(("human (grid centre tile)", "all magnifications, per segment"), r["slide"], d)
    print(f"[periphery] human ≤5× grid segments on val slides: {n_h}; "
          f"slides {len({s for (g, s) in tracks if g == 'human'})}")

    rows = acc.rows(labels)
    path = os.path.join(args.report_dir, f"periphery{args.tag}.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", path)
    for r in rows:
        if r["class"] == "all":
            print(f"  {r['group']:28s} {r['filter']:40s} n={r['n']:<9} d<=2 "
                  f"{r['d<=2_mean_slide']:.3f} (pooled {r['d<=2_pooled']:.3f})  d<=1 "
                  f"{r['d<=1_mean_slide']:.3f}  d=0 {r['d<=0_mean_slide']:.3f}")

    if args.map_slides:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from plot_windows import save_png
        from render_episode import SideRenderer, polygons
        rend = SideRenderer(env, args.thumb_level)
        T = env.tile_size
        for slide in args.map_slides:
            env.reset(options={"slide": slide})
            m = M[slide]
            zt = rend._level()
            tx, ty = env.dz.level_tiles[zt]
            w_, h_ = env.dz.level_dimensions[zt]
            f = T * 2.0 ** (zt - m["z_c"])
            n_y, n_x = m["fg"].shape
            fig, axes = plt.subplots(1, 3, figsize=(15, 5.8))
            panels = (("human", "pathologists, viewport centres at ≤5× (all readers)", "#d62728"),
                      ("ppo L=full", "PPO (L=full, 8 sampled episodes)", "#1f6feb"),
                      ("bfs L=full", "bfs shortest path (L=full)", "#2ca02c"))
            for ax, (group, title, col) in zip(axes, panels):
                ax.imshow(rend.mosaic(zt, 0, tx - 1, 0, ty - 1), extent=(0, tx * T, ty * T, 0),
                          alpha=0.85)
                ax.contour((np.arange(n_x) + 0.5) * f, (np.arange(n_y) + 0.5) * f,
                           m["fg"].astype(float), levels=[0.5], colors="k", linewidths=0.6)
                kk = 2.0 ** (zt - env.z_target)
                for c in polygons(env.tumor_union_dz_all[env.z_target]):
                    ax.plot(c[:, 0] * kk, c[:, 1] * kk, color="lime", lw=1.0)
                trs = tracks.get((group, slide), [])
                if group == "human":
                    pts = (np.array([c for t in trs for c in t]) if any(trs)
                           else np.zeros((0, 2)))
                    if len(pts):
                        ax.scatter((pts[:, 0] + 0.5) * f, (pts[:, 1] + 0.5) * f, s=6, color=col,
                                   alpha=0.35)
                else:
                    for tr in trs:
                        pts = np.array(tr)
                        ax.plot((pts[:, 0] + 0.5) * f, (pts[:, 1] + 0.5) * f, "-o", ms=2.5,
                                lw=0.9, color=col, alpha=0.6)
                ax.set_xlim(0, w_), ax.set_ylim(h_, 0)
                ax.set_xticks([]), ax.set_yticks([])
                ax.set_title(f"{title}\nn = {sum(len(t) for t in trs)} points", fontsize=9)
            fig.suptitle(f"{slide} ({m['label']}): black = tissue boundary (feature-cache "
                         f"foreground at z_target − {args.mask_offset}), green = tumour",
                         fontsize=10)
            fig.tight_layout()
            save_png(fig, os.path.join(args.report_dir, f"periphery{args.tag}-{slide}.png"), colors=96,
                     dpi=90)
    env.close()


if __name__ == "__main__":
    main()
