"""
窗口是怎么选出来的：三联图、bfs 下钻动画、窗口统计总图（任务书 35-C）。

    python scripts/plot_windows.py --slides test_001 test_033 --levels 5 7 \\
        --out_dir records/<date>-visuals-probes/windows \\
        --anim videos/window-bfs-l7.mp4 --anim_slide test_001

只读窗口表（`splits/c16-solvable.csv`、`splits/c16-eval-windows.csv`）、26 的测量表与标注多边形；
图像只解码缩略图那一层的拼图（≤ 几十块 tile），不碰目标层。

1. 三联图 `windows-<slide>-l<L>.png`：
   (a) 整张缩略图 + 肿瘤标注（绿）+ 虚线框 = (b)(c) 放大的区域；
   (b) 候选窗口（灰框）= τ 下成功位置在 z_s = z_target − L + 1 层的祖先（measure_slides 同口径，
       这里现算）；
   (c) 可解窗口（蓝框，bfs 从窗口根能走到成功态；读 c16-solvable.csv）与评估窗口（红框，固定表）。
   标题写候选 / 可解 / 评估个数与 bfs 最短步数中位。
2. 动画 `--anim`：`--anim_slide` 在 L=7 的第一个评估窗口上按 bfs 最短路逐帧下钻——左 当前 tile，
   右 窗口放大图上的视野框逐步缩小。
3. 总图 `window-stats.png`：c16 val 各档 L 的可解窗口数 / 评估窗口数 / 目标层 tile 数（窗口内，
   4^(L−1)；full 取各片整层 tile 数的中位）/ bfs 最短步数中位，对数轴；数据 = 26 的
   `measure-c16-levels.csv` + 两张窗口表。
"""

import argparse
import csv
import os
import statistics
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from render_episode import ENV_KEYS, SideRenderer, polygons  # noqa: E402

from histogym.data.slide_dataset import dataset_for  # noqa: E402
from histogym.data.windows import load_windows_csv, success_positions  # noqa: E402
from histogym.envs.histo_env import HistoEnv  # noqa: E402
from histogym.policies import BFSPolicy  # noqa: E402


def save_png(fig, path, colors=96, dpi=110):
    """存 PNG 并做调色板量化（附件体积）。"""
    from PIL import Image
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    Image.open(path).convert("RGB").quantize(colors=colors, dither=Image.NONE).save(
        path, optimize=True)
    print("wrote", path, os.path.getsize(path) // 1024, "KB")


def make_env(cfg, split="val", levels=None):
    kwargs = {k: cfg[k] for k in ENV_KEYS if k in cfg}
    kwargs["levels"] = levels
    # 不需要观测：pixel 模式免开特征缓存（reset 时会解码窗口根一块 tile）
    kwargs["obs_mode"] = "pixel"
    for k in ("obs_context", "feature_root", "encoder", "feature_store_mode", "feature_zero"):
        kwargs.pop(k, None)
    ds = dataset_for(cfg, split)
    img, xml = ds[0]
    return HistoEnv(img, xml, cfg["tile_size"], cfg["result_path"], verbose=0,
                    slides=list(ds), labels=ds.labels, **kwargs), ds


def boxes(ax, wins, zv, T, **kw):
    for z_s, x0, y0 in wins:
        f = T * 2.0 ** (zv - z_s)
        ax.add_patch(mpatches.Rectangle((x0 * f, y0 * f), f, f, fill=False, **kw))


def triptych(env, rend, name, L, solvable, evalw, bfs_steps, out, dpi=85, colors=64, crop_c=None,
             crop_dpi=400):
    env.levels = L
    env.reset(options={"slide": name})
    T, z_t = env.tile_size, env.z_target
    z_s = z_t - L + 1
    k = z_t - z_s
    sx, sy = success_positions(env)
    cands = sorted({(z_s, int(x) >> k, int(y) >> k) for x, y in zip(sx, sy)})
    sol = solvable.get(name, {}).get(L, [])
    ev = evalw.get(name, {}).get(L, [])
    steps = [bfs_steps[(name, L, w)] for w in sol if (name, L, w) in bfs_steps]
    # 放大区域：候选窗口的包围盒，各向外扩一个窗口，至少 4 个窗口宽
    xs = [c[1] for c in cands] or [0]
    ys = [c[2] for c in cands] or [0]
    n_x, n_y = env.dz.level_tiles[z_s]
    x_lo, x_hi = max(min(xs) - 1, 0), min(max(xs) + 1, n_x - 1)
    y_lo, y_hi = max(min(ys) - 1, 0), min(max(ys) + 1, n_y - 1)
    while x_hi - x_lo < 3 and (x_lo > 0 or x_hi < n_x - 1):
        x_lo, x_hi = max(x_lo - 1, 0), min(x_hi + 1, n_x - 1)
    while y_hi - y_lo < 3 and (y_lo > 0 or y_hi < n_y - 1):
        y_lo, y_hi = max(y_lo - 1, 0), min(y_hi + 1, n_y - 1)
    # 放大图取哪层：区域最长边 ≤ 6 块 tile 的最深层（≤ z_s + 2）
    zv = z_s
    while zv < min(z_s + 2, z_t) and (max(x_hi - x_lo, y_hi - y_lo) + 1) * 2 ** (zv + 1 - z_s) <= 6:
        zv += 1
    s = 2 ** (zv - z_s)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5.6))
    zt = rend._level()
    tx, ty = env.dz.level_tiles[zt]
    env.agent_pos = [z_s, cands[0][1] if cands else 0, cands[0][2] if cands else 0]
    ax = axes[0]
    ax.imshow(rend.mosaic(zt, 0, tx - 1, 0, ty - 1),
              extent=(0, tx * T, ty * T, 0))
    kk = 2.0 ** (zt - z_t)
    for c in polygons(env.tumor_union_dz_all[z_t]):
        ax.plot(c[:, 0] * kk, c[:, 1] * kk, color="lime", lw=0.9)
    f = T * 2.0 ** (zt - z_s)
    ax.add_patch(mpatches.Rectangle((x_lo * f, y_lo * f), (x_hi - x_lo + 1) * f,
                                    (y_hi - y_lo + 1) * f, fill=False, ec="k", ls="--", lw=1.2))
    w, h = env.dz.level_dimensions[zt]
    ax.set_xlim(0, w), ax.set_ylim(h, 0)
    ax.set_title(f"(a) {name} ({env.labels.get(name, '?')}): thumbnail + annotation\n"
                 f"dashed = region shown in (b), (c)", fontsize=10)
    for i, ax in enumerate(axes[1:]):
        ax.imshow(rend.mosaic(zv, x_lo * s, (x_hi + 1) * s - 1, y_lo * s, (y_hi + 1) * s - 1),
                  extent=(x_lo * s * T, (x_hi + 1) * s * T, (y_hi + 1) * s * T, y_lo * s * T))
        kk = 2.0 ** (zv - z_t)
        for c in polygons(env.tumor_union_dz_all[z_t]):
            ax.plot(c[:, 0] * kk, c[:, 1] * kk, color="lime", lw=0.9)
        if i == 0:
            boxes(ax, cands, zv, T, ec="0.35", lw=1.4)
            ax.set_title(f"(b) candidate windows, L={L}: {len(cands)}\n"
                         f"(ancestors at z={z_s} of success positions, tau={env.tau})",
                         fontsize=10)
        else:
            boxes(ax, cands, zv, T, ec="0.6", lw=0.8)
            boxes(ax, sol, zv, T, ec="#1f6feb", lw=1.6)
            boxes(ax, ev, zv, T, ec="red", lw=2.4)
            med = statistics.median(steps) if steps else float("nan")
            ax.set_title(f"(c) solvable (blue): {len(sol)}   evaluation (red): {len(ev)}\n"
                         f"bfs shortest steps, median over solvable: {med:g}", fontsize=10)
        ax.set_xlim(x_lo * s * T, (x_hi + 1) * s * T)
        ax.set_ylim((y_hi + 1) * s * T, y_lo * s * T)
    for ax in axes:
        ax.set_xticks([]), ax.set_yticks([])
    fig.tight_layout()
    if crop_c:     # 任务书 45-D：只存 (c) 格（窗口框 + 肿瘤轮廓，不含标题 / 坐标轴外的任何东西）
        from matplotlib.transforms import Bbox
        bb = axes[2].get_window_extent().transformed(fig.dpi_scale_trans.inverted())
        fig.savefig(crop_c, dpi=crop_dpi, bbox_inches=Bbox(bb.get_points()))
        print("wrote", crop_c, os.path.getsize(crop_c) // 1024, "KB")
    save_png(fig, out, colors=colors, dpi=dpi)
    return {"slide": name, "label": env.labels.get(name, ""), "L": L, "n_cand": len(cands),
            "n_solvable": len(sol), "n_eval": len(ev),
            "bfs_median": statistics.median(steps) if steps else ""}


def animation(env, rend, name, L, window, out, fps=1.5):
    import imageio.v2 as imageio
    env.levels = L
    env.reset(options={"slide": name, "window": window})
    pol = BFSPolicy(env)
    frames, trail, done, t = [], [tuple(env.agent_pos)], False, 0
    T = env.tile_size
    zs, x0, y0 = env.window
    zv = int(min(zs + 2, env.z_target))
    s = 2 ** (zv - zs)

    def draw(caption):
        fig, axes = plt.subplots(1, 2, figsize=(11, 5.6), dpi=100)
        z, x, y = env.agent_pos
        axes[0].imshow(np.asarray(env.dz.get_tile(int(z), (x, y)).convert("RGB").resize((256, 256))))
        axes[0].set_title(f"current tile  z={z} ({x:g}, {y:g})  k={int(z) - zs}/{env.z_target - zs}",
                          fontsize=10)
        axes[0].axis("off")
        rend._map(axes[1], zv, x0 * s, (x0 + 1) * s - 1, y0 * s, (y0 + 1) * s - 1, trail, True,
                  False)
        axes[1].set_title(f"{name} window {zs} {x0} {y0} (L={L}): red = field of view", fontsize=10)
        fig.suptitle(caption, fontsize=12)
        fig.tight_layout()
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
        plt.close(fig)
        return buf

    names = ["UP", "DOWN", "LEFT", "RIGHT", "ZOOM_IN", "ZOOM_OUT", "STAY"]
    while not done:
        a = int(pol.act(None))
        frames.append(draw(f"bfs shortest path · step {t + 1}/{pol.plan_len} · next: {names[a]}"))
        _, _, term, trunc, info = env.step(a)
        trail.append(tuple(env.agent_pos))
        t += 1
        done = term or trunc
    frames.append(draw(f"bfs shortest path · reached target level in {t} steps · "
                       f"overlap {info['overlap']:.2f} ≥ tau {env.tau}"))
    os.makedirs(os.path.dirname(os.path.abspath(out)) or ".", exist_ok=True)
    imageio.mimwrite(out, frames, fps=fps, codec="libx264", quality=7, macro_block_size=1)
    print("wrote", out, len(frames), "frames")
    return t


def stats_figure(args, evalw_path, solv_path, out_png, out_csv):
    rows = [r for r in csv.DictReader(open(args.measure_levels)) if r["split"] == "val"]
    summ = {r["slide"]: r for r in csv.DictReader(open(args.measure_summary))}
    val = {r["slide"] for r in rows}
    n_eval = {}
    for r in csv.DictReader(open(evalw_path)):
        if r["slide"] in val:
            n_eval[r["levels"]] = n_eval.get(r["levels"], 0) + 1
    bfs_eval = {}
    for r in csv.DictReader(open(evalw_path)):
        if r["slide"] in val:
            bfs_eval.setdefault(r["levels"], []).append(int(r["bfs_steps"]))
    bfs_solv = {}
    for r in csv.DictReader(open(solv_path)):
        if r["slide"] in val:
            bfs_solv.setdefault(r["levels"], []).append(int(r["bfs_steps"]))
    levels = sorted({r["levels"] for r in rows}, key=lambda v: (v == "null", int(v) if v != "null" else 0))
    table = []
    for lv in levels:
        sub = [r for r in rows if r["levels"] == lv]
        if lv == "null":
            tiles = statistics.median(int(summ[r["slide"]]["n_x"]) * int(summ[r["slide"]]["n_y"])
                                      for r in sub)
        else:
            tiles = 4 ** (int(lv) - 1)
        table.append({"L": "full" if lv == "null" else lv,
                      "n_candidate": sum(int(r["n_cand"]) for r in sub),
                      "n_solvable": sum(int(r["n_solvable"]) for r in sub),
                      "n_eval": n_eval.get(lv, 0),
                      "target_tiles_per_window": tiles,
                      "bfs_median_solvable": statistics.median(bfs_solv[lv]) if lv in bfs_solv else "",
                      "bfs_median_eval": statistics.median(bfs_eval[lv]) if lv in bfs_eval else ""})
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    x = range(len(table))
    for key, lab, mk in (("n_solvable", "solvable windows (c16 val, total)", "o"),
                         ("n_eval", "evaluation windows", "s"),
                         ("target_tiles_per_window", "target-level tiles per window", "^"),
                         ("bfs_median_solvable", "bfs shortest steps (median, solvable)", "D")):
        ax.plot(x, [float(r[key]) for r in table], marker=mk, label=lab)
    ax.set_yscale("log")
    ax.set_xticks(list(x))
    ax.set_xticklabels([r["L"] for r in table])
    ax.set_xlabel("window L (levels spanned)")
    ax.set_ylabel("count (log)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    ax.set_title("c16 val: windows and search-space size per difficulty level", fontsize=10)
    fig.tight_layout()
    save_png(fig, out_png, colors=64)
    print("wrote", out_csv)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/ppo_l7.yaml")
    p.add_argument("--slides", nargs="+", required=True)
    p.add_argument("--levels", nargs="+", type=int, default=[5, 7])
    p.add_argument("--out_dir", required=True)
    p.add_argument("--thumb_level", default="z_whole+2")
    p.add_argument("--anim", default=None, help="bfs 下钻动画 mp4")
    p.add_argument("--anim_slide", default=None)
    p.add_argument("--anim_level", type=int, default=7)
    p.add_argument("--measure_levels",
                   default="records/2026-09-29-scale/measure-c16-levels.csv")
    p.add_argument("--measure_summary",
                   default="records/2026-09-29-scale/measure-c16-summary.csv")
    # 任务书 45-D：高分辨率输出（默认值 = 旧行为：dpi 85、64 色、不出 (c) 裁切）
    p.add_argument("--dpi", type=int, default=85, help="三联图 dpi（15 in 宽；170 → 2550 px）")
    p.add_argument("--colors", type=int, default=64, help="三联图 PNG 调色板色数（≤ 256）")
    p.add_argument("--crop_c", action="store_true",
                   help="另存 (c) 格裁切 windows-<slide>-l<L>-c.png（无标题，真彩）")
    p.add_argument("--crop_dpi", type=int, default=400)
    args = p.parse_args()

    cfg = yaml.safe_load(open(args.config))
    os.makedirs(args.out_dir, exist_ok=True)
    solvable = load_windows_csv(cfg["windows_csv"])
    evalw = load_windows_csv(cfg["eval_windows"])
    bfs_steps = {}
    for r in csv.DictReader(open(cfg["windows_csv"])):
        if r["levels"] not in ("", "null", "None"):
            bfs_steps[(r["slide"], int(r["levels"]),
                       (int(r["z_s"]), int(r["x0"]), int(r["y0"])))] = int(r["bfs_steps"])
    env, _ = make_env(cfg)
    rend = SideRenderer(env, args.thumb_level)
    rows = []
    for name in args.slides:
        for L in args.levels:
            rows.append(triptych(env, rend, name, L, solvable, evalw, bfs_steps,
                                 os.path.join(args.out_dir, f"windows-{name}-l{L}.png"),
                                 dpi=args.dpi, colors=args.colors,
                                 crop_c=(os.path.join(args.out_dir, f"windows-{name}-l{L}-c.png")
                                         if args.crop_c else None), crop_dpi=args.crop_dpi))
    with open(os.path.join(args.out_dir, "windows-triptych.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    stats_figure(args, cfg["eval_windows"], cfg["windows_csv"],
                 os.path.join(args.out_dir, "window-stats.png"),
                 os.path.join(args.out_dir, "window-stats.csv"))
    if args.anim:
        name = args.anim_slide or args.slides[0]
        L = args.anim_level
        w = evalw[name][L][0]
        n = animation(env, rend, name, L, w, args.anim)
        print(f"[anim] {name} L={L} window {w}: bfs {n} steps")
    env.close()


if __name__ == "__main__":
    main()
