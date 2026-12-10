"""论文 Fig. 4 的高清 demo 图（任务书 37-F）：一道整片题上四条轨迹叠画 + 两条策略的关键步 tile。

    python scripts/render_demo_figure.py --config configs/ppo_lnull.yaml --slide test_030 \\
        --traj bfs=results/traj35/bfs-lfull.jsonl cd=results/traj35/classifier-descent-lfull.jsonl \\
               dagger=results/traj35/dagger-lfull-det.jsonl ppo=results/traj35/ppo-lfull-det.jsonl \\
        --rows cd,dagger --out paper/figures/fig4-demo.png [--pdf] [--jpg_copy <dir>]

轨迹来自已导出的逐步 JSONL（`eval_model.py` / `run_policy.py --trajectories`，35-B / 37-A），本脚本
不重跑策略，只按位置序列取 tile 画图：
  顶行左：整张切片（DeepZoom `z_whole + --thumb_up` 层拼图）+ 肿瘤轮廓（绿）+ 四条轨迹
          （bfs 黑、classifier-descent 橙、DAgger 紫、PPO 蓝；点 = 每步视野中心，起点方块、
          终点成功 = 星、失败 = 叉）；红框 = 右图范围。
  顶行右：终点附近的放大图（范围 = 各条轨迹最深 `--zoom_levels` 层位置的包围盒外扩），同样叠轨迹，
          关键步标步号。
  第二、三行（`--rows`）：该策略 5 个关键步——起点、层深 k 首次到 1/3、2/3、首次到最深层、终点
          （重复的换成等距补足）；每格 = agent 此刻看到的真实 tile（≥ 256 px）+ 六个动作落点的缩略
          （UP DOWN LEFT RIGHT ZOOM_IN ZOOM_OUT，选中的红框）+ 一行小字：步号 · 所选动作 · k ·
          等效倍率（z_target ≈ 20×，每浅一层 ÷ 2）· 与肿瘤的重叠比例。
输出 PNG（`--width_in` × 300 dpi，默认 10 in = 3000 px 宽；`--px` 另给像素宽），`--pdf` 另存同名 .pdf。
"""
import argparse
import json
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

from histogym.data.slide_dataset import dataset_for  # noqa: E402
from histogym.envs.histo_env import HistoEnv  # noqa: E402

ACTION_NAMES = ["UP", "DOWN", "LEFT", "RIGHT", "ZOOM_IN", "ZOOM_OUT", "STAY"]
STYLE = {"bfs": ("#111111", "BFS oracle (shortest path)"),
         "cd": ("#e8710a", "classifier-descent"),
         "dagger": ("#7b2fbe", "DAgger-BFS"),
         "ppo": ("#1f6feb", "PPO")}
ENV_KEYS = ("max_step", "success_reward", "step_penalty", "reward_mode", "shaping_weight",
            "shaping_dist_cap", "gamma_shaping", "levels", "target_offset", "obs_size",
            "tau_by_class", "start", "bundle_cache")


def polygons(union):
    if union.is_empty:
        return []
    geoms = getattr(union, "geoms", [union])
    return [np.asarray(g.exterior.coords) for g in geoms if hasattr(g, "exterior")]


def load_traj(spec, slide, window):
    """"name=path[:rep]" -> (name, dict(positions, actions, overlaps, success))。"""
    name, path = spec.split("=", 1)
    rep = 0
    if ":" in path and path.rsplit(":", 1)[1].isdigit():
        path, rep = path.rsplit(":", 1)[0], int(path.rsplit(":", 1)[1])
    with open(path) as f:
        for line in f:
            t = json.loads(line)
            if t["slide"] == slide and int(t.get("rep", 0)) == rep and (
                    window is None or t["window"] == window):
                pos = [tuple(t["start"])] + [(s["z"], s["x"], s["y"]) for s in t["steps"]]
                return name, {"positions": [(int(p[0]), float(p[1]), float(p[2])) for p in pos],
                              "actions": [int(s["action"]) for s in t["steps"]],
                              "overlaps": [0.0] + [float(s["overlap"]) for s in t["steps"]],
                              "success": bool(t["success"]), "window": t["window"],
                              "label": t.get("label", "")}
    raise SystemExit(f"{path}: 没有 {slide} {window} rep={rep} 的轨迹")


class Canvas:
    def __init__(self, env):
        self.env = env
        self.T = env.tile_size

    def mosaic(self, z, x_lo, x_hi, y_lo, y_hi):
        e, T = self.env, self.T
        n_x, n_y = e.dz.level_tiles[z]
        x_lo, y_lo = max(x_lo, 0), max(y_lo, 0)
        x_hi, y_hi = min(x_hi, n_x - 1), min(y_hi, n_y - 1)
        canvas = np.full(((y_hi - y_lo + 1) * T, (x_hi - x_lo + 1) * T, 3), 255, np.uint8)
        for ty in range(y_lo, y_hi + 1):
            for tx in range(x_lo, x_hi + 1):
                t = np.asarray(e.dz.get_tile(z, (tx, ty)).convert("RGB"))
                t = t[(1 if ty > 0 else 0):, (1 if tx > 0 else 0):][:T, :T]
                canvas[(ty - y_lo) * T:(ty - y_lo) * T + t.shape[0],
                       (tx - x_lo) * T:(tx - x_lo) * T + t.shape[1]] = t
        return canvas, (x_lo * T, (x_hi + 1) * T, (y_hi + 1) * T, y_lo * T)

    def tile(self, pos, size):
        z, x, y = pos
        t = self.env.dz.get_tile(int(z), (x, y)).convert("RGB")
        T = self.T
        im = np.full((T, T, 3), 255, np.uint8)
        a = np.asarray(t)[(1 if y > 0 else 0):, (1 if x > 0 else 0):][:T, :T]
        im[:a.shape[0], :a.shape[1]] = a
        if size != T:
            from PIL import Image
            im = np.asarray(Image.fromarray(im).resize((size, size), Image.LANCZOS))
        return im

    def centers(self, positions, zv):
        """每步视野（一块 tile）与切片范围的交集的中心，换到第 zv 层像素。浅层的 tile 比切片大
        （整片缩略图那几层），不夹的话中心会落在切片外面。"""
        T = self.T
        w, h = self.env.dz.level_dimensions[zv]
        out = []
        for p in positions:
            f = T * 2.0 ** (zv - p[0])
            x0, y0 = p[1] * f, p[2] * f
            out.append([(max(x0, 0) + min(x0 + f, w)) / 2, (max(y0, 0) + min(y0 + f, h)) / 2])
        return np.array(out)

    def draw_map(self, ax, zv, rng, trajs, marks, lw=1.6, ms=14, whole=False):
        e = self.env
        img, ext = self.mosaic(zv, *rng)
        ax.imshow(img, extent=ext, interpolation="lanczos")
        k = 2.0 ** (zv - e.z_target)
        for c in polygons(e.tumor_union_dz_all[e.z_target]):
            ax.plot(c[:, 0] * k, c[:, 1] * k, color="#00d000", lw=1.0, zorder=2)
        for name, tr in trajs.items():
            col = STYLE[name][0]
            pts = self.centers(tr["positions"], zv)
            # bfs 画粗一档垫在下面：与别的轨迹重合时仍露出黑边
            ax.plot(pts[:, 0], pts[:, 1], "-", color=col, lw=lw * (2.4 if name == "bfs" else 1.0),
                    alpha=0.9, zorder=2.5 if name == "bfs" else 3)
            ax.scatter(pts[1:-1, 0], pts[1:-1, 1], s=ms, color=col, edgecolors="white",
                       linewidths=0.4, zorder=4)
            ax.scatter(pts[:1, 0], pts[:1, 1], s=ms * 3.5, marker="s", color="white",
                       edgecolors=col, linewidths=1.2, zorder=4)
            ax.scatter(pts[-1:, 0], pts[-1:, 1], s=ms * (9 if tr["success"] else 6),
                       marker="*" if tr["success"] else "X", color=col, edgecolors="white",
                       linewidths=0.6, zorder=6)
            for i in marks.get(name, []):
                ax.annotate(str(i), pts[i], xytext=(4, -4), textcoords="offset points",
                            fontsize=6, color=col, fontweight="bold", zorder=7,
                            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.75))
        if whole:
            w, h = e.dz.level_dimensions[zv]
            ax.set_xlim(0, w)
            ax.set_ylim(h, 0)
        else:
            ax.set_xlim(ext[0], ext[1])
            ax.set_ylim(ext[2], ext[3])
        ax.set_xticks([]), ax.set_yticks([])
        return ext


def key_steps(positions, z_root, n=5):
    """起点、k 首次 ≥ 1/3·kmax、≥ 2/3·kmax、首次到最深层、终点；重复的用等距步补足。"""
    ks = [p[0] - z_root for p in positions]
    kmax, last = max(ks), len(positions) - 1
    first = lambda v: next(i for i, k in enumerate(ks) if k >= v)   # noqa: E731
    idx = {0, last, first(kmax)}
    if kmax > 0:
        idx |= {first(math.ceil(kmax / 3)), first(math.ceil(2 * kmax / 3))}
    for i in np.linspace(0, last, n).round().astype(int).tolist() + list(range(last + 1)):
        if len(idx) >= min(n, last + 1):
            break
        idx.add(int(i))
    return sorted(idx)[:n] if len(idx) > n else sorted(idx)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/ppo_lnull.yaml")
    p.add_argument("--split", default="val")
    p.add_argument("--slide", required=True)
    p.add_argument("--window", default=None, help='"z x y"；默认取第一条轨迹里的窗口')
    p.add_argument("--traj", nargs="+", required=True, help="name=jsonl[:rep]，name ∈ bfs cd dagger ppo")
    p.add_argument("--rows", default="cd,dagger")
    p.add_argument("--thumb_up", type=int, default=3, help="整片图用 z_whole + N 层拼")
    p.add_argument("--zoom_levels", type=int, default=3, help="放大图包住各轨迹最深几层的位置")
    p.add_argument("--width_in", type=float, default=10.0)
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument("--px", type=int, default=None,
                   help="PNG 宽度像素：版面仍按 --width_in 排（字号 / 线宽比例不变），只改栅格化密度；"
                        "PNG 的 dpi 元数据仍写 --dpi")
    p.add_argument("--pdf", action="store_true")
    p.add_argument("--jpg_copy", default=None, help="另存一份 JPEG（质量 88）到这个目录（报告附件用）")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    with open(a.config) as f:
        cfg = yaml.safe_load(f)
    ds = dataset_for(cfg, a.split)
    kwargs = {k: cfg[k] for k in ENV_KEYS if k in cfg}
    img, xml = ds[0]
    env = HistoEnv(img, xml, cfg["tile_size"], cfg["result_path"], verbose=0,
                   slides=list(ds), labels=ds.labels, **kwargs)
    trajs = dict(load_traj(s, a.slide, a.window) for s in a.traj)
    window = tuple(int(v) for v in next(iter(trajs.values()))["window"].split())
    env.reset(options={"slide": a.slide, "window": window})
    cv = Canvas(env)
    z_t, z_root = env.z_target, window[0]
    rows = [r for r in a.rows.split(",") if r in trajs]
    keys = {r: key_steps(trajs[r]["positions"], z_root) for r in rows}

    W = a.width_in
    cell = W / 5.0
    top_h, row_h = W * 0.40, cell * 1.46
    fig = plt.figure(figsize=(W, top_h + row_h * len(rows) + 0.25), dpi=a.dpi)
    outer = fig.add_gridspec(1 + len(rows), 1, height_ratios=[top_h] + [row_h] * len(rows),
                             left=0.03, right=0.992, top=0.962, bottom=0.008, hspace=0.07)
    top = outer[0].subgridspec(1, 2, wspace=0.03)

    # 顶行左：整片
    zw = min(env.z_whole + a.thumb_up, z_t)
    n_x, n_y = env.dz.level_tiles[zw]
    ax = fig.add_subplot(top[0])
    cv.draw_map(ax, zw, (0, n_x - 1, 0, n_y - 1), trajs, {}, lw=1.3, ms=9, whole=True)
    # 顶行右：终点附近
    pts = []
    for name, tr in trajs.items():
        if name == "ppo" and not tr["success"]:
            continue
        zmax = max(q[0] for q in tr["positions"])
        pts += [((q[1] + 0.5) * 2.0 ** (z_t - q[0]), (q[2] + 0.5) * 2.0 ** (z_t - q[0]))
                for q in tr["positions"] if q[0] > zmax - a.zoom_levels]
    pts = np.array(pts)
    cx, cy = (pts.min(0) + pts.max(0)) / 2
    half = max(float((pts.max(0) - pts.min(0)).max()) * 0.75, 6.0)
    zv = int(min(z_t, max(z_root, z_t - math.ceil(math.log2(max(2 * half / 10.0, 1.0))))))
    f = 2.0 ** (zv - z_t)
    rng = (int((cx - half) * f), int((cx + half) * f), int((cy - half) * f), int((cy + half) * f))
    ax2 = fig.add_subplot(top[1])
    ext = cv.draw_map(ax2, zv, rng, trajs, keys, lw=1.8, ms=16)
    s = 2.0 ** (zw - zv)
    ax.add_patch(mpatches.Rectangle((ext[0] * s, ext[3] * s), (ext[1] - ext[0]) * s,
                                    (ext[2] - ext[3]) * s, fill=False, ec="red", lw=1.2, zorder=8))
    um = 0.243 * 2 ** (env.target_offset + z_t - zv) * (ext[1] - ext[0])     # 图宽，µm
    label = next(iter(trajs.values()))["label"]
    ax.set_title(f"{a.slide} ({label}) · whole slide\ngreen = tumour annotation · red box = right panel",
                 fontsize=6.5, pad=3)
    ax2.set_title(f"zoom (field ≈ {um / 1000:.1f} mm wide)\nnumbers = steps shown below",
                  fontsize=6.5, pad=3)
    handles = [plt.Line2D([], [], color=STYLE[n][0], lw=2,
                          label=f"{STYLE[n][1]}: {len(t['actions'])} steps, "
                                f"{'success' if t['success'] else 'fail'}")
               for n, t in trajs.items()]
    ax2.legend(handles=handles, loc="best", fontsize=6, framealpha=0.92, borderpad=0.4)

    # 关键步行
    for ri, r in enumerate(rows):
        tr = trajs[r]
        col = STYLE[r][0]
        gs = outer[1 + ri].subgridspec(1, 5, wspace=0.035)
        last = len(tr["positions"]) - 1
        for ci, i in enumerate(keys[r]):
            pos = tr["positions"][i]
            sub = gs[ci].subgridspec(3, 6, height_ratios=[6, 1, 0.75], hspace=0.04, wspace=0.05)
            axm = fig.add_subplot(sub[0, :])
            axm.imshow(cv.tile(pos, 512), interpolation="lanczos")
            axm.set_xticks([]), axm.set_yticks([])
            for sp in axm.spines.values():
                sp.set_edgecolor(col)
                sp.set_linewidth(1.6)
            act = tr["actions"][i] if i < last else None
            if ci == 0:
                axm.set_ylabel(STYLE[r][1], fontsize=8, color=col, fontweight="bold")
            for j, an in enumerate(range(6)):
                axs = fig.add_subplot(sub[1, j])
                axs.imshow(cv.tile(env.transition(list(pos), an), 128), interpolation="lanczos")
                axs.set_xticks([]), axs.set_yticks([])
                hit = act == an
                for sp in axs.spines.values():
                    sp.set_edgecolor("red" if hit else "0.6")
                    sp.set_linewidth(1.5 if hit else 0.4)
                axs.set_xlabel(["U", "D", "L", "R", "IN", "OUT"][j], fontsize=4.5, labelpad=1,
                               color="red" if hit else "0.3")
            axt = fig.add_subplot(sub[2, :])
            axt.axis("off")
            mag = 20.0 * 2.0 ** (pos[0] - z_t)
            mag_s = f"{mag:.0f}×" if mag >= 1 else f"{mag:.2g}×"
            what = (ACTION_NAMES[act] if act is not None
                    else ("SUCCESS" if tr["success"] else "FAIL (step limit)"))
            axt.text(0.5, 0.0, f"step {i}/{last} · {what}\nk={pos[0] - z_root} · ≈{mag_s} · "
                               f"overlap {tr['overlaps'][i]:.2f}",
                     fontsize=5.6, ha="center", va="bottom", linespacing=1.25,
                     transform=axt.transAxes)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    fig.savefig(a.out, dpi=a.dpi if a.px is None else a.px / a.width_in)
    if a.pdf:
        fig.savefig(os.path.splitext(a.out)[0] + ".pdf", dpi=a.dpi)
    plt.close(fig)
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    im = Image.open(a.out)
    if a.px is not None:
        im.load()
        im.save(a.out, dpi=(a.dpi, a.dpi), optimize=True)
    print(f"[demo] {a.out}: {im.size[0]}x{im.size[1]} px, {os.path.getsize(a.out) / 1e6:.2f} MB")
    if a.jpg_copy:
        os.makedirs(a.jpg_copy, exist_ok=True)
        jp = os.path.join(a.jpg_copy, os.path.splitext(os.path.basename(a.out))[0] + ".jpg")
        im.convert("RGB").save(jp, quality=88, optimize=True)
        print(f"[demo] {jp}: {os.path.getsize(jp) / 1e6:.2f} MB")
    for r in rows:
        tr = trajs[r]
        print(f"[demo] {r}: steps {len(tr['actions'])} success {tr['success']} key steps {keys[r]} "
              f"tiles_stepped {len({(q[0], math.floor(q[1]), math.floor(q[2])) for q in tr['positions']})}")


if __name__ == "__main__":
    main()
