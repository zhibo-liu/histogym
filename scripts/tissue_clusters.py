"""
组织簇：Virchow2 特征聚类当「代理组织类型」，看策略的行为是否随簇变化（任务书 35-F；06 §18 K2）。

    python scripts/tissue_clusters.py --traj_dir results/traj35 --out_dir results/clusters35 \\
        --report_dir records/<date>-visuals-probes/clusters --map_slides test_001 test_033

1. c16 val 全部前景 tile 在 z_c = z_target − 3（≈ 2.5×，一格 ≈ 1 mm）的 virchow2 特征（缓存原值，
   不做标准化）做 k-means（k = 8，sklearn，random_state 0，n_init 10）。`clusters.csv`
   （slide, x, y, cluster, tumor_below；体积大，放 --out_dir）；`cluster-summary.csv`（每簇格数、
   占比、子树含成功位置的比例、macro / micro / itc 切片上的占比）；`cluster-gallery.png`
   （每簇随机 16 块示例 tile，seed 0）。簇对应什么组织由人看图判读，这里不下结论。
2. 轨迹（export_trajectories.sh 的 JSONL）按「动作之前所在格的簇」分组：
   当前格比 z_c 细 → 取它在 z_c 层的祖先格的簇；比 z_c 粗 → 取它覆盖的 z_c 前景格里占多数的簇；
   没有前景格 → 簇 −1（背景）。
   每簇：动作分布（zoom-in / 横移 / zoom-out / no-op（动作不是 STAY 但位置没变）/ stay）、
   平均 shaping（该步动作拿到的 shaping 项）、平均 V（只对 PPO：同一个模型的 critic 在该状态的值，
   观测按该 episode 的窗口重建）。策略：PPO（主表 seed 0，sto 8 条 / 窗口）、bfs、random（×8），
   L = 7 与 full。`cluster-actions.csv`。
3. χ² 独立性检验（簇 × 动作类别，scipy.stats.chi2_contingency，去掉全 0 的行列）：每个策略 × L 一个
   总的 p 值；另按层深 k 分层各做一次（簇与层深相关，总表的 p 会把「层深不同」算进去）。
   `cluster-chi2.csv`。步与步之间不独立（同一条轨迹内相关），p 值偏乐观，只作量级参考。
4. `--map_slides` 的簇图叠缩略图（`cluster-map-<slide>.png`）。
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
from value_map import build_env, load_run, obs_at, stack_obs, values  # noqa: E402

from histogym.data.windows import subtree_positive  # noqa: E402

K_CLUSTERS = 8
CATS = ["zoom_in", "lateral", "zoom_out", "noop", "stay"]


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def action_cat(step):
    a, moved = step["action"], step.get("moved", True)
    if a == 6:
        return "stay"
    if not moved:
        return "noop"
    return "zoom_in" if a == 4 else "zoom_out" if a == 5 else "lateral"


def fit_clusters(env, names, out_dir, seed=0):
    from sklearn.cluster import KMeans
    X, meta, grids = [], [], {}
    for name in names:
        env.reset(options={"slide": name})
        z_c = env.z_target - 3
        feats, idx = env.feature_store.level_arrays(name, z_c)
        sx, sy = success_positions(env)
        n_y, n_x = idx.shape
        pos = subtree_positive(sx, sy, 3, n_x, n_y)
        ys, xs = np.nonzero(idx >= 0)
        X.append(np.asarray(feats[idx[ys, xs]], dtype=np.float32))
        meta += [(name, int(x), int(y), int(pos[y, x])) for x, y in zip(xs, ys)]
        grids[name] = {"z_c": z_c, "shape": (n_y, n_x), "label": env.labels.get(name, "")}
    X = np.concatenate(X)
    print(f"[clusters] {len(X)} foreground tiles × {X.shape[1]} dims, {len(names)} slides",
          flush=True)
    km = KMeans(n_clusters=K_CLUSTERS, random_state=seed, n_init=10).fit(X)
    lab = km.labels_
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "clusters.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["slide", "x", "y", "cluster", "tumor_below"])
        for (name, x, y, t), c in zip(meta, lab):
            w.writerow([name, x, y, int(c), t])
    for name, g in grids.items():
        g["grid"] = np.full(g["shape"], -1, dtype=int)
    for (name, x, y, t), c in zip(meta, lab):
        grids[name]["grid"][y, x] = int(c)
    return grids, meta, lab


def cell_cluster(g, pos):
    """位置 (z, x, y) -> 簇 id（见文件头）。"""
    z, fx, fy = int(pos[0]), int(pos[1] // 1), int(pos[2] // 1)
    grid, z_c = g["grid"], g["z_c"]
    n_y, n_x = grid.shape
    if z >= z_c:
        d = z - z_c
        x, y = min(fx >> d, n_x - 1), min(fy >> d, n_y - 1)
        return int(grid[y, x])
    s = 2 ** (z_c - z)
    blk = grid[fy * s:(fy + 1) * s, fx * s:(fx + 1) * s]
    blk = blk[blk >= 0]
    if blk.size == 0:
        return -1
    return int(np.bincount(blk, minlength=K_CLUSTERS).argmax())


def traj_rows(trajs, grids, policy, L, vfun=None):
    rows = []
    for t in trajs:
        g = grids[t["slide"]]
        pos = [tuple(t["start"])] + [(s["z"], s["x"], s["y"]) for s in t["steps"]]
        v = vfun(t, pos[:-1]) if vfun is not None else [np.nan] * len(t["steps"])
        z0 = int(pos[0][0])
        for i, s in enumerate(t["steps"]):
            rows.append({"policy": policy, "L": L, "slide": t["slide"],
                         "cluster": cell_cluster(g, pos[i]), "k": int(pos[i][0]) - z0,
                         "cat": action_cat(s), "shaping": s.get("shaping", np.nan),
                         "V": float(v[i])})
    return rows


def make_vfun(run):
    cfg, model = load_run(run)
    env, _ = build_env(cfg, "val")

    def vfun(t, states):
        env.reset(options={"slide": t["slide"],
                           "window": tuple(int(v) for v in t["window"].split())})
        out = []
        for i in range(0, len(states), 256):
            out.extend(values(model.policy, stack_obs([obs_at(env, p) for p in states[i:i + 256]])))
        return out
    return vfun, env


def chi2(rows):
    from scipy.stats import chi2_contingency
    clusters = sorted({r["cluster"] for r in rows})
    tab = np.zeros((len(clusters), len(CATS)))
    for r in rows:
        tab[clusters.index(r["cluster"]), CATS.index(r["cat"])] += 1
    tab = tab[tab.sum(1) > 0][:, tab.sum(0) > 0]
    if tab.shape[0] < 2 or tab.shape[1] < 2:
        return {"n": int(tab.sum()), "chi2": float("nan"), "dof": 0, "p": float("nan"),
                "cramers_v": float("nan")}
    c, p, dof, _ = chi2_contingency(tab)
    v = float(np.sqrt(c / (tab.sum() * (min(tab.shape) - 1))))
    return {"n": int(tab.sum()), "chi2": float(c), "dof": int(dof), "p": float(p),
            "cramers_v": v}


def gallery(env, meta, lab, path, per=16, size=48, seed=0):
    from PIL import Image
    rng = np.random.default_rng(seed)
    canvas = Image.new("RGB", (per * size + 40, K_CLUSTERS * size), "white")
    from PIL import ImageDraw
    draw = ImageDraw.Draw(canvas)
    for c in range(K_CLUSTERS):
        ids = np.flatnonzero(lab == c)
        pick = rng.choice(ids, size=min(per, len(ids)), replace=False)
        draw.text((4, c * size + size // 2 - 5), f"c{c}", fill="black")
        for j, i in enumerate(pick):
            name, x, y, _ = meta[i]
            env.reset(options={"slide": name})
            t = env.dz.get_tile(env.z_target - 3, (x, y)).convert("RGB").resize((size, size))
            canvas.paste(t, (40 + j * size, c * size))
    canvas.quantize(colors=128, dither=Image.NONE).save(path, optimize=True)
    print("wrote", path, os.path.getsize(path) // 1024, "KB")


def cluster_map(env, grids, slide, path, thumb_level):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from plot_windows import save_png
    from render_episode import SideRenderer, polygons
    env.reset(options={"slide": slide})
    rend = SideRenderer(env, thumb_level)
    zt = rend._level()
    T = env.tile_size
    tx, ty = env.dz.level_tiles[zt]
    w, h = env.dz.level_dimensions[zt]
    g = grids[slide]
    f = T * 2.0 ** (zt - g["z_c"])
    n_y, n_x = g["grid"].shape
    cmap = ListedColormap(plt.get_cmap("tab10").colors[:K_CLUSTERS])
    fig, axes = plt.subplots(1, 2, figsize=(11, 6))
    for ax in axes:
        ax.imshow(rend.mosaic(zt, 0, tx - 1, 0, ty - 1), extent=(0, tx * T, ty * T, 0))
        kk = 2.0 ** (zt - env.z_target)
        for c in polygons(env.tumor_union_dz_all[env.z_target]):
            ax.plot(c[:, 0] * kk, c[:, 1] * kk, color="black", lw=1.0)
        ax.set_xlim(0, w), ax.set_ylim(h, 0)
        ax.set_xticks([]), ax.set_yticks([])
    grid = np.ma.masked_less(g["grid"], 0)
    im = axes[1].imshow(grid, extent=(0, n_x * f, n_y * f, 0), cmap=cmap,
                        norm=BoundaryNorm(np.arange(-0.5, K_CLUSTERS), K_CLUSTERS), alpha=0.75,
                        interpolation="nearest")
    cb = fig.colorbar(im, ax=axes[1], fraction=0.04, pad=0.02, ticks=range(K_CLUSTERS))
    cb.ax.set_yticklabels([f"c{i}" for i in range(K_CLUSTERS)])
    axes[0].set_title(f"{slide} ({g['label']}): thumbnail, black = tumour annotation", fontsize=9)
    axes[1].set_title("k-means cluster of each foreground tile at z_target − 3", fontsize=9)
    fig.tight_layout()
    save_png(fig, path, colors=96, dpi=90)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/ppo_l7.yaml")
    p.add_argument("--traj_dir", default="results/traj35")
    p.add_argument("--out_dir", default="results/clusters35")
    p.add_argument("--report_dir", required=True)
    p.add_argument("--map_slides", nargs="*", default=[])
    p.add_argument("--thumb_level", default="z_whole+2")
    args = p.parse_args()
    os.makedirs(args.report_dir, exist_ok=True)
    cfg = yaml.safe_load(open(args.config))
    cfg["encoder"] = "virchow2"
    env, ds = build_env(cfg, "val")
    grids, meta, lab = fit_clusters(env, ds.names, args.out_dir)

    # 簇摘要
    n = len(lab)
    by_label = collections.Counter((grids[m[0]]["label"], int(c)) for m, c in zip(meta, lab))
    tot_label = collections.Counter(grids[m[0]]["label"] for m in meta)
    tum = np.array([m[3] for m in meta])
    with open(os.path.join(args.report_dir, "cluster-summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cluster", "n_tiles", "frac", "n_slides", "frac_tumor_below",
                    "frac_within_macro", "frac_within_micro", "frac_within_itc"])
        for c in range(K_CLUSTERS):
            m = lab == c
            w.writerow([c, int(m.sum()), round(m.sum() / n, 4),
                        len({meta[i][0] for i in np.flatnonzero(m)}),
                        round(float(tum[m].mean()), 4)]
                       + [round(by_label[(lb, c)] / max(tot_label[lb], 1), 4)
                          for lb in ("macro", "micro", "itc")])
    gallery(env, meta, lab, os.path.join(args.report_dir, "cluster-gallery.png"))
    for slide in args.map_slides:
        cluster_map(env, grids, slide,
                    os.path.join(args.report_dir, f"cluster-map-{slide}.png"), args.thumb_level)
    env.close()

    # 轨迹 × 簇
    rows = []
    for L, run in (("7", "main-ppo-virchow2-l7-s0"), ("full", "main-ppo-virchow2-lfull-s0")):
        vfun, venv = make_vfun(run)
        rows += traj_rows(load_jsonl(os.path.join(args.traj_dir, f"ppo-l{L}-sto.jsonl")),
                          grids, "ppo", L, vfun)
        venv.close()
        for pol in ("bfs", "random"):
            rows += traj_rows(load_jsonl(os.path.join(args.traj_dir, f"{pol}-l{L}.jsonl")),
                              grids, pol, L)
        print(f"[clusters] L={L} trajectories done ({len(rows)} steps so far)", flush=True)

    with open(os.path.join(args.report_dir, "cluster-actions.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["policy", "L", "cluster", "n_steps", "frac_steps"] + CATS
                   + ["mean_k", "mean_shaping", "mean_V"])
        for pol, L in sorted({(r["policy"], r["L"]) for r in rows}):
            sub = [r for r in rows if r["policy"] == pol and r["L"] == L]
            for c in [-1] + list(range(K_CLUSTERS)) + ["all"]:
                ss = sub if c == "all" else [r for r in sub if r["cluster"] == c]
                if not ss:
                    w.writerow([pol, L, c, 0, 0] + [""] * (len(CATS) + 3))
                    continue
                cnt = collections.Counter(r["cat"] for r in ss)
                v = np.array([r["V"] for r in ss], dtype=float)
                w.writerow([pol, L, c, len(ss), round(len(ss) / len(sub), 4)]
                           + [round(cnt[k] / len(ss), 4) for k in CATS]
                           + [round(float(np.mean([r["k"] for r in ss])), 3),
                              round(float(np.nanmean([r["shaping"] for r in ss])), 4),
                              "" if np.isnan(v).all() else round(float(np.nanmean(v)), 4)])
    with open(os.path.join(args.report_dir, "cluster-chi2.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["policy", "L", "stratum", "n", "chi2", "dof", "p", "cramers_v"])
        for pol, L in sorted({(r["policy"], r["L"]) for r in rows}):
            sub = [r for r in rows if r["policy"] == pol and r["L"] == L]
            for name, ss in [("all", sub)] + [
                    (f"k={k}", [r for r in sub if r["k"] == k])
                    for k in sorted({r["k"] for r in sub})]:
                if len(ss) < 50:
                    continue
                c = chi2(ss)
                w.writerow([pol, L, name, c["n"], round(c["chi2"], 2), c["dof"],
                            f"{c['p']:.3g}", round(c["cramers_v"], 4)])
                if name == "all":
                    print(f"[clusters] chi2 {pol} L={L}: n={c['n']} chi2={c['chi2']:.1f} "
                          f"dof={c['dof']} p={c['p']:.3g} V={c['cramers_v']:.3f}")
    print("wrote cluster-actions.csv, cluster-chi2.csv")


if __name__ == "__main__":
    main()
