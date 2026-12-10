"""人类阅片指标（任务书 33-B，06 §15.3 F4）：每次阅片（reader × slide × session）= 一条 episode。

输入 `pathogaze_to_grid.py` 的产物（`results/human/pathogaze-samples.csv.gz`、
`pathogaze-grid.csv`、`pathogaze-slides.csv`）+ PathoGaze 的 `Metadata.csv` / `Experience.csv`。

逐 episode：
  - `tiles_observed`：视口覆盖过的不同 tile 的并集大小；只数 z ≤ z_target 的层，更深的视口
    折算到 z_target 的祖先 tile（覆盖矩形在 `pathogaze_to_grid` 里已按 zc = min(z, z_target) 取）；
  - `steps` = 段数 − 1（段 = 相邻 (z, x, y) 相同的样本合并）；
  - `dwell_*`：各层停留时间比例，按相对 z_target 的层差分列（zmax = 40×、tgt = 20×、
    tgt-1 = 10×、tgt-2 = 5×、tgt-3 = 2.5×、tgt-4、tgt-5、tgt-6+）；
  - `reached_loose`：首个满足「z ≥ z_target − 2（≥ 5× 等效）且视口矩形与 tumor_union[zr]
    的 overlap ≥ τ_class」的样本，zr = min(z, z_target)，overlap 沿用 env 的归一化
    `area(∩) / tile_size²`（`check_overlap` / `tile_overlaps` 同式，分母是一块 tile 的面积，
    不是视口面积）；`reached_strict`：同上但 z ≥ z_target（20×）。`steps_to_reach` = 该样本
    所在段的序号，`tiles_to_reach` = 到该样本为止的覆盖并集，`time_to_reach_s`；
  - `time_s` = Metadata 的 taskCompletionTime / 1000；`track_s` = 鼠标流的最后时间戳。
只有 c16.csv 里的切片（Camelyon+ 精修标注，与 env 同一份 xml）算 reached；其余（阴性 /
不在 c16 的阳性）只算 tiles / steps / time，reached 记空。样本数 < 3 的阅片排除并计数。

输出 `results/human/human-episodes.csv`、`human-summary.csv`、`human-dispersion.csv`（实验 1
每张切片跨医生的离散度）。

    python scripts/human_metrics.py
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import shapely
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pathogaze_to_grid as pg  # noqa: E402

DWELL_COLS = ["dwell_zmax", "dwell_tgt", "dwell_tgt-1", "dwell_tgt-2", "dwell_tgt-3",
              "dwell_tgt-4", "dwell_tgt-5", "dwell_tgt-6+"]
MIN_SAMPLES = 3
LOOSE_DZ = 2           # z ≥ z_target − 2（≈ 5×）
CLASS_ORDER = ["macro", "micro", "itc", "negative"]
EXP_ORDER = ["resident", "< 5", "5 - 10", "> 10"]


def dwell_col(z_rel):
    if z_rel >= 1:
        return "dwell_zmax"
    if z_rel == 0:
        return "dwell_tgt"
    return f"dwell_tgt{z_rel}" if z_rel >= -5 else "dwell_tgt-6+"


def tumor_unions(row, levels):
    """env 同口径的每层肿瘤并集（LazySlide + Coor，xml = data/camelyon16-full 下的 Camelyon+ 精修）。"""
    from histogym.envs.histo_env import LazySlide
    from histogym.utils import coordination as Coor
    img = os.path.join("data/camelyon16-full", f"{row['slide']}.tif")
    xml = os.path.join("data/camelyon16-full", f"{row['slide']}.xml")
    dz = LazySlide(img, pg.TILE)
    coords = Coor.parse_xml(xml)
    out = {}
    for z in levels:
        segs = Coor.get_segment(Coor.get_dz_coor(dz, coords, z))
        u = unary_union(segs)
        shapely.prepare(u)
        out[z] = u
    dz.close()
    return out


def first_reach(g, unions, z_target, z_max, tau, z_min):
    """g：一条 episode 的样本（按时间）。-> 首个满足的样本下标（g 内位置）或 None。"""
    idx = np.flatnonzero(g["z"].values >= z_min)
    if len(idx) == 0:
        return None
    sub = g.iloc[idx]
    zr = np.minimum(sub["z"].values.astype(int), z_target)
    s = 2.0 ** (z_max - zr)
    x0, y0 = sub["vx"].values / s, sub["vy"].values / s
    x1, y1 = (sub["vx"].values + sub["vw"].values) / s, (sub["vy"].values + sub["vh"].values) / s
    # 去掉与上一个完全相同的矩形（鼠标移动不改视口），按块找第一个命中
    key = np.stack([zr, x0, y0, x1, y1], 1)
    keep = np.ones(len(key), bool)
    keep[1:] = np.any(key[1:] != key[:-1], axis=1)
    pos = np.flatnonzero(keep)
    for c in range(0, len(pos), 256):
        blk = pos[c:c + 256]
        ov = np.zeros(len(blk))
        for lvl in np.unique(zr[blk]):
            m = zr[blk] == lvl
            boxes = shapely.box(x0[blk][m], y0[blk][m], x1[blk][m], y1[blk][m])
            u = unions[int(lvl)]
            hit = shapely.intersects(u, boxes)
            a = np.zeros(m.sum())
            if hit.any():
                a[hit] = shapely.area(shapely.intersection(u, boxes[hit])) / (pg.TILE ** 2)
            ov[m] = a
        ok = np.flatnonzero(ov >= tau)
        if len(ok):
            return int(idx[blk[ok[0]]])
    return None


def episode_metrics(g, srow, unions):
    """一条 episode 的全部指标。g 已按时间排序、只含有效视口样本。"""
    z_max, z_target = int(srow["z_max"]), int(srow["z_target"])
    z = g["z"].values.astype(int)
    x, y = g["x"].values.astype(int), g["y"].values.astype(int)
    new = np.ones(len(g), bool)
    new[1:] = (z[1:] != z[:-1]) | (x[1:] != x[:-1]) | (y[1:] != y[:-1])
    seg_of = np.cumsum(new) - 1
    t = g["t_ms"].values
    t_end = float(g["t_end_ms"].iloc[0])
    dt = np.diff(np.append(t, max(t_end, t[-1]))) / 1000.0

    # 覆盖并集：按层的布尔网格；cum[i] = 处理完第 i 个样本后的并集大小
    G = pg.dz_geometry(srow["width"], srow["height"])
    grids, total = {}, 0
    cum = np.zeros(len(g), int)
    zc = g["zc"].values.astype(int)
    xa, xb = g["xa"].values.astype(int), g["xb"].values.astype(int)
    ya, yb = g["ya"].values.astype(int), g["yb"].values.astype(int)
    prev = None
    for i in range(len(g)):
        k = (zc[i], xa[i], xb[i], ya[i], yb[i])
        if k != prev and xb[i] >= xa[i] and yb[i] >= ya[i]:
            if zc[i] not in grids:
                nx, ny = G["tiles"][zc[i]]
                grids[zc[i]] = np.zeros((ny, nx), bool)
            blk = grids[zc[i]][ya[i]:yb[i] + 1, xa[i]:xb[i] + 1]
            total += int(blk.size - blk.sum())
            blk[:] = True
        prev = k
        cum[i] = total

    out = {"n_samples": len(g), "tiles_observed": total, "steps": int(seg_of[-1]),
           "track_s": max(t_end, t[-1]) / 1000.0,
           "max_z_rel": int(z.max() - z_target), "frac_time_ge5x": float(dt[z >= z_target - LOOSE_DZ].sum() / max(dt.sum(), 1e-9))}
    zrel = z - z_target
    tot = max(dt.sum(), 1e-9)
    for c in DWELL_COLS:
        out[c] = 0.0
    for zr_, d in zip(zrel, dt):
        out[dwell_col(int(zr_))] += d / tot
    for name, dz in (("loose", LOOSE_DZ), ("strict", 0)):
        if unions is None:
            out.update({f"reached_{name}": np.nan, f"steps_to_reach_{name}": np.nan,
                        f"tiles_to_reach_{name}": np.nan, f"time_to_reach_{name}_s": np.nan})
            continue
        i = first_reach(g, unions, z_target, z_max, float(srow["tau"]), z_target - dz)
        if i is None:
            out.update({f"reached_{name}": 0, f"steps_to_reach_{name}": np.nan,
                        f"tiles_to_reach_{name}": np.nan, f"time_to_reach_{name}_s": np.nan})
        else:
            out.update({f"reached_{name}": 1, f"steps_to_reach_{name}": int(seg_of[i]),
                        f"tiles_to_reach_{name}": int(cum[i]), f"time_to_reach_{name}_s": t[i] / 1000.0})
        # 与 agent 可比的「停下时的预算」：到达即停；没到达 = 整次阅片
        r = out[f"reached_{name}"]
        out[f"tiles_budget_{name}"] = (out[f"tiles_to_reach_{name}"] if r == 1 else
                                       (total if r == 0 else np.nan))
    return out


def load_meta(pg_root):
    rows = []
    for exp, short in pg.EXPERIMENTS.items():
        m = pd.read_csv(os.path.join(pg_root, exp, "Metadata.csv"))
        m["experiment"] = short
        m["reader"] = short + "-" + m["participantID"].astype(str)
        e = pd.read_csv(os.path.join(pg_root, exp, "Experience.csv"))
        e["experience"] = e["experience"].astype(str).str.strip()
        m = m.merge(e.rename(columns={"participantID": "pid_e"}), left_on="participantID",
                    right_on="pid_e", how="left")
        rows.append(m[["experiment", "reader", "imageID", "trialID", "taskCompletionTime",
                       "diagnosis", "correct", "experience"]])
    return pd.concat(rows, ignore_index=True).rename(columns={"imageID": "image_id",
                                                              "trialID": "session"})


def q(s, p):
    s = s.dropna()
    return float(s.quantile(p)) if len(s) else np.nan


def summarize(ep, scope, stratum, col):
    rows = []
    groups = [("all", ep)] if col is None else [(k, g) for k, g in ep.groupby(col, sort=False)]
    for k, g in groups:
        rows.append({
            "scope": scope, "stratum": stratum, "group": k,
            "n_slides": g["slide"].nunique(), "n_episodes": len(g),
            "n_readers": g["reader"].nunique(),
            "tiles_observed_median": q(g["tiles_observed"], 0.5),
            "tiles_observed_q1": q(g["tiles_observed"], 0.25),
            "tiles_observed_q3": q(g["tiles_observed"], 0.75),
            "tiles_observed_mean": g["tiles_observed"].mean(),
            "steps_median": q(g["steps"], 0.5), "steps_mean": g["steps"].mean(),
            "reached_rate_loose": g["reached_loose"].mean(),
            "reached_rate_strict": g["reached_strict"].mean(),
            "steps_to_reach_loose_median": q(g["steps_to_reach_loose"], 0.5),
            "tiles_to_reach_loose_median": q(g["tiles_to_reach_loose"], 0.5),
            "tiles_budget_loose_mean": g["tiles_budget_loose"].mean(),
            "tiles_budget_strict_mean": g["tiles_budget_strict"].mean(),
            "steps_to_reach_strict_median": q(g["steps_to_reach_strict"], 0.5),
            "tiles_to_reach_strict_median": q(g["tiles_to_reach_strict"], 0.5),
            "time_s_median": q(g["time_s"], 0.5),
            "time_to_reach_loose_s_median": q(g["time_to_reach_loose_s"], 0.5),
            "dwell_ge20x_mean": (g["dwell_zmax"] + g["dwell_tgt"]).mean(),
            "dwell_ge5x_mean": g["frac_time_ge5x"].mean(),
            "diagnosis_correct_rate": g["correct"].mean(),
        })
    return rows


def dispersion(ep):
    """实验 1（10 位医生 × 同 60 张）：每张切片跨医生的 tiles_observed 离散度与 reached 一致率。"""
    rows = []
    e1 = ep[ep["experiment"] == "E1"]
    for slide, g in e1.groupby("slide"):
        r = {"slide": slide, "class": g["class"].iloc[0], "split": g["split"].iloc[0],
             "n_readers": g["reader"].nunique(),
             "tiles_observed_median": g["tiles_observed"].median(),
             "tiles_observed_std": g["tiles_observed"].std(ddof=1),
             "tiles_observed_cv": g["tiles_observed"].std(ddof=1) / g["tiles_observed"].mean(),
             "tiles_observed_iqr_ratio": (g["tiles_observed"].quantile(0.75)
                                          - g["tiles_observed"].quantile(0.25))
             / max(g["tiles_observed"].median(), 1),
             "steps_median": g["steps"].median(), "time_s_median": g["time_s"].median()}
        for name in ("loose", "strict"):
            v = g[f"reached_{name}"].dropna().values
            if len(v) >= 2:
                n1 = v.sum()
                n = len(v)
                pairs = n * (n - 1) / 2
                agree = (n1 * (n1 - 1) / 2 + (n - n1) * (n - n1 - 1) / 2) / pairs
                r[f"reached_{name}_rate"] = v.mean()
                r[f"reached_{name}_pair_agree"] = agree
                r[f"reached_{name}_majority"] = max(n1, n - n1) / n
            else:
                r[f"reached_{name}_rate"] = r[f"reached_{name}_pair_agree"] = \
                    r[f"reached_{name}_majority"] = np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pathogaze", default="data/pathogaze")
    p.add_argument("--dir", default="results/human")
    a = p.parse_args()

    slides = pd.read_csv(os.path.join(a.dir, "pathogaze-slides.csv"))
    sl = slides.set_index("image_id")
    samples = pd.read_csv(os.path.join(a.dir, "pathogaze-samples.csv.gz"))
    meta = load_meta(a.pathogaze)

    union_cache = {}
    rows, excluded = [], []
    keys = ["experiment", "pid", "image_id", "session"]
    for n_ep, ((exp, pid, img, sess), g) in enumerate(samples.groupby(keys, sort=False)):
        g = g.dropna(subset=["z"]).sort_values("t_ms", kind="stable")
        srow = sl.loc[img]
        if len(g) < MIN_SAMPLES:
            excluded.append({"experiment": exp, "pid": pid, "slide": srow["slide"],
                             "session": sess, "n_samples": len(g)})
            continue
        unions = None
        if bool(srow["in_c16"]):
            if img not in union_cache:
                zt = int(srow["z_target"])
                union_cache[img] = tumor_unions(srow, range(zt - LOOSE_DZ, zt + 1))
            unions = union_cache[img]
        m = episode_metrics(g, srow, unions)
        m.update({"experiment": exp, "reader": f"{exp}-{pid}", "slide": srow["slide"],
                  "image_id": img, "session": int(sess), "split": srow["split"]
                  if isinstance(srow["split"], str) else "", "class": srow["class"],
                  "class_source": srow["class_source"], "in_c16": bool(srow["in_c16"]),
                  "z_target": int(srow["z_target"]), "z_init": int(srow["z_init"])})
        rows.append(m)
        if n_ep % 100 == 0:
            print(f"[episodes] {n_ep} …", flush=True)
    ep = pd.DataFrame(rows)
    ep = ep.merge(meta, on=["experiment", "reader", "image_id", "session"], how="left")
    ep["time_s"] = ep["taskCompletionTime"] / 1000.0
    ep["correct"] = ep["correct"].map({True: 1.0, False: 0.0, "True": 1.0, "False": 0.0})
    first = ["experiment", "reader", "experience", "slide", "session", "split", "class",
             "class_source", "in_c16", "n_samples", "tiles_observed", "steps", "time_s", "track_s",
             "reached_loose", "steps_to_reach_loose", "tiles_to_reach_loose",
             "time_to_reach_loose_s", "tiles_budget_loose", "reached_strict",
             "steps_to_reach_strict", "tiles_to_reach_strict", "time_to_reach_strict_s",
             "tiles_budget_strict"] + DWELL_COLS + ["frac_time_ge5x", "max_z_rel", "diagnosis",
                                                    "correct", "z_init", "z_target", "image_id"]
    ep = ep[first]
    ep.to_csv(os.path.join(a.dir, "human-episodes.csv"), index=False, float_format="%.4f")
    pd.DataFrame(excluded).to_csv(os.path.join(a.dir, "human-excluded.csv"), index=False)

    c16 = ep[ep["in_c16"]]
    S = ep[ep["in_c16"] & (ep["split"] == "val")]
    summ = []
    for scope, d in (("S", S), ("c16", c16), ("all", ep)):
        summ += summarize(d, scope, "all", None)
        summ += summarize(d, scope, "class", "class")
        summ += summarize(d, scope, "experience", "experience")
        summ += summarize(d, scope, "experiment", "experiment")
    summ = pd.DataFrame(summ)
    summ.to_csv(os.path.join(a.dir, "human-summary.csv"), index=False, float_format="%.4f")
    disp = dispersion(ep)
    disp.to_csv(os.path.join(a.dir, "human-dispersion.csv"), index=False, float_format="%.4f")
    print(f"[done] {len(ep)} episodes（排除 {len(excluded)}），S = {S['slide'].nunique()} 张 / "
          f"{len(S)} 次阅片；E1 离散度 {len(disp)} 张", flush=True)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(summ[summ["scope"] == "S"][["stratum", "group", "n_slides", "n_episodes",
                                          "tiles_observed_median", "steps_median",
                                          "reached_rate_loose", "reached_rate_strict",
                                          "time_s_median"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
