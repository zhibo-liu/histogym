"""PathoGaze1.0 病理医生视口轨迹 → DeepZoom 网格 `(z, x, y)`（任务书 33-A，06 §15.3 F4）。

数据（`data/pathogaze/`，只读；列含义以其 README.md 为准）：
  - `<exp>/MouseOnlyData.csv`：逐鼠标事件的视口 `ViewportUpperLeftX/Y(px)`（**左上角**，
    原图 level-0 像素）、`ViewportWidth/Height(px)`（原图像素）、`zoomScale`（**相对原图全分辨率**
    的缩放 = 屏幕像素 / 原图像素）、`relativeTimestamp(ms)`（相对图像加载）；
  - `<exp>/Metadata.csv`：`imageID, participantID, trialID, taskCompletionTime, diagnosis, correct`；
  - `ImageMetrics.csv`：`CAMELYONImageName ↔ experimentImageName`、宽高、`tumorSize`。

映射（与任务书 §2 步骤 1 的差别见报告 §1 / §5 与 decisions）：
  - **等效层按放大倍数取**：`z = round(z_max + log2(zoomScale))`，夹到 `[z_init − 1, z_max]`。
    zoomScale = 1 ↔ 40×（z_max），0.5 ↔ 20×（z_target，target_offset = 1）。等价写法
    `z = z_max − log2(w / W_screen)`，W_screen = w · zoomScale ≈ 2120 屏幕像素（实测）；
    任务书原式 `w / tile_size` 把整个屏幕当成一块 256 tile，会比放大倍数粗 ≈ 3 层
    （log2(2120/256) ≈ 3.05），「≥ 5× 等效」「20×」两个口径就无从谈起，所以按 README 改。
  - 中心 tile `(x, y) = floor(c / (tile · 2^(z_max − z)))`，夹到该层网格内；
  - **覆盖 tile** = 层 `zc = min(z, z_target)` 上与视口矩形（先裁到切片范围）相交的全部 tile
    （比 z_target 更深的视口折算到 z_target 的祖先 tile，与 agent 的 tiles_observed 同口径）；
  - 相邻样本 `(z, x, y)` 相同的合并成一段，`dwell_s` = 到下一段开始（末段到试次结束）。

输出：
  - `results/human/pathogaze-grid.csv`：一行 = 一段，`experiment, reader, slide, session, t, z, x, y,
    n_tiles_covered, dwell_s`（+ `seg`, `zc`, `z_rel`）；
  - `results/human/pathogaze-samples.csv.gz`：逐样本（视口去重后）中间表，`human_metrics.py` 读；
  - `results/human/pathogaze-slides.csv`：切片对齐 + 几何（z_max / z_init / z_target / 类别）。

    python scripts/pathogaze_to_grid.py            # 全部两个实验
"""
import argparse
import math
import os
import sys

import numpy as np
import pandas as pd

TILE = 256
TARGET_OFFSET = 1
EXPERIMENTS = {"EMSVDP10S60T600": "E1", "EMSVDP9D397T540": "E2"}
RAW_DIRS = ("CAMELYON16/testing/images", "CAMELYON16/training/tumor", "CAMELYON16/training/normal")
SIZE_TO_CLASS = {"Macro": "macro", "Micro": "micro", "Isolated": "itc", "Benign": "negative"}


# ---------------- 几何（纯函数，单测覆盖） ----------------

def dz_geometry(width, height, tile=TILE):
    """DeepZoom（limit_bounds=False）的层几何，与 histo_env.init_level / whole_level 同定义。
    -> dict(z_max, z_init, z_whole, dims[z], tiles[z])。"""
    z_max = int(math.ceil(math.log2(max(width, height))))
    dims = [(int(math.ceil(width / 2 ** (z_max - z))), int(math.ceil(height / 2 ** (z_max - z))))
            for z in range(z_max + 1)]
    tiles = [(int(math.ceil(w / tile)), int(math.ceil(h / tile))) for w, h in dims]
    z_init = next(z for z, ((nx, ny), (w, h)) in enumerate(zip(tiles, dims))
                  if (nx > 1 or ny > 1) and (w > tile and h > tile))
    z_whole = max(z for z, t in enumerate(tiles) if t == (1, 1))
    return {"z_max": z_max, "z_init": z_init, "z_whole": z_whole, "dims": dims, "tiles": tiles}


def equiv_level(zoom, z_max, z_lo):
    """zoomScale（屏幕像素 / 原图像素）-> (z 取整并夹到 [z_lo, z_max], 未取整的 z_f)。"""
    z_f = z_max + np.log2(np.asarray(zoom, float))
    z = np.clip(np.rint(z_f), z_lo, z_max).astype(int)
    return z, z_f


def viewport_cells(x0, y0, w, h, z, zc, z_max, dims0, tiles, tile=TILE):
    """一批视口（原图像素，左上角 + 宽高）-> 中心 tile (x, y)（层 z）与覆盖 tile 矩形
    [xa, xb] × [ya, yb]（层 zc，闭区间；视口完全在切片外时 xa > xb 或 ya > yb）。"""
    x0, y0, w, h = (np.asarray(a, float) for a in (x0, y0, w, h))
    z, zc = np.asarray(z, int), np.asarray(zc, int)
    W0, H0 = dims0
    s = 2.0 ** (z_max - z)
    nx = np.array([tiles[k][0] for k in z]) if z.size else np.zeros(0, int)
    ny = np.array([tiles[k][1] for k in z]) if z.size else np.zeros(0, int)
    cx = np.clip(np.floor((x0 + w / 2) / (tile * s)), 0, nx - 1).astype(int)
    cy = np.clip(np.floor((y0 + h / 2) / (tile * s)), 0, ny - 1).astype(int)
    # 覆盖：先把视口裁到切片 [0, W0) × [0, H0)，再到层 zc 取 tile 下标
    sc = 2.0 ** (z_max - zc)
    lx, rx = np.maximum(x0, 0.0), np.minimum(x0 + w, W0)
    ty, by = np.maximum(y0, 0.0), np.minimum(y0 + h, H0)
    eps = 1e-6
    xa = np.floor(lx / (tile * sc)).astype(int)
    xb = np.floor((rx - eps) / (tile * sc)).astype(int)
    ya = np.floor(ty / (tile * sc)).astype(int)
    yb = np.floor((by - eps) / (tile * sc)).astype(int)
    empty = (rx <= lx) | (by <= ty)
    xb = np.where(empty, xa - 1, xb)
    return cx, cy, xa, xb, ya, yb


def rect_count(xa, xb, ya, yb):
    return np.maximum(xb - xa + 1, 0) * np.maximum(yb - ya + 1, 0)


# ---------------- 数据 ----------------

def find_raw(data_root, name):
    for d in RAW_DIRS:
        p = os.path.join(data_root, d, f"{name}.tif")
        if os.path.exists(p):
            return p
    return None


def slide_table(pg_root, data_root, split_csv, tau_by_class, check_openslide=True):
    """ImageMetrics × splits/c16.csv × DeepZoom 几何。名字对齐：`CAMELYONImageName` 先对
    c16.csv 的 `slide`（= CAMELYON16 原名，data/camelyon16-full 的软链接指向原名 .tif），
    再记录对 `source_name` 的直接匹配数（报告 §5）。"""
    im = pd.read_csv(os.path.join(pg_root, "ImageMetrics.csv"))
    c16 = pd.read_csv(split_csv)
    by_slide = c16.set_index("slide")
    rows = []
    for _, r in im.iterrows():
        name = r["CAMELYONImageName"]
        row = {"slide": name, "image_id": r["experimentImageName"], "lab": r["lab"],
               "pg_width": r["width(px)"], "pg_height": r["height(px)"],
               "pg_tumor_size": r["tumorSize"], "pg_diagnosis": r["diagnosis"],
               "in_c16": name in by_slide.index,
               "source_name_match": bool((c16["source_name"] == name).any())}
        if row["in_c16"]:
            row["split"] = by_slide.loc[name, "split"]
            row["class"] = by_slide.loc[name, "class"]
            row["class_source"] = "camelyon+"
        else:
            row["split"] = ""
            row["class"] = SIZE_TO_CLASS.get(str(r["tumorSize"]).strip(), "unknown")
            row["class_source"] = "pathogaze"
        raw = find_raw(data_root, name)
        row["raw_path"] = raw or ""
        W, H = float(r["width(px)"]), float(r["height(px)"])
        row["dims_source"] = "imagemetrics"
        if raw and check_openslide:
            import openslide
            from openslide.deepzoom import DeepZoomGenerator
            sl = openslide.OpenSlide(raw)
            dz = DeepZoomGenerator(sl, tile_size=TILE, overlap=1, limit_bounds=False)
            W, H = dz.level_dimensions[-1]
            row["dims_source"] = "openslide"
            row["dims_mismatch"] = (int(W), int(H)) != (int(r["width(px)"]), int(r["height(px)"]))
            g = dz_geometry(W, H)
            assert g["z_max"] == dz.level_count - 1 and tuple(g["tiles"][-1]) == dz.level_tiles[-1], name
            sl.close()
        g = dz_geometry(W, H)
        row.update({"width": int(W), "height": int(H), "z_max": g["z_max"], "z_init": g["z_init"],
                    "z_whole": g["z_whole"], "z_target": g["z_max"] - TARGET_OFFSET,
                    "tau": tau_by_class.get(row["class"], float("nan"))})
        rows.append(row)
    return pd.DataFrame(rows)


def load_mouse(pg_root, exp):
    d = pd.read_csv(os.path.join(pg_root, exp, "MouseOnlyData.csv"))
    d = d.rename(columns={"experimentImageName": "image_id", "participantID": "pid",
                          "trialID": "session", "relativeTimestamp(ms)": "t_ms",
                          "ViewportUpperLeftX(px)": "vx", "ViewportUpperLeftY(px)": "vy",
                          "ViewportWidth(px)": "vw", "ViewportHeight(px)": "vh"})
    d["experiment"] = EXPERIMENTS[exp]
    return d


def map_experiment(d, slides):
    """一个实验的鼠标表 -> 逐样本（视口有效）DataFrame，带 z / 中心 / 覆盖矩形。"""
    geo = slides.set_index("image_id")
    out = []
    keys = ["experiment", "pid", "image_id", "session"]
    for (exp, pid, img, sess), g in d.groupby(keys, sort=False):
        if img not in geo.index:
            continue
        s = geo.loc[img]
        g = g.sort_values("t_ms", kind="stable")
        t_end = float(g["t_ms"].max())
        v = g.dropna(subset=["vw", "vh", "vx", "vy", "zoomScale"])
        v = v[(v["vw"] > 0) & (v["vh"] > 0) & (v["zoomScale"] > 0)]
        if v.empty:
            out.append(pd.DataFrame({"experiment": [exp], "pid": [pid], "image_id": [img],
                                     "session": [sess], "t_end_ms": [t_end], "n_raw": [0]}))
            continue
        G = dz_geometry(s["width"], s["height"])
        z, z_f = equiv_level(v["zoomScale"].values, G["z_max"], s["z_init"] - 1)
        zc = np.minimum(z, s["z_target"])
        cx, cy, xa, xb, ya, yb = viewport_cells(v["vx"].values, v["vy"].values, v["vw"].values,
                                                v["vh"].values, z, zc, G["z_max"],
                                                (s["width"], s["height"]), G["tiles"])
        ins = ((v["vx"].values < s["width"]) & (v["vx"].values + v["vw"].values > 0)
               & (v["vy"].values < s["height"]) & (v["vy"].values + v["vh"].values > 0))
        inside_full = ((v["vx"].values >= 0) & (v["vy"].values >= 0)
                       & (v["vx"].values + v["vw"].values <= s["width"])
                       & (v["vy"].values + v["vh"].values <= s["height"]))
        out.append(pd.DataFrame({
            "experiment": exp, "pid": pid, "image_id": img, "session": sess,
            "t_ms": v["t_ms"].values, "event": v["eventType"].values,
            "vx": v["vx"].values, "vy": v["vy"].values, "vw": v["vw"].values, "vh": v["vh"].values,
            "zoom": v["zoomScale"].values, "z_f": z_f, "z": z, "zc": zc, "x": cx, "y": cy,
            "xa": xa, "xb": xb, "ya": ya, "yb": yb,
            "overlaps_slide": ins, "inside_slide": inside_full,
            "t_end_ms": t_end, "n_raw": len(v)}))
    return pd.concat(out, ignore_index=True)


def segments(samples):
    """逐样本 -> 段：相邻 (z, x, y) 相同的合并；`n_tiles_covered` = 段内覆盖并集大小。"""
    rows = []
    valid = samples.dropna(subset=["z"])
    for key, g in valid.groupby(["experiment", "pid", "image_id", "session"], sort=False):
        z, x, y = g["z"].values.astype(int), g["x"].values.astype(int), g["y"].values.astype(int)
        new = np.ones(len(g), bool)
        new[1:] = (z[1:] != z[:-1]) | (x[1:] != x[:-1]) | (y[1:] != y[:-1])
        seg_id = np.cumsum(new) - 1
        t = g["t_ms"].values
        starts = np.flatnonzero(new)
        t_end = float(g["t_end_ms"].iloc[0])
        for k, i0 in enumerate(starts):
            i1 = starts[k + 1] if k + 1 < len(starts) else len(g)
            sub = g.iloc[i0:i1]
            cells = set()
            for zc_, a, b, c, d in sub[["zc", "xa", "xb", "ya", "yb"]].drop_duplicates().itertuples(
                    index=False):
                for xi in range(int(a), int(b) + 1):
                    for yi in range(int(c), int(d) + 1):
                        cells.add((int(zc_), xi, yi))
            t_next = t[i1] if i1 < len(g) else max(t_end, t[i1 - 1])
            rows.append({"experiment": key[0], "pid": key[1], "image_id": key[2], "session": key[3],
                         "seg": k, "t": t[i0] / 1000.0, "z": z[i0], "x": x[i0], "y": y[i0],
                         "zc": int(sub["zc"].iloc[0]), "n_tiles_covered": len(cells),
                         "dwell_s": (t_next - t[i0]) / 1000.0, "n_samples": i1 - i0})
        del seg_id
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pathogaze", default="data/pathogaze")
    p.add_argument("--data_root", default="data")
    p.add_argument("--split_csv", default="splits/c16.csv")
    p.add_argument("--config", default="configs/ppo_lnull.yaml", help="取 tau_by_class")
    p.add_argument("--out", default="results/human")
    p.add_argument("--no_openslide", action="store_true", help="几何只用 ImageMetrics 宽高")
    a = p.parse_args()

    import yaml
    with open(a.config) as f:
        tau_by_class = dict(yaml.safe_load(f).get("tau_by_class") or {})
    os.makedirs(a.out, exist_ok=True)

    slides = slide_table(a.pathogaze, a.data_root, a.split_csv, tau_by_class,
                         check_openslide=not a.no_openslide)
    slides.to_csv(os.path.join(a.out, "pathogaze-slides.csv"), index=False)
    print(f"[slides] {len(slides)} 张；在 c16.csv 的 {int(slides['in_c16'].sum())} 张"
          f"（val {int((slides['split'] == 'val').sum())}）；source_name 直接匹配 "
          f"{int(slides['source_name_match'].sum())}；无原图 {int((slides['raw_path'] == '').sum())}；"
          f"宽高与 ImageMetrics 不一致 {int(slides.get('dims_mismatch', pd.Series(dtype=bool)).fillna(False).sum())}",
          flush=True)

    frames = []
    for exp in EXPERIMENTS:
        d = load_mouse(a.pathogaze, exp)
        unknown = sorted(set(d["image_id"]) - set(slides["image_id"]))
        if unknown:
            print(f"[{exp}] ImageMetrics 里没有的 imageID：{unknown}", flush=True)
        m = map_experiment(d, slides)
        print(f"[{exp}] {len(d)} 行 -> 视口有效样本 {int(m['z'].notna().sum())}", flush=True)
        frames.append(m)
    samples = pd.concat(frames, ignore_index=True)
    name_of = slides.set_index("image_id")["slide"]
    samples["slide"] = samples["image_id"].map(name_of)
    samples["reader"] = samples["experiment"] + "-" + samples["pid"].astype(str)
    samples.to_csv(os.path.join(a.out, "pathogaze-samples.csv.gz"), index=False,
                   float_format="%.6g")

    seg = segments(samples)
    seg["slide"] = seg["image_id"].map(name_of)
    seg["reader"] = seg["experiment"] + "-" + seg["pid"].astype(str)
    zt = seg["slide"].map(slides.set_index("slide")["z_target"])
    seg["z_rel"] = seg["z"] - zt
    cols = ["experiment", "reader", "slide", "session", "t", "z", "x", "y", "n_tiles_covered",
            "dwell_s", "seg", "zc", "z_rel", "n_samples"]
    seg[cols].to_csv(os.path.join(a.out, "pathogaze-grid.csv"), index=False, float_format="%.4f")
    v = samples.dropna(subset=["z"])
    frac = v["z_f"] - np.rint(v["z_f"])
    print(f"[grid] {len(seg)} 段，{seg.groupby(['experiment', 'reader', 'slide', 'session']).ngroups} "
          f"次阅片；视口完全在切片外 {1 - v['overlaps_slide'].mean():.4f}，部分在外 "
          f"{(v['overlaps_slide'] & ~v['inside_slide']).mean():.4f}；|z_f − round| 中位 "
          f"{frac.abs().median():.3f}，p90 {frac.abs().quantile(0.9):.3f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
