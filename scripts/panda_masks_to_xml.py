"""
PANDA 探针（任务书 36 步骤 A）：OpenSlide 能不能开、层数 / 倍率、µm/px、mask 编码，
并按「目标层像素尺寸落在 0.4–0.6 µm/px」的规则算 `target_offset`。

用法:
    python scripts/panda_masks_to_xml.py --probe \\
        --out records/<date>-panda-subset/probes/panda-probe.csv
    python scripts/panda_masks_to_xml.py --mpp_scan \\
        --out records/<date>-panda-subset/probes/panda-pool-mpp.csv

`--probe`：`pool.csv` 里前 5 张 `role == pool`（Radboud）+ 5 张 `role == probe`
（Karolinska），逐张一行。`--mpp_scan`：池里全部 `status == ok` 的片只读 TIFF 元数据
（µm/px、尺寸、DeepZoom 层数），不读像素。两种模式都**只读** `data/panda/`。

`--all`（步骤 B）：池里全部 `status == ok` 的片（含 probe），mask **level 1**
（下采样 4，Radboud 1.94 µm/px；06 §19.6 M2）→ 二值癌区 → 闭运算 / 去小连通域 / 填洞
→ 每个连通域一个外轮廓多边形 → ASAP XML（level-0 像素坐标），写到
`data/panda/annotations/<id>.xml`（`data/panda/` 下唯一可写的目录；CC BY-SA-NC，
不进仓库），并写每张的面积统计 `splits/panda-mask-stats.csv`：

    python scripts/panda_masks_to_xml.py --all --workers 24

`--figures <dir>`：读 `panda-mask-stats.csv` 画 `cancer_frac` 直方图与两张
「mask 叠多边形」缩略图示例（报告附件）。
"""

import argparse
import csv
import os
import time

import cv2
import numpy as np
import openslide
from openslide.deepzoom import DeepZoomGenerator

from histogym.envs.histo_env import init_level, whole_level

PANDA_ROOT = "data/panda"
TILE_SIZE = 256
# 06 §1：目标层 ≈ 20×。任务书 36 步骤 A 的规则：mpp_x × 2^offset 落在这个区间
TARGET_MPP_RANGE = (0.4, 0.6)
# 任务书 36 §3 #1：文件里读不到 µm/px 时的文献值
LITERATURE_MPP = {"radboud": 0.24, "karolinska": 0.45}
# mask 红通道里算「癌」的取值（任务书 36 §1）
CANCER_RULE = {"radboud": lambda red: red >= 3, "karolinska": lambda red: red == 2}

PROBE_COLUMNS = ["image_id", "data_provider", "isup_grade", "gleason_score", "role",
                 "openslide_ok", "vendor", "level_count", "level_dimensions",
                 "level_downsamples", "mpp_x", "mpp_source", "target_offset",
                 "target_mpp", "dz_levels", "z_max", "z_init", "z_whole",
                 "L_full_offset1", "L_full_offset_rule", "mask_ok", "mask_reader",
                 "mask_levels", "mask_red_values", "tissue_frac", "cancer_frac", "read_s"]
SCAN_COLUMNS = ["image_id", "data_provider", "isup_grade", "role", "mpp_x", "mpp_source",
                "level_count", "level0_w", "level0_h", "target_offset", "dz_levels",
                "z_max", "z_init", "z_whole", "L_full_offset1", "L_full_offset_rule"]


def read_mpp(slide):
    """-> (mpp_x, source)。依次试 openslide.mpp-x、tiff.XResolution + ResolutionUnit；
    都没有 -> (None, "NA")。"""
    props = slide.properties
    v = props.get("openslide.mpp-x")
    if v:
        return float(v), "openslide.mpp-x"
    xres, unit = props.get("tiff.XResolution"), props.get("tiff.ResolutionUnit")
    if xres and float(xres) > 0:
        if unit == "centimeter":
            return 10000.0 / float(xres), "tiff.XResolution(cm)"
        if unit == "inch":
            return 25400.0 / float(xres), "tiff.XResolution(inch)"
    return None, "NA"


def offset_for(mpp_x):
    """-> 使 mpp_x × 2^offset 落在 TARGET_MPP_RANGE 的最小 offset；没有就 None。"""
    lo, hi = TARGET_MPP_RANGE
    for off in range(0, 4):
        if lo <= mpp_x * 2 ** off <= hi:
            return off
    return None


def geometry(slide):
    """DeepZoom 几何，用 env 的现成纯函数（tile 256、overlap 1、limit_bounds False，
    与 LazySlide 同参数）。"""
    dz = DeepZoomGenerator(osr=slide, tile_size=TILE_SIZE, overlap=1, limit_bounds=False)
    z_max = dz.level_count - 1
    return {"dz_levels": dz.level_count, "z_max": z_max,
            "z_init": init_level(dz, TILE_SIZE), "z_whole": whole_level(dz)}


def l_full(geo, offset):
    """start=whole 的 L_full = z_target − z_whole + 1，z_target = z_max − offset。"""
    return "" if offset is None else geo["z_max"] - offset - geo["z_whole"] + 1


def read_mask_coarsest(path):
    """-> (红通道 uint8 (H, W), 层数, 读法)。OpenSlide 开不了就用 tifffile。"""
    try:
        ms = openslide.OpenSlide(path)
        lvl = ms.level_count - 1
        rgba = np.asarray(ms.read_region((0, 0), lvl, ms.level_dimensions[lvl]))
        n = ms.level_count
        ms.close()
        return rgba[..., 0], n, "openslide"
    except openslide.OpenSlideError:
        import tifffile
        with tifffile.TiffFile(path) as tf:
            arr = tf.series[0].levels[-1].asarray()
            n = len(tf.series[0].levels)
        return (arr[..., 0] if arr.ndim == 3 else arr), n, "tifffile"


def slide_meta(row, root):
    """只读元数据的一行（--mpp_scan 与 --probe 共用）。"""
    path = os.path.join(root, "train_images", f"{row['image_id']}.tiff")
    slide = openslide.OpenSlide(path)
    mpp, src = read_mpp(slide)
    provider = row["data_provider"]
    if mpp is None:
        mpp, src = LITERATURE_MPP[provider], "literature(未从文件核实)"
    off = offset_for(mpp)
    geo = geometry(slide)
    out = {"image_id": row["image_id"], "data_provider": provider,
           "isup_grade": row["isup_grade"], "gleason_score": row.get("gleason_score", ""),
           "role": row["role"], "vendor": slide.properties.get("openslide.vendor", ""),
           "level_count": slide.level_count,
           "level_dimensions": " ".join(f"{w}x{h}" for w, h in slide.level_dimensions),
           "level_downsamples": " ".join(f"{d:.4g}" for d in slide.level_downsamples),
           "level0_w": slide.level_dimensions[0][0], "level0_h": slide.level_dimensions[0][1],
           "mpp_x": round(mpp, 6), "mpp_source": src,
           "target_offset": "" if off is None else off,
           "target_mpp": "" if off is None else round(mpp * 2 ** off, 4),
           "L_full_offset1": l_full(geo, 1), "L_full_offset_rule": l_full(geo, off)}
    out.update(geo)
    return out, slide


def probe_one(row, root):
    t0 = time.perf_counter()
    out = {c: "" for c in PROBE_COLUMNS}
    out.update({k: row.get(k, "") for k in ("image_id", "data_provider", "isup_grade",
                                             "gleason_score", "role")})
    try:
        meta, slide = slide_meta(row, root)
    except Exception as e:   # OpenSlide 开不了：任务书 §3 #2
        out["openslide_ok"] = f"0 ({type(e).__name__}: {e})"
        return out
    out.update({k: v for k, v in meta.items() if k in PROBE_COLUMNS})
    out["openslide_ok"] = 1
    slide.read_region((0, 0), slide.level_count - 1, slide.level_dimensions[-1])
    w, h = slide.level_dimensions[0]
    slide.read_region((w // 2, h // 2), 0, (256, 256))
    slide.close()
    mask_path = os.path.join(root, "train_label_masks", f"{row['image_id']}_mask.tiff")
    if not os.path.exists(mask_path):
        out["mask_ok"] = "0 (no file)"
    else:
        try:
            red, n, reader = read_mask_coarsest(mask_path)
            tissue = red > 0
            cancer = CANCER_RULE[row["data_provider"]](red)
            out.update({"mask_ok": 1, "mask_reader": reader, "mask_levels": n,
                        "mask_red_values": " ".join(str(v) for v in np.unique(red)),
                        "tissue_frac": round(float(tissue.mean()), 4),
                        "cancer_frac": (round(float(cancer.sum() / tissue.sum()), 4)
                                        if tissue.any() else "")})
        except Exception as e:
            out["mask_ok"] = f"0 ({type(e).__name__}: {e})"
    out["read_s"] = round(time.perf_counter() - t0, 3)
    return out


def scan_one(job):
    row, root = job
    meta, slide = slide_meta(row, root)
    slide.close()
    return {c: meta.get(c, "") for c in SCAN_COLUMNS}


# ---------------- 步骤 B：mask → 多边形 → ASAP XML ----------------

# 清理参数（任务书 36 步骤 B.2 / 06 §19.6 M2）。只在这里定义一次，逐张写进 csv 列
CLOSE_UM = 25.0          # 闭运算圆盘半径：合并相邻腺体
MIN_AREA_MM2 = 0.01      # 小于它的连通域去掉
MASK_LEVEL = 1           # mask 的第几层（下采样 4）
DP_TOL_PX = 2.0          # Douglas–Peucker 容差，mask 层像素
ANNOTATION_DIR = "annotations"

STATS_COLUMNS = ["image_id", "data_provider", "isup_grade", "gleason_score", "mpp_x",
                 "level0_w", "level0_h", "tissue_mm2", "cancer_mm2", "cancer_frac",
                 "n_components", "largest_mm2", "max_diameter_mm", "n_polygons",
                 "n_vertices", "close_um", "min_area_mm2", "mask_level", "mask_mpp",
                 "dp_tol_px", "raw_cancer_mm2", "n_components_raw", "status"]


def clean_cancer_mask(cancer, mask_mpp, close_um=CLOSE_UM, min_area_mm2=MIN_AREA_MM2):
    """二值癌区 (H, W) bool -> (清理后的 uint8 0/1, 清理前的连通域数)。
    闭运算（圆盘半径 close_um）→ 填洞（解析器不支持内环）→ 去掉 < min_area_mm2 的连通域。"""
    m = cancer.astype(np.uint8)
    n_raw = cv2.connectedComponents(m, connectivity=8)[0] - 1
    r = max(1, int(round(close_um / mask_mpp)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    # 先垫 r 圈 0：OpenCV 的闭运算在图像边缘按「边界外 = 最大值」处理，贴边的区域会被拉长
    m = cv2.copyMakeBorder(m, r, r, r, r, cv2.BORDER_CONSTANT, value=0)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel)[r:-r, r:-r]
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    m = np.zeros_like(m)
    cv2.drawContours(m, contours, -1, 1, thickness=cv2.FILLED)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    min_px = min_area_mm2 * 1e6 / mask_mpp ** 2
    keep = np.zeros(n, dtype=np.uint8)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_px
    return keep[lab], n_raw


def mask_to_polygons(cancer, mask_mpp, scale=(1.0, 1.0), close_um=CLOSE_UM,
                     min_area_mm2=MIN_AREA_MM2, dp_tol_px=DP_TOL_PX):
    """二值癌区 (H, W) -> (polygons, info)。

    polygons：每个连通域一个 (N, 2) float 数组，坐标 = mask 层像素 × scale（scale 取
    mask 层到 level-0 的倍率就是 level-0 坐标）。info：清理后的面积 / 连通域统计，
    面积单位是 mask 层像素。
    轮廓走的是边界像素的**中心**，比像素块小半个像素；简化后向外推 0.5 px（尖角
    mitre）补回来，再加 0.5 把像素中心坐标换成连续坐标。"""
    from shapely.geometry import Polygon

    clean, n_raw = clean_cancer_mask(cancer, mask_mpp, close_um, min_area_mm2)
    contours, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    polygons, diameters = [], []
    sx, sy = scale
    for c in contours:
        c = cv2.approxPolyDP(c, dp_tol_px, True)
        if len(c) < 3:
            continue
        (_, _), rad = cv2.minEnclosingCircle(c)
        geom = Polygon(c[:, 0, :].astype(float)).buffer(0)
        if geom.is_empty:
            continue
        geom = geom.buffer(0.5, join_style=2)
        for part in getattr(geom, "geoms", [geom]):
            xy = np.asarray(part.exterior.coords)[:-1] + 0.5
            if len(xy) < 3:
                continue
            polygons.append(xy * np.array([sx, sy]))
            diameters.append(2 * rad + 1)
    n, _, stats, _ = cv2.connectedComponentsWithStats(clean, connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    info = {"clean_px": int(clean.sum()), "raw_px": int(cancer.sum()),
            "n_components": int(n - 1), "n_components_raw": int(n_raw),
            "largest_px": int(areas.max()) if len(areas) else 0,
            "max_diameter_px": float(max(diameters)) if diameters else 0.0}
    return polygons, info


def write_asap_xml(path, polygons):
    """ASAP XML：每个多边形一个 <Annotation>，<Coordinate Order X Y>，level-0 像素。
    `parse_xml` 靠 Order == 0 分段，所以每个多边形的 Order 从 0 起。"""
    lines = ['<?xml version="1.0"?>', "<ASAP_Annotations>", "\t<Annotations>"]
    for i, poly in enumerate(polygons):
        lines.append(f'\t\t<Annotation Name="_{i}" Type="Polygon" PartOfGroup="_0" '
                     f'Color="#F4FA58">')
        lines.append("\t\t\t<Coordinates>")
        lines += [f'\t\t\t\t<Coordinate Order="{j}" X="{x:.1f}" Y="{y:.1f}" />'
                  for j, (x, y) in enumerate(poly)]
        lines += ["\t\t\t</Coordinates>", "\t\t</Annotation>"]
    lines += ["\t</Annotations>", "\t<AnnotationGroups>",
              '\t\t<Group Name="_0" PartOfGroup="None" Color="#00ff00">',
              "\t\t\t<Attributes />", "\t\t</Group>", "\t</AnnotationGroups>",
              "</ASAP_Annotations>", ""]
    tmp = path + ".partial"
    with open(tmp, "w") as f:
        f.write("\n".join(lines))
    os.replace(tmp, path)


def read_mask_level(path, level):
    """-> (红通道 uint8 (H, W), 该层到 mask level-0 的倍率 (sx, sy), mask level-0 (w, h))。"""
    try:
        ms = openslide.OpenSlide(path)
        level = min(level, ms.level_count - 1)
        w, h = ms.level_dimensions[level]
        red = np.asarray(ms.read_region((0, 0), level, (w, h)))[..., 0].copy()
        w0, h0 = ms.level_dimensions[0]
        ms.close()
    except openslide.OpenSlideError:
        import tifffile
        with tifffile.TiffFile(path) as tf:
            levels = tf.series[0].levels
            level = min(level, len(levels) - 1)
            arr = levels[level].asarray()
            h0, w0 = levels[0].shape[:2]
        red = np.ascontiguousarray(arr[..., 0] if arr.ndim == 3 else arr)
        h, w = red.shape
    return red, (w0 / w, h0 / h), (w0, h0)


def convert_one(job):
    row, root, out_dir = job
    iid, provider = row["image_id"], row["data_provider"]
    out = {c: "" for c in STATS_COLUMNS}
    out.update({"image_id": iid, "data_provider": provider, "isup_grade": row["isup_grade"],
                "gleason_score": row.get("gleason_score", ""), "close_um": CLOSE_UM,
                "min_area_mm2": MIN_AREA_MM2, "mask_level": MASK_LEVEL,
                "dp_tol_px": DP_TOL_PX, "n_polygons": 0})
    try:
        slide = openslide.OpenSlide(os.path.join(root, "train_images", f"{iid}.tiff"))
        mpp, _ = read_mpp(slide)
        w0, h0 = slide.level_dimensions[0]
        slide.close()
        out.update({"mpp_x": round(mpp, 6), "level0_w": w0, "level0_h": h0})
        mask_path = os.path.join(root, "train_label_masks", f"{iid}_mask.tiff")
        if not os.path.exists(mask_path):
            out["status"] = "no_mask"
            return out
        red, (sx, sy), (mw0, mh0) = read_mask_level(mask_path, MASK_LEVEL)
        # mask 与图像的 level-0 尺寸应相同；不同就按图像尺寸换算（并在 status 里记下）
        note = "" if (mw0, mh0) == (w0, h0) else f"mask_size_{mw0}x{mh0}"
        sx, sy = sx * w0 / mw0, sy * h0 / mh0
        mask_mpp = mpp * (sx + sy) / 2
        px_mm2 = mask_mpp ** 2 / 1e6
        tissue = red > 0
        cancer = CANCER_RULE[provider](red)
        out.update({"mask_mpp": round(mask_mpp, 4),
                    "tissue_mm2": round(float(tissue.sum()) * px_mm2, 4)})
        if not tissue.any():
            out["status"] = "mask_empty"
            return out
        polygons, info = mask_to_polygons(cancer, mask_mpp, (sx, sy))
        out.update({"cancer_mm2": round(info["clean_px"] * px_mm2, 4),
                    "raw_cancer_mm2": round(info["raw_px"] * px_mm2, 4),
                    "cancer_frac": round(info["clean_px"] / float(tissue.sum()), 5),
                    "n_components": info["n_components"],
                    "n_components_raw": info["n_components_raw"],
                    "largest_mm2": round(info["largest_px"] * px_mm2, 4),
                    "max_diameter_mm": round(info["max_diameter_px"] * mask_mpp / 1000, 3),
                    "n_polygons": len(polygons),
                    "n_vertices": sum(len(p) for p in polygons)})
        if not polygons:
            out["status"] = "no_cancer_in_mask" if info["raw_px"] == 0 else "no_cancer_after_clean"
            return out
        write_asap_xml(os.path.join(out_dir, f"{iid}.xml"), polygons)
        out["status"] = "ok" + (f";{note}" if note else "")
    except Exception as e:
        out["status"] = f"error: {type(e).__name__}: {e}"
    return out


def convert_all(args):
    import multiprocessing as mp
    pool = list(csv.DictReader(open(os.path.join(args.root, "pool.csv"))))
    status = {r["image_id"]: r["status"]
              for r in csv.DictReader(open(os.path.join(args.root, "manifest.csv")))}
    out_dir = os.path.join(args.root, ANNOTATION_DIR)
    os.makedirs(out_dir, exist_ok=True)
    jobs = [(r, args.root, out_dir) for r in pool
            if status.get(r["image_id"]) in ("ok", "no_mask")]
    with mp.get_context("fork").Pool(args.workers) as pp:
        rows = pp.map(convert_one, jobs, chunksize=4)
    write_csv(args.out, STATS_COLUMNS, rows)
    from collections import Counter
    print(dict(Counter(r["status"].split(":")[0] for r in rows)))


def make_figures(args):
    """`cancer_frac` 直方图 + 两张「mask 叠多边形」缩略图（最粗层，带许可字样）。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from histogym.utils.coordination import parse_xml

    rows = [r for r in csv.DictReader(open(args.stats))
            if r["data_provider"] == "radboud" and r["status"].startswith("ok")]
    frac = np.array([float(r["cancer_frac"]) for r in rows])
    os.makedirs(args.figures, exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2), dpi=110)
    ax[0].hist(frac, bins=np.linspace(0, 1, 41), color="#4c72b0")
    ax[0].set_xlabel("cancer_frac (cleaned cancer area / tissue area)")
    ax[0].set_ylabel("slides")
    ax[1].hist(np.log10(np.clip(frac, 1e-4, 1)), bins=40, color="#4c72b0")
    for cut in (0.01, 0.05):
        ax[1].axvline(np.log10(cut), color="k", ls="--", lw=0.8)
    ax[1].set_xlabel("log10 cancer_frac (dashed: 1% / 5%)")
    fig.suptitle(f"PANDA Radboud pool, n = {len(frac)} slides with >= 1 polygon", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(args.figures, "cancer-frac-hist.png"))
    plt.close(fig)

    order = sorted(rows, key=lambda r: float(r["cancer_frac"]))
    picks = [order[len(order) // 4], order[3 * len(order) // 4]]
    for k, r in enumerate(picks):
        iid = r["image_id"]
        slide = openslide.OpenSlide(os.path.join(args.root, "train_images", f"{iid}.tiff"))
        lvl = slide.level_count - 1
        ds = slide.level_downsamples[lvl]
        img = np.asarray(slide.read_region((0, 0), lvl, slide.level_dimensions[lvl]).convert("RGB"))
        slide.close()
        red, _, _ = read_mask_level(
            os.path.join(args.root, "train_label_masks", f"{iid}_mask.tiff"), lvl)
        h, w = img.shape[:2]
        fig, ax = plt.subplots(figsize=(max(5.2, 6 * min(1.6, w / h)), 6), dpi=100)
        ax.imshow(img)
        ax.imshow(np.ma.masked_where(red < 3, red), cmap="autumn", alpha=0.45, vmin=3, vmax=5)
        for seg in parse_xml(os.path.join(args.root, ANNOTATION_DIR, f"{iid}.xml")):
            xy = np.asarray(seg + seg[:1]) / ds
            ax.plot(xy[:, 0], xy[:, 1], color="#1f3fff", lw=1.0)
        ax.set_axis_off()
        ax.set_title(f"{iid[:8]}  ISUP {r['isup_grade']}  cancer_frac {float(r['cancer_frac']):.3f}\n"
                     f"mask (G3-G5, orange) + polygons (blue) | PANDA, CC BY-SA-NC 4.0",
                     fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(args.figures, f"mask-overlay-{k + 1}.png"))
        plt.close(fig)
    print(f"wrote figures to {args.figures}")


def write_csv(path, columns, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {path}")


def main():
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--probe", action="store_true", help="5 张 Radboud + 5 张 Karolinska")
    g.add_argument("--mpp_scan", action="store_true", help="池里全部 ok 片的元数据")
    g.add_argument("--all", action="store_true",
                   help="步骤 B：全部 ok 片的 mask → 多边形 → ASAP XML + 面积统计")
    g.add_argument("--figures", default=None, help="画直方图与叠图示例到这个目录")
    p.add_argument("--stats", default="splits/panda-mask-stats.csv")
    p.add_argument("--root", default=PANDA_ROOT)
    p.add_argument("--n_each", type=int, default=5)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", default=None)
    args = p.parse_args()
    if args.figures:
        return make_figures(args)
    if args.all:
        args.out = args.out or args.stats
        return convert_all(args)
    if not args.out:
        p.error("--probe / --mpp_scan 需要 --out")

    pool = list(csv.DictReader(open(os.path.join(args.root, "pool.csv"))))
    status = {r["image_id"]: r["status"]
              for r in csv.DictReader(open(os.path.join(args.root, "manifest.csv")))}

    if args.probe:
        # 「池里前 5 张」按 pool.csv 的顺序取，不挑 status（没 mask 的也是探针要看的事实）
        rows = ([r for r in pool if r["role"] == "pool"][:args.n_each]
                + [r for r in pool if r["role"] == "probe"][:args.n_each])
        out = [probe_one(r, args.root) for r in rows]
        write_csv(args.out, PROBE_COLUMNS, out)
        for r in out:
            print(r["data_provider"], r["image_id"][:8], "mpp", r["mpp_x"], "offset",
                  r["target_offset"], "L_full(offset1 / rule)", r["L_full_offset1"],
                  r["L_full_offset_rule"], "mask", r["mask_red_values"])
        return

    import multiprocessing as mp
    jobs = [(r, args.root) for r in pool if status.get(r["image_id"]) in ("ok", "no_mask")]
    with mp.get_context("fork").Pool(args.workers) as pp:
        out = pp.map(scan_one, jobs, chunksize=16)
    write_csv(args.out, SCAN_COLUMNS, out)


if __name__ == "__main__":
    main()
