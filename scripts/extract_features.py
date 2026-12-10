"""
预提冻结编码器的 tile 特征（docs/04-env-diagnosis.md §8.2–§8.3，任务书 18 步骤 1）。

用法（v0.2.7，任务书 21-E）:
    CUDA_VISIBLE_DEVICES=1 python scripts/extract_features.py \\
        --split_csv splits/mini32.csv --tile_size 256 --target_offset 1 \\
        --encoder resnet50 --out ~/data/features/historl

对名单里每张 slide、每个 z ∈ [z_init, z_target]（z_target = z_max − target_offset，
06 §1；窗口的层都在这个范围里），整数 tile 网格 (n_x, n_y) = dz.level_tiles[z]：
  tile = dz.get_tile(z, (x, y)).convert("RGB").resize((S, S))   # S = 编码器输入尺寸
  HSV 饱和度均值（0–1）< 0.05 → 背景，特征全 0，不过编码器
  其余批量过编码器（ImageNet 归一化）。**v0.2.6 起输入尺寸由编码器定**（ENCODER_INPUT，
  ResNet-50 用 224），tile_size 只决定网格；v0.2.5 的缓存是按 tile_size=128 提的。
DeepZoomGenerator 参数与 HistoEnv 相同（overlap=1, limit_bounds=False），z_init / z_whole 用
histogym.envs.histo_env 的 init_level / whole_level（与 env 同一段逻辑）。

v0.3.0（任务书 26 §5.2，06 §15.2 E6 / §15.4 G2）：
  - 层范围默认 `z_whole .. z_target`（`--z_from whole`；z_whole = 整张切片装进一块 tile
    的最深层 ≤ z_init − 1，start=whole 的根层；`--z_from init` 退回 z_init .. z_target）
  - **落在标注多边形内的 tile 强制存特征**：tile box 与该层肿瘤并集相交
    （`union.intersects(box)`，同 `check_overlap(..., union=...)` 的 if_overlap 口径）就
    不看饱和度；其余仍按饱和度 < 0.05 判背景。h5 attrs 加 `forced_tiles`（被强制保留、
    按饱和度本会当背景的 tile 数）、`z_first`、`z_whole`；每层 dataset attrs 加 `n_forced`。

v0.3.1（任务书 27-A）：`--encoder` 走注册表 `histogym/data/encoders.py`（七个：resnet50、
gigapath-flash、virchow2、uni2-h、h-optimus-0、phikon-v2、midnight）；输入边长、归一化、
fp16 与否都由注册表定。resnet50 仍是 fp32、ImageNet 归一化，输出与 v0.3.0 逐位相同。
全程离线（HF_HUB_OFFLINE=1）。

输出 <out>/<encoder>-t<tile_size>-o<target_offset>/<slide>.h5（06 §7，**只存前景**）：
    L<z>        : float16 (n_fg, D)    前景 tile 的特征
    L<z>_index  : int32   (n_y, n_x)   每格在 L<z> 里的行号，背景 = −1（查表返回全 0）
    dataset attrs: n_bg, n_total, seconds
    attrs : encoder, tile_size, z_init, z_last, created, n_bg, n_total, feature_dim,
            bg_sat_thresh, input_size, target_offset
"""

import argparse
import os
import shutil
import sys
import time

import h5py
import numpy as np
import openslide
import shapely
import torch
import yaml
from openslide.deepzoom import DeepZoomGenerator
from shapely.ops import unary_union
from torch.utils.data import DataLoader, Dataset

from histogym.data.encoders import ENCODER_INPUT, ENCODERS as ENCODER_REGISTRY, load_encoder
from histogym.data.feature_store import cache_dir_name
from histogym.data.slide_dataset import SlideDataset, read_split_csv
from histogym.envs.histo_env import init_level, whole_level
from histogym.utils import coordination as Coor

BG_SAT_THRESH = 0.05          # 04 §8.3 / 任务书 18 §1
MIN_FREE_GB = 5.0             # 04 §8.3：剩余 < 5 GB 就停
# v0.3.1（任务书 27-A）：编码器、输入边长、归一化都由注册表定（histogym/data/encoders.py）
ENCODERS = tuple(ENCODER_REGISTRY)


def is_background(rgb):
    """rgb: uint8 (H, W, 3)。HSV 饱和度 = (max − min) / max（max = 0 时为 0），0–1 尺度。"""
    a = rgb.astype(np.float32)
    mx = a.max(axis=2)
    mn = a.min(axis=2)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0.0)
    return float(sat.mean()) < BG_SAT_THRESH


class LevelTiles(Dataset):
    """一张 slide 一层的全部整数 tile；每个 worker 自己开 OpenSlide。
    tile_size 决定网格，input_size 决定喂给编码器的边长（v0.2.6 解耦）。"""

    def __init__(self, img_path, tile_size, z, input_size=None):
        self.img_path, self.T, self.z = img_path, tile_size, z
        self.S = tile_size if input_size is None else int(input_size)
        self._dz = None
        dz = DeepZoomGenerator(openslide.OpenSlide(img_path), tile_size=tile_size,
                               overlap=1, limit_bounds=False)
        self.n_x, self.n_y = dz.level_tiles[z]

    def __len__(self):
        return self.n_x * self.n_y

    def __getitem__(self, i):
        if self._dz is None:
            self._dz = DeepZoomGenerator(openslide.OpenSlide(self.img_path),
                                         tile_size=self.T, overlap=1, limit_bounds=False)
        y, x = divmod(i, self.n_x)
        tile = self._dz.get_tile(self.z, (x, y)).convert("RGB").resize((self.S, self.S))
        rgb = np.asarray(tile, dtype=np.uint8)
        return i, torch.from_numpy(rgb.copy()), is_background(rgb)


def z_init_of(dz, tile_size):
    return init_level(dz, tile_size)


def z_whole_of(dz):
    return whole_level(dz)


def tumor_unions(dz, xml_path):
    """每层肿瘤并集，与 HistoEnv._build_bundle 同一段（parse_xml → get_dz_coor_all →
    get_segment_all → unary_union）。"""
    coor_dz_all = Coor.get_dz_coor_all(dz, Coor.parse_xml(xml_path))
    return {z: unary_union(segs) for z, segs in enumerate(Coor.get_segment_all(coor_dz_all))}


def forced_mask(union, n_x, n_y, T):
    """-> bool (n_y * n_x,)，行优先（i = y · n_x + x，同 LevelTiles）：tile (x, y) 的 box
    [xT, (x+1)T] × [yT, (y+1)T] 与肿瘤并集相交（含只碰边界，同 check_overlap 口径）。"""
    out = np.zeros((n_y, n_x), dtype=bool)
    if union is None or union.is_empty:
        return out.ravel()
    minx, miny, maxx, maxy = union.bounds
    x0, y0 = max(0, int(minx // T) - 1), max(0, int(miny // T) - 1)
    x1, y1 = min(n_x - 1, int(maxx // T) + 1), min(n_y - 1, int(maxy // T) + 1)
    if x1 < x0 or y1 < y0:
        return out.ravel()
    xs, ys = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1), indexing="xy")
    boxes = shapely.box(xs.ravel() * T, ys.ravel() * T, xs.ravel() * T + T, ys.ravel() * T + T)
    shapely.prepare(union)
    hit = shapely.intersects(union, boxes).reshape(xs.shape)
    out[y0:y1 + 1, x0:x1 + 1] = hit
    return out.ravel()


def extract_slide(name, img_path, out_path, enc, args, xml_path=None):
    T = args.tile_size
    dz = DeepZoomGenerator(openslide.OpenSlide(img_path), tile_size=T,
                           overlap=1, limit_bounds=False)
    z_init = z_init_of(dz, T)
    z_whole = z_whole_of(dz)
    z_max = len(dz.level_tiles) - 1
    # 06 §1 / 06 §7：缓存覆盖 z_first..z_target，z_target = z_max − target_offset
    z_last = z_max - args.target_offset
    # v0.3.2（任务书 29 §5 F3）：--z_from target 只提 z_target 一层（ABMIL 的阴性切片）
    z_first = {"whole": z_whole, "init": z_init, "target": z_last}[args.z_from]
    unions = tumor_unions(dz, xml_path) if (xml_path and args.force_tumor) else {}
    if z_last < z_init:
        raise ValueError(f"{name}: z_init {z_init} > z_last {z_last} "
                         f"(z_max {z_max}, target_offset {args.target_offset})")
    dim = enc.dim

    tmp_path = out_path + ".partial"
    t_slide = time.perf_counter()
    tot_bg = tot_n = tot_forced = 0
    rows = []
    with h5py.File(tmp_path, "w") as f:
        for z in range(z_first, z_last + 1):
            t0 = time.perf_counter()
            ds = LevelTiles(img_path, T, z, args.input_size)
            forced = torch.from_numpy(forced_mask(unions.get(z), ds.n_x, ds.n_y, T))
            n_forced = 0
            index = np.full(ds.n_y * ds.n_x, -1, dtype=np.int32)
            chunks = []
            n_fg = 0
            loader = DataLoader(ds, batch_size=args.batch_size, num_workers=args.workers,
                                shuffle=False)
            n_bg = 0
            for idx, rgb, bg in loader:
                bg = bg.bool()
                f_idx = forced[idx]
                n_forced += int((bg & f_idx).sum())   # 按饱和度本是背景、因在标注内被保留
                bg = bg & ~f_idx
                n_bg += int(bg.sum())
                keep = ~bg
                if keep.any():
                    out = enc.encode(rgb[keep]).cpu().numpy()
                    chunks.append(out.astype(np.float16))
                    kept = idx[keep].numpy()
                    index[kept] = np.arange(n_fg, n_fg + len(kept), dtype=np.int32)
                    n_fg += len(kept)
            feats = (np.concatenate(chunks) if chunks
                     else np.zeros((0, dim), dtype=np.float16))
            dset = f.create_dataset(f"L{z}", data=feats)
            f.create_dataset(f"L{z}_index", data=index.reshape(ds.n_y, ds.n_x))
            dt = time.perf_counter() - t0
            dset.attrs.update({"n_bg": n_bg, "n_total": len(ds), "seconds": dt,
                               "n_forced": n_forced})
            tot_bg += n_bg
            tot_n += len(ds)
            tot_forced += n_forced
            rows.append((z, ds.n_x, ds.n_y, len(ds), n_bg, dt, n_forced))
            print(f"  {name} L{z} ({ds.n_x}x{ds.n_y}) tiles {len(ds)} bg {n_bg} "
                  f"({n_bg / len(ds):.1%}) forced {n_forced} {dt:.1f}s", flush=True)
        f.attrs.update({
            "encoder": args.encoder, "tile_size": T, "z_init": z_init, "z_last": z_last,
            "created": time.strftime("%Y-%m-%d %H:%M:%S"), "n_bg": tot_bg, "n_total": tot_n,
            "feature_dim": dim, "bg_sat_thresh": BG_SAT_THRESH,
            "input_size": args.input_size, "target_offset": args.target_offset,
            "z_first": z_first, "z_whole": z_whole, "forced_tiles": tot_forced,
            "force_tumor": int(bool(unions)),
        })
    os.replace(tmp_path, out_path)
    dt = time.perf_counter() - t_slide
    size_mb = os.path.getsize(out_path) / 2 ** 20
    print(f"[extract] {name} z {z_first}..{z_last} (z_init {z_init}) tiles {tot_n} bg {tot_bg} "
          f"({tot_bg / tot_n:.1%}) forced {tot_forced} {dt:.1f}s {size_mb:.1f} MB", flush=True)
    return {"slide": name, "z_init": z_init, "z_first": z_first, "z_last": z_last,
            "n_total": tot_n, "n_bg": tot_bg, "n_forced": tot_forced, "seconds": dt,
            "size_mb": size_mb, "levels": rows}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=None, help="旧方式：从 config 读 data_root/train/val")
    p.add_argument("--split_csv", default=None, help="splits/<set>.csv（v0.2.7）")
    p.add_argument("--data_root", default=None,
                   help="软链接目录；默认由 split_csv 的名字推 data/camelyon16-<set>")
    p.add_argument("--tile_size", type=int, default=None,
                   help="tile 网格边长；不给就用 config 的 tile_size")
    p.add_argument("--encoder", default="resnet50", choices=ENCODERS)
    p.add_argument("--target_offset", type=int, default=0,
                   help="目标层相对 z_max 往上几层（06 §1）；只提到 z_max − target_offset")
    p.add_argument("--input_size", type=int, default=None,
                   help="喂给编码器的边长，默认按注册表查（encoders.ENCODER_INPUT；全部 224）")
    p.add_argument("--out", "--feature_root", dest="out", default="~/data/features/historl",
                   help="特征缓存根目录（--feature_root 是同义名，任务书 36-E）")
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--slides", nargs="*", default=None, help="只提这几张（默认 train + val）")
    p.add_argument("--overwrite", action="store_true",
                   help="已有 h5 也重提（v0.3.0 的 c16 / c17-eval 整套重提用它，任务书 26 §5.2）")
    p.add_argument("--z_from", choices=["whole", "init", "target"], default="whole",
                   help="缓存的最浅层：whole = z_whole（v0.3.0 默认），init = z_init（v0.2.x），"
                        "target = 只提 z_target 一层（v0.3.2，ABMIL 阴性切片）")
    p.add_argument("--no_xml", action="store_true",
                   help="名单里的切片没有标注（阴性切片，v0.3.2）：只要 <root>/<slide>.tif，"
                        "不做标注内强制保留")
    p.add_argument("--no_force_tumor", dest="force_tumor", action="store_false",
                   help="关掉「标注内 tile 强制存」（v0.2.x 行为）")
    p.add_argument("--summary_csv", default=None, help="每张每层的统计写到这个 csv")
    args = p.parse_args()

    if args.split_csv:
        rows = read_split_csv(args.split_csv)
        names = args.slides or [r["slide"] for r in rows]
        root = args.data_root or os.path.join(
            "data", "camelyon16-" + os.path.splitext(os.path.basename(args.split_csv))[0])
    else:
        with open(args.config) as fh:
            cfg = yaml.safe_load(fh)
        args.tile_size = args.tile_size or cfg["tile_size"]
        names = args.slides or (list(cfg["train"]) + list(cfg.get("val", [])))
        root = args.data_root or cfg["data_root"]
    if args.tile_size is None:
        p.error("--tile_size 或 --config 至少给一个")
    if args.input_size is None:
        args.input_size = ENCODER_INPUT[args.encoder]
    if args.no_xml:
        ds = [(os.path.join(root, f"{n}.tif"), None) for n in names]
        missing = [p for p, _ in ds if not os.path.exists(p)]
        if missing:
            sys.exit(f"missing tif: {missing[:3]} ...")
    else:
        ds = SlideDataset(root, names)

    out_dir = os.path.join(os.path.expanduser(args.out),
                           cache_dir_name(args.encoder, args.tile_size, args.target_offset))
    os.makedirs(out_dir, exist_ok=True)
    free_gb = shutil.disk_usage(out_dir).free / 2 ** 30
    print(f"[extract] out {out_dir}, free {free_gb:.1f} GB")
    if free_gb < MIN_FREE_GB:
        sys.exit(f"free space {free_gb:.1f} GB < {MIN_FREE_GB} GB, stop (04 §8.3)")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_load = time.perf_counter()
    enc = load_encoder(args.encoder, device)
    dim = enc.dim
    print(f"[extract] encoder {args.encoder} dim {dim} fp16 {enc.fp16} device {device} "
          f"load {time.perf_counter() - t_load:.1f}s "
          f"tile_size {args.tile_size} input_size {args.input_size} "
          f"target_offset {args.target_offset}")

    results = []
    t_all = time.perf_counter()
    for name, (img_path, xml_path) in zip(names, ds):
        out_path = os.path.join(out_dir, f"{name}.h5")
        if os.path.exists(out_path) and not args.overwrite:
            print(f"[extract] {name}: exists, skip")
            continue
        results.append(extract_slide(name, img_path, out_path, enc, args,
                                     xml_path=xml_path))
        if args.summary_csv:
            write_summary(args.summary_csv, results)
    print(f"[extract] all done {time.perf_counter() - t_all:.1f}s")
    if args.summary_csv and results:
        write_summary(args.summary_csv, results)


def write_summary(path, results):
    """每张每层一行；每提完一张就重写一次（跑到一半也能看进度）。"""
    import csv
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["slide", "z", "n_x", "n_y", "n_total", "n_bg", "bg_frac", "n_forced",
                    "seconds", "slide_seconds", "slide_size_mb"])
        for r in results:
            for z, nx, ny, n, nb, dt, nf in r["levels"]:
                w.writerow([r["slide"], z, nx, ny, n, nb, f"{nb / n:.4f}", nf, f"{dt:.2f}",
                            f"{r['seconds']:.2f}", f"{r['size_mb']:.2f}"])


if __name__ == "__main__":
    main()
