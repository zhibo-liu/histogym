"""把特征缓存的 h5 逐层另存成 .npy（任务书 34-B；06 §17.3 I4）。

    python scripts/convert_cache_npy.py --encoder virchow2 \\
        --split_csv splits/c16.csv splits/c17-eval.csv

对 `<feature_root>/<encoder>-t<tile>-o<offset>/<slide>.h5` 的每层 `L<z>` 写
    <cache_dir>/npy/<slide>/L<z>.npy         （原 dtype、原值、C 序）
    <cache_dir>/npy/<slide>/L<z>_index.npy
写完逐层 `np.array_equal` 核对（重新 mmap 读回与 h5 比）。h5 不动。已存在且核对通过的层跳过。
`FeatureStore(mode="mmap")` 读这些文件：多进程共享同一份文件页，不再每进程整份入内存。
"""
import argparse
import os
import sys
import time

import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from histogym.data.feature_store import cache_dir_name, npy_dir  # noqa: E402


def convert_slide(cache_dir, slide):
    """-> (层数, 写出的字节数)；h5 不存在抛 FileNotFoundError。"""
    src = os.path.join(cache_dir, f"{slide}.h5")
    if not os.path.exists(src):
        raise FileNotFoundError(src)
    out_dir = os.path.join(npy_dir(cache_dir), slide)
    os.makedirs(out_dir, exist_ok=True)
    n_levels, n_bytes = 0, 0
    with h5py.File(src, "r") as f:
        names = sorted(k for k in f.keys() if not k.endswith("_index"))
        for name in names:
            feats = f[name][()]
            targets = [(name, feats)]
            if f"{name}_index" in f:
                targets.append((f"{name}_index", f[f"{name}_index"][()]))
            for key, arr in targets:
                path = os.path.join(out_dir, key + ".npy")
                if not os.path.exists(path):
                    tmp = path + ".partial.npy"
                    np.save(tmp, np.ascontiguousarray(arr))
                    os.replace(tmp, path)
                back = np.load(path, mmap_mode="r")
                if back.dtype != arr.dtype or not np.array_equal(back, arr):
                    raise SystemExit(f"核对失败：{path} 与 {src}:{key} 不相等")
                n_bytes += os.path.getsize(path)
            n_levels += 1
    return n_levels, n_bytes


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--encoder", required=True)
    p.add_argument("--split_csv", nargs="+", required=True)
    p.add_argument("--feature_root", default="~/data/features/historl")
    p.add_argument("--tile_size", type=int, default=256)
    p.add_argument("--target_offset", type=int, default=1)
    args = p.parse_args()

    cache_dir = os.path.join(os.path.expanduser(args.feature_root),
                             cache_dir_name(args.encoder, args.tile_size, args.target_offset))
    slides = []
    for path in args.split_csv:
        for s in pd.read_csv(path)["slide"]:
            if s not in slides:
                slides.append(s)
    t0 = time.perf_counter()
    total_levels = total_bytes = 0
    for i, s in enumerate(slides):
        n, b = convert_slide(cache_dir, s)
        total_levels += n
        total_bytes += b
        if (i + 1) % 20 == 0 or i + 1 == len(slides):
            print(f"[convert] {i + 1}/{len(slides)} slides, {total_bytes / 2**30:.2f} GiB, "
                  f"{time.perf_counter() - t0:.0f}s", flush=True)
    print(f"[convert] done: {len(slides)} slides, {total_levels} levels, "
          f"{total_bytes / 2**30:.2f} GiB -> {npy_dir(cache_dir)}, "
          f"{time.perf_counter() - t0:.0f}s，逐层 array_equal 全部通过", flush=True)


if __name__ == "__main__":
    main()
