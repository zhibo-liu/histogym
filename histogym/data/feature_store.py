"""
FeatureStore: 预提 tile 特征的查表（docs/04-env-diagnosis.md §8.3；06 §7）。

缓存由 scripts/extract_features.py 生成，目录名带 tile / offset 后缀（v0.2.7）：
    <root>/<encoder>-t<tile_size>-o<target_offset>/<slide>.h5
        L<z>          : float16 (n_fg, D)    —— **只存前景 tile** 的特征
        L<z>_index    : int32   (n_y, n_x)   —— 每格在 L<z> 里的行号，背景 = −1
        attrs         : encoder, tile_size, target_offset, input_size, z_init, z_last,
                        bg_sat_thresh, feature_dim, ...
    不传 tile_size / target_offset 时目录退回 v0.2.5 的 `<root>/<encoder>/`，
    数据集布局也兼容 v0.2.5 的稠密 (n_y, n_x, D)。

背景 tile 不进 h5，查到返回全 0（06 §7）。小数坐标（zoom 后的 x = 4.5 这类）用 floor
落到整数网格：(4.5, 6.5) → (4, 6)，越界 clip 到网格。这是有意的近似（04 §8.3）。

每张 slide 的 h5 第一次被查时懒打开；每层第一次被查时整层读进内存（稀疏后每层只有
前景那些行），之后查表是纯 numpy 索引，不再碰 h5。

v0.3.8（任务书 34-B，06 §17.3 I4）：`mode="mmap"` 时每层特征从
`<cache_dir>/npy/<slide>/L<z>.npy` 内存映射（`scripts/convert_cache_npy.py` 生成），
多进程共享同一份文件页；index 仍整份读进内存（小）。默认 `mode="ram"` = 上面的旧行为。
"""

import math
import os

import h5py
import numpy as np


def cache_dir_name(encoder, tile_size=None, target_offset=None):
    """`resnet50-t256-o1`；tile_size / target_offset 不给时退回 v0.2.5 的 `resnet50`。"""
    if tile_size is None or target_offset is None:
        return encoder
    return f"{encoder}-t{int(tile_size)}-o{int(target_offset)}"


def npy_dir(cache_dir):
    """mmap 模式的 .npy 副本目录（scripts/convert_cache_npy.py 写、FeatureStore 读）。"""
    return os.path.join(cache_dir, "npy")


NOFILE_WANT = 65536


def raise_nofile_limit(want=NOFILE_WANT):
    """mmap 模式每层一个 np.memmap，Python 的 mmap 对象各占一个文件描述符（dup 出来、活到
    映射释放）：c16 一个训练进程要开 (98 + 47) 张 × ~10 层 ≈ 1,500 个，超过常见的软上限 1024
    （tmux 里就是 1024）→ `OSError: [Errno 24] Too many open files`。这里把本进程的软上限抬到
    min(want, 硬上限)；抬不动（硬上限太低）就原样返回，真不够时由 np.load 报错。
    -> 抬完之后的软上限。"""
    import resource
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    target = want if hard == resource.RLIM_INFINITY else min(want, hard)
    if soft != resource.RLIM_INFINITY and soft < target:
        resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
        soft = target
    return soft


class FeatureStore:
    MODES = ("ram", "mmap")

    def __init__(self, root, encoder="resnet50", tile_size=None, target_offset=None,
                 mode="ram"):
        if mode not in self.MODES:
            raise ValueError(f"mode must be one of {self.MODES}, got {mode!r}")
        self.mode = mode
        if mode == "mmap":
            raise_nofile_limit()
        self.root = os.path.expanduser(root)
        self.encoder = encoder
        self.dir = os.path.join(self.root, cache_dir_name(encoder, tile_size, target_offset))
        self._files = {}    # slide -> h5py.File
        self._levels = {}   # (slide, z) -> (feats, index) 或 稠密 ndarray
        self.dim = None

    def path(self, slide_name):
        return os.path.join(self.dir, f"{slide_name}.h5")

    def _file(self, slide_name):
        f = self._files.get(slide_name)
        if f is None:
            p = self.path(slide_name)
            if not os.path.exists(p):
                raise FileNotFoundError(
                    f"feature cache missing: {p} (run scripts/extract_features.py)")
            f = h5py.File(p, "r")
            if f.attrs.get("encoder", self.encoder) != self.encoder:
                raise ValueError(f"{p}: encoder {f.attrs['encoder']!r} != {self.encoder!r}")
            self._files[slide_name] = f
            if self.dim is None:
                self.dim = int(f.attrs["feature_dim"])
        return f

    def attrs(self, slide_name):
        return dict(self._file(slide_name).attrs)

    def has_level(self, slide_name, z):
        return f"L{int(z)}" in self._file(slide_name)

    def _level(self, slide_name, z):
        """-> (feats, index)：稀疏布局 index 是 (n_y, n_x) 行号表；
        v0.2.5 的稠密布局返回 (arr, None)。"""
        key = (slide_name, int(z))
        got = self._levels.get(key)
        if got is None:
            f = self._file(slide_name)
            name = f"L{int(z)}"
            if name not in f:
                raise KeyError(f"{self.path(slide_name)} has no level {name} "
                               f"(cached: {sorted(f.keys())})")
            if self.mode == "mmap" and f"{name}_index" in f:
                got = self._level_mmap(slide_name, name)
            else:
                feats = f[name][()]
                idx = f[f"{name}_index"][()] if f"{name}_index" in f else None
                got = (feats, idx)
            self._levels[key] = got
        return got

    def _level_mmap(self, slide_name, name):
        """mmap 模式：feats 是只读 np.memmap（不进本进程的私有内存），index 整份读。"""
        d = os.path.join(npy_dir(self.dir), slide_name)
        fp, ip = os.path.join(d, name + ".npy"), os.path.join(d, name + "_index.npy")
        if not (os.path.exists(fp) and os.path.exists(ip)):
            raise FileNotFoundError(
                f"feature_store_mode=mmap 需要 {fp} 与 {ip}；先跑 "
                f"scripts/convert_cache_npy.py --encoder {self.encoder} --split_csv <划分 csv>"
                f"（任务书 34 步骤 1.1）")
        return np.load(fp, mmap_mode="r"), np.load(ip)

    def level_arrays(self, slide_name, z):
        """-> (feats (n_fg, D) float16, index (n_y, n_x) int32)：整层原样返回（稀疏布局），
        探针（scripts/probe_features.py，任务书 25-A）按层批量取前景特征用。"""
        feats, idx = self._level(slide_name, z)
        if idx is None:
            raise ValueError(f"{self.path(slide_name)}: v0.2.5 稠密布局不支持 level_arrays")
        return feats, idx

    def feature_dim(self, slide_name):
        self._file(slide_name)
        return self.dim

    def get(self, slide_name, z, x, y):
        """-> np.ndarray float32 (D,)；x, y 取 floor 后 clip 到 [0, n-1]；
        背景（稀疏缓存里没存的格）返回全 0。"""
        feats, idx = self._level(slide_name, z)
        if idx is None:                       # v0.2.5 稠密布局
            n_y, n_x = feats.shape[:2]
            xi = min(max(int(math.floor(x)), 0), n_x - 1)
            yi = min(max(int(math.floor(y)), 0), n_y - 1)
            return feats[yi, xi].astype(np.float32)
        n_y, n_x = idx.shape
        xi = min(max(int(math.floor(x)), 0), n_x - 1)
        yi = min(max(int(math.floor(y)), 0), n_y - 1)
        row = int(idx[yi, xi])
        if row < 0:
            return np.zeros(feats.shape[1], dtype=np.float32)
        return feats[row].astype(np.float32)

    def close(self):
        for f in self._files.values():
            try:
                f.close()
            except Exception:
                pass
        self._files = {}
        self._levels = {}
