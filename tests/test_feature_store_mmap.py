"""FeatureStore 内存映射模式（任务书 34-B）：与 ram 模式逐位相等；默认 = ram。"""
import inspect
import os

import numpy as np
import pytest

from histogym.data.feature_store import FeatureStore, cache_dir_name, npy_dir
from histogym.envs.histo_env import HistoEnv

ROOT = os.path.expanduser("~/data/features/historl")
ENCODER = "virchow2"
CACHE = os.path.join(ROOT, cache_dir_name(ENCODER, 256, 1))
SLIDES = ("tumor_001", "tumor_046", "test_001")


def _have(slide):
    return (os.path.exists(os.path.join(CACHE, slide + ".h5"))
            and os.path.isdir(os.path.join(npy_dir(CACHE), slide)))


needs_cache = pytest.mark.skipif(not all(_have(s) for s in SLIDES),
                                 reason="virchow2 缓存或其 npy 副本不在（convert_cache_npy.py）")


def test_default_mode_is_ram():
    assert FeatureStore(ROOT, ENCODER, 256, 1).mode == "ram"
    assert inspect.signature(FeatureStore.__init__).parameters["mode"].default == "ram"
    assert inspect.signature(HistoEnv.__init__).parameters["feature_store_mode"].default == "ram"


def test_bad_mode_raises():
    with pytest.raises(ValueError):
        FeatureStore(ROOT, ENCODER, 256, 1, mode="disk")


def test_mmap_missing_npy_points_to_converter(tmp_path):
    import h5py
    d = tmp_path / cache_dir_name("fake", 256, 1)
    d.mkdir()
    with h5py.File(d / "s.h5", "w") as f:
        f.attrs["encoder"] = "fake"
        f.attrs["feature_dim"] = 4
        f.create_dataset("L3", data=np.ones((2, 4), dtype=np.float16))
        f.create_dataset("L3_index", data=np.array([[0, -1], [1, -1]], dtype=np.int32))
    fs = FeatureStore(str(tmp_path), "fake", 256, 1, mode="mmap")
    with pytest.raises(FileNotFoundError, match="convert_cache_npy"):
        fs.get("s", 3, 0, 0)


@needs_cache
def test_mmap_equals_ram_bitwise():
    ram = FeatureStore(ROOT, ENCODER, 256, 1, mode="ram")
    mm = FeatureStore(ROOT, ENCODER, 256, 1, mode="mmap")
    rng = np.random.default_rng(0)
    n_bg = n_fg = 0
    for slide in SLIDES:
        a = ram.attrs(slide)
        z_hi = int(a["z_last"])
        levels = [z for z in (z_hi, z_hi - 3, z_hi - 6) if ram.has_level(slide, z)]
        assert len(levels) == 3
        for z in levels:
            f_r, i_r = ram.level_arrays(slide, z)
            f_m, i_m = mm.level_arrays(slide, z)
            assert isinstance(f_m, np.memmap) and not isinstance(f_r, np.memmap)
            assert f_m.dtype == f_r.dtype and np.array_equal(f_m, f_r)
            assert i_m.dtype == i_r.dtype and np.array_equal(i_m, i_r)
            n_y, n_x = i_r.shape
            # 50 个点：一半随机（多为背景），一半前景；含小数与越界坐标
            pts = [(rng.uniform(-1, n_x + 1), rng.uniform(-1, n_y + 1)) for _ in range(25)]
            ys, xs = np.nonzero(i_r >= 0)
            for k in rng.integers(len(ys), size=25):
                pts.append((xs[k] + 0.5, ys[k] + 0.5))
            bg = np.argwhere(i_r < 0)
            if len(bg):
                pts[0] = (float(bg[0][1]), float(bg[0][0]))
            for x, y in pts:
                v_r, v_m = ram.get(slide, z, x, y), mm.get(slide, z, x, y)
                assert v_m.dtype == np.float32 and v_r.tobytes() == v_m.tobytes()
                if not v_r.any():
                    n_bg += 1
                else:
                    n_fg += 1
    assert n_bg > 0 and n_fg > 0
    ram.close()
    mm.close()


def test_mmap_raises_nofile_soft_limit():
    """每层一个 memmap 各占一个 fd：软上限 1024（tmux 默认）时整套 c16 开不完（34-B 踩到）。"""
    import resource
    soft0, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    try:
        low = 1024 if hard == resource.RLIM_INFINITY else min(1024, hard)
        resource.setrlimit(resource.RLIMIT_NOFILE, (low, hard))
        FeatureStore(ROOT, ENCODER, 256, 1, mode="ram")
        assert resource.getrlimit(resource.RLIMIT_NOFILE)[0] == low     # ram 模式不碰
        FeatureStore(ROOT, ENCODER, 256, 1, mode="mmap")
        want = 65536 if hard == resource.RLIM_INFINITY else min(65536, hard)
        assert resource.getrlimit(resource.RLIMIT_NOFILE)[0] >= want
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft0, hard))
