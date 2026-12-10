"""feature 观测（04 §8.4–§8.5；v0.2.7 起缓存换成 tile 256 / target_offset 1 的
稀疏前景缓存，任务书 21-E）。

需要 data/camelyon16-mini32 和 scripts/extract_features.py 生成的缓存；缺了就 skip
（ValueError 那条不需要缓存，但需要 slide）。
"""

import math
import os
import time

import numpy as np
import pytest
from stable_baselines3.common.env_checker import check_env

from histogym.data.feature_store import FeatureStore
from histogym.envs.histo_env import HistoEnv

ROOT = "data/camelyon16-mini32"
SLIDE = "tumor_075"
IMG = os.path.join(ROOT, f"{SLIDE}.tif")
XML = os.path.join(ROOT, f"{SLIDE}.xml")
FEATURE_ROOT = "~/data/features/historl"
ENCODER = "resnet50"
TILE = 256
TARGET_OFFSET = 1
H5 = os.path.join(os.path.expanduser(FEATURE_ROOT),
                  f"{ENCODER}-t{TILE}-o{TARGET_OFFSET}", f"{SLIDE}.h5")
RESULT = "/tmp/histo_feature_results"

need_slide = pytest.mark.skipif(not (os.path.exists(IMG) and os.path.exists(XML)),
                                reason="camelyon16-mini32 not available")
need_cache = pytest.mark.skipif(not os.path.exists(H5), reason=f"feature cache {H5} missing")


def _make(obs_mode, levels=5, **kw):
    return HistoEnv(img_path=IMG, xml_path=XML, tile_size=TILE, result_path=RESULT,
                    levels=levels, target_offset=TARGET_OFFSET, obs_mode=obs_mode,
                    feature_root=FEATURE_ROOT, encoder=ENCODER, **kw)


@need_slide
def test_obs_mode_validated():
    """v0.2.7：feature 不再限制 levels（缓存覆盖 z_init..z_target，窗口的层都在里面）。"""
    with pytest.raises(ValueError):
        _make("bogus")


@need_slide
@need_cache
def test_feature_check_env():
    e = _make("feature")
    assert set(e.observation_space.spaces) == {"feature", "pos"}
    assert e.observation_space["feature"].shape == (2048,)
    check_env(e, warn=True)
    e.close()


@need_slide
@need_cache
def test_feature_pos_matches_pixel():
    """同一动作序列：pixel / feature 两种模式的 pos、reward、终止完全相同，
    feature 等于缓存里 floor(x), floor(y) 那格。"""
    pe, fe = _make("pixel"), _make("feature")
    store = FeatureStore(FEATURE_ROOT, ENCODER, TILE, TARGET_OFFSET)
    rng = np.random.default_rng(0)
    po, _ = pe.reset(seed=0)
    fo, _ = fe.reset(seed=0)
    np.testing.assert_array_equal(po["pos"], fo["pos"])
    for _ in range(200):
        a = int(rng.integers(7))
        po, pr, pt, ptr, pi = pe.step(a)
        fo, fr, ft, ftr, fi = fe.step(a)
        np.testing.assert_array_equal(po["pos"], fo["pos"])
        assert pi["pos"] == fi["pos"] and pr == fr and pt == ft and ptr == ftr
        z, x, y = fi["pos"]
        assert fo["feature"].dtype == np.float32 and fo["feature"].shape == (2048,)
        np.testing.assert_array_equal(fo["feature"],
                                      store.get(SLIDE, z, math.floor(x), math.floor(y)))
        if pt or ptr:
            po, _ = pe.reset()
            fo, _ = fe.reset()
    for e in (pe, fe):
        e.close()
    store.close()


@need_slide
@need_cache
def test_feature_render():
    e = _make("feature", render_mode="rgb_array")
    e.reset(seed=0)
    img = e.render()
    assert img.shape == (TILE, TILE, 3) and img.dtype == np.uint8
    e.close()


@need_slide
@need_cache
def test_feature_step_time():
    """04 §8.5 第 2 条「单步 < 1 ms（查表）」：随机策略 500 步，观测（_get_state，
    即查表 + pos）平均 < 1 ms；先热身让缓存层读进内存。
    整步（含 check_overlap 的 unary_union 等 reward 计算）另外量、只打印不断言——
    整步在 tumor_075 上约 6–7 ms，瓶颈不在观测，见 2026-09-19-feature-obs 报告 §2.3 / 待决策。"""
    e = _make("feature")
    e.action_space.seed(0)
    e.reset(seed=0)
    for _ in range(200):
        _, _, t, tr, _ = e.step(e.action_space.sample())
        if t or tr:
            e.reset()
    get_state = e._get_state
    t_obs = [0.0]

    def timed():
        t0 = time.perf_counter()
        out = get_state()
        t_obs[0] += time.perf_counter() - t0
        return out

    e._get_state = timed
    e.reset(seed=1)
    t_obs[0] = 0.0
    n, dt = 500, 0.0
    for _ in range(n):
        a = e.action_space.sample()
        t0 = time.perf_counter()
        _, _, t, tr, _ = e.step(a)
        dt += time.perf_counter() - t0
        if t or tr:
            e.reset()
    e.close()
    print(f"feature obs {t_obs[0] / n * 1e3:.3f} ms/step, whole step {dt / n * 1e3:.3f} ms/step")
    assert t_obs[0] / n < 1e-3, f"mean obs lookup {t_obs[0] / n * 1e3:.3f} ms"
