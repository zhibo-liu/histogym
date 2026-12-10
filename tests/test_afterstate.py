"""v0.2.8（任务书 23-A，06 §13.2）：obs_context="afterstate" 与 tau_by_class。

需要 data/camelyon16-mini32 和 tile 256 / offset 1 的特征缓存；缺了就 skip。
"""

import os
import warnings

import numpy as np
import pytest
from stable_baselines3.common.env_checker import check_env

from histogym.envs.histo_env import HistoEnv

ROOT = "data/camelyon16-mini32"
SLIDE = "tumor_075"
IMG = os.path.join(ROOT, f"{SLIDE}.tif")
XML = os.path.join(ROOT, f"{SLIDE}.xml")
FEATURE_ROOT = "~/data/features/historl"
H5 = os.path.join(os.path.expanduser(FEATURE_ROOT), "resnet50-t256-o1", f"{SLIDE}.h5")
RESULT = "/tmp/histo_afterstate_results"

pytestmark = [
    pytest.mark.skipif(not (os.path.exists(IMG) and os.path.exists(XML)),
                       reason="camelyon16-mini32 not available"),
]
need_cache = pytest.mark.skipif(not os.path.exists(H5), reason=f"feature cache {H5} missing")


def _make(levels=5, obs_mode="feature", obs_context="afterstate", **kw):
    return HistoEnv(img_path=IMG, xml_path=XML, tile_size=256, result_path=RESULT,
                    levels=levels, target_offset=1, obs_mode=obs_mode,
                    obs_context=obs_context, feature_root=FEATURE_ROOT,
                    encoder="resnet50", **kw)


@need_cache
@pytest.mark.parametrize("levels", [3, 5, 7, None])
def test_afterstate_check_env(levels):
    e = _make(levels)
    assert set(e.observation_space.spaces) == {"feature", "context", "pos"}
    D = e.observation_space["feature"].shape[0]
    assert e.observation_space["context"].shape == (6 * D,)
    check_env(e, warn=True)
    e.close()


@need_cache
@pytest.mark.parametrize("levels", [5, None])
def test_context_equals_feature_after_action(levels):
    """随机走 50 步；每步对每个动作 a：context 第 a 段 == 真的执行 a 之后的 feature。
    env 持有 h5 / openslide 句柄，不能 deepcopy，用第二个 env 按同一窗口重放历史动作再执行 a。"""
    e, probe = _make(levels), _make(levels)
    D = e.observation_space["feature"].shape[0]
    rng = np.random.default_rng(1)
    obs, _ = e.reset(seed=1)
    hist = []
    for _ in range(50):
        ctx = obs["context"].reshape(6, D)
        for a in range(6):
            probe.reset(options={"window": e.window})
            for h in hist:
                probe.step(h)
            assert list(probe.agent_pos) == list(e.agent_pos)
            o2, *_ = probe.step(a)
            np.testing.assert_array_equal(ctx[a], o2["feature"])
            assert list(probe.agent_pos) == e.transition(list(e.agent_pos), a)
        act = int(rng.integers(7))
        obs, r, term, trunc, _ = e.step(act)
        hist.append(act)
        if term or trunc:
            obs, _ = e.reset()
            hist = []
    e.close()
    probe.close()


@need_cache
def test_root_moves_are_walls():
    """levels=None 时窗口根 (z_init, 0, 0) 的 UP / LEFT 是墙；窗口 L=3 时根是窗口唯一一格，
    四个移动都是 no-op，四段都 == feature；ZOOM_OUT 在 z_s 也是 no-op。"""
    e = _make(3)
    obs, _ = e.reset(seed=0)
    D = e.observation_space["feature"].shape[0]
    ctx = obs["context"].reshape(6, D)
    for a in (e.UP, e.DOWN, e.LEFT, e.RIGHT, e.ZOOM_OUT):
        np.testing.assert_array_equal(ctx[a], obs["feature"])
    e.close()

    e = _make(None)
    obs, _ = e.reset(seed=0)
    ctx = obs["context"].reshape(6, D)
    for a in (e.UP, e.LEFT, e.ZOOM_OUT):
        np.testing.assert_array_equal(ctx[a], obs["feature"])
    e.close()


def test_afterstate_pixel_raises():
    with pytest.raises(ValueError):
        _make(5, obs_mode="pixel")
    with pytest.raises(ValueError):
        _make(5, obs_context="bogus")


@need_cache
def test_default_obs_space_unchanged():
    """obs_context=None：观测空间与 v0.2.7 相同（只有 feature / pos）。"""
    e = _make(5, obs_context=None)
    assert set(e.observation_space.spaces) == {"feature", "pos"}
    obs, _ = e.reset(seed=0)
    assert set(obs) == {"feature", "pos"}
    e.close()
    p = _make(5, obs_mode="pixel", obs_context=None)
    assert set(p.observation_space.spaces) == {"image", "pos"}
    p.close()


# ---------------- tau_by_class（23-B） ----------------

def test_tau_by_class_picks_by_label():
    e = _make(5, obs_mode="pixel", obs_context=None,
              tau_by_class={"macro": 0.5, "micro": 0.1, "itc": 0.05},
              labels={SLIDE: "micro"})
    assert e.tau == 0.1
    _, info = e.reset(seed=0)
    assert info["tau"] == 0.1
    _, _, _, _, info = e.step(e.STAY)
    assert info["tau"] == 0.1
    e.close()


def test_tau_by_class_missing_label_falls_back():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        e = _make(5, obs_mode="pixel", obs_context=None, tau=0.3,
                  tau_by_class={"macro": 0.5}, labels={})
    assert e.tau == 0.3
    assert any("tau_by_class" in str(x.message) for x in w)
    e.close()


def test_tau_by_class_accepts_any_class_name():
    """v0.3.10（任务书 36-C）：类名不再限定 macro / micro / itc（原来这里断言 ValueError）。"""
    e = _make(5, obs_mode="pixel", obs_context=None, tau_by_class={"huge": 0.5},
              labels={SLIDE: "huge"})
    assert e.tau == 0.5
    e.close()


def test_tau_single_value_unchanged():
    e = _make(5, obs_mode="pixel", obs_context=None, tau=0.05)
    assert e.tau == 0.05
    e.close()
    e = _make(5, obs_mode="pixel", obs_context=None)
    assert e.tau == HistoEnv.DEFAULT_TAU
    e.close()


@need_cache
@pytest.mark.parametrize("levels", [5, None])
def test_tiles_observed_vs_stepped(levels):
    """v0.3.2（任务书 29 §5 F1）：afterstate 下 tiles_observed ≥ tiles_stepped，且 ⊇ 六个落点；
    无上下文时两者相等；tiles_viewed 是 tiles_stepped 的别名。"""
    rng = np.random.default_rng(3)
    for ctx in ("afterstate", None):
        e = _make(levels, obs_context=ctx)
        _, info = e.reset(seed=3)
        assert info["tiles_viewed"] == info["tiles_stepped"]
        if ctx is None:
            assert info["tiles_observed"] == info["tiles_stepped"] == 1
        else:
            assert info["tiles_observed"] >= info["tiles_stepped"]
        for _ in range(30):
            _, _, term, trunc, info = e.step(int(rng.integers(7)))
            assert info["tiles_viewed"] == info["tiles_stepped"]
            if ctx is None:
                assert info["tiles_observed"] == info["tiles_stepped"]
            else:
                assert info["tiles_observed"] >= info["tiles_stepped"]
                pos = list(e.agent_pos)
                for a in range(6):
                    z, x, y = e.transition(list(pos), a)
                    assert (int(z), int(np.floor(x)), int(np.floor(y))) in e._observed
            if term or trunc:
                break
        e.close()
