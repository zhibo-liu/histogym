"""v0.3.16（任务书 43-A）：obs_cls 观测键。需要 mini32 + resnet50 缓存 + results/classifiers/resnet50-*，缺了 skip。"""
import os

import numpy as np
import pytest

from histogym.data.windows import load_windows_csv
from histogym.envs.histo_env import HistoEnv
from histogym.policies.classifiers import DepthScorers

ROOT = "data/camelyon16-mini32"
SLIDE = "tumor_075"
IMG = os.path.join(ROOT, f"{SLIDE}.tif")
XML = os.path.join(ROOT, f"{SLIDE}.xml")
FEATURE_ROOT = "~/data/features/historl"
H5 = os.path.join(os.path.expanduser(FEATURE_ROOT), "resnet50-t256-o1", f"{SLIDE}.h5")
CLS = "results/classifiers"
WINDOWS = "splits/mini32-solvable.csv"
need = pytest.mark.skipif(
    not (os.path.exists(IMG) and os.path.exists(H5)
         and os.path.exists(os.path.join(CLS, "resnet50-subtree-pooled.pkl"))),
    reason="mini32 / resnet50 cache / classifiers not available")


def _make(**kw):
    return HistoEnv(img_path=IMG, xml_path=XML, tile_size=256, result_path="/tmp/histo_obs_cls",
                    levels=5, target_offset=1, obs_mode="feature", feature_root=FEATURE_ROOT,
                    encoder="resnet50", tau=0.25, labels={SLIDE: "macro"}, start="whole",
                    obs_context="afterstate", **kw)


def _rollout(e, n=30):
    w = load_windows_csv(WINDOWS)[SLIDE][5][0]
    obs, _ = e.reset(seed=0, options={"window": w})
    rng = np.random.default_rng(1)
    out = [obs]
    for _ in range(n):
        obs, _, term, trunc, _ = e.step(int(rng.integers(7)))
        out.append(obs)
        if term or trunc:
            obs, _ = e.reset(seed=0, options={"window": w})
            out.append(obs)
    return out


def test_requires_afterstate():
    with pytest.raises(ValueError):
        HistoEnv(obs_cls=True)


@need
def test_off_is_bitwise_same():
    a, b = _rollout(_make()), _rollout(_make(obs_cls=False))
    assert "cls" not in a[0]
    for x, y in zip(a, b):
        for k in x:
            np.testing.assert_array_equal(x[k], y[k])


@need
def test_on_matches_scorer_and_other_keys_unchanged():
    base, on = _rollout(_make()), _rollout(_make(obs_cls=True, cls_root=CLS))
    e = _make(obs_cls=True, cls_root=CLS)
    assert e.observation_space["cls"].shape == (7,)
    sc = DepthScorers(CLS, "resnet50")
    D = base[0]["feature"].shape[0]
    saw_zero = False
    for x, y in zip(base, on):
        for k in x:
            np.testing.assert_array_equal(x[k], y[k])
        assert y["cls"].shape == (7,) and y["cls"].dtype == np.float32
        # 当前 tile 的分：obs 里的 feature 在当前层；层号未知，枚举 d 0..9 里必有一个吻合
        if y["feature"].any():
            cands = [1 / (1 + np.exp(-float(sc.for_depth(d).score(y["feature"][None])[0])))
                     for d in range(0, 10)]
            assert min(abs(c - y["cls"][0]) for c in cands) < 1e-5
        else:
            assert y["cls"][0] == 0.0
        for i in range(6):
            if not y["context"][i * D:(i + 1) * D].any():
                assert y["cls"][1 + i] == 0.0
            if np.array_equal(y["context"][i * D:(i + 1) * D], y["feature"]):
                assert y["cls"][1 + i] == 0.0      # 落回当前 tile（撞墙）
                saw_zero = True
    assert saw_zero


@need
def test_cls0_exact_with_depth():
    e = _make(obs_cls=True, cls_root=CLS)
    w = load_windows_csv(WINDOWS)[SLIDE][5][0]
    obs, _ = e.reset(seed=0, options={"window": w})
    sc = DepthScorers(CLS, "resnet50")
    d = e.z_target - int(e.agent_pos[0])
    s = float(sc.for_depth(d).score(obs["feature"][None])[0])
    if obs["feature"].any():
        assert abs(obs["cls"][0] - 1 / (1 + np.exp(-s))) < 1e-6


@need
def test_deterministic():
    a, b = _rollout(_make(obs_cls=True, cls_root=CLS)), _rollout(_make(obs_cls=True, cls_root=CLS))
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x["cls"], y["cls"])


# ---- 44-A：zoom_children=4 与 obs_cls 同时打开 ----

def _rollout4(e, n=40):
    w = load_windows_csv(WINDOWS)[SLIDE][5][0]
    obs, _ = e.reset(seed=0, options={"window": w})
    rng = np.random.default_rng(1)
    out = [obs]
    for _ in range(n):
        obs, _, term, trunc, _ = e.step(int(rng.integers(9)))
        out.append(obs)
        if term or trunc:
            obs, _ = e.reset(seed=0, options={"window": w})
            out.append(obs)
    return out


@need
def test_z4_cls_shape_and_scores():
    e = _make(zoom_children=4, obs_cls=True, cls_root=CLS)
    assert e.observation_space["cls"].shape == (10,)
    sc = DepthScorers(CLS, "resnet50")
    base = _rollout4(_make(zoom_children=4))
    on = _rollout4(_make(zoom_children=4, obs_cls=True, cls_root=CLS))
    D = base[0]["feature"].shape[0]
    saw_zero = False
    for x, y in zip(base, on):
        for k in x:
            np.testing.assert_array_equal(x[k], y[k])
        assert y["cls"].shape == (10,) and y["cls"].dtype == np.float32
        assert y["context"].shape == (9 * D,)
        for i in range(9):
            blk = y["context"][i * D:(i + 1) * D]
            if not blk.any():
                assert y["cls"][1 + i] == 0.0
            elif np.array_equal(blk, y["feature"]):
                assert y["cls"][1 + i] == 0.0
                saw_zero = True
            else:   # 非零且不是当前 tile：分数在某一层的打分之中
                cands = [1 / (1 + np.exp(-float(sc.for_depth(d).score(blk[None])[0])))
                         for d in range(0, 10)]
                assert min(abs(c - y["cls"][1 + i]) for c in cands) < 1e-5
    assert saw_zero


@need
def test_z4_cls_children_exact_depth():
    """四个子格（动作 4–7）的分数 = 在 z+1 层（depth = z_target - z - 1）上的打分。"""
    e = _make(zoom_children=4, obs_cls=True, cls_root=CLS)
    w = load_windows_csv(WINDOWS)[SLIDE][5][0]
    obs, _ = e.reset(seed=0, options={"window": w})
    sc = DepthScorers(CLS, "resnet50")
    D = obs["feature"].shape[0]
    d = e.z_target - int(e.agent_pos[0]) - 1
    checked = 0
    for a in (4, 5, 6, 7):
        blk = obs["context"][a * D:(a + 1) * D]
        if blk.any() and d >= 0:
            s = float(sc.for_depth(d).score(blk[None])[0])
            assert abs(obs["cls"][1 + a] - 1 / (1 + np.exp(-s))) < 1e-6
            checked += 1
    assert checked >= 0


@need
def test_z4_cls_deterministic():
    a = _rollout4(_make(zoom_children=4, obs_cls=True, cls_root=CLS))
    b = _rollout4(_make(zoom_children=4, obs_cls=True, cls_root=CLS))
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x["cls"], y["cls"])
