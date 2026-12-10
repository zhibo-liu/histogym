"""v0.3.5（任务书 32）：消融用的 env 参数——`feature_zero`、`reward_mode="random"`、
`random_start`、`action_set="quad"`、`terminate_on="declare"`、`window_sampler`。

每个参数：默认值 = 旧行为（四份黄金另有 tests/test_golden_trajectory.py 守着），非默认值的
语义按任务书 32 §2 步骤 2 的定义逐条测。需要 data/camelyon16-mini32 与 resnet50 缓存，缺了 skip。
"""

import math
import os

import numpy as np
import pytest
from stable_baselines3.common.env_checker import check_env

from histogym.curriculum import WindowSampler
from histogym.data.windows import load_windows_csv
from histogym.envs.histo_env import HistoEnv
from histogym.policies import BFSPolicy

ROOT = "data/camelyon16-mini32"
SLIDE = "tumor_075"
IMG = os.path.join(ROOT, f"{SLIDE}.tif")
XML = os.path.join(ROOT, f"{SLIDE}.xml")
FEATURE_ROOT = "~/data/features/historl"
H5 = os.path.join(os.path.expanduser(FEATURE_ROOT), "resnet50-t256-o1", f"{SLIDE}.h5")
WINDOWS = "splits/mini32-solvable.csv"
RESULT = "/tmp/histo_ablation_results"

pytestmark = [
    pytest.mark.skipif(not (os.path.exists(IMG) and os.path.exists(XML)),
                       reason="camelyon16-mini32 not available"),
    pytest.mark.skipif(not os.path.exists(H5), reason=f"feature cache {H5} missing"),
]


def _make(levels=5, **kw):
    kw.setdefault("obs_context", "afterstate")
    kw.setdefault("start", "whole")
    return HistoEnv(img_path=IMG, xml_path=XML, tile_size=256, result_path=RESULT,
                    levels=levels, target_offset=1, obs_mode="feature",
                    feature_root=FEATURE_ROOT, encoder="resnet50", tau=0.25,
                    labels={SLIDE: "macro"}, **kw)


def _window(levels=5):
    return load_windows_csv(WINDOWS)[SLIDE][levels][0]


def _rollout(env, actions, window=None):
    out = []
    env.reset(seed=0, options={"window": window} if window else None)
    for a in actions:
        obs, r, term, trunc, info = env.step(a)
        out.append((tuple(info["pos"]), r, term, trunc, info["overlap"]))
        if term or trunc:
            break
    return out


# ---------------- 默认值 = 旧行为 ----------------

def test_defaults_are_old_behaviour():
    e = _make()
    assert (e.feature_zero, e.random_start, e.action_set, e.terminate_on) == (
        False, False, "seven", "touch")
    assert e.window_sampler is None and e.n_actions == 7 and e.STAY == 6
    assert e.CONTEXT_ACTIONS == (0, 1, 2, 3, 4, 5)
    rng = np.random.default_rng(0)
    acts = [int(a) for a in rng.integers(7, size=60)]
    w = _window()
    explicit = _make(feature_zero=False, random_start=False, action_set="seven",
                     terminate_on="touch", window_sampler=None)
    assert _rollout(e, acts, w) == _rollout(explicit, acts, w)
    e.close()
    explicit.close()


def test_rejects_bad_values():
    with pytest.raises(ValueError):
        _make(action_set="eight")
    with pytest.raises(ValueError):
        _make(terminate_on="never")
    with pytest.raises(ValueError):
        _make(reward_mode="random")                 # 没给 sigma
    with pytest.raises(ValueError):
        _make(levels=5, random_start=True)          # 只用于 full


# ---------------- feature_zero ----------------

def test_feature_zero_keeps_pos_only():
    e, z = _make(), _make(feature_zero=True)
    assert e.observation_space == z.observation_space
    w = _window()
    o1, _ = e.reset(seed=0, options={"window": w})
    o2, _ = z.reset(seed=0, options={"window": w})
    for a in (4, 4, 3, 1, 4):
        np.testing.assert_array_equal(o1["pos"], o2["pos"])
        assert not o2["feature"].any() and not o2["context"].any()
        assert o2["feature"].dtype == np.float32
        o1, r1, *_ = e.step(a)
        o2, r2, _, _, info = z.step(a)
        assert r1 == r2                              # 奖励、运动学不变
    assert info["tiles_observed"] > info["tiles_stepped"]
    e.close()
    z.close()


# ---------------- reward_mode = random ----------------

def test_random_reward_replaces_shaping_with_noise():
    w = _window()
    sp = _make(reward_mode="sparse")
    rd = _make(reward_mode="random", shaping_noise_sigma=2.0)
    acts = [3, 1, 2, 0] * 4
    a = _rollout(sp, acts, w)
    b = _rollout(rd, acts, w)
    assert [x[0] for x in a] == [x[0] for x in b]           # 轨迹相同
    noise = np.array([y[1] - x[1] for x, y in zip(a, b)])   # random − sparse = 噪声
    assert noise.std() > 0.5 and abs(noise.mean()) < 2.0
    # 同 seed 可复现
    assert _rollout(rd, acts, w) == b
    # sigma = 0 退化成 sparse；成功奖励与步长惩罚保留
    z0 = _make(reward_mode="random", shaping_noise_sigma=0.0)
    assert [x[1] for x in _rollout(z0, acts, w)] == [x[1] for x in a]
    plan = BFSPolicy(z0)
    z0.reset(seed=0, options={"window": w})
    acts = plan.search()
    r = [z0.step(x) for x in acts]
    assert r[-1][2] and r[-1][1] == pytest.approx(10.0 - 0.05)
    for e in (sp, rd, z0):
        e.close()


# ---------------- random_start ----------------

def test_random_start_lands_on_foreground_at_z_init():
    e = _make(levels=None, random_start=True)
    _, idx = e.feature_store.level_arrays(SLIDE, e.STATE_D)
    seen = set()
    for i in range(30):
        _, info = e.reset(seed=i)
        z, x, y = info["pos"]
        assert z == e.STATE_D and e.window == (e.z_whole, 0, 0)
        assert idx[int(math.floor(y)), int(math.floor(x))] >= 0
        bx, by = e.bound[z]
        assert 0 <= x <= bx and 0 <= y <= by
        assert e._phi == e._potential(e.agent_pos)
        seen.add((x, y))
    assert len(seen) > 1
    _, a = e.reset(seed=7)
    _, b = e.reset(seed=7)
    assert a["pos"] == b["pos"]
    # 起点之外同 full：能 zoom out 回窗口根
    for _ in range(e.STATE_D - e.z_whole):
        _, _, _, _, info = e.step(e.ZOOM_OUT)
    assert tuple(info["pos"]) == (e.z_whole, 0, 0)
    check_env(e, warn=True)
    e.close()


# ---------------- action_set = quad ----------------

def test_quad_spaces_and_kinematics():
    e = _make(action_set="quad")
    assert e.action_space.n == 10 and e.n_actions == 10
    assert (e.ZOOM_INS, e.ZOOM_OUT, e.STAY) == ((4, 5, 6, 7), 8, 9)
    D = e.observation_space["feature"].shape[0]
    assert e.observation_space["context"].shape == (9 * D,)
    check_env(e, warn=True)
    w = _window()
    z_s, x0, y0 = w
    for k, (dx, dy) in enumerate([(0, 0), (1, 0), (0, 1), (1, 1)]):
        e.reset(seed=0, options={"window": w})
        _, _, _, _, info = e.step(4 + k)
        assert tuple(info["pos"]) == (z_s + 1, 2 * x0 + dx, 2 * y0 + dy)   # 整数位置
        _, _, _, _, info = e.step(e.ZOOM_OUT)
        assert tuple(info["pos"]) == (z_s, x0, y0)                          # 回父格
    # zoom out 在根层、zoom in 在 z_target 都是 no-op；STAY 不动
    e.reset(seed=0, options={"window": w})
    assert tuple(e.step(e.ZOOM_OUT)[4]["pos"]) == (z_s, x0, y0)
    assert tuple(e.step(e.STAY)[4]["pos"]) == (z_s, x0, y0)
    for _ in range(6):
        _, _, term, _, info = e.step(7)
        if term:
            break
    assert info["pos"][0] <= e.z_target
    # 一路 BR：每层都在窗口范围内，位置始终是整数
    e2 = _make(action_set="quad", max_step=200)
    e2.reset(seed=0, options={"window": w})
    for _ in range(4):
        _, _, term, _, info = e2.step(7)
        z, x, y = info["pos"]
        x_lo, x_hi, y_lo, y_hi = e2._window_range(z, frac=True)
        assert x_lo <= x <= x_hi and y_lo <= y <= y_hi
        if term:
            break
    e.close()
    e2.close()


def test_quad_context_matches_landing_features():
    e = _make(action_set="quad")
    D = e.observation_space["feature"].shape[0]
    rng = np.random.default_rng(3)
    w = _window()
    obs, _ = e.reset(seed=0, options={"window": w})
    for _ in range(30):
        ctx = obs["context"].reshape(9, D)
        for a in range(9):
            nz, nx, ny = e.transition(list(e.agent_pos), a)
            np.testing.assert_array_equal(ctx[a], e.feature_store.get(SLIDE, nz, nx, ny))
        obs, _, term, trunc, _ = e.step(int(rng.integers(10)))
        if term or trunc:
            obs, _ = e.reset(seed=0, options={"window": w})
    e.close()


def test_quad_bfs_solves_and_default_transition_untouched():
    q, s = _make(action_set="quad"), _make()
    w = _window()
    q.reset(seed=0, options={"window": w})
    s.reset(seed=0, options={"window": w})
    pq, ps = BFSPolicy(q), BFSPolicy(s)
    aq, as_ = pq.search(), ps.search()
    assert as_ is not None
    if aq is not None:                     # quad 的成功位置在整数网格上，窗口不一定可解
        for a in aq:
            _, _, term, _, info = q.step(a)
        assert term and info["is_success"]
        assert all(float(v).is_integer() for v in info["pos"])
    # 默认动作集的 transition：ZOOM_IN 仍是半格落点
    z_s, x0, y0 = w
    assert s.transition([z_s, x0, y0], s.ZOOM_IN) == [z_s + 1, 2 * x0 + 0.5, 2 * y0 + 0.5]
    q.close()
    s.close()


# ---------------- terminate_on = declare ----------------

def test_declare_requires_stay_at_target():
    w = _window()
    t, d = _make(), _make(terminate_on="declare", max_step=50)
    t.reset(seed=0, options={"window": w})
    plan = BFSPolicy(t).search()
    # 同一条最短路：touch 在最后一步成功；declare 踩到不算，再 STAY 才成功
    d.reset(seed=0, options={"window": w})
    for a in plan:
        _, r, term, trunc, info = d.step(a)
        assert not term and not info["is_success"]
    assert info["touched"] and not info["declared"]
    _, r, term, _, info = d.step(d.STAY)
    assert term and info["is_success"] and info["declared"]
    assert r == pytest.approx(10.0 - 0.05 + 5.0 * (0.0 - d_phi_before(d, plan, w)))
    # bfs 参照多一步 STAY
    d.reset(seed=0, options={"window": w})
    plan_d = BFSPolicy(d).search()
    assert plan_d == plan + [d.STAY]
    t.close()
    d.close()


def d_phi_before(env, plan, window):
    """声明前一刻的 Φ（成功声明那步的 shaping = w·(0 − Φ)）。"""
    probe = _make(terminate_on="declare", max_step=50)
    probe.reset(seed=0, options={"window": window})
    for a in plan:
        probe.step(a)
    phi = probe._phi
    probe.close()
    return phi


def test_declare_wrong_is_failure_with_penalty():
    w = _window()
    d = _make(terminate_on="declare", max_step=50)
    d.reset(seed=0, options={"window": w})
    # 根层 STAY 不是声明
    _, r, term, _, info = d.step(d.STAY)
    assert not term and not info["declared"]
    # 找一条到 z_target 但不在成功态的路：一路 ZOOM_IN 后横移到 overlap < tau 的格
    for _ in range(d.z_target - w[0]):
        d.step(d.ZOOM_IN)
    assert d.agent_pos[0] == d.z_target
    for a in [d.LEFT, d.UP, d.RIGHT, d.DOWN] * 8:
        if d.overlap_ratio < d.tau:
            break
        d.step(a)
    if d.overlap_ratio >= d.tau:
        pytest.skip("窗口里 z_target 层找不到 overlap < tau 的格")
    _, r, term, trunc, info = d.step(d.STAY)
    assert term and not info["is_success"] and info["declared"]
    assert r == pytest.approx(-0.05 - 5.0) and info["shaping"] == 0.0
    d.close()


# ---------------- WindowSampler ----------------

def test_window_sampler_weights_and_env_hook():
    table = {SLIDE: load_windows_csv(WINDOWS)[SLIDE]}
    s = WindowSampler(table, slides=[SLIDE], k=8)
    assert None in s.tiers and 3 in s.tiers
    np.testing.assert_allclose(s.probs(), 0.5)                 # 初始 0.5
    np.testing.assert_allclose(s.weights(), 0.25)
    # 某窗口 8 次全成功 -> p = 1，权重 0；全失败同理
    key = s.items[0]
    for _ in range(8):
        s.update(key, True)
    assert s.probs()[0] == pytest.approx(1.0) and s.weights()[0] == pytest.approx(0.0)
    # 没见过的同档窗口用该档的成功率填：p_L > 0.5
    j = int(np.nonzero(s.tier_of == s.tier_of[0])[0][1])
    assert 0.5 < s.probs()[j] < 1.0
    # 抽样不会抽到权重 0 的窗口
    rng = np.random.default_rng(0)
    assert all(s.sample(rng) != key for _ in range(300))
    row = s.log_row()
    assert row["episodes"] == 300
    assert sum(v for k, v in row.items() if k.startswith("drawn_L")) == pytest.approx(1.0)
    assert sum(v for k, v in row.items() if k.startswith("share_L")) == pytest.approx(1.0)

    # env：reset 由采样器定 (slide, L, window)，max_step 按 L，episode 结束回报
    s2 = WindowSampler(table, slides=[SLIDE], k=8)
    ms = {lv: 5 + i for i, lv in enumerate(s2.tiers)}
    e = _make(levels=5, window_sampler=s2, max_step_by_levels=ms)
    space = e.observation_space
    seen = set()
    for i in range(40):
        obs, info = e.reset(seed=i)
        assert space.contains(obs)
        lv = info["levels"]
        seen.add(lv)
        assert e.levels == lv and e.max_step == ms[lv]
        assert (SLIDE, lv, info["window"]) in s2.index
        n = 0
        while True:
            obs, _, term, trunc, _ = e.step(e.action_space.sample())
            n += 1
            if term or trunc:
                break
        assert n <= ms[lv]
    assert len(seen) >= 3
    assert sum(len(h) for h in s2._tier_hist) == 40
    e.close()


def test_window_sampler_auto_mix():
    table = {SLIDE: load_windows_csv(WINDOWS)[SLIDE]}
    s = WindowSampler(table, slides=[SLIDE], k=8, auto_mix=0.05)
    rng = np.random.default_rng(0)
    s.sample(rng)                       # 只抽一条：必有某档是 0
    row = s.log_row()
    assert row["mix"] == 0.05 and s.mix_since == 1
    shares = s.tier_shares()
    assert (shares >= 0.05 / len(s.tiers) - 1e-12).all()
