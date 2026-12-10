import os

import numpy as np
import pytest
from stable_baselines3.common.env_checker import check_env

from histogym.envs.histo_env import HistoEnv

IMG = "data/minicamelyon16/tumor_001.tif"
XML = "data/minicamelyon16/tumor_001.xml"
TILE = 128
RESULT = "/tmp/histo_results"

pytestmark = pytest.mark.skipif(
    not (os.path.exists(IMG) and os.path.exists(XML)),
    reason="minicamelyon16 data not available",
)


@pytest.fixture(scope="module")
def env():
    e = HistoEnv(img_path=IMG, xml_path=XML, tile_size=TILE, result_path=RESULT)
    yield e
    e.close()


def test_check_env():
    e = HistoEnv(img_path=IMG, xml_path=XML, tile_size=TILE, result_path=RESULT)
    check_env(e, warn=True)
    e.close()


def test_reset_returns_obs_info(env):
    obs, info = env.reset(seed=0)
    assert set(obs) == {"image", "pos"}
    assert obs["image"].shape == (3, TILE, TILE)
    assert obs["image"].dtype == np.uint8
    assert obs["pos"].shape == (3,) and obs["pos"].dtype == np.float32
    assert "pos" in info and "overlap" in info


def test_random_episode(env):
    env.action_space.seed(0)
    obs, info = env.reset(seed=0)
    for _ in range(50):
        obs, r, terminated, truncated, info = env.step(env.action_space.sample())
        assert obs["image"].shape == (3, TILE, TILE)
        assert obs["image"].dtype == np.uint8
        assert env.observation_space.contains(obs)
        assert isinstance(terminated, bool) and isinstance(truncated, bool)
        # v0.2.2 稀疏部分：R_succ·1[success] − c，terminated 当且仅当成功；
        # v0.2.3 默认 dense：再加 info["shaping"]
        assert terminated == info["is_success"]
        expected = env.success_reward * terminated - env.step_penalty
        if env.reward_mode == "dense":
            expected += info["shaping"]
        assert np.isclose(r, expected)
        if terminated:
            break


def test_oracle_terminates_with_success():
    """04 §5.5 第 1 条的单 slide 版本：作弊策略在 max_step 内成功终止，
    return > 0.8·R_succ。"""
    from histogym.policies import OraclePolicy
    e = HistoEnv(img_path=IMG, xml_path=XML, tile_size=TILE, result_path=RESULT)
    e.reset(seed=0)
    pi = OraclePolicy(e)
    ret, terminated, truncated, info = 0.0, False, False, {}
    while not (terminated or truncated):
        _, r, terminated, truncated, info = e.step(pi.act())
        ret += r
    assert terminated and info["is_success"]
    assert info["pos"][0] == e.z_target and info["overlap"] >= e.tau
    assert ret > 0.8 * e.success_reward
    e.close()


def test_dense_shaping_telescopes():
    """06 §5：dense − sparse = w·(Φ(s′) − Φ(s))（v0.2.6 起 γ_s = 1），终止态 Φ = 0；
    作弊策略成功终止时 info["phi"] == 0，每步 shaping 与 Φ 序列一致。"""
    from histogym.policies import OraclePolicy
    kw = dict(img_path=IMG, xml_path=XML, tile_size=TILE, result_path=RESULT)
    dense = HistoEnv(reward_mode="dense", **kw)
    sparse = HistoEnv(reward_mode="sparse", **kw)
    assert dense.gamma_shaping == 1.0
    dense.reset(seed=0)
    sparse.reset(seed=0)
    phi = dense._phi
    assert -2.0 <= phi <= 0.0
    pi = OraclePolicy(dense)
    terminated = truncated = False
    while not (terminated or truncated):
        a = pi.act()
        _, r_d, terminated, truncated, info = dense.step(a)
        _, r_s, t_s, _, info_s = sparse.step(a)
        assert terminated == t_s and info["pos"] == info_s["pos"]
        w = dense.shaping_weight
        assert np.isclose(info["shaping"], w * (info["phi"] - phi))
        assert np.isclose(r_d - r_s, info["shaping"])
        phi = info["phi"]
    assert terminated and info["phi"] == 0.0
    dense.close()
    sparse.close()


def test_stay_shaping_is_zero():
    """04 §12.2 第 1 条：γ_s = 1 时「原地不动」的 shaping 恒为 0，
    STAY 的净收益 = −step_penalty < 0（γ_s = 0.99 时是 w(1−γ_s)|Φ| ≥ c ≥ 0）。"""
    e = HistoEnv(img_path=IMG, xml_path=XML, tile_size=TILE, result_path=RESULT,
                 reward_mode="dense", max_step=1000)
    e.action_space.seed(0)
    e.reset(seed=0)
    n = 0
    for _ in range(40):
        _, _, term, trunc, _ = e.step(int(e.action_space.sample()))
        if term or trunc:
            e.reset(seed=0)
            continue
        pos_before = list(e.agent_pos)
        _, r, term, trunc, info = e.step(e.STAY)
        assert e.agent_pos == pos_before
        assert info["shaping"] == 0.0, f"STAY shaping {info['shaping']} != 0 at {pos_before}"
        assert np.isclose(r, -e.step_penalty)
        n += 1
        if term or trunc:
            e.reset(seed=0)
    assert n > 10
    e.close()


def test_truncation_at_max_step():
    e = HistoEnv(img_path=IMG, xml_path=XML, tile_size=TILE,
                 result_path=RESULT, max_step=5)
    e.reset(seed=0)
    for i in range(5):
        _, _, terminated, truncated, _ = e.step(e.STAY)
    assert truncated and not terminated
    e.close()


def test_step_does_not_mutate_previous_pos(env):
    """老代码里 agent_pos = self.agent_pos 是引用，迁移后每步新建 list。"""
    env.reset(seed=0)
    pos_before = env.agent_pos
    env.step(env.DOWN)
    assert pos_before is not env.agent_pos


def test_obs_matches_observation_space(env):
    obs, _ = env.reset(seed=0)
    assert env.observation_space.contains(obs)


def test_tau_single_value_and_tau_by_levels_rejected():
    """06 §4：tau 是单值（默认 0.25），v0.2.4 的 tau_by_levels 键作废（传了就报错）。"""
    kw = dict(img_path=IMG, xml_path=XML, tile_size=TILE, result_path=RESULT)
    e = HistoEnv(levels=5, **kw)
    assert e.tau == HistoEnv.DEFAULT_TAU == 0.25
    e.close()
    e = HistoEnv(levels=5, tau=0.3, **kw)
    assert e.tau == 0.3
    e.close()
    with pytest.raises(ValueError, match="tau_by_levels"):
        HistoEnv(levels=5, tau_by_levels={5: 0.05}, **kw)
    with pytest.raises(ValueError):
        HistoEnv(levels=1, **kw)


def test_gym_make_histogym_v0():
    """04 §7.4 第 4 条：gym.make("HistoGym-v0", **kwargs) 可用。"""
    import gymnasium as gym
    import histogym  # noqa: F401  import 即注册
    e = gym.make("HistoGym-v0", img_path=IMG, xml_path=XML, tile_size=TILE,
                 result_path=RESULT, levels=5)
    obs, info = e.reset(seed=0)
    assert e.observation_space.contains(obs)
    assert e.unwrapped.z_target == info["z_target"]
    obs, r, terminated, truncated, info = e.step(e.unwrapped.ZOOM_IN)
    assert e.observation_space.contains(obs)
    e.close()


def test_default_max_step_is_50():
    """04 §12.2 附带 / 06 §4：max_step 默认 100 → 50。"""
    e = HistoEnv(img_path=IMG, xml_path=XML, tile_size=TILE, result_path=RESULT)
    assert e.max_step == 50
    e.close()


@pytest.mark.parametrize("target_offset", [0, 1, 2])
def test_target_offset_caps_z_target(target_offset):
    """06 §1：z_cap = z_max − target_offset；levels=None 时 z_target = z_cap，
    在 z_target 上 ZOOM_IN 被拒。target_offset=0 与 v0.2.5 完全相同。"""
    e = HistoEnv(img_path=IMG, xml_path=XML, tile_size=TILE, result_path=RESULT,
                 target_offset=target_offset, max_step=200)
    z_max = len(e.dz.level_tiles) - 1
    obs, info = e.reset(seed=0)
    assert e.z_target == info["z_target"] == z_max - target_offset
    for _ in range(z_max - e.STATE_D + 2):
        obs, _, terminated, truncated, info = e.step(e.ZOOM_IN)
        assert info["pos"][0] <= e.z_target
        if terminated:
            break
    if not terminated:
        assert info["pos"][0] == e.z_target
    e.close()


def test_target_offset_with_levels_is_window():
    """06 §1 + §3.1：z_target = z_max − target_offset，**不随 levels 变**；
    窗口根层 z_s = z_target − levels + 1；levels 太大时 z_s 夹到 z_init 并 warn。"""
    z_max = None
    e = HistoEnv(img_path=IMG, xml_path=XML, tile_size=TILE, result_path=RESULT,
                 levels=3, target_offset=1, tau=0.25)
    z_max = len(e.dz.level_tiles) - 1
    assert e.z_target == z_max - 1
    assert e.window == (e.z_target - 2, 0, 0)
    e.close()
    with pytest.warns(UserWarning, match="clipped"):
        e = HistoEnv(img_path=IMG, xml_path=XML, tile_size=TILE, result_path=RESULT,
                     levels=50, target_offset=2, tau=0.25)
    assert e.z_target == z_max - 2 and e.window == (e.STATE_D, 0, 0)
    e.close()


def test_obs_size_resizes_image_and_space():
    """06 §1：obs_size 非 None 时观测边长 = obs_size（tile_size 只决定 tile 网格）。
    任务书 20 步骤 5 第 4 点的冒烟：target_offset=1, tile 256, obs 128, pixel。"""
    e = HistoEnv(img_path=IMG, xml_path=XML, tile_size=256, result_path=RESULT,
                 target_offset=1, obs_size=128, obs_mode="pixel", max_step=200)
    check_env(e, warn=True)
    assert e.observation_space["image"].shape == (3, 128, 128)
    e.action_space.seed(0)
    obs, _ = e.reset(seed=0)
    assert obs["image"].shape == (3, 128, 128)
    for _ in range(50):
        obs, _, term, trunc, _ = e.step(int(e.action_space.sample()))
        assert obs["image"].shape == (3, 128, 128)
        assert e.observation_space.contains(obs)
        if term or trunc:
            obs, _ = e.reset(seed=1)
    e.close()


def test_obs_size_default_is_tile_size():
    e = HistoEnv(img_path=IMG, xml_path=XML, tile_size=TILE, result_path=RESULT)
    assert e.obs_size == TILE
    assert e.observation_space["image"].shape == (3, TILE, TILE)
    e.close()
