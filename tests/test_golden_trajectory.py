"""
黄金轨迹回归测试，拆成两段（docs/04-env-diagnosis.md §2.4）：

- 段一 运动学：重放 tests/golden/v0.1.1-trajectory.json 的动作序列，逐步断言
  action / pos / obs_sha256。**这一段今后任何版本都不许改**；红了就是改坏了，
  回退，不要试图解释差异是合理的。
- 段二 reward：同一条动作序列，逐步断言 reward / overlap / terminated 对
  tests/golden/<REWARD_GOLDEN[mode]>。改 reward 的版本重录一份并改 REWARD_GOLDEN。
  v0.2.3 起按 reward_mode 参数化：sparse 仍对 reward-v0.2.2.json（逐位，不重录），
  dense 自 v0.2.6 起对 reward-v0.2.6-dense.json（20-C 重录一次）。
"""

import hashlib
import json
import math
import os

import numpy as np
import pytest

from histogym.envs.histo_env import HistoEnv

IMG = "data/minicamelyon16/tumor_001.tif"
XML = "data/minicamelyon16/tumor_001.xml"
RESULT = "/tmp/histo_golden_results"
GOLDEN_DIR = os.path.join(os.path.dirname(__file__), "golden")
KINEMATICS_PATH = os.path.join(GOLDEN_DIR, "v0.1.1-trajectory.json")
REWARD_GOLDEN = {
    "sparse": "reward-v0.2.2.json",
    # v0.2.6（任务书 20-C）：gamma_shaping 0.99 -> 1.0，Phi 的 on(s)/d_z 改 tile box
    # 口径，dense 黄金重录一次（06 §11 第 1 条：此后不再动）。sparse 不受影响。
    "dense": "reward-v0.2.6-dense.json",
}

pytestmark = pytest.mark.skipif(
    not (os.path.exists(IMG) and os.path.exists(XML)),
    reason="minicamelyon16 data not available",
)


def _make_env(tile_size, reward_mode="sparse"):
    # 显式传会被后续版本改默认值的参数（04 §2.4）
    return HistoEnv(img_path=IMG, xml_path=XML, tile_size=tile_size,
                    result_path=RESULT, max_step=2000,
                    success_reward=10.0, step_penalty=0.05, tau=0.25,
                    reward_mode=reward_mode, shaping_weight=5.0, shaping_dist_cap=16,
                    gamma_shaping=1.0, obs_mode="pixel",
                    # v0.2.7：窗口默认值也显式写死（06 §11 第 1 条）
                    levels=None, target_offset=0, obs_size=None)


def _close(a, b):
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)


def _pos_close(a, b):
    return all(_close(x, y) for x, y in zip(a, b))


def _expected_pos_vec(env, pos):
    """测试自己按 04 §4.1 重算 pos 向量，不调 env._pos_vec。"""
    eps = 1e-6
    z, x, y = pos
    z_init = min(env.bound)  # bound 的 key 从 z_init 到 z_max
    bx, by = env.bound[z]
    vec = np.array([(z - z_init) / (env.z_target - z_init),
                    x / max(bx, eps),
                    y / max(by, eps)], dtype=np.float64)
    return np.clip(vec, 0.0, 1.0)


def _obs_sha256(obs):
    return hashlib.sha256(np.ascontiguousarray(obs).tobytes()).hexdigest()


def test_golden_kinematics():
    """段一：action / pos / obs_sha256，永远不改。
    v0.2.1 起观测是 Dict：hash 比 obs["image"]（必须逐字节同 v0.1.1），
    另断言 obs["pos"] 与按 04 §4.1 重算的值 allclose。"""
    with open(KINEMATICS_PATH) as f:
        golden = json.load(f)

    env = _make_env(golden["tile_size"])
    env.action_space.seed(golden["seed"])
    obs, info = env.reset(seed=golden["seed"])

    traj = golden["trajectory"]
    assert _pos_close(info["pos"], traj[0]["pos"]), (
        f"step 0 pos mismatch: got {info['pos']}, expected {traj[0]['pos']}")
    assert _obs_sha256(obs["image"]) == traj[0]["obs_sha256"], (
        f"step 0 obs hash mismatch: got {_obs_sha256(obs['image'])}, expected {traj[0]['obs_sha256']}")
    assert np.allclose(obs["pos"], _expected_pos_vec(env, info["pos"]), atol=1e-6), (
        f"step 0 obs['pos'] mismatch: got {obs['pos']}")

    for i in range(golden["n_steps"]):
        a = int(env.action_space.sample())
        expected = traj[i + 1]
        assert a == expected["action"], (
            f"step {i + 1}: action sampling diverged, got {a}, expected {expected['action']}")

        obs, r, term, trunc, info = env.step(a)

        assert _pos_close(info["pos"], expected["pos"]), (
            f"step {i + 1}: pos mismatch, got {info['pos']}, expected {expected['pos']}")
        assert _obs_sha256(obs["image"]) == expected["obs_sha256"], (
            f"step {i + 1}: obs hash mismatch, got {_obs_sha256(obs['image'])}, "
            f"expected {expected['obs_sha256']}")
        exp_pos = _expected_pos_vec(env, info["pos"])
        assert np.allclose(obs["pos"], exp_pos, atol=1e-6), (
            f"step {i + 1}: obs['pos'] mismatch, got {obs['pos']}, expected {exp_pos}")

    env.close()


@pytest.mark.parametrize("reward_mode", ["sparse", "dense"])
def test_golden_reward(reward_mode):
    """段二：reward / overlap / terminated 对 REWARD_GOLDEN[reward_mode]，按版本重录。"""
    with open(KINEMATICS_PATH) as f:
        kin = json.load(f)
    with open(os.path.join(GOLDEN_DIR, REWARD_GOLDEN[reward_mode])) as f:
        golden = json.load(f)
    assert golden["source"] == os.path.basename(KINEMATICS_PATH)
    actions = [s["action"] for s in kin["trajectory"][1:]]
    assert len(actions) == golden["n_steps"] == len(golden["steps"])

    env = _make_env(golden["tile_size"], reward_mode)
    env.reset(seed=golden["seed"])

    for a, expected in zip(actions, golden["steps"]):
        if expected["reward"] is None:
            break  # 录制时轨迹已 terminated，之后的步记 null，跳过
        obs, r, term, trunc, info = env.step(a)
        step = expected["step"]
        assert _close(r, expected["reward"]), (
            f"step {step}: reward mismatch, got {r}, expected {expected['reward']}")
        assert _close(info["overlap"], expected["overlap"]), (
            f"step {step}: overlap mismatch, got {info['overlap']}, expected {expected['overlap']}")
        assert bool(term) == expected["terminated"], (
            f"step {step}: terminated mismatch, got {term}, expected {expected['terminated']}")
        for k in ("shaping", "phi"):  # v0.2.3 dense 黄金才有
            if k in expected:
                assert _close(info[k], expected[k]), (
                    f"step {step}: {k} mismatch, got {info[k]}, expected {expected[k]}")

    env.close()
