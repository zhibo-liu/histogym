"""HistoEnv.transition(pos, action) 是纯运动学函数（v0.2.6，任务书 20-B；06 §1）。

黄金 200 个动作用 transition 逐步重放，pos 序列与 tests/golden/v0.1.1-trajectory.json
逐位相同——**不经过 step()**，也就不取观测、不算奖励。BFS 作弊策略和窗口测量
都建立在这个等价关系上。
"""

import json
import math
import os

import pytest

from histogym.envs.histo_env import HistoEnv

IMG = "data/minicamelyon16/tumor_001.tif"
XML = "data/minicamelyon16/tumor_001.xml"
RESULT = "/tmp/histo_transition_results"
GOLDEN_DIR = os.path.join(os.path.dirname(__file__), "golden")
KINEMATICS_PATH = os.path.join(GOLDEN_DIR, "v0.1.1-trajectory.json")

pytestmark = pytest.mark.skipif(
    not (os.path.exists(IMG) and os.path.exists(XML)),
    reason="minicamelyon16 data not available",
)


def _close(a, b):
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)


@pytest.fixture(scope="module")
def env():
    e = HistoEnv(img_path=IMG, xml_path=XML, tile_size=128, result_path=RESULT,
                 max_step=2000, tau=0.25)
    yield e
    e.close()


def test_transition_replays_golden_pos(env):
    with open(KINEMATICS_PATH) as f:
        golden = json.load(f)
    traj = golden["trajectory"]

    env.reset(seed=golden["seed"])
    pos = list(env.agent_pos)
    assert all(_close(a, b) for a, b in zip(pos, traj[0]["pos"]))

    for i, expected in enumerate(traj[1:]):
        pos = env.transition(pos, expected["action"])
        assert all(_close(a, b) for a, b in zip(pos, expected["pos"])), (
            f"step {i + 1}: transition pos {pos} != golden {expected['pos']}")


def test_transition_does_not_touch_agent_pos(env):
    """纯函数：既不读也不改 self.agent_pos（BFS 靠这一条）。"""
    env.reset(seed=0)
    before = list(env.agent_pos)
    far = env.transition([env.STATE_D + 1, 3.5, 2.5], env.ZOOM_IN)
    assert env.agent_pos == before
    assert far[0] == env.STATE_D + 2
    out = env.transition(list(before), env.STAY)
    assert out == before and out is not env.agent_pos
