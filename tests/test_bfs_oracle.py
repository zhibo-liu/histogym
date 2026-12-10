"""BFS 最短路作弊策略（06 §6，任务书 20-D）。

tumor_001 上：BFSPolicy 在 max_step 内 terminated，步数 ≤ GreedyPolicy 的步数。
用 levels=7 的**窗口**而不是全深度：全深度的最短路是 15 步，BFS 要展开 ~75 万个状态、
约 50 s，不适合放进 pytest（全深度的数字在 records/2026-09-24-fixpack/）。
v0.2.7 起 levels 是窗口（06 §3.1），所以窗口要显式选在病灶上（`tumor_window`），
默认的 (z_s, 0, 0) 窗口里没有肿瘤。
"""

import os

import numpy as np
import pytest

from histogym.envs.histo_env import HistoEnv
from histogym.policies import BFSPolicy, GreedyPolicy
from histogym.utils import coordination as Coor

IMG = "data/minicamelyon16/tumor_001.tif"
XML = "data/minicamelyon16/tumor_001.xml"
RESULT = "/tmp/histo_bfs_results"
TILE = 128
LEVELS = 7

pytestmark = pytest.mark.skipif(
    not (os.path.exists(IMG) and os.path.exists(XML)),
    reason="minicamelyon16 data not available",
)


def tumor_window(env):
    """z_target 半格网格上 overlap 最大的位置在 z_s 层的祖先 tile（= 一个可解候选窗口）。
    只用多边形，不解码 tile（06 §11 第 2 条）。"""
    z, T = env.z_target, env.tile_size
    union = env.tumor_union_dz_all[z]
    minx, miny, maxx, maxy = union.bounds
    best, best_ov = None, -1.0
    for i in range(int(minx // T) - 1, int(maxx // T) + 1):
        for j in range(int(miny // T) - 1, int(maxy // T) + 1):
            x, y = i + 0.5, j + 0.5
            if x < 0 or y < 0:
                continue
            ov = Coor.check_overlap(env.segment_dz_all[z], x, y, T, union=union)[2]
            if ov > best_ov:
                best, best_ov = (x, y), ov
    k = z - env.window[0]
    return (env.window[0], int(best[0]) >> k, int(best[1]) >> k), best_ov


def _run(policy_cls, env, window=None):
    env.reset(seed=0, options={"window": window} if window else None)
    pi = policy_cls(env)
    terminated = truncated = False
    steps = 0
    info = {}
    while not (terminated or truncated):
        _, _, terminated, truncated, info = env.step(pi.act())
        steps += 1
    return steps, terminated, info, pi


@pytest.fixture(scope="module")
def env():
    e = HistoEnv(img_path=IMG, xml_path=XML, tile_size=TILE, result_path=RESULT,
                 max_step=50, levels=LEVELS)
    yield e
    e.close()


@pytest.fixture(scope="module")
def window(env):
    w, ov = tumor_window(env)
    assert ov >= env.tau, f"最大 overlap {ov} < tau {env.tau}，窗口选不出可解的"
    return w


def test_bfs_terminates_and_is_not_longer_than_greedy(env, window):
    bfs_steps, bfs_term, bfs_info, pi = _run(BFSPolicy, env, window)
    greedy_steps, greedy_term, _, _ = _run(GreedyPolicy, env, window)

    assert bfs_term and bfs_info["is_success"], "BFS 没能在 max_step 内到成功态"
    assert bfs_info["pos"][0] == env.z_target and bfs_info["overlap"] >= env.tau
    assert pi.solvable is True and pi.plan_len == bfs_steps
    assert bfs_steps <= greedy_steps, (
        f"BFS {bfs_steps} 步 > greedy {greedy_steps} 步，BFS 不是最短路")


def test_bfs_plan_matches_transition_graph(env, window):
    """回溯出来的动作序列用 transition 重放，最后一步必须落在成功态（不经过 step）。"""
    env.reset(seed=0, options={"window": window})
    pi = BFSPolicy(env)
    plan = pi.search()
    assert plan is not None
    pos = list(env.agent_pos)
    for a in plan:
        pos = env.transition(pos, a)
    assert pi._is_success(pi._key(pos))
    # 中间任何一步都不是成功态（否则就不是最短路）
    pos = list(env.agent_pos)
    for a in plan[:-1]:
        assert not pi._is_success(pi._key(pos))
        pos = env.transition(pos, a)


def test_bfs_unsolvable_returns_none():
    """无解（这里用 tau=1.0：整块 tile 全是肿瘤才算成功）→ solvable False，act 退化成 STAY。"""
    e = HistoEnv(img_path=IMG, xml_path=XML, tile_size=TILE, result_path=RESULT,
                 max_step=5, levels=3, tau=1.0)
    e.reset(seed=0)
    pi = BFSPolicy(e)
    assert pi.search() is None and pi.solvable is False
    assert pi.act() == e.STAY
    e.close()
