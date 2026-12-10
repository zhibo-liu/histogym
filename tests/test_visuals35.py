"""任务书 35（v0.3.9）新脚本里不依赖切片数据的纯逻辑：选 case、轨迹描述、外周距离、簇归属、
planner 轨迹记录、方向探针的深度受限 BFS。"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "scripts"))


def traj(actions, positions, success, moved=None, on=None, slide="s", window="10 0 0", rep=0,
         label="micro"):
    steps = []
    for i, a in enumerate(actions):
        z, x, y = positions[i + 1]
        steps.append({"z": z, "x": x, "y": y, "action": a, "shaping": 0.0,
                      "moved": positions[i + 1] != positions[i] if moved is None else moved[i],
                      "on": False if on is None else on[i]})
    return {"slide": slide, "window": window, "rep": rep, "label": label,
            "success": int(success), "start": list(positions[0]), "steps": steps}


def test_n_corrections_counts_zoom_out_lateral_zoom_in():
    from select_cases import n_corrections, stats
    # in, out, right, in, out, in（没有横移，不算），out, left, in  -> 2 次
    acts = [4, 5, 3, 4, 5, 4, 5, 2, 4]
    pos = [(10, 0, 0), (11, .5, .5), (10, 0, 0), (10, 1, 0), (11, 2.5, .5), (10, 1, 0),
           (11, 2.5, .5), (10, 1, 0), (10, 0, 0), (11, .5, .5)]
    t = traj(acts, pos, True)
    assert n_corrections(t) == 2
    st = stats(t)
    assert st["steps"] == 9 and st["k_max"] == 1 and st["tiles"] == 4
    # 没动的 ZOOM_OUT 不触发
    t2 = traj([5, 3, 4], [(10, 0, 0), (10, 0, 0), (10, 1, 0), (11, 2.5, .5)], True)
    assert n_corrections(t2) == 0


def test_select_level_rules_and_fallbacks():
    from select_cases import select_level
    ok = traj([4, 4], [(10, 0, 0), (11, .5, .5), (12, 1.5, 1.5)], True, window="10 0 0")
    slow = traj([4, 5, 3, 4, 5, 2, 4, 4],
                [(10, 1, 0), (11, 2.5, .5), (10, 1, 0), (10, 2, 0), (11, 4.5, .5), (10, 2, 0),
                 (10, 1, 0), (11, 2.5, .5), (12, 5.5, 1.5)], True, window="10 1 0", label="macro")
    loop = traj([4, 5] * 5, [(10, 2, 0), (11, 4.5, .5)] * 5 + [(10, 2, 0)], False,
                window="10 2 0")
    bfs = {("s", "3", "10 0 0"): 2, ("s", "3", "10 1 0"): 2, ("s", "3", "10 2 0"): 2}
    rows = {r["category"]: r for r in select_level("3", [ok, slow, loop], [], bfs, 10)}
    assert rows["best"]["window"] == "10 0 0" and rows["best"]["rule"] == "strict"
    assert rows["worst"]["window"] == "10 2 0"
    assert rows["interesting"]["window"] == "10 1 0" and rows["interesting"]["n_corr"] == 2
    # 没有任何成功：best / interesting 走「不在任务书里」的放宽规则，并写进 rule
    rows = {r["category"]: r for r in select_level("3", [loop], [], bfs, 10)}
    assert rows["best"]["rule"].startswith("fallback:no-success")
    assert "worst" not in rows or rows["worst"]["window"] != rows["best"]["window"]


def test_describe_tail():
    from make_videos import describe
    stay = traj([4] + [6] * 9, [(10, 0, 0)] + [(11, .5, .5)] * 10, False)
    s = describe(stay, 5)
    assert "停在 k=1 的同一格" in s and "之间来回" not in s
    loop = traj([4, 5] * 5, [(10, 0, 0), (11, .5, .5)] * 5 + [(10, 0, 0)], False)
    assert "k=0 与 k=1 的两个位置之间来回" in describe(loop, 5)
    assert "步成功" in describe(traj([4], [(10, 0, 0), (11, .5, .5)], True), 1)


def test_periphery_d_at_clips_tile_to_slide():
    from periphery import d_at
    fg = np.zeros((8, 4), bool)        # 切片 4 格宽 × 8 格高（比根 tile 的 8 × 8 窄）
    fg[2:6, 1:3] = True
    from scipy.ndimage import distance_transform_cdt
    d = distance_transform_cdt(np.pad(fg, 1), metric="chessboard")[1:-1, 1:-1]
    m = {"z_c": 13, "fg": fg, "d": d}
    # 根 tile（z = 10，覆盖 8 × 8 格）：裁到切片后中心 = (2, 4)，不是切片外的 (4, 4)
    dist, cell = d_at(m, 10, 0, 0)
    assert cell == (2, 4) and dist == d[4, 2] and dist >= 1
    assert d_at(m, 13, 0, 0) == (0, (0, 0))            # 背景格 d = 0
    assert d_at(m, 14, 2.5, 4.5)[1] == (1, 2)          # 比掩膜细的半格位置落到祖先格


def test_cell_cluster_ancestor_and_majority():
    from tissue_clusters import cell_cluster
    grid = np.full((4, 4), -1)
    grid[0, 0], grid[0, 1], grid[1, 0] = 3, 5, 5
    g = {"grid": grid, "z_c": 12}
    assert cell_cluster(g, (12, 1, 0)) == 5
    assert cell_cluster(g, (13, 2.5, 0.5)) == 5        # 细一层：祖先格 (1, 0)
    assert cell_cluster(g, (11, 0, 0)) == 5            # 粗一层：覆盖的前景格里占多数
    assert cell_cluster(g, (11, 1, 1)) == -1           # 覆盖的全是背景


class _FakeEnv:
    def __init__(self):
        self.agent_pos = [0, 0, 0]
        self.unwrapped = self

    def reset(self, **kw):
        self.agent_pos = [0, 0, 0]
        return {}, {}

    def step(self, a):
        self.agent_pos = [self.agent_pos[0] + 1, 0, 0]
        return {}, 1.0, False, False, {"pos": tuple(self.agent_pos), "overlap": 0.5,
                                        "shaping": 0.1, "phi": -1.0}


class _FakePlanner:
    def run(self, env, window):
        env.reset()
        for a in (4, 4, 3):
            env.step(a)
        return {"steps": 3, "return": 3.0, "success": False}


def test_run_planner_trace_records_and_restores_env():
    from run_policy import run_planner
    env = _FakeEnv()
    out = run_planner(env, _FakePlanner(), (0, 0, 0))            # 不给 trace：旧行为
    assert out["steps"] == 3 and "step" not in vars(env)
    trace = {}
    run_planner(env, _FakePlanner(), (0, 0, 0), trace)
    assert trace["actions"] == [4, 4, 3] and len(trace["positions"]) == 4
    assert trace["positions"][0] == (0, 0, 0) and trace["shapings"] == [0.1] * 3
    assert "step" not in vars(env) and "reset" not in vars(env)   # 包装已去掉


def test_within_matches_bfs_distance():
    """--fast_bfs：within(t, d) ⇔ 从 t 到最近成功态的 BFS 距离 ≤ d（一维走廊上的玩具图）。"""
    from probe_features import within

    class Env:
        n_actions = 2

        def transition(self, pos, a):
            x = pos[1] + (1 if a == 0 else -1)
            return [0, min(max(x, 0), 6), 0]

    class Pol:
        env = Env()

        @staticmethod
        def _key(pos):
            return (int(pos[0]), pos[1], pos[2])

        @staticmethod
        def _is_success(pos):
            return pos[1] == 5

    for x in range(7):
        for d in range(7):
            assert within(Pol, [0, x, 0], d) == (abs(5 - x) <= d), (x, d)
