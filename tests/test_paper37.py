"""v0.3.11（任务书 37）：论文补缺的纯函数——不需要数据。"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
ROOT = os.path.join(os.path.dirname(__file__), "..")


class _GridEnv:
    """只有 transition 的假环境：整数格 + 层；ZOOM_IN 到 (z+1, 2x, 2y)，ZOOM_OUT 回父格。"""
    n_actions = 7

    def __init__(self, z_max=3):
        self.z_max = z_max

    def transition(self, pos, a):
        z, x, y = pos
        n = 2 ** z
        if a == 0:
            y = max(y - 1, 0)
        elif a == 1:
            y = min(y + 1, n - 1)
        elif a == 2:
            x = max(x - 1, 0)
        elif a == 3:
            x = min(x + 1, n - 1)
        elif a == 4 and z < self.z_max:
            z, x, y = z + 1, 2 * x, 2 * y
        elif a == 5 and z > 0:
            z, x, y = z - 1, x // 2, y // 2
        return [z, x, y]


def test_plan_to_tile_shortest_and_replayable():
    from histogym.policies._driver import plan_to_tile, tile_of
    env = _GridEnv()
    plan = plan_to_tile(env, [0, 0, 0], (3, 5, 2))
    pos = [0, 0, 0]
    for a in plan:
        pos = env.transition(pos, a)
    assert tile_of(pos) == (3, 5, 2)
    # 3 次 ZOOM_IN + 至少 2 次横移（x: 0→1@z1→2→5@z3 …）；BFS 给的是最短
    assert len(plan) == 6
    assert plan_to_tile(env, [3, 5, 2], (3, 5, 2)) == []
    back = plan_to_tile(env, [3, 5, 2], (1, 0, 1))      # 先退回再横移
    pos = [3, 5, 2]
    for a in back:
        pos = env.transition(pos, a)
    assert tile_of(pos) == (1, 0, 1)


def test_paper_grid_unique_and_overrides():
    import benchmark
    grid = benchmark.load_grid(os.path.join(ROOT, "configs", "benchmark-paper.yaml"))
    runs = benchmark.expand(grid)
    b1 = [r for r in runs if r["group"] == "B1"]
    assert len(b1) == 18 and len({r["name"] for r in runs}) == len(runs)
    assert all(r["total_timesteps"] == 100000 and r["seed"] == 0 for r in b1)
    assert {(r["set"]["learning_rate"], r["set"]["n_steps"], r["set"]["ent_coef"])
            for r in b1} == {(lr, n, e) for lr in (3e-4, 1e-4) for n in (128, 512, 2048)
                             for e in (0.0, 0.01, 0.03)}
    b3 = [r for r in runs if r["group"] == "B3"]
    assert len(b3) == 3 and all(r["total_timesteps"] == 1000000 and r["levels"] is None
                                and r["set"]["save_at"] == [500000] for r in b3)


def test_paper_stats_ci():
    import paper_stats
    rng = np.random.default_rng(0)
    M = np.array([[1.0, 1.0, 0.0, 0.5], [1.0, 0.0, 0.0, 0.5], [1.0, 1.0, 1.0, 0.5]])
    s = paper_stats.stats(M, 2000, rng)
    assert s["n_seeds"] == 3 and s["n_windows"] == 4
    assert abs(s["mean"] - M.mean()) < 1e-12
    assert s["ci_lo"] <= s["mean"] <= s["ci_hi"]
    assert s["seed_min"] == 0.375 and s["seed_max"] == 0.875
    assert s["seed_min"] <= s["seed_ci_lo"] <= s["seed_ci_hi"] <= s["seed_max"]
    # 常数矩阵：两种 CI 都退化成一个点；单 seed：seed 级 CI = NaN
    c = paper_stats.stats(np.full((3, 5), 0.25), 500, rng)
    assert c["ci_lo"] == c["ci_hi"] == 0.25 and c["iqm"] == 0.25
    one = paper_stats.stats(M[:1], 500, rng)
    assert np.isnan(one["seed_ci_lo"])
    assert abs(paper_stats.iqm_rows(np.arange(8.0)) - 3.5) < 1e-12


def test_path_type():
    import path_type_breakdown as p
    assert p.path_type([4, 4, 4, 4]) == ("pure_zoom", 0)
    assert p.path_type([4, 1, 4, 4]) == ("lateral_1", 1)
    assert p.path_type([4, 1, 2, 4, 0]) == ("lateral_2plus", 3)
    assert p.expand_braces("a-s{0..2}") == ["a-s0", "a-s1", "a-s2"]
    assert p.expand_braces("a-s0") == ["a-s0"]
