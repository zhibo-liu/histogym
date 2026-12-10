"""v0.3.2（任务书 29）：评估指标、分类器标签、benchmark 网格展开——纯函数，不需要数据。"""
import math
import os
import sys

import numpy as np

from histogym.eval import summarize
from histogym.policies.classifiers import subtree_labels

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))


def _row(success, steps):
    return {"success": success, "steps": steps, "return": 0.0, "tiles_viewed": steps,
            "tiles_stepped": steps, "tiles_observed": steps + 2, "partial": 0.5,
            "seconds": 0.01 * steps}


def test_summarize_success_at_n_and_pass_k():
    # 两个窗口 × 4 条：窗口 A 全成功（步数 5, 5, 12, 30），窗口 B 一条成功
    rows = [_row(1, 5), _row(1, 5), _row(1, 12), _row(1, 30),
            _row(0, 50), _row(1, 8), _row(0, 50), _row(0, 50)]
    pw = [[True] * 4, [False, True, False, False]]
    s = summarize(rows, pw, 4, max_step=50)
    assert s["success_rate"] == 5 / 8
    assert s["success@10"] == 3 / 8
    assert s["success@25"] == 4 / 8
    assert s["success@50"] == 5 / 8
    assert s["pass^4"] == 0.5
    assert s["success_at_4"] == 1.0
    assert s["tiles_observed_mean"] == s["tiles_stepped_mean"] + 2
    assert abs(s["latency_step_ms"] - 10.0) < 1e-9
    # max_step < N：该列 NaN（06 §15.3 F8「max_step 不够时 —」）
    s20 = summarize(rows, pw, 4, max_step=20)
    assert s20["success@10"] == 3 / 8 and math.isnan(s20["success@25"])


def test_subtree_labels_floor_ancestry():
    ti, tj = np.array([5, 8]), np.array([3, 0])
    lab0 = subtree_labels(ti, tj, 0, 16, 16)
    assert lab0[3, 5] and lab0[0, 8] and lab0.sum() == 2
    lab2 = subtree_labels(ti, tj, 2, 4, 4)
    assert lab2[0, 1] and lab2[0, 2] and lab2.sum() == 2


def test_benchmark_main_grid_158_unique():
    import benchmark
    root = os.path.join(os.path.dirname(__file__), "..")
    grid = benchmark.load_grid(os.path.join(root, "configs", "benchmark-main.yaml"))
    runs = benchmark.expand(grid)
    names = [r["name"] for r in runs]
    assert len(names) == 158 and len(set(names)) == 158
    assert sum(r["encoder"] == "pixel" for r in runs) == 6
    assert "main-ppo-virchow2-lfull-s4" in names
