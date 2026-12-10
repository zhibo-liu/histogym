"""任务书 25-A：探针标签的几何（histogym.data.windows.subtree_positive / success_positions）。"""

import os

import numpy as np
import pytest

from histogym.data.windows import subtree_positive, success_positions, target_overlaps


def test_subtree_positive_center_rule():
    # 成功位置 (2.5, 0.5)：中心 (3, 1) → d=0 落在 tile (3, 1)；d=1 落在 (1, 0)；d=2 落在 (0, 0)
    sx, sy = np.array([2.5]), np.array([0.5])
    g0 = subtree_positive(sx, sy, 0, 8, 8)
    assert g0.sum() == 1 and g0[1, 3]
    g1 = subtree_positive(sx, sy, 1, 4, 4)
    assert g1.sum() == 1 and g1[0, 1]
    g2 = subtree_positive(sx, sy, 2, 2, 2)
    assert g2.sum() == 1 and g2[0, 0]
    # 越界的中心不报错、不标
    assert subtree_positive(np.array([9.5]), np.array([0.5]), 0, 8, 8).sum() == 0
    assert subtree_positive(np.array([]), np.array([]), 0, 4, 4).sum() == 0


ROOT = "data/camelyon16-mini32"
SLIDE = "tumor_075"


@pytest.mark.skipif(not os.path.exists(os.path.join(ROOT, f"{SLIDE}.tif")),
                    reason="camelyon16-mini32 not available")
def test_success_positions_match_overlap_threshold():
    from histogym.envs.histo_env import HistoEnv
    env = HistoEnv(os.path.join(ROOT, f"{SLIDE}.tif"), os.path.join(ROOT, f"{SLIDE}.xml"),
                   256, "/tmp/histo_probe_test", verbose=0, levels=5, target_offset=1,
                   tau=0.25)
    xs, ys, ov = target_overlaps(env)
    sx, sy = success_positions(env)
    assert len(sx) == int((ov >= 0.25).sum()) > 0
    # 半格坐标
    assert np.allclose(sx % 1, 0.5) and np.allclose(sy % 1, 0.5)
    env.close()
