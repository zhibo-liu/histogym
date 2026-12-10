"""
`check_overlap` 固定坐标单元测试，不经过 env 的随机游走。

v0.2.0 已修 `get_tile_box()` 的坐标 bug（之前 tile 左上角按默认 256 换算），
这里验证修复：tile 坐标 = 像素坐标 / TILE_SIZE，box 放在多边形内部点上必命中。
另有一个不依赖数据的合成用例验证并集语义（docs/04-env-diagnosis.md §2.2、§2.5）。
"""

import os

import pytest

from histogym.envs.histo_env import HistoEnv

IMG = "data/minicamelyon16/tumor_001.tif"
XML = "data/minicamelyon16/tumor_001.xml"
RESULT = "/tmp/histo_check_overlap_results"
TILE_SIZE = 128

pytestmark = pytest.mark.skipif(
    not (os.path.exists(IMG) and os.path.exists(XML)),
    reason="minicamelyon16 data not available",
)


@pytest.fixture
def env():
    e = HistoEnv(img_path=IMG, xml_path=XML, tile_size=TILE_SIZE, result_path=RESULT)
    yield e
    e.close()


def test_check_overlap_hit(env):
    from histogym.utils import coordination as Coor

    z_max = len(env.dz.level_tiles) - 1
    assert z_max == 18

    seg = env.segment_dz_all[z_max]
    # representative_point() 保证在多边形内部（凹多边形的 centroid 可能在外面）
    cx, cy = seg[0].representative_point().coords[0]
    x_tile, y_tile = (cx - TILE_SIZE / 2) / TILE_SIZE, (cy - TILE_SIZE / 2) / TILE_SIZE

    if_overlap, overlap_seg_index, ratio = Coor.check_overlap(seg, x_tile, y_tile, TILE_SIZE)

    assert if_overlap is True
    assert overlap_seg_index == 0
    assert 0 < ratio <= 1


def test_check_overlap_miss(env):
    from histogym.utils import coordination as Coor

    z_max = len(env.dz.level_tiles) - 1
    seg = env.segment_dz_all[z_max]

    maxx_all = max(s.bounds[2] for s in seg)
    x_tile = (maxx_all + 10 * TILE_SIZE) / TILE_SIZE
    y_tile = 0

    result = Coor.check_overlap(seg, x_tile, y_tile, TILE_SIZE)

    assert result == (False, None, 0)


def test_check_overlap_union_synthetic():
    """不加载 slide：两个多边形各盖 box(0,0,128,128) 的 1/4，并集语义 → 0.5（旧语义 0.25）。"""
    from shapely.geometry import box as Box

    from histogym.utils.coordination import check_overlap

    segs = [Box(0, 0, 64, 64), Box(64, 64, 128, 128)]
    if_overlap, idx, ratio = check_overlap(segs, 0, 0, 128)
    assert if_overlap is True
    assert idx == 0
    assert abs(ratio - 0.5) < 1e-9
