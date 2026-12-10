"""
任务书 26 §5.1（06 §15.4 G2）：`start="whole"` —— levels=None 时从整张切片的单块
缩略图 (z_whole, 0, 0) 起步；`start="legacy"`（默认）与 v0.2.8 逐位相同（四份黄金守着，
这里另测 legacy 的 reset 位置与 bound 未变）。

z_whole = max{z : dz.level_tiles[z] == (1, 1)}。任务书写的是 z_init − 1，但 tumor_001
在 tile 256 下 z_init − 1 仍是 1×2 块（长条切片），整张装进一块 tile 的是 z_init − 2；
这一偏离记在 26 报告 §5 与「待决策」。
"""

import os

import numpy as np
import pytest

from histogym.envs.histo_env import HistoEnv

IMG = "data/minicamelyon16/tumor_001.tif"
XML = "data/minicamelyon16/tumor_001.xml"
RESULT = "/tmp/histo_start_results"

pytestmark = pytest.mark.skipif(
    not (os.path.exists(IMG) and os.path.exists(XML)),
    reason="minicamelyon16 data not available",
)


def make_env(start, tile=256, offset=1, **kw):
    return HistoEnv(img_path=IMG, xml_path=XML, tile_size=tile, result_path=RESULT,
                    target_offset=offset, start=start, max_step=200, **kw)


def test_start_rejects_unknown():
    with pytest.raises(ValueError):
        make_env("center")


@pytest.mark.parametrize("tile,offset", [(256, 1), (128, 0)])
def test_whole_reset_and_zoom(tile, offset):
    e = make_env("whole", tile, offset)
    _, info = e.reset(seed=0)
    zw = e.z_whole
    assert e.dz.level_tiles[zw] == (1, 1)
    assert zw <= e.STATE_D - 1
    assert all(e.dz.level_tiles[z] != (1, 1) for z in range(zw + 1, len(e.dz.level_tiles)))
    assert tuple(info["pos"]) == (zw, 0, 0) and e.window == (zw, 0, 0)
    np.testing.assert_allclose(e._pos_vec(), [0.0, 0.0, 0.0])
    # ZOOM_IN 一次：半格落点 (zw+1, 0.5, 0.5)，按该层 bound 夹（单列层 bound = 0）
    _, _, _, _, info = e.step(e.ZOOM_IN)
    z1, x1, y1 = info["pos"]
    bx, by = e.bound[zw + 1]
    assert z1 == zw + 1
    assert x1 == min(0.5, bx) and y1 == min(0.5, by)
    assert bx >= 0 and by >= 0
    # ZOOM_OUT 回到 zw（上界 = 窗口根层），再 ZOOM_OUT 是 no-op
    _, _, _, _, info = e.step(e.ZOOM_OUT)
    assert info["pos"][0] == zw and info["pos"][1] >= 0 and info["pos"][2] >= 0
    _, _, _, _, info = e.step(e.ZOOM_OUT)
    assert info["pos"][0] == zw
    # 一路 ZOOM_IN 到 z_target，z_norm = 1；L_full = z_target − z_whole + 1
    for _ in range(e.z_target - zw + 2):
        _, _, term, _, info = e.step(e.ZOOM_IN)
        if term:
            break
    assert info["pos"][0] == e.z_target
    assert e._pos_vec()[0] == pytest.approx(1.0)
    e.close()


def test_whole_zoom_in_half_cell_when_root_is_z_init_minus_1():
    """z_whole = z_init − 1 时 ZOOM_IN 一次 = (z_init, 0.5, 0.5)（任务书 §5.1 的单测原文；
    z_init 层只有 2 块且右下不满时按 bound 夹）。
    tumor_001 没有这种情形；用 c16 的 test_001（tile 256 下 z_init − 1 = 1×1）。"""
    img, xml = "data/camelyon16-full/test_001.tif", "data/camelyon16-full/test_001.xml"
    if not (os.path.exists(img) and os.path.exists(xml)):
        pytest.skip("camelyon16-full not available")
    e = HistoEnv(img, xml, 256, RESULT, target_offset=1, start="whole")
    assert e.z_whole == e.STATE_D - 1
    e.reset(seed=0)
    assert tuple(e.agent_pos) == (e.STATE_D - 1, 0, 0)
    _, _, _, _, info = e.step(e.ZOOM_IN)
    # 半格 (0.5, 0.5)，按 z_init 层的分数上界夹（test_001 右下 tile 不满：bound < 0.5）
    bx, by = e.bound[e.STATE_D]
    assert tuple(info["pos"]) == (e.STATE_D, min(0.5, bx), min(0.5, by))
    e.close()


@pytest.mark.parametrize("tile,offset", [(256, 1), (128, 0)])
def test_legacy_unchanged(tile, offset):
    e = make_env("legacy", tile, offset)
    d = make_env("legacy", tile, offset)   # 不传 start 的默认也是 legacy
    assert d.start == "legacy"
    _, info = e.reset(seed=0)
    assert tuple(info["pos"]) == (e.STATE_D, 0, 0)
    # z ≥ z_init 的 bound 未被新的「夹到 0」改动（两个方向都 ≥ 2 块）
    for z in range(e.STATE_D, len(e.dz.level_tiles)):
        assert e.bound[z][0] > 0 and e.bound[z][1] > 0
    e.close()
    d.close()


def test_numeric_levels_ignore_start():
    a = make_env("whole", levels=5)
    b = make_env("legacy", levels=5)
    assert a.window == b.window == (a.z_target - 4, 0, 0)
    a.close()
    b.close()


def test_whole_allows_window_root_below_z_init():
    """start=whole 时 L 大到 z_s < z_init 不再夹到 z_init（L=9/10 的难度曲线要用），
    只在 z_s < z_whole 时夹到 z_whole；legacy 仍夹到 z_init。"""
    e = make_env("whole")
    L_full = e.z_target - e.z_whole + 1
    L = e.z_target - e.STATE_D + 2          # z_s = z_init − 1
    if L > L_full:
        pytest.skip("z_whole == z_init - 1 already equals full")
    e.levels = L
    assert e._z_s() == e.STATE_D - 1
    e.levels = L_full + 3
    with pytest.warns(UserWarning):
        assert e._z_s() == e.z_whole
    l = make_env("legacy")
    l.levels = L
    with pytest.warns(UserWarning):
        assert l._z_s() == l.STATE_D
    e.close()
    l.close()


def test_whole_single_column_layers_never_negative():
    """z < z_init 的层可能只有一列 / 一行 tile 且不满 T：贴边往回拉不许拉成负数
    （v0.3.0 修前 RIGHT 会到 x = −0.25，再 DOWN 贴边解码 get_tile 地址非法）。"""
    e = make_env("whole")
    e.reset(seed=0)
    zw = e.z_whole
    for seq in ([3, 1, 3, 1, 4, 3, 1, 3, 1, 1, 3], [4, 3, 3, 1, 1, 1, 5, 3, 1, 4, 1, 3]):
        e.reset(seed=0)
        for a in seq:
            _, _, _, _, info = e.step(a)
            z, x, y = info["pos"]
            assert x >= 0 and y >= 0, info["pos"]
            if z < e.STATE_D:
                n_x, n_y = e.dz.level_tiles[z]
                assert x <= max(n_x - 1, 0) and y <= max(n_y - 1, 0)
    e.close()
