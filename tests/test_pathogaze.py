"""任务书 33-A：PathoGaze 视口 → DeepZoom 网格的映射（合成数据，不读 data/pathogaze）。"""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import pathogaze_to_grid as pg  # noqa: E402

W0, H0 = 100_000, 60_000          # 合成切片（原图像素）
G = pg.dz_geometry(W0, H0)
Z_MAX = G["z_max"]                 # ceil(log2(1e5)) = 17


def test_geometry_matches_deepzoom_definition():
    assert Z_MAX == 17
    assert G["dims"][Z_MAX] == (W0, H0)
    assert G["tiles"][Z_MAX] == (math.ceil(W0 / 256), math.ceil(H0 / 256))
    assert G["tiles"][G["z_whole"]] == (1, 1)
    nx, ny = G["tiles"][G["z_init"]]
    assert (nx > 1 or ny > 1) and min(G["dims"][G["z_init"]]) > 256


@pytest.mark.parametrize("k", [0, 1, 2, 3, 5])
def test_viewport_256_2k_maps_to_zmax_minus_k(k):
    """屏幕宽 256 px 时 zoomScale = 256 / w：w = 256·2^k 的视口 → z = z_max − k。"""
    w = 256 * 2 ** k
    z, z_f = pg.equiv_level([256 / w], Z_MAX, G["z_init"] - 1)
    assert z[0] == Z_MAX - k and abs(z_f[0] - (Z_MAX - k)) < 1e-9


@pytest.mark.parametrize("k,ox,oy,h_mul", [(0, 0, 0, 1), (2, 3000, 1000, 1), (3, 513, 77, 0.6),
                                           (4, 12345, 6789, 1.3), (1, 255, 255, 2)])
def test_covered_tiles_count(k, ox, oy, h_mul):
    """覆盖 tile 数 = ceil(w/tile) × ceil(h/tile)（层 z 的像素）上下各差 1 以内。"""
    w = 256 * 2 ** k
    h = w * h_mul
    z, _ = pg.equiv_level([256 / w], Z_MAX, G["z_init"] - 1)
    cx, cy, xa, xb, ya, yb = pg.viewport_cells([ox], [oy], [w], [h], z, z, Z_MAX, (W0, H0),
                                               G["tiles"])
    s = 2 ** (Z_MAX - z[0])
    nx, ny = xb[0] - xa[0] + 1, yb[0] - ya[0] + 1
    assert abs(nx - math.ceil(w / s / 256)) <= 1 and abs(ny - math.ceil(h / s / 256)) <= 1
    assert xa[0] <= cx[0] <= xb[0] and ya[0] <= cy[0] <= yb[0]


def test_deeper_than_target_folds_to_ancestor():
    """z_max 的视口折算到 z_target = z_max − 1：覆盖矩形按 z_target 网格取。"""
    w = 1024
    z = np.array([Z_MAX])
    zc = np.array([Z_MAX - 1])
    _, _, xa, xb, ya, yb = pg.viewport_cells([2048], [2048], [w], [w], z, zc, Z_MAX, (W0, H0),
                                             G["tiles"])
    # z_target 层：x ∈ [1024, 1536) 像素 → tile 4、5
    assert (xa[0], xb[0], ya[0], yb[0]) == (4, 5, 4, 5)
    assert pg.rect_count(xa, xb, ya, yb)[0] == 4


def test_viewport_clipped_to_slide_and_level_clamped():
    # 初始全局视野：视口比切片大、左上角为负 → 裁到切片；zoom 很小 → 夹到 z_init − 1
    z, _ = pg.equiv_level([1e-4], Z_MAX, G["z_init"] - 1)
    assert z[0] == G["z_init"] - 1
    _, _, xa, xb, ya, yb = pg.viewport_cells([-50_000], [0], [300_000], [200_000], z, z, Z_MAX,
                                             (W0, H0), G["tiles"])
    nx, ny = G["tiles"][z[0]]
    assert (xa[0], xb[0], ya[0], yb[0]) == (0, nx - 1, 0, ny - 1)
    # 完全在切片外：空
    _, _, xa, xb, ya, yb = pg.viewport_cells([W0 + 10], [0], [500], [500], [Z_MAX], [Z_MAX - 1],
                                             Z_MAX, (W0, H0), G["tiles"])
    assert pg.rect_count(xa, xb, ya, yb)[0] == 0
