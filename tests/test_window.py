"""
窗口语义（06 §3.1 / §3.2，任务书 21-C）：`levels` = 窗口跨的层数 L。

参数化 L ∈ {3, 5, 7, None} × tumor_001：check_env、一路 ZOOM_IN / RIGHT / ZOOM_OUT
的边界、pos 归一化按窗口；另测 reset 的窗口来源（options > eval_windows > windows_csv）。
"""

import csv
import os

import numpy as np
import pytest
from stable_baselines3.common.env_checker import check_env

from histogym.data.windows import WINDOW_COLUMNS, load_windows_csv
from histogym.envs.histo_env import HistoEnv

IMG = "data/minicamelyon16/tumor_001.tif"
XML = "data/minicamelyon16/tumor_001.xml"
NAME = "tumor_001"
TILE = 128
RESULT = "/tmp/histo_window_results"
LEVELS = [3, 5, 7, None]

pytestmark = pytest.mark.skipif(
    not (os.path.exists(IMG) and os.path.exists(XML)),
    reason="minicamelyon16 data not available",
)


def make_env(levels, **kw):
    kw.setdefault("max_step", 200)
    return HistoEnv(img_path=IMG, xml_path=XML, tile_size=TILE, result_path=RESULT,
                    levels=levels, tau=0.25, **kw)


@pytest.mark.parametrize("levels", LEVELS)
def test_window_check_env_and_z_s(levels):
    e = make_env(levels)
    check_env(e, warn=True)
    _, info = e.reset(seed=0)
    z_max = len(e.dz.level_tiles) - 1
    assert e.z_target == info["z_target"] == z_max        # target_offset = 0
    if levels is None:
        assert e.window == (e.STATE_D, 0, 0)              # 整张切片
    else:
        assert e.window == (e.z_target - levels + 1, 0, 0)
    assert info["window"] == e.window and info["levels"] == levels
    assert tuple(info["pos"]) == e.window
    e.close()


@pytest.mark.parametrize("levels", LEVELS)
def test_zoom_in_stops_at_z_target(levels):
    """一路 ZOOM_IN 停在 z_target，且 z_norm == 1。"""
    e = make_env(levels)
    obs, _ = e.reset(seed=0)
    for _ in range(e.z_target - e.window[0] + 3):
        obs, _, term, trunc, info = e.step(e.ZOOM_IN)
        assert info["pos"][0] <= e.z_target
        if term:
            break
    if not term:
        assert info["pos"][0] == e.z_target
        assert np.isclose(obs["pos"][0], 1.0)
    e.close()


@pytest.mark.parametrize("levels", LEVELS)
def test_right_stops_at_window_bound(levels):
    """zoom in 两层后一路 RIGHT：停在窗口右界（整张时 = 该层的分数右界）。"""
    e = make_env(levels, reward_mode="sparse")
    e.reset(seed=0)
    for _ in range(2):
        e.step(e.ZOOM_IN)
    z = e.agent_pos[0]
    x_hi = e._window_range(z, frac=True)[1]
    for _ in range(2 ** (z - e.window[0]) + 4):
        _, _, term, _, info = e.step(e.RIGHT)
        if term:
            break
    assert info["pos"][0] == z
    assert info["pos"][1] == pytest.approx(x_hi)
    assert e._pos_vec()[1] == pytest.approx(1.0, abs=1e-6)
    e.close()


@pytest.mark.parametrize("levels", LEVELS)
def test_zoom_out_stops_at_z_s(levels):
    """zoom in 两层后一路 ZOOM_OUT：回到窗口根 (z_s, x0, y0) 后不再变。"""
    e = make_env(levels, reward_mode="sparse")
    e.reset(seed=0)
    for _ in range(2):
        e.step(e.ZOOM_IN)
    for _ in range(6):
        _, _, term, _, info = e.step(e.ZOOM_OUT)
        if term:
            break
    assert tuple(info["pos"]) == e.window
    assert e._pos_vec()[0] == pytest.approx(0.0)
    e.close()


def test_levels_none_is_whole_slide():
    e = make_env(None)
    e.reset(seed=0)
    assert e.window == (e.STATE_D, 0, 0)
    z = e.agent_pos[0]
    n_x, n_y = e.dz.level_tiles[z]
    assert e._window_range(z) == (0, n_x - 1, 0, n_y - 1)
    assert e._window_range(z, frac=True)[1] == e.bound[z][0]
    e.close()


def test_window_option_and_range():
    """reset(options={"window": ...}) 指定窗口；窗口范围 = [x0·2^k, (x0+1)·2^k − 1]。"""
    e = make_env(5, reward_mode="sparse")
    z_s = e.z_target - 4
    _, info = e.reset(seed=0, options={"window": (z_s, 1, 2)})
    assert e.window == (z_s, 1, 2) and tuple(info["pos"]) == (z_s, 1, 2)
    x_lo, x_hi, y_lo, y_hi = e._window_range(z_s + 2)
    assert (x_lo, x_hi, y_lo, y_hi) == (4, 7, 8, 11)
    # 窗口根上 LEFT / UP / ZOOM_OUT 都不出窗口
    for a in (e.LEFT, e.UP, e.ZOOM_OUT):
        _, _, _, _, info = e.step(a)
        assert tuple(info["pos"]) == (z_s, 1, 2)
    with pytest.raises(ValueError):
        e.reset(options={"window": (z_s + 1, 0, 0)})       # z_s 对不上 levels
    with pytest.raises(ValueError):
        e.reset(options={"window": (z_s, 10 ** 6, 0)})     # 出格
    e.close()


def _write_windows(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=WINDOW_COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in WINDOW_COLUMNS})


def test_windows_csv_sampling_and_eval_round_robin(tmp_path):
    e0 = make_env(5)
    z_s = e0.z_target - 4
    e0.close()
    ws = [(z_s, 1, 1), (z_s, 2, 2), (z_s, 3, 1)]
    p = tmp_path / "solvable.csv"
    _write_windows(p, [{"slide": NAME, "label": "macro", "levels": 5,
                        "z_s": w[0], "x0": w[1], "y0": w[2], "bfs_steps": 7} for w in ws])
    assert load_windows_csv(p)[NAME][5] == ws

    e = make_env(5, windows_csv=str(p))
    seen = {e.reset(seed=0)[1]["window"]}
    for _ in range(20):
        seen.add(e.reset()[1]["window"])
    assert seen <= set(ws) and len(seen) > 1
    e.close()

    e = make_env(5, eval_windows=str(p))
    got = [e.reset()[1]["window"] for _ in range(5)]
    assert got == ws + ws[:2]          # 按表轮询
    e.close()


def test_windows_csv_missing_slide_falls_back_and_warns(tmp_path):
    p = tmp_path / "solvable.csv"
    _write_windows(p, [{"slide": "other_slide", "levels": 5, "z_s": 1, "x0": 0, "y0": 0}])
    e = make_env(5, windows_csv=str(p))
    with pytest.warns(UserWarning, match="可解窗口"):
        _, info = e.reset(seed=0)
    assert info["window"] == (e.z_target - 4, 0, 0)
    e.close()
