"""任务书 42-B：test_104 DAgger 轨迹展开后 first_seen 计数 = 记录里的 tiles_observed（验收 ①）。
合成部分（geom_rect）不读数据；真实数据部分缺文件时 skip。"""
import math
import os
import sys

import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import export_four_readers as ef  # noqa: E402


def test_geom_rect_clips_to_thumb():
    geo = {"thumb_w": 100, "thumb_h": 200, "tile_edge_thumb_px": {"15": 40.0}}
    assert ef.geom_rect(geo, 15, 1, 2) == (40.0, 80.0, 80.0, 120.0)
    assert ef.geom_rect(geo, 15, 2, 4) == (80.0, 160.0, 100.0, 200.0)


def test_mag():
    assert ef.mag_of(17, 17) == 20.0
    assert ef.mag_of(15, 17) == 5.0


NEEDED = [ef.TRAJ["dagger"][0], ef.TRAJ["dagger"][1], "data/camelyon16-full/test_104.tif"]


@pytest.mark.skipif(not all(os.path.exists(os.path.join(ROOT, p)) for p in NEEDED),
                    reason="需要 results/traj35 与 data/camelyon16-full")
def test_dagger_test104_first_seen_matches_record():
    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        env = ef.reset_env("test_104")
        jl, cs = ef.TRAJ["dagger"]
        tr = ef.load_jsonl(jl, "test_104")
        seen, n = set(), 0
        for _, _, t in ef.events_for("dagger", tr, env):
            if t not in seen:
                n += 1
                seen.add(t)
        assert n == ef.record_observed(cs, "test_104", mode="det", rep=0) == 69
        z, x, y = ef.tile_of(tr["positions"][-1])
        assert tr["success"] and z == env.z_target and math.isfinite(x)
    finally:
        os.chdir(cwd)
