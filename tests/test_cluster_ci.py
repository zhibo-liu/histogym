"""v0.3.14（任务书 41）：按切片聚类的自助 CI——纯函数部分 + 与 37 版 CSV 的逐位核对（有数据才跑）。"""
import glob
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import paper_stats as P  # noqa: E402


def _plain_means(M, reps, rng):
    S, W = M.shape
    rows = np.arange(S)[None, :, None]
    idx = rng.integers(W, size=(reps, S, W))
    return M[rows, idx].mean(axis=(1, 2))


def test_cluster_equals_plain_when_one_window_per_slide():
    rng = np.random.default_rng(1)
    M = rng.random((3, 17))
    keys = [f"s{i}|5|w" for i in range(17)]
    sl = P.slide_ids(keys)
    a = P.cluster_means(M, sl, 200, np.random.default_rng(7))
    b = _plain_means(M, 200, np.random.default_rng(7))
    assert np.allclose(a, b)


def test_cluster_wider_when_windows_share_slides():
    rng = np.random.default_rng(2)
    slide_eff = rng.normal(0, 0.3, 10)
    M = np.clip(0.5 + np.repeat(slide_eff, 4)[None, :] + rng.normal(0, 0.05, (1, 40)), 0, 1)
    sl = np.repeat(np.arange(10), 4)
    c = P.cluster_means(M, sl, 4000, np.random.default_rng(0))
    p = _plain_means(M, 4000, np.random.default_rng(0))
    assert c.std() > 1.4 * p.std()


def test_cluster_rng_independent_of_main_rng():
    M = np.random.default_rng(3).random((2, 12))
    sl = P.slide_ids([f"s{i // 2}|5|{i}" for i in range(12)])
    P.CLUSTER["on"], P.CLUSTER["rng"] = False, None
    a = P.stats(M, 100, np.random.default_rng(0), slides=sl)
    P.CLUSTER["on"], P.CLUSTER["rng"] = True, np.random.default_rng(1)
    b = P.stats(M, 100, np.random.default_rng(0), slides=sl)
    P.CLUSTER["on"], P.CLUSTER["rng"] = False, None
    assert all(a[k] == b[k] for k in a) and "ci_lo_slide" in b


REF = "records/2026-10-14-paper-gaps/paper-ci-main.csv"


@pytest.mark.skipif(not glob.glob("runs/*tuned-A-lfull-s0") or not os.path.exists(REF),
                    reason="需要 runs/ 与 37 版 CSV")
def test_none_matches_37_csv_main(tmp_path, monkeypatch):
    """--cluster none（默认）的主表与 37 版 paper-ci-main.csv 逐位一致。"""
    import argparse
    import pandas as pd
    a = argparse.Namespace(main_grid="configs/benchmark-main.yaml", reps=10000, seed=0,
                           refs=["records/2026-10-14-paper-gaps/policies/*-c16val-L*.csv"])
    # v0.3.19（任务书 46）：il_groups 扫描全部 runs/*-{bc,dagger}-bfs-*，46 新增的 virchow2 × L2/4/6/8/9
    # IL run 会多出行并改变后续行的随机数流；37 版 CSV 没有这些档 → 只让它看到 37 版有的档
    orig = P.B.il_groups

    def il_37(grid, wt):
        return [(m, df) for m, df in orig(grid, wt)
                if not (m["encoder"] == "virchow2" and str(m["L"]) in ("2", "4", "6", "8", "9"))]
    monkeypatch.setattr(P.B, "il_groups", il_37)
    rng = np.random.default_rng(0)
    rows = P.main_table(a, rng, [])
    new = P.write(rows, str(tmp_path / "m.csv"))
    old = pd.read_csv(REF)
    got = pd.read_csv(tmp_path / "m.csv")
    pd.testing.assert_frame_equal(old, got)
