"""v0.3.13（任务书 40-C）：`zoom_children` 选项。

- `zoom_children=4`：动作空间 Discrete(10)，afterstate = 当前 tile + 九个落点 = (10, D)；
  BFS 最短路 = L − 1 次放大（窗口根是整数位置，每层选对子格即可）
- `zoom_children=1`（默认）：与 v0.3.12 逐位一致——显式传 1 与不传相同；38-A 的
  eval-final 记录（39 用的同一批）按动作重放，位置 / 回报 / 成败 / tiles_observed 逐位相同

前两条要 data/camelyon16-mini32 + resnet50 缓存；重放要 data/camelyon16-full + virchow2 缓存，
缺了 skip。
"""

import json
import os
import sys

import numpy as np
import pytest

from histogym.data.windows import load_windows_csv
from histogym.envs.histo_env import HistoEnv
from histogym.policies import BFSPolicy

ROOT = "data/camelyon16-mini32"
SLIDE = "tumor_075"
IMG = os.path.join(ROOT, f"{SLIDE}.tif")
XML = os.path.join(ROOT, f"{SLIDE}.xml")
FEATURE_ROOT = "~/data/features/historl"
H5 = os.path.join(os.path.expanduser(FEATURE_ROOT), "resnet50-t256-o1", f"{SLIDE}.h5")
WINDOWS = "splits/mini32-solvable.csv"
RESULT = "/tmp/histo_zoom_children_results"
REPLAY = os.path.join(os.path.dirname(__file__), "golden", "zoom1-replay-v0.3.12.json")

need_mini = pytest.mark.skipif(
    not (os.path.exists(IMG) and os.path.exists(XML) and os.path.exists(H5)),
    reason="camelyon16-mini32 / resnet50 cache not available")


def _make(levels=5, **kw):
    kw.setdefault("obs_context", "afterstate")
    kw.setdefault("start", "whole")
    return HistoEnv(img_path=IMG, xml_path=XML, tile_size=256, result_path=RESULT,
                    levels=levels, target_offset=1, obs_mode="feature",
                    feature_root=FEATURE_ROOT, encoder="resnet50", tau=0.25,
                    labels={SLIDE: "macro"}, **kw)


def test_zoom_children_rejects_other_values():
    with pytest.raises(ValueError):
        HistoEnv(zoom_children=2)


@need_mini
def test_zoom4_spaces_and_afterstate_10xD():
    e = _make(zoom_children=4)
    assert e.zoom_children == 4 and e.action_set == "quad"
    assert e.action_space.n == 10
    assert (e.ZOOM_INS, e.ZOOM_OUT, e.STAY) == ((4, 5, 6, 7), 8, 9)
    D = e.observation_space["feature"].shape[0]
    w = load_windows_csv(WINDOWS)[SLIDE][5][0]
    obs, _ = e.reset(seed=0, options={"window": w})
    rng = np.random.default_rng(0)
    for _ in range(25):
        after = np.concatenate([obs["feature"], obs["context"]]).reshape(-1, D)
        assert after.shape == (10, D)
        np.testing.assert_array_equal(after[0], e.feature_store.get(SLIDE, *e.agent_pos))
        for a in range(9):
            nz, nx, ny = e.transition(list(e.agent_pos), a)
            np.testing.assert_array_equal(after[1 + a], e.feature_store.get(SLIDE, nz, nx, ny))
        obs, _, term, trunc, _ = e.step(int(rng.integers(10)))
        if term or trunc:
            obs, _ = e.reset(seed=0, options={"window": w})
    e.close()


@need_mini
@pytest.mark.parametrize("levels", [3, 5])
def test_zoom4_bfs_shortest_is_L_minus_1(levels):
    wins = load_windows_csv(WINDOWS)[SLIDE][levels]
    solved = 0
    for w in wins[:4]:
        e = _make(levels=levels, zoom_children=4, obs_context=None)
        e.reset(seed=0, options={"window": w})
        plan = BFSPolicy(e).search()
        if plan is None:                   # quad 的成功位置在整数网格上，少数窗口不可解
            e.close()
            continue
        assert len(plan) == levels - 1, (w, plan)
        assert all(a in e.ZOOM_INS for a in plan)
        for a in plan:
            _, _, term, _, info = e.step(a)
        assert term and info["is_success"]
        solved += 1
        e.close()
    assert solved >= 1


@need_mini
def test_zoom1_explicit_equals_default():
    a, b = _make(), _make(zoom_children=1)
    assert a.zoom_children == b.zoom_children == 1
    assert a.action_space.n == b.action_space.n == 7
    w = load_windows_csv(WINDOWS)[SLIDE][5][0]
    oa, _ = a.reset(seed=0, options={"window": w})
    ob, _ = b.reset(seed=0, options={"window": w})
    rng = np.random.default_rng(1)
    for _ in range(40):
        act = int(rng.integers(7))
        ra, rb = a.step(act), b.step(act)
        for k in ("feature", "context", "pos"):
            np.testing.assert_array_equal(ra[0][k], rb[0][k])
        assert ra[1:4] == rb[1:4] and ra[4]["pos"] == rb[4]["pos"]
        if ra[2] or ra[3]:
            a.reset(seed=0, options={"window": w})
            b.reset(seed=0, options={"window": w})
    a.close()
    b.close()


def _replay_ready():
    if not os.path.exists(REPLAY):
        return False
    with open(REPLAY) as f:
        cases = json.load(f)["cases"]
    for c in cases:
        cfg = c["config"]
        if not os.path.isdir(cfg["data_root"]):
            return False
        d = os.path.join(os.path.expanduser(cfg["feature_root"]), f"{cfg['encoder']}-t256-o1")
        if not os.path.isdir(d):
            return False
    return True


@pytest.mark.skipif(not _replay_ready(), reason="camelyon16-full / virchow2 cache not available")
def test_zoom1_replay_matches_v0312_records():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
    from eval_model import build_eval_env
    with open(REPLAY) as f:
        cases = json.load(f)["cases"]
    for c in cases:
        cfg = dict(c["config"], zoom_children=1)
        env, _ = build_eval_env(cfg, "val", cfg["eval_windows"])
        assert env.zoom_children == 1 and env.action_space.n == 7
        for ep in c["episodes"]:
            w = tuple(int(v) for v in ep["window"].split())
            env.reset(options={"slide": ep["slide"], "window": w})
            pos = [tuple(env.agent_pos)]
            ret, info = 0.0, None
            for a in ep["actions"].split():
                _, r, term, trunc, info = env.step(int(a))
                ret += float(r)
                pos.append(tuple(info["pos"]))
            got = ";".join("%d,%g,%g" % tuple(p) for p in pos)
            assert got == ep["positions"], (c["run"], ep["slide"], ep["mode"])
            assert round(ret, 6) == ep["return"]
            assert int(info["is_success"]) == ep["success"]
            assert int(info["tiles_observed"]) == ep["tiles_observed"]
        env.close()
