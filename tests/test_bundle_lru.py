"""
任务书 26-D：OpenSlide 句柄 LRU（bundle_cache，06 §12）与 `_edge_tile_size` 缓存。

- 同时打开的句柄 ≤ bundle_cache，淘汰的句柄已 close；被淘汰的切片再用时重开，
  轨迹 / 观测与不淘汰（bundle_cache 大）逐位相同。
- `_edge_tile_size` 缓存命中后不再解码；随机轨迹的位置与「不缓存」逐位相同。
- 两种构造入口（slides= 与 img_path/xml_path）等价。
"""

import csv
import hashlib
import os

import numpy as np
import pytest

from histogym.envs.histo_env import HistoEnv

IMG = "data/minicamelyon16/tumor_001.tif"
XML = "data/minicamelyon16/tumor_001.xml"
ROOT = "data/camelyon16-mini32"
RESULT = "/tmp/histo_lru_results"

pytestmark = pytest.mark.skipif(
    not (os.path.exists(IMG) and os.path.isdir(ROOT)), reason="data not available")


def _slides(n):
    rows = [r for r in csv.DictReader(open("splits/mini32.csv"))][:n]
    return [(f"{ROOT}/{r['slide']}.tif", f"{ROOT}/{r['slide']}.xml") for r in rows]


def _rollout(env, n_eps=6, n_steps=25, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    env.reset(seed=seed)
    for ep in range(n_eps):
        obs, info = env.reset()
        out.append((info["slide"], tuple(info["pos"]),
                    hashlib.sha256(obs["image"].tobytes()).hexdigest()))
        for _ in range(n_steps):
            obs, r, term, trunc, info = env.step(int(rng.integers(7)))
            out.append((tuple(info["pos"]), round(r, 9),
                        hashlib.sha256(obs["image"].tobytes()).hexdigest()))
            if term or trunc:
                break
    return out


def test_lru_limits_open_handles_and_is_transparent():
    slides = _slides(4)
    small = HistoEnv(slides=slides, tile_size=256, result_path=RESULT, target_offset=1,
                     levels=5, bundle_cache=2)
    big = HistoEnv(slides=slides, tile_size=256, result_path=RESULT, target_offset=1,
                   levels=5, bundle_cache=16)
    assert _rollout(small) == _rollout(big)
    assert len(small._open_slides) <= 2
    closed = [b["slide"] for p, b in small._bundles.items() if p not in small._open_slides]
    assert all(not h.is_open for h in closed)
    assert len(small._bundles) == len({p for p, _ in slides if p in small._bundles})
    # 被淘汰的切片再用：重开句柄，几何不重建
    for i in range(len(slides)):
        small._use_slide(i)
        small._get_image()
    assert len(small._open_slides) <= 2
    assert max(b["slide"].n_opens for b in small._bundles.values()) >= 2
    small.close()
    big.close()


def test_bundle_cache_validation():
    with pytest.raises(ValueError):
        HistoEnv(IMG, XML, 128, RESULT, bundle_cache=0)
    with pytest.raises(ValueError):
        HistoEnv(tile_size=128, result_path=RESULT)


def test_two_entry_points_equivalent():
    a = HistoEnv(IMG, XML, 128, RESULT)
    b = HistoEnv(slides=[(IMG, XML)], tile_size=128, result_path=RESULT)
    a.action_space.seed(0)
    assert _rollout(a) == _rollout(b)
    a.close()
    b.close()


class _NoStore(dict):
    def __setitem__(self, k, v):
        pass


def test_edge_cache_no_decode_after_warm_and_bitwise():
    """L=None 下一路贴右 / 下边走（贴边分支），缓存与不缓存位置逐位相同；
    第二遍整条轨迹 get_tile 次数 = 0。"""
    def run(env):
        env.reset(seed=0)
        path = []
        seq = [4, 4, 4] + [3] * 40 + [1] * 60 + [2, 3, 0, 1] * 5 + [4, 3, 3, 1, 1, 5, 3, 1]
        for a in seq:
            _, _, term, trunc, info = env.step(a)
            path.append(tuple(info["pos"]))
        return path

    cached = HistoEnv(IMG, XML, 256, RESULT, target_offset=1, max_step=10 ** 6, tau=1.1)
    plain = HistoEnv(IMG, XML, 256, RESULT, target_offset=1, max_step=10 ** 6, tau=1.1)
    plain._edge_cache = _NoStore()
    # 只数运动学（_edge_tile_size）的解码：pixel 观测本身每步要解一张，先换成常量
    blank = np.zeros((3, 256, 256), dtype=np.uint8)
    for e in (cached, plain):
        e._get_image = lambda: blank
    p1 = run(cached)
    assert p1 == run(plain)
    assert len(cached._edge_cache) > 0

    calls = {"n": 0}
    dz = cached.dz
    orig = dz.get_tile

    def counting(level, address):
        calls["n"] += 1
        return orig(level, address)

    dz.get_tile = counting
    assert run(cached) == p1
    assert calls["n"] == 0
    cached.close()
    plain.close()


def test_overlap_memo_bitwise():
    """_compute_reward 按 (z, x, y) 记忆 check_overlap（26-D）：与不记忆逐位相同。"""
    a = HistoEnv(IMG, XML, 256, RESULT, target_offset=1, start="whole", max_step=10 ** 6)
    b = HistoEnv(IMG, XML, 256, RESULT, target_offset=1, start="whole", max_step=10 ** 6)
    b.OVERLAP_MEMO = 0
    blank = np.zeros((3, 256, 256), dtype=np.uint8)
    out = []
    for e in (a, b):
        e._get_image = lambda: blank
        e.action_space.seed(3)
        e.reset(seed=3)
        tr = []
        for _ in range(600):
            _, r, term, trunc, info = e.step(int(e.action_space.sample()))
            tr.append((tuple(info["pos"]), r, info["overlap"], info["shaping"]))
            if term or trunc:
                e.reset()
        out.append(tr)
    assert out[0] == out[1]
    assert len(a._overlap_memo) > 0 and len(b._overlap_memo) == 0
    a.close()
    b.close()
