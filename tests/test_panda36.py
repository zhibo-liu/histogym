"""
任务书 36（v0.3.10，PANDA 第二器官子集）：mask → 多边形 → ASAP XML 的往返、
按癌区面积比例分档、`tau_by_class` 接受任意类名。全部用合成数据，不依赖 data/panda。
"""

import importlib.util
import os

import numpy as np
from shapely.geometry import Polygon
from shapely.ops import unary_union

from histogym.utils.coordination import parse_xml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(name):
    spec = importlib.util.spec_from_file_location(
        name, os.path.join(ROOT, "scripts", f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_mask_to_xml_roundtrip(tmp_path):
    """两个癌区 + 一个小于面积阈值的点 + 一个洞 → 2 个多边形，面积误差 < 5%（洞被填上）。"""
    pm = _load("panda_masks_to_xml")
    mask_mpp, scale = 1.94, 4.0
    red = np.ones((200, 200), np.uint8)              # 1 = 间质（组织）
    red[20:80, 20:90] = 3
    red[40:60, 40:60] = 2                            # 洞：良性上皮
    red[120:180, 100:170] = 5
    red[100:103, 10:13] = 4                          # 9 px ≈ 3e-5 mm²，远小于 0.01 mm²
    cancer = pm.CANCER_RULE["radboud"](red)
    polygons, info = pm.mask_to_polygons(cancer, mask_mpp, (scale, scale))
    assert len(polygons) == 2 and info["n_components"] == 2
    assert info["n_components_raw"] == 3
    xml = str(tmp_path / "synthetic.xml")
    pm.write_asap_xml(xml, polygons)
    segments = parse_xml(xml)
    assert len(segments) == 2
    area = unary_union([Polygon(s) for s in segments]).area / scale ** 2
    expected = 60 * 70 * 2                           # 两个癌区，洞填上
    assert abs(area - expected) / expected < 0.05
    # 坐标是 level-0 的：第一个癌区的外接框 ≈ [80, 360] × [80, 320]
    xs = [x for s in segments for x, _ in s]
    assert min(xs) >= 20 * scale - scale and max(xs) <= 170 * scale + scale


def test_tier_boundaries_and_tertile_fallback():
    ms = _load("make_split")
    cuts = ms.DATASETS["panda"]["cuts"]
    assert cuts == (0.01, 0.05) and ms.DATASETS["panda"]["tiers"] == ("lo", "mid", "hi")
    assert [ms.tier_of(f, cuts) for f in (0.0, 0.00999, 0.01, 0.03, 0.05, 0.0501, 1.0)] \
        == [0, 0, 1, 1, 1, 2, 2]
    # 三档都够 → 用默认切点
    fracs = [0.005] * 5 + [0.03] * 5 + [0.5] * 5
    assert ms.tier_cuts(fracs, cuts, 5) == (cuts, False)
    # lo 档不够 → 三分位；三档各 1/3
    fracs = [i / 100 for i in range(1, 91)]
    new, fallback = ms.tier_cuts(fracs, cuts, 20)
    assert fallback
    n = [sum(ms.tier_of(f, new) == k for f in fracs) for k in range(3)]
    assert n == [30, 30, 30]
    # 分层抽取：总数对、按比例
    import random
    got = ms.stratified_take({1: [f"a{i}" for i in range(60)], 2: [f"b{i}" for i in range(30)]},
                             30, random.Random(0))
    assert len(got) == 30 and sum(g == 1 for g, _ in got) == 20


def test_tau_by_class_accepts_panda_tiers():
    """`TAU_CLASSES` 放开后 lo / mid / hi 能构造 env，τ 按 slide 的档取。"""
    import pytest
    from histogym.envs.histo_env import HistoEnv
    img = os.path.join(ROOT, "data/minicamelyon16/tumor_001.tif")
    if not os.path.exists(img):
        pytest.skip("debug slide not available")
    env = HistoEnv(img_path=img, xml_path=img[:-4] + ".xml", tile_size=128, result_path=None,
                   tau_by_class={"lo": 0.05, "mid": 0.1, "hi": 0.5},
                   labels={"tumor_001": "lo"})
    assert env.tau == 0.05
    env.close()
