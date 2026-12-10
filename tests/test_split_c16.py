"""
任务书 26-A：c16 全量与 c17-eval 划分的完整性（06 §8、§14.4 D6）。

名单无重复、每张有 tif 与 xml（软链接目录里）、类别合法、c16 train / val 张数在
06 §8 的预期 ±10 内、c17-eval 每中心 8 张、`SlideDataset.from_csv` 对 `test_NNN`
能取到类别。
"""

import csv
import os
from collections import Counter

import pytest

from histogym.data.slide_dataset import SlideDataset, read_split_csv

CLASSES = {"macro", "micro", "itc"}
SETS = {"c16": ("splits/c16.csv", "data/camelyon16-full"),
        "c17-eval": ("splits/c17-eval.csv", "data/camelyon17-eval")}


def _rows(set_name):
    path, root = SETS[set_name]
    if not (os.path.exists(path) and os.path.isdir(root)):
        pytest.skip(f"{set_name} split / data not available")
    with open(path, newline="") as f:
        return list(csv.DictReader(f)), root


@pytest.mark.parametrize("set_name", sorted(SETS))
def test_split_integrity(set_name):
    rows, root = _rows(set_name)
    assert list(rows[0].keys()) == ["slide", "source_name", "split", "class", "center"]
    names = [r["slide"] for r in rows]
    assert len(names) == len(set(names)), "duplicate slides"
    for r in rows:
        assert r["class"] in CLASSES, r
        assert r["split"] in ("train", "val"), r
        for ext in ("tif", "xml"):
            p = os.path.join(root, f"{r['slide']}.{ext}")
            assert os.path.exists(p), f"missing {p}"


def test_c16_sizes_and_labels():
    rows, root = _rows("c16")
    n = Counter(r["split"] for r in rows)
    assert abs(n["train"] - 98) <= 10 and abs(n["val"] - 48) <= 10, n
    assert all(r["center"] == "c16" for r in rows)
    assert all(r["slide"].startswith("test_") for r in rows if r["split"] == "val")
    assert not any(r["slide"].startswith("test_") for r in rows if r["split"] == "train")
    val = SlideDataset.from_csv(root, "splits/c16.csv", "val")
    assert all(val.label(nm) in CLASSES for nm in val.names)
    assert read_split_csv("splits/c16.csv")[0]["label"] in CLASSES


def test_c17_eval_per_center():
    rows, _ = _rows("c17-eval")
    per = Counter(r["center"] for r in rows)
    assert len(rows) == 40, len(rows)
    assert sorted(per) == [f"c17-{k}" for k in range(5)]
    assert all(v == 8 for v in per.values()), per
    assert all(r["split"] == "val" for r in rows)
    # 每中心每类至少 1 张（该中心有这一类时）
    for c in per:
        assert len({r["class"] for r in rows if r["center"] == c}) >= 2
