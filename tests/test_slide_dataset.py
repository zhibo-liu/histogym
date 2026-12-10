"""
SlideDataset + HistoEnv 多 slide 测试。

v0.2.7（任务书 21-B）：名单改为从 `splits/mini32.csv` 读（旧的 `configs/ppo_multi.yaml`
列表方式已随 config 删除）；env 只用前 N 张，避免每次 reset 都建新 bundle。
"""

import os

import pytest

from histogym.data.slide_dataset import SlideDataset, dataset_for, read_split_csv
from histogym.envs.histo_env import HistoEnv

SPLIT_CSV = "splits/mini32.csv"
DATA_ROOT = "data/camelyon16-mini32"
TILE_SIZE = 256
N_ENV_SLIDES = 3

pytestmark = pytest.mark.skipif(
    not (os.path.isdir(DATA_ROOT) and os.path.exists(SPLIT_CSV)),
    reason="camelyon16-mini32 data not available",
)


def _train_ds():
    return SlideDataset.from_csv(DATA_ROOT, SPLIT_CSV, "train")


def _make_env():
    ds = _train_ds()
    slides = list(ds)[:N_ENV_SLIDES]
    img_path, xml_path = slides[0]
    return HistoEnv(img_path, xml_path, TILE_SIZE, "/tmp/histo_slide_dataset_results",
                    slides=slides)


def test_from_csv_reads_split():
    train, val = _train_ds(), SlideDataset.from_csv(DATA_ROOT, SPLIT_CSV, "val")
    assert len(train) == 24 and len(val) == 8
    assert set(train.names) & set(val.names) == set()
    assert all(train.label(n) in ("macro", "micro", "itc") for n in train.names)


def test_dataset_for_prefers_split_csv():
    cfg = {"data_root": DATA_ROOT, "split_csv": SPLIT_CSV,
           "train": ["does_not_exist"], "val": []}
    assert sorted(dataset_for(cfg, "train").names) == sorted(_train_ds().names)
    assert read_split_csv(SPLIT_CSV, "val")[0]["split"] == "val"


def test_reset_samples_multiple_slides():
    env = _make_env()
    slides_seen = set()
    _, info = env.reset(seed=0)  # seed 一次
    slides_seen.add(info["slide"])
    for _ in range(9):  # 之后不再传 seed，靠同一个 np_random 继续抽
        _, info = env.reset()
        slides_seen.add(info["slide"])
    env.close()
    assert len(slides_seen) >= 2


def test_same_seed_same_slide_sequence():
    def run(env):
        seq = []
        _, info = env.reset(seed=7)  # seed 一次
        seq.append(info["slide"])
        for _ in range(5):  # 之后不再传 seed，靠同一个 np_random 往前走
            _, info = env.reset()
            seq.append(info["slide"])
        return seq

    env_a, env_b = _make_env(), _make_env()
    seq_a, seq_b = run(env_a), run(env_b)
    env_a.close()
    env_b.close()

    assert seq_a == seq_b


def test_slide_dataset_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        SlideDataset(DATA_ROOT, ["tumor_does_not_exist"])
