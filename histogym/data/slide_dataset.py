"""
SlideDataset: 多 slide 训练用的（img_path, xml_path）清单。

不打开任何文件，只在构造时检查存在性；真正的 slide/标注加载和缓存在
HistoEnv 里（懒加载，reset 时按 self.np_random 抽到哪张才建哪张）。

v0.2.7（任务书 21-B）：加 `from_csv` / `dataset_for`，从 `splits/<set>.csv`
（列 slide, cplus_name, split, label；v0.3.0 起也接受 slide, source_name, split, class,
center）读名单；config 有 `split_csv` 就用它，
忽略 `train:` / `val:` 列表（旧方式保留）。
"""

import csv
import os


class SlideDataset:
    def __init__(self, root, names, labels=None):
        self.root = root
        self.names = list(names)
        # 每张切片的 Camelyon+ 四分类标签（没有就 None），评估分层用
        self.labels = dict(labels or {})
        self._items = []
        for name in self.names:
            img_path = os.path.join(root, f"{name}.tif")
            xml_path = os.path.join(root, f"{name}.xml")
            missing = [p for p in (img_path, xml_path) if not os.path.exists(p)]
            if missing:
                raise FileNotFoundError(
                    f"slide '{name}' 缺文件: {', '.join(missing)}")
            self._items.append((img_path, xml_path))

    @classmethod
    def from_csv(cls, root, csv_path, split=None):
        """splits/<set>.csv -> SlideDataset；split ∈ {train, val, None(全部)}。"""
        rows = read_split_csv(csv_path, split)
        return cls(root, [r["slide"] for r in rows],
                   {r["slide"]: r.get("label") for r in rows})

    def label(self, name):
        return self.labels.get(name)

    def __len__(self):
        return len(self._items)

    def __getitem__(self, i):
        return self._items[i]


def read_split_csv(csv_path, split=None):
    """v0.3.0（任务书 26-A）：c16 / c17-eval 的列是 `slide, source_name, split, class,
    center`（06 §8）；mini32 是 `slide, cplus_name, split, label`。两种都读，`class`
    同时映射成 `label`，下游（labels、按类 τ、分层）不用改。"""
    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        if "label" not in r and "class" in r:
            r["label"] = r["class"]
    if split is not None:
        rows = [r for r in rows if r.get("split") == split]
    return rows


def dataset_for(cfg, split):
    """按 config 建某个 split 的 SlideDataset：
    有 `split_csv` 就从 csv 读（忽略 `train:` / `val:`），否则用 config 的名单。
    该 split 没有切片时返回 None。"""
    root = cfg["data_root"]
    if cfg.get("split_csv"):
        ds = SlideDataset.from_csv(root, cfg["split_csv"], split)
        return ds if len(ds) else None
    names = cfg.get(split)
    return SlideDataset(root, names) if names else None
