"""
训 tile / 子树分类器（任务书 29 步骤 1–2）：`exhaustive` 的 tile 分类器、`classifier-descent`
的按层（k = 0..4）+ pooled 子树分类器。标签口径见 `histogym/policies/classifiers.py`。

样本（同 25 探针的做法，只在 c16 train 上训）：每张 train 切片、每个 depth d
（z = z_target − d，d = 0..z_target − z_first）取前景 tile；正样本每张每层最多
`--max_pos` 个（随机，seed 0），负样本下采样到 3 × n_pos。
模型：StandardScaler + LogisticRegression(C=1, max_iter=2000, class_weight=balanced)。
  - d = 0..4 各一个 → `<enc>-subtree-k<4−d>.pkl`；d = 0 的那个同时存为 `<enc>-tile.pkl`
    （tile 分类器 = 「这格是不是成功态」）；
  - pooled：所有 d 的样本合在一起（不加层 one-hot，L=7 / full 的 d > 4 层用它）。
val AUC：c16 val 每张每层**全部前景 tile**（不下采样），每个模型在自己的 d 上评；pooled 另
在每个 d 上评一次。

用法:
    python scripts/train_classifiers.py --encoder virchow2 --out results/classifiers \\
        --csv records/2026-09-30-references/classifiers-virchow2.csv
"""

import argparse
import csv
import os
import pickle
import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from histogym.data.feature_store import FeatureStore
from histogym.data.slide_dataset import read_split_csv
from histogym.envs.histo_env import HistoEnv
from histogym.policies.classifiers import (MAX_DEPTH_MODEL, fold_linear, model_path,
                                           subtree_labels, success_tiles)

TAU_BY_CLASS = {"macro": 0.5, "micro": 0.1, "itc": 0.05}


def geo_env(root, rows, target_offset=1, levels=5, tau_by_class=None):
    """v0.3.10（任务书 36-F）：target_offset / levels / tau_by_class 原来写死成 c16 的值
    （1 / 5 / TAU_BY_CLASS），现在是参数，默认旧值。"""
    slides = [(os.path.join(root, f"{r['slide']}.tif"), os.path.join(root, f"{r['slide']}.xml"))
              for r in rows]
    labels = {r["slide"]: r["label"] for r in rows}
    return HistoEnv(slides[0][0], slides[0][1], 256, "/tmp/histo_cls_results", verbose=0,
                    slides=slides, labels=labels, levels=levels, target_offset=target_offset,
                    tau_by_class=tau_by_class or TAU_BY_CLASS, start="whole",
                    max_step=10 ** 6)


def slide_levels(env, store, name):
    """-> list of (d, feats (n_fg, D) f16, labels (n_fg,) bool)：该切片每个 depth 的全部前景。"""
    env._use_slide(env._slide_index(name))
    ti, tj = success_tiles(env)
    z_t = env.z_target
    z_first = int(store.attrs(name).get("z_first", env.STATE_D))
    out = []
    for z in range(z_first, z_t + 1):
        if not store.has_level(name, z):
            continue
        feats, idx = store.level_arrays(name, z)
        n_y, n_x = idx.shape
        lab = subtree_labels(ti, tj, z_t - z, n_x, n_y)
        fg = idx >= 0
        rows = idx[fg]
        y = lab[fg]
        order = np.argsort(rows)
        out.append((z_t - z, feats[rows[order]], y[order]))
    return out


def make_lr():
    return LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced")


def auc(y, s):
    y = np.asarray(y)
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else float("nan")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--encoder", required=True)
    p.add_argument("--split_csv", default="splits/c16.csv")
    p.add_argument("--data_root", default="data/camelyon16-full")
    p.add_argument("--feature_root", default="~/data/features/historl")
    p.add_argument("--max_pos", type=int, default=250, help="每张每层正样本上限")
    p.add_argument("--target_offset", type=int, default=1,
                   help="目标层偏移，同时决定读哪个缓存目录（c16 = 1；PANDA = 0，任务书 36-F）")
    p.add_argument("--levels", type=int, default=5, help="几何 env 的 levels（不影响样本）")
    p.add_argument("--tau_by_class", default=None,
                   help='按类 τ，如 "lo=0.1,mid=0.5,hi=0.5"；默认 c16 的 macro / micro / itc')
    p.add_argument("--out", default="results/classifiers")
    p.add_argument("--csv", required=True)
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.csv)), exist_ok=True)

    train_rows = read_split_csv(args.split_csv, "train")
    val_rows = read_split_csv(args.split_csv, "val")
    tau_by_class = None
    if args.tau_by_class:
        tau_by_class = {k.strip(): float(v) for k, v in
                        (part.split("=") for part in args.tau_by_class.split(",") if part.strip())}
    env = geo_env(args.data_root, train_rows + val_rows, args.target_offset, args.levels,
                  tau_by_class)
    store = FeatureStore(args.feature_root, args.encoder, 256, args.target_offset)
    print(f"[cls] target_offset {args.target_offset} z_target {env.z_target} "
          f"tau_by_class {env.tau_by_class}", flush=True)
    rng = np.random.default_rng(0)

    # ---- 训练样本 ----
    t0 = time.perf_counter()
    data = {}   # d -> [(X, y)]
    for r in train_rows:
        name = r["slide"]
        for d, F, y in slide_levels(env, store, name):
            pos = np.flatnonzero(y)
            neg = np.flatnonzero(~y)
            if len(pos) > args.max_pos:
                pos = rng.choice(pos, args.max_pos, replace=False)
            n_neg = min(len(neg), 3 * len(pos))
            neg = rng.choice(neg, n_neg, replace=False) if n_neg else neg[:0]
            keep = np.concatenate([pos, neg])
            data.setdefault(d, []).append((F[keep].astype(np.float32),
                                           np.concatenate([np.ones(len(pos), int),
                                                           np.zeros(n_neg, int)])))
        store.close()
    print(f"[cls] {args.encoder} train samples collected {time.perf_counter() - t0:.0f}s",
          flush=True)

    def stack(items):
        return (np.concatenate([a for a, _ in items]), np.concatenate([b for _, b in items]))

    models = {}
    kinds = [(f"k{MAX_DEPTH_MODEL - d}", d) for d in range(MAX_DEPTH_MODEL + 1) if d in data]
    kinds.append(("pooled", None))
    for kind, d in kinds:
        X, y = stack(data[d]) if d is not None else stack([it for v in data.values() for it in v])
        t1 = time.perf_counter()
        scaler = StandardScaler().fit(X)
        clf = make_lr().fit(scaler.transform(X), y)
        w, b = fold_linear(scaler, clf)
        s_tr = X @ w + b
        models[kind] = {"scaler": scaler, "clf": clf, "w": w, "b": b, "encoder": args.encoder,
                        "depth": d, "n_pos": int(y.sum()), "n_neg": int((y == 0).sum()),
                        "auc_train": auc(y, s_tr)}
        print(f"[cls] {args.encoder} {kind} d={d} n {int(y.sum())}/{int((y == 0).sum())} "
              f"auc_train {models[kind]['auc_train']:.3f} ({time.perf_counter() - t1:.0f}s)",
              flush=True)

    # ---- val：全部前景 ----
    vs = {}   # (kind, d) -> [scores], [labels]
    for r in val_rows:
        name = r["slide"]
        for d, F, y in slide_levels(env, store, name):
            X = F.astype(np.float32)
            targets = [("pooled", d)]
            if d <= MAX_DEPTH_MODEL:
                targets.append((f"k{MAX_DEPTH_MODEL - d}", d))
            for kind, dd in targets:
                m = models[kind]
                acc = vs.setdefault((kind, dd), ([], []))
                acc[0].append(X @ m["w"] + m["b"])
                acc[1].append(y)
        store.close()

    rows = []
    for kind, d in kinds:
        m = models[kind]
        if d is not None:
            s, y = vs.get((kind, d), ([], []))
            s, y = (np.concatenate(s), np.concatenate(y)) if s else (np.array([]), np.array([]))
            m["auc_val"] = auc(y, s)
            m["n_val_pos"], m["n_val_neg"] = int(y.sum()), int((~y.astype(bool)).sum())
            rows.append({"model": kind, "depth": d, "n_train_pos": m["n_pos"],
                         "n_train_neg": m["n_neg"], "auc_train": m["auc_train"],
                         "n_val_pos": m["n_val_pos"], "n_val_neg": m["n_val_neg"],
                         "auc_val": m["auc_val"]})
        else:
            all_s, all_y = [], []
            for (kk, dd), (s, y) in sorted(vs.items(), key=lambda t: (t[0][0], t[0][1])):
                if kk != "pooled":
                    continue
                s, y = np.concatenate(s), np.concatenate(y)
                all_s.append(s)
                all_y.append(y)
                rows.append({"model": f"pooled@d{dd}", "depth": dd, "n_train_pos": "",
                             "n_train_neg": "", "auc_train": "",
                             "n_val_pos": int(y.sum()), "n_val_neg": int((~y).sum()),
                             "auc_val": auc(y, s)})
            y = np.concatenate(all_y)
            m["auc_val"] = auc(y, np.concatenate(all_s))
            rows.append({"model": "pooled", "depth": "all", "n_train_pos": m["n_pos"],
                         "n_train_neg": m["n_neg"], "auc_train": m["auc_train"],
                         "n_val_pos": int(y.sum()), "n_val_neg": int((~y).sum()),
                         "auc_val": m["auc_val"]})
        with open(model_path(args.out, args.encoder, kind), "wb") as f:
            pickle.dump(m, f)
        if kind == f"k{MAX_DEPTH_MODEL}":
            with open(model_path(args.out, args.encoder, "tile"), "wb") as f:
                pickle.dump(m, f)
    with open(args.csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    for r in rows:
        print(f"[cls] {args.encoder} {r['model']:>10s} auc_train {r['auc_train']!s:>6.6} "
              f"auc_val {r['auc_val']:.3f}", flush=True)
    print("wrote", args.csv, f"({time.perf_counter() - t0:.0f}s)")


if __name__ == "__main__":
    main()
