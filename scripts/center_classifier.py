"""中心分类器（任务书 32 步骤 1，06 §15.3 F11；PathoROB 式检查）：冻结编码器的 z_target 层 tile
特征能不能预测「这块 tile 来自哪个中心」。

类别 6 个：c16（整个 CAMELYON16 记作一个中心）+ c17-eval 的五个中心 c17-0 … c17-4（各 8 张）。
每类取同样多的 tile（默认 4000：c17 每张 500；c16 val 47 张每张 ⌈4000/47⌉），前景 tile 里均匀抽
（seed 0）。逻辑回归（标准化 + L2，C = 1），**按切片分组**的 5 折（StratifiedGroupKFold：同一张
切片的 tile 不会同时进训练和测试）。报 tile 级准确率（随机 = 1/6）、切片级多数票准确率、行归一化
混淆矩阵。

    python scripts/center_classifier.py --encoders virchow2,resnet50,gigapath-flash --out_dir results
"""
import argparse
import os

import h5py
import numpy as np
import pandas as pd

from histogym.data.feature_store import cache_dir_name


def slide_tiles(path, n, rng):
    with h5py.File(path, "r") as f:
        z = max(int(k[1:]) for k in f.keys() if k.startswith("L") and not k.endswith("_index"))
        feats = f[f"L{z}"]
        m = feats.shape[0]
        idx = np.sort(rng.choice(m, size=min(n, m), replace=False))
        return feats[idx].astype(np.float32), z


def main():
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import confusion_matrix
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    p = argparse.ArgumentParser()
    p.add_argument("--encoders", default="virchow2")
    p.add_argument("--feature_root", default="~/data/features/historl")
    p.add_argument("--per_class", type=int, default=4000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out_dir", default="results")
    args = p.parse_args()

    c16 = pd.read_csv("splits/c16.csv")
    c16 = c16[c16["split"] == "val"].assign(center="c16")
    c17 = pd.read_csv("splits/c17-eval.csv")
    slides = pd.concat([c16, c17], ignore_index=True)[["slide", "center", "class"]]
    classes = sorted(slides["center"].unique())
    rows, mats = [], []
    for enc in args.encoders.split(","):
        root = os.path.join(os.path.expanduser(args.feature_root), cache_dir_name(enc, 256, 1))
        rng = np.random.default_rng(args.seed)
        X, y, g = [], [], []
        for c in classes:
            names = slides[slides["center"] == c]["slide"].tolist()
            per = int(np.ceil(args.per_class / len(names)))
            for name in names:
                f, _ = slide_tiles(os.path.join(root, f"{name}.h5"), per, rng)
                X.append(f)
                y += [classes.index(c)] * len(f)
                g += [name] * len(f)
        X, y, g = np.concatenate(X), np.array(y), np.array(g)
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=args.seed)
        pred = np.full(len(y), -1)
        accs = []
        for tr, te in cv.split(X, y, g):
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
            clf.fit(X[tr], y[tr])
            pred[te] = clf.predict(X[te])
            accs.append(float((pred[te] == y[te]).mean()))
        cm = confusion_matrix(y, pred, labels=range(len(classes)))
        cmn = cm / cm.sum(axis=1, keepdims=True)
        vote = pd.DataFrame({"g": g, "y": y, "p": pred}).groupby("g").agg(
            y=("y", "first"), p=("p", lambda s: s.value_counts().idxmax()))
        bal = float(np.mean(np.diag(cmn)))
        rows.append({"encoder": enc, "dim": X.shape[1], "n_tiles": len(y), "n_slides": len(set(g)),
                     "tile_acc": float((pred == y).mean()), "tile_acc_fold_std": float(np.std(accs)),
                     "balanced_acc": bal, "slide_vote_acc": float((vote["y"] == vote["p"]).mean()),
                     "chance": 1.0 / len(classes)})
        for i, c in enumerate(classes):
            r = {"encoder": enc, "true": c, "n_tiles": int(cm[i].sum())}
            r.update({f"pred_{k}": float(cmn[i, j]) for j, k in enumerate(classes)})
            mats.append(r)
        print(rows[-1], flush=True)
    os.makedirs(args.out_dir, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(args.out_dir, "ablations-A-center-classifier.csv"),
                              index=False, float_format="%.4f")
    pd.DataFrame(mats).to_csv(os.path.join(args.out_dir, "ablations-A-center-confusion.csv"),
                              index=False, float_format="%.4f")
    print(pd.DataFrame(mats).to_string(index=False, float_format=lambda v: "%.3f" % v))


if __name__ == "__main__":
    main()
