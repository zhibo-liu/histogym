"""
`abmil` 参照（任务书 29 §5 F3，06 §15.3 F3）：同一冻结编码器的 z_target 层 tile 特征上训
ABMIL（Ilse et al. 2018，gated attention，隐层 256），slide 级「有无肿瘤」二分类；
定位口径 = 注意力 top-k 的 z_target tile 里是否含成功态（`run_policy.py --policy abmil`）。

数据（只做 E* 一个编码器）：
  - train：c16 train 阳性 98 张（主缓存）+ C16 训练集 normal 里 Camelyon+ 标 negative 的
    切片 seed 0 抽 50 张；
  - val：c16 val 阳性 47 张 + C16 测试集里 Camelyon+ 标 negative 的切片 seed 0 抽 20 张。
  阴性切片只缓存 z_target 一层（`extract_features.py --z_from target --no_xml`），
  放在单独的特征根 `~/data/features/historl-neg/` 下，不与主缓存混。

用法:
    # 1) 选阴性名单 + 建软链接目录（只读原始数据，链接进 data/camelyon16-abmil-neg/）
    python scripts/train_abmil.py --make_negatives
    # 2) 提阴性切片 z_target 特征（GPU）
    CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 python scripts/extract_features.py \\
        --split_csv splits/c16-abmil-neg.csv --data_root data/camelyon16-abmil-neg --no_xml \\
        --z_from target --tile_size 256 --target_offset 1 --encoder virchow2 \\
        --out ~/data/features/historl-neg
    # 3) 训练 + val AUC
    CUDA_VISIBLE_DEVICES=1 python scripts/train_abmil.py --encoder virchow2 --out results/abmil
"""

import argparse
import csv
import os

import numpy as np

NEG_CSV = "splits/c16-abmil-neg.csv"
NEG_LINK_DIR = "data/camelyon16-abmil-neg"
C16_TRAIN_NORMAL = "data/CAMELYON16/training/normal"
C16_TEST_IMAGES = "data/CAMELYON16/testing/images"


def make_negatives(n_train=50, n_val=20, seed=0):
    """Camelyon+ 标签选阴性：train = C16 训练集 normal_*（name-convert → random_slide_N，
    Camelyon+ label == negative），val = C16 测试集 test_*（label == negative）。
    seed 0 各抽 n_train / n_val 张（按名字排序后抽，结果确定）。"""
    with open("splits/camelyon-plus-labels.csv", newline="") as f:
        lab = {r["slide"]: r["label"] for r in csv.DictReader(f)}
    with open("splits/name-convert.csv", newline="") as f:
        conv = {r["origin_name"]: r["new_name"] for r in csv.DictReader(f)}
    train_pool = sorted(n for n, nn in conv.items()
                        if n.startswith("normal_") and lab.get(nn) == "negative"
                        and os.path.exists(os.path.join(C16_TRAIN_NORMAL, n + ".tif")))
    val_pool = sorted(n for n, l in lab.items() if n.startswith("test_") and l == "negative"
                      and os.path.exists(os.path.join(C16_TEST_IMAGES, n + ".tif")))
    rng = np.random.default_rng(seed)
    tr = sorted(rng.choice(train_pool, size=n_train, replace=False).tolist())
    va = sorted(rng.choice(val_pool, size=n_val, replace=False).tolist())
    rows = ([{"slide": n, "source_name": conv[n], "split": "train", "class": "negative",
              "center": "c16", "_tif": os.path.join(C16_TRAIN_NORMAL, n + ".tif")} for n in tr]
            + [{"slide": n, "source_name": n, "split": "val", "class": "negative",
                "center": "c16", "_tif": os.path.join(C16_TEST_IMAGES, n + ".tif")} for n in va])
    with open(NEG_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["slide", "source_name", "split", "class", "center"],
                           extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    os.makedirs(NEG_LINK_DIR, exist_ok=True)
    for r in rows:
        dst = os.path.join(NEG_LINK_DIR, r["slide"] + ".tif")
        if not os.path.lexists(dst):
            os.symlink(os.path.realpath(r["_tif"]), dst)
    print(f"[abmil] negatives: train {len(tr)} / pool {len(train_pool)}, "
          f"val {len(va)} / pool {len(val_pool)} -> {NEG_CSV}, links in {NEG_LINK_DIR}")


def load_bags(store, names, z_of):
    """-> list of float16 (n_fg, D)：每张切片 z_target 层的全部前景特征。"""
    bags = []
    for n in names:
        feats, _ = store.level_arrays(n, z_of(n))
        bags.append(feats)
        store.close()
    return bags


def z_target_of(store):
    def f(name):
        a = store.attrs(name)
        return int(a["z_last"])
    return f


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--make_negatives", action="store_true")
    p.add_argument("--encoder", default="virchow2")
    p.add_argument("--split_csv", default="splits/c16.csv")
    p.add_argument("--feature_root", default="~/data/features/historl")
    p.add_argument("--neg_feature_root", default="~/data/features/historl-neg")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results/abmil")
    p.add_argument("--csv", default=None, help="逐 epoch 的 loss / AUC")
    args = p.parse_args()
    if args.make_negatives:
        make_negatives()
        return

    import time

    import torch
    from sklearn.metrics import roc_auc_score

    from histogym.data.feature_store import FeatureStore
    from histogym.data.slide_dataset import read_split_csv
    from histogym.policies.abmil import ABMIL

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pos_store = FeatureStore(args.feature_root, args.encoder, 256, 1)
    neg_store = FeatureStore(args.neg_feature_root, args.encoder, 256, 1)
    with open(NEG_CSV, newline="") as f:
        neg_rows = list(csv.DictReader(f))
    split = {}
    for sp in ("train", "val"):
        pos = [r["slide"] for r in read_split_csv(args.split_csv, sp)]
        neg = [r["slide"] for r in neg_rows if r["split"] == sp]
        t0 = time.perf_counter()
        bags = (load_bags(pos_store, pos, z_target_of(pos_store))
                + load_bags(neg_store, neg, z_target_of(neg_store)))
        y = np.array([1] * len(pos) + [0] * len(neg), dtype=np.float32)
        split[sp] = (pos + neg, bags, y)
        print(f"[abmil] {sp}: {len(pos)} pos + {len(neg)} neg bags, "
              f"tiles {sum(len(b) for b in bags)} ({time.perf_counter() - t0:.0f}s)", flush=True)
    dim = split["train"][1][0].shape[1]
    kwargs = {"hidden": 256, "attn": 128, "dropout": 0.25}
    model = ABMIL(dim, **kwargs).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    lossf = torch.nn.BCEWithLogitsLoss()

    def predict(sp):
        model.eval()
        out = []
        with torch.no_grad():
            for b in split[sp][1]:
                logit, _ = model(torch.as_tensor(b, dtype=torch.float32, device=dev))
                out.append(float(logit))
        return np.array(out)

    hist = []
    names, bags, y = split["train"]
    for ep in range(args.epochs):
        model.train()
        order = rng.permutation(len(bags))
        tot = 0.0
        for i in order:
            x = torch.as_tensor(bags[i], dtype=torch.float32, device=dev)
            logit, _ = model(x)
            loss = lossf(logit, torch.tensor(y[i], device=dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss)
        s_tr, s_va = predict("train"), predict("val")
        row = {"epoch": ep, "loss": tot / len(bags),
               "auc_train": float(roc_auc_score(y, s_tr)),
               "auc_val": float(roc_auc_score(split["val"][2], s_va))}
        hist.append(row)
        print(f"[abmil] epoch {ep} loss {row['loss']:.4f} AUC train {row['auc_train']:.3f} "
              f"val {row['auc_val']:.3f}", flush=True)
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f"{args.encoder}-abmil.pt")
    torch.save({"dim": dim, "kwargs": kwargs, "state_dict": model.cpu().state_dict(),
                "encoder": args.encoder, "history": hist, "pretrained": None}, path)
    print("wrote", path)
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(hist[0]))
            w.writeheader()
            for r in hist:
                w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})


if __name__ == "__main__":
    main()
