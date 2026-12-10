"""
建子集划分（任务书 21 步骤 2；06 §8）。

用法:
    python scripts/make_split.py --set mini32 --seed 0
    python scripts/make_split.py --set mini8  --seed 0      # 复现旧的 8 张（去掉无 Camelyon+ 映射的）
    python scripts/make_split.py --set c16                  # v0.3.0（任务书 26-A）：C16 全量
    python scripts/make_split.py --set c17-eval --seed 0 \\
        --c17_tif_dir ~/data/camelyon17-tif --extract     # C17 5 中心 × 8 张
    python scripts/make_split.py --set panda --seed 0       # v0.3.10（任务书 36-C）：PANDA 500 张

panda（任务书 36-C，06 §19.2 L9）见文件末尾的 `main_registry`：候选 = `splits/panda-mask-stats.csv`
里 Radboud、`n_polygons ≥ 1` 的片，按 `cancer_frac` 分 lo / mid / hi 三档各取约 167 张
（档内按 ISUP 分层、train : val = 7 : 3），软链接目录 `data/panda-500/`。

c16 / c17-eval（任务书 26-A，06 §8、§14.4 D6）见文件末尾的 `main_full`：列
`slide, source_name, split, class, center`（`read_split_csv` 把 `class` 同时映射成
`label`，下游不用改）；软链接目录 `data/camelyon16-full/`、`data/camelyon17-eval/`。

候选 = CAMELYON16 **训练集**里 Camelyon+ 四分类标签 ≠ negative **且** 在
`data/camelyon-plus/pxiel-annotations/` 里有 XML 的切片。标签与映射来自
`splits/camelyon-plus-labels.csv` / `splits/name-convert.csv`
（`scripts/convert_camelyon_plus.py` 生成）。

mini8 的 8 张保留原 train / val 归属；其余按病灶类别分层随机补满目标构成
（ITC 不够就有几张用几张，train 优先让给 val）。

产出:
  - `splits/<set>.csv`：slide, cplus_name, split, label
  - `data/camelyon16-<set>/<origin_name>.tif` → C16 的 tif 软链接
    `data/camelyon16-<set>/<origin_name>.xml` → **Camelyon+ 的 xml** 软链接
    （目录名用原 C16 名，标注用 Camelyon+ 的精修版）

CAMELYON16 / camelyon-plus 都只读：本脚本只在新目录里建软链接。
"""

import argparse
import csv
import os
import random
from collections import Counter, defaultdict

C16_ROOT = "data/CAMELYON16/training"
CPLUS_ANN = "data/camelyon-plus/pxiel-annotations"

# 旧的 8 张（configs/ppo_multi.yaml），保留原 train / val 归属
MINI8_TRAIN = ["tumor_091", "tumor_084", "tumor_075", "tumor_082", "tumor_107", "tumor_081"]
MINI8_VAL = ["tumor_087", "tumor_093"]

# 目标构成（任务书 21 步骤 2.1）
TARGETS = {
    "mini32": {"train": {"macro": 12, "micro": 10, "itc": 2},
               "val": {"macro": 4, "micro": 2, "itc": 2}},
}
CLASSES = ("macro", "micro", "itc")


# v0.3.10（任务书 36-C）：按面积比例分档的数据集注册表。加一个数据集 = 加一项，不写 if 链
DATASETS = {
    "panda": {
        "root": "data/panda",                       # 原始数据（只读）
        "image": "train_images/{id}.tiff",
        "annotation": "annotations/{id}.xml",       # scripts/panda_masks_to_xml.py --all 的产出
        "stats_csv": "panda-mask-stats.csv",        # 在 --splits_dir 下；mpp 来源也是它（列 mpp_x）
        "provider": "radboud",                      # 只用这个中心（06 §19.6 M4）
        "link_dir": "panda-500",
        "out_csv": "panda.csv",
        "tiers": ("lo", "mid", "hi"),               # 类规则：cancer_frac < 1% / 1–5% / > 5%
        "cuts": (0.01, 0.05),
        "min_per_tier": 120,                        # 任一档候选不足 → 改用候选的三分位做切点
        "n_total": 500,
        "min_total": 300,                           # 候选不足 n_total 时全用；不足这个数报错
        "val_frac": 0.3,
    },
}
REGISTRY_COLUMNS = ["slide", "source_name", "split", "class", "center",
                    "isup_grade", "cancer_frac"]


def tier_of(frac, cuts):
    """按面积比例分档：< cuts[0] → 0（lo），> cuts[1] → 2（hi），其余 1（mid，两端都含）。"""
    return 0 if frac < cuts[0] else (2 if frac > cuts[1] else 1)


def tier_cuts(fracs, cuts, min_per_tier):
    """-> (实际用的切点, 是否退到三分位)。任一档候选 < min_per_tier 就用候选的三分位。"""
    n = Counter(tier_of(f, cuts) for f in fracs)
    if all(n[k] >= min_per_tier for k in range(3)):
        return tuple(cuts), False
    v = sorted(fracs)
    return (v[len(v) // 3], v[(2 * len(v)) // 3 - 1]), True


def stratified_take(groups, n, rng):
    """groups: {层: [名字]}。按层的大小比例（最大余数法）共取 n 个，层内确定性随机。"""
    total = sum(len(v) for v in groups.values())
    n = min(n, total)
    quota = {g: n * len(v) / total for g, v in groups.items()}
    take = {g: int(q) for g, q in quota.items()}
    for g in sorted(groups, key=lambda g: (-(quota[g] - take[g]), str(g)))[:n - sum(take.values())]:
        take[g] += 1
    out = []
    for g in sorted(groups, key=str):
        names = sorted(groups[g])
        rng.shuffle(names)
        out += [(g, x) for x in names[:take[g]]]
    return out


def load_tables(splits_dir):
    conv = {r["origin_name"]: r["new_name"]
            for r in csv.DictReader(open(os.path.join(splits_dir, "name-convert.csv")))}
    lab = {r["slide"]: r["label"]
           for r in csv.DictReader(open(os.path.join(splits_dir, "camelyon-plus-labels.csv")))}
    return conv, lab


def candidates(conv, lab):
    """-> {origin_name: (cplus_name, label)}，C16 训练集、标签 ≠ negative、有 XML。"""
    out = {}
    for sub in ("tumor", "normal"):
        d = os.path.join(C16_ROOT, sub)
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            if not fn.endswith(".tif"):
                continue
            name = fn[:-4]
            nn = conv.get(name)
            if nn is None:
                continue
            l = lab.get(nn)
            if l is None or l == "negative":
                continue
            if not os.path.exists(os.path.join(CPLUS_ANN, f"{nn}.xml")):
                continue
            out[name] = (nn, l)
    return out


def c16_tif(name):
    for sub in ("tumor", "normal"):
        p = os.path.join(C16_ROOT, sub, f"{name}.tif")
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"{name}.tif not under {C16_ROOT}")


def pick(set_name, cand, seed):
    rng = random.Random(seed)
    chosen = {}          # name -> split
    seeded_missing = []
    for split, names in (("train", MINI8_TRAIN), ("val", MINI8_VAL)):
        for n in names:
            if n in cand:
                chosen[n] = split
            else:
                seeded_missing.append(n)
    if set_name == "mini8":
        return chosen, seeded_missing

    by_class = defaultdict(list)
    for n, (_, l) in sorted(cand.items()):
        if n not in chosen:
            by_class[l].append(n)
    for l in by_class:
        rng.shuffle(by_class[l])

    have = defaultdict(Counter)
    for n, split in chosen.items():
        have[split][cand[n][1]] += 1

    target = TARGETS[set_name]
    # val 先挑（ITC 稀缺时优先给 val，任务书 §3 默认 4）
    for split in ("val", "train"):
        for l in CLASSES:
            need = target[split][l] - have[split][l]
            for _ in range(max(0, need)):
                if not by_class[l]:
                    break
                chosen[by_class[l].pop()] = split
                have[split][l] += 1
    return chosen, seeded_missing


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--set", dest="set_name", default="mini32",
                   choices=["mini32", "mini8", "c16", "c17-eval"] + sorted(DATASETS))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--splits_dir", default="splits")
    p.add_argument("--link_root", default="data", help="软链接目录建在这里")
    p.add_argument("--dry_run", action="store_true")
    p.add_argument("--c17_tif_dir", default="~/data/camelyon17-tif",
                   help="c17-eval：C17 的 tif 在原目录里只有 zip，解压到这里（不在原始数据目录里）")
    p.add_argument("--extract", action="store_true",
                   help="c17-eval：选中的切片在 --c17_tif_dir 里没有 tif 就从 zip 里解出来")
    p.add_argument("--per_center", type=int, default=8)
    p.add_argument("--exclusions_out", default=None, help="排除的切片及原因 csv")
    args = p.parse_args()
    if args.set_name in DATASETS:
        return main_registry(args)
    if args.set_name in ("c16", "c17-eval"):
        return main_full(args)

    conv, lab = load_tables(args.splits_dir)
    cand = candidates(conv, lab)
    print(f"[make_split] candidates: {len(cand)} "
          f"{dict(Counter(l for _, l in cand.values()))}")

    chosen, missing = pick(args.set_name, cand, args.seed)
    if missing:
        print(f"[make_split] mini8 里没有 Camelyon+ 映射 / XML，跳过: {missing}")

    rows = []
    for split in ("train", "val"):
        for n in sorted(k for k, v in chosen.items() if v == split):
            nn, l = cand[n]
            rows.append({"slide": n, "cplus_name": nn, "split": split, "label": l})
    for split in ("train", "val"):
        c = Counter(r["label"] for r in rows if r["split"] == split)
        print(f"[make_split] {split}: {sum(c.values())} {dict(c)}")

    out_csv = os.path.join(args.splits_dir, f"{args.set_name}.csv")
    link_dir = os.path.join(args.link_root, f"camelyon16-{args.set_name}")
    if args.dry_run:
        print(f"[make_split] dry run; would write {out_csv} and links in {link_dir}")
        return

    os.makedirs(args.splits_dir, exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["slide", "cplus_name", "split", "label"])
        w.writeheader()
        w.writerows(rows)
    print(f"[make_split] wrote {len(rows)} rows -> {out_csv}")

    os.makedirs(link_dir, exist_ok=True)
    for r in rows:
        for src, dst in ((c16_tif(r["slide"]), os.path.join(link_dir, r["slide"] + ".tif")),
                         (os.path.join(CPLUS_ANN, r["cplus_name"] + ".xml"),
                          os.path.join(link_dir, r["slide"] + ".xml"))):
            src = os.path.realpath(src)
            if os.path.islink(dst) or os.path.exists(dst):
                os.remove(dst)
            os.symlink(src, dst)
    print(f"[make_split] linked {2 * len(rows)} files in {link_dir}")


# ---------------- v0.3.0（任务书 26-A）：c16 全量与 c17-eval ----------------

C16_TEST_IMAGES = "data/CAMELYON16/testing/images"
C17_ROOT = "data/CAMELYON17"
FULL_COLUMNS = ["slide", "source_name", "split", "class", "center"]
LINK_DIRS = {"c16": "camelyon16-full", "c17-eval": "camelyon17-eval"}


def c16_full(conv, lab, excl):
    """-> rows。train = C16 训练集里 Camelyon+ 阳性且有精修 XML（`random_slide_N` ↔ 原名，
    name-convert）；val = C16 官方测试集 `test_NNN` 阳性且有 XML。"""
    rows = []
    inv = {v: k for k, v in conv.items()}
    for sub in ("tumor", "normal"):
        d = os.path.join(C16_ROOT, sub)
        for fn in sorted(os.listdir(d)):
            if not fn.endswith(".tif"):
                continue
            name = fn[:-4]
            nn = conv.get(name)
            if nn is None:
                excl.append({"slide": name, "set": "c16-train", "reason": "no name-convert mapping"})
                continue
            l = lab.get(nn)
            if l is None:
                excl.append({"slide": name, "source_name": nn, "set": "c16-train", "reason": "not in Camelyon+ labels"})
                continue
            if l == "negative":
                if sub == "tumor":
                    excl.append({"slide": name, "source_name": nn, "set": "c16-train",
                                 "reason": "C16 tumor relabelled negative by Camelyon+"})
                continue
            if not os.path.exists(os.path.join(CPLUS_ANN, f"{nn}.xml")):
                excl.append({"slide": name, "source_name": nn, "set": "c16-train", "reason": "positive, no XML"})
                continue
            rows.append({"slide": name, "source_name": nn, "split": "train", "class": l,
                         "center": "c16", "_tif": os.path.join(d, fn)})
    # Camelyon+ 里有 XML、却映射不回 C16 训练集 tif 的 random_slide（只记录）
    have = {r["source_name"] for r in rows}
    for fn in sorted(os.listdir(CPLUS_ANN)):
        nn = fn[:-4]
        if nn.startswith("random_slide") and nn not in have:
            excl.append({"slide": inv.get(nn, ""), "source_name": nn, "set": "c16-train",
                         "reason": "has XML but no C16 tif via name-convert"})
    for name in sorted(n for n in lab if n.startswith("test_")):
        l = lab[name]
        if l == "negative":
            continue
        tif = os.path.join(C16_TEST_IMAGES, f"{name}.tif")
        if not os.path.exists(os.path.join(CPLUS_ANN, f"{name}.xml")):
            excl.append({"slide": name, "set": "c16-val", "reason": "positive, no XML"})
            continue
        if not os.path.exists(tif):
            excl.append({"slide": name, "set": "c16-val", "reason": "no tif"})
            continue
        rows.append({"slide": name, "source_name": name, "split": "val", "class": l,
                     "center": "c16", "_tif": tif})
    return rows


def c17_zip_index():
    """-> {node_name: (center, zip_path)}：C17 训练集 `center_k/patient_NNN*.zip` 里的 tif。
    中心取目录名 `center_k`（Camelyon+ 表没有 center 列；与 NNN // 20 核对）。
    还在下载的 `*.zip.baiduyun.p.downloading` 不算。"""
    import zipfile
    out = {}
    for k in range(5):
        d = os.path.join(C17_ROOT, "training", f"center_{k}")
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            if not fn.endswith(".zip"):
                continue
            zp = os.path.join(d, fn)
            try:
                names = zipfile.ZipFile(zp).namelist()
            except zipfile.BadZipFile:
                print(f"[make_split] bad zip, skip: {zp}")
                continue
            for m in names:
                if m.endswith(".tif"):
                    out[os.path.basename(m)[:-4]] = (k, zp, m)
    return out


def find_c17_tif(name, tif_dir):
    import glob
    hits = glob.glob(os.path.join(C17_ROOT, "**", f"{name}.tif"), recursive=True)
    if hits:
        return hits[0]
    p = os.path.join(tif_dir, f"{name}.tif")
    return p if os.path.exists(p) else None


def extract_from_zip(zip_path, member, dst):
    """从只读的 C17 zip 里把一个 tif 流式解到 dst（先写 .partial 再改名；不碰原目录）。"""
    import shutil as _sh
    import zipfile
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + ".partial"
    with zipfile.ZipFile(zip_path) as z, z.open(member) as src, open(tmp, "wb") as out:
        _sh.copyfileobj(src, out, length=64 * 2 ** 20)
    os.replace(tmp, dst)


def c17_eval(lab, excl, args):
    rng = random.Random(args.seed)
    idx = c17_zip_index()
    tif_dir = os.path.expanduser(args.c17_tif_dir)
    by_center = defaultdict(lambda: defaultdict(list))
    for name in sorted(n for n in lab if n.startswith("patient_")):
        l = lab[name]
        if l == "negative":
            continue
        if not os.path.exists(os.path.join(CPLUS_ANN, f"{name}.xml")):
            excl.append({"slide": name, "set": "c17", "reason": "positive, no XML"})
            continue
        pid = int(name.split("_")[1])
        if name not in idx:
            why = ("C17 test patient (center unknown, no zip under training/)" if pid >= 100
                   else "zip incomplete / missing")
            excl.append({"slide": name, "set": "c17", "reason": why})
            continue
        center = idx[name][0]
        if center != pid // 20:
            print(f"[make_split] {name}: dir center {center} != NNN//20 = {pid // 20}; 用目录")
        by_center[center][l].append(name)

    chosen = {}
    short = 0
    for c in sorted(by_center):
        pool = {l: sorted(v) for l, v in by_center[c].items()}
        n_avail = sum(len(v) for v in pool.values())
        take = []
        for l in CLASSES:                         # 先保证每类至少 1 张
            if pool.get(l):
                n = rng.choice(pool[l])
                take.append(n)
                pool[l].remove(n)
        rest = sorted(n for v in pool.values() for n in v)
        rng.shuffle(rest)
        need = min(args.per_center, n_avail) - len(take)
        take += rest[:max(0, need)]
        short += args.per_center - len(take)
        for n in take:
            chosen[n] = c
    if short > 0:   # 待决策 #2：某中心不足 8 张 → 该中心取全部，其余中心补到总数
        spare = sorted(n for c in by_center for v in by_center[c].values() for n in v
                       if n not in chosen)
        rng.shuffle(spare)
        for n in spare[:short]:
            chosen[n] = idx[n][0]
    rows = []
    for n in sorted(chosen):
        tif = find_c17_tif(n, tif_dir)
        if tif is None and args.extract and not args.dry_run:
            _, zp, member = idx[n]
            dst = os.path.join(tif_dir, f"{n}.tif")
            print(f"[make_split] extract {member} from {zp} -> {dst}", flush=True)
            extract_from_zip(zp, member, dst)
            tif = dst
        if tif is None:
            excl.append({"slide": n, "set": "c17-eval", "reason": "tif not found (not extracted)"})
            continue
        rows.append({"slide": n, "source_name": n, "split": "val", "class": lab[n],
                     "center": f"c17-{chosen[n]}", "_tif": tif})
    return rows


def main_full(args):
    conv, lab = load_tables(args.splits_dir)
    excl = []
    rows = c16_full(conv, lab, excl) if args.set_name == "c16" else c17_eval(lab, excl, args)
    for split in ("train", "val"):
        c = Counter(r["class"] for r in rows if r["split"] == split)
        if c:
            print(f"[make_split] {args.set_name} {split}: {sum(c.values())} {dict(sorted(c.items()))}")
    if args.set_name == "c17-eval":
        print("[make_split] per center:",
              dict(sorted(Counter(r["center"] for r in rows).items())))
    print(f"[make_split] excluded {len(excl)}: "
          f"{dict(Counter(e['set'] + ': ' + e['reason'] for e in excl).most_common())}")
    if args.dry_run:
        return
    out_csv = os.path.join(args.splits_dir, f"{args.set_name}.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FULL_COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (r["split"] != "train", r["slide"])))
    print(f"[make_split] wrote {len(rows)} rows -> {out_csv}")
    if args.exclusions_out:
        with open(args.exclusions_out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["slide", "source_name", "set", "reason"])
            w.writeheader()
            w.writerows(excl)
    link_dir = os.path.join(args.link_root, LINK_DIRS[args.set_name])
    os.makedirs(link_dir, exist_ok=True)
    for r in rows:
        for src, dst in ((r["_tif"], os.path.join(link_dir, r["slide"] + ".tif")),
                         (os.path.join(CPLUS_ANN, r["source_name"] + ".xml"),
                          os.path.join(link_dir, r["slide"] + ".xml"))):
            src = os.path.realpath(src)
            if os.path.islink(dst) or os.path.exists(dst):
                os.remove(dst)
            os.symlink(src, dst)
    print(f"[make_split] linked {2 * len(rows)} files in {link_dir}")


# ---------------- v0.3.10（任务书 36-C）：注册表数据集（panda） ----------------

def main_registry(args):
    reg = DATASETS[args.set_name]
    rng = random.Random(args.seed)
    stats = list(csv.DictReader(open(os.path.join(args.splits_dir, reg["stats_csv"]))))
    cand = [r for r in stats if r["data_provider"] == reg["provider"]
            and int(r["n_polygons"] or 0) >= 1]
    fracs = [float(r["cancer_frac"]) for r in cand]
    cuts, fallback = tier_cuts(fracs, reg["cuts"], reg["min_per_tier"])
    default_n = Counter(tier_of(f, reg["cuts"]) for f in fracs)
    print(f"[make_split] {args.set_name} candidates: {len(cand)}; "
          f"default cuts {reg['cuts']} -> {[default_n[k] for k in range(3)]}; "
          f"using cuts ({cuts[0]:.5f}, {cuts[1]:.5f})" + (" (tertiles)" if fallback else ""))
    if len(cand) < reg["min_total"]:
        raise SystemExit(f"candidates {len(cand)} < {reg['min_total']}")
    n_total = min(reg["n_total"], len(cand))
    by_tier = defaultdict(lambda: defaultdict(list))
    info = {}
    for r in cand:
        k = tier_of(float(r["cancer_frac"]), cuts)
        by_tier[k][int(r["isup_grade"])].append(r["image_id"])
        info[r["image_id"]] = r
    rows = []
    for k, tier in enumerate(reg["tiers"]):
        n_tier = n_total // 3 + (1 if k < n_total % 3 else 0)
        picked = stratified_take(by_tier[k], n_tier, rng)      # 已按 ISUP 排好
        n, n_val = len(picked), int(round(len(picked) * reg["val_frac"]))
        for i, (_, iid) in enumerate(picked):
            # val 在按 ISUP 排好的序列里等间隔取 → 档内 train / val 的 ISUP 构成相同
            is_val = (i + 1) * n_val // n > i * n_val // n
            rows.append({"slide": iid, "source_name": iid, "split": "val" if is_val else "train",
                         "class": tier, "center": reg["provider"],
                         "isup_grade": info[iid]["isup_grade"],
                         "cancer_frac": info[iid]["cancer_frac"]})
    for split in ("train", "val"):
        c = Counter(r["class"] for r in rows if r["split"] == split)
        print(f"[make_split] {args.set_name} {split}: {sum(c.values())} {dict(c)}")
    if args.dry_run:
        return
    out_csv = os.path.join(args.splits_dir, reg["out_csv"])
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=REGISTRY_COLUMNS)
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (r["split"] != "train", r["slide"])))
    print(f"[make_split] wrote {len(rows)} rows -> {out_csv}")
    link_dir = os.path.join(args.link_root, reg["link_dir"])
    os.makedirs(link_dir, exist_ok=True)
    for r in rows:
        for pat, ext in ((reg["image"], ".tif"), (reg["annotation"], ".xml")):
            src = os.path.realpath(os.path.join(reg["root"], pat.format(id=r["slide"])))
            dst = os.path.join(link_dir, r["slide"] + ext)
            if os.path.islink(dst) or os.path.exists(dst):
                os.remove(dst)
            os.symlink(src, dst)
    print(f"[make_split] linked {2 * len(rows)} files in {link_dir}")


if __name__ == "__main__":
    main()
