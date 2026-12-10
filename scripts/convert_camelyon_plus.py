"""
Camelyon+ 的 xlsx 标签 / 映射转 csv（任务书 21 步骤 1，06 §2、§8）。

用法:
    python scripts/convert_camelyon_plus.py \\
        --root data/camelyon-plus --out_dir splits

读 `data/camelyon-plus/` 里的三个 xlsx（只读，不改原目录）：
  - Camelyon+(4-classes).xlsx : slide, label ∈ {negative, itc, micro, macro}
  - Camelyon+(2-classes).xlsx : slide, label ∈ {negative, tumor}（只作一致性核对）
  - name-convert.xlsx         : Origin Name（C16 原名）, New Name（Camelyon+ 名）

输出（进仓库，几十 KB）：
  - splits/camelyon-plus-labels.csv : slide,label（四分类；加一列 label2 = 二分类）
  - splits/name-convert.csv         : origin_name,new_name
"""

import argparse
import csv
import os


def read_sheet(path):
    import openpyxl
    wb = openpyxl.load_workbook(path, read_only=True)
    ws = wb.worksheets[0]
    rows = [r for r in ws.iter_rows(values_only=True) if r[0] is not None]
    wb.close()
    header, body = rows[0], rows[1:]
    return header, body


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="data/camelyon-plus")
    p.add_argument("--out_dir", default="splits")
    args = p.parse_args()

    h4, rows4 = read_sheet(os.path.join(args.root, "Camelyon+(4-classes).xlsx"))
    h2, rows2 = read_sheet(os.path.join(args.root, "Camelyon+(2-classes).xlsx"))
    hn, rowsn = read_sheet(os.path.join(args.root, "name-convert.xlsx"))
    print(f"headers: 4-classes {h4} | 2-classes {h2} | name-convert {hn}")

    label2 = {str(s).strip(): str(l).strip() for s, l in rows2}
    labels = []
    bad = []
    for s, l in rows4:
        s, l = str(s).strip(), str(l).strip()
        l2 = label2.get(s, "")
        # 一致性：四分类 negative ⇔ 二分类 negative
        if (l == "negative") != (l2 == "negative"):
            bad.append((s, l, l2))
        labels.append({"slide": s, "label": l, "label2": l2})

    os.makedirs(args.out_dir, exist_ok=True)
    out_labels = os.path.join(args.out_dir, "camelyon-plus-labels.csv")
    with open(out_labels, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["slide", "label", "label2"])
        w.writeheader()
        w.writerows(labels)

    conv = [{"origin_name": str(a).strip(), "new_name": str(b).strip()} for a, b in rowsn]
    out_conv = os.path.join(args.out_dir, "name-convert.csv")
    with open(out_conv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["origin_name", "new_name"])
        w.writeheader()
        w.writerows(conv)

    from collections import Counter
    print("label counts:", dict(Counter(r["label"] for r in labels)))
    print(f"wrote {len(labels)} rows -> {out_labels}")
    print(f"wrote {len(conv)} rows -> {out_conv}")
    if bad:
        print(f"WARNING: {len(bad)} slides 的 4-class / 2-class 阴阳不一致: {bad[:10]}")


if __name__ == "__main__":
    main()
