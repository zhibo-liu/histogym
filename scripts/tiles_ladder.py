"""任务书 47-A：方法 × L 的 tiles_observed 均值（口径同表 II：训练类 sto 各条平均；VLM det；参照按各自记录）。

    python scripts/tiles_ladder.py --out records/<date>-lesion-ladder-examples
输出 `tiles-ladder.csv`：行 = 方法，列 = L2 … L9、full；记录缺失记 NA。
"""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ladder47 as X  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    a = p.parse_args()
    rows = []
    for m in X.METHODS:
        r = {"method": m}
        for L in X.TIERS:
            try:
                r["L" + L if L != "full" else "full"] = f"{X.episodes(m, L)['tiles_observed'].mean():.2f}"
            except FileNotFoundError:
                r["L" + L if L != "full" else "full"] = "NA"
        rows.append(r)
    os.makedirs(a.out, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "tiles-ladder.csv"), index=False)
    print(pd.DataFrame(rows).to_string())


if __name__ == "__main__":
    main()
