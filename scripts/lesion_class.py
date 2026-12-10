"""任务书 41-C：按病灶大小（macro / micro / itc）的成功率，整片与 L = 5 两档，按切片聚类 95% CI；医生三个指标。

    python scripts/lesion_class.py --out records/<date>-cluster-ci [--reps 10000]

输出 `lesion-class.csv`：who, method, tier, class, metric, n_windows, n_slides, mean, ci_lo_slide, ci_hi_slide。
方法 = RL / IL 取各 seed 的 sto（每窗口 8 条 × 各 seed 的平均）；VLM 与参照线按各自口径（VLM det、参照 ref）。
窗口的类别取评估窗口表 `splits/c16-eval-windows.csv` 的 label（与 `benchmark.py` 的 success_<class> 同一张表）；
医生取 human-episodes.csv 的 S 范围（in_c16 且 split = val），单位 = 一次阅片，聚类单位 = 切片。
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import benchmark as B  # noqa: E402
import paired_stats as PS  # noqa: E402
import paper_stats as P  # noqa: E402

METHODS = ["ppo-defaults", "ppo-tuned", "dagger", "vlm-deepseek", "vlm-qwen", "surprise-scan",
           "classifier-descent", "beam-b2", "beam-b8", "coarse-descent-k2", "abmil-top5"]
TIERS = ["full", "5"]
CLASSES = ["macro", "micro", "itc"]
HUMAN = "records/2026-10-03-human-reference/human-episodes.csv"


def label_map(tier):
    wt = B.load_windows(PS.WINDOWS)
    w = wt[wt["L"] == tier]
    return dict(zip(w["slide"] + "|" + w["window"], w["label"]))


def cell(x, slides, reps, seed=0):
    return PS.boot_ci(x, slides, reps, seed)[:3]


ENC = {"qrdqn": "gigapath-flash", "exhaustive(gigapath-flash)": "gigapath-flash", "random": "—", "bfs": "—"}
ALL_CLASSES = ["macro", "micro", "itc", "small", "all"]


def class_mask(labels, c):
    labels = np.asarray(labels)
    if c == "small":
        return np.isin(labels, ["micro", "itc"])
    if c == "all":
        return np.ones(len(labels), bool)
    return labels == c


def ladder_main(a):
    """任务书 47-A：全部方法 × L2–L9 + full × {macro, micro, itc, small, all}；输出 lesion-ladder.csv 与宽表。"""
    import ladder47 as X
    classes = a.classes.split(",")
    rows, wide = [], {}
    for m in X.METHODS:
        for L in X.TIERS:
            try:
                d = X.episodes(m, L)
            except FileNotFoundError as e:
                for c in classes:
                    rows.append({"method": m, "encoder": ENC.get(m, "virchow2"), "L": L, "class": c, "mode": "NA",
                                 "n_windows": "NA", "mean": "NA", "note": f"记录缺失：{e}"})
                continue
            mode = d["mode"].iloc[0]
            ws = d.groupby("wkey").agg(s=("success", "mean"), label=("label", "first"))
            for c in classes:
                sel = ws[class_mask(ws["label"], c)]
                if len(sel) == 0:
                    rows.append({"method": m, "encoder": ENC.get(m, "virchow2"), "L": L, "class": c, "mode": mode,
                                 "n_windows": 0, "mean": "NA", "note": "该档该类没有评估窗口"})
                    wide[(m, f"L{L}_{c}")] = "NA"
                    continue
                sl = P.slide_ids(list(sel.index))
                mean, lo, hi = cell(sel["s"].to_numpy(), sl, a.reps)
                rows.append({"method": m, "encoder": ENC.get(m, "virchow2"), "L": L, "class": c, "mode": mode,
                             "n_windows": len(sel), "n_slides": int(sl.max()) + 1, "mean": mean,
                             "ci_lo_slide": lo, "ci_hi_slide": hi, "note": ""})
                wide[(m, f"L{L}_{c}")] = f"{mean:.4f}"
    os.makedirs(a.out, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, "lesion-ladder.csv"), index=False, float_format="%.4f")
    cols = [f"L{L}_{c}" for c in classes for L in X.TIERS]
    w = pd.DataFrame([{"method": m, **{k: wide.get((m, k), "NA") for k in cols}} for m in X.METHODS])
    w.to_csv(os.path.join(a.out, "lesion-ladder-wide.csv"), index=False)
    print(df[df["mean"].astype(str) == "NA"][["method", "L", "class", "note"]].to_string())
    print(f"{len(df)} 行 -> {a.out}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--reps", type=int, default=10000)
    p.add_argument("--set", choices=["41", "cls", "44"], default="41", help="cls = 任务书 43：只算 ppo-tuned-cls（+ 对照）")
    p.add_argument("--tiers", choices=["default", "all"], default="default", help="all = L2…L9 + full（任务书 47）")
    p.add_argument("--methods", choices=["default", "all"], default="default", help="all = 47 §1 全表")
    p.add_argument("--classes", default="macro,micro,itc,small,all", help="只在 --tiers all 时用")
    a = p.parse_args()
    if a.tiers == "all" or a.methods == "all":
        return ladder_main(a)
    rows, na = [], []
    methods = {"41": METHODS, "cls": ["ppo-tuned-cls", "ppo-tuned", "classifier-descent"],
               "44": ["ppo-tuned-z4-cls", "ppo-tuned-cls", "ppo-tuned-z4", "classifier-descent"]}[a.set]
    for tier in TIERS:
        lab = label_map(tier)
        for m in methods:
            try:
                s = PS.window_scores(m, tier)
            except FileNotFoundError as e:
                na.append(f"{m}/{tier}: {e}")
                for c in CLASSES:
                    rows.append({"who": "agent", "method": m, "tier": tier, "class": c,
                                 "metric": "success", "n_windows": "NA", "mean": "NA"})
                continue
            cl = pd.Series({k: lab.get(k) for k in s.index})
            for c in CLASSES:
                ks = [k for k in s.index if cl[k] == c]
                x = s[ks].to_numpy()
                sl = P.slide_ids(ks)
                mean, lo, hi = cell(x, sl, a.reps)
                rows.append({"who": "agent", "method": m, "tier": tier, "class": c, "metric": "success",
                             "n_windows": len(ks), "n_slides": int(sl.max()) + 1, "mean": mean,
                             "ci_lo_slide": lo, "ci_hi_slide": hi})
    if a.set in ("cls", "44"):
        df = pd.DataFrame(rows)
        os.makedirs(a.out, exist_ok=True)
        df.to_csv(os.path.join(a.out, "lesion-class-cls.csv" if a.set == "cls" else "lesion-class-z4cls.csv"), index=False, float_format="%.4f")
        print(df.to_string(max_rows=200))
        print("NA:", na)
        return
    h = pd.read_csv(HUMAN)
    h = h[h["in_c16"] & (h["split"] == "val")]
    for c in CLASSES:
        g = h[h["class"] == c]
        sl = P.slide_ids(list(g["slide"] + "|"))
        for metric in ("reached_loose", "reached_strict", "correct"):
            x = g[metric].to_numpy(float)
            mean, lo, hi = cell(x, sl, a.reps)
            rows.append({"who": "human", "method": "pathologists", "tier": "full", "class": c,
                         "metric": metric, "n_windows": len(g), "n_slides": int(sl.max()) + 1,
                         "mean": mean, "ci_lo_slide": lo, "ci_hi_slide": hi})
    df = pd.DataFrame(rows)
    os.makedirs(a.out, exist_ok=True)
    df.to_csv(os.path.join(a.out, "lesion-class.csv"), index=False, float_format="%.4f")
    print(df.to_string(max_rows=200))
    print("NA:", na)


if __name__ == "__main__":
    main()
