"""任务书 41-B：关键比较的配对差值 + 按切片聚类的自助 CI；也提供 41-C 用的逐窗口分数读取（`window_scores`）。

    python scripts/paired_stats.py --out records/<date>-cluster-ci [--reps 10000]

配对单位 = 窗口；方法的窗口分数 = 该窗口在全部 seed、全部 sto 条上的平均成功率（det 的方法 = 0 / 1，
参照线 = 各条均值）。差 = 方法 1 − 方法 2，在两方法窗口的交集上；自助单位 = 切片（抽中切片的全部窗口入样），
`reps` 次，rng 种子 0；p_boot = 自助均值差 ≤ 0 的比例。逐 episode 来源同 `paper_stats.py`（只读已有记录）。
输出 `paired.csv`：tier, method1, method2, n_windows, n_slides, diff, ci_lo, ci_hi, p_boot。
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import benchmark as B  # noqa: E402
import paper_stats as P  # noqa: E402

REFDIR = "records/2026-09-30-references/policies"
GAPDIR = "records/2026-10-14-paper-gaps/policies"
WINDOWS = "splits/c16-eval-windows.csv"
Lfile = {"full": "Lnull", "7": "L7", "5": "L5", "3": "L3"}

_cache = {}


def _norm(ser):
    """index slide|L|window -> slide|window（档由调用方固定）。"""
    ser = ser.copy()
    ser.index = [k.split("|")[0] + "|" + k.split("|", 2)[2] for k in ser.index]
    return ser


def _rl(names, mode="sto"):
    by = {}
    for n in names:
        sc = P.run_scores(n, miss := [])
        if sc is None or mode not in sc:
            raise FileNotFoundError(n)
        by[n] = _norm(sc[mode])
    keys = sorted(set.intersection(*[set(s.index) for s in by.values()]))
    return pd.concat([s[keys] for s in by.values()], axis=1).mean(axis=1)


def _ref(path, tier):
    wt = _cache.setdefault("wt", B.load_windows(WINDOWS))
    df = B.attach_windows(pd.read_csv(path), None if tier == "full" else int(tier), wt)
    return _norm(df.groupby("key")["success"].mean())


def _il(method, tier, mode="sto"):
    grid = B.load_grid("configs/benchmark-main.yaml")
    wt = _cache.setdefault("wt", B.load_windows(WINDOWS))
    out = []
    for meta, df in B.il_groups(grid, wt):
        if meta["algo"] == method and meta["encoder"] == "virchow2" and meta["L"] == tier:
            out.append(_norm(df[df["mode"] == mode].groupby("key")["success"].mean()))
    if not out:
        raise FileNotFoundError(f"{method} {tier}")
    keys = sorted(set.intersection(*[set(s.index) for s in out]))
    return pd.concat([s[keys] for s in out], axis=1).mean(axis=1)


def _vlm(path):
    df = pd.read_csv(path)
    df = df[df["mode"] == "det"]
    return _norm(df.groupby("key")["success"].mean())


def _ppo_defaults(tier):
    grid = B.load_grid("configs/benchmark-main.yaml")
    names = [r["name"] for r in B.expand(grid) if r["algo"] == "ppo" and r["encoder"] == "virchow2"
             and str(B.lname(r["levels"])) == tier]
    return _rl(names)


TUNED = {"full": "tuned-A-lfull-s{s}", "5": "tuned-A-l5-s{s}", "7": "paper-B2-lr1e-4-n2048-e0-s{s}"}
CLS = {"full": "cls-A-lfull-s{s}", "5": "cls-A-l5-s{s}", "7": "cls-A-l7-s{s}"}   # 43：PPO tuned + obs_cls
Z4CLS = {"full": "z4cls-A-lfull-s{s}", "5": "z4cls-A-l5-s{s}", "7": "z4cls-A-l7-s{s}"}   # 44：PPO tuned + z4 + obs_cls
Z4 = {"full": "close-C-z4-lfull-s{s}", "5": "close-C-z4-l5-s{s}", "7": "close-C-z4-l7-s{s}"}
VLM = {
    "vlm-deepseek": "results/vlm/deepseek/vlm-deepseek-deepseek-flash-step-navigate-7-montage-L{L}-t0-episodes.csv",
    "vlm-qwen": "results/vlm/qwen/vlm-qwen-qwen3.7-plus-step-navigate-7-separate-L{L}-t0-episodes.csv",
}


def window_scores(method, tier):
    """-> Series(slide|window -> 分数)。"""
    k = (method, tier)
    if k in _cache:
        return _cache[k]
    lf = Lfile[tier]
    if method == "ppo-defaults":
        s = _ppo_defaults(tier)
    elif method == "ppo-tuned":
        s = _rl([TUNED[tier].format(s=i) for i in (0, 1, 2)])
    elif method == "ppo-tuned-cls":
        s = _rl([CLS[tier].format(s=i) for i in (0, 1, 2)])
    elif method == "ppo-tuned-z4-cls":
        s = _rl([Z4CLS[tier].format(s=i) for i in (0, 1, 2)])
    elif method == "ppo-tuned-z4":
        s = _rl([Z4[tier].format(s=i) for i in (0, 1, 2)])
    elif method == "dagger":
        s = _il("dagger-bfs", tier)
    elif method in VLM:
        s = _vlm(VLM[method].format(L="full" if tier == "full" else tier))
    elif method in ("classifier-descent", "surprise-scan"):
        s = _ref(f"{REFDIR}/{method}-virchow2-c16val-{lf}.csv", tier)
    elif method == "abmil-top5":
        s = _ref(f"{REFDIR}/abmil-virchow2-c16val-{lf}-k5.csv", tier)
    elif method in ("beam-b2", "beam-b8"):
        s = _ref(f"{GAPDIR}/classifier-beam-virchow2-c16val-{lf}-b{method[-1]}.csv", tier)
    elif method == "coarse-descent-k2":
        s = _ref(f"{GAPDIR}/exhaustive-level-virchow2-c16val-{lf}-k2.csv", tier)
    else:
        raise KeyError(method)
    _cache[k] = s
    return s


def boot_ci(x, slides, reps, seed=0):
    """x (n,) 单位分数，slides (n,) 切片编号 -> (均值, lo, hi, 自助均值数组)。"""
    cm = P.cluster_means(np.asarray(x, float)[None, :], slides, reps, np.random.default_rng(seed))
    lo, hi = np.percentile(cm, [2.5, 97.5])
    return float(np.mean(x)), float(lo), float(hi), cm


# (tier, 方法 1, 方法 2)：任务书 41 §0 的七组
PAIRS = [("full", "dagger", "beam-b2"),
         ("full", "ppo-tuned", "classifier-descent"),
         ("full", "ppo-tuned-z4", "classifier-descent"),
         ("7", "ppo-tuned", "classifier-descent"),
         ("5", "ppo-tuned", "classifier-descent"),
         ("7", "ppo-tuned-z4", "classifier-descent"),
         ("5", "ppo-tuned-z4", "classifier-descent")]


# 43：任务书 43 §0 的五组
PAIRS_CLS = [("full", "ppo-tuned-cls", "ppo-tuned"),
             ("full", "ppo-tuned-cls", "classifier-descent"),
             ("full", "ppo-tuned-cls", "beam-b2"),
             ("7", "ppo-tuned-cls", "classifier-descent"),
             ("5", "ppo-tuned-cls", "classifier-descent")]


# 44：任务书 44 §0 的六组
PAIRS_Z4CLS = [("full", "ppo-tuned-z4-cls", "ppo-tuned-cls"),
               ("full", "ppo-tuned-z4-cls", "ppo-tuned-z4"),
               ("full", "ppo-tuned-z4-cls", "classifier-descent"),
               ("full", "ppo-tuned-z4-cls", "beam-b2"),
               ("7", "ppo-tuned-z4-cls", "classifier-descent"),
               ("5", "ppo-tuned-z4-cls", "classifier-descent")]


def paired(tier, m1, m2, reps):
    a, b = window_scores(m1, tier), window_scores(m2, tier)
    keys = sorted(set(a.index) & set(b.index))
    d = (a[keys] - b[keys]).to_numpy()
    sl = P.slide_ids(keys)
    mean, lo, hi, cm = boot_ci(d, sl, reps)
    return {"tier": tier, "method1": m1, "method2": m2, "n_windows": len(keys),
            "n_slides": int(sl.max()) + 1, "mean1": float(a[keys].mean()), "mean2": float(b[keys].mean()),
            "diff": mean, "ci_lo": lo, "ci_hi": hi, "p_boot": float((cm <= 0).mean())}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--reps", type=int, default=10000)
    p.add_argument("--set", choices=["41", "cls", "44"], default="41", help="cls = 任务书 43 的五组 → paired-cls.csv")
    a = p.parse_args()
    pairs = {"41": PAIRS, "cls": PAIRS_CLS, "44": PAIRS_Z4CLS}[a.set]
    rows = [paired(t, m1, m2, a.reps) for t, m1, m2 in pairs]
    df = pd.DataFrame(rows)
    os.makedirs(a.out, exist_ok=True)
    df.to_csv(os.path.join(a.out, {"41": "paired.csv", "cls": "paired-cls.csv", "44": "paired-z4cls.csv"}[a.set]), index=False, float_format="%.4f")
    print(df.to_string())


if __name__ == "__main__":
    main()
