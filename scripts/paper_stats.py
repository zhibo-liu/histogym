"""论文主表 / 难度曲线的 95% CI（任务书 37-E；统计口径 06 §19.2 L6：均值 + CI 为主，IQM 进补充）。

    python scripts/paper_stats.py --out paper/figures/data \\
        [--copy records/<date>-paper-gaps] [--reps 10000]

单位 = (seed, 窗口) 的成功分数：sto = 该窗口 8 条采样的成功率，det = 0 / 1，参照策略 = 该窗口各条的均值
（确定性参照 1 条；random 8 条）。每格一个矩阵 M (n_seed, n_window)（各 seed 的窗口取交集）：
  - mean                = M 的均值；
  - ci_lo / ci_hi       = **分层自助**：按 seed 分层、每层内对窗口有放回重抽 n_window 个，`reps` 次，
                          均值的 2.5 / 97.5 百分位（rliable `get_interval_estimates` 的做法，统计量换成均值、
                          层 = seed）；
  - seed_ci_lo / hi     = **seed 级自助**：以 seed 为单位有放回重抽 n_seed 个（窗口不动），同样 `reps` 次；
                          n_seed = 1（参照策略）记 NA；
  - seed_min / seed_max = 各 seed 均值的最小 / 最大；
  - iqm / iqm_lo / iqm_hi = 摊平后的四分位均值与同一分层自助下的区间（补充材料）。
逐 episode 来源（全部只读）：
  - RL：`runs/*-<run>/eval-final.csv`（`benchmark.py --collect` 的离线评估，det 1 + sto 8 / 窗口）；
  - IL（bc-bfs / dagger-bfs）：`runs/*-<run>/log/eval_{det,sto}_episodes.csv` 的最后一轮；
  - 参照：`run_policy.py` 的 CSV（`configs/benchmark-main.yaml` 的 `refs` + `--refs` 追加的 glob）。
缺文件的格子整行记 NA（任务书 §3 #7），stdout 列出。

paper-ci-main.csv ：主表网格（`--main_grid`）的每格 = 方法 × 编码器 × L ∈ {3, 5, 7, full} × {det, sto}，
                    加参照 / IL 行、`--refs` 的新参照线。
paper-ci-curve.csv：难度曲线（`--curve_grid` = 35 的 benchmark-gap2.yaml）PPO × virchow2 × L = 2…9 + full
                    × ent_coef {0, 0.01}；`seed_set = all` 用该点全部 seed（主表四档与 L4 / 6 / 8 是 5 个），
                    `seed_set = s0-2` 只用 seed 0–2（与 ent_coef 0.01 的 3 seeds 对齐）；另加 random /
                    bfs / classifier-descent 各 L 的参照点，和 `--extra_curve` 给的 run 组（37-B）；
                    `--tuned_grid`（38-A）再加 method = ppo-tuned 的 L = 2…9 + full（L=7 = 37-B2）。
列：method, encoder, L, ent_coef, mode, n_seeds, n_windows, mean, ci_lo, ci_hi, seed_ci_lo, seed_ci_hi,
    seed_min, seed_max, iqm, iqm_lo, iqm_hi, seed_set
"""
import argparse
import glob
import os
import re
import shutil
import sys

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import benchmark as B  # noqa: E402

COLS = ["method", "encoder", "L", "ent_coef", "mode", "n_seeds", "n_windows", "mean", "ci_lo",
        "ci_hi", "seed_ci_lo", "seed_ci_hi", "seed_min", "seed_max", "iqm", "iqm_lo", "iqm_hi",
        "seed_set"]
L_SORT = {str(i): i for i in range(1, 12)}
L_SORT["full"] = 99


def iqm_rows(x):
    """x (..., n) -> 沿最后一维的四分位均值（去掉两端各 25%，同 scipy.stats.trim_mean(0.25)）。"""
    x = np.sort(x, axis=-1)
    n = x.shape[-1]
    cut = int(0.25 * n)
    return x[..., cut:n - cut].mean(axis=-1)


# 41-A：--cluster slide 时 CLUSTER["rng"] 是另一个独立的随机数流（种子 = --seed + 1），
# 主 rng 的消耗顺序不变 → 原 CI 列逐位不变，只多两列 ci_lo_slide / ci_hi_slide。
CLUSTER = {"on": False, "rng": None}
CLUSTER_COLS = ["ci_lo_slide", "ci_hi_slide"]


def slide_ids(keys):
    """窗口 key（slide|L|window）-> 切片编号，按首次出现的顺序编（每切片一个窗口时 = 窗口顺序）。"""
    seen = {}
    return np.array([seen.setdefault(k.split("|")[0], len(seen)) for k in keys])


def cluster_means(M, slides, reps, rng):
    """按切片聚类的分层自助：每个 seed 层内对**切片**有放回抽 K 张（K = 切片数），被抽中切片的全部窗口
    都进样本；层内均值 = 抽中窗口的平均，总均值 = 各层均值的平均。返回 (reps,) 的均值。
    每张切片只有一个窗口时与逐窗口自助同分布（同种子同数值）。"""
    S, W = M.shape
    K = int(slides.max()) + 1
    n_k = np.bincount(slides, minlength=K).astype(float)                    # (K,)
    ssum = np.stack([np.bincount(slides, weights=M[s], minlength=K) for s in range(S)])  # (S, K)
    out = np.empty(reps)
    chunk = max(1, min(reps, 2_000_000 // max(S * K, 1)))
    for i in range(0, reps, chunk):
        n = min(chunk, reps - i)
        idx = rng.integers(K, size=(n, S, K))
        off = (np.arange(n * S) * K).reshape(n, S, 1)
        cnt = np.bincount((idx + off).ravel(), minlength=n * S * K).reshape(n, S, K)
        out[i:i + n] = ((cnt * ssum).sum(2) / (cnt * n_k).sum(2)).mean(1)
    return out


def stats(M, reps, rng, slides=None):
    """M (n_seed, n_window) -> dict（见模块说明）。slides 给了且 CLUSTER 开着，再加 ci_lo_slide / ci_hi_slide。"""
    S, W = M.shape
    out = {"n_seeds": S, "n_windows": W, "mean": float(M.mean()),
           "seed_min": float(M.mean(1).min()), "seed_max": float(M.mean(1).max()),
           "iqm": float(iqm_rows(M.reshape(-1)))}
    means, iqms = np.empty(reps), np.empty(reps)
    chunk = max(1, min(reps, 4_000_000 // max(S * W, 1)))
    rows = np.arange(S)[None, :, None]
    for i in range(0, reps, chunk):
        n = min(chunk, reps - i)
        idx = rng.integers(W, size=(n, S, W))
        R = M[rows, idx]                               # (n, S, W)：每个 seed 各自重抽窗口
        means[i:i + n] = R.mean(axis=(1, 2))
        iqms[i:i + n] = iqm_rows(R.reshape(n, -1))
    out["ci_lo"], out["ci_hi"] = (float(v) for v in np.percentile(means, [2.5, 97.5]))
    if CLUSTER["on"] and slides is not None:
        cm = cluster_means(M, slides, reps, CLUSTER["rng"])
        out["ci_lo_slide"], out["ci_hi_slide"] = (float(v) for v in np.percentile(cm, [2.5, 97.5]))
    out["iqm_lo"], out["iqm_hi"] = (float(v) for v in np.percentile(iqms, [2.5, 97.5]))
    if S > 1:
        sm = M.mean(1)
        bs = sm[rng.integers(S, size=(reps, S))].mean(1)
        out["seed_ci_lo"], out["seed_ci_hi"] = (float(v) for v in np.percentile(bs, [2.5, 97.5]))
    else:
        out["seed_ci_lo"] = out["seed_ci_hi"] = float("nan")
    return out


def matrix(by_seed, with_slides=False):
    """{seed: Series(key -> 分数)} -> M (n_seed, n_window)，窗口取各 seed 的交集。
    with_slides=True 时同时返回每列窗口所属的切片编号。"""
    keys = sorted(set.intersection(*[set(s.index) for s in by_seed.values()]))
    M = np.array([[by_seed[k][w] for w in keys] for k in sorted(by_seed)], dtype=float)
    return (M, slide_ids(keys)) if with_slides else M


def run_scores(name, missing):
    """-> {mode: Series(key -> 分数)}；没有 eval-final.csv 返回 None 并记进 missing。"""
    ds = [d for d in sorted(glob.glob(os.path.join("runs", f"*-{name}")))
          if os.path.exists(os.path.join(d, "eval-final.csv"))]
    if not ds:
        missing.append(name)
        return None
    df = pd.read_csv(os.path.join(ds[-1], "eval-final.csv"))
    return {m: g.groupby("key")["success"].mean() for m, g in df.groupby("mode")}


def cell_rows(meta, by_mode_seed, reps, rng, expect_seeds=None):
    """by_mode_seed = {mode: {seed: Series}} -> 每个 mode 一行。"""
    rows = []
    for mode in sorted(by_mode_seed):
        by_seed = by_mode_seed[mode]
        row = dict(meta, mode=mode)
        if not by_seed or (expect_seeds and len(by_seed) < expect_seeds):
            row.update({c: "NA" for c in COLS if c not in row})
            row["n_seeds"] = len(by_seed)
        else:
            M, sl = matrix(by_seed, with_slides=True)
            row.update(stats(M, reps, rng, slides=sl))
        rows.append(row)
    return rows


def main_table(args, rng, missing):
    grid = B.load_grid(args.main_grid)
    runs = B.expand(grid)
    cells = {}
    for r in runs:
        key = (r["algo"], r["encoder"], str(B.lname(r["levels"])))
        cells.setdefault(key, []).append(r)
    rows = []
    for (algo, enc, L), rs in cells.items():
        by = {"det": {}, "sto": {}}
        for r in rs:
            sc = run_scores(r["name"], missing)
            if sc is None:
                continue
            for m in by:
                if m in sc:
                    by[m][r["seed"]] = sc[m]
        rows += cell_rows({"method": algo, "encoder": enc, "L": L, "ent_coef": 0.0,
                           "seed_set": "all"}, by, args.reps, rng, expect_seeds=len(rs))
    wt = B.load_windows(grid.get("eval_windows", "splits/c16-eval-windows.csv"))
    # IL
    il = {}
    for meta, df in B.il_groups(grid, wt):
        for mode, ser in B.per_window_scores(df).items():
            il.setdefault((meta["algo"], meta["encoder"], meta["L"]), {}).setdefault(
                mode, {})[meta["seed"]] = ser
    for (algo, enc, L), by in il.items():
        rows += cell_rows({"method": algo, "encoder": enc, "L": L, "ent_coef": "",
                           "seed_set": "all"}, by, args.reps, rng)
    # 参照（主表的 refs + 追加的）
    grid2 = dict(grid, refs=list(grid.get("refs") or []) + list(args.refs or []))
    for meta, df in ref_groups_any(grid2, wt):
        ser = df.groupby("key")["success"].mean()
        rows += cell_rows({"method": meta["algo"], "encoder": meta["encoder"], "L": meta["L"],
                           "ent_coef": "", "seed_set": "all"}, {"ref": {0: ser}}, args.reps, rng)
    return rows


def ref_groups_any(grid, wt, levels=None):
    """同 benchmark.ref_groups，但不限 L ∈ {3, 5, 7, full}（levels 给了就只取这些），
    并认 `-k<k>` / `-b<b>` 后缀（37-A 的新参照线：method@k2 / method@b4）。"""
    out, seen = [], set()
    for pat in grid.get("refs") or []:
        for path in sorted(glob.glob(pat)):
            base = os.path.basename(path)[:-4]
            if "-c16val-" not in base or base in seen:
                continue
            seen.add(base)
            head, rest = base.split("-c16val-")
            parts = rest.split("-")
            L = parts[0][1:]
            L = "full" if L in ("null", "None", "full") else L
            if levels is not None and L not in levels:
                continue
            method, enc = head, "—"
            for e in B.ENCODERS:
                if head.endswith("-" + e):
                    method, enc = head[: -len(e) - 1], e
            if len(parts) > 1:
                suf = parts[1]
                method = f"{method}@{suf[1:] if method == 'abmil' else suf}"
            df = B.attach_windows(pd.read_csv(path), None if L == "full" else int(L), wt)
            out.append(({"algo": method, "encoder": enc, "L": L}, df))
    return out


def curve(args, rng, missing):
    with open(args.curve_grid) as f:
        g = yaml.safe_load(f)
    prefix = g.get("name_prefix", "abl")
    entries = {}       # variant -> (pattern, seeds)
    for ex in g.get("extra") or []:
        entries[ex["variant"]] = (ex.get("name") or f"{prefix}-{ex['group']}-{ex['variant']}-s{{seed}}",
                                  ex.get("seeds", g["seeds"]))
    for b in g.get("baselines") or []:
        entries[b["variant"]] = (b["run"], b.get("seeds", g["seeds"]))
    rows = []
    for variant, (pat, seeds) in entries.items():
        m = re.fullmatch(r"(ent-)?l(\w+)", variant)
        if not m:
            continue
        ent, L = (0.01 if m.group(1) else 0.0), m.group(2)
        sc = {s: run_scores(pat.format(seed=s), missing) for s in seeds}
        sets = [("all", list(seeds))]
        if len(seeds) > 3:
            sets.append(("s0-2", [0, 1, 2]))
        for tag, ss in sets:
            by = {mode: {s: sc[s][mode] for s in ss if sc[s] is not None and mode in sc[s]}
                  for mode in ("det", "sto")}
            rows += cell_rows({"method": "ppo", "encoder": g["encoder"], "L": L, "ent_coef": ent,
                               "seed_set": tag}, by, args.reps, rng, expect_seeds=len(ss))
    # --extra_curve "method|L|ent_coef|run 名模式|seeds"
    for spec in args.extra_curve or []:
        method, L, ent, pat, seeds = spec.split("|")
        seeds = [int(s) for s in seeds.split(",")]
        sc = {s: run_scores(pat.format(seed=s), missing) for s in seeds}
        by = {mode: {s: sc[s][mode] for s in seeds if sc[s] is not None and mode in sc[s]}
              for mode in ("det", "sto")}
        rows += cell_rows({"method": method, "encoder": g["encoder"], "L": L,
                           "ent_coef": float(ent), "seed_set": "all"}, by, args.reps, rng,
                          expect_seeds=len(seeds))
    wt = B.load_windows("splits/c16-eval-windows.csv")
    for meta, df in ref_groups_any({"refs": args.curve_refs}, wt):
        if meta["algo"] not in ("random", "bfs", "classifier-descent") or (
                meta["encoder"] not in ("—", g["encoder"])):
            continue
        ser = df.groupby("key")["success"].mean()
        rows += cell_rows({"method": meta["algo"], "encoder": meta["encoder"], "L": meta["L"],
                           "ent_coef": "", "seed_set": "all"}, {"ref": {0: ser}}, args.reps, rng)
    # v0.3.12（38-A）：--tuned_grid 的整条梯子，method = ppo-tuned。放在最后算，rng 的消耗顺序
    # 对旧行不变 → 旧行逐位不变，只多行。
    if args.tuned_grid:
        rows += tuned_rows(args, rng, missing)
    # v0.3.13（40-A / 40-C）：--tail_curve / --tail_refs 同 --extra_curve / --curve_refs 的格式，
    # 但放在 tuned 之后算 → 38 版的全部行逐位不变，只多行
    for spec in args.tail_curve or []:
        method, L, ent, pat, seeds = spec.split("|")
        seeds = [int(s) for s in seeds.split(",")]
        sc = {s: run_scores(pat.format(seed=s), missing) for s in seeds}
        by = {mode: {s: sc[s][mode] for s in seeds if sc[s] is not None and mode in sc[s]}
              for mode in ("det", "sto")}
        rows += cell_rows({"method": method, "encoder": g["encoder"], "L": L,
                           "ent_coef": float(ent), "seed_set": "all"}, by, args.reps, rng,
                          expect_seeds=len(seeds))
    if args.tail_refs:
        for meta, df in ref_groups_any({"refs": args.tail_refs}, wt):
            ser = df.groupby("key")["success"].mean()
            rows += cell_rows({"method": meta["algo"], "encoder": meta["encoder"],
                               "L": meta["L"], "ent_coef": "", "seed_set": "all"},
                              {"ref": {0: ser}}, args.reps, rng)
    return rows


def tuned_rows(args, rng, missing):
    """benchmark-tuned.yaml 的 extra（tuned-A-l<L>）+ baselines（L=7 = 37-B2）→ 每 L 的 det / sto。"""
    with open(args.tuned_grid) as f:
        g = yaml.safe_load(f)
    prefix = g.get("name_prefix", "abl")
    entries = {}
    for ex in g.get("extra") or []:
        entries[ex["variant"]] = (ex.get("name") or f"{prefix}-{ex['group']}-{ex['variant']}-s{{seed}}",
                                  ex.get("seeds", g["seeds"]))
    for b in g.get("baselines") or []:
        entries[b["variant"]] = (b["run"], b.get("seeds", g["seeds"]))
    rows = []
    for variant, (pat, seeds) in sorted(entries.items(), key=lambda kv: L_SORT[kv[0][1:]]):
        L = re.fullmatch(r"l(\w+)", variant).group(1)
        sc = {s: run_scores(pat.format(seed=s), missing) for s in seeds}
        by = {mode: {s: sc[s][mode] for s in seeds if sc[s] is not None and mode in sc[s]}
              for mode in ("det", "sto")}
        rows += cell_rows({"method": "ppo-tuned", "encoder": g["encoder"], "L": L, "ent_coef": 0.0,
                           "seed_set": "all"}, by, args.reps, rng, expect_seeds=len(seeds))
    return rows


def write(rows, path):
    df = pd.DataFrame(rows).reindex(columns=COLS + (CLUSTER_COLS if CLUSTER["on"] else []))
    df["_L"] = df["L"].astype(str).map(L_SORT)
    df = df.sort_values(["method", "encoder", "ent_coef", "seed_set", "mode", "_L"],
                        kind="stable").drop(columns="_L")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    df.to_csv(path, index=False, float_format="%.4f")
    print(f"wrote {path} ({len(df)} rows)")
    return df


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--main_grid", default="configs/benchmark-main.yaml")
    p.add_argument("--curve_grid", default="configs/benchmark-gap2.yaml")
    p.add_argument("--refs", nargs="*", default=[],
                   help="追加进主表的参照 CSV glob（37-A 的 policies/*-c16val-L*.csv）")
    p.add_argument("--curve_refs", nargs="*",
                   default=["records/2026-09-29-scale/policies/*-c16val-L*.csv",
                            "records/2026-10-04-gap-experiments/policies/*-c16val-L2.csv",
                            "records/2026-09-30-references/policies/"
                            "classifier-descent-virchow2-c16val-L*.csv"])
    p.add_argument("--extra_curve", nargs="*", default=[],
                   help='追加到曲线表的 run 组："method|L|ent_coef|run 名模式（带 {seed}）|0,1,2"')
    p.add_argument("--tuned_grid", default=None,
                   help="38-A：configs/benchmark-tuned.yaml → 曲线表末尾加 method = ppo-tuned 的整条梯子")
    p.add_argument("--tail_curve", nargs="*", default=[],
                   help='40：同 --extra_curve，但排在 --tuned_grid 之后算（旧行逐位不变）')
    p.add_argument("--tail_refs", nargs="*", default=[],
                   help="40：参照 CSV glob（如 random-z4-c16val-L*.csv），排在最后算")
    p.add_argument("--out", default="paper/figures/data")
    p.add_argument("--copy", default=None, help="同时拷一份到这个目录（报告附件）")
    p.add_argument("--cluster", choices=["none", "slide"], default="none",
                   help="41-A：slide = 另算按切片聚类的 CI（ci_lo_slide / ci_hi_slide），输出文件名加 -cluster")
    p.add_argument("--reps", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    rng = np.random.default_rng(a.seed)
    missing = []
    CLUSTER["on"] = a.cluster == "slide"
    CLUSTER["rng"] = np.random.default_rng(a.seed + 1) if CLUSTER["on"] else None
    sfx = "-cluster" if CLUSTER["on"] else ""
    m = write(main_table(a, rng, missing), os.path.join(a.out, f"paper-ci-main{sfx}.csv"))
    c = write(curve(a, rng, missing), os.path.join(a.out, f"paper-ci-curve{sfx}.csv"))
    if a.copy:
        os.makedirs(a.copy, exist_ok=True)
        for f in (f"paper-ci-main{sfx}.csv", f"paper-ci-curve{sfx}.csv"):
            shutil.copy(os.path.join(a.out, f), os.path.join(a.copy, f))
    na = int((m["mean"].astype(str) == "NA").sum() + (c["mean"].astype(str) == "NA").sum())
    print(f"NA 行 {na}；缺 eval-final.csv 的 run {len(set(missing))}："
          + ", ".join(sorted(set(missing))[:40]))


if __name__ == "__main__":
    main()
