"""
PANDA 子集的窗口统计（任务书 36-D）：按档 τ 规则、`max_step`、八档窗口表、与 c16 并表、
`L_full` 直方图。只读 `measure_slides.py` 的输出与窗口表。

    python scripts/panda_window_stats.py --out_dir records/<date>-panda-subset/windows

- τ 规则（06 §4）：每档取 {0.5, 0.25, 0.1, 0.05} 里最大的、使该档**每张 train 片**在
  z_target 半格网格上 ≥ 3 个成功位置的值；找不到 → 0.05（任务书 36 §3 #6）。
  读 `--summary`（哪个 τ 下测的都行，`n_succ_*` 列与 τ 无关）。
- `max_step` = clamp(4 × median(BFS), 20, 100)，train 的可解窗口；规则值 < BFS 最大 →
  max(规则值, 2 × BFS 最大)（26-C 的同一条）。
- `panda-window-stats.csv`：val 每档的候选 / 可解 / 评估窗口数、窗口内目标层 tile 数、bfs 中位、
  可解窗口 > 0 的切片比例（train / val）；`panda-vs-c16-windows.csv` 把 35-C 的
  `window-stats.csv` 并在右边。
"""

import argparse
import csv
import os
import statistics
from collections import Counter, defaultdict

THRESHOLDS = (0.5, 0.25, 0.1, 0.05)


def read(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def lkey(v):
    return (v == "null", int(v) if v != "null" else 0)


def tau_rule(summary, classes):
    """-> {class: (τ, {t: 最少成功位置}, {t: 不满足 ≥ 3 的张数}, 规则是否有解)}，只看 train。"""
    out = {}
    for c in classes:
        rows = [r for r in summary if r["split"] == "train" and r["label"] == c]
        mins = {t: min(int(r[f"n_succ_{t}"]) for r in rows) for t in THRESHOLDS}
        bad = {t: sum(int(r[f"n_succ_{t}"]) < 3 for r in rows) for t in THRESHOLDS}
        ok = [t for t in THRESHOLDS if mins[t] >= 3]
        out[c] = (max(ok) if ok else 0.05, mins, bad, bool(ok), len(rows))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--summary", default=None, help="默认 <out_dir>/measure-panda-summary.csv")
    p.add_argument("--levels", default=None, help="默认 <out_dir>/measure-panda-levels.csv")
    p.add_argument("--solvable", default="splits/panda-solvable.csv")
    p.add_argument("--eval_windows", default="splits/panda-eval-windows.csv")
    p.add_argument("--c16_stats",
                   default="records/2026-10-08-visuals-probes/windows/window-stats.csv")
    p.add_argument("--classes", default="lo,mid,hi")
    p.add_argument("--out_dir", required=True)
    a = p.parse_args()
    summary = read(a.summary or os.path.join(a.out_dir, "measure-panda-summary.csv"))
    levels = read(a.levels or os.path.join(a.out_dir, "measure-panda-levels.csv"))
    solv, evalw = read(a.solvable), read(a.eval_windows)
    split_of = {r["slide"]: r["split"] for r in summary}
    summ = {r["slide"]: r for r in summary}
    classes = a.classes.split(",")

    print("== 按档 τ 规则（train）==")
    print("| 档 | 切片 | " + " | ".join(f"最少成功位置 @{t}" for t in THRESHOLDS)
          + " | 规则值 | 不满足 ≥ 3 的切片数 |")
    print("|---|---|" + "---|" * len(THRESHOLDS) + "---|---|")
    rule = tau_rule(summary, classes)
    rows_tau = []
    for c in classes:
        tau, mins, bad, ok, n = rule[c]
        print(f"| {c} | {n} | " + " | ".join(str(mins[t]) for t in THRESHOLDS)
              + f" | **{tau}**{'' if ok else '（规则无解，取 0.05）'} | "
              + "; ".join(f"@{t}: {bad[t]}" for t in THRESHOLDS if bad[t]) + " |")
        rows_tau.append({"class": c, "n_train": n, "tau": tau, "rule_ok": int(ok),
                         **{f"min_succ_{t}": mins[t] for t in THRESHOLDS},
                         **{f"n_lt3_{t}": bad[t] for t in THRESHOLDS}})
    used = {r["label"]: r["tau"] for r in summary}
    print("tau_by_class =", {c: rule[c][0] for c in classes}, "；本次测量用的 τ：", used)

    lv_all = sorted({r["levels"] for r in levels}, key=lkey)
    steps = defaultdict(list)
    for w in solv:
        steps[(w["levels"], split_of[w["slide"]])].append(int(w["bfs_steps"]))
    print("\n== max_step（train 可解窗口）与可解切片比例 ==")
    print("| L | train 可解窗口 | BFS 中位 | BFS 最大 | 规则值 | 采用 | train 片 | 其中可解窗口 > 0 | 比例 | "
          "val 比例 |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    rows_ms, table = [], []
    n_eval, bfs_eval = Counter(), defaultdict(list)
    for r in evalw:
        if split_of[r["slide"]] == "val":
            n_eval[r["levels"]] += 1
            bfs_eval[r["levels"]].append(int(r["bfs_steps"]))
    for lv in lv_all:
        s = steps[(lv, "train")]
        med, mx = statistics.median(s), max(s)
        ms = min(100, max(20, round(4 * med)))
        use = ms if ms >= mx else max(ms, 2 * mx)
        frac = {}
        for sp in ("train", "val"):
            sub = [r for r in levels if r["levels"] == lv and r["split"] == sp]
            frac[sp] = (sum(int(r["n_solvable"]) > 0 for r in sub), len(sub))
        name = "full" if lv == "null" else lv
        print(f"| {name} | {len(s)} | {med} | {mx} | {ms} | **{use}** | {frac['train'][1]} | "
              f"{frac['train'][0]} | {frac['train'][0] / frac['train'][1]:.3f} | "
              f"{frac['val'][0] / frac['val'][1]:.3f} |")
        rows_ms.append({"L": name, "n_solvable_train": len(s), "bfs_median": med, "bfs_max": mx,
                        "rule": ms, "max_step": use,
                        "train_slides_solvable_frac": round(frac["train"][0] / frac["train"][1], 4),
                        "val_slides_solvable_frac": round(frac["val"][0] / frac["val"][1], 4)})
        sub = [r for r in levels if r["levels"] == lv and r["split"] == "val"]
        tiles = (statistics.median(int(summ[r["slide"]]["n_x"]) * int(summ[r["slide"]]["n_y"])
                                   for r in sub) if lv == "null" else 4 ** (int(lv) - 1))
        sv = steps[(lv, "val")]
        table.append({"L": name, "n_candidate": sum(int(r["n_cand"]) for r in sub),
                      "n_solvable": sum(int(r["n_solvable"]) for r in sub),
                      "n_eval": n_eval[lv], "target_tiles_per_window": tiles,
                      "bfs_median_solvable": statistics.median(sv) if sv else "",
                      "bfs_median_eval": statistics.median(bfs_eval[lv]) if bfs_eval[lv] else "",
                      "val_slides": len(sub),
                      "val_slides_solvable_frac": round(frac["val"][0] / frac["val"][1], 4)})

    def write(name, rows):
        path = os.path.join(a.out_dir, name)
        with open(path, "w", newline="") as f:
            cols = list(dict.fromkeys(k for r in rows for k in r))
            w = csv.DictWriter(f, fieldnames=cols, restval="")
            w.writeheader()
            w.writerows(rows)
        print("wrote", path)

    print()
    write("panda-tau-rule.csv", rows_tau)
    write("panda-max-step.csv", rows_ms)
    write("panda-window-stats.csv", table)
    if os.path.exists(a.c16_stats):
        c16 = {r["L"]: r for r in read(a.c16_stats)}
        both = []
        for r in table:
            c = c16.get(r["L"], {})
            both.append({"L": r["L"],
                         **{f"panda_{k}": v for k, v in r.items() if k != "L"},
                         **{f"c16_{k}": v for k, v in c.items() if k != "L"}})
        write("panda-vs-c16-windows.csv", both)

    lf = {sp: Counter(int(r["L_full"]) for r in summary if r["split"] == sp)
          for sp in ("train", "val")}
    allv = [int(r["L_full"]) for r in summary]
    tr = [int(r["L_full"]) for r in summary if r["split"] == "train"]
    print(f"L_full：全部 {dict(sorted(Counter(allv).items()))}，中位 {statistics.median(allv)}；"
          f"train L_full ≥ 7 比例 {sum(v >= 7 for v in tr) / len(tr):.3f}；"
          f"z_target == z_max：{all(r['z_target'] == r['z_max'] for r in summary)}；"
          f"z_whole {dict(Counter(r['z_whole'] for r in summary))}")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.6, 3.2), dpi=110)
    xs = sorted(set(allv))
    ax.bar([x - 0.2 for x in xs], [lf["train"][x] for x in xs], 0.4, label="train (350)")
    ax.bar([x + 0.2 for x in xs], [lf["val"][x] for x in xs], 0.4, label="val (150)")
    ax.set_xticks(xs)
    ax.set_xlabel("L_full = z_target - z_whole + 1 (start: whole, tile 256, offset 0)")
    ax.set_ylabel("slides")
    ax.set_title(f"PANDA-500 L_full (median {statistics.median(allv):g})", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out_dir, "l-full-hist.png"))
    print("wrote", os.path.join(a.out_dir, "l-full-hist.png"))


if __name__ == "__main__":
    main()
