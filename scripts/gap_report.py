"""任务书 34 步骤 8：把 `benchmark.py --collect --grid configs/benchmark-gap.yaml` 的结果整理成报告用的表。

    python scripts/gap_report.py --out_dir records/<date>-gap-experiments/tables

读 results/gap-cells.csv、results/gap-table.csv 与各 run 的 progress.csv，写 Markdown + CSV：
  D.md / D.csv   变体 × L：sto 均值 / IQM [CI] / det / 各 seed / 熵末值 / 熵归零时刻 / ZOOM_IN 占比，与基线并排
  C.md           难度曲线各档（数据同 difficulty-curve.csv）
  E.md           quad vs seven 每档
  F.md           SFL 500k（32）/ 本书 500k、1M、1.5M 三个时刻 × 评估档
  G.md           dagger / PPO 直训 / dagger-init PPO × {7, full}，含 10k 步的第一个评估点
  concurrency.csv / concurrency.md   runs/benchmark-gap/queue.tsv 复原的并发数与逐分钟总 fps
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd


def f(v, d=3):
    return "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"%.{d}f" % v


def run_dir(name):
    hits = [d for d in sorted(glob.glob(os.path.join("runs", f"*-{name}")))
            if os.path.basename(d)[16:] == name and (
                os.path.exists(os.path.join(d, ".done"))
                or glob.glob(os.path.join(d, "checkpoint", "*_final.zip")))]
    return hits[-1] if hits else None


def entropy_stats(name, thresh=0.1):
    d = run_dir(name)
    if d is None:
        return {}
    p = pd.read_csv(os.path.join(d, "log", "progress.csv"))
    e = p[["time/total_timesteps", "rollout/policy_entropy"]].dropna()
    low = e[e["rollout/policy_entropy"] < thresh]
    out = {"ent_first_below": int(low["time/total_timesteps"].iloc[0]) if len(low) else None,
           "ent_last": float(e["rollout/policy_entropy"].iloc[-1]) if len(e) else np.nan,
           "ent_last10": float(e["rollout/policy_entropy"].tail(10).mean()) if len(e) else np.nan}
    if "train/entropy_loss" in p and p["train/entropy_loss"].notna().any():
        out["ent_policy_last"] = float(-p["train/entropy_loss"].dropna().iloc[-1])
    return out


def zoom_share(row, quad=False):
    cols = ["act_4", "act_5", "act_6", "act_7"] if quad else ["act_4"]
    return float(sum(row.get(c, 0.0) or 0.0 for c in cols))


def seeds_str(table, group, variant, tag="", mode="sto"):
    x = table[(table["group"] == group) & (table["variant"] == variant)
              & (table["tag"].fillna("") == tag) & (table["mode"] == mode)].sort_values("seed")
    return " / ".join("%.3f" % v for v in x["success_rate"]), list(x["run"])


def cell(cells, group, variant, tag="", mode="sto"):
    x = cells[(cells["group"] == group) & (cells["variant"] == variant)
              & (cells["tag"].fillna("") == tag) & (cells["mode"] == mode)]
    return None if x.empty else x.iloc[0]


def table_D(cells, table, out_dir):
    order = [("6", ["main-l6", "ent-l6", "sparse-l6"]), ("7", ["main-l7", "ent-l7", "sparse-l7"]),
             ("full", ["main-lfull", "ent-lfull", "sparse-lfull", "entsparse-lfull"])]
    lines = ["| L | 变体 | sto 均值 | sto IQM [95% CI] | det | success@8 | 各 seed（sto） | 熵末值（经验，各 seed） | "
             "策略解析熵末值（各 seed） | 熵 < 0.1 首次步数（各 seed） | ZOOM_IN 占比（sto） | no-op + STAY 以外的步占比* |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    rows = []
    for L, variants in order:
        for v in variants:
            s, d = cell(cells, "D", v), cell(cells, "D", v, mode="det")
            if s is None:
                continue
            per_seed, runs = seeds_str(table, "D", v)
            es = [entropy_stats(r) for r in runs]
            ent_last = " / ".join(f(e.get("ent_last"), 2) for e in es)
            ent_pol = " / ".join(f(e.get("ent_policy_last"), 2) for e in es)
            first = " / ".join("—" if e.get("ent_first_below") is None
                               else "%dk" % round(e["ent_first_below"] / 1000) for e in es)
            lines.append(f"| {L} | {v}{'（基线）' if v.startswith('main') else ''} | "
                         f"{f(s['success_rate'])} | {f(s['iqm'])} [{f(s['ci_lo'])}, {f(s['ci_hi'])}] | "
                         f"{f(d['success_rate']) if d is not None else '—'} | {f(s.get('success_at_8'))} | "
                         f"{per_seed} | {ent_last} | {ent_pol} | {first} | {f(zoom_share(s))} | "
                         f"{f(1 - float(s.get('act_6', 0) or 0))} |")
            rows.append({"L": L, "variant": v, "sto": s["success_rate"], "iqm": s["iqm"],
                         "ci_lo": s["ci_lo"], "ci_hi": s["ci_hi"],
                         "det": d["success_rate"] if d is not None else np.nan,
                         "success_at_8": s.get("success_at_8"), "seeds_sto": per_seed,
                         "entropy_rollout_last": ent_last, "entropy_policy_last": ent_pol,
                         "entropy_first_below_0.1": first, "zoom_in_share": zoom_share(s),
                         "min_entropy_rollout_last": min([e.get("ent_last", np.nan) for e in es]
                                                         or [np.nan])})
    lines += ["", "\\* 最后一列 = 1 − STAY 占比（no-op 在 eval-final.csv 的动作串里分不出来，逐动作拆分见 diag/）。"]
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "D.csv"), index=False, float_format="%.4f")
    open(os.path.join(out_dir, "D.md"), "w").write("\n".join(lines) + "\n")
    return rows


def table_C(out_dir):
    p = os.path.join(os.path.dirname(out_dir), "difficulty-curve.csv")
    if not os.path.exists(p):
        return
    df = pd.read_csv(p)
    lines = ["| L | tile 数 | 起点视野 | 等效倍率 | seeds | sto 均值 | sto IQM [95% CI] | seed 范围 | det | "
             "success@8 | pass^8 | random | 步数 | 成功步数 | tiles_observed | max_step |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in df.itertuples():
        lines.append(f"| {r.L} | {int(r.tiles):,} | {r.view} | {r.magnification} | {r.n_seeds} | "
                     f"{f(r.sto)} | {f(r.sto_iqm)} [{f(r.sto_ci_lo)}, {f(r.sto_ci_hi)}] | "
                     f"{f(r.sto_seed_min)}–{f(r.sto_seed_max)} | {f(r.det)} | {f(r.success_at_8)} | "
                     f"{f(r.pass8)} | {f(r.random)} | {f(r.steps_mean, 1)} | "
                     f"{f(r.success_steps_mean, 1)} | {f(r.tiles_observed, 1)} | {r.max_step} |")
    open(os.path.join(out_dir, "C.md"), "w").write("\n".join(lines) + "\n")


def table_E(cells, out_dir):
    p = os.path.join(os.path.dirname(out_dir), "difficulty-curve-quad.csv")
    if not os.path.exists(p):
        return
    df = pd.read_csv(p)
    lines = ["| L | 动作集 | sto 均值 | sto IQM | seed 范围 | det | 成功步数 | tiles_observed | random | "
             "bfs 成功率 | bfs 步数 | zoom-in 占比（sto） |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in df.to_dict("records"):
        for a in ("seven", "quad"):
            if f"{a}_sto" not in r or pd.isna(r[f"{a}_sto"]):
                continue
            c = cell(cells, "E", f"{a}-l{r['L']}")
            lines.append(f"| {r['L']} | {a} | {f(r[f'{a}_sto'])} | {f(r[f'{a}_iqm'])} | "
                         f"{f(r[f'{a}_seed_min'])}–{f(r[f'{a}_seed_max'])} | {f(r[f'{a}_det'])} | "
                         f"{f(r[f'{a}_success_steps'], 1)} | {f(r[f'{a}_tiles_observed'], 1)} | "
                         f"{f(r[f'{a}_random'])} | {f(r[f'{a}_bfs_success'])} | "
                         f"{f(r[f'{a}_bfs_steps'], 1)} | "
                         f"{f(zoom_share(c, quad=(a == 'quad'))) if c is not None else '—'} |")
    open(os.path.join(out_dir, "E.md"), "w").write("\n".join(lines) + "\n")


def table_F(cells, table, out_dir):
    abl = None
    for p in ("results/ablations-cells.csv",):
        if os.path.exists(p):
            abl = pd.read_csv(p)
    lines = ["| 评估档 | 32 SFL 500k（abl-E-sfl） | 本书 @500k | 本书 @1M | 本书 @1.5M（最终） | 本书各 seed @1.5M | 主表直训 |",
             "|---|---|---|---|---|---|---|"]
    main = {"lfull": ("E", "main-full", "lfull"), "l7": ("E", "main-l7", "l7"),
            "l5": ("E", "main-l5", "l5"), "l3": ("E", "main-l3", "l3")}
    rows = []
    for name, final_tag in (("lfull", "lfull"), ("l7", "l7"), ("l5", ""), ("l3", "l3")):
        old = cell(abl, "E", "sfl", final_tag) if abl is not None else None
        g, v, t = main[name]
        base = cell(abl, g, v, t) if abl is not None else None
        c500 = cell(cells, "F", "sfl-1500k", f"{name}-t500k")
        c1m = cell(cells, "F", "sfl-1500k", f"{name}-t1000k")
        fin = cell(cells, "F", "sfl-1500k", final_tag)
        per_seed, _ = seeds_str(table, "F", "sfl-1500k", final_tag)
        g = lambda c: "—" if c is None else f(c["success_rate"])  # noqa: E731
        lines.append(f"| {name[1:]} | {g(old)} | {g(c500)} | {g(c1m)} | {g(fin)} | {per_seed} | {g(base)} |")
        rows.append({"eval": name[1:], "sfl32_500k": None if old is None else old["success_rate"],
                     "t500k": None if c500 is None else c500["success_rate"],
                     "t1000k": None if c1m is None else c1m["success_rate"],
                     "t1500k": None if fin is None else fin["success_rate"],
                     "main": None if base is None else base["success_rate"]})
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "F.csv"), index=False, float_format="%.4f")
    open(os.path.join(out_dir, "F.md"), "w").write("\n".join(lines) + "\n")


def first_eval(name):
    d = run_dir(name)
    if d is None:
        return None, None
    p = pd.read_csv(os.path.join(d, "log", "progress.csv"))
    col = "eval_sto/success_rate"
    if col not in p:
        return None, None
    e = p[["time/total_timesteps", col]].dropna()
    best = e.loc[e[col].idxmax()]
    return float(e[col].iloc[0]), (int(best["time/total_timesteps"]), float(best[col]))


def table_G(cells, table, out_dir):
    main_cells = pd.read_csv("results/main-cells.csv") if os.path.exists("results/main-cells.csv") else None
    lines = ["| L | 方法 | sto 均值 | sto IQM [95% CI] | det | 各 seed（sto） | 训练中第一个评估点（10k 步，sto，各 seed） | "
             "训练中最高评估点（步数: sto，各 seed） |", "|---|---|---|---|---|---|---|---|"]
    for L in ("7", "full"):
        if main_cells is not None:
            x = main_cells[(main_cells["kind"] == "il") & (main_cells["algo"] == "dagger-bfs")
                           & (main_cells["encoder"] == "virchow2") & (main_cells["L"].astype(str) == L)]
            s, d = x[x["mode"] == "sto"], x[x["mode"] == "det"]
            if len(s):
                lines.append(f"| {L} | dagger-bfs（29） | {f(s.iloc[0]['success_rate'])} | "
                             f"{f(s.iloc[0]['iqm'])} [{f(s.iloc[0]['ci_lo'])}, {f(s.iloc[0]['ci_hi'])}] | "
                             f"{f(d.iloc[0]['success_rate']) if len(d) else '—'} | — | — | — |")
        for v, label in ((f"main-l{L}", "PPO 直训（主表，seeds 0–2）"),
                         (f"dagger-init-l{L}", "dagger-init PPO（本书）")):
            s, d = cell(cells, "G", v), cell(cells, "G", v, mode="det")
            if s is None:
                continue
            per_seed, runs = seeds_str(table, "G", v)
            fe = [first_eval(r) for r in runs]
            first = " / ".join("—" if a is None else "%.3f" % a for a, _ in fe)
            best = " / ".join("—" if b is None else "%dk: %.3f" % (b[0] // 1000, b[1]) for _, b in fe)
            lines.append(f"| {L} | {label} | {f(s['success_rate'])} | "
                         f"{f(s['iqm'])} [{f(s['ci_lo'])}, {f(s['ci_hi'])}] | "
                         f"{f(d['success_rate']) if d is not None else '—'} | {per_seed} | {first} | {best} |")
    open(os.path.join(out_dir, "G.md"), "w").write("\n".join(lines) + "\n")


def concurrency(out_dir, queue="runs/benchmark-gap/queue.tsv"):
    """queue.tsv（start / rc 行）-> 并发数的时间加权分布；各 run progress.csv -> 总 fps。"""
    if not os.path.exists(queue):
        return
    ev = []
    with open(queue) as fh:
        for ln in fh:
            p = ln.rstrip("\n").split("\t")
            if len(p) < 4:
                continue
            t = pd.Timestamp(p[0])
            ev.append((t, p[1], +1 if p[3] == "start" else -1))
    ev.sort()
    cur, pts = 0, []
    for t, _, dlt in ev:
        cur += dlt
        pts.append((t, cur))
    ts = pd.DataFrame(pts, columns=["time", "running"])
    ts["dt"] = ts["time"].shift(-1) - ts["time"]
    w = ts.dropna()
    w = w[w["running"] > 0]
    tot = w["dt"].dt.total_seconds().sum()
    dist = (w.groupby("running")["dt"].sum().dt.total_seconds() / tot).round(4)
    names = sorted({n for _, n, d in ev if d > 0})
    fps, hours = [], 0.0
    for n in names:
        d = run_dir(n)
        if d is None:
            continue
        p = pd.read_csv(os.path.join(d, "log", "progress.csv"))
        if "time/fps" in p and p["time/fps"].notna().any():
            el = p["time/time_elapsed"].dropna().iloc[-1]
            st = p["time/total_timesteps"].dropna().iloc[-1]
            fps.append({"run": n, "fps_overall": st / el, "hours": el / 3600})
            hours += el / 3600
    fp = pd.DataFrame(fps)
    wall = (ts["time"].iloc[-1] - ts["time"].iloc[0]).total_seconds() / 3600
    mean_conc = float((w["running"] * w["dt"].dt.total_seconds()).sum() / tot)
    summ = {"runs": len(names), "wall_hours": wall, "run_hours": hours,
            "max_concurrency": int(ts["running"].max()), "mean_concurrency": mean_conc,
            "fps_median_per_run": float(fp["fps_overall"].median()) if len(fp) else np.nan,
            "total_fps_at_mean_concurrency": float(fp["fps_overall"].median()) * mean_conc
            if len(fp) else np.nan,
            "total_fps_at_max_concurrency": float(fp["fps_overall"].median()) * int(ts["running"].max())
            if len(fp) else np.nan}
    fp.to_csv(os.path.join(out_dir, "concurrency-runs.csv"), index=False, float_format="%.3f")
    lines = ["| 项 | 值 |", "|---|---|"] + [f"| {k} | {v:.2f} |" if isinstance(v, float)
                                             else f"| {k} | {v} |" for k, v in summ.items()]
    lines += ["", "并发数的时间占比：" + "、".join(f"{int(k)} 路 {v:.1%}" for k, v in dist.items())]
    open(os.path.join(out_dir, "concurrency.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def table_ent(cells, table, out_dir, group="A"):
    """任务书 35-A：L × {ent_coef 0, 0.01}：sto 均值 / IQM [CI] / det / 各 seed / 熵末值 / 熵归零 seed 数。
    写 A.md / A.csv。熵归零 = rollout 经验熵曾 < 0.1（entropy_stats，34-D 同口径）。"""
    lines = ["| L | ent_coef | seeds | sto 均值 | sto IQM [95% CI] | det | pass^8 | 各 seed（sto） | "
             "熵末值（经验，各 seed） | 熵归零 seed 数 |", "|---|---|---|---|---|---|---|---|---|---|"]
    rows = []
    for L in ["2", "3", "4", "5", "6", "7", "8", "9", "full"]:
        for name, v in (("0", "l" + L), ("0.01", "ent-l" + L)):
            s, d = cell(cells, group, v), cell(cells, group, v, mode="det")
            if s is None:
                continue
            per_seed, runs = seeds_str(table, group, v)
            es = [entropy_stats(r) for r in runs]
            n_zero = sum(e.get("ent_first_below") is not None for e in es)
            ent_last = " / ".join(f(e.get("ent_last"), 2) for e in es)
            lines.append(f"| {L} | {name} | {int(s['n_seeds'])} | {f(s['success_rate'])} | "
                         f"{f(s['iqm'])} [{f(s['ci_lo'])}, {f(s['ci_hi'])}] | "
                         f"{f(d['success_rate']) if d is not None else '—'} | {f(s.get('pass^8'))} | "
                         f"{per_seed} | {ent_last} | {n_zero} / {len(es)} |")
            rows.append({"L": L, "ent_coef": name, "n_seeds": int(s["n_seeds"]),
                         "sto": s["success_rate"], "iqm": s["iqm"], "ci_lo": s["ci_lo"],
                         "ci_hi": s["ci_hi"], "det": d["success_rate"] if d is not None else np.nan,
                         "pass8": s.get("pass^8"), "seeds_sto": per_seed,
                         "entropy_rollout_last": ent_last, "n_entropy_zero": n_zero,
                         "n_runs_with_log": len(es)})
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "A.csv"), index=False, float_format="%.4f")
    open(os.path.join(out_dir, "A.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", required=True)
    p.add_argument("--cells", default="results/gap-cells.csv")
    p.add_argument("--table", default="results/gap-table.csv")
    p.add_argument("--ent_group", default=None,
                   help="给了就只写 35-A 的 ent_coef 两列表（A.md / A.csv），group 名如 A")
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    cells, table = pd.read_csv(a.cells), pd.read_csv(a.table)
    for df in (cells, table):
        df["tag"] = df["tag"].fillna("")
    if a.ent_group:
        table_ent(cells, table, a.out_dir, a.ent_group)
        return
    table_D(cells, table, a.out_dir)
    table_C(a.out_dir)
    table_E(cells, a.out_dir)
    table_F(cells, table, a.out_dir)
    table_G(cells, table, a.out_dir)
    concurrency(a.out_dir)
    for n in ("D", "C", "E", "F", "G"):
        fp = os.path.join(a.out_dir, n + ".md")
        if os.path.exists(fp):
            print(f"\n## {n}\n" + open(fp).read())


if __name__ == "__main__":
    main()
