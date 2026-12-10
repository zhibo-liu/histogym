"""按 BFS 最短路形态拆分成功率（任务书 37-D）。

    python scripts/path_type_breakdown.py --runs 'main-ppo-virchow2-l5-s{0..4}' \\
        --runs 'abl-D-noctx-s{0..2}' --out records/<date>-paper-gaps/path-type.csv

每个评估窗口按 **BFS 返回的那条最短路**里横移动作（UP / DOWN / LEFT / RIGHT）的个数分三组：
  pure_zoom = 0 次（全是 ZOOM_IN）、lateral_1 = 1 次、lateral_2plus = ≥ 2 次。
（最短路不唯一；BFS 按动作编号 0..6 的顺序展开，返回的是其中固定的一条。横移次数在所有最短路上
是否相同没有检查——半格运动学下「横移可以推迟到下一层」，次数一般不变但不保证。）
BFS 动作序列来源：`--bfs_traj` 的 JSONL（35-B 的 results/traj35/bfs-l<L>.jsonl，
`run_policy.py --policy bfs --trajectories`）；不给就按 run 的 config 现算并写到 `--bfs_cache`。
逐 episode 结果读 `runs/*-<run>/eval-final.csv`（`benchmark.py --collect` 的离线评估，主表数字的
唯一来源；det 1 条 / 窗口、sto 8 条 / 窗口）。`--set c17-eval` 改读 `eval-c17.csv`。
输出一行 = (group, path_type, mode)：窗口数、成功率的 seed 均值 / 最小 / 最大、逐 seed 值。
"""
import argparse
import csv
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
LATERAL = {0, 1, 2, 3}
TYPES = ("pure_zoom", "lateral_1", "lateral_2plus")


def expand_braces(pat):
    m = re.search(r"\{(\d+)\.\.(\d+)\}", pat)
    if not m:
        return [pat]
    return [pat[:m.start()] + str(i) + pat[m.end():]
            for i in range(int(m.group(1)), int(m.group(2)) + 1)]


def run_dir(name):
    ds = sorted(d for d in glob.glob(os.path.join("runs", f"*-{name}")) if os.path.isdir(d))
    ds = [d for d in ds if os.path.exists(os.path.join(d, "eval-final.csv"))]
    if not ds:
        raise SystemExit(f"{name}: runs/*-{name}/eval-final.csv 不存在")
    return ds[-1]


def path_type(actions):
    n = sum(int(a) in LATERAL for a in actions)
    return TYPES[min(n, 2)], n


def bfs_plans_from_traj(path):
    out = {}
    with open(path) as f:
        for line in f:
            t = json.loads(line)
            out[(t["slide"], t["window"])] = [s["action"] for s in t["steps"]]
    return out


def bfs_plans_compute(cfg, eval_windows, levels, cache):
    if cache and os.path.exists(cache):
        return bfs_plans_from_traj(cache)
    from run_policy import make_env
    from histogym.data.slide_dataset import dataset_for
    from histogym.data.windows import load_windows_csv
    from histogym.policies import BFSPolicy
    cfg = dict(cfg, levels=levels)
    cfg.pop("obs_context", None)
    cfg["feature_store_mode"] = "mmap"
    table = load_windows_csv(eval_windows)
    ds = dataset_for(cfg, "val")
    out, recs = {}, []
    for name, (img, xml) in zip(ds.names, ds):
        ws = table.get(name, {}).get(levels, [])
        if not ws:
            continue
        env = make_env(cfg, img, xml, {}, labels=ds.labels)
        for w in ws:
            env.reset(options={"window": tuple(w)})
            plan = BFSPolicy(env).search() or []
            key = (name, "%d %d %d" % tuple(env.window))
            out[key] = [int(a) for a in plan]
            recs.append({"slide": key[0], "window": key[1],
                         "steps": [{"action": a} for a in out[key]]})
        env.close()
    if cache:
        os.makedirs(os.path.dirname(os.path.abspath(cache)), exist_ok=True)
        with open(cache, "w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", action="append", required=True,
                   help="一组 run（同一组 = 同一方法的各 seed）：'main-ppo-virchow2-l5-s{0..4}'；可多次")
    p.add_argument("--set", choices=["c16-val", "c17-eval"], default="c16-val")
    p.add_argument("--bfs_traj", default=None)
    p.add_argument("--bfs_cache", default=None)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    eval_file = "eval-final.csv" if args.set == "c16-val" else "eval-c17.csv"

    rows, win_rows = [], []
    for group in args.runs:
        names = expand_braces(group)
        dirs = [run_dir(n) for n in names]
        with open(os.path.join(dirs[0], "config.yaml")) as f:
            cfg = yaml.safe_load(f)
        if args.bfs_traj:
            plans = bfs_plans_from_traj(args.bfs_traj)
        else:
            ew = cfg["eval_windows"] if args.set == "c16-val" else "splits/c17-eval-eval-windows.csv"
            if args.set == "c17-eval":
                cfg.update(data_root="data/camelyon17-eval", split_csv="splits/c17-eval.csv")
            plans = bfs_plans_compute(cfg, ew, cfg.get("levels"), args.bfs_cache)
        per_seed = {}                      # (type, mode) -> [seed 成功率]
        n_win = {}
        for name, d in zip(names, dirs):
            df = pd.read_csv(os.path.join(d, eval_file), dtype={"window": str})
            df = df[df["mode"].isin(["det", "sto"])]
            keys = list(zip(df["slide"], df["window"]))
            miss = sorted({k for k in keys if k not in plans})
            if miss:
                raise SystemExit(f"{name}: {len(miss)} 个窗口没有 BFS 路径，例 {miss[:3]}")
            tn = [path_type(plans[k]) for k in keys]
            df["path_type"] = [t for t, _ in tn]
            df["n_lateral"] = [n for _, n in tn]
            for (t, mode), g in df.groupby(["path_type", "mode"]):
                # 先窗口内平均（sto 8 条），再窗口间平均
                per_seed.setdefault((t, mode), []).append(
                    float(g.groupby(["slide", "window"])["success"].mean().mean()))
                n_win[t] = int(g.groupby(["slide", "window"]).ngroups)
            for mode, g in df.groupby("mode"):
                per_seed.setdefault(("all", mode), []).append(
                    float(g.groupby(["slide", "window"])["success"].mean().mean()))
                n_win["all"] = int(g.groupby(["slide", "window"]).ngroups)
            if name == names[0]:
                w = df[df["mode"] == "det"][["slide", "window", "label", "bfs_steps",
                                             "path_type", "n_lateral"]].copy()
                w.insert(0, "group", group)
                win_rows.append(w)
        for t in TYPES + ("all",):
            for mode in ("det", "sto"):
                v = per_seed.get((t, mode), [])
                if not v:
                    continue
                row = {"group": group, "set": args.set, "levels": cfg.get("levels"),
                       "path_type": t, "n_windows": n_win[t], "mode": mode,
                       "n_seeds": len(v), "success_mean": np.mean(v),
                       "success_min": np.min(v), "success_max": np.max(v)}
                row.update({f"s{i}": x for i, x in enumerate(v)})
                rows.append(row)
    cols = ["group", "set", "levels", "path_type", "n_windows", "mode", "n_seeds",
            "success_mean", "success_min", "success_max"] + [f"s{i}" for i in range(
                max(r["n_seeds"] for r in rows))]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: ("%.4f" % r[c] if isinstance(r.get(c), float) else r.get(c, ""))
                        for c in cols})
    pd.concat(win_rows).drop_duplicates(["slide", "window"]).drop(columns="group").to_csv(
        args.out.replace(".csv", "-windows.csv"), index=False)
    print(pd.DataFrame(rows)[cols[:10]].to_string(index=False, float_format="%.3f"))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
