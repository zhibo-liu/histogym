"""
测量 v2（任务书 21-D；06 §3.2、§4）：z_target 半格网格上的成功位置、每档窗口 L 的
候选 / 可解窗口、BFS 最短步数。v1（04 §3.2 的整数网格逐层统计）留在 `--mode grid`。

用法:
    python scripts/measure_slides.py --split_csv splits/mini32.csv \\
        --tile_size 256 --target_offset 1 --tau_by_class "macro=0.5,micro=0.1,itc=0.05" \\
        --levels 3,5,7,null \\
        --out splits/mini32-solvable.csv \\
        --eval_windows splits/mini32-eval-windows.csv --seed 0

每张 slide：
  1. `z_init / z_max / z_target`；z_target 的**半格网格** {(i+0.5, j+0.5)} 上每个 tile box
     与肿瘤并集的 overlap（口径同 `check_overlap(..., union=...)`），数出
     `n_succ_{0.5,0.25,0.1,0.05}`（04 §3.2 的 v1 用整数网格，见 §5 的对照）。
  2. 每档 L：候选窗口 = τ 下成功位置在 `z_s = z_target − L + 1` 层的祖先（去重）；
     可解窗口 = `BFSPolicy` 从窗口根出发能到成功态的。BFS 只用 `transition` + 多边形
     （06 §11 第 2 条），不解码 tile。
  3. 输出 `--out`（一行一个可解窗口）、`--eval_windows`（每张每档 seed 抽 ≤ K 个）、
     `--summary_out`（每张一行）、`--levels_out`（每张每档一行，报告的汇总表）。

`--mode grid` 是 v1：对 config 的 train + val 每张 slide 每层的整数网格算 n_ge_*。
"""

import argparse
import csv
import math
import os
import statistics
import time

import numpy as np
import shapely
import yaml

from histogym.data.slide_dataset import SlideDataset, read_split_csv
from histogym.data.windows import WINDOW_COLUMNS_V3, target_overlaps, tile_overlaps
from histogym.envs.histo_env import HistoEnv
from histogym.policies import BFSPolicy

THRESHOLDS = (0.5, 0.25, 0.1, 0.05)

# v1（--mode grid）的列
GRID_COLUMNS = (["slide", "split", "z", "n_x", "n_y", "n_tumor"]
                + [f"n_ge_{t}" for t in THRESHOLDS]
                + ["ov_median", "ov_p90", "d0_cheb", "oracle_steps"])

SUMMARY_COLUMNS = (["slide", "split", "label", "z_init", "z_whole", "L_full", "z_max",
                    "z_target", "n_x", "n_y", "tau"] + [f"n_succ_{t}" for t in THRESHOLDS] + ["seconds"])
LEVEL_COLUMNS = ["slide", "split", "label", "levels", "z_s", "z_init", "L_full", "tau",
                 "n_cand", "n_solvable", "solvable_frac", "bfs_median", "bfs_max", "seconds",
                 "timeout", "bfs_max_states"]


# ---------------- v2：窗口可解性 ----------------

def measure_windows(env, name, split, label, args, levels_list, rng):
    """-> (summary_row, level_rows, solvable_windows)。env 的 levels 会被就地改写。"""
    t0 = time.perf_counter()
    z_init, z_target = env.STATE_D, env.z_target
    z_max = len(env.dz.level_tiles) - 1
    # v0.3.0（06 §15.4 G1）：full 的根层（start=whole → z_whole，legacy → z_init）
    env.levels = None
    z_root = env._z_s()
    L_full = z_target - z_root + 1
    n_x, n_y = env.dz.level_tiles[z_target]
    xs, ys, ov = target_overlaps(env)   # 25-A：与 histogym.data.windows.success_positions 同一段
    summary = {"slide": name, "split": split, "label": label, "z_init": z_init,
               "z_whole": env.z_whole, "L_full": L_full, "z_max": z_max, "z_target": z_target, "n_x": n_x, "n_y": n_y}
    for t in THRESHOLDS:
        summary[f"n_succ_{t}"] = int((ov >= t).sum())
    tau = env.tau   # v0.2.8：--tau_by_class 时是这张 slide 自己的 τ
    summary["tau"] = tau
    succ = ov >= tau
    sx, sy = xs[succ], ys[succ]
    print(f"[measure] {name} ({label}) z {z_init}..{z_max} target {z_target} "
          f"grid {n_x}x{n_y} n_succ(tau={tau})={succ.sum()} "
          f"{ {t: summary[f'n_succ_{t}'] for t in THRESHOLDS} }", flush=True)

    level_rows, windows = [], []
    for L in levels_list:
        tl = time.perf_counter()
        env.levels = L
        z_s = env._z_s()
        k = z_target - z_s
        if L is None:
            cands = [(z_s, 0, 0)]
        else:
            cands = sorted({(z_s, int(x) >> k, int(y) >> k) for x, y in zip(sx, sy)})
        solvable, steps = [], []
        max_states = args.bfs_max_states
        if L is not None and args.bfs_max_states_extra and L in args.extra_levels:
            max_states = args.bfs_max_states_extra   # 待决策 #7：L ∈ {4,6,8,9} 降上限
        for w in cands:
            env.reset(options={"window": w})
            pol = BFSPolicy(env, max_states=max_states)
            plan = pol.search()
            if plan is not None:
                solvable.append((w, pol.plan_len))
                steps.append(pol.plan_len)
            if time.perf_counter() - tl > args.timeout:
                print(f"[measure] {name} L={L}: 超时（> {args.timeout}s），"
                      f"已跑 {len(solvable)}/{len(cands)} 个候选", flush=True)
                break
        dt = time.perf_counter() - tl
        row = {"slide": name, "split": split, "label": label,
               "levels": "null" if L is None else L, "z_s": z_s, "z_init": z_init,
               "L_full": L_full, "tau": tau, "bfs_max_states": max_states or "",
               "n_cand": len(cands), "n_solvable": len(solvable),
               "solvable_frac": round(len(solvable) / len(cands), 4) if cands else "",
               "bfs_median": round(statistics.median(steps), 1) if steps else "",
               "bfs_max": max(steps) if steps else "",
               "seconds": round(dt, 1), "timeout": int(dt > args.timeout)}
        level_rows.append(row)
        print(f"[measure] {name} L={L}: cand {len(cands)} solvable {len(solvable)} "
              f"bfs median {row['bfs_median']} max {row['bfs_max']} {dt:.1f}s", flush=True)
        for w, n in solvable:
            windows.append({"slide": name, "label": label,
                            "levels": "null" if L is None else L,
                            "z_s": w[0], "x0": w[1], "y0": w[2], "bfs_steps": n,
                            "z_init": z_init, "L_full": L_full})
    summary["seconds"] = round(time.perf_counter() - t0, 1)
    return summary, level_rows, windows


def sample_eval_windows(windows, k, seed):
    """每张 slide 每档 L 从可解窗口里抽 ≤ k 个（seed 固定，按 slide/levels 排序后抽）。"""
    by_key = {}
    for w in windows:
        by_key.setdefault((w["slide"], str(w["levels"])), []).append(w)
    out = []
    for key in sorted(by_key):
        ws = by_key[key]
        rng = __import__("random").Random(f"{seed}-{key[0]}-{key[1]}")
        out.extend(ws if len(ws) <= k else rng.sample(ws, k))
    return out


# ---------------- v1：整数网格逐层统计 ----------------

def measure_slide_grid(env, name, split, T):
    rows = []
    z_init = env.agent_pos[0]
    z_max = len(env.dz.level_tiles) - 1
    for z in range(z_init, z_max + 1):
        n_x, n_y = env.dz.level_tiles[z]
        xs, ys, ov = tile_overlaps(env.tumor_union_dz_all[z], n_x, n_y, T)
        pos = ov > 0
        row = {"slide": name, "split": split, "z": z, "n_x": n_x, "n_y": n_y,
               "n_tumor": int(pos.sum())}
        for t in THRESHOLDS:
            row[f"n_ge_{t}"] = int((ov >= t).sum())
        if pos.any():
            row["ov_median"] = f"{np.median(ov[pos]):.6g}"
            row["ov_p90"] = f"{np.percentile(ov[pos], 90):.6g}"
            row["d0_cheb"] = int(np.maximum(xs[pos], ys[pos]).min())
        else:
            row["ov_median"] = row["ov_p90"] = row["d0_cheb"] = ""
        row["oracle_steps"] = ""
        rows.append(row)
    return rows


def parse_tau_by_class(text):
    """"macro=0.5,micro=0.1,itc=0.05" -> {"macro": 0.5, ...}"""
    out = {}
    for part in text.split(","):
        if part.strip():
            k, v = part.split("=")
            out[k.strip()] = float(v)
    return out


def write_csv(path, columns, rows):
    if not path:
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in columns})
    print(f"wrote {len(rows)} rows to {path}")


def _measure_job(job):
    """一张切片；异常不让整个进程池崩掉（26-C 第一次跑时一张切片的错把 30 分钟的结果
    全丢了），记下来、跑完别的再报错退出。"""
    try:
        return _measure_one(job)
    except Exception:
        import traceback
        print(f"[measure] {job[0]} FAILED:\n{traceback.format_exc()}", flush=True)
        return None


def _measure_one(job):
    name, split, label, root, tau, tau_by_class, args, levels_list = job
    img = os.path.join(root, f"{name}.tif")
    xml = os.path.join(root, f"{name}.xml")
    env = HistoEnv(img, xml, args.tile_size, "/tmp/histo_measure_results",
                   verbose=0, levels=None, target_offset=args.target_offset,
                   tau=tau, tau_by_class=tau_by_class, labels={name: label},
                   max_step=10 ** 6, start=args.start)
    out = measure_windows(env, name, split, label, args, levels_list, None)
    env.close()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["window", "grid"], default="window")
    p.add_argument("--workers", type=int, default=1, help="按切片并行的进程数（v0.3.0）")
    p.add_argument("--split_csv", default=None, help="splits/<set>.csv（v2）")
    p.add_argument("--data_root", default=None,
                   help="软链接目录；默认由 split_csv 的名字推 data/camelyon16-<set>")
    p.add_argument("--slides", nargs="*", default=None, help="只测这几张")
    p.add_argument("--split", choices=["train", "val", "all"], default="all")
    p.add_argument("--config", default=None, help="--mode grid 用（v1）")
    p.add_argument("--tile_size", type=int, default=256)
    p.add_argument("--target_offset", type=int, default=1)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--tau", type=float, default=None, help="单值 τ（默认 0.25）")
    g.add_argument("--tau_by_class", default=None,
                   help='按病灶类别取 τ，如 "macro=0.5,micro=0.1,itc=0.05"（v0.2.8，06 §4）')
    p.add_argument("--levels", default="3,5,7,null")
    p.add_argument("--k_eval", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--bfs_max_states", type=int, default=None)
    p.add_argument("--bfs_max_states_extra", type=int, default=None,
                   help="L ∈ --extra_levels 的 BFS 状态上限（任务书 26 待决策 #7）")
    p.add_argument("--extra_levels", default="4,6,8,9")
    p.add_argument("--start", choices=["legacy", "whole"], default="legacy",
                   help="levels=null 的根层：legacy = z_init，whole = 整张缩略图 z_whole "
                        "（v0.3.0，06 §15.4 G2）")
    p.add_argument("--timeout", type=float, default=600.0,
                   help="一张 slide 一档 L 的秒数上限，超了记 timeout 并继续")
    p.add_argument("--out", default=None, help="可解窗口表 csv")
    p.add_argument("--eval_windows", default=None, help="固定评估窗口表 csv")
    p.add_argument("--summary_out", default=None, help="每张一行的汇总 csv")
    p.add_argument("--levels_out", default=None, help="每张每档一行的汇总 csv")
    args = p.parse_args()

    if args.mode == "grid":
        with open(args.config) as f:
            cfg = yaml.safe_load(f)
        T = cfg["tile_size"]
        rows = []
        for split in ("train", "val"):
            ds = SlideDataset(cfg["data_root"], cfg[split])
            for i, name in enumerate(ds.names):
                img, xml = ds[i]
                env = HistoEnv(img, xml, T, "/tmp/histo_measure_results", verbose=0)
                rows.extend(measure_slide_grid(env, name, split, T))
                env.close()
                print(f"{name:10s} {split:5s} done", flush=True)
        write_csv(args.out, GRID_COLUMNS, rows)
        return

    tau = 0.25 if args.tau is None else args.tau
    tau_by_class = parse_tau_by_class(args.tau_by_class) if args.tau_by_class else None

    levels_list = [None if v.strip() in ("null", "none", "None", "full") else int(v)
                   for v in args.levels.split(",") if v.strip()]
    args.extra_levels = {int(v) for v in args.extra_levels.split(",") if v.strip()}

    if args.split_csv:
        rows_in = read_split_csv(args.split_csv,
                                 None if args.split == "all" else args.split)
        if args.slides:
            rows_in = [r for r in rows_in if r["slide"] in args.slides]
        root = args.data_root or os.path.join(
            "data", "camelyon16-" + os.path.splitext(os.path.basename(args.split_csv))[0])
        items = [(r["slide"], r.get("split", ""), r.get("label", "")) for r in rows_in]
    else:
        root = args.data_root
        items = [(n, "", "") for n in args.slides]

    summaries, level_rows, windows = [], [], []
    t_all = time.perf_counter()
    jobs = [(name, split, label, root, tau, tau_by_class, args, levels_list)
            for name, split, label in items]
    if args.workers > 1:
        # v0.3.0（任务书 26-C）：按切片并行；每张切片的测量彼此独立，输出按名单顺序拼回，
        # 评估窗口按 (seed, slide, L) 各自的 RNG 抽，与串行逐位相同
        import multiprocessing as mp
        with mp.get_context("fork").Pool(args.workers) as pool:
            results = pool.map(_measure_job, jobs, chunksize=1)
    else:
        results = [_measure_job(j) for j in jobs]
    failed = [j[0] for j, r in zip(jobs, results) if r is None]
    for r in results:
        if r is None:
            continue
        s, lr, w = r
        summaries.append(s)
        level_rows.extend(lr)
        windows.extend(w)
    print(f"[measure] all done {time.perf_counter() - t_all:.1f}s")

    write_csv(args.out, WINDOW_COLUMNS_V3, windows)
    write_csv(args.summary_out, SUMMARY_COLUMNS, summaries)
    write_csv(args.levels_out, LEVEL_COLUMNS, level_rows)
    if args.eval_windows:
        write_csv(args.eval_windows, WINDOW_COLUMNS_V3,
                  sample_eval_windows(windows, args.k_eval, args.seed))
    if failed:
        raise SystemExit(f"[measure] {len(failed)} slides FAILED: {failed}")


if __name__ == "__main__":
    main()
