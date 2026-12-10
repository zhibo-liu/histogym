"""主表网格执行器（任务书 29 步骤 4 + §5 F17 + 2026-09-29 追加 H4/H7；06 §9、§10、§15）。

    python scripts/benchmark.py --grid configs/benchmark-main.yaml --dry_run
    python scripts/benchmark.py --grid configs/benchmark-main.yaml --run      # 在 tmux 里跑
    python scripts/benchmark.py --grid configs/benchmark-main.yaml --collect  # 汇总 + rliable

网格 yaml：`algos × encoders × levels × seeds` 的笛卡尔积 + `extra` 条目（每条覆盖其中几维，
可加 `obs_mode` / `obs_context`）。run 名 `main-<algo>-<enc>-l<L>-s<k>`（`name_pattern` 可改，
28 的九个 run 用 `m1c-{encoder}-l{L}-s{seed}`）；pixel 条目的 <enc> 写 `pixel`。
`levels` 里的 `null` 打印 / 汇总一律显示为 `full`（06 §15.4 G1）。

--run：按**内存预算**排队（`scripts/job_queue.run_queue` 的三条件：估算内存之和 ≤ `budget`、
  每卡条数 < `per_gpu`、`MemAvailable` ≥ 本条 + `reserve`），每个 run 的估算内存按
  「算法 × 编码器」查 `mem_gb` 表；GPU 按 `gpus` 轮流分。**已完成的 run 跳过**（断点续跑）：
  `runs/*-<name>/` 里有 `.done`（train_agent 写），或（v0.3.1 及以前的 run）
  `_final.zip` 存在且 `progress.csv` 行数 ≥ total_timesteps / n_steps。跑一半的 run 没有
  断点，重跑时新建目录（旧目录留着，不算完成）。崩溃（rc ≠ 0）的 run 记进
  `results/benchmark-failures.txt`，其余照跑。每个 run 的日志在 `runs/benchmark-<grid>/`。
--collect：对每个已完成 run 的 `_final.zip` 调 `eval_model.evaluate_model` 离线评
  （det 1 + sto 8 / 窗口 + sticky det ε=0.05，seed 0）——**主表数字的唯一来源**（06 §15.2 E3）；
  逐 episode 结果缓存成 `runs/<dir>/eval-final.csv`，已有就不重算。汇总：
  `results/<grid>-table.csv`（长表：一行 = run × 口径）、`results/<grid>-iqm.csv`
  （rliable IQM + 分层自助 95% CI）、`results/compute.csv`（每 run 的 fps 分解与 GPU 小时）、
  Markdown 宽表（`--md`，行 = 算法 × 编码器，列 = full / 7 / 5 / 3，表头带物理尺寸）。
  rliable：分数矩阵 = (seed × window)，task = 窗口、run = seed；每格 = 该 (seed, window)
  的成功率（sto 8 条的均值 / det 0-1）；分层自助 = 每个窗口内对 seed 重采样（06 §15.3 F5）。
  参照策略（`refs` 下的 run_policy CSV）一并进长表与宽表（它们确定性、无 seed：CI 退化）。
"""
import argparse
import csv
import glob
import os
import sys
import time

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

L_NAME = {None: "full"}
PHYS = {"full": "full ≈ 整片", 7: "7 · 8 mm", 5: "5 · 2 mm", 3: "3 · 0.5 mm"}
MODES = (("det", True, 1, 0.0), ("sto", False, 8, 0.0), ("sticky", True, 1, 0.05))


def lname(L):
    return L_NAME.get(L, L)


def expand(grid):
    """-> list of dict(name, algo, encoder, levels, seed, obs_mode, obs_context, config,
    total_timesteps)，按网格顺序，名字不重复（重复即报错）。"""
    if grid.get("ablation"):
        return expand_ablation(grid)
    pat = grid.get("name_pattern", "main-{algo}-{encoder}-l{L}-s{seed}")
    base = {k: grid[k] for k in ("algos", "encoders", "levels", "seeds")}
    items = [dict(base)]
    for ex in grid.get("extra") or []:
        it = dict(base)
        for k, v in ex.items():
            key = {"algo": "algos", "encoder": "encoders", "level": "levels"}.get(k, k)
            it[key] = v if isinstance(v, list) or key not in base else [v]
        items.append(it)
    runs, seen = [], set()
    for it in items:
        # pixel 不用特征：编码器维度塌成一个（名字里写 pixel）
        encs = it["encoders"][:1] if it.get("obs_mode") == "pixel" else it["encoders"]
        for algo in it["algos"]:
            for enc in encs:
                for L in it["levels"]:
                    for seed in it["seeds"]:
                        obs_mode = it.get("obs_mode")
                        enc_name = "pixel" if obs_mode == "pixel" else enc
                        name = pat.format(algo=algo, encoder=enc_name, L=lname(L), seed=seed)
                        if name in seen:
                            raise SystemExit(f"网格里 run 名重复：{name}")
                        seen.add(name)
                        cfg = grid["configs"][("null" if L is None else L)]
                        runs.append({"name": name, "algo": algo, "encoder": enc_name,
                                     "feature_encoder": enc, "levels": L, "seed": seed,
                                     "obs_mode": obs_mode,
                                     "obs_context": it.get("obs_context", "keep"),
                                     "config": cfg,
                                     "set": it.get("set", grid.get("set")) or {},
                                     "total_timesteps": int(grid["total_timesteps"])})
    return runs


def expand_ablation(grid):
    """消融网格（任务书 32，`ablation: true`）：只有 `extra` 列表，每项一组 run：
        {group: B, variant: c0, config: configs/ppo_l5.yaml, set: {step_penalty: 0.0}}
    键：`group` / `variant`（run 名 `abl-<group>-<variant>-s<seed>`）、`config`、`encoder`
    （默认 grid 的 `encoder` = E*）、`set`（覆盖 config 的键，`train_agent --set`）、`seeds`、
    `total_timesteps`、`relay`（课程接力：[{L, config}, ...] 逐段 `segment_timesteps` 步，
    `scripts/train_relay.py`，最后一段的 run 名就是本 run 名）、`evals`（--collect 时除默认
    评估外的口径，见 `scripts/ablation_collect.py`）、`dataset`（查 `mem_gb` 表用）。
    v0.3.8（任务书 34）：grid 的 `name_prefix`（默认 `abl`；34 用 `gap`）；条目的 `name`
    （带 `{seed}` 的完整 run 名，覆盖前缀规则——34-C 给 32 的 F 组补 seed 时沿用 `abl-F-…`）、
    `init_from`（带 `{seed}` 的 zip 路径 / glob，`train_agent --init_from`，34-G）；grid 的 `set`
    （所有条目共用的覆盖键，条目自己的 `set` 优先）。"""
    runs, seen = [], set()
    prefix = grid.get("name_prefix", "abl")
    common = dict(grid.get("set") or {})
    for ex in grid.get("extra") or []:
        with open(ex["config"] if "config" in ex else ex["relay"][-1]["config"]) as f:
            base = yaml.safe_load(f)
        over = dict(common, **(ex.get("set") or {}))
        enc = ex.get("encoder", grid["encoder"])
        for seed in ex.get("seeds", grid["seeds"]):
            name = (ex["name"].format(seed=seed) if ex.get("name")
                    else f"{prefix}-{ex['group']}-{ex['variant']}-s{seed}")
            if name in seen:
                raise SystemExit(f"网格里 run 名重复：{name}")
            seen.add(name)
            runs.append({"name": name, "algo": "ppo", "encoder": enc, "feature_encoder": enc,
                         "levels": over.get("levels", base.get("levels")), "seed": seed,
                         "obs_mode": None, "obs_context": "keep",
                         "config": ex.get("config") or ex["relay"][-1]["config"],
                         "total_timesteps": int(ex.get("total_timesteps",
                                                       grid["total_timesteps"])),
                         "group": ex["group"], "variant": ex["variant"], "set": over,
                         "relay": ex.get("relay"), "evals": ex.get("evals"),
                         "segment_timesteps": int(ex.get("segment_timesteps", 0)),
                         "dataset": ex.get("dataset", "c16"),
                         "init_from": (ex["init_from"].format(seed=seed)
                                       if ex.get("init_from") else None)})
    return runs


def load_grid(path):
    with open(path) as f:
        g = yaml.safe_load(f)
    if g.get("ablation"):
        g.setdefault("name", "ablation")
        return g
    g["configs"] = {("null" if k in (None, "null", "full") else int(k)): v
                    for k, v in g["configs"].items()}
    g.setdefault("name", os.path.splitext(os.path.basename(path))[0].replace("benchmark-", ""))
    return g


def find_done(run):
    """-> 已完成的 run 目录（最新的），没有就 None。"""
    name = run["name"]
    cands = sorted(d for d in glob.glob(os.path.join("runs", f"*-{name}"))
                   if os.path.basename(d).endswith("-" + name)
                   and os.path.basename(d)[:len(os.path.basename(d)) - len(name) - 1][:4].isdigit())
    for d in reversed(cands):
        if os.path.exists(os.path.join(d, ".done")):
            return d
        if run.get("group"):
            continue                       # 消融 run 只认 .done（接力 / SFL 的行数规则不适用）
        zips = glob.glob(os.path.join(d, "checkpoint", "*_final.zip"))
        prog = os.path.join(d, "log", "progress.csv")
        if zips and os.path.exists(prog):
            with open(prog) as f:
                n = sum(1 for _ in f) - 1
            n_steps = 128
            if n >= run["total_timesteps"] // n_steps:
                return d
    return None


def command(run, grid):
    py = grid.get("python", sys.executable)
    if run.get("relay"):
        segs = ",".join(f"{lname(sg.get('L'))}:{sg['config']}" for sg in run["relay"])
        return " ".join([py, "scripts/train_relay.py", "--name", run["name"], "--segments", segs,
                         "--encoder", run["feature_encoder"], "--seed", str(run["seed"]),
                         "--segment_timesteps", str(run["segment_timesteps"])])
    if run.get("group"):
        import json
        parts = [py, "scripts/train_agent.py", "--algo", "ppo", "--config", run["config"],
                 "--encoder", run["feature_encoder"], "--seed", str(run["seed"]),
                 "--total_timesteps", str(run["total_timesteps"]), "--name", run["name"]]
        for k, v in run["set"].items():
            parts += ["--set", "'%s=%s'" % (k, json.dumps(v))]
        if run.get("init_from"):
            zips = sorted(glob.glob(run["init_from"]))
            if not zips:
                raise SystemExit(f"{run['name']}: init_from {run['init_from']} 没有匹配的 zip")
            parts += ["--init_from", zips[-1]]
        return " ".join(parts)
    parts = [py, "scripts/train_agent.py", "--algo", run["algo"], "--config", run["config"],
             "--encoder", run["feature_encoder"], "--seed", str(run["seed"]),
             "--total_timesteps", str(run["total_timesteps"]), "--name", run["name"]]
    if run["obs_mode"]:
        parts += ["--obs_mode", run["obs_mode"]]
    if run["obs_context"] != "keep":
        parts += ["--obs_context", "none" if run["obs_context"] is None else run["obs_context"]]
    # v0.3.19（任务书 46-C）：非消融网格也认 `set`（顶层或条目内）——46 的 DQN / RecurrentPPO 加 mmap
    import json
    for k, v in (run.get("set") or {}).items():
        parts += ["--set", "'%s=%s'" % (k, json.dumps(v))]
    return " ".join(parts)


def order_runs(runs, grid):
    """--run 的启动顺序（任务书 30 步骤 1）：按 `run_order`（默认 = algos 顺序）逐算法，
    pixel 放最后；同一段内保持网格顺序（主网格在前、extra 在后）。"""
    if grid.get("ablation"):
        # 按 `run_order` 的组序排；`interleave` 组（mini32 的小 run）一条隔一条插进去，
        # 让内存预算里剩下的零头也用上（06 §16.1 H4）
        order = list(grid.get("run_order") or [])
        inter = grid.get("interleave")
        rank = lambda r: (order.index(r["group"]) if r["group"] in order else len(order))
        big = sorted((r for r in runs if r["group"] != inter), key=rank)
        small = [r for r in runs if r["group"] == inter]
        out = []
        while big or small:
            if big:
                out.append(big.pop(0))
            if small:
                out.append(small.pop(0))
        return out
    order = list(grid.get("run_order") or grid["algos"])

    def key(ir):
        i, r = ir
        a = "pixel" if r["obs_mode"] == "pixel" else r["algo"]
        return (order.index(a) if a in order else len(order), i)
    return [r for _, r in sorted(enumerate(runs), key=key)]


def mem_estimate(run, grid):
    table = grid.get("mem_gb", {})
    if grid.get("ablation"):
        # v0.3.8（任务书 34-B）：feature_store_mode=mmap 的 run 查 `mmap` 行（特征不进进程私有内存）
        if (run.get("set") or {}).get("feature_store_mode") == "mmap" and "mmap" in table:
            by_ds = table["mmap"]
            return float(by_ds.get(run["encoder"], by_ds.get("default", 5)))
        by_ds = table.get(run["dataset"], {})
        return float(by_ds.get(run["encoder"], by_ds.get("default", 25)))
    by_algo = table.get(run["algo"], table.get("ppo", {}))
    return float(by_algo.get(run["encoder"], by_algo.get("default", 25)))


# ---------------- collect ----------------

ENCODERS = ("resnet50", "gigapath-flash", "virchow2")
CLASSES = ("macro", "micro", "itc")
RL_ALGOS = ("ppo", "dqn", "qrdqn", "rppo")
IL_METHODS = ("bc-bfs", "dagger-bfs")
REF_ORDER = ("random", "greedy", "bfs", "exhaustive", "classifier-descent", "surprise-scan",
             "abmil@1", "abmil@5", "abmil@20") + IL_METHODS
L_COLS = ("full", 7, 5, 3)


def eval_one(args):
    """一个 run 的离线评估，缓存到 <dir>/eval-final.csv（max_step 倍数 m ≠ 1 时
    eval-final-x<m>.csv，只评 `modes` 里的口径；06 §15.3 F15）。"""
    run, d, force, mult, modes = args
    out = os.path.join(d, "eval-final.csv" if mult == 1 else f"eval-final-x{mult}.csv")
    if os.path.exists(out) and not force:
        return out, 0.0
    from eval_model import COLUMNS, evaluate_model
    from train_agent import load_model
    cfg_path = os.path.join(d, "config.yaml")
    with open(cfg_path if os.path.exists(cfg_path) else run["config"]) as f:
        cfg = yaml.safe_load(f)
    cfg["encoder"] = run["feature_encoder"]
    cfg["levels"] = run["levels"]
    if run["obs_mode"]:
        cfg["obs_mode"] = run["obs_mode"]
    if run["obs_context"] is None:
        cfg.pop("obs_context", None)
    if mult != 1:
        cfg["max_step"] = int(cfg["max_step"]) * mult
    zips = sorted(glob.glob(os.path.join(d, "checkpoint", "*_final.zip")))
    model = load_model(zips[-1], device="cpu")
    t0 = time.perf_counter()
    rows = []
    for mode, det, n, eps in MODES:
        if mode not in modes:
            continue
        r, _ = evaluate_model(cfg, model, "val", cfg["eval_windows"], det, n, seed=0,
                              sticky_eps=eps, run=run["name"])
        rows.extend(r)
    tmp = out + ".partial"
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, out)
    return out, time.perf_counter() - t0


def summarize_episodes(df, max_step):
    from histogym.eval import summarize
    out = {}
    for mode, g in df.groupby("mode"):
        rows = g.to_dict("records")
        pw = [list(x["success"].astype(bool)) for _, x in g.groupby("key", sort=False)]
        n = int(g.groupby("key").size().max())
        s = summarize(rows, pw, n, max_step=max_step)
        s["n_windows"] = len(pw)
        s.update(episode_extras(g))
        out[mode] = s
    return out


def episode_extras(g):
    """效率比（成功 episode 的步数 / BFS 最短，逐 episode 取比再平均）与按类成功率。"""
    out = {}
    if "bfs_steps" in g:
        ok = g[(g["success"] > 0) & (g["bfs_steps"] > 0)]
        out["efficiency"] = float((ok["steps"] / ok["bfs_steps"]).mean()) if len(ok) else float("nan")
        out["success_steps_mean"] = float(ok["steps"].mean()) if len(ok) else float("nan")
    if "label" in g:
        for c in CLASSES:
            x = g[g["label"] == c]
            out[f"success_{c}"] = float(x["success"].mean()) if len(x) else float("nan")
            out[f"n_windows_{c}"] = int(x["key"].nunique()) if len(x) else 0
    return out


def per_window_scores(df):
    """-> {mode: Series(key -> 成功率)}"""
    return {m: g.groupby("key")["success"].mean() for m, g in df.groupby("mode")}


def iqm_ci(matrix, reps=10000, seed=0):
    """matrix (n_seed, n_window) -> (iqm, lo, hi)；rliable 不在时自己做分层自助。"""
    try:
        from rliable import library as rly
        from rliable import metrics
        est, ci = rly.get_interval_estimates({"x": matrix},
                                             lambda x: np.array([metrics.aggregate_iqm(x)]),
                                             reps=reps)
        return float(est["x"][0]), float(ci["x"][0][0]), float(ci["x"][1][0])
    except ImportError:
        from scipy import stats
        rng = np.random.default_rng(seed)
        n_s, n_w = matrix.shape
        est = stats.trim_mean(matrix.ravel(), 0.25)
        bs = []
        for _ in range(reps):
            idx = rng.integers(n_s, size=(n_s, n_w))
            bs.append(stats.trim_mean(np.take_along_axis(matrix, idx, 0).ravel(), 0.25))
        return float(est), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def progress_stats(d):
    prog = os.path.join(d, "log", "progress.csv")
    if not os.path.exists(prog):
        return {}
    p = pd.read_csv(prog)
    out = {}
    if "time/fps" in p:
        out["train_fps_mean"] = float(p["time/fps"].dropna().mean())
    for col in ("time/train_seconds", "time/time_elapsed"):
        if col in p and p[col].notna().any():
            out["train_seconds"] = float(p[col].dropna().iloc[-1])
            break
    return out


def load_windows(path):
    """评估窗口表 -> 以 (slide, L, window) 为键的 label / bfs_steps / L_full。"""
    wt = pd.read_csv(path)
    lv = pd.to_numeric(wt["levels"], errors="coerce")        # "null" 读进来是 NaN
    wt["L"] = [("full" if pd.isna(v) else str(int(v))) for v in lv]
    wt["window"] = (wt["z_s"].astype(str) + " " + wt["x0"].astype(str) + " "
                    + wt["y0"].astype(str))
    return wt[["slide", "L", "window", "label", "bfs_steps", "L_full"]]


def attach_windows(df, L, wt):
    """给参照 / IL 的逐 episode CSV 补 key、label、bfs_steps（按窗口表）。"""
    Ls = str(lname(L))
    df = df.copy()
    df["window"] = df["window"].astype(str)
    w = wt[wt["L"] == Ls].drop(columns=["L"])
    drop = [c for c in ("label", "bfs_steps") if c in df]
    df = df.drop(columns=drop).merge(w, on=["slide", "window"], how="left")
    df["key"] = df["slide"] + "|" + Ls + "|" + df["window"]
    if "tiles_stepped" not in df:
        df["tiles_stepped"] = df["tiles_viewed"]
    if "tiles_observed" not in df:
        df["tiles_observed"] = df["tiles_viewed"]
    return df


def parse_ref_name(base):
    """<policy>[-<enc>]-c16val-L<L>[-k<k>] -> (method, encoder, L)；abmil 的 k 进 method。"""
    head, rest = base.split("-c16val-")
    L = rest.split("-")[0][1:]
    L = "full" if L in ("null", "None", "full") else int(L)
    method, enc = head, ""
    for e in ENCODERS:
        if head.endswith("-" + e):
            method, enc = head[: -len(e) - 1], e
    suffix = rest[len(rest.split("-")[0]):].lstrip("-")
    if suffix.startswith("k"):
        method = f"{method}@{suffix[1:]}"
    return method, enc, L


def ref_groups(grid, wt):
    """参照策略 CSV（run_policy 输出）-> [(meta, 逐 episode df)]；mode = ref。"""
    out = []
    for pat in grid.get("refs") or []:
        for path in sorted(glob.glob(pat)):
            base = os.path.basename(path)[:-4]
            if "-c16val-" not in base:
                continue
            method, enc, L = parse_ref_name(base)
            if L not in L_COLS:
                continue
            df = attach_windows(pd.read_csv(path), None if L == "full" else L, wt)
            df["mode"] = "ref"
            meta = {"run": base, "dir": path, "kind": "ref", "algo": method,
                    "encoder": enc or "—", "L": str(L), "seed": 0, "mult": 1}
            out.append((meta, df))
    return out


def il_groups(grid, wt):
    """bc-bfs / dagger-bfs run（29-F2，`train_bc.py`）的训练末评估逐 episode CSV
    （log/eval_{det,sto}_episodes.csv，与 RL 同一 evaluate 口径）-> [(meta, df)]。"""
    import re
    pat = re.compile(r"^\d{4}-\d{2}-\d{2}-\d{4}-(" + "|".join(IL_METHODS)
                     + r")-(.+)-l(\w+)-s(\d+)$")
    latest = {}
    for d in sorted(glob.glob(os.path.join("runs", "20*-*-bfs-*"))):
        m = pat.match(os.path.basename(d))
        if not m or not os.path.exists(os.path.join(d, ".done")):
            continue
        latest[(m.group(1), m.group(2), m.group(3), int(m.group(4)))] = d
    out = []
    for (method, enc, Ls, seed), d in sorted(latest.items()):
        L = "full" if Ls in ("full", "null", "None") else int(Ls)
        frames = []
        for mode in ("det", "sto"):
            f = os.path.join(d, "log", f"eval_{mode}_episodes.csv")
            if os.path.exists(f):
                x = pd.read_csv(f)
                if "timesteps" in x:   # DAgger 每轮末都评一次：只取最后一轮（= 最终策略）
                    x = x[x["timesteps"] == x["timesteps"].max()]
                x["mode"] = mode
                frames.append(x)
        if not frames:
            continue
        df = attach_windows(pd.concat(frames, ignore_index=True),
                            None if L == "full" else L, wt)
        meta = {"run": os.path.basename(d)[16:], "dir": d, "kind": "il", "algo": method,
                "encoder": enc, "L": str(L), "seed": seed, "mult": 1}
        out.append((meta, df))
    return out


def collect(grid, runs, args):
    import multiprocessing as mp
    done = [(r, find_done(r)) for r in runs]
    missing = [r["name"] for r, d in done if d is None]
    todo = [(r, d, args.force, 1, ("det", "sto", "sticky")) for r, d in done if d is not None]
    # F15：max_step ×2 / ×4 只评指定的 算法 × 编码器（主表：PPO × E*）
    sm = grid.get("step_mult_eval") or {}
    mults = [int(m) for m in sm.get("mults", [])]
    for r, d in done:
        if d is None or r["obs_mode"] == "pixel":
            continue
        if r["algo"] == sm.get("algo") and r["encoder"] == sm.get("encoder"):
            todo += [(r, d, args.force, m, tuple(sm.get("modes", ["det", "sto"]))) for m in mults]
    print(f"[collect] {len(done) - len(missing)} 个已完成的 run，{len(missing)} 个未完成；"
          f"离线评 {len(todo)} 项（含 max_step 倍数）", flush=True)
    t0 = time.perf_counter()
    eval_sec = {}
    if todo:
        with mp.get_context("spawn").Pool(args.workers) as pool:
            for (out, dt), (r, d, _, m, _) in zip(pool.imap(eval_one, todo), todo):
                eval_sec[(r["name"], m)] = dt
                print(f"[collect] {r['name']} x{m} -> {out} ({dt:.0f}s)", flush=True)
    print(f"[collect] eval {time.perf_counter() - t0:.0f}s", flush=True)

    groups, comp_rows = [], []
    for r, d in done:
        if d is None:
            continue
        for m in [1] + ([x for x in mults] if (r["algo"] == sm.get("algo")
                                              and r["encoder"] == sm.get("encoder")) else []):
            f = os.path.join(d, "eval-final.csv" if m == 1 else f"eval-final-x{m}.csv")
            if not os.path.exists(f):
                continue
            meta = {"run": r["name"], "dir": d, "kind": "rl", "algo": r["algo"],
                    "encoder": r["encoder"], "L": str(lname(r["levels"])), "seed": r["seed"],
                    "mult": m}
            groups.append((meta, pd.read_csv(f)))
        ps = progress_stats(d)
        df = pd.read_csv(os.path.join(d, "eval-final.csv"))
        det = df[df["mode"] == "det"]
        n_steps = max(float(det["steps"].sum()), 1.0)
        comp_rows.append({"run": r["name"], "algo": r["algo"], "encoder": r["encoder"],
                          "L": lname(r["levels"]), "seed": r["seed"],
                          "train_seconds": ps.get("train_seconds", float("nan")),
                          "train_fps_mean": ps.get("train_fps_mean", float("nan")),
                          "eval_env_ms_per_step": 1000 * float(det["env_seconds"].sum()) / n_steps
                          if "env_seconds" in det else float("nan"),
                          "eval_policy_ms_per_step": 1000 * float(det["policy_seconds"].sum()) / n_steps
                          if "policy_seconds" in det else float("nan"),
                          "eval_seconds_all_modes": float(df["seconds"].sum()),
                          "gpu_hours": ps.get("train_seconds", float("nan")) / 3600.0})
    wt = load_windows(grid.get("eval_windows", "splits/c16-eval-windows.csv"))
    groups += ref_groups(grid, wt)
    if grid.get("il_runs", False):
        groups += il_groups(grid, wt)

    long_rows, scores = [], {}
    for meta, df in groups:
        ms = int(df["max_step"].iloc[0]) if "max_step" in df else None
        for mode, s in summarize_episodes(df, ms).items():
            row = {k: meta[k] for k in ("run", "dir", "kind", "algo", "encoder", "L", "seed")}
            row.update({"max_step_mult": meta["mult"], "mode": mode})
            row.update(s)
            long_rows.append(row)
        for mode, ser in per_window_scores(df).items():
            k = (meta["kind"], meta["algo"], meta["encoder"], meta["L"], mode, meta["mult"])
            scores.setdefault(k, {})[meta["seed"]] = ser

    name = grid["name"]
    os.makedirs("results", exist_ok=True)
    long_df = pd.DataFrame(long_rows)
    long_df.to_csv(os.path.join("results", f"{name}-table.csv"), index=False)
    iqm_rows = []
    for (kind, algo, enc, L, mode, mult), by_seed in sorted(scores.items(), key=lambda t: str(t[0])):
        keys = sorted(set.intersection(*[set(s.index) for s in by_seed.values()]))
        mat = np.array([[by_seed[k][w] for w in keys] for k in sorted(by_seed)], dtype=float)
        est, lo, hi = iqm_ci(mat, reps=args.reps)
        iqm_rows.append({"kind": kind, "algo": algo, "encoder": enc, "L": L, "mode": mode,
                         "max_step_mult": mult, "n_seeds": mat.shape[0],
                         "n_windows": mat.shape[1], "mean": float(mat.mean()),
                         "iqm": est, "ci_lo": lo, "ci_hi": hi})
    iqm_df = pd.DataFrame(iqm_rows)
    iqm_df.to_csv(os.path.join("results", f"{name}-iqm.csv"), index=False)
    comp = pd.DataFrame(comp_rows)
    comp_path = os.path.join("results", "compute.csv" if name == "main" else f"{name}-compute.csv")
    comp.to_csv(comp_path, index=False)
    # 参照线汇总（任务书 30 步骤 2）：参照 + IL，每 (方法, 编码器, L, 口径) 一行
    cell = cell_table(long_df, iqm_df)
    refs_path = os.path.join("results", "references.csv" if name == "main"
                             else f"{name}-references.csv")
    cell[cell["kind"].isin(["ref", "il"])].to_csv(refs_path, index=False, float_format="%.4f")
    cell.to_csv(os.path.join("results", f"{name}-cells.csv"), index=False, float_format="%.4f")
    print(f"[collect] wrote results/{name}-table.csv ({len(long_df)} rows), "
          f"results/{name}-iqm.csv ({len(iqm_df)} rows), results/{name}-cells.csv, {refs_path}, "
          f"{comp_path}; GPU 小时合计 {comp['gpu_hours'].sum() if len(comp) else 0:.1f}", flush=True)
    if args.md:
        lfull = lfull_stats(long_df, wt)
        write_md(args.md, cell, missing, comp, lfull)
        pareto(cell, os.path.dirname(os.path.abspath(args.md)), name)


def cell_table(long_df, iqm_df):
    """每 (kind, 算法, 编码器, L, 口径, max_step 倍数) 一格：seed 均值的各指标 + IQM / CI。"""
    keys = ["kind", "algo", "encoder", "L", "mode", "max_step_mult"]
    num = [c for c in long_df.columns if c not in keys + ["run", "dir", "seed"]
           and pd.api.types.is_numeric_dtype(long_df[c])]
    g = long_df.groupby(keys, dropna=False)
    cell = g[num].mean().reset_index()
    cell["n_seeds"] = g.size().values
    iq = iqm_df.rename(columns={"mean": "score_mean"})[keys + ["n_windows", "score_mean", "iqm",
                                                                 "ci_lo", "ci_hi"]]
    cell = cell.drop(columns=["n_windows"], errors="ignore").merge(iq, on=keys, how="left")
    return cell


def lfull_stats(long_df, wt):
    """full 列表头用：评估窗口所在切片的 L_full 中位数与范围（06 §15.4 G1 / §16.1 H1）。"""
    x = wt[wt["L"] == "full"]
    slides = set()
    for d in long_df[(long_df["L"] == "full") & (long_df["kind"] == "rl")]["dir"].unique()[:1]:
        slides = set(pd.read_csv(os.path.join(d, "eval-final.csv"))["slide"])
    if slides:
        x = x[x["slide"].isin(slides)]
    v = x.drop_duplicates("slide")["L_full"].astype(int)
    if v.empty:
        return None
    return int(np.median(v)), int(v.min()), int(v.max()), len(v)


def row_order(cell):
    """宽表行序：RL（算法 × 编码器，pixel 在 PPO 末尾）→ 参照 → IL → 人类占位（33 填）。"""
    rows = []
    present = set(zip(cell["kind"], cell["algo"], cell["encoder"]))
    for a in RL_ALGOS:
        for e in ENCODERS + ("pixel",):
            if ("rl", a, e) in present:
                rows.append(("rl", a, e))
    for m in REF_ORDER:
        for kind in ("ref", "il"):
            for e in ("—",) + ENCODERS:
                if (kind, m, e) in present:
                    rows.append((kind, m, e))
    rows.append(("human", "human (33)", "—"))
    return rows


def header(lfull):
    names = {"full": "full（整片" + (f"；L_full 中位 {lfull[0]}，{lfull[1]}–{lfull[2]}" if lfull
                                     else "") + "）",
             7: "7（8 mm）", 5: "5（2 mm）", 3: "3（0.5 mm）"}
    return names


def fmt_iqm(x):
    if x is None or pd.isna(x.get("iqm")):
        return "—"
    if x["n_seeds"] <= 1 and x["kind"] == "ref":
        return "%.3f†" % x["score_mean"]
    return "%.3f [%.3f, %.3f]" % (x["iqm"], x["ci_lo"], x["ci_hi"])


def wide(cell, rows, modes, fmt, names, mult=1):
    lines = ["| 方法 | 编码器 | " + " | ".join(names[c] for c in L_COLS) + " |",
             "|---|---|" + "---|" * len(L_COLS)]
    for kind, algo, enc in rows:
        cells = []
        for L in L_COLS:
            if kind == "human":
                cells.append("（33 填）")
                continue
            x = cell[(cell["kind"] == kind) & (cell["algo"] == algo) & (cell["encoder"] == enc)
                     & (cell["L"].astype(str) == str(L)) & (cell["max_step_mult"] == mult)
                     & (cell["mode"].isin(modes))]
            if x.empty:
                cells.append("—")
                continue
            x = x.sort_values("mode", key=lambda s: s.map({m: i for i, m in enumerate(modes)}))
            cells.append(fmt(x.iloc[0]))
        if kind == "human" and fmt is not fmt_iqm:
            continue
        lines.append(f"| {algo} | {enc} | " + " | ".join(cells) + " |")
    return lines


def num(col, digits=3):
    def f(x):
        v = x.get(col)
        return "—" if v is None or pd.isna(v) else f"%.{digits}f" % v
    return f


def write_md(path, cell, missing, comp, lfull):
    names = header(lfull)
    rows = row_order(cell)
    rl_rows = [r for r in rows if r[0] == "rl"]
    lines = ["# 主表（`benchmark.py --collect` 生成）", "",
             "数字来源 = 离线评每个 run 的 `_final.zip`（06 §15.2 E3；c16 val 固定窗口，"
             "det 1 条 + sto 8 条 / 窗口 + sticky det ε=0.05，seed 0）。IQM [95% 分层自助 CI]："
             "rliable，单位 = (seed, window) 的成功率。参照策略（`kind=ref`）无 seed，† = 成功率均值"
             "（确定性参照不算 IQM，random 为每窗口 8 条的均值）；bc-bfs / dagger-bfs 取 29 训练末"
             "同口径评估（det / sto，无 sticky）。L 列：" + "、".join(names[c] for c in L_COLS)
             + "。", ""]

    def sec(title, body, note=None):
        lines.extend([f"## {title}", ""] + ([note, ""] if note else []) + body + [""])

    sec("sto 成功率 IQM [95% CI]（主表）", wide(cell, rows, ("sto", "ref"), fmt_iqm, names))
    sec("sto 成功率均值（seed 均值；与参照同口径直接比）",
        wide(cell, rows, ("sto", "ref"), num("success_rate"), names))
    sec("det 成功率 IQM [95% CI]", wide(cell, rows, ("det", "ref"), fmt_iqm, names),
        "det 每格是 0/1，IQM = 中间 50% 的均值，随 0/1 比例跳动（29 待决策 2）；均值见下表。")
    sec("det 成功率均值", wide(cell, rows, ("det", "ref"), num("success_rate"), names))
    sec("sticky det（ε = 0.05）成功率 IQM [95% CI]",
        wide(cell, rl_rows, ("sticky",), fmt_iqm, names))
    for col, title in (("success_at_8", "success@8（sto：同窗口 8 条至少一条成功）"),
                       ("pass^8", "pass^8（sto：同窗口 8 条全部成功）"),
                       ("success@10", "success@10（sto：10 步内成功）"),
                       ("success@25", "success@25（sto：25 步内成功）"),
                       ("partial", "partial（sto：z_target 层到过的最大 overlap 均值）")):
        sec(title, wide(cell, rows if col in ("success@10", "success@25", "partial") else
                        [r for r in rows if r[0] != "ref" or r[1] == "random"],
                        ("sto", "ref"), num(col), names))

    def obs(x):
        a, b = x.get("tiles_observed_mean"), x.get("tiles_stepped_mean")
        if a is None or pd.isna(a):
            return "—"
        return "%.1f / %.1f" % (a, b)
    sec("tiles_observed / tiles_stepped（sto；参照为 ref）", wide(cell, rows, ("sto", "ref"), obs, names))
    eff = num("efficiency", 2)
    sec("效率比（sto：成功 episode 步数 / BFS 最短步数，逐 episode 取比再平均）",
        wide(cell, [r for r in rows if not (r[1] == "exhaustive" or r[1].startswith("abmil"))],
             ("sto", "ref"), eff, names),
        "exhaustive / abmil@k 一步看完子树（steps = 1），效率比无意义，不列。")
    # 按类分层：PPO 各编码器 + sto 均值最高的非 PPO RL 算法（最佳编码器）
    rl = cell[(cell["kind"] == "rl") & (cell["mode"] == "sto") & (cell["max_step_mult"] == 1)
              & (cell["encoder"] != "pixel")]
    best = rl.groupby(["algo", "encoder"])["iqm"].mean().sort_values(ascending=False)
    other = [k for k in best.index if k[0] != "ppo"][:1]
    cls_rows = [("rl", "ppo", e) for e in ENCODERS] + [("rl",) + k for k in other]
    body = ["| 方法 | 编码器 | 类 | " + " | ".join(names[c] for c in L_COLS) + " |",
            "|---|---|---|" + "---|" * len(L_COLS)]
    for kind, algo, enc in cls_rows:
        for c in CLASSES:
            cells = []
            for L in L_COLS:
                x = rl[(rl["algo"] == algo) & (rl["encoder"] == enc)
                       & (rl["L"].astype(str) == str(L))]
                cells.append("—" if x.empty or pd.isna(x.iloc[0].get(f"success_{c}")) else
                             "%.3f (n=%d)" % (x.iloc[0][f"success_{c}"],
                                              x.iloc[0][f"n_windows_{c}"]))
            body.append(f"| {algo} | {enc} | {c} | " + " | ".join(cells) + " |")
    sec("按类分层 sto 成功率（seed 均值；n = 窗口数）", body,
        f"PPO 三个编码器 + sto IQM（四档平均）最高的非 PPO 算法：{', '.join('×'.join(k) for k in other) or '无'}。")
    # max_step 倍数（F15）
    sm = cell[(cell["kind"] == "rl") & (cell["mode"].isin(["sto", "det"]))]
    mults = sorted(set(sm["max_step_mult"]))
    if len(mults) > 1:
        tgt = sm[sm["max_step_mult"] > 1][["algo", "encoder"]].drop_duplicates()
        body = ["| 方法 | 编码器 | max_step | 口径 | " + " | ".join(names[c] for c in L_COLS) + " |",
                "|---|---|---|---|" + "---|" * len(L_COLS)]
        for _, t in tgt.iterrows():
            for m in mults:
                for mode in ("sto", "det"):
                    cells = []
                    for L in L_COLS:
                        x = sm[(sm["algo"] == t["algo"]) & (sm["encoder"] == t["encoder"])
                               & (sm["max_step_mult"] == m) & (sm["mode"] == mode)
                               & (sm["L"].astype(str) == str(L))]
                        if x.empty:
                            cells.append("—")
                        elif mode == "sto":
                            cells.append(fmt_iqm(x.iloc[0]))
                        else:
                            cells.append("%.3f" % x.iloc[0]["success_rate"])
                    body.append(f"| {t['algo']} | {t['encoder']} | ×{m} | "
                                f"{'sto IQM [CI]' if mode == 'sto' else 'det 均值'} | "
                                + " | ".join(cells) + " |")
        sec("max_step ×1 / ×2 / ×4（06 §15.3 F15）", body)
    if len(comp):
        c = comp.groupby("algo").agg(runs=("run", "size"), gpu_h=("gpu_hours", "sum"),
                                     fps_median=("train_fps_mean", "median"),
                                     fps_min=("train_fps_mean", "min"),
                                     fps_max=("train_fps_mean", "max"))
        body = ["| 算法 | run 数 | 训练墙钟合计 h | fps 中位 | fps 范围 |", "|---|---|---|---|---|"]
        for a, r in c.iterrows():
            body.append(f"| {a} | {int(r['runs'])} | {r['gpu_h']:.1f} | {r['fps_median']:.0f} | "
                        f"{r['fps_min']:.0f}–{r['fps_max']:.0f} |")
        body.append(f"| 合计 | {int(c['runs'].sum())} | {c['gpu_h'].sum():.1f} | | |")
        sec("算力（训练墙钟 = progress.csv 的 time/time_elapsed；并发下测得）", body)
    if missing:
        lines += [f"未完成（不在表里）：{len(missing)} 个 run：" + ", ".join(missing), ""]
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote", path)


def pareto(cell, outdir, name):
    """帕累托点（sto / ref 成功率均值 vs tiles_observed）-> <outdir>/pareto-points.csv，
    每个编码器一张 `plot_pareto.py` 图（参照 + IL + PPO 各 L）。"""
    import subprocess
    x = cell[(cell["max_step_mult"] == 1) & (
        ((cell["kind"] == "ref") & (cell["mode"] == "ref"))
        | ((cell["kind"] == "il") & (cell["mode"] == "sto"))
        | ((cell["kind"] == "rl") & (cell["algo"] == "ppo") & (cell["mode"] == "sto")
           & (cell["encoder"] != "pixel")))]
    pts = pd.DataFrame({"method": x["algo"], "encoder": x["encoder"].replace({"—": ""}),
                        "L": x["L"].astype(str), "success": x["success_rate"],
                        "tiles_observed": x["tiles_observed_mean"]})
    os.makedirs(outdir, exist_ok=True)
    pp = os.path.join(outdir, "pareto-points.csv")
    pts.to_csv(pp, index=False, float_format="%.4f")
    here = os.path.dirname(os.path.abspath(__file__))
    for e in ENCODERS:
        subprocess.run([sys.executable, os.path.join(here, "plot_pareto.py"), "--points", pp,
                        "--encoder", e, "--out", os.path.join(outdir, f"pareto-{e}.png")],
                       check=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--grid", required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--dry_run", action="store_true")
    g.add_argument("--run", action="store_true")
    g.add_argument("--collect", action="store_true")
    p.add_argument("--resume", action="store_true",
                   help="与 --run 同义（--run 本来就跳过已完成的 run），为任务书的说法保留")
    p.add_argument("--retry_failed", action="store_true",
                   help="与 --run 一起用：只重跑 results/benchmark-failures.txt 里仍未完成的 run")
    p.add_argument("--per_gpu", type=int, default=None)
    p.add_argument("--budget", type=float, default=None, help="内存预算 GB（默认 grid 或 100）")
    p.add_argument("--reserve", type=float, default=None, help="MemAvailable 余量 GB（默认 8）")
    p.add_argument("--stagger", type=float, default=90.0)
    p.add_argument("--workers", type=int, default=3, help="--collect 的并行评估进程数")
    p.add_argument("--reps", type=int, default=10000, help="自助重采样次数")
    p.add_argument("--force", action="store_true", help="--collect 时重算已有的 eval-final.csv")
    p.add_argument("--md", default=None, help="--collect 时写 Markdown 宽表到这里")
    p.add_argument("--groups", default=None,
                   help="消融网格：只处理这些组（逗号分隔；v0.3.8，任务书 34 分批启动用）")
    args = p.parse_args()

    grid = load_grid(args.grid)
    runs = expand(grid)
    if args.groups and not args.collect:
        keep = set(args.groups.split(","))
        runs = [r for r in runs if r.get("group") in keep]
    if args.dry_run:
        done = 0
        for r in runs:
            d = find_done(r)
            done += d is not None
            print(f"{r['name']:45s} {r['algo']:6s} {r['encoder']:15s} L={lname(r['levels'])!s:5s} "
                  f"seed={r['seed']} mem≈{mem_estimate(r, grid):.0f}GB "
                  f"{'DONE ' + d if d else ''}")
        if grid.get("ablation"):
            groups = {}
            for r in runs:
                groups[r["group"]] = groups.get(r["group"], 0) + 1
            print(f"[dry_run] {len(runs)} runs：" + "、".join(f"{g} {n}" for g, n in
                                                           sorted(groups.items()))
                  + f"；名字不重复；已完成 {done}")
            for r in order_runs(runs, grid)[:6]:
                try:
                    print("  ", command(r, grid))
                except SystemExit as e:        # init_from 的 zip 还不在（dry_run 只提示）
                    print("  ", e)
            return
        n_main = len(grid["algos"]) * len(grid["encoders"]) * len(grid["levels"]) * len(grid["seeds"])
        print(f"[dry_run] {len(runs)} runs（主网格 {n_main} + extra {len(runs) - n_main}），"
              f"名字不重复；已完成 {done}")
        return
    if args.collect:
        if grid.get("ablation"):
            from ablation_collect import collect_ablation
            collect_ablation(grid, runs, args)
        else:
            collect(grid, runs, args)
        return

    # --run / --resume
    from job_queue import run_queue
    logdir = os.path.join("runs", f"benchmark-{grid['name']}")
    gpus = [str(x) for x in grid.get("gpus", [0, 1])]
    os.makedirs("results", exist_ok=True)
    fail_path = os.path.join("results", "benchmark-failures.txt")
    prog_path = os.path.join("results", "benchmark-progress.txt")
    retry = None
    if args.retry_failed:
        retry = set()
        if os.path.exists(fail_path):
            with open(fail_path) as f:
                retry = {ln.split("\t")[2] for ln in f if ln.count("\t") >= 3}
    jobs, skipped = [], 0
    for r in order_runs(runs, grid):
        if find_done(r):
            skipped += 1
            continue
        if retry is not None and r["name"] not in retry:
            continue
        jobs.append((r["name"], gpus[len(jobs) % len(gpus)], mem_estimate(r, grid),
                     command(r, grid)))
    total, n_fin = len(runs), [skipped]
    print(f"[run] {len(runs)} runs：跳过已完成 {skipped}，待跑 {len(jobs)}"
          + ("（--retry_failed）" if retry is not None else ""), flush=True)

    def progress(line):
        with open(prog_path, "a") as f:
            f.write(f"{time.strftime('%F %T')}\t{line}\n")

    progress(f"[{grid['name']}] queue start: {len(jobs)} to run, {skipped}/{total} done")

    def on_start(name, gpu):
        progress(f"start  {name}  gpu{gpu}")

    def on_finish(name, rc):
        if rc != 0:
            with open(fail_path, "a") as f:
                f.write(f"{time.strftime('%F %T')}\t{grid['name']}\t{name}\trc={rc}\t"
                        f"log={os.path.join(logdir, name + '.log')}\n")
        else:
            n_fin[0] += 1
        progress(f"{'done ' if rc == 0 else 'FAIL '} {name}  rc={rc}  [{n_fin[0]}/{total} done]")

    run_queue(jobs, logdir,
              budget=args.budget or grid.get("budget", 100.0),
              per_gpu=args.per_gpu or grid.get("per_gpu", 5),
              reserve=args.reserve or grid.get("reserve", 8.0),
              stagger=args.stagger, on_finish=on_finish, on_start=on_start)
    progress(f"[{grid['name']}] queue empty [{n_fin[0]}/{total} done]")
    print("[run] queue empty", flush=True)


if __name__ == "__main__":
    main()
