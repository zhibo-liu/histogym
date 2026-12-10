"""消融网格的汇总（任务书 32 步骤 3；`benchmark.py --collect --grid configs/benchmark-ablation.yaml`）。

对每个已完成的消融 run 离线评 `_final.zip`（与主表同一段 `eval_model.evaluate_model`：det 1 +
sto 8 + sticky det / 窗口，seed 0，c16 val 或 mini32 val 的固定窗口），缓存 `runs/<dir>/eval-final.csv`；
网格条目带 `evals` 的再按每个口径各评一次（`eval-final-<tag>.csv`）：

    {tag: l5, config: configs/ppo_l5.yaml}                 # 换一套环境 config（另一档 L）评同一个模型
    {tag: fixed, set: {random_start: false}}                # 只改几个键
    {tag: seg-l3, config: ..., model_run: "abl-E-relayseg-l3-s{seed}"}   # 评另一个 run 的模型（接力的前几段）
    {tag: lfull-t500k, config: ..., checkpoint: t500000}    # 评中途存的 *_t500000.zip（34-F，save_at）

`baselines`（主表已有的 `eval-final.csv`）按 `baseline_seeds` 并排进同一张表，不重评。

输出（`results/`）：
  ablations-table.csv   长表：一行 = (group, variant, tag, seed, mode)
  ablations-cells.csv   每格：seed 均值 + rliable IQM / 分层自助 95% CI（单位 (seed, window)）
  ablations-<G>.csv     每组一张（= cells 里该组的行）
  `--md <path>`         Markdown：每组一张表
列里除主表那些指标外另有：`entropy_rollout` / `entropy_policy`（训练末的动作经验熵 / 策略解析熵）、
`act_<i>`（sto 评估里各动作的占比）、declare 口径的 `declared` / `misdeclare` / `touched` / `miss`
（误声明 = 声明了但 overlap < τ；漏声明 = 踩到过成功态但 episode 没成功）。
"""
import csv
import glob
import os
import time

import numpy as np
import pandas as pd
import yaml

SKIP_SET_KEYS = ("sfl", "max_step_by_levels", "sfl_log_freq", "levels", "save_at")


def _bm():
    import benchmark
    return benchmark


def eval_specs(run):
    return [{"tag": ""}] + list(run.get("evals") or [])


def eval_path(d, tag):
    return os.path.join(d, "eval-final.csv" if not tag else f"eval-final-{tag}.csv")


def eval_cfg(run, d, spec):
    """-> 评估用的 cfg：spec.config 给了就用它（加上 run 的 `set` 里与环境有关的键），否则用
    run 目录的 config.yaml；最后叠 spec.set。"""
    if spec.get("config"):
        with open(spec["config"]) as f:
            cfg = yaml.safe_load(f)
        cfg.update({k: v for k, v in (run.get("set") or {}).items() if k not in SKIP_SET_KEYS})
    else:
        with open(os.path.join(d, "config.yaml")) as f:
            cfg = yaml.safe_load(f)
    cfg["encoder"] = run["feature_encoder"]
    cfg.update(spec.get("set") or {})
    return cfg


def eval_one(args):
    run, d, spec, force = args
    out = eval_path(d, spec.get("tag"))
    if os.path.exists(out) and not force:
        return out, 0.0
    from eval_model import COLUMNS, evaluate_model
    from train_agent import load_model
    bm = _bm()
    cfg = eval_cfg(run, d, spec)
    mdir = d
    if spec.get("model_run"):
        mdir = bm.find_done({"name": spec["model_run"].format(seed=run["seed"]),
                             "group": run["group"], "total_timesteps": 0})
        if mdir is None:
            raise SystemExit(f"{run['name']}: model_run {spec['model_run']} 没有完成的 run")
    # v0.3.8（任务书 34-F）：spec.checkpoint = "t500000" 评训练中途存的 `*_t500000.zip`
    # （train_agent 的 save_at）而不是 `_final.zip`
    zips = sorted(glob.glob(os.path.join(
        mdir, "checkpoint", f"*_{spec.get('checkpoint') or 'final'}.zip")))
    if not zips:
        raise SystemExit(f"{run['name']}: 没有 checkpoint {spec.get('checkpoint') or 'final'}")
    model = load_model(zips[-1], device="cpu")
    t0 = time.perf_counter()
    rows = []
    for mode, det, n, eps in bm.MODES:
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


def train_stats(d):
    """训练末的熵与训练成功率（progress.csv 最后一个非空值）。"""
    prog = os.path.join(d, "log", "progress.csv")
    out = {}
    if not os.path.exists(prog):
        return out
    p = pd.read_csv(prog)

    def last(col):
        return float(p[col].dropna().iloc[-1]) if col in p and p[col].notna().any() else np.nan
    out["entropy_rollout"] = last("rollout/policy_entropy")
    out["entropy_policy"] = -last("train/entropy_loss")
    out["train_ep_rew_mean"] = last("rollout/ep_rew_mean")
    out["train_ep_len_mean"] = last("rollout/ep_len_mean")
    for col in ("time/train_seconds", "time/time_elapsed"):
        if col in p and p[col].notna().any():
            out["train_seconds"] = float(p[col].dropna().iloc[-1])
            break
    out["train_fps_mean"] = float(p["time/fps"].dropna().mean()) if "time/fps" in p else np.nan
    return out


def episode_flags(df, cfg, declare):
    """给逐 episode 表加 declared / misdeclare / touched / miss 四列（0/1）。
    touched = z_target 层到过的最大 overlap（partial）≥ 该切片的 τ；touch 口径下 = success。"""
    tbc = cfg.get("tau_by_class") or {}
    tau = df["label"].map(lambda c: float(tbc.get(c, cfg.get("tau", 0.25))))
    df = df.copy()
    df["touched"] = (df["partial"] >= tau - 1e-9).astype(int)
    if declare:
        lv = pd.to_numeric(df["levels"], errors="coerce")
        z_s = df["window"].str.split().str[0].astype(int)
        last_a = df["actions"].astype(str).str.split().str[-1].astype(int)
        last_z = df["positions"].astype(str).str.split(";").str[-1].str.split(",").str[0].astype(int)
        if lv.notna().all():
            at_target = last_z == (z_s + lv.astype(int) - 1)
        else:   # full：z_target = 轨迹最后一格所在层，只能靠「episode 提前结束」判
            at_target = df["steps"] < df["max_step"]
        df["declared"] = ((df["success"] > 0) | ((last_a == 6) & at_target)).astype(int)
    else:
        df["declared"] = df["success"].astype(int)
    df["misdeclare"] = ((df["declared"] > 0) & (df["success"] == 0)).astype(int)
    df["miss"] = ((df["touched"] > 0) & (df["success"] == 0)).astype(int)
    return df


def action_fracs(g, n_actions=10):
    acts = np.array([int(a) for s in g["actions"].astype(str) for a in s.split()], dtype=int)
    if len(acts) == 0:
        return {}
    c = np.bincount(acts, minlength=n_actions) / len(acts)
    return {f"act_{i}": float(v) for i, v in enumerate(c)}


def rows_for(meta, df, cfg):
    """一个 (run, 口径) 的逐 episode 表 -> 长表若干行（每个 mode 一行）+ 逐窗口得分。"""
    bm = _bm()
    declare = cfg.get("terminate_on", "touch") == "declare"
    df = episode_flags(df, cfg, declare)
    ms = int(df["max_step"].iloc[0])
    summ = bm.summarize_episodes(df, ms)
    out = []
    for mode, s in summ.items():
        g = df[df["mode"] == mode]
        row = dict(meta, mode=mode, max_step=ms)
        row.update(s)
        for col in ("declared", "misdeclare", "touched", "miss"):
            row[col] = float(g[col].mean())
        row.update(action_fracs(g))
        out.append(row)
    return out, bm.per_window_scores(df)


def collect_ablation(grid, runs, args):
    import multiprocessing as mp
    bm = _bm()
    done = [(r, bm.find_done(r)) for r in runs]
    missing = [r["name"] for r, d in done if d is None]
    todo = [(r, d, spec, args.force) for r, d in done if d is not None for spec in eval_specs(r)]
    print(f"[collect] {len(done) - len(missing)} 个已完成的 run，{len(missing)} 个未完成；"
          f"离线评 {len(todo)} 项", flush=True)
    t0 = time.perf_counter()
    if todo:
        with mp.get_context("spawn").Pool(args.workers) as pool:
            for (out, dt), (r, d, spec, _) in zip(pool.imap(eval_one, todo), todo):
                if dt:
                    print(f"[collect] {r['name']} [{spec.get('tag') or 'default'}] -> {out} "
                          f"({dt:.0f}s)", flush=True)
    print(f"[collect] eval {time.perf_counter() - t0:.0f}s", flush=True)

    long_rows, scores = [], {}

    def add(meta, df, cfg):
        rows, pw = rows_for(meta, df, cfg)
        long_rows.extend(rows)
        for mode, ser in pw.items():
            k = (meta["group"], meta["variant"], meta["tag"], mode)
            scores.setdefault(k, {})[meta["seed"]] = ser

    for r, d in done:
        if d is None:
            continue
        ts = train_stats(d)
        for spec in eval_specs(r):
            f = eval_path(d, spec.get("tag"))
            if not os.path.exists(f):
                continue
            df = pd.read_csv(f)
            cfg = eval_cfg(r, d, spec)
            lv = cfg.get("levels")
            meta = {"group": r["group"], "variant": r["variant"], "tag": spec.get("tag") or "",
                    "run": r["name"], "dir": d, "kind": "abl", "encoder": r["encoder"],
                    "L": "full" if lv is None else str(lv), "seed": r["seed"]}
            meta.update(ts if not spec.get("model_run") else {})
            add(meta, df, cfg)
    for b in grid.get("baselines") or []:
        # v0.3.8（任务书 34）：基线条目可自带 `seeds`（主表 5 seeds）与 `kind`（34-C 把 32 的
        # abl-F-l{4,6,8}-s{0..2} 与本书补的 s{3,4} 并成同一格，kind 要相同）
        for seed in b.get("seeds", grid.get("baseline_seeds", grid["seeds"])):
            name = b["run"].format(seed=seed)
            d = bm.find_done({"name": name, "total_timesteps": int(grid["total_timesteps"])})
            if d is None or not os.path.exists(os.path.join(d, "eval-final.csv")):
                print(f"[collect] baseline {name}: 没有 eval-final.csv，跳过", flush=True)
                continue
            with open(os.path.join(d, "config.yaml")) as f:
                cfg = yaml.safe_load(f)
            lv = cfg.get("levels")
            meta = {"group": b["group"], "variant": b["variant"], "tag": b.get("tag", ""),
                    "run": name, "dir": d, "kind": b.get("kind", "main"),
                    "encoder": cfg.get("encoder"),
                    "L": "full" if lv is None else str(lv), "seed": seed}
            meta.update(train_stats(d))
            add(meta, pd.read_csv(os.path.join(d, "eval-final.csv")), cfg)

    os.makedirs("results", exist_ok=True)
    # v0.3.8：消融网格（name = ablation）照旧写 ablations-*；其他网格（34 的 gap）写 <name>-*
    out = "ablations" if grid.get("name", "ablation") == "ablation" else grid["name"]
    long_df = pd.DataFrame(long_rows)
    long_df.to_csv(os.path.join("results", f"{out}-table.csv"), index=False)
    iqm_rows = []
    for (group, variant, tag, mode), by_seed in sorted(scores.items(), key=lambda t: str(t[0])):
        keys = sorted(set.intersection(*[set(s.index) for s in by_seed.values()]))
        mat = np.array([[by_seed[k][w] for w in keys] for k in sorted(by_seed)], dtype=float)
        est, lo, hi = bm.iqm_ci(mat, reps=args.reps)
        iqm_rows.append({"group": group, "variant": variant, "tag": tag, "mode": mode,
                         "n_windows": mat.shape[1], "score_mean": float(mat.mean()),
                         "iqm": est, "ci_lo": lo, "ci_hi": hi,
                         "seed_min": float(mat.mean(axis=1).min()),
                         "seed_max": float(mat.mean(axis=1).max())})
    iqm_df = pd.DataFrame(iqm_rows)
    keys = ["group", "variant", "tag", "mode"]
    num = [c for c in long_df.columns if c not in keys + ["run", "dir", "seed", "kind", "encoder", "L"]
           and pd.api.types.is_numeric_dtype(long_df[c])]
    g = long_df.groupby(keys + ["kind", "encoder", "L"], dropna=False, sort=False)
    cell = g[num].mean().reset_index()
    cell["n_seeds"] = g.size().values
    cell = cell.drop(columns=["n_windows"], errors="ignore").merge(iqm_df, on=keys, how="left")
    cell.to_csv(os.path.join("results", f"{out}-cells.csv"), index=False, float_format="%.4f")
    for grp, x in cell.groupby("group", sort=False):
        x.dropna(axis=1, how="all").to_csv(os.path.join("results", f"{out}-{grp}.csv"),
                                           index=False, float_format="%.4f")
    print(f"[collect] wrote results/{out}-table.csv ({len(long_df)} rows), {out}-cells.csv "
          f"({len(cell)} cells), {out}-<group>.csv × {cell['group'].nunique()}", flush=True)
    if args.md:
        write_md(args.md, cell, missing, grid_path=getattr(args, "grid", None))


def write_md(path, cell, missing, grid_path=None):
    grid_path = grid_path or "configs/benchmark-ablation.yaml"
    lines = [f"# 消融表（`benchmark.py --collect --grid {grid_path}` 生成）", "",
             "数字来源 = 离线评每个 run 的 `_final.zip`（det 1 + sto 8 / 窗口，seed 0）；每格 = seed 均值，"
             "IQM [95% 分层自助 CI] 的单位 = (seed, window)。`kind=main` 的行是主表已有的 run（同 3 seeds）。", ""]

    def f(v, d=3):
        return "—" if v is None or pd.isna(v) else f"%.{d}f" % v
    for grp, x in cell.groupby("group", sort=False):
        lines += [f"## {grp}", "",
                  "| 变体 | 评估口径 | L | seeds | sto 均值 | sto IQM [95% CI] | seed 范围 | det | "
                  "success@8 | pass^8 | 步数 | 成功步数 | tiles_observed | 熵（经验 / 策略） |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for (variant, tag), y in x.groupby(["variant", "tag"], sort=False):
            s = y[y["mode"] == "sto"]
            d = y[y["mode"] == "det"]
            if s.empty:
                continue
            s, d = s.iloc[0], (d.iloc[0] if len(d) else None)
            lines.append(
                f"| {variant}{'（主表）' if s['kind'] == 'main' else ''} | {tag or '—'} | {s['L']} | "
                f"{int(s['n_seeds'])} | {f(s['success_rate'])} | "
                f"{f(s['iqm'])} [{f(s['ci_lo'])}, {f(s['ci_hi'])}] | "
                f"{f(s['seed_min'])}–{f(s['seed_max'])} | "
                f"{f(d['success_rate']) if d is not None else '—'} | {f(s.get('success_at_8'))} | "
                f"{f(s.get('pass^8'))} | {f(s['mean_ep_length'], 1)} | "
                f"{f(s.get('success_steps_mean'), 1)} | {f(s.get('tiles_observed_mean'), 1)} | "
                f"{f(s.get('entropy_rollout'), 2)} / {f(s.get('entropy_policy'), 2)} |")
        lines.append("")
    if missing:
        lines += [f"未完成（不在表里）：{len(missing)} 个 run：" + ", ".join(missing), ""]
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("wrote", path)
