"""VLM agent 的批量评估（任务书 31 步骤 2）：一家 provider × 一档 L × 一种接口 × 一种 prompt，
在 c16 val 的固定评估窗口上各跑 `--repeat` 条，`--workers` 个**进程**并发（每条 episode 自己建
一个单 slide 的 pixel 模式 HistoEnv；用进程不用线程：跳转接口从根跳到深层时 `plan_to_tile`
的 BFS 单线程要 ≈ 8 s，线程并发会被 GIL 串行化）。

    set -a; source ~/.config/historl/keys.env; set +a
    python scripts/run_vlm.py --provider qwen --levels 5 --interface step --prompt navigate-7
    python scripts/run_vlm.py --provider qwen --levels full --interface jump \\
        --prompt navigate-7-react --workers 8
    # sto 子集：30 个窗口（按类比例，seed 0）× 8 条，temperature 1
    python scripts/run_vlm.py --provider qwen --levels 5 --subset 30 --repeat 8 --temperature 1

输出（`results/vlm/<provider>/`，gitignore；报告用的那几份由收工时拷进 records）：
  `<run>-episodes.csv`  逐 episode，列同 `eval-final.csv`（eval_model.py）+ why / token / 美元 /
                        非法回复数等；每跑完一条追加一行，重跑时已有的 (slide, window, rep) 跳过
  `<run>-traj.jsonl`    逐步轨迹（eval_model 的 JSONL 格式）+ 每次询问的回复原文与 why
  `results/vlm-cost.csv` 每家一行的累计调用 / token / 估算美元（每次运行结束时重写）
费用上限（`VLM_<P>_CAP_USD` 或 45M 输入 token）到了就停，已完成的 episode 都在 CSV 里。
"""

import argparse
import csv
import json
import os
import random
import shutil
import sys
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from run_policy import make_env  # noqa: E402

from histogym.data.slide_dataset import dataset_for  # noqa: E402
from histogym.policies._driver import tile_of  # noqa: E402
from histogym.policies.llm_policy import (DEFAULT_LAYOUT, PROVIDERS,  # noqa: E402
                                          BudgetExceeded, LLMPolicy, VLMClient, prompt_layout)

CONFIG = {"3": "configs/ppo_l3.yaml", "5": "configs/ppo_l5.yaml", "7": "configs/ppo_l7.yaml",
          "full": "configs/ppo_lnull.yaml",
          # 任务书 46-A2：难度曲线的五档（max_step 按档，窗口表同一份）
          **{str(L): f"configs/curve/ppo_l{L}.yaml" for L in (2, 4, 6, 8, 9)}}
COLUMNS = ["timesteps", "slide", "window", "rep", "success", "steps", "return", "tiles_viewed",
           "run", "levels", "key", "label", "bfs_steps", "split", "mode", "actions", "positions",
           "tiles_stepped", "tiles_observed", "partial", "seconds", "policy_seconds",
           "env_seconds", "max_step",
           # VLM 专有
           "provider", "model", "interface", "prompt", "layout", "temperature", "n_calls",
           "n_new_calls", "tokens_in", "tokens_cached", "tokens_out", "usd", "n_illegal",
           "n_illegal_jump", "n_refused", "error", "latency_mean", "why",
           # 跳转接口：plan_to_tile 搜不到路的询问数（v0.3.12 起 = 不可达目标重问一次后仍不可达）
           # / 放开上限重搜的次数 / 目标 = 当前 tile 的原地跳（39-A）/ 寻路撞墙钟上限的次数（39-A）
           "n_plan_none", "n_plan_retry", "n_plan_self", "n_plan_timeout"]


def fix_header(csv_path):
    """任务书 39-A（O12）：已存在的 episodes.csv 表头与 COLUMNS 不符 → 先备份为 .bak，再按
    COLUMNS 重写表头、旧行缺的列补空。旧表头里有 COLUMNS 没有的列 → 报错（不丢数据）。
    -> True = 改写过。"""
    if not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0:
        return False
    with open(csv_path, newline="") as f:
        rd = csv.DictReader(f)
        header = list(rd.fieldnames or [])
        if header == COLUMNS:
            return False
        rows = list(rd)
    extra = [c for c in header if c not in COLUMNS]
    if extra:
        raise SystemExit(f"{csv_path}: 表头有 COLUMNS 之外的列 {extra}，不自动改写")
    shutil.copy2(csv_path, csv_path + ".bak")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, restval="")
        w.writeheader()
        w.writerows(rows)
    print(f"{csv_path}: 表头 {len(header)} 列 → {len(COLUMNS)} 列（备份 .bak）", flush=True)
    return True


def load_windows(path, names, levels):
    """-> [(slide, label, (z_s, x0, y0), bfs_steps)]，按表里的顺序，只留 names 里的切片。"""
    want = "null" if levels == "full" else levels
    keep = set(names)
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            lv = (r["levels"] or "null").strip()
            lv = "null" if lv in ("", "None", "none") else lv
            if lv == want and r["slide"] in keep:
                rows.append((r["slide"], r["label"], (int(r["z_s"]), int(r["x0"]), int(r["y0"])),
                             r.get("bfs_steps", "")))
    return rows


def stratified_subset(rows, n, seed=0):
    """按类比例抽 n 个窗口（最大余数法分配名额，类内 seed 固定的无放回抽样）。"""
    if n >= len(rows):
        return rows
    by = {}
    for r in rows:
        by.setdefault(r[1], []).append(r)
    quota = {c: n * len(v) / len(rows) for c, v in by.items()}
    take = {c: int(q) for c, q in quota.items()}
    rest = sorted(by, key=lambda c: quota[c] - take[c], reverse=True)
    for c in rest[: n - sum(take.values())]:
        take[c] += 1
    rng = random.Random(seed)
    chosen = set()
    for c in sorted(by):
        for r in rng.sample(by[c], take[c]):
            chosen.add((r[0], r[2]))
    return [r for r in rows if (r[0], r[2]) in chosen]


def run_one(cfg, paths, labels, policy, slide, label, window, bfs_steps, rep, meta):
    t0 = time.perf_counter()
    img, xml = paths[slide]
    env = make_env(cfg, img, xml, {}, labels=labels)
    try:
        out = policy.run(env, window, rep=rep)
        max_step, levels = env.max_step, env.levels
        z_s = env.window[0]
    finally:
        env.close()
    sec = time.perf_counter() - t0
    wtxt = "%d %d %d" % tuple(window)
    lv = "full" if levels is None else str(levels)
    row = {"timesteps": "", "slide": slide, "window": wtxt, "rep": rep,
           "success": int(out["success"]), "steps": out["steps"],
           "return": round(out["return"], 6), "tiles_viewed": out["tiles_stepped"],
           "run": meta["run"], "levels": lv, "key": f"{slide}|{lv}|{wtxt}", "label": label,
           "bfs_steps": bfs_steps, "split": "val",
           "mode": "det" if meta["temperature"] == 0 else "sto",
           "actions": " ".join(map(str, out["actions"])),
           "positions": ";".join("%d,%g,%g" % (p[0], p[1], p[2]) for p in out["positions"]),
           "tiles_stepped": out["tiles_stepped"], "tiles_observed": out["tiles_observed"],
           "partial": round(out["partial"], 6), "seconds": round(sec, 3),
           "policy_seconds": round(out["latency_mean"] * out["n_calls"], 3), "env_seconds": "",
           "max_step": max_step, "provider": meta["provider"], "model": meta["model"],
           "interface": meta["interface"], "prompt": meta["prompt"], "layout": meta["layout"],
           "temperature": meta["temperature"], "n_calls": out["n_calls"],
           "n_new_calls": out["n_new_calls"], "tokens_in": out["tokens_in"],
           "tokens_cached": out["tokens_cached"], "tokens_out": out["tokens_out"],
           "usd": "" if out["usd"] is None else round(out["usd"], 6),
           "n_illegal": out["n_illegal"], "n_illegal_jump": out["n_illegal_jump"],
           "n_refused": out["n_refused"], "error": out["error"],
           "n_plan_none": out["n_plan_none"], "n_plan_retry": out["n_plan_retry"],
           "n_plan_self": out.get("n_plan_self", 0),
           "n_plan_timeout": out.get("n_plan_timeout", 0),
           "latency_mean": round(out["latency_mean"], 3),
           "why": " | ".join(w.replace("|", "/").replace("\n", " ") for w in out["whys"])}
    pos = out["positions"]
    steps = []
    for i, a in enumerate(out["actions"]):
        p = pos[i + 1]
        steps.append({"z": int(p[0]), "x": float(p[1]), "y": float(p[2]), "action": int(a),
                      "reward": round(out["rewards"][i], 6),
                      "overlap": round(out["overlaps"][i], 6),
                      "k": int(pos[i][0]) - z_s, "on": bool(out["overlaps"][i] > 0),
                      "moved": tile_of(pos[i]) != tile_of(p) or tuple(pos[i]) != tuple(p)})
    traj = {"run": meta["run"], "split": "val", "mode": row["mode"], "slide": slide,
            "window": wtxt, "rep": rep, "label": label, "success": row["success"],
            "levels": lv, "start": list(map(float, pos[0])), "steps": steps,
            "queries": out["queries"], "error": out["error"]}
    return row, traj


_W = {}


def _init_worker(provider, cache_dir, shared, policy_args):
    client = VLMClient(provider, cache_dir=cache_dir, shared=shared)
    _W["client"] = client
    _W["policy"] = LLMPolicy(client, *policy_args)


def _work(cfg, paths, labels, job, meta, deadline):
    """子进程里跑一条 episode。-> (row, traj, 本进程会话计数) 或 字符串（停的原因）。"""
    if deadline and time.time() > deadline:
        return "timeout"
    s, lab, w, b, rep = job
    try:
        row, traj = run_one(cfg, paths, labels, _W["policy"], s, lab, w, b, rep, meta)
    except BudgetExceeded as e:
        return str(e)
    c = _W["client"]
    sess = dict(c.session)
    for k in c.session:
        c.session[k] = 0
    return row, traj, sess


def write_cost(clients_summary, path="results/vlm-cost.csv"):
    rows = {}
    if os.path.exists(path):
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                rows[r["provider"]] = r
    rows.update({r["provider"]: r for r in clients_summary})
    cols = ["provider", "model", "calls", "tokens_in", "tokens_cached", "tokens_out",
            "price_in", "price_out", "usd_est", "cap_usd", "updated"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for k in sorted(rows):
            w.writerow(rows[k])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--provider", choices=PROVIDERS, required=True)
    p.add_argument("--levels", choices=list(CONFIG), required=True)
    p.add_argument("--interface", choices=["step", "jump"], default="step")
    p.add_argument("--prompt", default="navigate-7",
                   choices=["navigate-7", "navigate-7-react", "navigate-1"])
    p.add_argument("--layout", choices=["separate", "montage"], default=None,
                   help="默认按 provider：deepseek = montage，其余 separate")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--subset", type=int, default=None, help="按类比例抽 N 个窗口（seed 0）")
    p.add_argument("--limit", type=int, default=None, help="只跑表里前 N 个窗口（sanity / pilot）")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--eval_windows", default="splits/c16-eval-windows.csv")
    p.add_argument("--out_dir", default="results/vlm")
    p.add_argument("--cache_dir", default="results/vlm-cache")
    p.add_argument("--tag", default="", help="加在 run 名后面（pilot 等）")
    p.add_argument("--retry_errors", action="store_true", help="重跑 CSV 里 error 非空的 episode")
    p.add_argument("--max_hours", type=float, default=None, help="超过就不再开新 episode")
    a = p.parse_args()

    with open(CONFIG[a.levels]) as f:
        cfg = yaml.safe_load(f)
    cfg["obs_mode"] = "pixel"
    cfg.pop("obs_context", None)
    cfg.pop("eval_windows", None)
    ds = dataset_for(cfg, "val")
    paths = {n: ds[i] for i, n in enumerate(ds.names)}
    rows = load_windows(a.eval_windows, ds.names, a.levels)
    n_all = len(rows)
    if a.subset:
        rows = stratified_subset(rows, a.subset, seed=0)
    if a.limit:
        rows = rows[: a.limit]

    client = VLMClient(a.provider, cache_dir=a.cache_dir)      # 主进程：只读累计，不发请求
    shared = (mp.Value("q", client.tot["in"]), mp.Value("q", client.tot["out"]))
    client.shared = shared
    layout = prompt_layout(a.prompt, a.layout or DEFAULT_LAYOUT[a.provider])
    safe_model = "".join(c if c.isalnum() or c in "._-" else "_" for c in client.model)
    run = (f"vlm-{a.provider}-{safe_model}-{a.interface}-{a.prompt}-{layout}-L{a.levels}"
           f"-t{a.temperature:g}" + (f"-{a.tag}" if a.tag else ""))
    meta = {"run": run, "provider": a.provider, "model": client.model,
            "interface": a.interface, "prompt": a.prompt, "layout": layout,
            "temperature": a.temperature}
    out_dir = os.path.join(a.out_dir, a.provider)
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, run + "-episodes.csv")
    traj_path = os.path.join(out_dir, run + "-traj.jsonl")

    done = {}
    fix_header(csv_path)
    if os.path.exists(csv_path):
        with open(csv_path, newline="") as f:
            for r in csv.DictReader(f):
                done[(r["slide"], r["window"], int(r["rep"]))] = r
    if a.retry_errors:
        keep = {k: r for k, r in done.items() if not r["error"]}
        if len(keep) != len(done):
            done = keep
            with open(csv_path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
                w.writeheader()
                w.writerows(done.values())
    jobs = [(s, lab, w, b, rep) for (s, lab, w, b) in rows for rep in range(a.repeat)
            if (s, "%d %d %d" % w, rep) not in done]
    print(f"[{run}] windows {len(rows)}/{n_all} × repeat {a.repeat}: "
          f"{len(done)} done, {len(jobs)} to run; protocol {client.protocol}; "
          f"spent so far ${client.usd() or 0:.2f} / cap {client.cap_usd}", flush=True)

    new_file = not os.path.exists(csv_path)
    fcsv = open(csv_path, "a", newline="")
    wcsv = csv.DictWriter(fcsv, fieldnames=COLUMNS, extrasaction="ignore")
    if new_file:
        wcsv.writeheader()
    ftraj = open(traj_path, "a")
    t0 = time.time()
    n_ok = n_succ = n_err = 0
    stop_reason = ""
    sess = {"calls": 0, "hits": 0, "in": 0, "cached": 0, "out": 0, "retries": 0}
    deadline = t0 + a.max_hours * 3600 if a.max_hours else None
    pargs = (a.interface, a.prompt, a.layout, a.temperature)

    with ProcessPoolExecutor(max_workers=a.workers, mp_context=mp.get_context("fork"),
                             initializer=_init_worker,
                             initargs=(a.provider, a.cache_dir, shared, pargs)) as ex:
        futs = [ex.submit(_work, cfg, paths, ds.labels, j, meta, deadline) for j in jobs]
        for fut in as_completed(futs):
            if fut.cancelled():
                continue
            res = fut.result()
            if isinstance(res, str):
                if not stop_reason:
                    stop_reason = res
                    for f in futs:
                        f.cancel()
                continue
            row, traj, ss = res
            for k in sess:
                sess[k] += ss[k]
            wcsv.writerow(row)
            fcsv.flush()
            ftraj.write(json.dumps(traj, ensure_ascii=False) + "\n")
            ftraj.flush()
            n_ok += 1
            n_succ += row["success"]
            n_err += bool(row["error"])
            if n_ok % 10 == 0 or n_ok == len(jobs):
                tin, tout = client.spent()
                print(f"[{run}] {n_ok}/{len(jobs)} success {n_succ / n_ok:.3f} err {n_err} "
                      f"calls {sess['calls']} (cache hits {sess['hits']}, retries "
                      f"{sess['retries']}) in {sess['in']} cached {sess['cached']} "
                      f"out {sess['out']} total in {tin} ${client.usd(tin, tout) or 0:.2f} "
                      f"{time.time() - t0:.0f}s", flush=True)
    fcsv.close()
    ftraj.close()

    tin, tout = client.spent()
    usd = client.usd(tin, tout)
    write_cost([{"provider": a.provider, "model": client.model,
                 "calls": client.tot["calls"] + sess["calls"],
                 "tokens_in": tin, "tokens_cached": client.tot["cached"] + sess["cached"],
                 "tokens_out": tout, "price_in": client.price_in,
                 "price_out": client.price_out,
                 "usd_est": "" if usd is None else round(usd, 4),
                 "cap_usd": client.cap_usd, "updated": time.strftime("%Y-%m-%d %H:%M:%S")}])
    client.close()
    total = len(done) + n_ok
    want = len(rows) * a.repeat
    print(f"[{run}] finished {total}/{want} episodes"
          + (f"; STOPPED: {stop_reason}" if stop_reason else "")
          + f"; this run success {n_succ}/{n_ok}; total spent ${usd or 0:.2f} "
            f"({tin} input tokens)", flush=True)
    print("wrote", csv_path)
    return 3 if stop_reason else 0


if __name__ == "__main__":
    sys.exit(main())
