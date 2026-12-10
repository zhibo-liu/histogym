"""任务书 45 步骤 0：盘点全部可回放的 PPO run（c16 × virchow2 × feature 观测，L2–9），写 inventory.csv。

    python scripts/inventory_ppo_runs.py --out records/<date>-learned-strategies/inventory.csv

family 按 run 名归类（任务书 45 §1 的表）；整片（lfull）不回放。同一 (family, L, seed) 有多个 run 时取
时间戳最新且有 *_final.zip 与 eval-final.csv 的那个。env 覆盖（zoom_children / obs_cls / cls_root）
从该 run 自己的 config.yaml 读（回放直接用这份 config.yaml，不手写覆盖）。
`sto_eval_mean` = 该 run 的 eval-final.csv 里 mode = sto 的成功率均值；`sto_replay_mean` 由
export_trajectories45.sh 之后的 `--fill_replay` 写回。
"""
import argparse
import csv
import glob
import os
import re

import yaml

# (family, 正则：名字去掉时间戳前缀后匹配；组 1 = L，组 2 = seed)
PATTERNS = [
    ("ppo", r"main-ppo-virchow2-l(\d)-s(\d)"),
    ("ppo", r"abl-F-l(\d)-s(\d)"),
    ("ppo", r"gap-C-l(\d)-s(\d)"),
    ("ppo-tuned", r"tuned-A-l(\d)-s(\d)"),
    ("ppo-tuned", r"paper-B2-lr1e-4-n2048-e0-s(\d)"),     # L7 的 tuned（37-B2），无 L 组
    ("ppo-ent", r"gap-D-ent-l(\d)-s(\d)"),
    ("ppo-ent", r"gap2-A-ent-l(\d)-s(\d)"),
    ("ppo-tuned-z4", r"close-C-z4-l(\d)-s(\d)"),
    ("ppo-tuned-cls", r"cls-A-l(\d)-s(\d)"),
    ("ppo-tuned-z4-cls", r"z4cls-A-l(\d)-s(\d)"),
]
COLS = ["family", "L", "seed", "run", "run_dir", "checkpoint", "config", "env_overrides", "n_windows",
        "sto_eval_mean", "sto_replay_mean", "note"]


def classify(name):
    for fam, pat in PATTERNS:
        m = re.fullmatch(pat, name)
        if m:
            g = m.groups()
            if len(g) == 1:
                return fam, 7, int(g[0])
            return fam, int(g[0]), int(g[1])
    return None


def sto_mean(path):
    ok = n = 0
    wins = set()
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r.get("mode") == "sto":
                ok += float(r["success"])
                n += 1
                wins.add((r["slide"], r["window"]))
    return (ok / n if n else float("nan")), len(wins)


def fill_replay(path, traj="results/traj45"):
    """回放（export_trajectories45.sh）之后：把 sto 回放成功率写进 sto_replay_mean，差 > 0.01 标 MISMATCH。"""
    rows = list(csv.DictReader(open(path)))
    for r in rows:
        f = f"{traj}/{r['family']}/{r['run']}-sto.csv"
        if not os.path.exists(f):
            r["note"] = "NA no replay"
            continue
        s = [float(x["success"]) for x in csv.DictReader(open(f))]
        m = sum(s) / len(s)
        r["sto_replay_mean"] = f"{m:.4f}"
        r["note"] = "MISMATCH" if abs(m - float(r["sto_eval_mean"])) > 0.01 else ""
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    print("MISMATCH:", sum(r["note"] == "MISMATCH" for r in rows), "NA:", sum(r["note"].startswith("NA") for r in rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fill_replay", default=None, help="已有 inventory.csv 的路径：写回 sto_replay_mean 并退出")
    ap.add_argument("--out", default=None)
    ap.add_argument("--runs_glob", default="runs/20*-*")
    a = ap.parse_args()
    if a.fill_replay:
        return fill_replay(a.fill_replay)
    best = {}
    for d in sorted(glob.glob(a.runs_glob)):
        if not os.path.isdir(d):
            continue
        name = re.sub(r"^\d{4}-\d{2}-\d{2}-\d{4}-", "", os.path.basename(d))
        c = classify(name)
        if c is None:
            continue
        z = sorted(glob.glob(f"{d}/checkpoint/*_final.zip"))
        if not z or not os.path.exists(f"{d}/eval-final.csv") or not os.path.exists(f"{d}/config.yaml"):
            continue
        cfg = yaml.safe_load(open(f"{d}/config.yaml"))
        if cfg.get("obs_mode") != "feature" or int(cfg.get("levels") or 0) != c[1] or cfg.get("encoder") != "virchow2":
            continue
        best[c] = (d, z[-1], cfg, name)       # 排序后最新的覆盖旧的
    rows = []
    for (fam, L, seed), (d, z, cfg, name) in sorted(best.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2])):
        ov = {k: cfg[k] for k in ("zoom_children", "obs_cls", "cls_root") if k in cfg}
        m, nw = sto_mean(f"{d}/eval-final.csv")
        rows.append({"family": fam, "L": L, "seed": seed, "run": name, "run_dir": d, "checkpoint": z,
                     "config": f"{d}/config.yaml", "env_overrides": ";".join(f"{k}={v}" for k, v in ov.items()),
                     "n_windows": nw, "sto_eval_mean": f"{m:.4f}", "sto_replay_mean": "", "note": ""})
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    from collections import Counter
    cnt = Counter((r["family"], r["L"]) for r in rows)
    for k in sorted(cnt):
        print(k, cnt[k])
    print("total", len(rows))


if __name__ == "__main__":
    main()
