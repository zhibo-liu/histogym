"""
从导出的 PPO 轨迹里自动选每档难度的典型 case（任务书 35-B 步骤 2）。

    python scripts/select_cases.py --traj_dir results/traj35 --levels 3 5 7 full \\
        --eval_windows splits/c16-eval-windows.csv --out results/traj35/cases.csv

输入 = `scripts/export_trajectories.sh` 的 `<traj_dir>/ppo-l<L>-{det,sto}.jsonl`
（eval_model.py --trajectories 的逐步 JSONL）。对每档 L，每类取 1 个窗口：

  best         成功且步数 = 该窗口 bfs 最短步数；优先 micro（然后 itc、macro）
  worst        失败且（最后 6 步只在 ≤ 2 个位置之间来回 = 死循环，或整条只踩 ≤ 4 块 tile = 贴边）
  interesting  成功且含 ≥ 2 次横移纠正（一次纠正 = ZOOM_OUT 之后、下一次 ZOOM_IN 之前有过横移）

并列取 bfs 步数最长的，再按 (slide, window) 字典序；三类不重复用同一个窗口。
选不出时逐级放宽，放宽到哪一级写进 `rule` 列（README 据此标明）：
  1. det 轨迹按上面的规则                         rule = strict
  2. interesting：成功且步数 ≥ 1.5 × bfs           rule = fallback:steps>=1.5bfs（任务书 §2 步骤 2 验收）
  3. 同样的规则换到 sto 的 8 条 / 窗口里找          rule = …@sto（视频按那一条的动作序列重放）
  4. best / interesting 仍没有（该档 PPO 没有任何成功）：取失败轨迹里「压着肿瘤走得最深」的
     一条（best）/ 踩 tile 数最多的一条（interesting）   rule = fallback:no-success-…
     ——这一级不在任务书里，是执行时的默认处理，报告 ## 待决策 有记录。

cases.csv 列：L, category, slide, window, label, source(det|sto), rep, success, steps, bfs_steps,
n_corr, tiles, k_max, rule, actions（空格分隔，供 render_episode.py --actions 重放）。
"""

import argparse
import csv
import json
import os

LATERAL, ZOOM_IN, ZOOM_OUT = (0, 1, 2, 3), 4, 5
LABEL_RANK = {"micro": 0, "itc": 1, "macro": 2}


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def positions(t):
    return [tuple(t["start"])] + [(s["z"], s["x"], s["y"]) for s in t["steps"]]


def tile(p):
    return (int(p[0]), int(p[1] // 1), int(p[2] // 1))


def n_corrections(t):
    """ZOOM_OUT（动了）之后、下一次 ZOOM_IN（动了）之前出现过横移（动了）的次数。"""
    n, armed, lateral = 0, False, False
    for s in t["steps"]:
        if not s.get("moved", True):
            continue
        a = s["action"]
        if a == ZOOM_OUT:
            armed, lateral = True, False
        elif a in LATERAL:
            lateral = lateral or armed
        elif a == ZOOM_IN:
            n += int(armed and lateral)
            armed = lateral = False
    return n


def stats(t):
    pos = positions(t)
    z0 = int(pos[0][0])
    tail = pos[-6:]
    return {"steps": len(t["steps"]), "tiles": len({tile(p) for p in pos}),
            "k_max": max(int(p[0]) for p in pos) - z0,
            "k_on": max([int(s["z"]) - z0 for s in t["steps"] if s.get("on")], default=-1),
            "loop": len(pos) >= 7 and len(set(tail)) <= 2,
            "n_corr": n_corrections(t)}


def bfs_table(path):
    out = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            lv = "full" if r["levels"] in ("", "null", "None") else r["levels"]
            out[(r["slide"], lv, "%s %s %s" % (r["z_s"], r["x0"], r["y0"]))] = int(r["bfs_steps"])
    return out


def pick(cands, used):
    """cands = [(traj, stats, bfs)]；并列取 bfs 最长，再按 slide / window / rep。"""
    cands = [c for c in cands if (c[0]["slide"], c[0]["window"]) not in used]
    if not cands:
        return None
    return sorted(cands, key=lambda c: (-c[2], c[0]["slide"], c[0]["window"], c[0]["rep"]))[0]


def select_level(L, det, sto, bfs, max_step):
    def enrich(trajs):
        return [(t, stats(t), bfs.get((t["slide"], L, t["window"]), 0)) for t in trajs]

    pools = (("det", enrich(det)), ("sto", enrich(sto)))
    used, out = set(), []

    def take(cat, cand, rule, source):
        t, st, b = cand
        used.add((t["slide"], t["window"]))
        out.append({"L": L, "category": cat, "slide": t["slide"], "window": t["window"],
                    "label": t["label"], "source": source, "rep": t["rep"],
                    "success": t["success"], "steps": st["steps"], "bfs_steps": b,
                    "n_corr": st["n_corr"], "tiles": st["tiles"], "k_max": st["k_max"],
                    "rule": rule,
                    "actions": " ".join(str(s["action"]) for s in t["steps"])})

    def first(cat, rules):
        """rules = [(名字, 过滤函数, 预排序 key 或 None)]；det 池先于 sto 池。"""
        for name, ok, pre in rules:
            for source, pool in pools:
                cands = [c for c in pool if ok(*c)]
                if pre is not None and cands:      # 先按 pre 取最优的一档，再走并列规则
                    best = min(pre(*c) for c in cands)
                    cands = [c for c in cands if pre(*c) == best]
                got = pick(cands, used)
                if got is not None:
                    take(cat, got, name + ("" if source == "det" else "@sto"), source)
                    return
        print(f"[select] L={L} {cat}: 选不出")

    first("best", [
        ("strict", lambda t, s, b: t["success"] and s["steps"] == b,
         lambda t, s, b: LABEL_RANK.get(t["label"], 3)),
        ("fallback:no-success-deepest-on-tumour", lambda t, s, b: not t["success"],
         lambda t, s, b: -s["k_on"])])
    first("worst", [
        ("strict", lambda t, s, b: not t["success"] and (
            s["loop"] or (s["steps"] >= max_step and s["tiles"] <= 4)), None)])
    first("interesting", [
        ("strict", lambda t, s, b: t["success"] and s["n_corr"] >= 2, None),
        ("fallback:steps>=1.5bfs", lambda t, s, b: t["success"] and b and s["steps"] >= 1.5 * b,
         None),
        ("fallback:no-success-most-tiles", lambda t, s, b: not t["success"],
         lambda t, s, b: -s["tiles"])])
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--traj_dir", default="results/traj35")
    p.add_argument("--levels", nargs="+", default=["3", "5", "7", "full"])
    p.add_argument("--tag", default="ppo", help="轨迹文件前缀：<tag>-l<L>-{det,sto}.jsonl")
    p.add_argument("--eval_windows", default="splits/c16-eval-windows.csv")
    p.add_argument("--out", default="results/traj35/cases.csv")
    args = p.parse_args()

    bfs = bfs_table(args.eval_windows)
    rows = []
    for L in args.levels:
        det = load_jsonl(os.path.join(args.traj_dir, f"{args.tag}-l{L}-det.jsonl"))
        sto_path = os.path.join(args.traj_dir, f"{args.tag}-l{L}-sto.jsonl")
        sto = load_jsonl(sto_path) if os.path.exists(sto_path) else []
        max_step = max(len(t["steps"]) for t in det)
        got = select_level(L, det, sto, bfs, max_step)
        rows += got
        n_s = sum(t["success"] for t in det)
        print(f"[select] L={L}: det {n_s}/{len(det)} 成功，sto {sum(t['success'] for t in sto)}"
              f"/{len(sto)}；" + "；".join(
                  f"{r['category']} = {r['slide']} {r['window']} ({r['label']}, {r['steps']} 步, "
                  f"bfs {r['bfs_steps']}, {r['rule']})" for r in got))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", args.out, len(rows))


if __name__ == "__main__":
    main()
