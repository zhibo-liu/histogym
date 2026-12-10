"""任务书 45-B：从 results/traj45 的全部 PPO 轨迹里按六类规则挑「稳定的好例子」。

    python scripts/select_strategies.py --inventory records/<date>-learned-strategies/inventory.csv \\
        --traj results/traj45 --out_dir records/<date>-learned-strategies

写：
  results/traj45/episodes.csv.gz   每局一行（family, L, seed, run, slide, window, label, mode, rep, success,
                                  steps, bfs_steps, bfs_lateral, n_lateral, n_zoom_out, tiles_viewed,
                                  lateral_at_target, lateral_upper, cd_success, window_succ_8, window_seeds_ok,
                                  zoomout_after_target, cat_A … cat_F, stable, actions）
  <out_dir>/category-share.csv    family × L × 类别的占比
  <out_dir>/candidates.csv        每类前 30 个候选（去重后），selected = 进入前 5
六类（均要求 success = 1；阈值不改）：
  A 高效  bfs_lateral ≥ 2 且 steps ≤ bfs_steps + 2
  B 退一步再看  n_zoom_out ≥ 1 且最后一次缩小之后还有放大
  C 扑空后在目标层附近找到  lateral_at_target ≥ 1 且首次到达目标层后没有再缩小
  D 小病灶  label ∈ {micro, itc}
  E 胜过分类器  cd_success = 0
  F 由粗到细  lateral_upper ≥ 2 且 steps ≤ 2 × bfs_steps
只留稳定：window_succ_8 ≥ 6 且 window_seeds_ok ≥ 2（family × L 只有一个 seed 的例外）。
"""
import argparse
import csv
import json
import os
from collections import defaultdict

import pandas as pd

CATS = {"A": "高效", "B": "退一步再看", "C": "扑空后在目标层附近找到", "D": "小病灶", "E": "胜过分类器",
        "F": "由粗到细"}
LAT = (0, 1, 2, 3)


def kinds(quad):
    return (range(4, 8), 8) if quad else ((4,), 5)


def features(rec, L, quad, bfs_lateral, bfs_steps):
    zin, zout = kinds(quad)
    acts = [s["action"] for s in rec["steps"]]
    zs = int(str(rec["window"]).split()[0])
    zt = zs + L - 1
    z_prev = [int(rec["start"][0])] + [s["z"] for s in rec["steps"][:-1]]
    n_lat = sum(a in LAT for a in acts)
    outs = [i for i, a in enumerate(acts) if a == zout]
    ins = [i for i, a in enumerate(acts) if a in zin]
    f = {"steps": len(acts), "n_lateral": n_lat, "n_zoom_out": len(outs),
         "bfs_steps": bfs_steps, "bfs_lateral": bfs_lateral}
    f["zoomed_in_after_out"] = int(bool(outs) and any(i > outs[-1] for i in ins))
    zl = [s["z"] for s in rec["steps"]]
    first = next((i for i, z in enumerate(zl) if z == zt), None)
    # 最后一次到达目标层 = 最后一个「上一步不在目标层、这一步在」的位置
    arrivals = [i for i, z in enumerate(zl) if z == zt and z_prev[i] != zt]
    last = arrivals[-1] if arrivals else None
    f["lateral_at_target"] = sum(a in LAT for a in acts[last + 1:]) if last is not None else 0
    f["zoomout_after_target"] = int(first is not None and any(a == zout for a in acts[first + 1:]))
    f["lateral_upper"] = sum(1 for i, a in enumerate(acts) if a in LAT and (z_prev[i] - zs) < (L - 1) / 2)
    f["actions"] = " ".join(map(str, acts))
    return f


def load_ref(traj):
    """bfs 最短路径的横移数 / 步数、classifier-descent 的成功：(L, slide, window) -> ..."""
    bfs, cd = {}, {}
    for pol, store in (("bfs", bfs), ("classifier-descent", cd)):
        for L in range(2, 10):
            p = f"{traj}/ref/{pol}-l{L}.jsonl"
            if not os.path.exists(p):
                continue
            for line in open(p):
                r = json.loads(line)
                acts = [s["action"] for s in r["steps"]]
                store[(L, r["slide"], r["window"])] = (int(r["success"]), len(acts),
                                                       sum(a in LAT for a in acts))
    return bfs, cd


def build_episodes(inv, traj):
    bfs, cd = load_ref(traj)
    rows = []
    for r in csv.DictReader(open(inv)):
        fam, L, seed, run = r["family"], int(r["L"]), int(r["seed"]), r["run"]
        quad = "zoom_children=4" in r["env_overrides"]
        for mode in ("sto", "det"):
            jp = f"{traj}/{fam}/{run}-{mode}.jsonl"
            cp = f"{traj}/{fam}/{run}-{mode}.csv"
            if not (os.path.exists(jp) and os.path.exists(cp)):
                continue
            tv = {(c["slide"], c["window"], int(c["rep"])): (int(c["tiles_viewed"]), int(c["bfs_steps"]))
                  for c in csv.DictReader(open(cp))}
            for line in open(jp):
                rec = json.loads(line)
                k = (L, rec["slide"], rec["window"])
                if k not in bfs:
                    continue
                _, bsteps, blat = bfs[k]
                f = features(rec, L, quad, blat, bsteps)
                t = tv.get((rec["slide"], rec["window"], int(rec["rep"])), (None, None))
                f.update({"family": fam, "L": L, "seed": seed, "run": run, "slide": rec["slide"],
                          "window": rec["window"], "label": rec["label"], "mode": mode, "rep": rec["rep"],
                          "success": int(rec["success"]), "tiles_viewed": t[0],
                          "cd_success": cd[k][0] if k in cd else None, "quad": int(quad)})
                rows.append(f)
    df = pd.DataFrame(rows)
    sto = df[df["mode"] == "sto"]
    ws = sto.groupby(["family", "L", "seed", "run", "slide", "window"])["success"].sum().rename("window_succ_8").reset_index()
    df = df.merge(ws, on=["family", "L", "seed", "run", "slide", "window"], how="left")
    ws["ok"] = (ws["window_succ_8"] >= 6).astype(int)
    nseeds = ws.groupby(["family", "L"])["seed"].nunique().rename("n_seeds").reset_index()
    wk = ws.groupby(["family", "L", "slide", "window"])["ok"].sum().rename("window_seeds_ok").reset_index()
    wm = ws.groupby(["family", "L", "slide", "window"])["window_succ_8"].mean().div(8).rename("window_stab").reset_index()
    df = df.merge(wk, on=["family", "L", "slide", "window"], how="left").merge(wm, on=["family", "L", "slide", "window"], how="left")
    df = df.merge(nseeds, on=["family", "L"], how="left")
    s = df["success"] == 1
    df["cat_A"] = (s & (df.bfs_lateral >= 2) & (df.steps <= df.bfs_steps + 2)).astype(int)
    df["cat_B"] = (s & (df.n_zoom_out >= 1) & (df.zoomed_in_after_out == 1)).astype(int)
    df["cat_C"] = (s & (df.lateral_at_target >= 1) & (df.zoomout_after_target == 0)).astype(int)
    df["cat_D"] = (s & df.label.isin(["micro", "itc"])).astype(int)
    df["cat_E"] = (s & (df.cd_success == 0)).astype(int)
    df["cat_F"] = (s & (df.lateral_upper >= 2) & (df.steps <= 2 * df.bfs_steps)).astype(int)
    need = df["n_seeds"].map(lambda n: 2 if n >= 2 else 1)
    df["stable"] = ((df.window_succ_8 >= 6) & (df.window_seeds_ok >= need)).astype(int)
    return df


def share_table(df):
    sto = df[df["mode"] == "sto"]
    out = []
    for (fam, L), g in sto.groupby(["family", "L"]):
        succ = g[g.success == 1]
        stable_w = g[g.stable == 1][["slide", "window"]].drop_duplicates()
        for c in CATS:
            col = f"cat_{c}"
            gs = succ[succ[col] == 1]
            st = g[(g.stable == 1) & (g[col] == 1)][["slide", "window"]].drop_duplicates()
            out.append({"family": fam, "L": L, "category": c, "name": CATS[c], "n_success_episodes": len(succ),
                        "n_category_episodes": len(gs),
                        "share": round(len(gs) / len(succ), 4) if len(succ) else float("nan"),
                        "n_windows": g[["slide", "window"]].drop_duplicates().shape[0],
                        "n_stable_windows": len(stable_w), "n_stable_windows_in_category": len(st),
                        "n_runs": g["run"].nunique()})
    return pd.DataFrame(out)


def candidates(df, per_cat=30, n_pick=5, exclude_fams=()):
    """每类：稳定 (run, window) → det 满足则取 det，否则 sto 里满足的步数最少；score = bfs/steps × 稳定性；
    同一张片只留最高分；前 n_pick 尽量覆盖不同 L。"""
    out = []
    stab = df[df.stable == 1]
    for c in CATS:
        col = f"cat_{c}"
        q = stab[stab[col] == 1]
        q = q[~q.family.isin(exclude_fams)]
        if q.empty:
            continue
        q = q.assign(_det=(q["mode"] == "det").astype(int)).sort_values(
            ["family", "run", "slide", "window", "_det", "steps"], ascending=[True, True, True, True, False, True])
        q = q.drop_duplicates(["family", "run", "slide", "window"], keep="first").copy()
        q["score"] = q.bfs_steps / q.steps * q.window_stab
        # 并列（效率 × 稳定性都 = 1 的很多，多是 1–3 步的平凡窗口）时：bfs 最短步数多的优先（信息量大）
        q = q.sort_values(["score", "bfs_steps", "window_stab", "steps"], ascending=[False, False, False, True])
        q = q.drop_duplicates("slide", keep="first")
        top = q.head(per_cat).copy()
        picked, seenL = [], set()
        for i, r in top.iterrows():
            if len(picked) >= n_pick:
                break
            if r.L not in seenL:
                picked.append(i)
                seenL.add(r.L)
        for i in top.index:
            if len(picked) >= n_pick:
                break
            if i not in picked:
                picked.append(i)
        top["selected"] = top.index.isin(picked).astype(int)
        top["category"] = c
        top["rank"] = range(1, len(top) + 1)
        out.append(top)
    return pd.concat(out) if out else pd.DataFrame()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inventory", required=True)
    ap.add_argument("--traj", default="results/traj45")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--exclude_render_fams", default="", help="逗号分隔；这些 family 不进候选（渲染不支持时用）")
    a = ap.parse_args()
    df = build_episodes(a.inventory, a.traj)
    df.to_csv(f"{a.traj}/episodes.csv.gz", index=False)
    share_table(df).to_csv(f"{a.out_dir}/category-share.csv", index=False)
    cand = candidates(df, exclude_fams=tuple(x for x in a.exclude_render_fams.split(",") if x))
    cols = ["category", "rank", "selected", "score", "family", "L", "seed", "run", "slide", "window", "label",
            "mode", "rep", "steps", "bfs_steps", "bfs_lateral", "n_lateral", "n_zoom_out", "tiles_viewed",
            "lateral_at_target", "lateral_upper", "cd_success", "window_succ_8", "window_seeds_ok", "actions"]
    cand[cols].to_csv(f"{a.out_dir}/candidates.csv", index=False)
    print(df.shape, "stable episodes", int(df.stable.sum()))
    print(cand.groupby("category").size().to_dict())


if __name__ == "__main__":
    main()
