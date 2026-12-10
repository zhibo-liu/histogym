"""人类 vs agent 同表（任务书 33-C，06 §15.3 F4）。不跑任何模型，只读已有的逐 episode CSV。

集合 S = c16 val 阳性切片 ∩ PathoGaze 有阅片的切片。对 S 里每张切片先在切片内聚合（一张切片
多个窗口 / 多个 rep / 多个 seed 取均值），再在 S 上等权平均（按类同理）。L 取 full 与 5。

行：人类（宽 / 严口径）、bfs、PPO × E*（sto）、dagger-bfs（sto，训练末一轮）、abmil@5、
surprise-scan、classifier-descent（附加）、VLM 最佳一家（`--vlm` 给了才有，否则 `—（31 待补）`）。
列：成功 / reached 率、steps（全部 episode 均值）、成功 episode 的 steps、tiles_observed；按类。

口径差异（报告里注明）：人类没有 max_step、没有窗口、起点是整张缩略图——与 start=whole 的
L=full 最接近，主对照看 full；人类「成功」= reached（视口在 ≥ 5× / 20× 下与病灶 overlap ≥ τ），
不是 agent 的「站在 z_target 一块 tile 上 overlap ≥ τ」；人类 steps = 中心 tile 变化次数。
人类的 tiles_observed 给两列：整次阅片 / 到达即停（`tiles_budget`，没到达 = 整次阅片），
后者与 agent「成功即终止」的 tiles_observed 同口径。

31 跑完补 VLM 行：加 `--vlm "<逐 episode CSV glob>" --vlm_name <家>` 重跑即可（CSV 需含
slide, success, steps, tiles_observed[, levels]；多家时给多次 --vlm，取 full 成功率最高的一家）。

    python scripts/human_vs_agent_table.py --md records/<d>/human-vs-agent.md
"""
import argparse
import glob
import os
import re
import sys

import numpy as np
import pandas as pd

POL = "records/2026-09-30-references/policies"
SCALE_POL = "records/2026-09-29-scale/policies"
DEFAULTS = {
    "bfs": {"full": f"{SCALE_POL}/bfs-c16val-Lnull.csv", "5": f"{SCALE_POL}/bfs-c16val-L5.csv"},
    "abmil@5": {"full": f"{POL}/abmil-virchow2-c16val-Lnull-k5.csv",
                "5": f"{POL}/abmil-virchow2-c16val-L5-k5.csv"},
    "surprise-scan": {"full": f"{POL}/surprise-scan-virchow2-c16val-Lnull.csv",
                      "5": f"{POL}/surprise-scan-virchow2-c16val-L5.csv"},
    "classifier-descent": {"full": f"{POL}/classifier-descent-virchow2-c16val-Lnull.csv",
                           "5": f"{POL}/classifier-descent-virchow2-c16val-L5.csv"},
}
CLASSES = ["macro", "micro", "itc"]


def tiles_col(df):
    if "tiles_observed" in df and df["tiles_observed"].notna().any():
        return df["tiles_observed"], "tiles_observed"
    return df["tiles_viewed"], "tiles_viewed"


def per_slide(df, method, L, src):
    t, tc = tiles_col(df)
    d = pd.DataFrame({"slide": df["slide"], "success": df["success"].astype(float),
                      "steps": df["steps"].astype(float), "tiles": t.astype(float)})
    d["steps_succ"] = np.where(d["success"] > 0, d["steps"], np.nan)
    g = d.groupby("slide").agg(success=("success", "mean"), steps=("steps", "mean"),
                               steps_succ=("steps_succ", "mean"), tiles=("tiles", "mean"),
                               n_ep=("success", "size")).reset_index()
    g["method"], g["L"], g["source"], g["tiles_col"] = method, L, src, tc
    return g


def load_ppo(pattern, L, mode):
    files = sorted(glob.glob(pattern))
    frames = []
    for f in files:
        x = pd.read_csv(f)
        frames.append(x[x["mode"] == mode])
    if not frames:
        return None, 0
    return pd.concat(frames, ignore_index=True), len(files)


def load_il(pattern, mode):
    frames = []
    dirs = sorted(glob.glob(pattern))
    for d in dirs:
        f = os.path.join(d, "log", f"eval_{mode}_episodes.csv")
        if not os.path.exists(f) or not os.path.exists(os.path.join(d, ".done")):
            continue
        x = pd.read_csv(f)
        if "timesteps" in x:
            x = x[x["timesteps"] == x["timesteps"].max()]
        frames.append(x)
    if not frames:
        return None, 0
    return pd.concat(frames, ignore_index=True), len(frames)


def human_per_slide(ep, name):
    rows = []
    r = f"reached_{name}"
    for slide, g in ep.groupby("slide"):
        rows.append({"slide": slide, "success": g[r].mean(), "steps": g["steps"].mean(),
                     "steps_succ": g[f"steps_to_reach_{name}"].mean(),
                     "tiles": g[f"tiles_budget_{name}"].mean(),
                     "tiles_whole": g["tiles_observed"].mean(), "n_ep": len(g)})
    out = pd.DataFrame(rows)
    out["method"] = f"human ({'≥5×' if name == 'loose' else '20×'})"
    out["L"], out["source"], out["tiles_col"] = "human", "pathogaze", "tiles_budget"
    return out


def aggregate(ps, cls_of, S):
    rows = []
    ps = ps[ps["slide"].isin(S)].copy()
    ps["class"] = ps["slide"].map(cls_of)
    for (m, L), g in ps.groupby(["method", "L"], sort=False):
        for c, gg in [("all", g)] + [(c, g[g["class"] == c]) for c in CLASSES]:
            if gg.empty:
                continue
            rows.append({"method": m, "L": L, "class": c, "n_slides": gg["slide"].nunique(),
                         "success": gg["success"].mean(), "steps": gg["steps"].mean(),
                         "steps_success": gg["steps_succ"].mean(),
                         "tiles_observed": gg["tiles"].mean(),
                         "tiles_observed_whole": gg["tiles_whole"].mean()
                         if "tiles_whole" in gg else np.nan,
                         "n_episodes": int(gg["n_ep"].sum()), "source": g["source"].iloc[0],
                         "tiles_col": g["tiles_col"].iloc[0]})
    return pd.DataFrame(rows)


def fmt(x, d=2):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def markdown(tab, S_n, vlm_missing):
    order = ["human (≥5×)", "human (20×)", "bfs", "ppo-virchow2", "dagger-bfs-virchow2",
             "abmil@5", "surprise-scan", "classifier-descent"]
    lines = [f"S = {S_n} 张（c16 val 阳性 ∩ PathoGaze）。成功 = agent 成功率 / 人类 reached 率；"
             "steps = 全部 episode 均值（人类 = 中心 tile 变化次数）；steps|成功 = 成功 episode 的步数"
             "（人类 = 到达前的段数）；tiles = tiles_observed 均值（人类 = 到达即停的预算，括号里是整次阅片）。",
             "", "| 方法 | L | 成功 | macro | micro | itc | steps | steps\\|成功 | tiles_observed |",
             "|---|---|---|---|---|---|---|---|---|"]

    def row(m, L):
        a = tab[(tab["method"] == m) & (tab["L"] == L)]
        if a.empty:
            return None
        g = a.set_index("class")
        al = g.loc["all"]
        tiles = fmt(al["tiles_observed"], 1)
        if not np.isnan(al.get("tiles_observed_whole", np.nan)):
            tiles += f"（{al['tiles_observed_whole']:.0f}）"
        cl = [fmt(g.loc[c, "success"]) if c in g.index else "—" for c in CLASSES]
        return f"| {m} | {L} | {fmt(al['success'])} | " + " | ".join(cl) + \
            f" | {fmt(al['steps'], 1)} | {fmt(al['steps_success'], 1)} | {tiles} |"

    for m in order:
        for L in (["human"] if m.startswith("human") else ["full", "5"]):
            r = row(m, L)
            if r:
                lines.append(r)
    vl = tab[tab["method"].str.startswith("vlm")]
    if len(vl):
        for m in vl["method"].unique():
            for L in ("full", "5"):
                r = row(m, L)
                if r:
                    lines.append(r)
    else:
        lines.append("| VLM 最佳一家 | full / 5 | —（31 待补） | — | — | — | — | — | — |")
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--human", default="results/human/human-episodes.csv")
    p.add_argument("--ppo", default="runs/*-main-ppo-virchow2-l{L}-s*/eval-final.csv",
                   help="{L} 换成 5 / full")
    p.add_argument("--ppo_mode", default="sto")
    p.add_argument("--il", default="runs/20*-dagger-bfs-virchow2-l{L}-s*")
    p.add_argument("--vlm", action="append", default=[],
                   help="VLM 逐 episode CSV glob，{L} 换成 5 / full（31 跑完再给）")
    p.add_argument("--vlm_name", action="append", default=[])
    p.add_argument("--split_csv", default="splits/c16.csv")
    p.add_argument("--out", default="results/human/human-vs-agent.csv")
    p.add_argument("--per_slide_out", default="results/human/human-vs-agent-per-slide.csv")
    p.add_argument("--md", default=None)
    a = p.parse_args()

    c16 = pd.read_csv(a.split_csv)
    ep = pd.read_csv(a.human)
    val_pos = set(c16[c16["split"] == "val"]["slide"])
    S = sorted(val_pos & set(ep["slide"]))
    cls_of = dict(zip(c16["slide"], c16["class"]))
    epS = ep[ep["slide"].isin(S)]
    frames = [human_per_slide(epS, "loose"), human_per_slide(epS, "strict")]
    notes = []
    for L in ("full", "5"):
        for m, paths in DEFAULTS.items():
            f = paths[L]
            if os.path.exists(f):
                frames.append(per_slide(pd.read_csv(f), m, L, f))
            else:
                notes.append(f"缺 {f}")
        df, n = load_ppo(a.ppo.replace("{L}", L), L, a.ppo_mode)
        if df is not None:
            frames.append(per_slide(df, "ppo-virchow2", L, f"{n} seeds × {a.ppo_mode}"))
        df, n = load_il(a.il.replace("{L}", L), "sto")
        if df is not None:
            frames.append(per_slide(df, "dagger-bfs-virchow2", L, f"{n} seeds × sto"))
        for i, pat in enumerate(a.vlm):
            name = a.vlm_name[i] if i < len(a.vlm_name) else f"vlm{i}"
            fs = sorted(glob.glob(pat.replace("{L}", L)))
            if fs:
                df = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
                frames.append(per_slide(df, f"vlm-{name}", L, pat))
    ps = pd.concat(frames, ignore_index=True)
    tab = aggregate(ps, cls_of, set(S))
    # VLM 只留 full 成功率最高的一家
    vl = tab[tab["method"].str.startswith("vlm") & (tab["L"] == "full") & (tab["class"] == "all")]
    if len(vl):
        # 并列时看 L=5（v0.3.7，任务书 31-C：两家 full 同为 9 / 46）
        l5 = tab[tab["method"].str.startswith("vlm") & (tab["L"] == "5") & (tab["class"] == "all")]
        vl = vl.assign(s5=vl["method"].map(dict(zip(l5["method"], l5["success"]))).fillna(0))
        best = vl.sort_values(["success", "s5"], ascending=False, kind="stable")["method"].iloc[0]
        tab = tab[~tab["method"].str.startswith("vlm") | (tab["method"] == best)]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    tab.to_csv(a.out, index=False, float_format="%.4f")
    ps.to_csv(a.per_slide_out, index=False, float_format="%.4f")
    md = markdown(tab, len(S), not len(vl))
    if notes:
        md += "\n" + "\n".join(f"- {n}" for n in notes) + "\n"
    print(md)
    if a.md:
        os.makedirs(os.path.dirname(os.path.abspath(a.md)), exist_ok=True)
        with open(a.md, "w") as f:
            f.write(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
