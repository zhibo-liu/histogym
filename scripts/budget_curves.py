"""任务书 42-D：整片（L = full，c16 val 47 张）各方法逐 episode 的「第几块 tile 时成功」。

    python scripts/export_four_readers.py budget      # 调 budget_curves.run(out)

`tiles_at_success` = 成功那一刻的累计 tiles_observed（脚踩 ∪ afterstate / 打过分的 tile，去重）。
所有方法的 episode 在成功时即终止（`terminate_on` success），所以它等于 csv 里记录的 episode 末
`tiles_observed`；失败留空。42-B 对三张切片 × 7 个方法逐步展开，first_seen 个数与记录逐条相等
（见报告 §4），说明这个口径可以直接用记录。记录里没有 tiles_observed 的记 NA。
医生：`tiles_at_success` = `tiles_to_reach_loose`，另列 `tiles_to_reach_strict`；`success` = reached_loose。
输出 `budget-curves.csv`：method, seed, window, slide, label, rep, success, tiles_at_success,
tiles_total（+ mode, tiles_to_reach_strict, experience）。
"""
import glob
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import benchmark as B  # noqa: E402

REFDIR = "records/2026-09-30-references/policies"
GAPDIR = "records/2026-10-14-paper-gaps/policies"
VLM = {"vlm-deepseek": "results/vlm/deepseek/vlm-deepseek-deepseek-flash-step-navigate-7-montage-Lfull-t0-episodes.csv",
       "vlm-qwen": "results/vlm/qwen/vlm-qwen-qwen3.7-plus-step-navigate-7-separate-Lfull-t0-episodes.csv"}
REFS = {"surprise-scan": f"{REFDIR}/surprise-scan-virchow2-c16val-Lnull.csv",
        "classifier-descent": f"{REFDIR}/classifier-descent-virchow2-c16val-Lnull.csv",
        "exhaustive": f"{REFDIR}/exhaustive-virchow2-c16val-Lnull.csv",
        "abmil-top5": f"{REFDIR}/abmil-virchow2-c16val-Lnull-k5.csv",
        "beam-b2": f"{GAPDIR}/classifier-beam-virchow2-c16val-Lnull-b2.csv",
        "beam-b8": f"{GAPDIR}/classifier-beam-virchow2-c16val-Lnull-b8.csv",
        "coarse-descent-k2": f"{GAPDIR}/exhaustive-level-virchow2-c16val-Lnull-k2.csv"}
RL = {"ppo-tuned": "tuned-A-lfull-s{s}", "ppo-tuned-1M": "close-A-lfull-1m-s{s}",
      "ppo-tuned-z4": "close-C-z4-lfull-s{s}"}
COLS = ["method", "seed", "window", "slide", "label", "rep", "success", "tiles_at_success",
        "tiles_total", "mode", "tiles_to_reach_strict", "experience"]


def _labels():
    d = pd.read_csv("results/traj35/bfs-lfull.csv")
    return dict(zip(d.slide, d.label))


def _rows(method, df, seed, labels, mode=None):
    df = df.copy()
    n = len(df)
    ok = df["success"].astype(int).values
    if "tiles_observed" in df and df["tiles_observed"].notna().all():
        tot = df["tiles_observed"].astype(float).values
    else:
        tot = np.full(n, np.nan)
    out = pd.DataFrame({
        "method": method, "seed": seed, "window": df["window"].values, "slide": df["slide"].values,
        "label": [df["label"].iloc[i] if "label" in df else labels.get(s, "")
                  for i, s in enumerate(df["slide"])],
        "rep": df["rep"].values if "rep" in df else 0, "success": ok,
        "tiles_at_success": np.where(ok == 1, tot, np.nan), "tiles_total": tot,
        "mode": df["mode"].values if mode is None and "mode" in df else (mode or ""),
        "tiles_to_reach_strict": np.nan, "experience": ""})
    return out


def run_dir_csv(name):
    ds = [d for d in sorted(glob.glob(os.path.join("runs", f"*-{name}")))
          if os.path.exists(os.path.join(d, "eval-final.csv"))]
    return None if not ds else pd.read_csv(os.path.join(ds[-1], "eval-final.csv"))


def run(out):
    labels = _labels()
    parts, missing = [], []
    grid = B.load_grid("configs/benchmark-main.yaml")
    names = [r["name"] for r in B.expand(grid) if r["algo"] == "ppo" and r["encoder"] == "virchow2"
             and str(B.lname(r["levels"])) == "full"]
    for n in names:
        d = run_dir_csv(n)
        s = int(re.search(r"-s(\d+)$", n).group(1))
        if d is None:
            missing.append(n)
            continue
        parts.append(_rows("ppo-defaults", d[d["mode"].isin(["det", "sto"])], s, labels))
    for m, pat in RL.items():
        for s in (0, 1, 2):
            d = run_dir_csv(pat.format(s=s))
            if d is None:
                missing.append(pat.format(s=s))
                continue
            parts.append(_rows(m, d[d["mode"].isin(["det", "sto"])], s, labels))
    # DAgger：训练末最后一轮评估
    for s in (0, 1, 2):
        for f in sorted(glob.glob(f"runs/*-dagger-bfs-virchow2-lfull-s{s}/log/eval_*_episodes.csv")):
            x = pd.read_csv(f)
            x = x[x["timesteps"] == x["timesteps"].max()]
            parts.append(_rows("dagger", x, s, labels, mode="det" if "_det_" in f else "sto"))
    for m, p in VLM.items():
        d = pd.read_csv(p)
        parts.append(_rows(m, d[d["mode"] == "det"], "", labels))
    for m, p in REFS.items():
        d = pd.read_csv(p)
        parts.append(_rows(m, d, "", labels, mode="ref"))
    # 医生
    h = pd.read_csv("records/2026-10-03-human-reference/human-episodes.csv")
    h = h[(h.split == "val") & (h.in_c16 == True)]  # noqa: E712
    hp = pd.DataFrame({
        "method": "human", "seed": h.reader.values, "window": "", "slide": h.slide.values,
        "label": h["class"].values, "rep": h.session.values, "success": h.reached_loose.astype(int).values,
        "tiles_at_success": h.tiles_to_reach_loose.values, "tiles_total": h.tiles_observed.values,
        "mode": "", "tiles_to_reach_strict": h.tiles_to_reach_strict.values,
        "experience": h.experience.values})
    parts.append(hp)
    df = pd.concat(parts, ignore_index=True)[COLS]
    na = df[df.tiles_total.isna()].groupby("method").size()
    df["tiles_total"] = df["tiles_total"].astype("Float64")
    df.to_csv(os.path.join(out, "budget-curves.csv"), index=False, na_rep="NA")
    print(df.groupby(["method", "mode"]).agg(n=("success", "size"), succ=("success", "mean"),
                                           tiles=("tiles_at_success", "median")).to_string())
    print("missing runs:", missing, "| 无 tiles_observed 记录的行:", na.to_dict())
