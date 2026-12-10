"""任务书 39-B.3：跳转格回放一致性——results/vlm/_pre39/ 的副本 vs 接口修复后的新文件，
逐 episode 比较 success / tiles_observed / n_plan_retry / n_plan_none。

    python scripts/vlm_jump_rerun_diff.py [--out records/<date>-jump-fix-and-close/vlm-jump-rerun-diff.md]

旧文件缺 n_plan_none / n_plan_retry 列（31 的首轮 CSV）时，n_plan_none 从轨迹数
（target 非空且 plan_len 为空的询问），n_plan_retry 记空。"""
import argparse
import glob
import json
import os

import pandas as pd

COLS = ["success", "tiles_observed", "n_plan_retry", "n_plan_none"]
CONTROL = ("-L5-", "deepseek-flash-jump-navigate-7-montage-Lfull")


def load(f):
    d = pd.read_csv(f, dtype={"window": str, "levels": str})
    if "n_plan_none" not in d or d["n_plan_none"].isna().all():
        cnt = {}
        tj = f.replace("-episodes.csv", "-traj.jsonl")
        for line in open(tj):
            t = json.loads(line)
            cnt[(t["slide"], t["window"], int(t["rep"]))] = sum(
                1 for q in t["queries"] if q.get("target") is not None and q.get("plan_len") is None)
        d["n_plan_none"] = [cnt.get((r.slide, r.window, int(r.rep)), 0) for r in d.itertuples()]
    if "n_plan_retry" not in d:
        d["n_plan_retry"] = pd.NA
    if "n_plan_self" not in d or d["n_plan_self"].isna().all():
        d["n_plan_self"] = pd.NA
    return d.set_index(["slide", "window", "rep"])


def to_md(t):
    def fmt(v):
        return "%.3f" % v if isinstance(v, float) else str(v)
    head = "| " + " | ".join(t.columns) + " |\n|" + "---|" * len(t.columns)
    return head + "\n" + "\n".join("| " + " | ".join(fmt(v) for v in r) + " |"
                                   for r in t.itertuples(index=False))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pre", default="results/vlm/_pre39")
    p.add_argument("--new", default="results/vlm")
    p.add_argument("--out", default=None)
    p.add_argument("--csv", default=None)
    a = p.parse_args()
    rows, lines = [], []
    for f in sorted(glob.glob(os.path.join(a.pre, "*", "*-episodes.csv"))):
        prov = os.path.basename(os.path.dirname(f))
        nf = os.path.join(a.new, prov, os.path.basename(f))
        run = os.path.basename(f).replace("-episodes.csv", "")
        o = load(f)
        n = load(nf) if os.path.exists(nf) else None
        if n is None:
            rows.append({"run": run, "n_old": len(o), "n_new": 0})
            continue
        common = o.index.intersection(n.index)
        changed = []
        for k in common:
            diff = [c for c in COLS if not (pd.isna(o.at[k, c]) and pd.isna(n.at[k, c]))
                    and str(o.at[k, c]) != str(n.at[k, c])
                    and not (c == "n_plan_retry" and pd.isna(o.at[k, c]))]
            if diff:
                changed.append((k, diff))
        r = {"run": run, "control": any(c in run for c in CONTROL),
             "n_old": len(o), "n_new": len(n), "n_common": len(common),
             "n_changed": len(changed),
             "changed_fields": ";".join(sorted({c for _, d in changed for c in d})),
             "success_old": o["success"].mean(), "success_new": n["success"].mean(),
             "plan_none_ep_old": int((o["n_plan_none"] > 0).sum()),
             "plan_none_ep_new": int((n["n_plan_none"] > 0).sum()),
             "plan_none_q_new": int(n["n_plan_none"].sum()),
             "plan_self_ep_new": int((n["n_plan_self"].fillna(0) > 0).sum()),
             "plan_self_q_new": int(n["n_plan_self"].fillna(0).sum()),
             "plan_retry_q_new": int(n["n_plan_retry"].fillna(0).sum()),
             "plan_timeout_q_new": int(n.get("n_plan_timeout", pd.Series([0])).fillna(0).sum()),
             "new_calls": int(n["n_new_calls"].sum()), "calls": int(n["n_calls"].sum()),
             "usd_new_calls_est": float((n["usd"] * n["n_new_calls"] / n["n_calls"].clip(lower=1))
                                        .sum()),
             "new_calls_in_changed": int(sum(n.at[k, "n_new_calls"] for k, _ in changed))}
        rows.append(r)
        if changed:
            lines.append(f"\n### {run}\n")
            lines.append("| slide | window | 变了的列 | 旧 | 新 | 新调用 |\n|---|---|---|---|---|---|")
            for k, d in changed:
                lines.append(f"| {k[0]} | {k[1]} | {', '.join(d)} | "
                             f"{', '.join(str(o.at[k, c]) for c in d)} | "
                             f"{', '.join(str(n.at[k, c]) for c in d)} | {n.at[k, 'n_new_calls']} |")
    t = pd.DataFrame(rows)
    if a.csv:
        t.to_csv(a.csv, index=False, float_format="%.4f")
    md = ["# 跳转格回放一致性（39-B.3）\n",
          "`_pre39` = 38 停车时的跳转格副本（31 的 L5 / L7、38 的 full）；新 = 39-A 接口修复后重跑。"
          "逐 episode 比较 `success` / `tiles_observed` / `n_plan_retry` / `n_plan_none`"
          "（旧文件缺 `n_plan_retry` 时不比；旧 `n_plan_none` 缺列时从轨迹数）。"
          "对照格（control = L5 四格 + DeepSeek 基础 × full）必须逐位相同。\n",
          to_md(t), "\n## 变了的 episode\n"] + lines
    txt = "\n".join(md) + "\n"
    if a.out:
        open(a.out, "w").write(txt)
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
