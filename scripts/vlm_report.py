"""VLM 评估的汇总（任务书 31 步骤 3）：读 `results/vlm/<provider>/*-episodes.csv`。

    python scripts/vlm_report.py --best qwen          # 打印 det 最好的一组 "<interface> <prompt>"
    python scripts/vlm_report.py --out_dir records/<date>-vlm-agent   # 汇总表 CSV + Markdown
                                                       # （38 起另有 vlm-pass8.csv：sto 子集的 pass^8）

det 最好的一组 = 默认图像排布下，L ∈ {5, 7, full} 三档 det 成功率的等权均值最高的
(interface, prompt)（只在 navigate-7 / navigate-7-react 里选；并列取输入 token 少的）。
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

from histogym.policies.llm_policy import DEFAULT_LAYOUT

MAIN_PROMPTS = ("navigate-7", "navigate-7-react")


def load(root="results/vlm", provider=None):
    frames = []
    for f in sorted(glob.glob(os.path.join(root, provider or "*", "*-episodes.csv"))):
        base = os.path.basename(f)
        if base.endswith("-pilot-episodes.csv") or "-smoke-" in base:
            continue
        d = pd.read_csv(f, dtype={"levels": str, "why": str, "error": str})
        d["file"] = base
        d["tag"] = "sanity" if "-sanity-" in base else ""
        # 跳转接口：plan_to_tile 搜不到路的询问数。2026-10-14 的首轮评估里 CSV 还没有这一列
        # （那时 20 万状态封顶，L_full = 10 的切片上合法目标也会「搜不到」）→ 从轨迹里数
        if "n_plan_none" not in d or d["n_plan_none"].isna().all():
            cnt = {}
            tj = f.replace("-episodes.csv", "-traj.jsonl")
            if os.path.exists(tj):
                import json
                for line in open(tj):
                    t = json.loads(line)
                    cnt[(t["slide"], t["window"], int(t["rep"]))] = sum(
                        1 for q in t["queries"]
                        if q.get("target") is not None and q.get("plan_len") is None)
            d["n_plan_none"] = [cnt.get((r.slide, r.window, int(r.rep)), 0)
                                for r in d.itertuples()]
        # 39-A：原地跳（跳转目标 = 当前 tile，plan_len = 0）。39 之前的 CSV 没有这一列 → 从轨迹数
        if "n_plan_self" not in d or d["n_plan_self"].isna().all():
            cnt = {}
            tj = f.replace("-episodes.csv", "-traj.jsonl")
            if "-jump-" in base and os.path.exists(tj):
                import json
                for line in open(tj):
                    t = json.loads(line)
                    cnt[(t["slide"], t["window"], int(t["rep"]))] = sum(
                        1 for q in t["queries"] if q.get("plan_len") == 0)
            d["n_plan_self"] = [cnt.get((r.slide, r.window, int(r.rep)), 0)
                                for r in d.itertuples()]
        frames.append(d)
    if not frames:
        return pd.DataFrame()
    d = pd.concat(frames, ignore_index=True)
    d["error"] = d["error"].fillna("")
    return d


def best_combo(d, provider):
    x = d[(d["provider"] == provider) & (d["mode"] == "det") & (d["tag"] == "")
          & d["prompt"].isin(MAIN_PROMPTS) & (d["layout"] == DEFAULT_LAYOUT[provider])
          & d["levels"].isin(["5", "7", "full"])]
    if x.empty:
        return None
    g = x.groupby(["interface", "prompt", "levels"]).agg(s=("success", "mean"),
                                                         t=("tokens_in", "sum")).reset_index()
    c = g.groupby(["interface", "prompt"]).agg(s=("s", "mean"), t=("t", "sum"),
                                               n=("levels", "size")).reset_index()
    c = c.sort_values(["n", "s", "t"], ascending=[False, False, True])
    r = c.iloc[0]
    return r["interface"], r["prompt"]


def summarize(d):
    """每 (provider, model, interface, prompt, layout, levels, mode, tag) 一行。"""
    rows = []
    keys = ["provider", "model", "interface", "prompt", "layout", "levels", "mode", "tag"]
    for k, g in d.groupby(keys, sort=False):
        ok = g[g["error"] == ""]
        r = dict(zip(keys, k))
        nq = g["n_calls"].sum()
        win = g.groupby("key")["success"].agg(["mean", "max", "min", "size"])
        full = win[win["size"] == win["size"].max()]      # pass^n / success@n 只算跑满的窗口
        clean = g[g["n_plan_none"] == 0]
        r.update({
            "n_episodes": len(g), "n_windows": g["key"].nunique(),
            "success": g["success"].mean(),
            "success_macro": g[g["label"] == "macro"]["success"].mean(),
            "success_micro": g[g["label"] == "micro"]["success"].mean(),
            "success_itc": g[g["label"] == "itc"]["success"].mean(),
            "success_at_n": full["max"].mean(), "pass_n": full["min"].mean(),
            "reps": int(win["size"].max()), "n_windows_full": len(full),
            "n_plan_none_episodes": int((g["n_plan_none"] > 0).sum()),
            "n_plan_self_episodes": int((g["n_plan_self"].fillna(0) > 0).sum()),
            "success_no_plan_none": clean["success"].mean() if len(clean) else np.nan,
            "success@10": ((g["success"] == 1) & (g["steps"] <= 10)).mean(),
            "success@25": ((g["success"] == 1) & (g["steps"] <= 25)).mean(),
            "partial": g["partial"].mean(), "steps": g["steps"].mean(),
            "steps_success": g[g["success"] == 1]["steps"].mean(),
            "tiles_stepped": g["tiles_stepped"].mean(),
            "tiles_observed": g["tiles_observed"].mean(),
            "calls_per_episode": g["n_calls"].mean(),
            "illegal_rate": g["n_illegal"].sum() / max(nq, 1),
            "illegal_jump_rate": g["n_illegal_jump"].sum() / max(nq, 1),
            "refused_rate": g["n_refused"].sum() / max(nq, 1),
            "error_rate": (g["error"] != "").mean(),
            "latency_mean": np.average(ok["latency_mean"], weights=ok["n_calls"].clip(lower=1))
            if len(ok) else np.nan,
            "tokens_in": int(g["tokens_in"].sum()), "tokens_cached": int(g["tokens_cached"].sum()),
            "tokens_out": int(g["tokens_out"].sum()),
            "cache_hit_rate": g["tokens_cached"].sum() / max(g["tokens_in"].sum(), 1),
            "usd": g["usd"].sum(), "usd_per_episode": g["usd"].mean()})
        rows.append(r)
    return pd.DataFrame(rows)


def pass8_table(d):
    """v0.3.12（38-B）：sto 子集（repeat > 1）的 pass^k / success@k。每 (provider, interface, prompt,
    layout, levels) 一行：只算跑满 k 条的窗口；`n_succ_<j>` = 8 条里恰好成功 j 条的窗口数。"""
    x = d[(d["mode"] == "sto") & (d["tag"] == "")]
    rows = []
    for k, g in x.groupby(["provider", "model", "interface", "prompt", "layout", "levels"],
                          sort=False):
        win = g.groupby("key")["success"].agg(["sum", "min", "max", "size"])
        reps = int(win["size"].max())
        full = win[win["size"] == reps]
        r = dict(zip(["provider", "model", "interface", "prompt", "layout", "levels"], k))
        r.update({"reps": reps, "n_windows": len(win), "n_windows_full": len(full),
                  "n_episodes": len(g), "success": g["success"].mean(),
                  "success_full_windows": g[g["key"].isin(full.index)]["success"].mean(),
                  "pass^8": full["min"].mean(), "success@8": full["max"].mean()})
        cnt = full["sum"].astype(int).value_counts()
        for j in range(reps + 1):
            r[f"n_succ_{j}"] = int(cnt.get(j, 0))
        rows.append(r)
    return pd.DataFrame(rows)


REF = "records/2026-09-30-references/policies"
SCALE = "records/2026-09-29-scale/policies"
LNAME = {"5": "L5", "7": "L7", "full": "Lnull"}
RUNL = {"5": "l5", "7": "l7", "full": "lfull"}


def baselines():
    """同窗口（c16 val 固定评估窗口）的对照行：PPO × virchow2（主表 5 seeds，det / sto）、
    classifier-descent / surprise-scan × virchow2、random、bfs。-> DataFrame（列同 summarize 的子集）。"""
    rows = []

    def add(name, mode, L, d):
        t = d["tiles_observed"] if "tiles_observed" in d and d["tiles_observed"].notna().any() \
            else d["tiles_viewed"]
        lab = d["label"] if "label" in d else pd.Series([""] * len(d))
        rows.append({"method": name, "mode": mode, "levels": L, "n_episodes": len(d),
                     "success": d["success"].mean(),
                     "success_macro": d[lab == "macro"]["success"].mean(),
                     "success_micro": d[lab == "micro"]["success"].mean(),
                     "success_itc": d[lab == "itc"]["success"].mean(),
                     "steps": d["steps"].mean(), "tiles_observed": t.mean()})

    for L in ("5", "7", "full"):
        fs = sorted(glob.glob(f"runs/*-main-ppo-virchow2-{RUNL[L]}-s*/eval-final.csv"))
        if fs:
            d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
            for mode in ("det", "sto"):
                add(f"ppo-virchow2 ({len(fs)} seeds)", mode, L, d[d["mode"] == mode])
        for pol, root, mode in (("classifier-descent-virchow2", REF, "det"),
                                ("surprise-scan-virchow2", REF, "det"),
                                ("random", SCALE, "sto"), ("bfs", SCALE, "det")):
            f = f"{root}/{pol}-c16val-{LNAME[L]}.csv"
            if os.path.exists(f):
                add(pol, mode, L, pd.read_csv(f))
    return pd.DataFrame(rows)


def f3(x, d=3):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def tables_md(s, base):
    """报告用的 Markdown：det 主表（每家 × 接口 × prompt × 三档 L，对照行并排）、sto 子集、
    小对照、费用。"""
    out = []
    det = s[(s["mode"] == "det") & (s["tag"] == "")]
    main = det[det["prompt"].isin(MAIN_PROMPTS)
               & (det["layout"] == det["provider"].map(DEFAULT_LAYOUT))]
    out.append("### det 遍（temperature 0，c16 val 全部固定窗口：L5 84 / L7 80 / full 47）\n")
    out.append("| 方法 | 接口 | prompt | L | n | 成功率 | macro | micro | itc | steps | "
               "tiles_observed | 询问 / 条 | 非法回复率 | 跳转搜不到路的 episode | error 率 | 延迟 s | 美元 |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for L in ("5", "7", "full"):
        for _, r in main[main["levels"] == L].iterrows():
            out.append(f"| {r['provider']} {r['model']} | {r['interface']} | {r['prompt']} | {L} | "
                       f"{r['n_episodes']} | **{f3(r['success'])}** | {f3(r['success_macro'], 2)} | "
                       f"{f3(r['success_micro'], 2)} | {f3(r['success_itc'], 2)} | "
                       f"{f3(r['steps'], 1)} | {f3(r['tiles_observed'], 1)} | "
                       f"{f3(r['calls_per_episode'], 1)} | {f3(r['illegal_rate'])} | "
                       f"{r['n_plan_none_episodes'] if r['interface'] == 'jump' else '—'} | "
                       f"{f3(r['error_rate'])} | "
                       f"{f3(r['latency_mean'], 2)} | {f3(r['usd'], 2)} |")
        for _, r in base[base["levels"] == L].iterrows():
            out.append(f"| {r['method']}（{r['mode']}） | — | — | {L} | {r['n_episodes']} | "
                       f"{f3(r['success'])} | {f3(r['success_macro'], 2)} | "
                       f"{f3(r['success_micro'], 2)} | {f3(r['success_itc'], 2)} | "
                       f"{f3(r['steps'], 1)} | {f3(r['tiles_observed'], 1)} | — | — | — | — | — | — |")
    sto = s[(s["mode"] == "sto") & (s["tag"] == "")]
    if len(sto):
        out.append("\n### sto 子集（temperature 1，每窗口 8 条；各家 det 最好的一组）\n")
        out.append("| 方法 | 接口 | prompt | L | 跑满 8 条的窗口 | 条 | 成功率（全部条） | pass^8 | success@8 | "
                   "success@10 | success@25 | partial | steps | tiles_observed | 美元 |")
        out.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for _, r in sto.iterrows():
            out.append(f"| {r['provider']} {r['model']} | {r['interface']} | {r['prompt']} | "
                       f"{r['levels']} | {r['n_windows_full']} | {r['n_episodes']} | "
                       f"{f3(r['success'])} | {f3(r['pass_n'])} | {f3(r['success_at_n'])} | "
                       f"{f3(r['success@10'])} | {f3(r['success@25'])} | {f3(r['partial'])} | "
                       f"{f3(r['steps'], 1)} | {f3(r['tiles_observed'], 1)} | {f3(r['usd'], 2)} |")
    other = s[(s["mode"] == "det") & ~s.index.isin(main.index)]
    if len(other):
        out.append("\n### 小对照（det）：单 tile prompt、另一种图像排布、L=3 sanity\n")
        out.append("| 方法 | 接口 | prompt | 图像排布 | L | n | 成功率 | steps | tiles_observed | "
                   "输入 token / 询问 | 美元 |")
        out.append("|---|---|---|---|---|---|---|---|---|---|---|")
        ref = main[(main["interface"] == "step") & (main["prompt"] == "navigate-7")
                   & (main["levels"] == "5")]
        for _, r in pd.concat([other, ref]).iterrows():
            n_calls = max(r["calls_per_episode"] * r["n_episodes"], 1)
            out.append(f"| {r['provider']} | {r['interface']} | {r['prompt']} | {r['layout']} | "
                       f"{r['levels']}{'（sanity 10 窗口）' if r['tag'] else ''} | {r['n_episodes']} | "
                       f"{f3(r['success'])} | {f3(r['steps'], 1)} | {f3(r['tiles_observed'], 1)} | "
                       f"{r['tokens_in'] / n_calls:.0f} | {f3(r['usd'], 2)} |")
    out.append("\n### 费用与缓存（逐 episode CSV 里的 token 合计；美元按输入全价估，是上界）\n")
    out.append("| provider | 遍 | episode | 询问 | 输入 token | 其中缓存命中 | 命中率 | 输出 token | 估算美元 |")
    out.append("|---|---|---|---|---|---|---|---|---|")
    for (pv, mode), g in s.groupby(["provider", "mode"]):
        ti, tc, to = g["tokens_in"].sum(), g["tokens_cached"].sum(), g["tokens_out"].sum()
        calls = (g["calls_per_episode"] * g["n_episodes"]).sum()
        out.append(f"| {pv} | {mode} | {g['n_episodes'].sum()} | {calls:.0f} | {ti} | {tc} | "
                   f"{tc / max(ti, 1):.3f} | {to} | {g['usd'].sum():.2f} |")
    return "\n".join(out) + "\n"


def pareto_points(s):
    """每家 × 接口取 det 三档均值更高的 prompt -> plot_pareto --add_vlm 的点表。"""
    det = s[(s["mode"] == "det") & (s["tag"] == "") & s["prompt"].isin(MAIN_PROMPTS)
            & (s["layout"] == s["provider"].map(DEFAULT_LAYOUT))]
    rows = []
    for (pv, itf), g in det.groupby(["provider", "interface"]):
        best = g.groupby("prompt")["success"].mean().idxmax()
        for _, r in g[g["prompt"] == best].iterrows():
            if itf == "jump" and r["n_plan_none_episodes"] > 0.2 * r["n_episodes"]:
                continue        # 环境侧搜不到路的 episode 超过两成：这个点不是有效测量，不画
            rows.append({"method": f"vlm-{pv}@{itf}", "encoder": "", "L": r["levels"],
                         "success": r["success"], "tiles_observed": r["tiles_observed"],
                         "prompt": best})
    return pd.DataFrame(rows)


def failure_stats(root="results/vlm"):
    """全部 det 失败 episode 的机械统计（不是人工分类）：每 (provider, interface, levels) 一行。
    reached_target = 到过 z_target 层；noop = 位置没变的步；aba = 走回两步前位置的步
    （来回）；on_coarse = 在浅层踩到过肿瘤（overlap > 0）；partial>0 = 在目标层踩到过肿瘤但不足 τ。"""
    import json
    w = pd.read_csv("splits/c16-eval-windows.csv", dtype=str)
    lfull = dict(zip(w["slide"], w["L_full"].astype(int)))
    rows = []
    for f in sorted(glob.glob(os.path.join(root, "*", "*-t0-traj.jsonl"))):
        if "-pilot" in f or "-smoke" in f or "-sanity" in f or "navigate-1" in f:
            continue
        for line in open(f):
            t = json.loads(line)
            if t["success"] or not t["steps"]:
                continue
            st = t["steps"]
            run = t["run"]
            prov = run.split("-")[1]
            itf = "jump" if "-jump-" in run else "step"
            pos = [tuple(t["start"])] + [(x["z"], x["x"], x["y"]) for x in st]
            z_max = max(p[0] for p in pos)
            rows.append({
                "provider": prov, "interface": itf, "levels": t["levels"],
                "prompt": "react" if "-react-" in run else "base",
                "layout_default": DEFAULT_LAYOUT.get(prov, "") in run, "label": t["label"],
                "slide": t["slide"], "window": t["window"], "n_steps": len(st),
                "depth_reached": int(z_max - t["start"][0]) + 1,
                "reached_target_level": int(z_max - t["start"][0]) + 1 >= (
                    lfull[t["slide"]] if t["levels"] == "full" else int(t["levels"])),
                "noop": np.mean([not x["moved"] for x in st]),
                "aba": np.mean([pos[i] == pos[i - 2] and pos[i] != pos[i - 1]
                                for i in range(2, len(pos))]) if len(pos) > 2 else 0.0,
                "unique_tiles": len(set(pos)) / len(pos),
                "lateral_before_deepest": sum(x["action"] < 4 for x in st[: [p[0] for p in pos]
                                              .index(z_max)]),
                "on_tumour_any": any(x["on"] for x in st),
                # 39-A：失败形态「原地跳」——跳转目标 = 当前 tile（plan_len = 0）的询问数
                "plan_self": sum(1 for q in t["queries"] if q.get("plan_len") == 0),
                "illegal": sum(1 for q in t["queries"] if q.get("why") == "(illegal reply)"
                               or (itf == "jump" and not q.get("plan_len")))})
    return pd.DataFrame(rows)


def sample_failures(root, n=20, seed=0):
    """各家 det 遍（基础 / ReAct prompt、默认排布）的失败里按 (provider, 类) 分层抽 n 条，
    写成人读的文本（窗口 + 前 12 次询问的位置 / 决定 / why）。"""
    import json
    import random
    pool = {}
    for f in sorted(glob.glob(os.path.join(root, "*", "*-t0-traj.jsonl"))):
        if any(k in f for k in ("-pilot", "-smoke", "-sanity", "navigate-1")):
            continue
        prov = os.path.basename(f).split("-")[1]
        if DEFAULT_LAYOUT.get(prov, "") not in os.path.basename(f):
            continue
        for line in open(f):
            t = json.loads(line)
            if any(q.get("target") is not None and q.get("plan_len") is None
                   for q in t["queries"]):
                continue                    # 环境侧搜不到路的 episode 不是模型的失败模式
            if not t["success"]:
                pool.setdefault((prov, t["label"]), []).append(t)
    rng = random.Random(seed)
    keys = sorted(pool)
    total = sum(len(v) for v in pool.values())
    quota = {k: n * len(pool[k]) / total for k in keys}
    take = {k: max(1, int(quota[k])) for k in keys}
    for k in sorted(keys, key=lambda k: quota[k] - int(quota[k]), reverse=True):
        if sum(take.values()) >= n:
            break
        take[k] += 1
    while sum(take.values()) > n:
        k = max(take, key=lambda k: take[k])
        take[k] -= 1
    out = []
    for k in keys:
        out += rng.sample(pool[k], min(take[k], len(pool[k])))
    return out


def failures_text(samples, n_q=12):
    lines = []
    for i, t in enumerate(samples, 1):
        lines.append(f"#{i} {t['run']} | {t['slide']} window {t['window']} | {t['label']} | "
                     f"{len(t['steps'])} steps, {len(t['queries'])} queries")
        for q in t["queries"][:n_q]:
            what = q.get("action") or (f"goto {q.get('target')} plan {q.get('plan_len')}")
            lines.append(f"   step {q['step']:>2} at {tuple(q['pos'])}: {what} — {q.get('why', '')}")
        ov = max((s["overlap"] for s in t["steps"]), default=0)
        lines.append(f"   max overlap anywhere {ov:.3f}; final pos "
                     f"({t['steps'][-1]['z']}, {t['steps'][-1]['x']}, {t['steps'][-1]['y']})")
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="results/vlm")
    p.add_argument("--best", default=None, metavar="PROVIDER")
    p.add_argument("--out_dir", default=None)
    a = p.parse_args()
    d = load(a.root)
    if a.best:
        b = best_combo(d, a.best) if len(d) else None
        if b is None:
            print("step navigate-7")
        else:
            print(b[0], b[1])
        return 0
    s = summarize(d)
    order = {"5": 0, "7": 1, "full": 2, "3": 3}
    s["_o"] = s["levels"].map(order)
    s = s.sort_values(["provider", "mode", "tag", "prompt", "interface", "layout", "_o"]).drop(
        columns="_o")
    if a.out_dir:
        os.makedirs(a.out_dir, exist_ok=True)
        s.to_csv(os.path.join(a.out_dir, "vlm-summary.csv"), index=False, float_format="%.4f")
        base = baselines()
        base.to_csv(os.path.join(a.out_dir, "vlm-baselines.csv"), index=False,
                    float_format="%.4f")
        with open(os.path.join(a.out_dir, "vlm-table.md"), "w") as f:
            f.write(tables_md(s, base))
        fs = failure_stats(a.root)
        if len(fs):
            fs.to_csv(os.path.join(a.out_dir, "vlm-failure-stats-episodes.csv"), index=False,
                      float_format="%.4f")
            g = fs[fs["layout_default"]].groupby(["provider", "interface", "levels"]).agg(
                n_failed=("n_steps", "size"),
                reached_target_level=("reached_target_level", "mean"),
                noop=("noop", "mean"), aba=("aba", "mean"), unique_tiles=("unique_tiles", "mean"),
                lateral_before_deepest=("lateral_before_deepest", "mean"),
                on_tumour_any=("on_tumour_any", "mean"),
                plan_self_any=("plan_self", lambda v: (v > 0).mean())).reset_index()
            g.to_csv(os.path.join(a.out_dir, "vlm-failure-stats.csv"), index=False,
                     float_format="%.4f")
        with open(os.path.join(a.out_dir, "vlm-failures-sample.txt"), "w") as f:
            f.write(failures_text(sample_failures(a.root, 20, 0)))
        pareto_points(s).to_csv(os.path.join(a.out_dir, "vlm-pareto-points.csv"), index=False,
                                float_format="%.4f")
        p8 = pass8_table(d)
        if len(p8):
            p8.to_csv(os.path.join(a.out_dir, "vlm-pass8.csv"), index=False, float_format="%.4f")
    cols = ["provider", "interface", "prompt", "layout", "levels", "mode", "tag", "n_episodes",
            "success", "success_macro", "success_micro", "success_itc", "pass_n", "success_at_n",
            "steps", "tiles_observed", "calls_per_episode", "illegal_rate", "illegal_jump_rate",
            "error_rate", "latency_mean", "cache_hit_rate", "tokens_in", "usd"]
    with pd.option_context("display.width", 250, "display.max_columns", 40,
                           "display.float_format", "{:.3f}".format):
        print(s[cols].to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
