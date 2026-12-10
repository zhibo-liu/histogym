"""full / L7 轨迹的逐动作 shaping 统计、ZOOM_IN 期望 shaping 的解析值、熵归零时刻
（任务书 34-A；06 §17.2 审稿人硬问题 2；08 奖励条 [2026-10-04]）。0 GPU。

    python scripts/shaping_diag.py --traj_dir runs/34-diag --out_dir records/<date>-gap-experiments/diag

输入：`<traj_dir>/<source>-l<L>[-s<seed>].jsonl`（`eval_model.py --trajectories` /
`run_policy.py --trajectories`；source ∈ ppo / random / bfs，L ∈ 7 / full），每步有
action / shaping / k / on / moved。

输出（<out_dir>）：
  shaping-by-action.csv   逐动作 shaping × 层深 k（source × L × k × 动作类）：n、占比、均值、
                          中位、为负比例。动作类：zoom_in / zoom_out / move（横移四个合一，
                          位置变了的）/ noop（非 STAY 且位置没变：贴边、根层 zoom-out、
                          z_target 层 zoom-in）/ stay
  zoom-expectation.csv    解析值：k = 0、1、2 层对全部 val 评估窗口枚举该层窗口内每个整数格
                          s 与它的四个子格 c，shaping(s → c) = w·(Φ(c) − Φ(s))；「对」= 子格压着
                          肿瘤（on(c)）。另列 seven 动作集实际的 ZOOM_IN（落到半格）的 shaping
  entropy-collapse.csv    每个 run：rollout/policy_entropy < 0.1 的首个步数、末值、最终成功率
  shaping-by-action.png   k 轴上 ZOOM_IN vs no-op 的平均 shaping（PPO / random）
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

CATS = ("zoom_in", "zoom_out", "move", "noop", "stay")


def category(step, zoom_ins=(4,), zoom_out=5, stay=6):
    a = step["action"]
    if a == stay:
        return "stay"
    if not step["moved"]:
        return "noop"
    if a in zoom_ins:
        return "zoom_in"
    if a == zoom_out:
        return "zoom_out"
    return "move"


def load_steps(traj_dir):
    """-> DataFrame(source, L, seed, k, cat, shaping, on, success)"""
    pat = re.compile(r"^(?P<src>[a-z]+)-l(?P<L>\w+?)(?:-s(?P<seed>\d+))?\.jsonl$")
    rows = []
    for path in sorted(glob.glob(os.path.join(traj_dir, "*.jsonl"))):
        m = pat.match(os.path.basename(path))
        if not m:
            continue
        src, L, seed = m.group("src"), m.group("L"), int(m.group("seed") or 0)
        with open(path) as f:
            for line in f:
                ep = json.loads(line)
                for st in ep["steps"]:
                    rows.append((src, L, seed, st["k"], category(st), st["shaping"],
                                 st["on"], ep["success"]))
    return pd.DataFrame(rows, columns=["source", "L", "seed", "k", "cat", "shaping", "on",
                                       "success"])


def by_action_table(df):
    out = []
    for (src, L, k), g in df.groupby(["source", "L", "k"]):
        n_k = len(g)
        for cat in CATS:
            x = g[g["cat"] == cat]["shaping"]
            out.append({"source": src, "L": L, "k": k, "action": cat, "n": len(x),
                        "share_at_k": len(x) / n_k if n_k else np.nan,
                        "shaping_mean": x.mean() if len(x) else np.nan,
                        "shaping_median": x.median() if len(x) else np.nan,
                        "frac_negative": (x < 0).mean() if len(x) else np.nan,
                        "frac_positive": (x > 0).mean() if len(x) else np.nan})
    return pd.DataFrame(out)


def zoom_expectation(config, levels, eval_windows, depths=(0, 1, 2), encoder="virchow2",
                     split="val"):
    """对每个评估窗口、每个层深 k：枚举窗口在 z_s + k 层的全部整数格 s；
    (a) 四个子格 c = (z+1, 2x+dx, 2y+dy)（超出该层网格的丢掉）；(b) seven 的 ZOOM_IN 落点。"""
    from histogym.data.slide_dataset import dataset_for
    from histogym.data.windows import load_windows_csv
    from run_policy import make_env
    with open(config) as f:
        cfg = yaml.safe_load(f)
    cfg["levels"] = levels
    cfg["encoder"] = encoder
    cfg["feature_store_mode"] = "mmap"
    cfg.pop("obs_context", None)
    table = load_windows_csv(eval_windows)
    ds = dataset_for(cfg, split)
    rows = []
    for name, (img, xml) in zip(ds.names, ds):
        env = make_env(cfg, img, xml, {}, labels=ds.labels)
        w_scale = env.shaping_weight
        for w in table.get(name, {}).get(env.levels, []):
            env.reset(seed=0, options={"window": w})
            z_s = env.window[0]
            for k in depths:
                z = z_s + k
                if z >= env.z_target:
                    continue
                x_lo, x_hi, y_lo, y_hi = env._window_range(z, frac=False)
                n_x1, n_y1 = env.dz.level_tiles[z + 1]
                for x in range(int(x_lo), int(x_hi) + 1):
                    for y in range(int(y_lo), int(y_hi) + 1):
                        s = [z, x, y]
                        phi_s = env._potential(s)
                        on_s = env._dist_tiles(s) == 0
                        s7 = env.transition(list(s), env.ZOOM_IN)
                        sh7 = w_scale * (env.gamma_shaping * env._potential(s7) - phi_s)
                        on7 = env._dist_tiles(s7) == 0
                        for dx in (0, 1):
                            for dy in (0, 1):
                                cx, cy = 2 * x + dx, 2 * y + dy
                                if cx >= n_x1 or cy >= n_y1:
                                    continue
                                c = [z + 1, cx, cy]
                                on_c = env._dist_tiles(c) == 0
                                sh = w_scale * (env.gamma_shaping * env._potential(c) - phi_s)
                                rows.append({"slide": name, "L": "full" if levels is None
                                             else str(levels), "L_span": env.z_target - z_s + 1,
                                             "k": k, "x": x, "y": y, "on_s": bool(on_s),
                                             "child": dx + 2 * dy, "on_child": bool(on_c),
                                             "shaping_child": sh, "shaping_seven": sh7,
                                             "on_seven": bool(on7)})
        env.close()
    return pd.DataFrame(rows)


def expectation_table(z):
    """states ∈ {all, on}：all = 窗口内该层全部格；on = 只算压着肿瘤的格（策略该 zoom 的地方）。"""
    out = []
    for (L, k), g0 in z.groupby(["L", "k"]):
        for states, g in (("all", g0), ("on", g0[g0["on_s"]])):
            if g.empty:
                continue
            right, wrong = g[g["on_child"]], g[~g["on_child"]]
            st = g.drop_duplicates(["slide", "x", "y", "k"])
            out.append({
                "L": L, "k": k, "states": states, "n_states": len(st), "n_children": len(g),
                "p_right": len(right) / len(g),
                "shaping_right_mean": right["shaping_child"].mean() if len(right) else np.nan,
                "shaping_wrong_mean": wrong["shaping_child"].mean() if len(wrong) else np.nan,
                "expected_shaping_uniform_child": g["shaping_child"].mean(),
                "frac_children_negative": (g["shaping_child"] < 0).mean(),
                "seven_zoom_shaping_mean": st["shaping_seven"].mean(),
                "seven_zoom_frac_negative": (st["shaping_seven"] < 0).mean(),
                "seven_zoom_p_on": st["on_seven"].mean()})
    return pd.DataFrame(out)


def entropy_collapse(run_globs, thresh=0.1):
    out = []
    for pat in run_globs:
        for d in sorted(glob.glob(pat)):
            prog = os.path.join(d, "log", "progress.csv")
            if not os.path.exists(prog):
                continue
            p = pd.read_csv(prog)
            e = p[["time/total_timesteps", "rollout/policy_entropy"]].dropna()
            low = e[e["rollout/policy_entropy"] < thresh]
            row = {"run": os.path.basename(d)[16:],
                   "entropy_first_below_%.1f" % thresh:
                       int(low["time/total_timesteps"].iloc[0]) if len(low) else "",
                   "frac_evals_below": len(low) / max(len(e), 1),
                   "entropy_last": float(e["rollout/policy_entropy"].iloc[-1]) if len(e) else np.nan,
                   "entropy_mean_last10": float(e["rollout/policy_entropy"].tail(10).mean())
                   if len(e) else np.nan}
            if "train/entropy_loss" in p:
                t = p["train/entropy_loss"].dropna()
                row["policy_entropy_analytic_last"] = float(-t.iloc[-1]) if len(t) else np.nan
            for col in ("eval_final/sto_success_rate", "eval_final/det_success_rate"):
                if col in p and p[col].notna().any():
                    row[col.split("/")[1]] = float(p[col].dropna().iloc[-1])
            out.append(row)
    return pd.DataFrame(out)


def plot(tab, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    Ls = [L for L in ("7", "full") if L in set(tab["L"])]
    fig, axes = plt.subplots(1, len(Ls), figsize=(5.2 * len(Ls), 3.6), squeeze=False)
    style = {("ppo", "zoom_in"): ("#1f77b4", "-", "o", "PPO · ZOOM_IN"),
             ("ppo", "noop"): ("#1f77b4", "--", "x", "PPO · no-op"),
             ("random", "zoom_in"): ("#d95f02", "-", "o", "random · ZOOM_IN"),
             ("random", "noop"): ("#d95f02", "--", "x", "random · no-op")}
    for ax, L in zip(axes[0], Ls):
        for (src, cat), (color, ls, mk, label) in style.items():
            x = tab[(tab["L"] == L) & (tab["source"] == src) & (tab["action"] == cat)
                    & (tab["n"] >= 20)].sort_values("k")
            if len(x):
                ax.plot(x["k"], x["shaping_mean"], color=color, ls=ls, marker=mk, label=label,
                        lw=1.6, ms=5)
        ax.axhline(0, color="#888", lw=0.8)
        ax.set_xlabel("depth k below window root (0 = root tile)")
        ax.set_ylabel("mean shaping per action")
        ax.set_title(f"L = {L}")
        ax.grid(alpha=0.25)
    axes[0][0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    print("wrote", path, os.path.getsize(path) // 1024, "KB")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--traj_dir", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--eval_windows", default="splits/c16-eval-windows.csv")
    p.add_argument("--configs", nargs="+", default=["7:configs/ppo_l7.yaml",
                                                    "full:configs/ppo_lnull.yaml"])
    p.add_argument("--runs", nargs="+",
                   default=["runs/*-main-ppo-virchow2-l7-s[0-9]",
                            "runs/*-main-ppo-virchow2-lfull-s[0-9]"])
    p.add_argument("--skip_analytic", action="store_true")
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    steps = load_steps(args.traj_dir)
    tab = by_action_table(steps)
    tab.to_csv(os.path.join(args.out_dir, "shaping-by-action.csv"), index=False,
               float_format="%.4f")
    print(f"[diag] {len(steps)} steps -> shaping-by-action.csv ({len(tab)} rows)")
    plot(tab, os.path.join(args.out_dir, "shaping-by-action.png"))

    if not args.skip_analytic:
        frames = []
        for item in args.configs:
            L, cfg = item.split(":", 1)
            frames.append(zoom_expectation(cfg, None if L == "full" else int(L),
                                           args.eval_windows))
        z = pd.concat(frames, ignore_index=True)
        et = expectation_table(z)
        et.to_csv(os.path.join(args.out_dir, "zoom-expectation.csv"), index=False,
                  float_format="%.4f")
        print(et.to_string(index=False))

    ec = entropy_collapse(args.runs)
    ec.to_csv(os.path.join(args.out_dir, "entropy-collapse.csv"), index=False,
              float_format="%.4f")
    print(ec.to_string(index=False))


if __name__ == "__main__":
    main()
