"""任务书 47-B：classifier descent 与 PPO 的双向计数（只读 results/traj45/episodes.csv.gz）。

    python scripts/cd_vs_ppo.py --out records/<date>-lesion-ladder-examples
定义（沿用 45 的稳定性）：单个 (family, L, 窗口) 内，每个 seed 的 8 条 sto 里成功数 ≥ 6 记为「该 seed 稳定成功」，≤ 2 记为
「该 seed 稳定失败」；≥ 2 个 seed（该 family × L 只有 1 个 seed 时 ≥ 1 个）稳定成功 = PPO 稳定成功；稳定失败同理。
descent 成功 = episodes.csv.gz 的 cd_success。
输出：
  cd-vs-ppo.csv            每 family（外加 any）× L：两边都成功 / 只 PPO 稳定成功 / 只 descent 成功 / 都失败 / PPO 既不稳定成功也不稳定失败
  ppo-wins-categories.csv  「PPO 稳定成功而 descent 失败」窗口（按 (L, 片, 窗口) 去重，所有 family 合并）逐个列出六类归属
any 行：PPO 稳定成功 = 任一 family 稳定成功；稳定失败 = 有数据的 family 全部稳定失败。
"""
import argparse
import os

import numpy as np
import pandas as pd

CATS = list("ABCDEF")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", default="results/traj45/episodes.csv.gz")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    d = pd.read_csv(a.episodes)
    sto = d[d["mode"] == "sto"]
    ws = (sto.groupby(["family", "L", "seed", "slide", "window"])
          .agg(succ=("success", "sum"), cd=("cd_success", "first"), label=("label", "first")).reset_index())
    ws["ok"] = (ws["succ"] >= 6).astype(int)
    ws["bad"] = (ws["succ"] <= 2).astype(int)
    g = (ws.groupby(["family", "L", "slide", "window"])
         .agg(n_seeds=("seed", "nunique"), n_ok=("ok", "sum"), n_bad=("bad", "sum"),
              cd=("cd", "first"), label=("label", "first")).reset_index())
    need = np.where(g["n_seeds"] >= 2, 2, 1)
    g["stable_ok"] = g["n_ok"] >= need
    g["stable_fail"] = g["n_bad"] >= need
    g = g[g["cd"].notna()]
    g["cd"] = g["cd"].astype(int)
    # any 行
    anyg = (g.groupby(["L", "slide", "window"])
            .agg(stable_ok=("stable_ok", "any"), stable_fail=("stable_fail", "all"), cd=("cd", "first"),
                 label=("label", "first")).reset_index())
    anyg["family"] = "any"

    def count(x):
        so, sf, cd = x["stable_ok"], x["stable_fail"], x["cd"] == 1
        return pd.Series({
            "n_windows": len(x),
            "both_ok": int((so & cd).sum()),
            "only_ppo": int((so & ~cd).sum()),
            "only_descent": int((sf & cd).sum()),
            "both_fail": int((sf & ~cd).sum()),
            "ppo_mixed_descent_ok": int((~so & ~sf & cd).sum()),
            "ppo_mixed_descent_fail": int((~so & ~sf & ~cd).sum())})
    keep = ["family", "L", "slide", "window", "stable_ok", "stable_fail", "cd", "label"]
    allg = pd.concat([g[keep], anyg[keep]], ignore_index=True)
    out = allg.groupby(["family", "L"]).apply(count, include_groups=False).reset_index()
    out["L"] = out["L"].astype(int)
    out = out.sort_values(["family", "L"])
    tot = (out.groupby("family")[["n_windows", "both_ok", "only_ppo", "only_descent", "both_fail",
                                  "ppo_mixed_descent_ok", "ppo_mixed_descent_fail"]].sum().reset_index())
    tot["L"] = "all"
    out["L"] = out["L"].astype(str)
    out = pd.concat([out, tot], ignore_index=True)
    os.makedirs(a.out, exist_ok=True)
    out.to_csv(os.path.join(a.out, "cd-vs-ppo.csv"), index=False)
    # 41 个「PPO 胜」
    wins = anyg[anyg["stable_ok"] & (anyg["cd"] == 0)][["L", "slide", "window", "label"]]
    st = g[g["stable_ok"]][["family", "L", "slide", "window"]]
    rows = []
    for w in wins.itertuples():
        fams = sorted(st[(st.L == w.L) & (st.slide == w.slide) & (st.window == w.window)]["family"])
        e = d[(d["L"] == w.L) & (d["slide"] == w.slide) & (d["window"] == w.window) & (d["stable"] == 1)
              & (d["success"] == 1)]
        r = {"L": w.L, "slide": w.slide, "window": w.window, "label": w.label,
             "n_families_stable": len(fams), "families": " ".join(fams)}
        for c in CATS:
            r["cat_" + c] = int(e[f"cat_{c}"].max()) if len(e) else 0
        r["n_cats"] = sum(r["cat_" + c] for c in CATS)
        rows.append(r)
    wc = pd.DataFrame(rows).sort_values(["L", "slide", "window"])
    wc.to_csv(os.path.join(a.out, "ppo-wins-categories.csv"), index=False)
    print(out[out["family"].isin(["ppo-tuned", "any"])].to_string())
    print("PPO 胜窗口", len(wc), "六类各", {c: int(wc["cat_" + c].sum()) for c in CATS})
    print("descent 失败窗口（any 行 cd=0）", int((anyg["cd"] == 0).sum()))


if __name__ == "__main__":
    main()
