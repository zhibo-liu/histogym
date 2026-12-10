"""难度梯子覆盖检查（任务书 46 步骤 0 / D）：论文里每个方法 × L ∈ {2, …, 9, full} 有没有数。

    python scripts/coverage_check.py --out records/<date>-fill-ladder [--na <na-reasons.csv>]

读已有的各版 CSV（41 / 43 / 44 / 45 / 40-C 以及本书的新 CSV `fill-ladder-cluster.csv`）与 results/vlm 里的
VLM 逐 episode 结果（vlm_report.summarize，七步接口 + navigate-7 + det + provider 默认排布）。
输出（`--out` 目录）：
  coverage.csv   长表：method, group, L, status（ok / NA / MISSING）, value, source, reason
                 —— 范围内的格子要么有数（ok），要么在 `--na` 文件里写明原因（NA）；两者都不是 = MISSING
  ladder-all.csv 宽表：行 = 方法，列 = L2 … L9、full；训练类 = sto 均值，VLM = det，参照 = 均值
  todo.txt       MISSING 的格子（stdout 同）
`--na` 文件列：method, L, reason（止损 / API 不再提供该型号 / 某档不适用）。
group：A / B / C = 46 的补齐范围（§0 范围表）；X = 范围外的方法行（只列出来，不查）；R = 参照行（bfs / random，对照用）。
"""
import argparse
import os
import sys

import pandas as pd

R = "records/"
MAIN = R + "2026-11-10-cluster-ci/paper-ci-main-cluster.csv"
CURVE = R + "2026-11-10-cluster-ci/paper-ci-curve-cluster.csv"
CLS = R + "2026-11-10-ppo-cls/paper-ci-cls.csv"
CLS3 = R + "2026-11-28-learned-strategies/cls-l3.csv"
Z4CLS = R + "2026-11-28-z4-cls/paper-ci-z4cls.csv"
REFS45 = R + "2026-11-28-learned-strategies/refs-ladder.csv"
LS = ["2", "3", "4", "5", "6", "7", "8", "9", "full"]
FILL_NAME = "fill-ladder-cluster.csv"

# (label, group, [(csv key, 过滤)], vlm provider)；过滤 = method / encoder / mode / ent_coef / seed_set
# csv key "FILL" = 本书的新 CSV（--out 目录里的 fill-ladder-cluster.csv）
def S(path, method, enc=None, mode="sto", ent=None, seed_set=None):
    return (path, dict(method=method, encoder=enc, mode=mode, ent_coef=ent, seed_set=seed_set))


SPECS = [
    ("random", "R", [S(CURVE, "random", "—", "ref")]),
    ("bfs", "R", [S(CURVE, "bfs", "—", "ref")]),
    ("ppo", "X", [S(CURVE, "ppo", "virchow2", "sto", 0.0, "all")]),
    ("ppo-ent0.01", "X", [S(CURVE, "ppo", "virchow2", "sto", 0.01, "all")]),
    ("ppo-tuned", "X", [S(CURVE, "ppo-tuned", "virchow2", "sto", 0.0, "all")]),
    ("dagger-bfs", "A", [S(MAIN, "dagger-bfs", "virchow2"), S("FILL", "dagger-bfs", "virchow2")]),
    ("vlm-deepseek", "A", "vlm:deepseek"),
    ("vlm-qwen", "A", "vlm:qwen"),
    ("ppo-tuned-cls", "A", [S(CLS, "ppo-tuned-cls", "virchow2"), S(CLS3, "ppo-tuned-cls", "virchow2"),
                            S("FILL", "ppo-tuned-cls", "virchow2")]),
    ("ppo-tuned-z4", "B", [S(CURVE, "ppo-tuned-z4", "virchow2"), S("FILL", "ppo-tuned-z4", "virchow2")]),
    ("ppo-tuned-z4-cls", "B", [S(Z4CLS, "ppo-tuned-z4-cls", "virchow2"),
                               S("FILL", "ppo-tuned-z4-cls", "virchow2")]),
    ("bc-bfs", "C", [S(MAIN, "bc-bfs", "virchow2"), S("FILL", "bc-bfs", "virchow2")]),
    ("dqn", "C", [S(MAIN, "dqn", "virchow2"), S("FILL", "dqn", "virchow2")]),
    ("rppo", "C", [S(MAIN, "rppo", "virchow2"), S("FILL", "rppo", "virchow2")]),
    ("qrdqn", "C", [S(MAIN, "qrdqn", "gigapath-flash"), S("FILL", "qrdqn", "gigapath-flash")]),
]
# 免训练参照方法（45-C3 已补，46 只检查；范围外的参数变体不列）
for lab, m, enc in [("abmil@5", "abmil@5", "virchow2"), ("classifier-descent", "classifier-descent", "virchow2"),
                    ("classifier-beam@b2", "classifier-beam@b2", "virchow2"),
                    ("classifier-beam@b8", "classifier-beam@b8", "virchow2"),
                    ("exhaustive-level@k2", "exhaustive-level@k2", "virchow2"),
                    ("surprise-scan", "surprise-scan", "virchow2"),
                    ("exhaustive(gigapath-flash)", "exhaustive", "gigapath-flash")]:
    SPECS.append((lab, "X", [S(REFS45, m, enc, "ref"), S(MAIN, m, enc, "ref")]))


def load(path, out_dir):
    if path == "FILL":
        path = os.path.join(out_dir, FILL_NAME)
    if not os.path.exists(path):
        return None
    d = pd.read_csv(path, dtype={"L": str})
    d["_src"] = os.path.relpath(path)
    return d


def lookup(d, flt, L):
    x = d
    for k, v in flt.items():
        if v is None:
            continue
        if k == "ent_coef":
            x = x[(x[k].astype(float) == v)]
        else:
            x = x[x[k].astype(str) == str(v)]
    x = x[x["L"] == L]
    if x.empty:
        return None
    r = x.iloc[0]
    if str(r["mean"]) == "NA":
        return None
    return float(r["mean"]), r["_src"]


def vlm_cells(provider):
    """-> {L: (success, source)}，七步接口 + navigate-7 + det + provider 默认排布 + 无 tag。"""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import vlm_report as V
    d = V.load()
    if len(d) == 0:
        return {}
    d = d[(d["provider"] == provider) & (d["interface"] == "step") & (d["prompt"] == "navigate-7")
          & (d["mode"] == "det") & (d["tag"] == "") & (d["layout"] == V.DEFAULT_LAYOUT[provider])]
    out = {}
    for L, g in d.groupby("levels"):
        # 窗口数不满（崩溃 / 到上限）的档不算有数：与评估窗口表的窗口数比
        out[str(L)] = (float(g["success"].mean()), f"results/vlm/{provider} (n={g['key'].nunique()})", g["key"].nunique())
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--na", default=None, help="NA 原因 csv：method, L, reason")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    na = {}
    if a.na and os.path.exists(a.na):
        for r in pd.read_csv(a.na, dtype=str).itertuples():
            na[(r.method, r.L)] = r.reason
    # 每档的评估窗口数（val 切片内）：取 BFS 参照行的 n_windows（41 的 CI 表）
    bfs = pd.read_csv(CURVE, dtype={"L": str})
    bfs = bfs[bfs["method"] == "bfs"]
    n_win = {r.L: int(r.n_windows) for r in bfs.itertuples()}
    cache, rows, wide = {}, [], []
    for label, group, srcs in SPECS:
        cells = {}
        if isinstance(srcs, str):
            vc = vlm_cells(srcs.split(":")[1])
            for L in LS:
                if L in vc:
                    v, s, n = vc[L]
                    if n >= n_win.get(L, 0):
                        cells[L] = (v, s)
                    else:
                        cells[L] = None
        else:
            for L in LS:
                for path, flt in srcs:
                    if path not in cache:
                        cache[path] = load(path, a.out)
                    d = cache[path]
                    if d is None:
                        continue
                    got = lookup(d, flt, L)
                    if got:
                        cells[L] = got
        wide_row = {"method": label}
        for L in LS:
            got = cells.get(L)
            if got:
                status, val, src, reason = "ok", got[0], got[1], ""
            elif (label, L) in na:
                status, val, src, reason = "NA", "", "", na[(label, L)]
            elif group in ("A", "B", "C"):
                status, val, src, reason = "MISSING", "", "", ""
            else:
                status, val, src, reason = "absent", "", "", "范围外（该方法行保持已有的档）"
            rows.append(dict(method=label, group=group, L=L, status=status, value=val, source=src,
                             reason=reason))
            wide_row["L" + L if L != "full" else "full"] = f"{val:.4f}" if val != "" else (
                "NA" if status == "NA" else "")
        wide.append(wide_row)
    cov = pd.DataFrame(rows)
    cov.to_csv(os.path.join(a.out, "coverage.csv"), index=False, float_format="%.4f")
    pd.DataFrame(wide).to_csv(os.path.join(a.out, "ladder-all.csv"), index=False)
    miss = cov[cov["status"] == "MISSING"]
    with open(os.path.join(a.out, "todo.txt"), "w") as f:
        for r in miss.itertuples():
            f.write(f"{r.group}\t{r.method}\tL{r.L}\n")
    print(cov[cov["group"].isin(list("ABC"))].groupby(["group", "method", "status"]).size()
          .unstack(fill_value=0).to_string())
    print(f"MISSING {len(miss)} 格 → {os.path.join(a.out, 'todo.txt')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
