"""「成功率 vs tiles_observed」帕累托图（任务书 29 §5 F3，06 §15.3 F3）。

横轴 tiles_observed（对数），纵轴成功率；每档 L 一个子图（full / 7 / 5 / 3）。点来自：
  - `--refs <glob>`：run_policy 输出的 CSV（文件名 `<policy>[-<enc>]-c16val-L<L>[...].csv`，
    成功率 = success 均值，x = tiles_observed 均值，没有该列时用 tiles_viewed）；
  - `--points <csv>`：已汇总好的点（列 method, encoder, L, success, tiles_observed），
    PPO / BC / DAgger / VLM（31）从这里进；
  - `--add_human <human-summary.csv>`（任务书 33-C）：人类点画在 L=full 子图（人类从整张缩略图
    起步、没有窗口，与 start=whole 的 full 最接近）。纵轴 = reached 率（宽口径 ≥ 5× / 严口径 20×），
    横轴 = 到达即停的 tiles_observed 预算均值（`tiles_budget_*_mean`，没到达 = 整次阅片），
    取 `scope == --human_scope`（默认 S = c16 val ∩ PathoGaze）；`--human_by_class` 再按类各画一点。
  - `--add_vlm <vlm-pareto-points.csv>`（任务书 31-C）：VLM 点（`vlm_report.py` 产出，列同
    `--points`，method = `vlm-<家>@<step|jump>`）；每家一个颜色，七步接口圆点、绝对跳转菱形。
`--encoder` 只画该编码器的编码器相关点（不相关的 random / greedy / bfs 总画）。

    python scripts/plot_pareto.py --refs "records/<d>/policies/*-c16val-L*.csv" \\
        --points records/<d>/pareto-points.csv --encoder virchow2 --out <png>
"""
import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ENCODERS = ("resnet50", "gigapath-flash", "virchow2")
# 方法族 -> 颜色（固定顺序，不循环）；无编码器的参照用中性灰 + 不同形状
FAMILY_COLOR = {"exhaustive": "#2a78d6", "classifier-descent": "#eb6834",
                "surprise-scan": "#1baf7a", "abmil": "#eda100", "bc-bfs": "#e87ba4",
                "dagger-bfs": "#008300", "ppo": "#4a3aa7", "other": "#e34948",
                # v0.3.11（任务书 37-A）：两条新参照线；参数（k / b）用形状区分
                "exhaustive-level": "#00a0b0", "classifier-beam": "#8a5a2b",
                # v0.3.7（任务书 31-C）：VLM，每家一个颜色
                "vlm-qwen": "#c2185b", "vlm-deepseek": "#5d4037", "vlm-kimi": "#7b8d00",
                "vlm-minimax": "#455a64"}
PARAM_MARK = {"1": "v", "5": "o", "20": "s",
              "k1": "<", "k2": "^", "k3": ">", "b2": "P", "b4": "X", "b8": "h",
              "step": "o", "jump": "D"}
NEUTRAL = {"random": ("#6b6b6b", "x"), "greedy": ("#6b6b6b", "^"), "bfs": ("#6b6b6b", "D")}
# 人类（33）：近黑；宽口径实心星、严口径加号；按类拆时 macro / micro / itc 换形状
HUMAN_COLOR = "#111111"
HUMAN_MARK = {"5x": "*", "20x": "P"}
HUMAN_CLASS_MARK = {"macro": "s", "micro": "o", "itc": "v"}
L_ORDER = ["full", "7", "5", "3"]
L_TITLE = {"full": "L = full (whole slide)", "7": "L = 7 (8 mm)", "5": "L = 5 (2 mm)",
           "3": "L = 3 (0.5 mm)"}


def ref_points(pattern):
    rows = []
    for path in sorted(glob.glob(pattern)):
        base = os.path.basename(path)[:-4]
        if "-c16val-" not in base:
            continue
        head, rest = base.split("-c16val-")
        L = rest.split("-")[0][1:]
        L = "full" if L in ("null", "None", "full") else L
        method, enc = head, ""
        for e in ENCODERS:
            if head.endswith("-" + e):
                method, enc = head[: -len(e) - 1], e
        suffix = rest[len(rest.split("-")[0]):].lstrip("-")
        if suffix:
            method = f"{method}@{suffix.lstrip('k')}" if suffix.startswith("k") else method
        df = pd.read_csv(path)
        x = df["tiles_observed"] if "tiles_observed" in df else df["tiles_viewed"]
        rows.append({"method": method, "encoder": enc, "L": L,
                     "success": df["success"].mean(), "tiles_observed": x.mean()})
    return pd.DataFrame(rows)


def human_points(path, scope="S", by_class=False):
    """human-summary.csv（`human_metrics.py`）-> 人类点（L = full，无编码器）。"""
    h = pd.read_csv(path)
    h = h[h["scope"] == scope]
    rows = []
    sel = [("all", "all")] + ([("class", c) for c in ("macro", "micro", "itc")] if by_class else [])
    for stratum, group in sel:
        r = h[(h["stratum"] == stratum) & (h["group"] == group)]
        if r.empty:
            continue
        r = r.iloc[0]
        for tag, name in (("5x", "loose"), ("20x", "strict")):
            if group != "all" and name == "strict":
                continue          # 按类只画宽口径（论文口径）
            m = f"human@{tag}" + ("" if group == "all" else f"-{group}")
            rows.append({"method": m, "encoder": "", "L": "full",
                         "success": r[f"reached_rate_{name}"],
                         "tiles_observed": r[f"tiles_budget_{name}_mean"]})
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--refs", nargs="*", default=[])
    p.add_argument("--points", nargs="*", default=[])
    p.add_argument("--encoder", default="virchow2")
    p.add_argument("--out", required=True)
    p.add_argument("--csv", default=None, help="把画进图的点另存一份")
    p.add_argument("--add_human", default=None, help="results/human/human-summary.csv（33）")
    p.add_argument("--add_vlm", default=None, help="vlm-pareto-points.csv（31）")
    p.add_argument("--human_scope", default="S")
    p.add_argument("--human_by_class", action="store_true")
    a = p.parse_args()

    frames = [ref_points(g) for g in a.refs] + [pd.read_csv(f) for f in a.points]
    if a.add_human:
        frames.append(human_points(a.add_human, a.human_scope, a.human_by_class))
    if a.add_vlm:
        v = pd.read_csv(a.add_vlm)
        v["encoder"] = ""
        frames.append(v[["method", "encoder", "L", "success", "tiles_observed"]])
    pts = pd.concat([f for f in frames if len(f)], ignore_index=True)
    pts["L"] = pts["L"].astype(str).replace({"null": "full", "None": "full"})
    pts["encoder"] = pts["encoder"].fillna("")
    pts = pts[(pts["encoder"] == "") | (pts["encoder"] == a.encoder)]
    if a.csv:
        pts.to_csv(a.csv, index=False, float_format="%.4f")

    fig, axes = plt.subplots(1, 4, figsize=(14, 3.8), dpi=100, sharey=True)
    handles = {}
    for ax, L in zip(axes, L_ORDER):
        sub = pts[pts["L"] == L]
        for _, r in sub.iterrows():
            m = r["method"]
            fam = m.split("@")[0]
            if fam == "human":
                tag = m.split("@")[1]
                c = HUMAN_COLOR
                mk = (HUMAN_CLASS_MARK.get(tag.split("-")[1], "o") if "-" in tag
                      else HUMAN_MARK.get(tag, "*"))
            elif fam in NEUTRAL:
                c, mk = NEUTRAL[fam]
            else:
                c = FAMILY_COLOR.get(fam, FAMILY_COLOR["other"])
                mk = PARAM_MARK.get(m.split("@")[1], "o") if "@" in m else "o"
            h = ax.scatter(max(r["tiles_observed"], 1), r["success"],
                           s=(220 if mk == "*" else 110) if fam == "human" else 46, c=c, marker=mk,
                           edgecolors="white", linewidths=1.2, zorder=3)
            handles.setdefault(m, h)
        ax.set_xscale("log")
        ax.set_title(L_TITLE[L], fontsize=10)
        ax.set_xlabel("tiles_observed (log)")
        ax.set_ylim(-0.03, 1.03)
        ax.grid(alpha=0.3, which="both", lw=0.5)
    axes[0].set_ylabel("success rate (c16 val)")
    many = len(handles) > 20          # v0.3.11：条目多时缩字号，免得图例被裁
    fig.legend(list(handles.values()), list(handles.keys()), loc="center right",
               fontsize=6.5 if many else 8, frameon=False,
               **({"labelspacing": 0.25, "markerscale": 0.8} if many else {}))
    fig.suptitle(f"success vs tiles_observed (encoder-dependent points: {a.encoder})", fontsize=11)
    fig.tight_layout(rect=(0, 0, 0.86, 0.95))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    fig.savefig(a.out)
    print(f"saved {a.out} ({os.path.getsize(a.out) / 1024:.1f} KB), {len(pts)} points")


if __name__ == "__main__":
    main()
