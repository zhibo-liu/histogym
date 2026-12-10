#!/usr/bin/env bash
# 任务书 46-D：对本书全部新 run 做离线评估（benchmark --collect）与切片聚类 CI（paper_stats --cluster slide），
# 只取新格子写进 <out>/fill-ladder-cluster.csv（列同 paper-ci-curve-cluster.csv）。
#   bash scripts/fill_ladder_stats.sh records/<date>-fill-ladder
set -uo pipefail
OUT=$1
mkdir -p "$OUT" results/fill46
for g in fill-cls fill-z4 fill-z4cls fill-rl; do
  python scripts/benchmark.py --grid configs/benchmark-$g.yaml --collect --workers ${WORKERS:-6} > results/fill46/collect-$g.log 2>&1
done
SPECS=()
for L in 2 4 6 8 9; do
  SPECS+=("ppo-tuned-cls|$L|0.0|cls-A-l$L-s{seed}|0,1,2")
  SPECS+=("dqn|$L|0.0|main-dqn-virchow2-l$L-s{seed}|0,1,2")
  SPECS+=("rppo|$L|0.0|main-rppo-virchow2-l$L-s{seed}|0,1,2")
  SPECS+=("qrdqn|$L|0.0|main-qrdqn-gigapath-flash-l$L-s{seed}|0,1,2")
done
for L in 2 3 4 6 8 9; do
  SPECS+=("ppo-tuned-z4|$L|0.0|close-C-z4-l$L-s{seed}|0,1,2")
  SPECS+=("ppo-tuned-z4-cls|$L|0.0|z4cls-A-l$L-s{seed}|0,1,2")
done
python scripts/paper_stats.py --cluster slide --out results/fill46 --tail_curve "${SPECS[@]}" > results/fill46/paper_stats.log 2>&1
python - "$OUT" <<'PY'
import sys, pandas as pd
out = sys.argv[1]
c = pd.read_csv("results/fill46/paper-ci-curve-cluster.csv", dtype={"L": str})
m = pd.read_csv("results/fill46/paper-ci-main-cluster.csv", dtype={"L": str})
new = ["ppo-tuned-cls", "dqn", "rppo", "qrdqn", "ppo-tuned-z4", "ppo-tuned-z4-cls"]
a = c[c["method"].isin(new)].copy()
a.loc[a["method"] == "qrdqn", "encoder"] = "gigapath-flash"
b = m[m["method"].isin(["bc-bfs", "dagger-bfs"]) & (m["encoder"] == "virchow2")
      & m["L"].isin(["2", "4", "6", "8", "9"])]
x = pd.concat([b, a], ignore_index=True)
x = x[x["mode"].isin(["sto", "det"])]
x.to_csv(f"{out}/fill-ladder-cluster.csv", index=False, float_format="%.4f")
print(x.groupby(["method", "mode"]).size())
PY
