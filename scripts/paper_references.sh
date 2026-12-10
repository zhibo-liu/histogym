#!/usr/bin/env bash
# 任务书 37-A：两条新参照线 exhaustive-level（k ∈ {1,2,3}）与 classifier-beam（b ∈ {2,4,8}），
# virchow2 × L ∈ {3, 5, 7, full} × {c16 val, c17-eval}；c17-eval 另补 classifier-descent（= 束宽 1 的对照）。
#   tmux new -d -s 37-A 'bash scripts/paper_references.sh > runs/logs37/refs.log 2>&1'
# 纯 CPU；已有的输出跳过（可续跑）；JOBS 路并行。逐 episode CSV 在 $REP/policies/，
# c16 val 的逐步轨迹在 results/traj37/（不进仓库）。汇总：scripts/paper_references_collect.py。
set -euo pipefail
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=""
REP=${REPORT_DIR:-records/2026-10-14-paper-gaps}
OUT=$REP/policies
JOBS=${JOBS:-6}
mkdir -p "$OUT" results/traj37 runs/logs37

one() {  # one <set> <L> <policy> <tag> [extra args...]
  local set=$1 L=$2 policy=$3 tag=$4; shift 4
  local cfg=configs/ppo_l$L.yaml
  local out="$OUT/$policy-virchow2-$set-L$L$tag.csv"
  [ -f "$out" ] && return 0
  local ds=(--eval_windows splits/c16-eval-windows.csv
            --trajectories "results/traj37/$policy-virchow2-$set-L$L$tag.jsonl")
  [ "$set" = c17eval ] && ds=(--data_root data/camelyon17-eval --split_csv splits/c17-eval.csv
                              --eval_windows splits/c17-eval-eval-windows.csv)
  python scripts/run_policy.py --config "$cfg" --encoder virchow2 --policy "$policy" --split val \
    --set feature_store_mode=mmap "${ds[@]}" --out "$out.tmp" "$@" | tail -n 2
  mv "$out.tmp" "$out"
}

for set in c16val c17eval; do
  for L in 3 5 7 null; do
    for k in 1 2 3; do one $set $L exhaustive-level -k$k --k $k & 
      while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do sleep 2; done; done
    for b in 2 4 8; do one $set $L classifier-beam -b$b --beam $b &
      while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do sleep 2; done; done
    if [ "$set" = c17eval ]; then one $set $L classifier-descent "" &
      while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do sleep 2; done; fi
  done
done
wait
echo "[paper_references] all done"
