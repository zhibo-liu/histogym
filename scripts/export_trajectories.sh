#!/usr/bin/env bash
# 任务书 35-B 步骤 1：c16 val 固定窗口上导出逐步轨迹（JSONL，格式见 eval_model.trajectory_steps）。
#   bash scripts/export_trajectories.sh [out_dir=results/traj35]
# PPO（主表 virchow2 seed 0，det 1 + sto 8 / 窗口）、dagger-bfs seed 0（det）、bfs、classifier-descent、
# random（×8）× L ∈ {3, 5, 7, full}；另加 full × gap-D-ent-lfull-s1、L7 × 主表 seed 2（专题）。
# 全部走特征 mmap + CPU（训练队列占着两块卡时也能跑）；已有的文件跳过。
set -euo pipefail
OUT=${1:-results/traj35}
mkdir -p "$OUT"
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=""
cfg() { case $1 in full) echo configs/ppo_lnull.yaml;; *) echo configs/ppo_l$1.yaml;; esac; }
zip_of() { ls runs/*-"$1"/checkpoint/*_final.zip | head -1; }
model() {   # model <run> <L> <tag> [modes...]
  local run=$1 L=$2 tag=$3; shift 3
  for mode in "$@"; do
    local f="$OUT/$tag-l$L-$mode"
    [ -s "$f.jsonl" ] && continue
    rm -f "$f.jsonl"
    python scripts/eval_model.py --config "$(cfg $L)" --encoder virchow2 --model "$(zip_of $run)" \
      --split val $([ $mode = sto ] && echo --stochastic || echo --deterministic) --seed 0 \
      --run "$run" --device cpu --set feature_store_mode=mmap \
      --trajectories "$f.jsonl" --out "$f.csv" | tail -n 2
  done
}
ref() {     # ref <policy> <L> [extra args...]
  local pol=$1 L=$2; shift 2
  local f="$OUT/$pol-l$L"
  [ -s "$f.jsonl" ] && return
  python scripts/run_policy.py --config "$(cfg $L)" --encoder virchow2 --policy "$pol" --split val \
    --eval_windows splits/c16-eval-windows.csv --set feature_store_mode=mmap \
    --trajectories "$f.jsonl" --out "$f.csv" "$@" | tail -n 3
}
for L in 3 5 7 full; do
  model main-ppo-virchow2-l$L-s0 $L ppo det sto
  model dagger-bfs-virchow2-l$L-s0 $L dagger det
  ref bfs $L
  ref classifier-descent $L
  ref random $L --repeat 8
done
model gap-D-ent-lfull-s1 full ppo-ent-s1 det sto
model main-ppo-virchow2-l7-s2 7 ppo-s2 det sto
