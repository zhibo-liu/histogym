#!/usr/bin/env bash
# 任务书 45-A：inventory.csv 里每个 PPO run 在自己的 L 上回放 sto（8 条 / 窗口，seed 0）与 det，
# 导出逐步轨迹；另导 bfs / classifier-descent 在 L2–9 的参照轨迹。CPU + mmap 特征，不占 GPU。
#   bash scripts/export_trajectories45.sh [inventory=records/2026-11-28-learned-strategies/inventory.csv] [out=results/traj45] [jobs=8]
# 回放用该 run 自己的 config.yaml（含 zoom_children / obs_cls 等训练时的 env 覆盖）；已有文件跳过。
set -uo pipefail
INV=${1:-records/2026-11-28-learned-strategies/inventory.csv}
OUT=${2:-results/traj45}
JOBS=${3:-8}
mkdir -p "$OUT"
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
cfg() { if [ -f configs/ppo_l$1.yaml ]; then echo configs/ppo_l$1.yaml; else echo configs/curve/ppo_l$1.yaml; fi; }
export -f cfg
one() {   # one <family> <L> <seed> <run> <config> <checkpoint> <out>
  local fam=$1 L=$2 seed=$3 run=$4 config=$5 ckpt=$6 out=$7
  mkdir -p "$out/$fam"
  for mode in sto det; do
    local f="$out/$fam/$run-$mode"
    [ -s "$f.jsonl" ] && [ -s "$f.csv" ] && continue
    rm -f "$f.jsonl" "$f.csv"
    python scripts/eval_model.py --config "$config" --encoder virchow2 --model "$ckpt" --split val \
      $([ $mode = sto ] && echo --stochastic || echo --deterministic) --seed 0 \
      --run "$run" --device cpu --set feature_store_mode=mmap \
      --trajectories "$f.jsonl" --out "$f.csv" > "$f.log" 2>&1 || { echo "FAIL $run $mode" >> "$out/failures.txt"; rm -f "$f.jsonl"; }
  done
  echo "done $run"
}
export -f one
python3 - "$INV" "$OUT" <<'PY' | xargs -P "$JOBS" -L 1 bash -c 'one "$@"' _ 2>&1 | tail -n 200
import csv, sys
for r in csv.DictReader(open(sys.argv[1])):
    print(r["family"], r["L"], r["seed"], r["run"], r["config"], r["checkpoint"], sys.argv[2])
PY

# 参照轨迹：bfs / classifier-descent × L2–9（L3 / 5 / 7 的 traj35 已有，但格式口径统一，这里一律重导）
mkdir -p "$OUT/ref"
refone() {   # refone <policy> <L>
  local pol=$1 L=$2 f="$OUT/ref/$1-l$2"
  [ -s "$f.jsonl" ] && [ -s "$f.csv" ] && return
  rm -f "$f.jsonl" "$f.csv"
  python scripts/run_policy.py --config "$(cfg $L)" --encoder virchow2 --policy "$pol" --split val \
    --eval_windows splits/c16-eval-windows.csv --set feature_store_mode=mmap \
    --trajectories "$f.jsonl" --out "$f.csv" > "$f.log" 2>&1 || { echo "FAIL ref $pol $L" >> "$OUT/failures.txt"; rm -f "$f.jsonl"; }
  echo "done ref $pol L$L"
}
export OUT
export -f refone
for pol in bfs classifier-descent; do for L in 2 3 4 5 6 7 8 9; do echo "$pol $L"; done; done | xargs -P "$JOBS" -L 1 bash -c 'refone "$@"' _ 2>&1 | tail -n 20
