#!/usr/bin/env bash
# 任务书 46-A1：BC（bc-bfs，--dagger_rounds 0）与 DAgger（dagger-bfs，从 BC 起 4 轮）× virchow2 ×
# L ∈ {2, 4, 6, 8, 9} × seeds 0–2；config = configs/curve/ppo_l{L}.yaml（29 F2 的命令，只换档）。
#   bash scripts/il_ladder46.sh [jobs=4]
# 已有 .done 的同名 run 跳过（续跑）。run 名 <method>-virchow2-l<L>-s<k>，benchmark.il_groups 直接认。
set -uo pipefail
JOBS=${1:-4}
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
mkdir -p runs/logs46
one() {  # one <method> <L> <seed>
  local m=$1 L=$2 s=$3 rounds=0
  [ "$m" = dagger-bfs ] && rounds=4
  local name=$m-virchow2-l$L-s$s
  ls -d runs/20*-$name 2>/dev/null | while read d; do [ -f "$d/.done" ] && exit 7; done
  [ $? -eq 7 ] && return 0
  CUDA_VISIBLE_DEVICES=$((s % 2)) python scripts/train_bc.py --expert bfs --config configs/curve/ppo_l$L.yaml \
    --encoder virchow2 --seed $s --dagger_rounds $rounds --workers 4 --set feature_store_mode=mmap \
    --name $name > runs/logs46/$name.log 2>&1 || echo "FAIL $name" >> runs/logs46/failures.txt
  echo "done $name"
}
export -f one
for L in 2 4 6 8 9; do for m in dagger-bfs bc-bfs; do for s in 0 1 2; do echo "$m $L $s"; done; done; done \
  | xargs -P "$JOBS" -L 1 bash -c 'one "$@"' _
