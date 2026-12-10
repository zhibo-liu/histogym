#!/usr/bin/env bash
# 任务书 39-C（O4）：35 的隐藏层探针（scripts/run_hidden_probes.sh 的 full 行）换成 38-A 的
# tuned full 三个 seed。顺序跑，CPU；每条 ≈ 11 GB 内存。复用 results/probes35/dir-lfull.npz。
#   bash scripts/run_hidden_probes_tuned.sh [out_dir=results/probes39]
# seed 0：训好的权重 + --random_init + --shuffle_labels；seed 1、2：只跑训好的权重。
set -uo pipefail
OUT=${1:-results/probes39}
mkdir -p "$OUT"
[ -s "$OUT/dir-lfull.npz" ] || cp results/probes35/dir-lfull.npz "$OUT/dir-lfull.npz"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1
COMMON="--split_csv splits/c16.csv --data_root data/camelyon16-full --encoder virchow2 \
  --eval_windows splits/c16-eval-windows.csv --no_cv --no_pooled --fast_bfs --out_dir $OUT"
HID=pi1,pi2,vf1,vf2
run() {   # run <log 名> <args...>
  local log=$1; shift
  [ -s "$OUT/$log.done" ] && return
  python scripts/probe_features.py $COMMON "$@" 2>&1 | grep -v "collected\|Warn" | tee "$OUT/$log.log"
  [ "${PIPESTATUS[0]}" = 0 ] && date > "$OUT/$log.done"
}
for S in 0 1 2; do
  TAG=tfull-s$S
  A="--levels 7 --tag virchow2-c16-L7-$TAG --model tuned-A-lfull-s$S --layer $HID \
     --model_levels null --dir_levels null --dir_cache $OUT/dir-lfull.npz"
  run $TAG $A
  if [ $S = 0 ]; then
    run $TAG-rand $A --random_init
    run $TAG-shuf $A --shuffle_labels
  fi
done
