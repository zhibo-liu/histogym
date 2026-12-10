#!/usr/bin/env bash
# 任务书 35-E：策略 / 价值隐藏层探针的全部调用（顺序跑，CPU；每条 ≈ 11 GB 内存）。
#   bash scripts/run_hidden_probes.sh [out_dir=results/probes35]
# 编码器基线（enc）：L=5 的表 1 / 表 2 直接用 27 的 probe-virchow2-c16.csv（同一批 tile、同一个 rng）；
# L=7 的表 1 / 表 2 与 full 的表 2 在这里重算（--layer enc）。
# 每个模型三遍：训好的权重、--random_init（同结构随机 MLP）、--shuffle_labels（打乱训练标签）。
set -uo pipefail
OUT=${1:-results/probes35}
mkdir -p "$OUT"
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
# 编码器基线
run enc-l7    --levels 7 --tag virchow2-c16-L7 --dir_cache $OUT/dir-l7.npz
run enc-lfull --levels 7 --tag virchow2-c16-Lfull --skip_tile --dir_levels null --dir_cache $OUT/dir-lfull.npz
run enc-l5dir --levels 5 --tag virchow2-c16-L5 --skip_tile --dir_cache $OUT/dir-l5.npz
for spec in "5 main-ppo-virchow2-l5-s0 m5 5 l5" "7 main-ppo-virchow2-l7-s0 m7 7 l7" \
            "7 main-ppo-virchow2-lfull-s0 mfull null lfull"; do
  set -- $spec
  L=$1; MODEL=$2; TAG=$3; ML=$4; DC=$5
  A="--levels $L --tag virchow2-c16-L$L-$TAG --model $MODEL --layer $HID --model_levels $ML \
     --dir_levels $ML --dir_cache $OUT/dir-$DC.npz"
  run $TAG $A
  run $TAG-rand $A --random_init
  run $TAG-shuf $A --shuffle_labels
done
