#!/usr/bin/env bash
# 任务书 37-C：子格探针的全部调用（CPU；模型 / 档位与 35-E 的 run_hidden_probes.sh 相同）。
#   bash scripts/run_child_probes.sh [out_dir=results/probes37]
# 每个模型三遍：训好的权重（enc + 四个隐藏层）、--random_init、--shuffle_labels（enc + 四层）。
set -uo pipefail
OUT=${1:-results/probes37}
mkdir -p "$OUT"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1
COMMON="--split_csv splits/c16.csv --data_root data/camelyon16-full --encoder virchow2 \
  --question child --out_dir $OUT"
HID=pi1,pi2,vf1,vf2
run() {
  local log=$1; shift
  [ -s "$OUT/$log.done" ] && return
  python scripts/probe_features.py $COMMON "$@" 2>&1 | grep -v "collected\|Warn" > "$OUT/$log.log"
  [ "${PIPESTATUS[0]}" = 0 ] && date > "$OUT/$log.done"
}
for spec in "5 main-ppo-virchow2-l5-s0 m5 5" "7 main-ppo-virchow2-l7-s0 m7 7" \
            "7 main-ppo-virchow2-lfull-s0 mfull null"; do
  set -- $spec
  L=$1; MODEL=$2; TAG=$3; ML=$4
  A="--levels $L --tag virchow2-c16-L$L-$TAG --model $MODEL --model_levels $ML"
  run $TAG $A --layer enc,$HID &
  run $TAG-rand $A --layer $HID --random_init &
  run $TAG-shuf $A --layer enc,$HID --shuffle_labels &
  wait
done
# 汇总成一张表（列同 35 的 probes/probe-layers.csv）
REP=${REPORT_DIR:-records/2026-10-14-paper-gaps}
python - "$OUT" "$REP/probe-child.csv" <<'PY'
import glob, sys
import pandas as pd
df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(sys.argv[1] + "/probe-child-*.csv"))],
               ignore_index=True)
df.to_csv(sys.argv[2], index=False, float_format="%.4f")
print("wrote", sys.argv[2], len(df), "rows")
PY
echo "[run_child_probes] all done"
