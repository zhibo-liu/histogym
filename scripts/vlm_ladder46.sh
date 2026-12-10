#!/usr/bin/env bash
# 任务书 46-A2：VLM 一家 × L ∈ {2, 4, 6, 8, 9}（七步接口 + navigate-7、det、temperature 0、一条 / 窗口，
# 与 45-C1 的 L3 同设置；deepseek = montage、qwen = separate 是 run_vlm 的 provider 默认）。
# 本批美元上限 = 启动时 results/vlm-cost.csv 里该家的累计 + CAP_NEW（默认 15）；run_vlm 返回 3 =
# 到上限 → 剩余档记 NA。已跑完的 episode 续跑时跳过。
#   bash scripts/vlm_ladder46.sh deepseek [workers] [cap_new]
set -u
P=$1; W=${2:-8}; CAP_NEW=${3:-15}
set -a; source ~/.config/historl/keys.env; set +a
PU=$(echo "$P" | tr a-z A-Z)
BASE=$(python - "$P" <<'PY'
import csv, sys
for r in csv.DictReader(open("results/vlm-cost.csv")):
    if r["provider"] == sys.argv[1]:
        print(r["usd_est"])
PY
)
CAP=$(python -c "print(round(float('$BASE') + float('$CAP_NEW'), 3))")
export VLM_${PU}_CAP_USD=$CAP
LOG=results/vlm/logs; mkdir -p "$LOG"
echo "=== $(date '+%F %T') $P start usd=$BASE cap=$CAP" | tee -a "$LOG/$P-ladder46.log"
for L in 2 4 6 8 9; do
  echo "=== $(date '+%F %T') L$L" | tee -a "$LOG/$P-ladder46.log"
  python scripts/run_vlm.py --provider "$P" --workers "$W" --levels $L --interface step --prompt navigate-7 >> "$LOG/$P-ladder46.log" 2>&1
  rc=$?
  if [ $rc -eq 3 ]; then echo "=== cap reached at L$L, stop" | tee -a "$LOG/$P-ladder46.log"; exit 3; fi
  [ $rc -ne 0 ] && echo "=== rc $rc at L$L (continuing)" | tee -a "$LOG/$P-ladder46.log"
done
echo "=== $(date '+%F %T') $P done" | tee -a "$LOG/$P-ladder46.log"
