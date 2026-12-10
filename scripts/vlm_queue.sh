#!/usr/bin/env bash
# 任务书 31 步骤 2：一家 provider 的全部 VLM 评估，按截断优先级顺序跑（31 §4.5 #6、§6.2）：
#   七步 + 基础 prompt det（L5 → full → L7）> 跳转 det > ReAct prompt（两接口）> 小对照
#   （L3 sanity、单 tile prompt、另一种图像排布）> sto 子集（full 20 窗口 × 8、L5 30 窗口 × 8）。
# run_vlm.py 返回 3 = 费用 / token 上限到了 → 整个队列停。已跑完的 episode 续跑时跳过。
#   set -a; source ~/.config/historl/keys.env; set +a
#   bash scripts/vlm_queue.sh qwen [workers] [extras: sanity,single,layout]
set -u
P=$1
W=${2:-8}
EXTRAS=${3:-}
LOG=results/vlm/logs
mkdir -p "$LOG"
run() {
  echo "=== $(date '+%F %T') run_vlm --provider $P $*" | tee -a "$LOG/$P-queue.log"
  python scripts/run_vlm.py --provider "$P" --workers "$W" "$@" >> "$LOG/$P-queue.log" 2>&1
  rc=$?
  if [ $rc -eq 3 ]; then echo "=== budget reached, queue stops" | tee -a "$LOG/$P-queue.log"; exit 3; fi
  if [ $rc -ne 0 ]; then echo "=== rc $rc (continuing)" | tee -a "$LOG/$P-queue.log"; fi
}
for L in 5 full 7; do run --levels $L --interface step --prompt navigate-7; done
for L in 5 full 7; do run --levels $L --interface jump --prompt navigate-7; done
for I in step jump; do for L in 5 full 7; do run --levels $L --interface $I --prompt navigate-7-react; done; done
case ",$EXTRAS," in *,sanity,*) run --levels 3 --limit 10 --interface step --prompt navigate-7 --tag sanity;; esac
case ",$EXTRAS," in *,single,*) run --levels 5 --interface step --prompt navigate-1;; esac
case ",$EXTRAS," in *,layout,*) run --levels 5 --interface step --prompt navigate-7 --layout separate;; esac
# sto 子集：det 三档成功率均值最高的一组（接口 × prompt）
BEST=$(python scripts/vlm_report.py --best "$P")
echo "=== best det combo for $P: $BEST" | tee -a "$LOG/$P-queue.log"
set -- $BEST
run --levels full --subset 20 --repeat 8 --temperature 1 --interface "$1" --prompt "$2"
run --levels 5 --subset 30 --repeat 8 --temperature 1 --interface "$1" --prompt "$2"
echo "=== $(date '+%F %T') queue done" | tee -a "$LOG/$P-queue.log"
