#!/usr/bin/env bash
# 任务书 45-C3：免训练参照方法在 L ∈ {2, 4, 6, 8, 9} 的成功率（参数与 29 / 30 / 37-A 的 L3 / 5 / 7 相同）。
#   bash scripts/refs_ladder45.sh [out=results/refs45] [jobs=6]
# 方法：classifier-descent、classifier-beam b2 / b8、exhaustive-level k2、surprise-scan（λ = 2）、
# abmil top-5（均 virchow2）+ exhaustive（逐块打分，gigapath-flash）。纯 CPU；已有输出跳过。
# 文件名 <policy>-<enc>-c16val-L<L>[-k<k>|-b<b>].csv，paper_stats.py --refs 直接认。
set -uo pipefail
OUT=${1:-results/refs45}
JOBS=${2:-6}
mkdir -p "$OUT/policies" "$OUT/logs"
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
one() {  # one <out> <L> <policy> <enc> <tag> [extra...]
  local out=$1 L=$2 pol=$3 enc=$4 tag=$5; shift 5
  local f="$out/policies/$pol-$enc-c16val-L$L$tag.csv"
  [ -s "$f" ] && return 0
  local mm=(--set feature_store_mode=mmap)
  [ "$enc" != virchow2 ] && mm=()    # gigapath-flash 没有 mmap 的 npy 缓存，走默认的内存模式
  python scripts/run_policy.py --config configs/curve/ppo_l$L.yaml --encoder $enc --policy $pol --split val \
    --eval_windows splits/c16-eval-windows.csv "${mm[@]}" "$@" \
    --out "$f.tmp" > "$out/logs/$pol-$enc-L$L$tag.log" 2>&1 \
    && mv "$f.tmp" "$f" || echo "FAIL $pol $enc L$L$tag" >> "$out/failures.txt"
  echo "done $pol L$L$tag"
}
export -f one
for L in 2 4 6 8 9; do
  echo "$OUT $L classifier-descent virchow2 ''"
  echo "$OUT $L classifier-beam virchow2 -b2 --beam 2"
  echo "$OUT $L classifier-beam virchow2 -b8 --beam 8"
  echo "$OUT $L exhaustive-level virchow2 -k2 --k 2"
  echo "$OUT $L surprise-scan virchow2 '' --lam 2"
  echo "$OUT $L abmil virchow2 -k5 --k 5 --abmil_model results/abmil/virchow2-abmil.pt"
  echo "$OUT $L exhaustive gigapath-flash ''"
done | xargs -P "$JOBS" -L 1 bash -c 'one "$@"' _ 2>&1 | tail -n 100
