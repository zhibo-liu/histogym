#!/usr/bin/env bash
# 任务书 36-F：PANDA 的四条参照（random ×8 / bfs / classifier-descent / dagger-bfs），GPU 1。
#   tmux new -d -s 36-refs 'bash scripts/panda_references.sh > runs/logs36/refs.log 2>&1'
# PHASE=cpu 只跑 random / bfs（不要特征缓存，可在提特征期间跑）；PHASE=feat 只跑要缓存的；默认都跑。
# 已有的输出跳过（可续跑）。逐 episode CSV 在 results/policies-panda/，汇总由
# scripts/plot_second_organ.py 写 results/references-panda.csv。
set -euo pipefail
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-1}
OUT=results/policies-panda
REP=${REPORT_DIR:-records/2026-10-13-panda-subset}
LEVELS=${LEVELS:-"3 4 5 6 null"}
PHASE=${PHASE:-all}
mkdir -p "$OUT" "$REP/tables" results/classifiers-panda

if [ "$PHASE" != cpu ] && [ ! -f results/classifiers-panda/virchow2-subtree-pooled.pkl ]; then
  python scripts/train_classifiers.py --encoder virchow2 --split_csv splits/panda.csv \
    --data_root data/panda-500 --feature_root ~/data/features/historl-panda \
    --target_offset 0 --tau_by_class "lo=0.1,mid=0.5,hi=0.5" \
    --out results/classifiers-panda --csv "$REP/tables/classifiers-panda-virchow2.csv"
fi

for L in $LEVELS; do
  cfg=configs/panda/ppo_l$L.yaml
  run() {  # run <policy> <outfile> [extra args...]
    local policy=$1 out=$2; shift 2
    [ -f "$out" ] || python scripts/run_policy.py --config "$cfg" --policy "$policy" \
      --split val --eval_windows splits/panda-eval-windows.csv --out "$out" "$@" | tail -n 2
  }
  if [ "$PHASE" != feat ]; then
    run random "$OUT/random-pandaval-L$L.csv" --repeat 8 --obs_mode pixel
    run bfs "$OUT/bfs-pandaval-L$L.csv" --obs_mode pixel --bfs_max_states 2000000
  fi
  if [ "$PHASE" != cpu ]; then
    run classifier-descent "$OUT/classifier-descent-virchow2-pandaval-L$L.csv" \
      --encoder virchow2 --cls_root results/classifiers-panda
  fi
done
[ "$PHASE" = cpu ] && { echo "[panda_references] cpu phase done"; exit 0; }

for L in $LEVELS; do
  name=dagger-bfs-panda-l${L/null/full}-s0
  if ! ls -d runs/*-"$name"/.done >/dev/null 2>&1; then
    python scripts/train_bc.py --expert bfs --dagger_rounds 4 --config configs/panda/ppo_l$L.yaml \
      --encoder virchow2 --seed 0 --name "$name" | tail -n 5
  fi
done
echo "[panda_references] all done"
