#!/usr/bin/env bash
set -euo pipefail
cd /user-data/temporal-icl
mkdir -p runs/mix200k runs/mix200k/heldout
export WANDB_PROJECT=temporal-icl
export WANDB_MODE=offline
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TMPDIR=/user-data/temporal-icl/tmp
mkdir -p "$TMPDIR"
echo "START $(date -u +%FT%TZ)" | tee -a runs/mix200k/launch.log
trap 'status=$?; echo "END $(date -u +%FT%TZ) status=$status" | tee -a runs/mix200k/launch.log' EXIT

for seed in 0 1 2; do
  for mix in 0.1 0.5; do
    name="rho-0.9_a-0.9_mix-${mix}_seed-${seed}"
    run="runs/mix200k/$name"
    extra=()
    if [[ -f "$run/config.json" ]]; then extra=(--resume); fi
    echo "TRAIN $name $(date -u +%FT%TZ)" | tee -a runs/mix200k/launch.log
    /user-data/benign-overfitting-icl/.venv/bin/python -u run.py train \
      --output "$run" --rho 0.9 --coupling 0.9 --mix-independent "$mix" \
      --seed "$seed" --steps 200000 --device cuda --deadline-seconds 43200 \
      "${extra[@]}" 2>&1 | tee -a runs/mix200k/launch.log
  done
done
echo "TRAIN_COMPLETE $(date -u +%FT%TZ)" | tee -a runs/mix200k/launch.log

for seed in 0 1 2; do
  for mix in 0.1 0.5; do
    name="rho-0.9_a-0.9_mix-${mix}_seed-${seed}"
    for eval_seed in 2000003 2000004; do
      echo "EVAL $name seed=$eval_seed $(date -u +%FT%TZ)" | tee -a runs/mix200k/launch.log
      /user-data/benign-overfitting-icl/.venv/bin/python -u evaluate_selected.py \
        --run "runs/mix200k/$name" \
        --output "runs/mix200k/heldout/$name/eval-${eval_seed}" \
        --eval-seed "$eval_seed" --eval-tasks 1024 \
        --steps 50000 100000 150000 200000 --device cuda \
        2>&1 | tee -a runs/mix200k/launch.log
    done
  done
done
echo "EVAL_COMPLETE $(date -u +%FT%TZ)" | tee -a runs/mix200k/launch.log
