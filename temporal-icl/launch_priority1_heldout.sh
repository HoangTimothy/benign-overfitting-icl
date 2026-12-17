#!/usr/bin/env bash
set -euo pipefail
cd /user-data/temporal-icl
mkdir -p runs/heldout200k
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
echo "START $(date -u +%FT%TZ)" | tee -a runs/heldout200k/launch.log
trap 'status=$?; echo "END $(date -u +%FT%TZ) status=$status" | tee -a runs/heldout200k/launch.log' EXIT
for seed in 0 1 2; do
  for coupling in 0 0.9; do
    name="rho-0.9_a-${coupling}_seed-${seed}"
    for eval_seed in 2000003 2000004; do
      /user-data/benign-overfitting-icl/.venv/bin/python -u evaluate_selected.py \
        --run "runs/large200k/$name" \
        --output "runs/heldout200k/$name/eval-${eval_seed}" \
        --eval-seed "$eval_seed" --eval-tasks 1024 \
        --steps 50000 100000 150000 200000 --device cuda \
        2>&1 | tee -a runs/heldout200k/launch.log
    done
  done
done
