#!/usr/bin/env bash
set -euo pipefail
cd /user-data/temporal-icl
mkdir -p runs/large400k
while tmux has-session -t temporal-icl-heldout 2>/dev/null; do
  sleep 20
done
completed=$(find runs/heldout200k -name 'metrics-*.npz' | wc -l)
if [[ "$completed" -ne 48 ]] || ! grep -q 'status=0' runs/heldout200k/launch.log; then
  echo "ABORT $(date -u +%FT%TZ): heldout incomplete ($completed/48)" | tee -a runs/large400k/launch.log
  exit 3
fi
export WANDB_PROJECT=temporal-icl
export WANDB_MODE=offline
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TMPDIR=/user-data/temporal-icl/tmp
mkdir -p "$TMPDIR"
echo "START $(date -u +%FT%TZ)" | tee -a runs/large400k/launch.log
trap 'status=$?; echo "END $(date -u +%FT%TZ) status=$status" | tee -a runs/large400k/launch.log' EXIT
for seed in 0 1 2; do
  for coupling in 0 0.9; do
    name="rho-0.9_a-${coupling}_seed-${seed}"
    parent="runs/large200k/$name"
    child="runs/large400k/$name"
    /user-data/benign-overfitting-icl/.venv/bin/python stage_extension.py \
      "$parent" "$child" --steps 400000 | tee -a runs/large400k/launch.log
    /user-data/benign-overfitting-icl/.venv/bin/python -u run.py train \
      --output "$child" --rho 0.9 --coupling "$coupling" --seed "$seed" \
      --steps 400000 --device cuda --deadline-seconds 43200 --resume \
      2>&1 | tee -a runs/large400k/launch.log
  done
done
