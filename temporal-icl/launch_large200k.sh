#!/usr/bin/env bash
set -euo pipefail
cd /user-data/temporal-icl || exit 2
mkdir -p runs/large200k
while tmux has-session -t temporal-icl-large100k 2>/dev/null; do
  sleep 20
done
completed=$(find runs/large100k -name metrics-00100000.npz | wc -l)
if [[ "$completed" -ne 12 ]] || ! grep -q 'status=0' runs/large100k/launch.log; then
  echo "ABORT $(date -u +%FT%TZ): large100k incomplete ($completed/12)" | tee -a runs/large200k/launch.log
  exit 3
fi
export WANDB_PROJECT=temporal-icl
export WANDB_MODE=offline
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TMPDIR=/user-data/temporal-icl/tmp
mkdir -p "$TMPDIR"
echo "START $(date -u +%FT%TZ)" | tee -a runs/large200k/launch.log
trap 'status=$?; echo "END $(date -u +%FT%TZ) status=$status" | tee -a runs/large200k/launch.log' EXIT
for seed in 0 1 2; do
  for arm in '0 0' '0.9 0' '0 0.9' '0.9 0.9'; do
    read -r rho coupling <<< "$arm"
    name="rho-${rho}_a-${coupling}_seed-${seed}"
    parent="runs/large100k/$name"
    child="runs/large200k/$name"
    /user-data/benign-overfitting-icl/.venv/bin/python stage_extension.py \
      "$parent" "$child" --steps 200000 | tee -a runs/large200k/launch.log
    /user-data/benign-overfitting-icl/.venv/bin/python -u run.py train \
      --output "$child" --rho "$rho" --coupling "$coupling" --seed "$seed" \
      --steps 200000 --device cuda --deadline-seconds 43200 --resume \
      2>&1 | tee -a runs/large200k/launch.log
  done
done
