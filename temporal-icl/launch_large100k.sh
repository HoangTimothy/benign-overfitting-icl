#!/usr/bin/env bash
set -uo pipefail
cd /user-data/temporal-icl || exit 2
mkdir -p runs/large100k
export WANDB_PROJECT=temporal-icl
export WANDB_MODE=offline
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TMPDIR=/user-data/temporal-icl/tmp
mkdir -p "$TMPDIR"
echo "START $(date -u +%FT%TZ)" | tee -a runs/large100k/launch.log
/user-data/benign-overfitting-icl/.venv/bin/python -u run.py pilot \
  --root runs/large100k --steps 100000 --seeds 0 1 2 \
  --device cuda --deadline-seconds 43200 \
  2>&1 | tee -a runs/large100k/launch.log
status=${PIPESTATUS[0]}
echo "END $(date -u +%FT%TZ) status=$status" | tee -a runs/large100k/launch.log
exit "$status"
