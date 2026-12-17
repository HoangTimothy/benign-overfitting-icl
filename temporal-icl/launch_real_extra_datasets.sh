#!/usr/bin/env bash
set -euo pipefail
LOG=/user-data/temporal-icl/runs/real_extra_datasets.log
mkdir -p /user-data/temporal-icl/runs
exec >> "$LOG" 2>&1
echo "=== EXTRA REAL DATASETS START $(date -u +%FT%TZ) ==="

ICL_PY=/user-data/benign-overfitting-icl/.venv/bin/python
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
cd /user-data/temporal-icl

echo "--- [1/4] Exchange Rate (real_features) $(date -u +%FT%TZ) ---"
"$ICL_PY" -u run_real.py pilot \
  --dataset exchange --task-mode real_features \
  --root runs/real_exchange_features \
  --mixes 0.0 0.5 1.0 --seeds 0 1 2 \
  --steps 100000 --checkpoint-every 5000 \
  --eval-tasks 512 --eval-split test --device cuda

echo "--- [2/4] Exchange Rate (real_target: SGD) $(date -u +%FT%TZ) ---"
"$ICL_PY" -u run_real.py pilot \
  --dataset exchange --task-mode real_target \
  --root runs/real_exchange_target \
  --mixes 0.0 0.5 1.0 --seeds 0 1 2 \
  --steps 100000 --checkpoint-every 5000 \
  --eval-tasks 512 --eval-split test --device cuda

echo "--- [3/4] Jena Weather (real_features) $(date -u +%FT%TZ) ---"
"$ICL_PY" -u run_real.py pilot \
  --dataset weather --task-mode real_features \
  --root runs/real_weather_features \
  --mixes 0.0 0.5 1.0 --seeds 0 1 2 \
  --steps 100000 --checkpoint-every 5000 \
  --eval-tasks 512 --eval-split test --device cuda

echo "--- [4/4] Jena Weather (real_target: T degC) $(date -u +%FT%TZ) ---"
"$ICL_PY" -u run_real.py pilot \
  --dataset weather --task-mode real_target \
  --root runs/real_weather_target \
  --mixes 0.0 0.5 1.0 --seeds 0 1 2 \
  --steps 100000 --checkpoint-every 5000 \
  --eval-tasks 512 --eval-split test --device cuda

echo "=== EXTRA REAL DATASETS DONE $(date -u +%FT%TZ) ==="
