#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export UV_CACHE_DIR=/user-data/.cache/uv
export UV_PYTHON_INSTALL_DIR=/user-data/.local/share/uv/python
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 MPLBACKEND=Agg
workers="${1:-2}"
if tmux has-session -t icl-pool 2>/dev/null; then
    echo "icl-pool already exists; inspect experiments/pool_sweep/status.json"
    exit 0
fi
test -f experiments/pool_sweep/manifest.json
project_dir="$(pwd)"
tmux new-session -d -s icl-pool "cd '$project_dir' && .venv/bin/python scripts/pool_sweep.py run --root experiments/pool_sweep --workers '$workers' --deadline 2026-11-29T18:00:00+07:00 > experiments/pool_sweep/scheduler.log 2>&1"
echo "Started tmux session icl-pool with $workers workers"
