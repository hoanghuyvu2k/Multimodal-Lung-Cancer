#!/bin/bash
# Run a Python script in the REFERENCE ENVIRONMENT (Linux, Python 3.8.15, torch 1.8.1+cpu, scikit-learn 0.24.2, ...).
# Usage, from the repository root:
#   bash experiments/reference_env/run_ref.sh experiments/<dir>/<script>.py [args]
# The interpreter is taken from $PY38_HOME (default: ./.env/py38, created by setup_ref_env.sh).
set -e
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export MPLBACKEND=Agg PYTHONIOENCODING=utf-8
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-4}
export ATTN_CACHE_DIR=${ATTN_CACHE_DIR:-$REPO/.cache}
mkdir -p "$ATTN_CACHE_DIR"
PY38_HOME=${PY38_HOME:-$REPO/.env/py38}
cd "$REPO"
export PYTHONPATH="$REPO:$REPO/experiments"
exec "$PY38_HOME/python/bin/python3.8" "$@"
