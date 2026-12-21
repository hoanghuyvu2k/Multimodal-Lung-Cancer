#!/bin/bash
# Jupyter kernel "Python 3.8 (reference)": starts ipykernel in the reference environment. Registered by setup_ref_env.sh.
# Argument: the connection file (a Windows path is converted when the kernel is started from Windows through WSL).
set -e
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CONN="$1"
case "$CONN" in [A-Za-z]:*) CONN=$(wslpath -u "$CONN");; esac
export PYTHONIOENCODING=utf-8 OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-4}
export ATTN_CACHE_DIR=${ATTN_CACHE_DIR:-$REPO/.cache}
PY38_HOME=${PY38_HOME:-$REPO/.env/py38}
cd "$REPO"
exec "$PY38_HOME/python/bin/python3.8" -m ipykernel_launcher -f "$CONN"
