#!/bin/bash
# Build the environment for the time-dependent AUC: standalone Python 3.12 + scikit-survival 0.28 (it does not install
# next to scikit-learn 0.24 of the reference environment).
# Usage (Linux or WSL2), from the repository root:  bash experiments/reference_env/setup_sksurv_env.sh
# Installs into $SKSURV_HOME (default: ./.env/sksurv).
set -e
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SK=${SKSURV_HOME:-$REPO/.env/sksurv}
TMP=$(mktemp -d)
export PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_ROOT_USER_ACTION=ignore
if [ ! -x $SK/python/bin/python3.12 ]; then
  mkdir -p $SK
  curl -sL -o $TMP/py312.tar.gz "https://github.com/astral-sh/python-build-standalone/releases/download/20250317/cpython-3.12.9%2B20250317-x86_64-unknown-linux-gnu-install_only.tar.gz"
  tar -xzf $TMP/py312.tar.gz -C $SK && rm -f $TMP/py312.tar.gz
fi
$SK/python/bin/python3.12 -m pip install -q --no-cache-dir -r $REPO/experiments/reference_env/requirements_sksurv.txt
$SK/python/bin/python3.12 -c "import sys,sksurv,numpy,pandas;print('OK',sys.version.split()[0],'scikit-survival',sksurv.__version__,'numpy',numpy.__version__,'pandas',pandas.__version__)"
