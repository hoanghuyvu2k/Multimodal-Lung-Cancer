#!/bin/bash
# Build the reference environment: standalone Python 3.8.15 + the 2021 package versions used for all results.
# Usage (Linux or WSL2), from the repository root:  bash experiments/reference_env/setup_ref_env.sh
# Installs into $PY38_HOME (default: ./.env/py38).
set -e
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SA=${PY38_HOME:-$REPO/.env/py38}
TMP=$(mktemp -d)
export PIP_DISABLE_PIP_VERSION_CHECK=1
if [ ! -x $SA/python/bin/python3.8 ]; then
  mkdir -p $SA
  curl -sL -o $TMP/py38.tar.gz "https://github.com/astral-sh/python-build-standalone/releases/download/20221106/cpython-3.8.15%2B20221106-x86_64-unknown-linux-gnu-install_only.tar.gz"
  tar -xzf $TMP/py38.tar.gz -C $SA && rm -f $TMP/py38.tar.gz
fi
$SA/python/bin/python3.8 --version
V=$SA/python
PIP="$V/bin/python3.8 -m pip"
$PIP install -q --no-cache-dir -U "pip<24.1" "setuptools<66" wheel
$PIP install -q --no-cache-dir -r $REPO/experiments/reference_env/requirements_ref.txt   # exact versions; newer Pillow breaks numpy 1.20
$PIP install -q --no-cache-dir torch==1.8.1+cpu -f https://download.pytorch.org/whl/torch_stable.html
MPLBACKEND=Agg $V/bin/python3.8 -c "import sys,numpy,scipy,sklearn,pandas,torch,lifelines,matplotlib.pyplot,seaborn,pyarrow,statannotations.Annotator;print('OK',sys.version.split()[0],'torch',torch.__version__,'sklearn',sklearn.__version__,'numpy',numpy.__version__,'scipy',scipy.__version__,'pandas',pandas.__version__,'lifelines',lifelines.__version__)"
