#!/bin/bash
# Build the environment of TabPFN-TS with TabPFN-3.5 (.tabpfn35_venv), from the repository root, on a machine
# with internet access:
#
#   TORCH_BACKEND=cu128 bash slurm/setup_tabpfn3_env.sh 3.5    # NVIDIA GPU, CUDA 12.8 (as in the paper)
#   bash slurm/setup_tabpfn3_env.sh 3.5                        # CPU-only torch (slow)
#
# Steps: uv -> .tabpfn35_venv (Python 3.11) -> the versions of requirements-tabpfn35.txt (torch 2.9.1,
# tabpfn 10.0.0, tabpfn-time-series 1.4.0, numpy, pandas, gluonts) -> resolved versions written to
# requirements-tabpfn35-resolved.txt -> one real forecast with and without covariates. The TabPFN-3.5
# checkpoint (tabpfn-v3.5-20260909.safetensors, the default of tabpfn 10.0.0) is downloaded by tabpfn on the
# first forecast: accept the licence of Prior Labs at https://ux.priorlabs.ai and log in to Hugging Face
# (HF_TOKEN) first. It does not touch .venv and changes nothing in results/.
# Without the argument 3.5 the script builds the older TabPFN-3 environment (.tabpfn3_venv), which the
# paper does not use.
set -eo pipefail
cd "$(dirname "$0")/.."   # repo root

TORCH_BACKEND="${TORCH_BACKEND:-cpu}"
if [ "${1:-}" = 3.5 ]; then
    VER="$(grep -oP 'TABPFN35_TPTS_VERSION = "\K[0-9.]+' forecasting/models/ext_settings.py)"
    VENV="$(grep -oP 'TABPFN35_VENV = "\K[^"]+' forecasting/models/ext_settings.py)"
    [ -n "$VER" ] && [ -n "$VENV" ] || { echo "FAILED: TabPFN-3.5 settings not found in forecasting/models/ext_settings.py"; exit 1; }
    [ -x .venv/bin/python ] || { echo "FAILED: .venv (main environment) is missing"; exit 1; }
    export PATH="$HOME/.local/bin:$PATH"
    command -v uv >/dev/null 2>&1 || { curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH="$HOME/.local/bin:$PATH"; }
    echo "== creating $VENV (Python 3.11): torch 2.9.1 ($TORCH_BACKEND) + tabpfn-time-series==$VER"
    rm -rf "$VENV"
    uv venv --seed --python 3.11 "$VENV"
    uv pip install --python "$VENV/bin/python" --torch-backend "$TORCH_BACKEND" "torch==2.9.1"
    uv pip install --python "$VENV/bin/python" --torch-backend "$TORCH_BACKEND" -r requirements-tabpfn35.txt
    "$VENV/bin/python" -c "import tabpfn_time_series as t, importlib.metadata as m; assert m.version('tabpfn_time_series') == '$VER', m.version('tabpfn_time_series')"
    "$VENV/bin/python" -m pip freeze 2>/dev/null | grep -iE "^(torch|numpy|pandas|tabpfn|gluonts)" | tee requirements-tabpfn35-resolved.txt || true
    echo "== real forecasts, released and corrected calendar encoding (downloads the TabPFN-3.5 checkpoint on the first call)"
    .venv/bin/python forecasting/testing/ext_check_server.py --groups tabpfn35 --repeat 1
    echo; echo "ALL CHECKS PASSED."
    exit 0
fi
CKPT="$(grep -oP 'TABPFN3_CKPT = "\K[^"]+' forecasting/models/ext_settings.py)"
VER="$(grep -oP 'TABPFN3_TPTS_VERSION = "\K[0-9.]+' forecasting/models/ext_settings.py)"
CACHE="$(grep -oP 'TABPFN3_CACHE_DIR = "\K[^"]+' forecasting/models/ext_settings.py)"
[ -n "$CKPT" ] && [ -n "$VER" ] && [ -n "$CACHE" ] || { echo "FAILED: could not read the settings from forecasting/models/ext_settings.py"; exit 1; }
[ -x .venv/bin/python ] || { echo "FAILED: .venv (main environment) is missing; the check below runs the experiment code with it"; exit 1; }

export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
    echo "== installing uv"
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi

echo "== creating .tabpfn3_venv (Python 3.11)"
rm -rf .tabpfn3_venv
uv venv --seed --python 3.11 .tabpfn3_venv

echo "== installing torch 2.9.1 ($TORCH_BACKEND)"
uv pip install --python .tabpfn3_venv/bin/python --torch-backend "$TORCH_BACKEND" "torch==2.9.1"

echo "== installing tabpfn-time-series==$VER (and tabpfn >= 8)"
uv pip install --python .tabpfn3_venv/bin/python --torch-backend "$TORCH_BACKEND" \
    "tabpfn-time-series==${VER}" "pandas" "numpy"

echo "== resolved versions"
.tabpfn3_venv/bin/python -m pip freeze 2>/dev/null | grep -iE "^(torch|numpy|pandas|tabpfn)" | tee requirements-tabpfn3-resolved.txt || true

echo "== checkpoint $CKPT"
mkdir -p "$CACHE"
if [ ! -f "$CACHE/$CKPT" ]; then
    FOUND="$(find . "$HOME" -maxdepth 4 -name "$CKPT" -not -path "./$CACHE/*" 2>/dev/null | head -1 || true)"
    if [ -n "$FOUND" ]; then
        echo "  found $FOUND -> copying to $CACHE/"
        cp "$FOUND" "$CACHE/"
    else
        echo "  not found locally: tabpfn will download it with the first forecast below"
    fi
fi

echo "== real forecast with and without covariates (functional check)"
.venv/bin/python forecasting/testing/ext_check_server.py --groups tabpfn3 --repeat 1

# keep a copy of a downloaded checkpoint next to the repository (reproducible, usable by compute nodes without internet)
if [ ! -f "$CACHE/$CKPT" ]; then
    DL="$(find "$HOME/.cache" "$HOME/.local/share" -maxdepth 6 -name "$CKPT" 2>/dev/null | head -1 || true)"
    [ -n "$DL" ] && { echo "  keeping a copy of $DL in $CACHE/"; cp "$DL" "$CACHE/"; } || true
fi

echo
echo "ALL CHECKS PASSED."
