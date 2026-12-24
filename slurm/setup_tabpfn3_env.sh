#!/bin/bash
# Build the environment of TabPFN-TS with TabPFN-3.5 (.tabpfn35_venv), from the repository root, on a machine
# with internet access:
#
#   TORCH_BACKEND=cu128 bash slurm/setup_tabpfn3_env.sh    # NVIDIA GPU, CUDA 12.8 (as in the paper)
#   bash slurm/setup_tabpfn3_env.sh                        # CPU-only torch (slow)
#
# Steps: uv -> .tabpfn35_venv (Python 3.11) -> the versions of requirements-tabpfn35.txt (torch 2.9.1,
# tabpfn 10.0.0, tabpfn-time-series 1.4.0, numpy, pandas, gluonts) -> resolved versions written to
# requirements-tabpfn35-resolved.txt -> one real forecast with and without covariates. The TabPFN-3.5
# checkpoint (tabpfn-v3.5-20260909.safetensors, the default of tabpfn 10.0.0) is downloaded by tabpfn on the
# first forecast: accept the licence of Prior Labs at https://ux.priorlabs.ai and set HF_TOKEN (Hugging Face)
# and TABPFN_TOKEN (API key from that site) first. It does not touch .venv and changes nothing in results/.
set -eo pipefail
cd "$(dirname "$0")/.."   # repo root

TORCH_BACKEND="${TORCH_BACKEND:-cpu}"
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
echo "== real forecasts with and without covariates (downloads the TabPFN-3.5 checkpoint on the first call)"
.venv/bin/python forecasting/testing/ext_check_server.py --repeat 1
echo; echo "ALL CHECKS PASSED."
