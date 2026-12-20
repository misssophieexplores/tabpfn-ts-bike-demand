"""
Settings of the TabPFN-3 and TimesFM-3 models (pure Python: imported by the main
environment, never imports torch, tabpfn or timesfm3).

Both run in their own virtual environment (like TimesFM 2.5 and Kumo), because
their libraries conflict with the main environment (tabpfn-time-series 1.0.9 /
tabpfn 6.4.1 and timesfm 3.0.2 for the existing models):

  .tabpfn3_venv   tabpfn-time-series 1.1.0 + tabpfn >= 8 (TabPFN-3 architecture)
  .timesfm3_venv  timesfm3 package of github.com/google-research/timesfm at one commit

The existing TabPFN (v2.5) and TimesFM (2.5) variants are not touched.
"""

# ---------------------------------------------------------------- TabPFN-3
# tabpfn-time-series 1.1.0 ships the TabPFN-TS-3 checkpoint (TabPFN-3 finetuned
# for time series, "TabPFN-3 report") as default in LOCAL mode; it is passed
# explicitly here so that the model cannot change with the installed version.
TABPFN3_CKPT = "tabpfn-v3-regressor-v3_20260506_timeseries.ckpt"
TABPFN3_TPTS_VERSION = "1.1.0"            # exact version of .tabpfn3_venv (slurm/setup_tabpfn3_env.sh)
TABPFN3_MAX_CONTEXT = 32768               # pipeline default of 1.1.0 (never reached: the context is 2,184 h)
TABPFN3_CACHE_DIR = ".tabpfn3_cache"      # optional local copy of the checkpoint (repo root)

# ---------------------------------------------------------------- TabPFN-3.5
# tabpfn-time-series 1.4.0 (newest release) pins TabPFN-3.5 (TABPFN_MODEL_VERSION = "v3.5") as its
# default model in LOCAL mode; it needs tabpfn >= 9.2.0, so it gets its own environment. The
# library still encodes the calendar with period - 1 (features/basic_features.py), so it is run
# with the released encoding ("TabPFN35") and with the corrected one ("TabPFN35_CalFix").
TABPFN35_TPTS_VERSION = "1.4.0"           # exact version of .tabpfn35_venv (slurm/setup_tabpfn3_env.sh 3.5)
TABPFN35_VENV = ".tabpfn35_venv"
# TabPFN-TS of the paper ("TabPFN35T*", T = shared feature table): TabPFN-3.5 on the feature table
# that Kumo-TS and LGBM-TS get (tabpfn-time-series 1.0.9 features, models/ts_features.featurize), not on
# the 1.4.0 default features of the "TabPFN35*" models (up to 12 periods, covariate lags).
TABPFN35_TABLE_NAME = "TabPFN35T"

# ---------------------------------------------------------------- TimesFM-3
TIMESFM3_REPO_ID = "google/timesfm-3.0-pytorch"       # weights (0.3B, TimesFM Non-Commercial License v1.0)
TIMESFM3_COMMIT = "e51928e27119cb17bebc005be2696b75e0a9e688"   # google-research/timesfm, package `timesfm3`

EXT_KEYS = {
    # key: model name in the results
    "tabpfn3": "TabPFN3",
    "tabpfn3_noweather": "TabPFN3_NoWeather",
    "timesfm3": "TimesFM3",
    "timesfm3_noweather": "TimesFM3_NoWeather",
    "tabpfn35": "TabPFN35",
    "tabpfn35_noweather": "TabPFN35_NoWeather",
}


def ext_model_keys() -> list:
    """['tabpfn3', 'tabpfn3_noweather', 'timesfm3', 'timesfm3_noweather']."""
    return list(EXT_KEYS)
