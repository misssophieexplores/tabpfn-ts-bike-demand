"""
Experiment runner with W&B logging and checkpointing.
"""
import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional
import warnings
import json
import os
import time
from datetime import datetime
from dotenv import load_dotenv
import wandb
import json


warnings.filterwarnings('ignore')

from config import ForecastConfig
from features import prepare_xgboost_features
from models.base import (BaseForecaster, HOLSEASON_KEY_SUFFIX, HOLSEASON_SCENARIO, WEATHERONLY_KEY_SUFFIX,
                         WEATHERONLY_SCENARIO, uses_weather)
from models.statistical import (SeasonalNaiveForecaster, ARIMAForecaster, SARIMAXForecaster, trend_from_intercept,
                                SARIMAXForecaster_NoWeather, SARIMAXForecaster_WeatherOnly)
from models.ml_models import (XGBoostForecaster, XGBoostForecaster_NoWeather, XGBoostForecaster_HolSeason,
                              XGBoostForecaster_WeatherOnly)
from models.tabpfn_pipeline_model import (TabPFNPipelineForecaster, TabPFNPipelineForecaster_NoWeather,
                                          TabPFNPipelineForecaster_HolSeason, TabPFNPipelineForecaster_CalFix,
                                          TabPFNPipelineForecaster_CalFix_NoWeather,
                                          TabPFNPipelineForecaster_CalFix_HolSeason,
                                          TabPFNPipelineForecaster_CalFix_WeatherOnly)
from models.prophet_models import (ProphetForecaster, NeuralProphetForecaster, NeuralProphetForecaster_NoWeather,
                                   ProphetForecaster_Covariates, ProphetForecaster_WeatherOnly,
                                   NeuralProphetForecaster_WeatherOnly)
from evaluation.cv import TimeSeriesCV
from evaluation.metrics import MetricsCalculator
from weather.weather_processor import WeatherProcessor
from features import add_time_features
from models.timesfm_model import TimesFMForecaster, TimesFMForecaster_NoWeather
from models.kumo_model import (KumoForecaster, KumoForecaster_NoWeather, KumoForecaster_HolSeason,
                               KumoForecaster_CalFix, KumoForecaster_CalFix_NoWeather,
                               KumoForecaster_CalFix_HolSeason)
from models.kumo_settings import KUMO_SIZES, kumo_model_keys
from models.tabpfn3_model import (TabPFN3Forecaster, TabPFN3Forecaster_NoWeather, TabPFN3Forecaster_HolSeason,
                                  TabPFN35Forecaster, TabPFN35Forecaster_NoWeather, TabPFN35Forecaster_HolSeason,
                                  TabPFN35Forecaster_CalFix, TabPFN35Forecaster_CalFix_NoWeather,
                                  TabPFN35Forecaster_CalFix_HolSeason,
                                  TabPFN35TableForecaster, TabPFN35TableForecaster_NoWeather,
                                  TabPFN35TableForecaster_HolSeason, TabPFN35TableForecaster_CalFix,
                                  TabPFN35TableForecaster_CalFix_NoWeather, TabPFN35TableForecaster_CalFix_HolSeason,
                                  TabPFN35TableForecaster_CalFix_WeatherOnly)
from models.xgboost_ts_model import (XGBoostTSForecaster, XGBoostTSForecaster_NoWeather, XGBoostTSForecaster_HolSeason,
                                     XGBoostTSForecaster_CalFix, XGBoostTSForecaster_CalFix_NoWeather,
                                     XGBoostTSForecaster_CalFix_HolSeason, XGBoostTSForecaster_CalFix_WeatherOnly)
from models.lightgbm_models import (LightGBMForecaster, LightGBMForecaster_NoWeather, LightGBMForecaster_HolSeason,
                                    LightGBMTSForecaster, LightGBMTSForecaster_NoWeather,
                                    LightGBMTSForecaster_HolSeason, LightGBMTSForecaster_CalFix,
                                    LightGBMTSForecaster_CalFix_NoWeather, LightGBMTSForecaster_CalFix_HolSeason)
from models.timesfm3_model import TimesFM3Forecaster, TimesFM3Forecaster_NoWeather
from models.direct_models import (XGBoostDirectForecaster, XGBoostDirectForecaster_NoWeather,
                                  XGBoostDirectForecaster_HolSeason, LightGBMDirectForecaster,
                                  LightGBMDirectForecaster_NoWeather, LightGBMDirectForecaster_HolSeason,
                                  XGBoostDirectForecaster_WeatherOnly, XGBoostPerLeadForecaster,
                                  XGBoostPerLeadForecaster_NoWeather, XGBoostPerLeadForecaster_HolSeason,
                                  XGBoostPerLeadForecaster_WeatherOnly)
from provenance import get_code_version, get_library_versions, get_hardware_info
# load_and_prepare_data lives in data_loading.py (light imports); imported from here by the tuning
# scripts and tests
from data_loading import load_and_prepare_data  # noqa: F401
# prepare_fold_inputs is imported from here by the tuning scripts and tests
from fold_runner import prepare_fold_inputs, run_fold, run_folds_parallel, fold_workers  # noqa: F401


# Load environment variables
load_dotenv()

# Lag of Seasonal_Naive_Weekly (hours), the baseline of skill_score / win_rate
# comparisons since v8 (config.baseline_model; v7: Seasonal_Naive)
WEEKLY_PERIOD = 168

# Model keys accepted by build_models(), in paper order
MODEL_KEYS = [
    "seasonal_naive", "arima", "sarimax", "xgboost", "xgboost_noweather", "prophet",
    "neuralprophet", "neuralprophet_noweather",
    "tabpfn", "tabpfn_noweather", "timesfm", "timesfm_noweather",
]
# NVIDIA Kumo Tabular: kumo_small, kumo_small_noweather,
# kumo_medium, ... Not part of main.py's default model list (DEFAULT_MODEL_KEYS):
# run them with `main.py --models ...`, so that the experiments
# already run are not touched.
KUMO_MODEL_KEYS = kumo_model_keys()
# TabPFN-3 and TimesFM-3: tabpfn3, tabpfn3_noweather, timesfm3,
# timesfm3_noweather. Same rule as Kumo: not in the default list, run with --models
# (slurm/submit_extra.sh).
V3_MODEL_KEYS = ["tabpfn3", "tabpfn3_noweather", "timesfm3", "timesfm3_noweather"]
# XGBoost on the TabPFN-TS feature table (xgboost_ts_model.py); tuned with tune_xgboost_ts.py
XGB_TS_MODEL_KEYS = ["xgboost_ts", "xgboost_ts_noweather"]
# LightGBM (v8): with the XGBoost features (lagged demand + calendar features;
# tune_lightgbm.py) and on the TabPFN-TS feature table (tune_lightgbm_ts.py)
LGB_MODEL_KEYS = ["lightgbm", "lightgbm_noweather", "lightgbm_ts", "lightgbm_ts_noweather"]
# Direct multi-step XGBoost / LightGBM (v8; direct_models.py, tune_direct.py): lagged
# demand + calendar features like XGBoost, but all forecast hours at once (lead as feature)
DIRECT_MODEL_KEYS = ["xgboost_direct", "xgboost_direct_noweather", "lightgbm_direct", "lightgbm_direct_noweather"]
# Weekly seasonal naive (lag 168, v8): baseline of MASE, win rate and skill score
WEEKLY_NAIVE_KEY = "seasonal_naive_weekly"
# Holiday + season, no weather (not part of this paper): the models
# with only the holiday and season columns as covariates. Model name = weather
# variant + "_HolSeason". clean_only only (degraded skipped). Same rule as Kumo: not
# in the default list, run with --models. XGBoost, XGBoost_TS, LightGBM and
# LightGBM_TS tuned with --scenario holiday_season.
HOLSEASON_MODEL_KEYS = (
    [k + HOLSEASON_KEY_SUFFIX for k in ("tabpfn", "tabpfn3", "xgboost", "xgboost_ts")]
    + [f"kumo_{size}{HOLSEASON_KEY_SUFFIX}" for size in KUMO_SIZES]
    + [k + HOLSEASON_KEY_SUFFIX for k in ("lightgbm", "lightgbm_ts")]
    + [k + HOLSEASON_KEY_SUFFIX for k in ("xgboost_direct", "lightgbm_direct")]
)
DEFAULT_MODEL_KEYS = list(MODEL_KEYS)
# Models on the TabPFN-TS features with corrected calendar features (models/calendar_fix.py):
# TabPFN (v2.5), Kumo (each size), XGBoost_TS, LightGBM_TS, each with weather, _noweather
# and _holseason. Not TabPFN3: TabPFN-TS-3 is fine-tuned on the library's encoding. The _TS
# models use parameters tuned on the corrected features (tune_*_ts.py --calfix, params files
# <prefix>_calfix_best_params_*). Run with --models (slurm/submit_extra.sh groups <family>_calfix,
# or calfix for all).
CALFIX_FAMILIES = ["tabpfn"] + [f"kumo_{size}" for size in KUMO_SIZES] + ["xgboost_ts", "lightgbm_ts"]
_CALFIX_CLASSES = {
    "tabpfn": (TabPFNPipelineForecaster_CalFix, TabPFNPipelineForecaster_CalFix_NoWeather,
               TabPFNPipelineForecaster_CalFix_HolSeason),
    "kumo": (KumoForecaster_CalFix, KumoForecaster_CalFix_NoWeather, KumoForecaster_CalFix_HolSeason),
    "xgboost_ts": (XGBoostTSForecaster_CalFix, XGBoostTSForecaster_CalFix_NoWeather,
                   XGBoostTSForecaster_CalFix_HolSeason),
    "lightgbm_ts": (LightGBMTSForecaster_CalFix, LightGBMTSForecaster_CalFix_NoWeather,
                    LightGBMTSForecaster_CalFix_HolSeason),
}
_CALFIX_SCENARIOS = ("clean_only", "no_weather", HOLSEASON_SCENARIO)
_CALFIX_PARAMS = {"xgboost_ts": "xgb_params", "lightgbm_ts": "lgb_params"}   # params-file key
CALFIX_MODEL_KEYS = [f"{fam}_calfix{suffix}" for fam in CALFIX_FAMILIES
                     for suffix in ("", "_noweather", HOLSEASON_KEY_SUFFIX)]
# TabPFN-3.5 (tabpfn-time-series 1.4.0 defaults; own environment .tabpfn35_venv): released and
# corrected calendar encoding, each with weather, _noweather and _holseason
TABPFN35_CLASSES = {
    "tabpfn35": TabPFN35Forecaster, "tabpfn35_noweather": TabPFN35Forecaster_NoWeather,
    "tabpfn35" + HOLSEASON_KEY_SUFFIX: TabPFN35Forecaster_HolSeason,
    "tabpfn35_calfix": TabPFN35Forecaster_CalFix, "tabpfn35_calfix_noweather": TabPFN35Forecaster_CalFix_NoWeather,
    "tabpfn35_calfix" + HOLSEASON_KEY_SUFFIX: TabPFN35Forecaster_CalFix_HolSeason,
    # TabPFN-3.5 on the shared feature table (the features of Kumo-TS and LGBM-TS): the MAIN TabPFN-TS
    "tabpfn35t": TabPFN35TableForecaster, "tabpfn35t_noweather": TabPFN35TableForecaster_NoWeather,
    "tabpfn35t" + HOLSEASON_KEY_SUFFIX: TabPFN35TableForecaster_HolSeason,
    "tabpfn35t_calfix": TabPFN35TableForecaster_CalFix,
    "tabpfn35t_calfix_noweather": TabPFN35TableForecaster_CalFix_NoWeather,
    "tabpfn35t_calfix" + HOLSEASON_KEY_SUFFIX: TabPFN35TableForecaster_CalFix_HolSeason,
    # revision, S2 (weather only): "_weatheronly" = WEATHERONLY_KEY_SUFFIX (defined in models.base)
    "tabpfn35t_calfix_weatheronly": TabPFN35TableForecaster_CalFix_WeatherOnly,
}
MODEL_KEYS = (MODEL_KEYS + list(TABPFN35_CLASSES) + V3_MODEL_KEYS + XGB_TS_MODEL_KEYS + KUMO_MODEL_KEYS + HOLSEASON_MODEL_KEYS
              + LGB_MODEL_KEYS + [WEEKLY_NAIVE_KEY] + DIRECT_MODEL_KEYS + CALFIX_MODEL_KEYS)
# Models of v8, each with weather, without weather and with holiday +
# season only: TabPFN (v2.5), TabPFN3, Kumo (all sizes), XGBoost (recursive, from
# v7), XGBoost_Direct, LightGBM_Direct, XGBoost_TS, LightGBM_TS; plus the baseline
# Seasonal_Naive_Weekly. The recursive LightGBM is not part of v8 (its keys still
# work with --models). `main.py --models v8` runs these.
V8_FAMILIES = ["tabpfn", "tabpfn3"] + [f"kumo_{size}" for size in KUMO_SIZES] + [
    "xgboost", "xgboost_direct", "lightgbm_direct", "xgboost_ts", "lightgbm_ts"]
# Expanding training window (TRAIN_WINDOW=expanding; not used in this paper):
# LGBM-lag (LightGBM_Direct) and LGBM-TS (LightGBM_TS_CalFix), each in three variants,
# plus the weekly seasonal naive (unchanged by the window; a check of the MASE scale).
# Foundation models (TabPFN v2.5, TabPFN-3, TabPFN-3.5, Kumo; released and corrected encoding): in an
# expanding run their context is the last config.fm_context_h hours (FM_CONTEXT_H; 0 = whole history)
_FM_CONTEXT_KEYS = [k for k in MODEL_KEYS if k.startswith(("tabpfn", "kumo_"))]
EXPANDING_MODEL_KEYS = [WEEKLY_NAIVE_KEY] + [
    k for fam in ("lightgbm_direct", "lightgbm_ts_calfix", "lightgbm_ts", "xgboost_direct")
    for k in (fam, fam + "_noweather", fam + HOLSEASON_KEY_SUFFIX)] + _FM_CONTEXT_KEYS
V8_MODEL_KEYS = [WEEKLY_NAIVE_KEY] + [
    k for fam in V8_FAMILIES for k in (fam, fam + "_noweather", fam + HOLSEASON_KEY_SUFFIX)]

# ---------------------------------------------------------------------------
# Protocol of the paper (PROTOCOL=paper1r; runs: run_paper_experiments.sh)
# ---------------------------------------------------------------------------
# Covariate variants: key suffix -> tuning scenario
VARIANT_SCENARIOS = {"": "clean_only", "_noweather": "no_weather", HOLSEASON_KEY_SUFFIX: HOLSEASON_SCENARIO,
                     WEATHERONLY_KEY_SUFFIX: WEATHERONLY_SCENARIO}
# The XGBoost variants of the revision, with parameters tuned at each horizon:
# family key -> (params-file prefix, params key in the file, uses n_lags, class per variant suffix)
PER_HORIZON_FAMILIES = {
    "xgboost": ("xgboost", "xgb_params", True, {
        "": XGBoostForecaster, "_noweather": XGBoostForecaster_NoWeather,
        HOLSEASON_KEY_SUFFIX: XGBoostForecaster_HolSeason, WEATHERONLY_KEY_SUFFIX: XGBoostForecaster_WeatherOnly}),
    "xgboost_direct": ("xgboost_direct", "xgb_params", True, {
        "": XGBoostDirectForecaster, "_noweather": XGBoostDirectForecaster_NoWeather,
        HOLSEASON_KEY_SUFFIX: XGBoostDirectForecaster_HolSeason,
        WEATHERONLY_KEY_SUFFIX: XGBoostDirectForecaster_WeatherOnly}),
    # direct, one model per lead time (textbook direct strategy); xgboost_direct = one model, lead as feature
    "xgboost_perlead": ("xgboost_perlead", "xgb_params", True, {
        "": XGBoostPerLeadForecaster, "_noweather": XGBoostPerLeadForecaster_NoWeather,
        HOLSEASON_KEY_SUFFIX: XGBoostPerLeadForecaster_HolSeason,
        WEATHERONLY_KEY_SUFFIX: XGBoostPerLeadForecaster_WeatherOnly}),
    "xgboost_ts_calfix": ("xgboost_ts_calfix", "xgb_params", False, {
        "": XGBoostTSForecaster_CalFix, "_noweather": XGBoostTSForecaster_CalFix_NoWeather,
        HOLSEASON_KEY_SUFFIX: XGBoostTSForecaster_CalFix_HolSeason,
        WEATHERONLY_KEY_SUFFIX: XGBoostTSForecaster_CalFix_WeatherOnly}),
}
PER_HORIZON_KEYS = {fam + suffix: (fam, suffix) for fam, (_, _, _, classes) in PER_HORIZON_FAMILIES.items()
                    for suffix in classes}
WEATHERONLY_MODEL_KEYS = ["tabpfn_calfix" + WEATHERONLY_KEY_SUFFIX] + [
    fam + WEATHERONLY_KEY_SUFFIX for fam in PER_HORIZON_FAMILIES]
MODEL_KEYS = MODEL_KEYS + [k for k in dict.fromkeys(list(WEATHERONLY_MODEL_KEYS) + list(PER_HORIZON_KEYS))
                           if k not in MODEL_KEYS]
_EXPANDING_FAMILIES = list(PER_HORIZON_FAMILIES)
# All models of the revision (main.py --models r1): the paper-1 models, TabPFN with the corrected
# calendar encoding (as in the paper), the three XGBoost variants tuned per horizon, each covariate
# variant (none, holiday + season, weather only, all), and the weekly seasonal naive as extra baseline
R1_MODEL_KEYS = (["seasonal_naive", WEEKLY_NAIVE_KEY, "arima", "sarimax", "prophet",
                  "neuralprophet", "neuralprophet_noweather"]
                 + [f"tabpfn_calfix{s}" for s in VARIANT_SCENARIOS]
                 + [fam + s for fam in PER_HORIZON_FAMILIES for s in VARIANT_SCENARIOS])
# Expanding-window sensitivity of the revision: TabPFN and the three XGBoost variants
R1_EXPANDING_KEYS = ([f"tabpfn_calfix{s}" for s in ("", "_noweather")]
                     + [fam + s for fam in _EXPANDING_FAMILIES for s in ("", "_noweather")])
# Seed repetitions 1, 2 (REPETITION): the stochastic models the comparisons rest on, every covariate
# variant (Seasonal Naive, ARIMA, SARIMAX and Prophet are deterministic; NeuralProphet runs in all three
# repetitions, see run_paper_experiments.sh)
R1_REPEAT_KEYS = ([f"tabpfn_calfix{s}" for s in VARIANT_SCENARIOS]
                  + [fam + s for fam in PER_HORIZON_FAMILIES for s in VARIANT_SCENARIOS])
EXPANDING_MODEL_KEYS = EXPANDING_MODEL_KEYS + [k for k in R1_EXPANDING_KEYS if k not in EXPANDING_MODEL_KEYS]
_FM_CONTEXT_KEYS = _FM_CONTEXT_KEYS + [k for k in WEATHERONLY_MODEL_KEYS if k.startswith("tabpfn")]


def tuning_params_glob(config: ForecastConfig, prefix: str, scenario: str, horizon: Optional[int] = None) -> str:
    """File name pattern of the tuning files of one (model, city, scenario[, horizon]) in results/tuning.
    Without horizon: the files of the 24-h tuning (timestamp right after the window tag, so the
    per-horizon files *_h<H>_* are never picked up by mistake)."""
    tag = config.window_tag() + (f"_h{int(horizon)}" if horizon else "")
    return f"{prefix}_best_params_{config.dataset_name}_{scenario}_{tag}_2*.json"


def horizon_params(config: ForecastConfig, prefix: str, scenario: str, horizon: int) -> tuple:
    """(params dict, path) of the newest per-horizon tuning file, checked: provenance, city, scenario,
    horizon, training window, corrected encoding (_calfix) and covariates."""
    pattern = tuning_params_glob(config, prefix, scenario, horizon)
    found = sorted(Path("results/tuning").glob(pattern))
    if not found:
        raise ValueError(f"No params file results/tuning/{pattern}: run slurm/tune.sh "
                         f"(tuning at horizon {horizon} h)")
    path = str(found[-1])
    cfg = _load_params(path, "per-horizon params file", "Re-tune with slurm/tune.sh.")
    tuned_h = cfg.get("tuning", {}).get("tune_horizon")
    if (cfg.get("city"), cfg.get("scenario"), tuned_h) != (config.dataset_name, scenario, int(horizon)):
        raise ValueError(f"{path} was tuned for {cfg.get('city')}, {cfg.get('scenario')}, {tuned_h} h; "
                         f"expected {config.dataset_name}, {scenario}, {horizon} h")
    if cfg.get("train_window", "rolling") != config.train_window:
        raise ValueError(f"{path} was tuned with train_window '{cfg.get('train_window', 'rolling')}', "
                         f"the experiment uses '{config.train_window}' (TRAIN_WINDOW).")
    if prefix.endswith("_calfix") and cfg.get("calfix") is not True:
        raise ValueError(f"{path} was not tuned on the corrected calendar features (no 'calfix': true).")
    if not config.expanding and int(cfg.get("history_hours") or 720) != config.history_hours:
        raise ValueError(f"{path} was tuned with {cfg.get('history_hours') or 720} hours of history, the "
                         f"experiment uses {config.history_hours} (TRAIN_HOURS).")
    if prefix.startswith(("xgboost_direct", "lightgbm_direct")):
        from models.direct_models import origin_stride
        if int(cfg.get("origin_stride_h") or 1) != origin_stride():
            raise ValueError(f"{path} was tuned with training origins every {cfg.get('origin_stride_h') or 1} h, "
                             f"the experiment uses {origin_stride()} h (DIRECT_ORIGIN_STRIDE).")
    wp = WeatherProcessor(config)
    expected = {"clean_only": wp.get_weather_columns("clean_only"), "no_weather": [],
                HOLSEASON_SCENARIO: wp.get_holiday_season_columns(),
                WEATHERONLY_SCENARIO: [c for c in wp.get_weather_columns("clean_only")
                                       if c not in wp.get_holiday_season_columns()]}[scenario]
    if list(cfg.get("covariates_used") or []) != list(expected):
        raise ValueError(f"{path} was tuned with covariates {cfg.get('covariates_used')}, "
                         f"the experiment uses {expected}.")
    return cfg, path


def apply_model_seed(model: BaseForecaster) -> BaseForecaster:
    """MODEL_SEED (seed repetitions): the random_state of the XGBoost models (LightGBM, TabPFN, Kumo
    and NeuralProphet read MODEL_SEED themselves). Unset = the tuned random_state (42)."""
    seed = os.environ.get("MODEL_SEED")
    if seed:
        for attr in ("xgb_params", "params"):
            p = getattr(model, attr, None)
            if isinstance(p, dict) and "random_state" in p:
                p["random_state"] = int(seed)
    return model


def _per_horizon_model(config: ForecastConfig, key: str) -> BaseForecaster:
    """Model of a PER_HORIZON_KEYS key whose parameters are tuned at each horizon: the returned
    model carries horizon_factory = {horizon: function returning a new model with that horizon's
    parameters}; run_single_experiment uses it. All files are checked here, before any run starts."""
    fam, suffix = PER_HORIZON_KEYS[key]
    prefix, params_key, has_lags, classes = PER_HORIZON_FAMILIES[fam]
    cls, scenario = classes[suffix], VARIANT_SCENARIOS[suffix]
    horizons = [h for h in config.horizons if not config.only_horizons or h in config.only_horizons]
    factory = {}
    for h in horizons:
        # PARAMS_HORIZON: one tuned horizon's parameters for every horizon (expanding sensitivity)
        cfg, path = horizon_params(config, prefix, scenario, config.params_horizon or h)

        def make(cfg=cfg, path=path, h=h):
            m = cls(n_lags=cfg["n_lags"], **cfg[params_key]) if has_lags else cls(**cfg[params_key])
            m.tuned_params_file, m.tuned_horizon = path, config.params_horizon or h
            return _configure_for_window(config, key, apply_model_seed(m))
        factory[h] = make
    model = factory[horizons[0]]()
    model.horizon_factory = factory
    return model


# ARIMA, SARIMAX, Prophet, NeuralProphet: key -> (config attribute of the 24-h tuning file, file-name prefix
# incl. the tuning scenario, as written by their tuning scripts)
STAT_KEYS = {"arima": ("arima_params_file", "arima"), "sarimax": ("sarimax_params_file", "sarimax"),
             "prophet": ("prophet_params_file", "prophet"),
             "neuralprophet": ("neuralprophet_params_file", "neuralprophet"),
             "neuralprophet_noweather": ("neuralprophet_noweather_params_file", "neuralprophet")}
_STAT_SCENARIO = {"sarimax": "clean_only", "neuralprophet": "clean_only", "neuralprophet_noweather": "no_weather"}
# Covariate variants (every model with every covariate set: none, weather only, all).
# Tuned per horizon only (STAT_PER_HORIZON=1); the 24-h file is the newest one without _h<H>.
COV_STAT_KEYS = {"sarimax_noweather": ("sarimax", "no_weather"),
                 "sarimax_weatheronly": ("sarimax", WEATHERONLY_SCENARIO),
                 "neuralprophet_weatheronly": ("neuralprophet", WEATHERONLY_SCENARIO),
                 "prophet_covariates": ("prophet", "clean_only"),
                 "prophet_weatheronly": ("prophet", WEATHERONLY_SCENARIO)}
STAT_KEYS.update({k: (None, prefix) for k, (prefix, _) in COV_STAT_KEYS.items()})
_STAT_SCENARIO.update({k: scen for k, (_, scen) in COV_STAT_KEYS.items()})
MODEL_KEYS = MODEL_KEYS + [k for k in COV_STAT_KEYS if k not in MODEL_KEYS]
R1_MODEL_KEYS = R1_MODEL_KEYS + list(COV_STAT_KEYS)


def _stat_model(key: str, cfg: dict) -> BaseForecaster:
    """ARIMA, SARIMAX, Prophet or NeuralProphet(_NoWeather) with the settings of one tuning file."""
    if key == "arima":
        order = tuple(cfg["order"])
        # Intercept selected during tuning -> statsmodels trend. A params file without with_intercept
        # raises KeyError: re-run tuning.
        return ARIMAForecaster(order=order, trend=trend_from_intercept(cfg["with_intercept"], order, (0, 0, 0, 0)))
    if key.startswith("sarimax"):
        order, seasonal_order = tuple(cfg["order"]), tuple(cfg["seasonal_order"])
        trend = trend_from_intercept(cfg["with_intercept"], order, seasonal_order, sarimax=True)
        cls = {"sarimax": SARIMAXForecaster, "sarimax_noweather": SARIMAXForecaster_NoWeather,
               "sarimax_weatheronly": SARIMAXForecaster_WeatherOnly}[key]
        return cls(order=order, seasonal_order=seasonal_order, trend=trend)
    if key.startswith("prophet"):
        cls = {"prophet": ProphetForecaster, "prophet_covariates": ProphetForecaster_Covariates,
               "prophet_weatheronly": ProphetForecaster_WeatherOnly}[key]
        return cls(**cfg["prophet_params"])
    if key == "neuralprophet_weatheronly":
        return NeuralProphetForecaster_WeatherOnly(n_lags=cfg["n_lags"], **cfg["neuralprophet_params"])
    if key == "neuralprophet":
        return NeuralProphetForecaster(n_lags=cfg["n_lags"], **cfg["neuralprophet_params"])
    if key == "neuralprophet_noweather":
        return NeuralProphetForecaster_NoWeather(n_lags=cfg["n_lags"], **cfg["neuralprophet_params"])
    raise ValueError(key)


def stat_horizon_params(config: ForecastConfig, key: str, horizon: int) -> tuple:
    """(params dict, path) of ARIMA, SARIMAX, Prophet or NeuralProphet tuned at `horizon` (STAT_PER_HORIZON):
    24 h = the main tuning file of the config; other horizons = the newest file with the tag _h<H>
    (TUNE_HORIZON=<H> in the tuning scripts), checked: city, scenario, tuning horizon."""
    attr, prefix = STAT_KEYS[key]
    if int(horizon) == 24 and key not in COV_STAT_KEYS:
        path = getattr(config, attr)
    else:
        scen = f"_{_STAT_SCENARIO[key]}" if key in _STAT_SCENARIO else ""
        htag = "" if int(horizon) == 24 else f"_h{int(horizon)}"
        pattern = f"{prefix}_best_params_{config.dataset_name}{scen}_{config.window_tag()}{htag}_2*.json"
        found = sorted(Path("results/tuning").glob(pattern))
        if not found:
            raise ValueError(f"No params file results/tuning/{pattern}: tune with TUNE_HORIZON={horizon} "
                             f"(slurm/run_experiments.sh y25_stat_perh)")
        path = str(found[-1])
    cfg = _load_params(path, attr or prefix, "Run its tuning script.")
    got = (cfg.get("city"), cfg.get("scenario", _STAT_SCENARIO.get(key)), int(cfg.get("tune_horizon", 24)))
    if got != (config.dataset_name, _STAT_SCENARIO.get(key), int(horizon)):
        raise ValueError(f"{path} was tuned for {got}, not {(config.dataset_name, _STAT_SCENARIO.get(key), horizon)}")
    return cfg, path


def _stat_per_horizon_model(config: ForecastConfig, key: str) -> BaseForecaster:
    """ARIMA, SARIMAX, Prophet or NeuralProphet with the settings tuned at each horizon (STAT_PER_HORIZON=1),
    as horizon_factory like the XGBoost versions. All files are checked here, before any run starts."""
    horizons = [h for h in config.horizons if not config.only_horizons or h in config.only_horizons]
    factory, same = {}, {}
    # the covariate variants have no 24-h-tuned results to fall back on (PERH_FALLBACK_VERSIONS): their 24-h
    # tuning is not needed to run another horizon
    cfg24 = None if key in COV_STAT_KEYS else stat_horizon_params(config, key, 24)[0]
    for h in horizons:
        cfg, path = stat_horizon_params(config, key, h)
        same[h] = cfg24 is not None and _stat_settings(key, cfg) == _stat_settings(key, cfg24)

        def make(cfg=cfg, path=path, h=h):
            m = _stat_model(key, cfg)
            m.tuned_params_file, m.tuned_horizon = path, h
            return _configure_for_window(config, key, apply_model_seed(m))
        factory[h] = make
    model = factory[horizons[0]]()
    model.horizon_factory, model.same_as_24h = factory, same
    return model


def _stat_settings(key: str, cfg: dict) -> tuple:
    """The settings of a tuning file that change the model (to compare the tunings of two horizons)."""
    if key == "arima":
        return tuple(cfg["order"]), cfg["with_intercept"]
    if key.startswith("sarimax"):
        return tuple(cfg["order"]), tuple(cfg["seasonal_order"]), cfg["with_intercept"]
    if key.startswith("prophet"):
        return tuple(sorted(cfg["prophet_params"].items()))
    return cfg["n_lags"], tuple(sorted(cfg["neuralprophet_params"].items()))


# STAT_PER_HORIZON runs (results version r1y25perh): where the settings tuned at a horizon are those tuned at
# 24 h, the run is skipped if the 24-h-tuned results of that horizon are complete in these versions (same
# repetition); the analysis then uses those (load_results.load).
PERH_FALLBACK_VERSIONS = ("r1y25mae", "r1y25base")


def _complete_24h_results(config: ForecastConfig, model_name: str, horizon: int, scenario: str, n_folds: int,
                          cache: dict) -> bool:
    rep = config.results_version.rsplit("_rep", 1)[-1]
    tail = config.results_version.split("_", 1)[1].rsplit("_rep", 1)[0]          # "2184h"
    for v in PERH_FALLBACK_VERSIONS:
        f = Path(config.output_dir) / f"detailed_results_master_{v}_{tail}_rep{rep}.csv"
        if f not in cache:
            cache[f] = (pd.read_csv(f, usecols=["dataset", "model", "horizon", "weather_scenario", "fold"])
                        if f.exists() else None)
        d = cache[f]
        if d is None:
            continue
        g = d[(d.dataset == config.dataset_name) & (d.model == model_name) & (d.horizon == horizon)
              & (d.weather_scenario == scenario)]
        if g.fold.nunique() >= n_folds:
            return True
    return False


def _configure_for_window(config: ForecastConfig, key: str, m: BaseForecaster) -> BaseForecaster:
    """Settings of the expanding training window (whole history for the TS feature models and the
    foundation models; refit interval of the direct lag models). No change in rolling runs."""
    if config.expanding:
        from models.ts_features import NO_CONTEXT_LIMIT
        if isinstance(m, XGBoostTSForecaster):          # incl. LightGBM_TS(_CalFix): whole history
            m.max_context_length = NO_CONTEXT_LIMIT
        if key in _FM_CONTEXT_KEYS:                     # foundation models: last fm_context_h hours
            m.context_h = int(config.fm_context_h) or None
            m.max_context_length = NO_CONTEXT_LIMIT     # no further cut inside the library
        if config.refit_every_h > 0 and isinstance(m, XGBoostDirectForecaster):   # incl. LightGBM_Direct
            m.refit_every = int(config.refit_every_h)
    return m


from contextlib import contextmanager


@contextmanager
def file_lock(path) -> None:
    """Exclusive lock on <path>.lock for the duration of the block, so several processes (e.g. the
    cities and model groups of one results_version, run side by side) can write the same results
    files and checkpoints. Processes that write different files never wait for each other."""
    import fcntl
    with open(str(path) + ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def _append_rows(path: Path, rows: pd.DataFrame) -> None:
    """Append rows to a CSV; refuse if the existing header has other columns. Under file_lock."""
    with file_lock(path):
        if path.exists():
            existing_cols = list(pd.read_csv(path, nrows=0).columns)
            if existing_cols != list(rows.columns):
                raise RuntimeError(
                    f"{path} has different columns than the rows being written. "
                    f"Move it away or use a new results_version."
                )
        rows.to_csv(path, mode='a', header=not path.exists(), index=False)


def _load_params(path: Optional[str], field: str, how_to_create: str) -> dict:
    if not path:  # None or "" (open("") would only say "No such file: ''")
        raise ValueError(f"config.{field} is not set ({path!r}). {how_to_create}")
    with open(path) as f:
        params = json.load(f)
    # Params files from older tuning code (no provenance) were tuned with a
    # different procedure and must not be used for paper runs.
    if "provenance" not in params:
        raise ValueError(
            f"config.{field} = {path} was written by older tuning code (no "
            f"'provenance'). Re-tune. {how_to_create}"
        )
    # XGBoost and NeuralProphet: the file must be tuned with the training loss of this run (TRAIN_LOSS;
    # files without the field were tuned with the default loss)
    if Path(path).name.startswith(("xgboost", "neuralprophet")):
        from models.training_loss import train_loss
        if (params.get("train_loss") or "default") != train_loss():
            raise ValueError(f"{path} was tuned with training loss '{params.get('train_loss') or 'default'}', "
                             f"the experiment uses '{train_loss()}' (TRAIN_LOSS). Re-tune. {how_to_create}")
    if params["provenance"].get("git_dirty"):
        print(f"WARNING: {path} was tuned with uncommitted code changes "
              f"(commit {params['provenance'].get('git_commit')})")
    return params


# Params-file field of the city config per (file prefix, tuning scenario), for the
# models whose params file may be left unset (None = newest file in results/tuning)
_NEWEST_PARAMS_FIELDS = {
    ("xgboost_ts", "clean_only"): "xgb_ts_params_file",
    ("xgboost_ts", "no_weather"): "xgb_ts_noweather_params_file",
    ("xgboost_ts", HOLSEASON_SCENARIO): "xgb_ts_holseason_params_file",
    ("xgboost", HOLSEASON_SCENARIO): "xgb_holseason_params_file",
    ("lightgbm", "clean_only"): "lgb_params_file",
    ("lightgbm", "no_weather"): "lgb_noweather_params_file",
    ("lightgbm", HOLSEASON_SCENARIO): "lgb_holseason_params_file",
    ("lightgbm_ts", "clean_only"): "lgb_ts_params_file",
    ("lightgbm_ts", "no_weather"): "lgb_ts_noweather_params_file",
    ("lightgbm_ts", HOLSEASON_SCENARIO): "lgb_ts_holseason_params_file",
    ("xgboost_direct", "clean_only"): "xgb_direct_params_file",
    ("xgboost_direct", "no_weather"): "xgb_direct_noweather_params_file",
    ("xgboost_direct", HOLSEASON_SCENARIO): "xgb_direct_holseason_params_file",
    ("lightgbm_direct", "clean_only"): "lgb_direct_params_file",
    ("lightgbm_direct", "no_weather"): "lgb_direct_noweather_params_file",
    ("lightgbm_direct", HOLSEASON_SCENARIO): "lgb_direct_holseason_params_file",
    # _CalFix models, tuned on the corrected calendar features (tune_*_ts.py --calfix)
    **{(f"{p}_calfix", sc): f"{p}_calfix_{sc}_params_file"
       for p in ("xgboost_ts", "lightgbm_ts") for sc in ("clean_only", "no_weather", HOLSEASON_SCENARIO)},
}
_TUNING_SCRIPTS = {"xgboost_ts": ("XGBoost_TS", "tune_xgboost_ts.py", "slurm/tune_xgboost_ts.sh"),
                   "xgboost": ("XGBoost", "tune_xgboost.py", None),
                   "lightgbm": ("LightGBM", "tune_lightgbm.py", "slurm/tune_lightgbm.sh lightgbm"),
                   "lightgbm_ts": ("LightGBM_TS", "tune_lightgbm_ts.py", "slurm/tune_lightgbm.sh lightgbm_ts"),
                   "xgboost_direct": ("XGBoost_Direct", "tune_direct.py --library xgboost", "slurm/tune_direct.sh"),
                   "lightgbm_direct": ("LightGBM_Direct", "tune_direct.py --library lightgbm", "slurm/tune_direct.sh"),
                   "xgboost_ts_calfix": ("XGBoost_TS_CalFix", "tune_xgboost_ts.py --calfix", "slurm/tune_calfix.sh"),
                   "lightgbm_ts_calfix": ("LightGBM_TS_CalFix", "tune_lightgbm_ts.py --calfix", "slurm/tune_calfix.sh")}


def tuned_params_path(config: ForecastConfig, prefix: str, scenario: str) -> tuple:
    """
    (path, field) of the params file of a tuned model: the file named in the city
    config (field), else the newest
    results/tuning/<prefix>_best_params_<city>_<scenario>_<n_train>_*.json.
    Also used by testing/preflight.py.
    """
    field = _NEWEST_PARAMS_FIELDS[(prefix, scenario)]
    path = getattr(config, field, None)
    if not path:
        label, script, job = _TUNING_SCRIPTS[prefix]
        pattern = tuning_params_glob(config, prefix, scenario)   # not the per-horizon files *_h<H>_*
        found = sorted(Path("results/tuning").glob(pattern))
        if not found:
            raise ValueError(f"No {label} params file results/tuning/{pattern}: run "
                             f"`python forecasting/models/tuning/{script} --scenario {scenario}`"
                             + (f" (sbatch {job})" if job else ""))
        path = str(found[-1])
        print(f"{label} ({scenario}, {config.dataset_name}): params file {path}", flush=True)
    return path, field


def _newest_params(config: ForecastConfig, prefix: str, scenario: str) -> dict:
    """Params of a model in _NEWEST_PARAMS_FIELDS (see tuned_params_path), checked:
    provenance, city and scenario; holiday_season also the covariates (holiday, season)."""
    path, field = tuned_params_path(config, prefix, scenario)
    cfg = _load_params(path, field, f"Run {_TUNING_SCRIPTS[prefix][1]}.")
    if cfg.get("scenario") != scenario or cfg.get("city") != config.dataset_name:
        raise ValueError(f"{path} was tuned for city '{cfg.get('city')}', scenario '{cfg.get('scenario')}', "
                         f"not '{config.dataset_name}', '{scenario}'.")
    if cfg.get("train_window", "rolling") != config.train_window:
        raise ValueError(f"{path} was tuned with train_window '{cfg.get('train_window', 'rolling')}', "
                         f"the experiment uses '{config.train_window}' (TRAIN_WINDOW).")
    if config.log_run_info and prefix.startswith("lightgbm") and "objectives_searched" not in cfg.get("tuning", {}):
        raise ValueError(f"{path} was tuned without the loss search (L2 only); re-tune (slurm/run_expanding_all.sh).")
    if (config.log_run_info and prefix.startswith("lightgbm")
            and cfg.get("tuning", {}).get("trial_scoring") != "refit_full_history"):
        raise ValueError(f"{path} was tuned with the early-stopped model scoring the trials (not a refit on the "
                         "whole history); move it away and re-tune (slurm/run_expanding_all.sh).")
    if prefix.endswith("_calfix") and cfg.get("calfix") is not True:
        raise ValueError(f"{path} was not tuned on the corrected calendar features (no 'calfix': true).")
    if scenario == HOLSEASON_SCENARIO:
        expected = WeatherProcessor(config).get_holiday_season_columns()
        if list(cfg.get("covariates_used") or []) != expected:
            raise ValueError(f"{path} was tuned with covariates {cfg.get('covariates_used')}, "
                             f"the experiment uses {expected}.")
    return cfg


def _xgb_ts_params(config: ForecastConfig, scenario: str) -> dict:
    """
    Params of XGBoost_TS (scenario clean_only) / XGBoost_TS_NoWeather (no_weather) /
    XGBoost_TS_HolSeason (holiday_season): the file named in the city config, else the
    newest results/tuning/xgboost_ts_best_params_<city>_<scenario>_<n_train>_*.json.
    """
    return _newest_params(config, "xgboost_ts", scenario)


# Model key -> (params-file prefix, tuning scenario, model class) of the LightGBM and
# direct models (params from the newest file, see _newest_params)
_NEWEST_MODELS = {
    "lightgbm": ("lightgbm", "clean_only", LightGBMForecaster),
    "lightgbm_noweather": ("lightgbm", "no_weather", LightGBMForecaster_NoWeather),
    "lightgbm" + HOLSEASON_KEY_SUFFIX: ("lightgbm", HOLSEASON_SCENARIO, LightGBMForecaster_HolSeason),
    "lightgbm_ts": ("lightgbm_ts", "clean_only", LightGBMTSForecaster),
    "lightgbm_ts_noweather": ("lightgbm_ts", "no_weather", LightGBMTSForecaster_NoWeather),
    "lightgbm_ts" + HOLSEASON_KEY_SUFFIX: ("lightgbm_ts", HOLSEASON_SCENARIO, LightGBMTSForecaster_HolSeason),
    # direct multi-step: params key in the file per library
    "xgboost_direct": ("xgboost_direct", "clean_only", XGBoostDirectForecaster),
    "xgboost_direct_noweather": ("xgboost_direct", "no_weather", XGBoostDirectForecaster_NoWeather),
    "xgboost_direct" + HOLSEASON_KEY_SUFFIX: ("xgboost_direct", HOLSEASON_SCENARIO, XGBoostDirectForecaster_HolSeason),
    "lightgbm_direct": ("lightgbm_direct", "clean_only", LightGBMDirectForecaster),
    "lightgbm_direct_noweather": ("lightgbm_direct", "no_weather", LightGBMDirectForecaster_NoWeather),
    "lightgbm_direct" + HOLSEASON_KEY_SUFFIX: ("lightgbm_direct", HOLSEASON_SCENARIO,
                                               LightGBMDirectForecaster_HolSeason),
}


def _newest_model(config: ForecastConfig, key: str) -> BaseForecaster:
    """LightGBM / direct model of key with the params of the newest (or configured) params
    file, checked like the XGBoost_TS files (see _newest_params)."""
    prefix, scenario, cls = _NEWEST_MODELS[key]
    cfg = _newest_params(config, prefix, scenario)
    if prefix == "xgboost_direct":
        return cls(n_lags=cfg["n_lags"], **cfg["xgb_params"])
    if prefix in ("lightgbm", "lightgbm_direct"):
        return cls(n_lags=cfg["n_lags"], **cfg["lgb_params"])
    return cls(**cfg["lgb_params"])


def _calfix_model(config: ForecastConfig, key: str) -> BaseForecaster:
    """Model of a CALFIX_MODEL_KEYS key (e.g. 'kumo_large_calfix_noweather')."""
    fam, variant = key.split("_calfix")
    i = {"": 0, "_noweather": 1, HOLSEASON_KEY_SUFFIX: 2}[variant]
    if fam.startswith("kumo_"):
        return _CALFIX_CLASSES["kumo"][i](fam.split("_", 1)[1])
    cls = _CALFIX_CLASSES[fam][i]
    if fam in _CALFIX_PARAMS:
        return cls(**_newest_params(config, f"{fam}_calfix", _CALFIX_SCENARIOS[i])[_CALFIX_PARAMS[fam]])
    return cls()


def build_models(config: ForecastConfig, keys: Optional[List[str]] = None) -> List[BaseForecaster]:
    """
    Build the forecasters with the tuned parameters from the params files named
    in the city config. Single source of truth for run_weather_baseline.py,
    run_experiments.main() and the tests. keys=None builds DEFAULT_MODEL_KEYS (the 12 variants of the
    main run, without Kumo, TabPFN-3, TimesFM-3, XGBoost_TS and the _HolSeason variants);
    only the params files of the requested models are read.
    Checked here: provenance present, and the scenario of
    xgb_noweather_params_file. City, n_train_samples, tuning period and the
    other scenarios are checked by testing/preflight.py.
    """
    if config is None:          # models without params files only (the tests)
        config = ForecastConfig()
    keys = list(DEFAULT_MODEL_KEYS) if keys is None else list(keys)
    unknown = [k for k in keys if k not in MODEL_KEYS]
    if unknown:
        raise ValueError(f"Unknown model keys {unknown}; available: {MODEL_KEYS}")
    if config.expanding:
        not_allowed = [k for k in keys if k not in EXPANDING_MODEL_KEYS]
        if not_allowed:
            raise ValueError(f"train_window='expanding' is only for {EXPANDING_MODEL_KEYS}; "
                             f"not for {not_allowed}")

    models = []
    for key in keys:
        if config.per_horizon_tuning and key in PER_HORIZON_KEYS:
            models.append(_per_horizon_model(config, key))      # revision: tuned per horizon
            continue
        if key == "tabpfn_calfix" + WEATHERONLY_KEY_SUFFIX:
            models.append(TabPFNPipelineForecaster_CalFix_WeatherOnly())
            continue
        if key in PER_HORIZON_KEYS and (key.endswith(WEATHERONLY_KEY_SUFFIX) or key.startswith("xgboost_perlead")):
            raise ValueError(f"{key}: the weather-only and per-lead XGBoost variants are tuned per horizon only; "
                             "run them with PROTOCOL=paper1r")
        if key == "seasonal_naive":
            models.append(SeasonalNaiveForecaster(seasonal_period=config.seasonal_period))
        elif key == WEEKLY_NAIVE_KEY:
            models.append(SeasonalNaiveForecaster(seasonal_period=WEEKLY_PERIOD, name="Seasonal_Naive_Weekly"))
        elif key in TABPFN35_CLASSES:
            models.append(TABPFN35_CLASSES[key]())
        elif key in _NEWEST_MODELS:
            models.append(_newest_model(config, key))
        elif key in CALFIX_MODEL_KEYS:
            models.append(_calfix_model(config, key))
        elif key in STAT_KEYS and config.stat_per_horizon:
            models.append(_stat_per_horizon_model(config, key))
        elif key in COV_STAT_KEYS:
            raise ValueError(f"{key} is tuned per horizon only: run it with STAT_PER_HORIZON=1")
        elif key in ("arima", "sarimax"):
            models.append(_stat_model(key, _load_params(getattr(config, STAT_KEYS[key][0]), STAT_KEYS[key][0],
                                                        "Run its tuning script.")))
        elif key == "xgboost":
            cfg = _load_params(config.xgb_params_file, "xgb_params_file", "Run tune_xgboost.py.")
            models.append(XGBoostForecaster(n_lags=cfg["n_lags"], **cfg["xgb_params"]))
        elif key == "xgboost_noweather":
            cfg = _load_params(config.xgb_noweather_params_file, "xgb_noweather_params_file",
                               "Run tune_xgboost.py --scenario no_weather for this city first.")
            if cfg.get("scenario") != "no_weather":
                raise ValueError(f"config.xgb_noweather_params_file = {config.xgb_noweather_params_file} "
                                 f"was tuned with scenario '{cfg.get('scenario')}', not 'no_weather'.")
            models.append(XGBoostForecaster_NoWeather(n_lags=cfg["n_lags"], **cfg["xgb_params"]))
        elif key in ("prophet", "neuralprophet", "neuralprophet_noweather"):
            cfg = _load_params(getattr(config, STAT_KEYS[key][0]), STAT_KEYS[key][0], "Run its tuning script.")
            if key == "neuralprophet_noweather" and cfg.get("scenario") != "no_weather":
                raise ValueError(f"{getattr(config, STAT_KEYS[key][0])} was tuned with scenario "
                                 f"'{cfg.get('scenario')}', not 'no_weather'.")
            models.append(_stat_model(key, cfg))
        elif key == "tabpfn":
            models.append(TabPFNPipelineForecaster())
        elif key == "tabpfn_noweather":
            models.append(TabPFNPipelineForecaster_NoWeather())
        elif key == "timesfm":
            models.append(TimesFMForecaster())
        elif key == "timesfm_noweather":
            models.append(TimesFMForecaster_NoWeather())
        elif key == "xgboost_ts":
            models.append(XGBoostTSForecaster(**_xgb_ts_params(config, "clean_only")["xgb_params"]))
        elif key == "xgboost_ts_noweather":
            models.append(XGBoostTSForecaster_NoWeather(**_xgb_ts_params(config, "no_weather")["xgb_params"]))
        elif key == "tabpfn3":
            models.append(TabPFN3Forecaster())
        elif key == "tabpfn3_noweather":
            models.append(TabPFN3Forecaster_NoWeather())
        elif key == "timesfm3":
            models.append(TimesFM3Forecaster())
        elif key == "timesfm3_noweather":
            models.append(TimesFM3Forecaster_NoWeather())
        # Holiday + season variants (not part of this paper)
        elif key == "tabpfn" + HOLSEASON_KEY_SUFFIX:
            models.append(TabPFNPipelineForecaster_HolSeason())
        elif key == "tabpfn3" + HOLSEASON_KEY_SUFFIX:
            models.append(TabPFN3Forecaster_HolSeason())
        elif key == "xgboost" + HOLSEASON_KEY_SUFFIX:
            cfg = _newest_params(config, "xgboost", HOLSEASON_SCENARIO)
            models.append(XGBoostForecaster_HolSeason(n_lags=cfg["n_lags"], **cfg["xgb_params"]))
        elif key == "xgboost_ts" + HOLSEASON_KEY_SUFFIX:
            models.append(XGBoostTSForecaster_HolSeason(**_xgb_ts_params(config, HOLSEASON_SCENARIO)["xgb_params"]))
        elif key in HOLSEASON_MODEL_KEYS:   # kumo_<size>_holseason
            size = key.split("_")[1]
            assert size in KUMO_SIZES and key == f"kumo_{size}{HOLSEASON_KEY_SUFFIX}"
            models.append(KumoForecaster_HolSeason(size))
        elif key in KUMO_MODEL_KEYS:
            size = key.split("_")[1]
            assert size in KUMO_SIZES
            models.append(KumoForecaster_NoWeather(size) if key.endswith("_noweather")
                          else KumoForecaster(size))
    for key, m in zip(keys, models):
        if not hasattr(m, "horizon_factory"):           # per-horizon models: done in their factory
            _configure_for_window(config, key, apply_model_seed(m))
    return models


class ForecastingExperiment:
    """Manages and runs forecasting experiments with W&B logging"""
    
    def __init__(
        self, 
        config: ForecastConfig, 
        output_dir: str = None,
        experiment_name: Optional[str] = None
    ):
        self.config = config
        self.cv = TimeSeriesCV(config)
        self.metrics_calc = MetricsCalculator()
        self.results = []
        self.failed_experiments = []

        
        # Setup output directory
        self.output_dir = Path(output_dir or config.output_dir)
        self.output_dir.mkdir(exist_ok=True)

        
        # Git commit of the code, written to every results row
        self.code_version = get_code_version()
        self.library_versions = get_library_versions()

        # Weights & Biases logging: off unless WANDB_MODE is set (online needs a W&B account)
        os.environ.setdefault("WANDB_MODE", "disabled")
        self.run_name = experiment_name or f"exp_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        wandb.init(
            project=config.wandb_project,
            entity=os.getenv('WANDB_ENTITY'),
            name=self.run_name,
            config={
                "dataset": config.dataset_name,
                "horizons": config.horizons,
                "n_folds": config.n_folds,
                "n_train_samples": config.n_train_samples,
                **self.code_version,
                "library_versions": self.library_versions,
            }
        )
        
        # Checkpoint file for recovery
        self.checkpoint_file = self.output_dir / f"checkpoint_{self.run_name}.json"
        self.completed_experiments = self._load_checkpoint()
        
        if config.verbose:
            print(f"W&B run: {wandb.run.url}")
            print(f"Run name: {self.run_name}")
        
    def _load_checkpoint(self) -> set:
        """Load completed experiments from checkpoint"""
        if self.checkpoint_file.exists():
            with open(self.checkpoint_file, 'r') as f:
                data = json.load(f)
            # A checkpoint from older code would silently skip experiments
            if 'code_version' not in data:
                raise RuntimeError(
                    f"{self.checkpoint_file} was written by older code (no code_version). "
                    f"Move it away (with the results files) or use a new results_version."
                )
            if data['code_version'].get('git_commit') != self.code_version['git_commit']:
                print(f"WARNING: resuming checkpoint from commit "
                      f"{data['code_version'].get('git_commit')}; current commit "
                      f"{self.code_version['git_commit']}. Completed experiments keep their old commit.")
            return set(tuple(x) for x in data.get('completed', []))
        return set()
    
    def _save_checkpoint(self, model_name: str, horizon: int, scenario: str):
        """Save checkpoint after completing experiment. Under file_lock, merged with what other
        processes of the same city and results_version (other model groups) wrote meanwhile."""
        self.completed_experiments.add((self.config.dataset_name, model_name, horizon, scenario))
        with file_lock(self.checkpoint_file):
            if self.checkpoint_file.exists():
                try:
                    with open(self.checkpoint_file) as f:
                        self.completed_experiments |= set(tuple(x) for x in json.load(f).get('completed', []))
                except (json.JSONDecodeError, OSError):
                    pass
            tmp = Path(str(self.checkpoint_file) + f".tmp{os.getpid()}")
            with open(tmp, 'w') as f:
                json.dump({
                    'completed': sorted(list(x) for x in self.completed_experiments),
                    'last_updated': datetime.now().isoformat(),
                    'code_version': self.code_version,
                }, f, indent=2)
            os.replace(tmp, self.checkpoint_file)
    

    def _revision_columns(self, model) -> dict:
        """Run information of the revision rows: protocol, repetition, seeds, the tuning file
        and horizon of the parameters, and where the run ran (runtimes are comparable only on the
        same hardware; gpu = the GPU torch sees, None = CPU only)."""
        return {
            'protocol': self.config.protocol,
            'repetition': self.config.repetition,
            'model_seed': os.environ.get("MODEL_SEED"),
            'mase_seasonal_period': self.config.mase_seasonal_period,
            'tuned_horizon': getattr(model, "tuned_horizon", None),
            'tuned_params_file': getattr(model, "tuned_params_file", None),
            **get_hardware_info(),
        }

    def _log_fold_error(self, model, horizon, fold_idx, error, traceback_text):
        error_msg = f"Error in {model.name} h={horizon} fold={fold_idx}: {error}"
        print(f"\n[ERROR] {error_msg}")
        error_log_path = Path(self.config.output_dir) / f"errors_{self.config.results_version}.log"
        with open(error_log_path, "a") as f:
            f.write(f"\n{'='*80}\n")
            f.write(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] ERROR: {error_msg}\n")
            f.write(f"{'='*80}\n")
            f.write(traceback_text)
        wandb.log({"error": error_msg})

    def run_single_experiment(
        self,
        model: BaseForecaster,
        df: pd.DataFrame,
        horizon: int,
        weather_scenario: str = "all_weather",
        verbose: bool = True
    ) -> Optional[tuple]:
        """
        Run CV for one model-horizon-scenario combination with W&B logging.
        
        Parameters
        ----------
        model : BaseForecaster
            Forecasting model to evaluate
        df : pd.DataFrame
            Full dataset
        horizon : int
            Forecast horizon in hours
        weather_scenario : str, default='all_weather'
            Weather scenario: 'all_weather', 'clean_only', or a degraded
            scenario (a key of config.degradation_scales)
        verbose : bool, default=True
            Print progress messages
            
        Returns
        -------
        Optional[tuple]
            (aggregated results dict, list of fold-level dicts), or None if
            skipped. A failed fold raises (the whole run is aborted).
        """

        # Skip if model doesn't use weather covariates and scenario is degraded
        # ('degraded' or a noise-magnitude sensitivity scenario). uses_weather() =
        # use_covariates, except for the holiday + season variants (also skipped).
        if not uses_weather(model) and self.config.is_degraded(weather_scenario):
            if verbose:
                print(f"[SKIP] {model.name} | h={horizon} | {weather_scenario} "
                    f"(model doesn't use weather covariates, equivalent to clean_only)")
            return None

        # STAT_PER_HORIZON: same settings as tuned at 24 h and complete 24-h-tuned results -> not run again
        if getattr(model, "same_as_24h", {}).get(horizon):
            n = len(self.cv.split(df, horizon, partial_last_fold=True))
            if _complete_24h_results(self.config, model.name, horizon, weather_scenario, n,
                                     self.__dict__.setdefault("_perh_cache", {})):
                print(f"[SKIP] {model.name} | h={horizon} | {weather_scenario} (settings tuned at {horizon} h = "
                      f"those tuned at 24 h; the complete 24-h-tuned results are used)")
                return None

        # Skip if already completed
        if (self.config.dataset_name, model.name, horizon, weather_scenario) in self.completed_experiments:
            if verbose:
                print(f"[SKIP] {model.name} | h={horizon} | {weather_scenario} (already completed)")
            return None

        if verbose:
            print(f"[RUN] {model.name} | h={horizon} | {weather_scenario}", end="", flush=True)

        # Revision: the model with the parameters tuned at this horizon
        factory = getattr(model, "horizon_factory", None)
        if factory:
            if horizon not in factory:
                raise RuntimeError(f"{model.name}: no parameters tuned at {horizon} h")
            model = factory[horizon]()

        # Initialize weather processor
        weather_proc = WeatherProcessor(self.config)

        # partial_last_fold=True: if the evaluation period is not a multiple of
        # the horizon, the last fold is scored on the remaining hours instead of
        # being dropped, so every horizon covers the same evaluation period.
        splits = self.cv.split(df, horizon, partial_last_fold=True)
        expected_folds = self.cv.expected_n_folds(horizon)
        eval_hours = self.cv.get_eval_hours()
        covered_hours = sum(len(test_df) for _, test_df in splits)
        if len(splits) != expected_folds or covered_hours != eval_hours:
            raise RuntimeError(
                f"{self.config.dataset_name} h={horizon}: {len(splits)} CV folds covering "
                f"{covered_hours} h, expected {expected_folds} folds covering {eval_hours} h. "
                f"Check the data for missing hourly timestamps."
            )
        fold_results = []
        fold_forecasts = []  # hourly forecasts, one DataFrame per successful fold

        # Models with parallel_folds (SARIMAX) fit their folds in parallel
        # worker processes, one math thread each; the folds are independent,
        # so the results are the same as one after another (fold_runner.py).
        n_workers = fold_workers() if getattr(model, "parallel_folds", False) else 1
        t_start = time.time()
        print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] START {self.config.dataset_name} | "
              f"{model.name} | h={horizon} | {weather_scenario} | {len(splits)} folds"
              + (f" | {n_workers} workers" if n_workers > 1 else ""), flush=True)

        if n_workers > 1:
            outcomes = run_folds_parallel(
                self.config, model, weather_proc, splits, weather_scenario,
                horizon, self.run_name, self.code_version, n_workers,
            )
            for fold_idx, outcome in enumerate(outcomes):
                if outcome[0] == "error":
                    # First failing fold, as in a sequential run
                    self._log_fold_error(model, horizon, fold_idx, outcome[1], outcome[2])
                    raise RuntimeError(outcome[1])
                fold_results.append(outcome[1])
                fold_forecasts.append(outcome[2])
        else:
            for fold_idx, (train_df, test_df) in enumerate(splits):
                try:
                    # Inside the try: an error in the input preparation (e.g. the
                    # weather degradation) is written to the errors log with its
                    # traceback, like a model error.
                    metrics, forecasts = run_fold(
                        self.config, model, weather_proc, train_df, test_df,
                        weather_scenario, horizon, fold_idx, self.run_name, self.code_version,
                    )
                except Exception as e:
                    import traceback
                    self._log_fold_error(model, horizon, fold_idx, str(e), traceback.format_exc())
                    # Abort only this model/horizon/scenario. run_all_experiments()
                    # catches the exception, leaves it uncheckpointed, and continues.
                    raise
                fold_results.append(metrics)
                fold_forecasts.append(forecasts)

                if verbose and (fold_idx + 1) % 5 == 0:
                    print(".", end="", flush=True)

        # Not reachable at present: a fold error re-raises above, so every
        # completed run has all folds (n_failed_folds = 0; the column is kept
        # for schema compatibility).
        if len(fold_results) == 0:
            print(f" [FAILED] All folds failed")
            return None
        n_failed_folds = expected_folds - len(fold_results)
        if n_failed_folds > 0:
            # Would mean fewer folds than the other models (not comparable).
            print(f"\n[WARN] {model.name} | h={horizon} | {weather_scenario}: "
                  f"{n_failed_folds}/{expected_folds} folds failed (see errors log)")

        # Aggregate fold results. Folds whose test window is fully imputed
        # have NaN metrics; pandas mean/std skip them (skipna).
        results_df = pd.DataFrame(fold_results)
        aggregated = {
            'dataset': self.config.dataset_name,
            'run_name': self.run_name,
            'version': self.config.results_version,
            **self.code_version,
            'library_versions': json.dumps(self.library_versions, sort_keys=True),
            'timestamp': datetime.now().isoformat(),
            'model': model.name,
            'horizon': horizon,
            'weather_scenario': weather_scenario,
            **({'train_window': self.config.train_window,
                'refit_every_h': self.config.refit_every_h} if self.config.log_run_info else {}),
            **(self._revision_columns(model) if self.config.protocol == "paper1r" else {}),
            'model_uses_covariates': model.use_covariates,
            'degradation_seed': self.config.degradation_seed,
            'degradation_model': self.config.degradation_label(),
            'num_weather_vars': results_df['num_weather_vars'].iloc[0] if len(results_df) > 0 else 0,
            'n_folds': len(fold_results),
            'n_failed_folds': n_failed_folds,
            'MAE_mean': results_df['MAE'].mean(),
            'MAE_std': results_df['MAE'].std(),
            'RMSE_mean': results_df['RMSE'].mean(),
            'RMSE_std': results_df['RMSE'].std(),
            'MASE_mean': results_df['MASE'].mean(),
            'MASE_std': results_df['MASE'].std(),
            'sMAPE_mean': results_df['sMAPE'].mean(),
            'sMAPE_std': results_df['sMAPE'].std(),
            'total_test_imputed': results_df['test_imputed'].sum(),
            'total_train_imputed': results_df['train_imputed'].sum(),
            'folds_with_imputed_test': (results_df['test_imputed'] > 0).sum(),
            'total_test_hours': results_df['test_hours'].sum(),
            'partial_folds': (results_df['test_hours'] < horizon).sum(),
            'total_test_scored': results_df['test_scored'].sum(),
            'folds_without_scored_test': (results_df['test_scored'] == 0).sum(),
            'folds_with_convergence_warnings': int((results_df['convergence_warnings'] > 0).sum()),
            # Runtime (seconds) over successful folds
            'fit_time_mean_s': results_df['fit_time_s'].mean(),
            'predict_time_mean_s': results_df['predict_time_s'].mean(),
            'runtime_mean_s': results_df['runtime_s'].mean(),
            'runtime_std_s': results_df['runtime_s'].std(),
            'fit_time_total_s': results_df['fit_time_s'].sum(),
            'predict_time_total_s': results_df['predict_time_s'].sum(),
            'runtime_total_s': results_df['runtime_s'].sum(),
        }

        # Log aggregated results to W&B
        wandb.log({
            f"{model.name}_{weather_scenario}_h{horizon}_MAE": aggregated['MAE_mean'],
            f"{model.name}_{weather_scenario}_h{horizon}_RMSE": aggregated['RMSE_mean'],
            f"{model.name}_{weather_scenario}_h{horizon}_MASE": aggregated['MASE_mean'],
            f"{model.name}_{weather_scenario}_h{horizon}_sMAPE": aggregated['sMAPE_mean'],
            f"{model.name}_{weather_scenario}_h{horizon}_runtime_mean_s": aggregated['runtime_mean_s'],
            f"{model.name}_{weather_scenario}_h{horizon}_runtime_total_s": aggregated['runtime_total_s'],
        })

        # Write results after every experiment, BEFORE the checkpoint: an
        # interrupted run (e.g. cluster time limit) then loses nothing, and a
        # checkpointed experiment always has its rows on disk. The forecasts
        # file is written first, so a failure there leaves the results files
        # untouched.
        self.results.append(aggregated)
        filename_agg = self.output_dir / f"results_master_{self.config.results_version}.csv"
        filename_detailed = self.output_dir / f"detailed_results_master_{self.config.results_version}.csv"
        filename_forecasts = (self.output_dir /
                              f"forecasts_{self.config.dataset_name}_{self.config.results_version}.csv")
        _append_rows(filename_forecasts, pd.concat(fold_forecasts, ignore_index=True))
        _append_rows(filename_detailed, pd.DataFrame(fold_results))
        _append_rows(filename_agg, pd.DataFrame([aggregated]))
        self._save_checkpoint(model.name, horizon, weather_scenario)

        # Log all folds as table
        try:   # W&B is a log only (the results are saved above)
            fold_table = wandb.Table(dataframe=pd.DataFrame(fold_results).astype(str))
            wandb.log({f"{model.name}_{weather_scenario}_h{horizon}_folds": fold_table})
        except Exception as e:  # noqa: BLE001
            print(f"WARNING: W&B fold table not logged ({type(e).__name__}: {e})")

        if verbose:
            print(f" [DONE] ({len(fold_results)} folds) | MAE: {aggregated['MAE_mean']:.1f}")
        n_conv = aggregated['folds_with_convergence_warnings']
        print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] DONE  {self.config.dataset_name} | "
              f"{model.name} | h={horizon} | {weather_scenario} | MAE {aggregated['MAE_mean']:.1f} | "
              f"{(time.time() - t_start) / 60:.1f} min"
              + (f" | not converged in {n_conv} folds" if n_conv else ""), flush=True)

        return aggregated, fold_results

    def run_all_experiments(
        self,
        models: List[BaseForecaster],
        df: pd.DataFrame,
        scenarios: List[str] = None,
        verbose: bool = True
    ) -> pd.DataFrame:
        """
        Run all model-horizon-scenario combinations.
        
        Parameters
        ----------
        models : List[BaseForecaster]
            List of forecasting models to evaluate
        df : pd.DataFrame
            Full dataset
        scenarios : List[str], optional
            List of weather scenarios to test. If None, uses config.weather_scenarios
        verbose : bool, default=True
            Print progress messages
            
        Returns
        -------
        pd.DataFrame
            Results dataframe with all completed experiments
        """
        if scenarios is None:
            scenarios = self.config.weather_scenarios

        # On resume, reload previously completed results from CSV
        filename_agg = self.output_dir / f"results_master_{self.config.results_version}.csv"
        if filename_agg.exists():
            existing = pd.read_csv(filename_agg)
            self.results = existing.to_dict('records')
            # Rows from other code versions must not be mixed into one paper run
            if 'git_commit' not in existing.columns:
                raise RuntimeError(
                    f"{filename_agg} has no git_commit column (written by older code). "
                    f"Move it and its checkpoint/detailed files away, or use a new results_version."
                )
            other = sorted(set(existing['git_commit'].dropna()) - {self.code_version['git_commit']})
            if other:
                print(f"WARNING: {filename_agg} contains rows from other commits: {other}. "
                      f"Current commit: {self.code_version['git_commit']}")

        
        # Calculate total experiments (accounting for skipped combinations)
        total = 0
        for scenario in scenarios:
            for model in models:
                # Count only if model will run
                if not (not uses_weather(model) and self.config.is_degraded(scenario)):
                    total += len(self.config.horizons)
        
        completed = len(self.completed_experiments)
        
        if verbose:
            print(f"Experiments: {len(models)} models x {len(self.config.horizons)} horizons x {len(scenarios)} scenarios")
            print(f"Total: {total} (some skipped for models without covariates)")
            if completed > 0:
                print(f"Resuming from checkpoint: {completed} already completed")

        all_fold_results = []
        
        for scenario in scenarios:
            for model in models:
                # Skip models without (weather) covariates for the degraded scenarios
                if not uses_weather(model) and self.config.is_degraded(scenario):
                    if verbose:
                        print(f"[SKIP] {model.name} for {scenario} (no weather covariates)\n")
                    continue
                
                for horizon in self.config.horizons:
                    if self.config.only_horizons and horizon not in self.config.only_horizons:
                        continue
                    try:
                        result = self.run_single_experiment(
                            model, df, horizon, scenario, verbose
                        )
                    except Exception as e:
                        # Fail only this model/horizon/scenario. Successful
                        # experiments are already saved/checkpointed; this one is
                        # deliberately left uncheckpointed so a rerun retries it.
                        self.failed_experiments.append(
                            (model.name, horizon, scenario, str(e))
                        )
                        print(
                            f"[FAILED EXPERIMENT] {model.name} | h={horizon} | "
                            f"{scenario}: {e}"
                        )
                        result = None

                    if result is not None:
                        aggregated, fold_results = result
                        all_fold_results.extend(fold_results)
                    completed += 1

                    if verbose:
                        print(f"Progress: {completed}/{total}\n")
        
        results_df = pd.DataFrame(self.results)
        
        # Log final results table to W&B
        # (W&B is a log only; the results are in the CSV files. Rows reloaded from the CSV files and new rows
        # can differ in type, e.g. model_seed as a number or as text, which wandb.Table rejects: log the table
        # as text, and never let W&B fail a run whose results are saved.)
        if len(results_df) > 0:
            try:
                summary = results_df.groupby(['model', 'weather_scenario'])[['MAE_mean', 'RMSE_mean', 'MASE_mean']].mean()
                wandb.log({
                    "results_table": wandb.Table(dataframe=results_df.astype(str)),
                    "results_summary": wandb.Table(dataframe=summary.reset_index())
                })
            except Exception as e:  # noqa: BLE001
                print(f"WARNING: W&B results table not logged ({type(e).__name__}: {e}); the CSV results are complete.")



        # Save detailed fold results
        self.detailed_results = all_fold_results

        if self.failed_experiments:
            failed = ", ".join(
                f"{model}/h{horizon}/{scenario}"
                for model, horizon, scenario, _ in self.failed_experiments
            )
            raise RuntimeError(
                f"{len(self.failed_experiments)} experiment(s) failed: {failed}. "
                "Successful experiments were saved and checkpointed; rerun main.py "
                "to retry the failed combinations."
            )

        return results_df
    

    def save_results(self, results_df: pd.DataFrame) -> str:
        """
        Rewrite the aggregated results file without duplicate rows. Aggregated
        and fold-level rows are already written after every experiment
        (run_single_experiment), so nothing is lost if this is never reached.
        """

        # Aggregated results - APPEND mode
        filename_agg = self.output_dir / f"results_master_{self.config.results_version}.csv"
        with file_lock(filename_agg):      # other processes may append to the same file meanwhile
            if filename_agg.exists():
                existing = pd.read_csv(filename_agg)
                results_df = pd.concat([existing, results_df], ignore_index=True)
                results_df = results_df.drop_duplicates(
                    subset=['dataset', 'model', 'horizon', 'weather_scenario', 'run_name'],
                    keep='last'
                )
            results_df.to_csv(filename_agg, index=False)

        if self.config.verbose:
            print(f"Results appended to: {filename_agg}")
        return str(filename_agg)

    def finish(self):
        """Cleanly close the W&B run. Safe to call multiple times."""
        if wandb.run is not None:
            wandb.finish()
            

def compute_and_log_comparative_metrics(config, log_wandb=True):
    """Compute + save comparative metrics from the AGGREGATED results file.

    Tasks are (dataset, horizon, weather_scenario), pooled across all
    datasets; one comparison per (model, weather_scenario). Run this ONCE
    after all cities have finished (main.py calls it when all *selected*
    cities succeeded; it uses whatever rows results_master_{version}.csv
    holds at that moment).
    """
    filename_agg = Path(config.output_dir) / f"results_master_{config.results_version}.csv"
    comparative_df = MetricsCalculator.compute_and_save_comparative_metrics(
        filename_agg, config.output_dir, config.results_version,
        baseline_model=config.baseline_model,
    )
    if log_wandb and wandb.run is not None:
        wandb.log({"comparative_metrics": wandb.Table(dataframe=comparative_df)})
        for _, row in comparative_df.iterrows():
            # scenario in the key: one comparison per (model, scenario)
            key = f"{row['model']}_{row['weather_scenario']}_vs_{row['baseline']}"
            wandb.log({
                f"{key}_win_rate": row['win_rate'],
                f"{key}_win_rate_ci_lower": row['win_rate_ci_lower'],
                f"{key}_win_rate_ci_upper": row['win_rate_ci_upper'],
                f"{key}_skill_score": row['skill_score'],
                f"{key}_skill_score_ci_lower": row['skill_score_ci_lower'],
                f"{key}_skill_score_ci_upper": row['skill_score_ci_upper'],
            })
    if config.verbose:
        print("\nComparative metrics vs", config.baseline_model)
        print(comparative_df[['model', 'weather_scenario', 'n_tasks', 'win_rate', 'skill_score']].to_string(index=False))
    return comparative_df


def main(config: Optional[ForecastConfig] = None):
    """
    Main execution. Without a config, the city is taken from --city:
        python forecasting/run_experiments.py --city {seoul,washington,london}
    Runs every scenario in config.weather_scenarios (all_weather included)
    under the run name baseline_models_{version}. Not used for the v7 paper
    runs: use main.py (run_weather_baseline.main()).
    """
    if config is None:
        import argparse
        parser = argparse.ArgumentParser(description="Run all baseline experiments for one city")
        parser.add_argument("--city", type=str, required=True,
                            choices=__import__("cities").ALL_CITY_NAMES)
        args = parser.parse_args()
        from cities import get_config
        config = get_config(args.city)

    df, dataset_name = load_and_prepare_data(config)
    if config.dataset_name is None:
        config.dataset_name = dataset_name
    if config.experiment_name is None or config.experiment_name.startswith("None"):
        config.experiment_name = f"{config.dataset_name}_{config.results_version}"

    models = build_models(config)

    experiment = ForecastingExperiment(
        config=config,
        output_dir=config.output_dir,
        experiment_name=f"baseline_models_{config.results_version}"
    )

    try:
        results_df = experiment.run_all_experiments(models, df, verbose=True)

        print("\n" + "="*70)
        print("RESULTS SUMMARY")
        print("="*70)
        print("\nBy Model:")
        print(results_df.groupby('model')[['MAE_mean', 'RMSE_mean', 'MASE_mean']].mean().round(2))
        print("\nBy Horizon:")
        print(results_df.groupby('horizon')[['MAE_mean', 'RMSE_mean', 'MASE_mean']].mean().round(2))

        experiment.save_results(results_df)
        
    except KeyboardInterrupt:
        print("\n\nInterrupted - Progress saved to checkpoint")
        raise
    except Exception as e:
        import traceback
        error_log_path = Path(config.output_dir) / f"errors_{config.results_version}.log"
        error_log_path.parent.mkdir(exist_ok=True)
        print(f"\n[FAILED] {config.dataset_name}: {e}")
        print(f"  See {error_log_path} for details")
        with open(error_log_path, "a") as f:
            f.write(f"\n{'='*80}\n")
            f.write(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] FAILED: {config.dataset_name}\n")
            f.write(f"{'='*80}\n")
            traceback.print_exc(file=f)
        raise
    finally:
        experiment.finish()



if __name__ == "__main__":
    main()