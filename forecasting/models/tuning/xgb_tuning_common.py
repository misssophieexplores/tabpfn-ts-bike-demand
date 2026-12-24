"""
Shared by the tuning of the two XGBoost models (tune_direct.py, tune_xgboost_ts.py): covariates per
scenario, search space and early stopping. The number of trees is not searched: early stopping on the
last 15 % (min 24 rows) of each training window gives it.
"""
from typing import Dict, List

import pandas as pd

from config import ForecastConfig
from models.base import WEATHERONLY_NAME_SUFFIX, WEATHERONLY_SCENARIO
from models.training_loss import xgb_loss_params

EARLY_STOPPING_ROUNDS = 50
MAX_ESTIMATORS = 3000
EVAL_FRAC = 0.15
MIN_EVAL_SIZE = 24
HORIZONS = (6, 24, 48, 168)
# Tuning scenario -> suffix of the model name
SCENARIO_SUFFIX = {"clean_only": "", "no_weather": "_NoWeather", WEATHERONLY_SCENARIO: WEATHERONLY_NAME_SUFFIX}


def select_covariates(config: ForecastConfig, df: pd.DataFrame, scenario: str) -> List[str]:
    """Covariates as in the experiment. clean_only: weather + holiday + season; weather_only: weather;
    no_weather: none."""
    if scenario not in SCENARIO_SUFFIX:
        raise ValueError(f"scenario must be one of {tuple(SCENARIO_SUFFIX)}")
    if scenario == "no_weather":
        return []
    weather = list(config.weather_degradation_mapping)
    missing = [c for c in weather if c not in df.columns]
    if missing:
        raise ValueError(f"data file has no column(s) {missing}: replace the data folder")
    if scenario == WEATHERONLY_SCENARIO:
        return weather
    return weather + [c for c in (config.holiday_col, config.season_col) if c and c in df.columns]


def suggest_params(trial) -> Dict:
    """Search space (with early stopping, n_estimators = cap)."""
    return {
        **xgb_loss_params(),
        "random_state": 42,
        "tree_method": "hist",
        "n_jobs": -1,
        "n_estimators": MAX_ESTIMATORS,
        "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
        "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.2, log=True),
        "max_depth": trial.suggest_int("max_depth", 2, 12),
        "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 80.0),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "gamma": trial.suggest_float("gamma", 0.0, 20.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 50.0, log=True),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-10, 5.0, log=True),
    }


def final_params(best_trial_params: Dict, n_estimators: int) -> Dict:
    """Parameters of the experiment's model: the best trial with a fixed number of trees."""
    return {**xgb_loss_params(), "random_state": 42, "tree_method": "hist",
            "n_jobs": -1, "n_estimators": int(n_estimators), **best_trial_params}
