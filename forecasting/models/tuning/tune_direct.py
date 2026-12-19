"""
Direct multi-step XGBoost / LightGBM Hyperparameter Tuning (Optuna TPE + early stopping), v8

Models: models/direct_models.py (XGBoost_Direct*, LightGBM_Direct*: one model for all
lead times, lead as a feature, no recursion). Same procedure as tune_xgboost.py:
- n_lags and the hyperparameters jointly in ONE Optuna TPE (multivariate) study; same
  trials, seed, n_lags options, folds (last config.tune_folds folds before the cutoff,
  horizon config.tune_horizon = 24 h, so leads 1..24) and objective (mean MAE, imputed
  hours excluded); covariates by --scenario (select_covariates of tune_xgboost.py).
- n_estimators not searched: early stopping on the last 15 % (min 24) hours of each
  training window, split by TIME: fit rows have their target before the split, early-
  stopping rows have their origin at or after it (no target in both). Final
  n_estimators = mean best iteration. A trial is scored with a refit on all rows of the
  training window (tune_lightgbm.TRIAL_SCORING).
- Search space: XGBoost as tune_xgboost.py, LightGBM as tune_lightgbm.py.
- Validation and everything after tuning: the model class itself (no early stopping),
  so tuning and experiment build the same tables (direct_training_table / direct_predict_table).
- TRAIN_WINDOW=expanding (not used in this paper): the folds train
  on all hours up to their origin, refitted (with early stopping) only every
  config.refit_every_h hours as in the experiment; n_lags options + 336; files *_expanding_*.
- Saves results/tuning/<library>_direct_best_params_<city>_<scenario>_<n_train>_<timestamp>.json
  (newest file per city/scenario used by run_experiments.build_models).

Run:
    python forecasting/models/tuning/tune_direct.py --library xgboost --scenario clean_only
    python forecasting/models/tuning/tune_direct.py --library lightgbm --scenario no_weather --city seoul
or on the cluster: sbatch slurm/tune_direct.sh   (both libraries, all cities and scenarios)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # forecasting/

import argparse
import json
import os
from datetime import datetime
from typing import Dict, List, Optional

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
import xgboost as xgb

optuna.logging.set_verbosity(optuna.logging.WARNING)

from cities import ALL_CITY_NAMES, CITY_NAMES
from config import ForecastConfig
from evaluation.cv import TimeSeriesCV
from evaluation.metrics import MetricsCalculator
from features import TIME_FEATURES, prepare_xgboost_features
from models.base import HOLSEASON_NAME_SUFFIX, HOLSEASON_SCENARIO, WEATHERONLY_NAME_SUFFIX, WEATHERONLY_SCENARIO
from models.training_loss import xgb_loss_params, train_loss
from models.direct_models import (LightGBMDirectForecaster, XGBoostDirectForecaster, XGBoostPerLeadForecaster,
                                  LEAD_COL, lead_training_table,
                                  direct_predict_matrix, direct_predict_table, direct_training_matrix,
                                  direct_training_table, origin_stride)
from models.lightgbm_models import NumpyLGBMRegressor, NumpyLGBMRegressor32
from models.tuning.tune_lightgbm import OBJECTIVES as LGB_OBJECTIVES
from models.tuning.tune_lightgbm import TRIAL_SCORING
from models.tuning.tune_lightgbm import final_params as lgb_final_params
from models.tuning.tune_lightgbm import suggest_params as lgb_suggest_params
from models.tuning.tune_xgboost import (EARLY_STOPPING_ROUNDS, EVAL_FRAC, MAX_ESTIMATORS,
                                        MIN_EVAL_SIZE, select_covariates)
from evaluation.cv import params_file_tag, tuning_folds
from provenance import check_output_dir, save_params_json
from run_experiments import load_and_prepare_data

LIBRARIES = ("xgboost", "lightgbm")
SCENARIOS = ("clean_only", "no_weather", HOLSEASON_SCENARIO, WEATHERONLY_SCENARIO)
PARAMS_KEY = {"xgboost": "xgb_params", "lightgbm": "lgb_params"}
MODEL_CLASS = {"xgboost": XGBoostDirectForecaster, "lightgbm": LightGBMDirectForecaster}
BASE_NAME = {"xgboost": "XGBoost_Direct", "lightgbm": "LightGBM_Direct"}
SUFFIX = {"clean_only": "", "no_weather": "_NoWeather", HOLSEASON_SCENARIO: HOLSEASON_NAME_SUFFIX,
          WEATHERONLY_SCENARIO: WEATHERONLY_NAME_SUFFIX}


def xgb_suggest_params(trial: optuna.Trial) -> Dict:
    """Search space of tune_xgboost.py (with early stopping, n_estimators = cap)."""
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


def xgb_final_params(best_trial_params: Dict, n_estimators: int) -> Dict:
    return {**xgb_loss_params(), "random_state": 42, "tree_method": "hist",
            "n_jobs": -1, "n_estimators": int(n_estimators), **best_trial_params}


def fold_inputs(train_df: pd.DataFrame, test_df: pd.DataFrame, config: ForecastConfig) -> dict:
    """Inputs of one fold as in the experiments: covariates + calendar features."""
    covs = config.weather_covariates
    calc = MetricsCalculator()
    return {
        "y_train": train_df[config.target_col].values.astype(float),
        "y_test": test_df[config.target_col].values.astype(float),
        "X_train": prepare_xgboost_features(train_df, config.date_col, train_df[covs] if covs else None),
        "X_test": prepare_xgboost_features(test_df, config.date_col, test_df[covs] if covs else None),
        "train_mask": calc.observed_mask(train_df, config.functioning_day_col),
        "test_mask": calc.observed_mask(test_df, config.functioning_day_col),
    }


def fit_early_stopping(library: str, params: Dict, y: np.ndarray, X: pd.DataFrame,
                       n_lags: int, horizon: int, float32: bool = False, refit: bool = False):
    """Fit on the (origin, lead) rows whose target lies before the last EVAL_FRAC hours,
    early stopping on the rows whose origin lies in them; returns (model, best n_estimators).
    float32: one float32 matrix (expanding training window), as the experiment's model.
    refit: the returned model is a REFIT on all rows with the best number of trees, as the
    experiment's model (tune_lightgbm.TRIAL_SCORING); False: the early-stopped model."""
    if float32:
        feats, _, target, origins, targets = direct_training_matrix(y, X, n_lags, horizon)
    else:
        feats, target, origins, targets = direct_training_table(y, X, n_lags, horizon)
    split = len(y) - max(MIN_EVAL_SIZE, int(len(y) * EVAL_FRAC))
    fit_rows, es_rows = targets < split, origins >= split
    if not es_rows.any():
        raise ValueError("no early-stopping rows: horizon too long for the training window")
    X_fit, y_fit = feats[fit_rows], target[fit_rows]
    X_es, y_es = feats[es_rows], target[es_rows]
    if library == "xgboost":
        model = xgb.XGBRegressor(**params)
        model.fit(X_fit, y_fit, eval_set=[(X_es, y_es)], verbose=False)
        best = int(model.best_iteration) + 1
        if refit:
            del X_fit, X_es
            model = xgb.XGBRegressor(**{**{k: v for k, v in params.items() if k != "early_stopping_rounds"},
                                        "n_estimators": best})
            model.fit(feats, target)
        return model, best
    cls = NumpyLGBMRegressor32 if float32 else NumpyLGBMRegressor
    model = cls(**params)
    model.fit(X_fit, y_fit, eval_set=[(X_es, y_es)],
              callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)])
    best = int(model.best_iteration_)
    if refit:
        del X_fit, X_es
        model = cls(**{**params, "n_estimators": best})
        model.fit(feats, target)
    return model, best


def tuning_leads(horizon: int, k: int) -> List[int]:
    """The k lead times (spread over 1..horizon, first and last included) on which the per-lead variant is
    tuned (--tune-leads k; 0 = all). Tuning every lead model costs too much at long horizons (168 models
    per window); the tuned hyperparameters are shared by all lead models of the horizon."""
    if not k or k >= horizon:
        return list(range(1, horizon + 1))
    return sorted(set(int(round(x)) for x in np.linspace(1, horizon, k)))


def fit_per_lead_early_stopping(params: Dict, y: np.ndarray, X: pd.DataFrame, n_lags: int,
                                leads_to_fit: List[int]):
    """One model per lead time (XGBoostPerLeadForecaster), each with early stopping: for lead h, the rows of
    lead h in time order (lead_training_table); early stopping on the last EVAL_FRAC (min MIN_EVAL_SIZE)
    of them, fitted on the rest (rows of the same lead never share a target), then a refit on all rows of
    lead h with the best number of trees, as the experiment's model. Returns ({lead: model}, best
    n_estimators per lead)."""
    models, bests = {}, []
    for h in leads_to_fit:
        feats, target = lead_training_table(y, X, n_lags, h)
        n_es = max(MIN_EVAL_SIZE, int(len(target) * EVAL_FRAC))
        if len(target) - n_es < MIN_EVAL_SIZE:
            raise ValueError(f"lead {h}: {len(target)} rows, too few for early stopping")
        model = xgb.XGBRegressor(**params)
        model.fit(feats.iloc[:-n_es], target[:-n_es], eval_set=[(feats.iloc[-n_es:], target[-n_es:])],
                  verbose=False)
        best = int(model.best_iteration) + 1
        model = xgb.XGBRegressor(**{**{k: v for k, v in params.items() if k != "early_stopping_rounds"},
                                    "n_estimators": best})
        model.fit(feats, target)
        models[h] = model
        bests.append(best)
    return models, bests


def predict_lead_models(models: Dict[int, object], y: np.ndarray, X_future: pd.DataFrame, n_lags: int,
                        horizon: int) -> np.ndarray:
    """Forecast of leads 1..horizon from the origin = last hour of y; NaN for the leads without a model."""
    X_te = direct_predict_table(y, X_future, n_lags, horizon).drop(columns=LEAD_COL)
    y_pred = np.full(horizon, np.nan)
    for h, model in models.items():
        y_pred[h - 1] = float(np.asarray(model.predict(X_te.iloc[[h - 1]]))[0])
    return y_pred


def predict_per_lead_early_stopping(params: Dict, y: np.ndarray, X: pd.DataFrame, X_future: pd.DataFrame,
                                    n_lags: int, horizon: int, leads_to_fit: Optional[List[int]] = None):
    """fit_per_lead_early_stopping + forecast. Returns (forecast of leads 1..horizon, NaN for leads not
    fitted; mean best n_estimators over the leads)."""
    models, bests = fit_per_lead_early_stopping(params, y, X, n_lags, leads_to_fit or list(range(1, horizon + 1)))
    return predict_lead_models(models, y, X_future, n_lags, horizon), int(np.mean(bests))


def evaluate_params_on_fold(fold: dict, library: str, params: Dict, n_lags: int,
                            use_early_stopping: bool = True, per_lead: bool = False, tune_leads: int = 0):
    """Returns (MAE, RMSE, best_n_estimators). Without early stopping the experiment's
    model class is used (identical forecasts to the experiments). per_lead: one model per lead
    time (XGBoostPerLeadForecaster); with early stopping (the trials) scored on the tuning_leads only."""
    horizon = len(fold["y_test"])
    if per_lead and use_early_stopping:
        sel = tuning_leads(horizon, tune_leads)
        y_pred, best_iteration = predict_per_lead_early_stopping(params, fold["y_train"], fold["X_train"],
                                                                 fold["X_test"], n_lags, horizon, sel)
        i = np.asarray(sel) - 1
        m = MetricsCalculator().calculate_all(
            fold["y_test"][i], y_pred[i], fold["y_train"],
            test_mask=np.asarray(fold["test_mask"])[i], train_mask=fold["train_mask"])
        return float(m["MAE"]), float(m["RMSE"]), best_iteration
    elif per_lead:
        model = XGBoostPerLeadForecaster(n_lags=n_lags, **params)
        model.fit(fold["y_train"], fold["X_train"])
        y_pred = model.predict(horizon, fold["X_test"])
        best_iteration = params.get("n_estimators", MAX_ESTIMATORS)
    elif use_early_stopping:
        model, best_iteration = fit_early_stopping(library, params, fold["y_train"], fold["X_train"],
                                                   n_lags, horizon, refit=True)
        X_te = direct_predict_table(fold["y_train"], fold["X_test"], n_lags, horizon)
        y_pred = np.asarray(model.predict(X_te), dtype=float)
    else:
        model = MODEL_CLASS[library](n_lags=n_lags, **params)
        model.fit(fold["y_train"], fold["X_train"])
        y_pred = model.predict(horizon, fold["X_test"])
        best_iteration = params.get("n_estimators", MAX_ESTIMATORS)
    metrics = MetricsCalculator().calculate_all(
        fold["y_test"], y_pred, fold["y_train"],
        test_mask=fold["test_mask"], train_mask=fold["train_mask"],
    )
    return float(metrics["MAE"]), float(metrics["RMSE"]), best_iteration


def evaluate_folds_refit_every(folds: List[dict], library: str, params: Dict, n_lags: int,
                               refit_every: int, use_early_stopping: bool = True, per_lead: bool = False,
                               tune_leads: int = 0):
    """
    Expanding training window: the tuning folds in time order, refitted (with early
    stopping) only when at least refit_every new hours are available, as the
    experiment's model (XGBoostDirectForecaster.refit_every). Without early stopping
    the experiment's model class itself is used. Returns per fold (MAE, RMSE) and the
    best iterations of the refits.
    """
    calc = MetricsCalculator()
    out, best_iters = [], []
    model, n_fit, exp_model = None, None, None
    if not use_early_stopping:
        exp_model = (XGBoostPerLeadForecaster if per_lead else MODEL_CLASS[library])(n_lags=n_lags, **params)
        exp_model.refit_every = refit_every
    for fold in folds:
        y_tr = fold["y_train"]
        horizon = len(fold["y_test"])
        if use_early_stopping and per_lead:
            sel = tuning_leads(horizon, tune_leads)
            if model is None or not 0 <= len(y_tr) - n_fit < refit_every:
                model, bests = fit_per_lead_early_stopping(params, y_tr, fold["X_train"], n_lags, sel)
                n_fit = len(y_tr)
                best_iters.append(int(np.mean(bests)))
            i = np.asarray(sel) - 1
            y_pred = predict_lead_models(model, y_tr, fold["X_test"], n_lags, horizon)
            m = calc.calculate_all(fold["y_test"][i], y_pred[i], y_tr,
                                   test_mask=np.asarray(fold["test_mask"])[i], train_mask=fold["train_mask"])
            out.append((float(m["MAE"]), float(m["RMSE"])))
            continue
        if use_early_stopping:
            if model is None or not 0 <= len(y_tr) - n_fit < refit_every:
                model, best_iter = fit_early_stopping(library, params, y_tr, fold["X_train"],
                                                      n_lags, horizon, float32=True, refit=True)
                n_fit = len(y_tr)
                best_iters.append(best_iter)
            y_pred = np.asarray(model.predict(direct_predict_matrix(y_tr, fold["X_test"], n_lags, horizon)),
                                dtype=float)
        else:
            exp_model.reset()
            exp_model.fit(y_tr, fold["X_train"])
            y_pred = exp_model.predict(horizon, fold["X_test"])
        m = calc.calculate_all(fold["y_test"], y_pred, y_tr,
                               test_mask=fold["test_mask"], train_mask=fold["train_mask"])
        out.append((float(m["MAE"]), float(m["RMSE"])))
    return out, best_iters


def tune_direct(df: pd.DataFrame, config: ForecastConfig, city: str, library: str = "xgboost",
                scenario: str = "clean_only", trials: int = 100, seed: int = 42,
                n_lags_options: Optional[List[int]] = None, verbose: bool = True,
                horizon: Optional[int] = None, per_lead: bool = False, tune_leads: int = 4) -> Dict:
    if library not in LIBRARIES or scenario not in SCENARIOS:
        raise ValueError(f"library must be one of {LIBRARIES}, scenario one of {SCENARIOS}")
    if per_lead and library != "xgboost":
        raise ValueError("--per-lead: XGBoost only")
    config.weather_covariates = select_covariates(config, df, scenario)
    cv = TimeSeriesCV(config)
    cutoff_date = cv.get_cutoff_date(df)
    tune_df = df[df[config.date_col] <= cutoff_date].copy()
    splits, tune_split_indices = tuning_folds(cv, tune_df, config, horizon, cutoff_date)
    if len(splits) == 0 or not tune_split_indices:
        raise RuntimeError("No CV splits available for the given horizon/config.")
    folds = [fold_inputs(*splits[i], config) for i in tune_split_indices]
    n_lags_options = n_lags_options or [12, 24, 48, 168]
    suggest = xgb_suggest_params if library == "xgboost" else lgb_suggest_params

    if verbose:
        print("=" * 70)
        print(f"{BASE_NAME[library].upper()} TUNING (Optuna TPE + early stopping) | city={city} | "
              f"horizon={config.tune_horizon}h | scenario={scenario}")
        print("=" * 70)
        print(f"Trials: {trials} | tune folds: {len(folds)} | seed: {seed} | n_lags_options: {n_lags_options}")
        print(f"train_window: {config.train_window}"
              + (f" | refit every {config.refit_every_h} h" if config.expanding else ""))
        print(f"Cutoff date (held-out test start): {cutoff_date} | tuning observations: {len(tune_df)}")
        print(f"Covariates used ({len(config.weather_covariates)}): {config.weather_covariates}")
        print("=" * 70, flush=True)

    trial_best_iterations: Dict[int, List[int]] = {}

    refit_every = int(config.refit_every_h) if config.expanding else 0

    def objective(trial: optuna.Trial) -> float:
        params = suggest(trial)
        n_lags = trial.suggest_categorical("n_lags", n_lags_options)
        if refit_every:
            try:
                res, best_iters = evaluate_folds_refit_every(folds, library, params, n_lags, refit_every, True,
                                                             per_lead, tune_leads)
            except Exception as e:                                   # noqa: BLE001
                if verbose:
                    print(f"  Trial {trial.number} FAILED: {str(e)[:160]}")
                raise optuna.exceptions.TrialPruned()
            trial_best_iterations[trial.number] = best_iters
            mae_mean = float(np.mean([r[0] for r in res]))
            if verbose:
                print(f"  Trial {trial.number:>3}/{trials} | MAE={mae_mean:.2f} | n_lags={n_lags} | "
                      f"lr={params['learning_rate']:.4f} | refits={len(best_iters)} | "
                      f"avg_n_estimators={int(np.mean(best_iters))}", flush=True)
            return mae_mean
        maes, best_iters = [], []
        for i, fold in zip(tune_split_indices, folds):
            try:
                mae, _, best_iter = evaluate_params_on_fold(fold, library, params, n_lags, True, per_lead, tune_leads)
            except Exception as e:                                   # noqa: BLE001
                if verbose:
                    print(f"  Trial {trial.number} FAILED fold {i}: {str(e)[:160]}")
                raise optuna.exceptions.TrialPruned()
            maes.append(mae)
            best_iters.append(best_iter)
        trial_best_iterations[trial.number] = best_iters
        mae_mean = float(np.mean(maes))
        if verbose:
            print(f"  Trial {trial.number:>3}/{trials} | MAE={mae_mean:.2f} | n_lags={n_lags} | "
                  f"lr={params['learning_rate']:.4f} | avg_n_estimators={int(np.mean(best_iters))}", flush=True)
        return mae_mean

    study = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=seed, multivariate=True))
    # TUNE_TIMEOUT_H (this study: 42): stop starting new trials after that many hours, so that a study
    # always ends (with its final validation) inside the 48-hour job limit; the number of trials actually
    # run is recorded ("trials_completed").
    timeout_h = float(os.environ.get("TUNE_TIMEOUT_H", "0") or 0)
    study.optimize(objective, n_trials=trials, timeout=(timeout_h * 3600 if timeout_h > 0 else None))
    trials_completed = len([t for t in study.trials if t.state.name == "COMPLETE"])
    if verbose and trials_completed < trials:
        print(f"Time budget of {timeout_h} h reached after {trials_completed} of {trials} trials.")

    best_trial = study.best_trial
    best = dict(best_trial.params)
    best_n_lags = int(best.pop("n_lags"))
    best_n_estimators = int(np.mean(trial_best_iterations[best_trial.number]))
    best_params = (xgb_final_params if library == "xgboost" else lgb_final_params)(best, best_n_estimators)
    if verbose:
        print("\n" + "=" * 70 + "\nBEST PARAMETERS FOUND\n" + "=" * 70)
        print(f"Tuning MAE={best_trial.value:.2f} | n_lags={best_n_lags} | n_estimators={best_n_estimators}")
        print(json.dumps(best_params, indent=2))

    # Validation as in the experiments: fixed n_estimators, no early stopping, same folds
    mae_values, rmse_values = [], []
    if refit_every:
        res, _ = evaluate_folds_refit_every(folds, library, best_params, best_n_lags, refit_every, False, per_lead)
        mae_values, rmse_values = [r[0] for r in res], [r[1] for r in res]
    for i, fold in ([] if refit_every else zip(tune_split_indices, folds)):
        try:
            mae, rmse, _ = evaluate_params_on_fold(fold, library, best_params, best_n_lags, False, per_lead)
        except Exception as e:                                       # noqa: BLE001
            if verbose:
                print(f"  Fold {i}: FAILED - {str(e)[:160]}")
            continue
        mae_values.append(mae)
        rmse_values.append(rmse)
    mae_mean = float(np.mean(mae_values)) if mae_values else float("nan")
    rmse_mean = float(np.mean(rmse_values)) if rmse_values else float("nan")
    if verbose:
        print(f"\nValidation (fixed n_estimators): MAE {mae_mean:.2f} ± {np.std(mae_values):.2f} | RMSE {rmse_mean:.2f}")

    return {
        "city": city,
        "scenario": scenario,
        "library": library,
        "per_lead": bool(per_lead),
        "tuning_leads": tuning_leads(int(config.tune_horizon), tune_leads) if per_lead else None,
        "model": ("XGBoost_PerLead" if per_lead else BASE_NAME[library]) + SUFFIX[scenario],
        "n_train_samples": config.n_train_samples, "origin_stride_h": origin_stride(),
        "history_hours": None if config.expanding else int(config.history_hours),
        "train_loss": train_loss(),   # TRAIN_LOSS (models/training_loss.py)
        "train_window": config.train_window,
        "window_tag": params_file_tag(config, horizon),
        "refit_every_h": int(config.refit_every_h) if config.expanding else None,
        "tuning_period": cv.get_tuning_period(tune_df),
        "n_lags": best_n_lags,
        PARAMS_KEY[library]: best_params,
        "tuning": {
            "search_type": "optuna_tpe_multivariate_with_early_stopping",
            "strategy": ("direct (one model per lead time)" if per_lead
                         else "direct (one model, lead time as feature)"),
            "trials": int(trials),
            "trials_completed": int(trials_completed),
            "time_budget_h": timeout_h or None,
            "tune_folds": len(folds),
            "tune_horizon": int(config.tune_horizon),
            "per_horizon": horizon is not None,
            "seed": int(seed),
            "metric_optimized": "MAE",
            "best_tune_mae_mean": float(best_trial.value),
            "n_lags_options": list(map(int, n_lags_options)),
            "objectives_searched": list(LGB_OBJECTIVES) if library == "lightgbm" else [xgb_loss_params()["objective"]],
            "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
            "max_estimators_cap": MAX_ESTIMATORS,
            "trial_scoring": TRIAL_SCORING,
        },
        "mae_mean": mae_mean,
        "mae_std": float(np.std(mae_values)) if mae_values else float("nan"),
        "rmse_mean": rmse_mean,
        "validation_folds": int(len(mae_values)),
        "covariates_used": list(config.weather_covariates),
        "time_features_used": list(TIME_FEATURES),
    }


def save_results(params: dict, output_dir: str) -> Path:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    lib, city, scenario, n_train = params["library"], params["city"], params["scenario"], params.get("window_tag", params["n_train_samples"])
    prefix = "xgboost_perlead" if params.get("per_lead") else f"{lib}_direct"
    return save_params_json(params, out_dir / f"{prefix}_best_params_{city}_{scenario}_{n_train}_{timestamp}.json")


def run_city(city: str, args) -> None:
    from importlib import import_module
    from cities import get_config
    config = get_config(city)
    opts = args.n_lags_options or ("12,24,48,168,336" if config.expanding else "12,24,48,168")
    n_lags_options = [int(x.strip()) for x in opts.split(",") if x.strip()]
    df, _ = load_and_prepare_data(config)
    print(f"Loaded {len(df)} observations for {city}")
    params = tune_direct(df, config, city, library=args.library, scenario=args.scenario,
                         trials=args.trials, seed=args.seed, n_lags_options=n_lags_options,
                         horizon=args.horizon, per_lead=args.per_lead, tune_leads=args.tune_leads)
    save_results(params, args.output_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune direct multi-step XGBoost / LightGBM")
    parser.add_argument("--library", choices=list(LIBRARIES), required=True)
    parser.add_argument("--city", choices=ALL_CITY_NAMES, default=None,
                        help="City to tune (default: all cities)")
    parser.add_argument("--scenario", choices=list(SCENARIOS), default="clean_only")
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="results/tuning")
    parser.add_argument("--n-lags-options", type=str, default=None,
                        help="default 12,24,48,168; with TRAIN_WINDOW=expanding 12,24,48,168,336")
    parser.add_argument("--per-lead", action="store_true",
                        help="one model per lead time (XGBoost_PerLead; files xgboost_perlead_best_params_*); "
                             "default: one model with the lead time as a feature")
    parser.add_argument("--tune-leads", type=int, default=4,
                        help="--per-lead: score the trials on this many lead times spread over the horizon "
                             "(default 4: e.g. 1, 57, 112, 168 at 168 h; 0 = all). The validation after the "
                             "search and the experiments use every lead time")
    parser.add_argument("--horizon", type=int, default=None, choices=[6, 24, 48, 168],
                        help="tune at this horizon (files *_h<H>_*; the paper tunes at 6, 24, 48 and 168). "
                             "Default: an older 24-h tuning (files without _h), not used in this paper")
    args = parser.parse_args()
    check_output_dir(args.output_dir)   # a read-only folder must stop the job now, not after hours

    for city in ([args.city] if args.city else CITY_NAMES):
        print("\n" + "=" * 70 + f"\nTUNING {BASE_NAME[args.library].upper()} FOR: {city.upper()} "
              f"({args.scenario})\n" + "=" * 70)
        run_city(city, args)
    print("\n" + "=" * 70 + "\nALL TUNING COMPLETE\n" + "=" * 70)


if __name__ == "__main__":
    main()
