"""
Tuning of the direct multi-step XGBoost (Optuna TPE + early stopping).

Model: models/direct_models.py (XGBoost_Direct*: one model for all lead times, lead as a feature).
- n_lags and the hyperparameters jointly in ONE Optuna TPE (multivariate) study; objective = mean MAE
  over the tuning windows (evaluation.cv.tuning_folds), imputed hours excluded; covariates by --scenario.
- n_estimators not searched: early stopping on the last 15 % (min 24) hours of each training window,
  split by TIME: fit rows have their target before the split, early-stopping rows have their origin at
  or after it (no target in both). Final n_estimators = mean best iteration. A trial is scored with a
  refit on all rows of the training window (TRIAL_SCORING).
- Validation and everything after tuning: the model class itself (no early stopping), so tuning and
  experiment build the same tables (direct_training_table / direct_predict_table).
- Saves results/tuning/xgboost_direct_best_params_<city>_<scenario>_<history>_h<H>_<timestamp>.json;
  run_experiments.build_models uses the newest file.

Run (default: all cities and the four horizons):
    python forecasting/models/tuning/tune_direct.py --city london_2024_2025 --scenario clean_only --horizon 24
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # forecasting/

import argparse
import json
import os
from datetime import datetime
from typing import Dict, List, Optional

import numpy as np
import optuna
import pandas as pd
import xgboost as xgb

optuna.logging.set_verbosity(optuna.logging.WARNING)

from cities import CITY_NAMES
from config import ForecastConfig
from evaluation.cv import TimeSeriesCV, params_file_tag, tuning_folds
from evaluation.metrics import MetricsCalculator
from features import TIME_FEATURES, prepare_xgboost_features
from models.direct_models import (XGBoostDirectForecaster, direct_predict_table, direct_training_table,
                                  origin_stride)
from models.training_loss import train_loss, xgb_loss_params
from models.tuning.xgb_tuning_common import (EARLY_STOPPING_ROUNDS, EVAL_FRAC, HORIZONS, MAX_ESTIMATORS,
                                             MIN_EVAL_SIZE, SCENARIO_SUFFIX, final_params, select_covariates,
                                             suggest_params)
from provenance import check_output_dir, save_params_json
from run_experiments import load_and_prepare_data

# How a trial is scored: early stopping only gives the number of trees; the model is then refitted on the whole
# training window with that number, and this refit forecasts the tuning window, as in the experiment
TRIAL_SCORING = "refit_full_history"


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


def fit_early_stopping(params: Dict, y: np.ndarray, X: pd.DataFrame, n_lags: int, horizon: int, refit: bool = False):
    """Fit on the (origin, lead) rows whose target lies before the last EVAL_FRAC hours,
    early stopping on the rows whose origin lies in them; returns (model, best n_estimators).
    refit: the returned model is a REFIT on all rows with the best number of trees, as the
    experiment's model (TRIAL_SCORING); False: the early-stopped model."""
    feats, target, origins, targets = direct_training_table(y, X, n_lags, horizon)
    split = len(y) - max(MIN_EVAL_SIZE, int(len(y) * EVAL_FRAC))
    fit_rows, es_rows = targets < split, origins >= split
    if not es_rows.any():
        raise ValueError("no early-stopping rows: horizon too long for the training window")
    model = xgb.XGBRegressor(**params)
    model.fit(feats[fit_rows], target[fit_rows], eval_set=[(feats[es_rows], target[es_rows])], verbose=False)
    best = int(model.best_iteration) + 1
    if refit:
        model = xgb.XGBRegressor(**{**{k: v for k, v in params.items() if k != "early_stopping_rounds"},
                                    "n_estimators": best})
        model.fit(feats, target)
    return model, best


def evaluate_params_on_fold(fold: dict, params: Dict, n_lags: int, use_early_stopping: bool = True):
    """Returns (MAE, RMSE, best_n_estimators). Without early stopping the experiment's
    model class is used (identical forecasts to the experiments)."""
    horizon = len(fold["y_test"])
    if use_early_stopping:
        model, best_iteration = fit_early_stopping(params, fold["y_train"], fold["X_train"], n_lags, horizon,
                                                   refit=True)
        X_te = direct_predict_table(fold["y_train"], fold["X_test"], n_lags, horizon)
        y_pred = np.asarray(model.predict(X_te), dtype=float)
    else:
        model = XGBoostDirectForecaster(n_lags=n_lags, **params)
        model.fit(fold["y_train"], fold["X_train"])
        y_pred = model.predict(horizon, fold["X_test"])
        best_iteration = params.get("n_estimators", MAX_ESTIMATORS)
    metrics = MetricsCalculator().calculate_all(
        fold["y_test"], y_pred, fold["y_train"],
        test_mask=fold["test_mask"], train_mask=fold["train_mask"],
    )
    return float(metrics["MAE"]), float(metrics["RMSE"]), best_iteration


def tune_direct(df: pd.DataFrame, config: ForecastConfig, city: str, scenario: str = "clean_only",
                trials: int = 100, seed: int = 42, n_lags_options: Optional[List[int]] = None,
                verbose: bool = True, horizon: int = 24) -> Dict:
    config.weather_covariates = select_covariates(config, df, scenario)
    cv = TimeSeriesCV(config)
    cutoff_date = cv.get_cutoff_date(df)
    tune_df = df[df[config.date_col] <= cutoff_date].copy()
    splits, tune_split_indices = tuning_folds(cv, tune_df, config, horizon, cutoff_date)
    if len(splits) == 0 or not tune_split_indices:
        raise RuntimeError("No CV splits available for the given horizon/config.")
    folds = [fold_inputs(*splits[i], config) for i in tune_split_indices]
    n_lags_options = n_lags_options or [12, 24, 48, 168]

    if verbose:
        print("=" * 70)
        print(f"XGBOOST_DIRECT TUNING (Optuna TPE + early stopping) | city={city} | "
              f"horizon={config.tune_horizon}h | scenario={scenario}")
        print("=" * 70)
        print(f"Trials: {trials} | tune folds: {len(folds)} | seed: {seed} | n_lags_options: {n_lags_options}")
        print(f"Cutoff date (held-out test start): {cutoff_date} | tuning observations: {len(tune_df)}")
        print(f"Covariates used ({len(config.weather_covariates)}): {config.weather_covariates}")
        print("=" * 70, flush=True)

    trial_best_iterations: Dict[int, List[int]] = {}

    def objective(trial: optuna.Trial) -> float:
        params = suggest_params(trial)
        n_lags = trial.suggest_categorical("n_lags", n_lags_options)
        maes, best_iters = [], []
        for i, fold in zip(tune_split_indices, folds):
            try:
                mae, _, best_iter = evaluate_params_on_fold(fold, params, n_lags, True)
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
    # TUNE_TIMEOUT_H (default 42, as in the paper; 0 = no limit): stop starting new trials after that many hours, so that a study
    # always ends (with its final validation) inside the 48-hour job limit; the number of trials actually
    # run is recorded ("trials_completed").
    timeout_h = float(os.environ.get("TUNE_TIMEOUT_H", "42") or 0)
    study.optimize(objective, n_trials=trials, timeout=(timeout_h * 3600 if timeout_h > 0 else None))
    trials_completed = len([t for t in study.trials if t.state.name == "COMPLETE"])
    if verbose and trials_completed < trials:
        print(f"Time budget of {timeout_h} h reached after {trials_completed} of {trials} trials.")

    best_trial = study.best_trial
    best = dict(best_trial.params)
    best_n_lags = int(best.pop("n_lags"))
    best_n_estimators = int(np.mean(trial_best_iterations[best_trial.number]))
    best_params = final_params(best, best_n_estimators)
    if verbose:
        print("\n" + "=" * 70 + "\nBEST PARAMETERS FOUND\n" + "=" * 70)
        print(f"Tuning MAE={best_trial.value:.2f} | n_lags={best_n_lags} | n_estimators={best_n_estimators}")
        print(json.dumps(best_params, indent=2))

    # Validation as in the experiments: fixed n_estimators, no early stopping, same folds
    mae_values, rmse_values = [], []
    for i, fold in zip(tune_split_indices, folds):
        try:
            mae, rmse, _ = evaluate_params_on_fold(fold, best_params, best_n_lags, False)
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
        "library": "xgboost",
        "model": "XGBoost_Direct" + SCENARIO_SUFFIX[scenario],
        "n_train_samples": config.n_train_samples, "origin_stride_h": origin_stride(),
        "history_hours": int(config.history_hours),
        "train_loss": train_loss(),   # TRAIN_LOSS (models/training_loss.py)
        "train_window": "rolling",
        "window_tag": params_file_tag(config, horizon),
        "tuning_period": cv.get_tuning_period(tune_df),
        "n_lags": best_n_lags,
        "xgb_params": best_params,
        "tuning": {
            "search_type": "optuna_tpe_multivariate_with_early_stopping",
            "strategy": "direct (one model, lead time as feature)",
            "trials": int(trials),
            "trials_completed": int(trials_completed),
            "time_budget_h": timeout_h or None,
            "tune_folds": len(folds),
            "tune_horizon": int(config.tune_horizon),
            "per_horizon": True,
            "seed": int(seed),
            "metric_optimized": "MAE",
            "best_tune_mae_mean": float(best_trial.value),
            "n_lags_options": list(map(int, n_lags_options)),
            "objectives_searched": [xgb_loss_params()["objective"]],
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
    name = f"xgboost_direct_best_params_{params['city']}_{params['scenario']}_{params['window_tag']}_{timestamp}.json"
    return save_params_json(params, out_dir / name)


def run_city(city: str, horizon: int, args) -> None:
    from cities import get_config
    config = get_config(city)
    n_lags_options = [int(x.strip()) for x in args.n_lags_options.split(",") if x.strip()]
    df, _ = load_and_prepare_data(config)
    print(f"Loaded {len(df)} observations for {city}")
    params = tune_direct(df, config, city, scenario=args.scenario, trials=args.trials, seed=args.seed,
                         n_lags_options=n_lags_options, horizon=horizon)
    save_results(params, args.output_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune the direct multi-step XGBoost")
    parser.add_argument("--city", choices=CITY_NAMES, default=None,
                        help="City to tune (default: all cities)")
    parser.add_argument("--scenario", choices=list(SCENARIO_SUFFIX), default="clean_only")
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="results/tuning")
    parser.add_argument("--n-lags-options", type=str, default="12,24,48,168")
    parser.add_argument("--horizon", type=int, default=None, choices=HORIZONS,
                        help="Horizon to tune (default: all four)")
    args = parser.parse_args()
    check_output_dir(args.output_dir)   # a read-only folder must stop the job now, not after hours

    for city in ([args.city] if args.city else CITY_NAMES):
        for horizon in ([args.horizon] if args.horizon else HORIZONS):
            print("\n" + "=" * 70 + f"\nTUNING XGBOOST_DIRECT FOR: {city.upper()} ({args.scenario}, {horizon} h)\n" + "=" * 70)
            run_city(city, horizon, args)
    print("\n" + "=" * 70 + "\nALL TUNING COMPLETE\n" + "=" * 70)


if __name__ == "__main__":
    main()
