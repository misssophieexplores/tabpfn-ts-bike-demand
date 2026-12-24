"""
Tuning of XGBoost-TS (Optuna TPE + early stopping).

XGBoost on the TabPFN-TS feature table with the corrected calendar encoding (running index, calendar
features, automatic seasonality + covariates; NO lagged demand), see models/xgboost_ts_model.py.
Same procedure as tune_direct.py, without n_lags; a trial is scored with the early-stopped model.
The feature table of every tuning window does not depend on the hyperparameters: it is built once.
Saves results/tuning/xgboost_ts_calfix_best_params_<city>_<scenario>_<history>_h<H>_<timestamp>.json;
run_experiments.build_models uses the newest file.

Run (default: all cities and the four horizons):
    python forecasting/models/tuning/tune_xgboost_ts.py --city london_2024_2025 --scenario clean_only --horizon 24
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # forecasting/

import argparse
import json
from datetime import datetime
from typing import Dict, List

import numpy as np
import optuna
import pandas as pd
import xgboost as xgb

optuna.logging.set_verbosity(optuna.logging.WARNING)

from cities import CITY_NAMES
from config import ForecastConfig
from evaluation.cv import TimeSeriesCV, params_file_tag, tuning_folds
from evaluation.metrics import MetricsCalculator
from models.training_loss import train_loss
from models.ts_features import context_df, featurize, future_df
from models.tuning.xgb_tuning_common import (EARLY_STOPPING_ROUNDS, EVAL_FRAC, HORIZONS, MAX_ESTIMATORS,
                                             MIN_EVAL_SIZE, SCENARIO_SUFFIX, final_params, select_covariates,
                                             suggest_params)
from provenance import check_output_dir, save_params_json
from run_experiments import load_and_prepare_data


def build_fold_tables(splits, fold_indices, config: ForecastConfig, with_covariates: bool) -> List[dict]:
    """Feature table, target and scoring masks of every tuning fold (independent of the hyperparameters)."""
    covs = list(config.weather_covariates) if with_covariates else []
    calc = MetricsCalculator()
    tables = []
    for fold_idx in fold_indices:
        train_df, test_df = splits[fold_idx]
        train_dates = pd.DatetimeIndex(train_df[config.date_col].values)
        test_dates = pd.DatetimeIndex(test_df[config.date_col].values)
        X_train = train_df[covs].set_axis(train_dates) if covs else pd.DataFrame(index=train_dates)
        X_test = test_df[covs].set_axis(test_dates) if covs else pd.DataFrame(index=test_dates)
        y_train = train_df[config.target_col].values.astype(float)
        y_test = test_df[config.target_col].values.astype(float)
        train_X, train_y, test_X = featurize(
            context_df(y_train, X_train, with_covariates),
            future_df(X_test, len(test_df), with_covariates),
            calfix=True,
        )
        if len(train_X) != len(train_df):
            raise RuntimeError(f"fold {fold_idx}: feature table has {len(train_X)} rows, "
                               f"training data {len(train_df)}")
        tables.append({
            "fold": fold_idx,
            "train_X": train_X, "train_y": train_y, "test_X": test_X[list(train_X.columns)],
            "y_test": y_test,
            "test_mask": calc.observed_mask(test_df, config.functioning_day_col),
            "train_mask": calc.observed_mask(train_df, config.functioning_day_col),
        })
    return tables


def evaluate_params_on_fold(tab: dict, params: Dict, use_early_stopping: bool = True):
    """Returns (MAE, RMSE, best_n_estimators)."""
    train_X, train_y = tab["train_X"], tab["train_y"]
    model = xgb.XGBRegressor(**params)
    if use_early_stopping:
        eval_size = max(MIN_EVAL_SIZE, int(len(train_X) * EVAL_FRAC))
        model.fit(train_X.iloc[:-eval_size], train_y[:-eval_size],
                  eval_set=[(train_X.iloc[-eval_size:], train_y[-eval_size:])], verbose=False)
        best_iteration = int(model.best_iteration) + 1
    else:
        model.fit(train_X, train_y)
        best_iteration = params.get("n_estimators", MAX_ESTIMATORS)
    y_pred = np.asarray(model.predict(tab["test_X"]), dtype=float)
    metrics = MetricsCalculator().calculate_all(
        tab["y_test"], y_pred, train_y,
        test_mask=tab["test_mask"], train_mask=tab["train_mask"],
    )
    return float(metrics["MAE"]), float(metrics["RMSE"]), best_iteration


def tune_xgboost_ts(df: pd.DataFrame, config: ForecastConfig, city: str, scenario: str = "clean_only",
                    trials: int = 100, seed: int = 42, verbose: bool = True, horizon: int = 24) -> Dict:
    with_covariates = scenario != "no_weather"
    config.weather_covariates = select_covariates(config, df, scenario)
    cv = TimeSeriesCV(config)

    cutoff_date = cv.get_cutoff_date(df)
    tune_df = df[df[config.date_col] <= cutoff_date].copy()
    splits, tune_split_indices = tuning_folds(cv, tune_df, config, horizon, cutoff_date)
    if len(splits) == 0 or not tune_split_indices:
        raise RuntimeError("No CV splits available for the given horizon/config.")

    if verbose:
        print("=" * 70)
        print(f"XGBOOST_TS TUNING (Optuna TPE + early stopping) | city={city} | horizon={config.tune_horizon}h | scenario={scenario}")
        print("=" * 70)
        print(f"Trials: {trials} | tune folds: {len(tune_split_indices)} | seed: {seed}")
        print(f"Cutoff date (held-out test start): {cutoff_date} | tuning observations: {len(tune_df)}")
        print(f"n_train_samples: {config.n_train_samples}")
        print(f"Covariates ({len(config.weather_covariates) if with_covariates else 0}): "
              f"{config.weather_covariates if with_covariates else []}")
        print("Building the feature tables of the tuning folds ...", flush=True)

    tables = build_fold_tables(splits, tune_split_indices, config, with_covariates)
    n_features = tables[0]["train_X"].shape[1]
    if verbose:
        print(f"Feature table: {n_features} columns {list(tables[0]['train_X'].columns)}")
        print("=" * 70, flush=True)

    trial_best_iterations: Dict[int, List[int]] = {}

    def objective(trial: optuna.Trial) -> float:
        params = suggest_params(trial)
        maes, best_iters = [], []
        for tab in tables:
            try:
                mae, _, best_iter = evaluate_params_on_fold(tab, params, use_early_stopping=True)
            except Exception as e:                                   # noqa: BLE001
                if verbose:
                    print(f"  Trial {trial.number} FAILED fold {tab['fold']}: {str(e)[:160]}")
                raise optuna.exceptions.TrialPruned()
            maes.append(mae)
            best_iters.append(best_iter)
        trial_best_iterations[trial.number] = best_iters
        mae_mean = float(np.mean(maes))
        if verbose:
            print(f"  Trial {trial.number:>3}/{trials} | MAE={mae_mean:.2f} | depth={params['max_depth']} | "
                  f"lr={params['learning_rate']:.4f} | avg_n_estimators={int(np.mean(best_iters))}", flush=True)
        return mae_mean

    study = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=seed, multivariate=True))
    study.optimize(objective, n_trials=trials)

    best_trial = study.best_trial
    best_n_estimators = int(np.mean(trial_best_iterations[best_trial.number]))
    best_params = final_params(best_trial.params, best_n_estimators)
    if verbose:
        print("\n" + "=" * 70 + "\nBEST PARAMETERS FOUND\n" + "=" * 70)
        print(f"Tuning MAE={best_trial.value:.2f} | n_estimators (early stopping)={best_n_estimators}")
        print(json.dumps(best_params, indent=2))

    # Validation as in the experiments: fixed n_estimators, no early stopping, same folds
    mae_values, rmse_values = [], []
    for tab in tables:
        try:
            mae, rmse, _ = evaluate_params_on_fold(tab, best_params, use_early_stopping=False)
        except Exception as e:                                       # noqa: BLE001
            if verbose:
                print(f"  Fold {tab['fold']}: FAILED - {str(e)[:160]}")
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
        "model": "XGBoost_TS_CalFix" + SCENARIO_SUFFIX[scenario],
        "calfix": True,
        "n_train_samples": config.n_train_samples,
        "history_hours": int(config.history_hours),
        "train_loss": train_loss(),   # TRAIN_LOSS (models/training_loss.py)
        "train_window": "rolling",
        "window_tag": params_file_tag(config, horizon),
        "tuning_period": cv.get_tuning_period(tune_df),
        "xgb_params": best_params,
        "tuning": {
            "search_type": "optuna_tpe_multivariate_with_early_stopping",
            "trials": int(trials),
            "tune_horizon": int(config.tune_horizon),
            "per_horizon": True,
            "tune_folds": len(tables),
            "seed": int(seed),
            "metric_optimized": "MAE",
            "best_tune_mae_mean": float(best_trial.value),
            "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
            "max_estimators_cap": MAX_ESTIMATORS,
        },
        "mae_mean": mae_mean,
        "mae_std": float(np.std(mae_values)) if mae_values else float("nan"),
        "rmse_mean": rmse_mean,
        "validation_folds": int(len(mae_values)),
        "covariates_used": list(config.weather_covariates) if with_covariates else [],
        "feature_columns": list(tables[0]["train_X"].columns),
    }


def save_results(params: dict, output_dir: str) -> Path:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    name = f"xgboost_ts_calfix_best_params_{params['city']}_{params['scenario']}_{params['window_tag']}_{timestamp}.json"
    return save_params_json(params, out_dir / name)


def run_city(city: str, horizon: int, args) -> None:
    from cities import get_config
    config = get_config(city)
    df, _ = load_and_prepare_data(config)
    print(f"Loaded {len(df)} observations for {city}")
    params = tune_xgboost_ts(df, config, city, scenario=args.scenario, trials=args.trials, seed=args.seed,
                             horizon=horizon)
    save_results(params, args.output_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune XGBoost-TS")
    parser.add_argument("--city", choices=CITY_NAMES, default=None,
                        help="City to tune (default: all cities)")
    parser.add_argument("--scenario", choices=list(SCENARIO_SUFFIX), default="clean_only")
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="results/tuning")
    parser.add_argument("--horizon", type=int, default=None, choices=HORIZONS,
                        help="Horizon to tune (default: all four)")
    args = parser.parse_args()
    check_output_dir(args.output_dir)   # a read-only folder must stop the job now, not after hours

    for city in ([args.city] if args.city else CITY_NAMES):
        for horizon in ([args.horizon] if args.horizon else HORIZONS):
            print("\n" + "=" * 70 + f"\nTUNING XGBOOST_TS FOR: {city.upper()} ({args.scenario}, {horizon} h)\n" + "=" * 70)
            run_city(city, horizon, args)
    print("\n" + "=" * 70 + "\nALL TUNING COMPLETE\n" + "=" * 70)


if __name__ == "__main__":
    main()
