"""
LightGBM Hyperparameter Tuning (Optuna TPE + early stopping), v8

LightGBM with the XGBoost features (lagged demand + calendar features + the
scenario's covariates), see models/lightgbm_models.py. Same procedure as
tune_xgboost.py, so that XGBoost and LightGBM differ only in the learner:
- Jointly tunes n_lags AND the LightGBM hyperparameters in ONE Optuna TPE
  (multivariate) study; same trials, seed, n_lags options, maximum training size,
  folds (last config.tune_folds folds before the cutoff, horizon
  config.tune_horizon) and objective (mean MAE, imputed hours excluded).
- n_estimators is NOT searched: LightGBM early stopping on the last 15 % (min 24
  rows) of each training fold; final n_estimators = mean best iteration.
- Feature construction, covariate selection (--scenario) and the recursive
  forecast are those of tune_xgboost.py / the experiments:
    clean_only     : degradable covariates + holiday + season -> LightGBMForecaster
    all_weather    : all weather_covariates from config
    no_weather     : no covariates (lags + calendar features) -> LightGBMForecaster_NoWeather
    holiday_season : holiday + season only, no weather        -> LightGBMForecaster_HolSeason
- Saves results/tuning/lightgbm_best_params_<city>_<scenario>_<n_train>_<timestamp>.json
  (picked up by run_experiments.build_models: the newest file per city/scenario,
  unless the city config names one).

Search space (LightGBM counterpart of the XGBoost space): learning_rate, num_leaves,
max_depth, min_child_samples, subsample (bagging every iteration), colsample_bytree,
min_split_gain (= XGBoost gamma), reg_lambda, reg_alpha.

Run:
    python forecasting/models/tuning/tune_lightgbm.py                          # all cities, clean_only
    python forecasting/models/tuning/tune_lightgbm.py --scenario no_weather
    python forecasting/models/tuning/tune_lightgbm.py --scenario holiday_season
    python forecasting/models/tuning/tune_lightgbm.py --city seoul --trials 100
or on the cluster: sbatch slurm/tune_lightgbm.sh lightgbm   (all cities and scenarios)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # forecasting/

import argparse
import json
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd

optuna.logging.set_verbosity(optuna.logging.WARNING)

from cities import ALL_CITY_NAMES, CITY_NAMES
from config import ForecastConfig
from evaluation.cv import TimeSeriesCV
from evaluation.metrics import MetricsCalculator
from features import TIME_FEATURES, prepare_xgboost_features
from models.base import HOLSEASON_NAME_SUFFIX, HOLSEASON_SCENARIO
from models.lightgbm_models import NumpyLGBMRegressor, lgb_params
from models.tuning.tune_xgboost import (
    EARLY_STOPPING_ROUNDS,
    EVAL_FRAC,
    MAX_ESTIMATORS,
    MIN_EVAL_SIZE,
    create_lagged_features,
    select_covariates,
)
from provenance import check_output_dir, save_params_json
from run_experiments import load_and_prepare_data

SCENARIOS = ("clean_only", "all_weather", "no_weather", HOLSEASON_SCENARIO)
MODEL_NAMES = {"clean_only": "LightGBM", "all_weather": "LightGBM", "no_weather": "LightGBM_NoWeather",
               HOLSEASON_SCENARIO: "LightGBM" + HOLSEASON_NAME_SUFFIX}


# Loss functions searched (R4 of the methods review): the forecasts are scored with MAE / MASE,
# whose best point forecast is the median, so L1 and Huber are searched next to L2 (squared
# error). Early stopping always monitors L1 (MAE), whatever the loss. Huber's threshold `alpha`
# is searched as huber_alpha (in rentals per hour) and written as `alpha` (final_params).
OBJECTIVES = ["regression", "regression_l1", "huber"]
# How a trial is scored in tune_lightgbm_ts.py and tune_direct.py (methods review of 14 Nov, R1): early
# stopping only gives the number of trees; the model is then REFITTED on the whole training window of the
# fold with that number, and this refit forecasts the tuning window, as in the experiment. Before, the
# early-stopped model (fitted without the last 15 % of its history) made the forecast, so Optuna
# optimized another error than the experiment's. Written to the params file (tuning.trial_scoring);
# run_experiments refuses v9 params files without it.
TRIAL_SCORING = "refit_full_history"


def objective_params(trial: optuna.Trial) -> Dict:
    obj = trial.suggest_categorical("objective", OBJECTIVES)
    out = {"objective": obj, "metric": "l1"}
    if obj == "huber":
        out["alpha"] = trial.suggest_float("huber_alpha", 1.0, 500.0, log=True)
    return out


def suggest_params(trial: optuna.Trial) -> Dict:
    """LightGBM parameters of one trial (with early stopping, n_estimators = cap).
    Shared with tune_lightgbm_ts.py and tune_direct.py."""
    return lgb_params({
        **objective_params(trial),
        "n_jobs": -1,
        "n_estimators": MAX_ESTIMATORS,
        "subsample_freq": 1,
        "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.2, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 4, 256, log=True),
        "max_depth": trial.suggest_int("max_depth", 2, 12),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 100),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "min_split_gain": trial.suggest_float("min_split_gain", 0.0, 20.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 50.0, log=True),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-10, 5.0, log=True),
    })


def final_params(best_trial_params: Dict, n_estimators: int) -> Dict:
    """Parameters written to the params file (no early stopping; n_estimators fixed).
    Optuna's huber_alpha becomes LightGBM's alpha; metric l1 as in the tuning."""
    p = dict(best_trial_params)
    if "huber_alpha" in p:
        p["alpha"] = p.pop("huber_alpha")
    if "objective" in p:
        p.setdefault("metric", "l1")
    return lgb_params({"n_jobs": -1, "subsample_freq": 1, "n_estimators": int(n_estimators), **p})


def fit_with_early_stopping(model: NumpyLGBMRegressor, X: pd.DataFrame, y: np.ndarray) -> int:
    """Fit on all but the last EVAL_FRAC (min MIN_EVAL_SIZE) rows, early stopping on
    those rows; returns the best number of trees (LightGBM's best_iteration_ is 1-based)."""
    eval_size = max(MIN_EVAL_SIZE, int(len(X) * EVAL_FRAC))
    model.fit(X.iloc[:-eval_size], y[:-eval_size],
              eval_set=[(X.iloc[-eval_size:], y[-eval_size:])],
              callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)])
    return int(model.best_iteration_)


def iterative_forecast(model, y_history: np.ndarray, X_future: pd.DataFrame, n_lags: int,
                       feature_names: List[str]) -> np.ndarray:
    """Recursive forecast as LightGBMForecaster.predict (= XGBoostForecaster.predict)."""
    preds: List[float] = []
    hist = y_history.astype(float).tolist()
    Xf = X_future.reset_index(drop=True)
    for t in range(len(Xf)):
        lag_vals = list(reversed(hist[-n_lags:]))
        row = {f"lag_{i + 1}": float(lag_vals[i]) for i in range(n_lags)}
        for col in Xf.columns:
            row[col] = float(Xf.loc[t, col])
        yhat = float(model.predict(pd.DataFrame([row])[feature_names])[0])
        preds.append(yhat)
        hist.append(yhat)
    return np.array(preds, dtype=float)


def evaluate_params_on_fold(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    config: ForecastConfig,
    params: Dict,
    n_lags: int,
    max_train_size: Optional[int],
    use_early_stopping: bool = True,
) -> Tuple[float, float, int]:
    """Returns (MAE, RMSE, best_n_estimators). Same inputs as tune_xgboost.evaluate_params_on_fold."""
    y_train = train_df[config.target_col].values
    y_test = test_df[config.target_col].values

    # Same feature builder as the experiments: covariates + calendar features
    covs = config.weather_covariates
    X_train = prepare_xgboost_features(train_df, config.date_col, train_df[covs] if covs else None)
    X_test = prepare_xgboost_features(test_df, config.date_col, test_df[covs] if covs else None)

    if max_train_size is not None and len(y_train) > max_train_size:
        y_train = y_train[-max_train_size:]
        X_train = X_train.iloc[-max_train_size:].reset_index(drop=True)

    X_sup, y_sup = create_lagged_features(y_train, X_train, n_lags=n_lags)

    model = NumpyLGBMRegressor(**params)
    if use_early_stopping:
        best_iteration = fit_with_early_stopping(model, X_sup, y_sup)
    else:
        model.fit(X_sup, y_sup)
        best_iteration = params.get("n_estimators", MAX_ESTIMATORS)

    y_pred = iterative_forecast(model, y_train, X_test, n_lags, list(X_sup.columns))

    # Imputed hours (Functioning Day == 'No') are excluded from scoring
    calc = MetricsCalculator()
    train_mask = calc.observed_mask(train_df, config.functioning_day_col)
    if max_train_size is not None and len(train_mask) > max_train_size:
        train_mask = train_mask[-max_train_size:]
    metrics = calc.calculate_all(
        y_test, y_pred, y_train,
        test_mask=calc.observed_mask(test_df, config.functioning_day_col),
        train_mask=train_mask,
    )
    return float(metrics["MAE"]), float(metrics["RMSE"]), best_iteration


def tune_lightgbm(
    df: pd.DataFrame,
    config: ForecastConfig,
    city: str,
    scenario: str = "clean_only",
    trials: int = 100,
    seed: int = 42,
    n_lags_options: Optional[List[int]] = None,
    max_train_size: int = 8000,
    verbose: bool = True,
) -> Dict:
    if scenario not in SCENARIOS:
        raise ValueError(f"scenario must be one of {SCENARIOS}")
    config.weather_covariates = select_covariates(config, df, scenario)
    cv = TimeSeriesCV(config)

    cutoff_date = cv.get_cutoff_date(df)
    tune_df = df[df[config.date_col] <= cutoff_date].copy()
    splits = cv.split(tune_df, config.tune_horizon)
    if len(splits) == 0:
        raise RuntimeError("No CV splits available for the given horizon/config.")
    # Last config.tune_folds folds, without fully imputed test windows (as tune_xgboost.py)
    tune_split_indices = cv.tune_fold_indices(splits)

    if not n_lags_options:
        n_lags_options = [12, 24, 48, 168]

    if verbose:
        print("=" * 70)
        print(f"LIGHTGBM TUNING (Optuna TPE + early stopping) | city={city} | horizon={config.tune_horizon}h | scenario={scenario}")
        print("=" * 70)
        print(f"Trials: {trials} | tune folds: {len(tune_split_indices)} | seed: {seed}")
        print(f"n_lags_options: {n_lags_options} | max train size: {max_train_size}")
        print(f"Early stopping rounds: {EARLY_STOPPING_ROUNDS} | Max estimators: {MAX_ESTIMATORS}")
        print(f"Cutoff date (held-out test start): {cutoff_date} | tuning observations: {len(tune_df)}")
        print(f"n_train_samples: {config.n_train_samples}")
        print(f"Covariates used ({len(config.weather_covariates)}): {config.weather_covariates}")
        print("=" * 70, flush=True)

    trial_best_iterations: Dict[int, List[int]] = {}

    def objective(trial: optuna.Trial) -> float:
        params = suggest_params(trial)
        trial_n_lags = trial.suggest_categorical("n_lags", n_lags_options)
        maes: List[float] = []
        best_iters: List[int] = []
        for fold_idx in tune_split_indices:
            train_df, test_df = splits[fold_idx]
            try:
                mae, _, best_iter = evaluate_params_on_fold(
                    train_df=train_df, test_df=test_df, config=config,
                    params=params, n_lags=trial_n_lags, max_train_size=max_train_size,
                    use_early_stopping=True,
                )
            except Exception as e:                                   # noqa: BLE001
                if verbose:
                    print(f"  Trial {trial.number} FAILED fold {fold_idx}: {str(e)[:160]}")
                raise optuna.exceptions.TrialPruned()
            maes.append(mae)
            best_iters.append(best_iter)
        trial_best_iterations[trial.number] = best_iters
        mae_mean = float(np.mean(maes))
        if verbose:
            print(f"  Trial {trial.number:>3}/{trials} | MAE={mae_mean:.2f} | n_lags={trial_n_lags} | "
                  f"leaves={params['num_leaves']} | depth={params['max_depth']} | "
                  f"lr={params['learning_rate']:.4f} | avg_n_estimators={int(np.mean(best_iters))}", flush=True)
        return mae_mean

    study = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=seed, multivariate=True))
    study.optimize(objective, n_trials=trials)

    best_trial = study.best_trial
    best_params_optuna = dict(best_trial.params)
    best_n_lags = int(best_params_optuna.pop("n_lags"))
    best_n_estimators = int(np.mean(trial_best_iterations[best_trial.number]))
    best_params = final_params(best_params_optuna, best_n_estimators)

    if verbose:
        print("\n" + "=" * 70 + "\nBEST PARAMETERS FOUND\n" + "=" * 70)
        print(f"Tuning MAE={best_trial.value:.2f} | n_lags={best_n_lags} | "
              f"n_estimators (early stopping)={best_n_estimators}")
        print(json.dumps(best_params, indent=2))

    # Validation as in the experiments: fixed n_estimators, no early stopping, same folds
    mae_values: List[float] = []
    rmse_values: List[float] = []
    for fold_idx in tune_split_indices:
        train_df, test_df = splits[fold_idx]
        try:
            mae, rmse, _ = evaluate_params_on_fold(
                train_df=train_df, test_df=test_df, config=config,
                params=best_params, n_lags=best_n_lags, max_train_size=max_train_size,
                use_early_stopping=False,
            )
        except Exception as e:                                       # noqa: BLE001
            if verbose:
                print(f"  Fold {fold_idx}: FAILED - {str(e)[:160]}")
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
        "model": MODEL_NAMES[scenario],
        "n_train_samples": config.n_train_samples,
        "tuning_period": cv.get_tuning_period(tune_df),
        "n_lags": best_n_lags,
        "lgb_params": best_params,
        "tuning": {
            "search_type": "optuna_tpe_multivariate_with_early_stopping",
            "trials": int(trials),
            "tune_folds": len(list(tune_split_indices)),
            "seed": int(seed),
            "metric_optimized": "MAE",
            "best_tune_mae_mean": float(best_trial.value),
            "n_lags_options": list(map(int, n_lags_options)),
            "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
            "max_estimators_cap": MAX_ESTIMATORS,
        },
        "mae_mean": mae_mean,
        "mae_std": float(np.std(mae_values)) if mae_values else float("nan"),
        "rmse_mean": rmse_mean,
        "rmse_std": float(np.std(rmse_values)) if rmse_values else float("nan"),
        "validation_folds": int(len(mae_values)),
        "max_train_size": int(max_train_size),
        "covariates_used": list(config.weather_covariates),
        "time_features_used": list(TIME_FEATURES),
    }


def save_results(params: dict, output_dir: str) -> Path:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    city, scenario, n_train = params["city"], params["scenario"], params["n_train_samples"]
    # complete JSON printed to the log first (restorable if the write fails)
    return save_params_json(params, out_dir / f"lightgbm_best_params_{city}_{scenario}_{n_train}_{timestamp}.json")


def run_city(city: str, args) -> None:
    from cities import get_config
    config = get_config(city)
    n_lags_options = [int(x.strip()) for x in args.n_lags_options.split(",") if x.strip()]
    df, _ = load_and_prepare_data(config)
    print(f"Loaded {len(df)} observations for {city}")
    params = tune_lightgbm(df, config, city, scenario=args.scenario, trials=args.trials, seed=args.seed,
                           n_lags_options=n_lags_options, max_train_size=args.max_train_size)
    save_results(params, args.output_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune LightGBM (Optuna TPE + early stopping)")
    parser.add_argument("--city", choices=ALL_CITY_NAMES, default=None,
                        help="City to tune (default: all cities)")
    parser.add_argument("--scenario", choices=list(SCENARIOS), default="clean_only",
                        help="Covariate set (default: clean_only)")
    parser.add_argument("--trials", type=int, default=100, help="Optuna TPE trials")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--max-train-size", type=int, default=8000, help="Maximum training observations")
    parser.add_argument("--output-dir", default="results/tuning", help="Directory to save results")
    parser.add_argument("--n-lags-options", type=str, default="12,24,48,168")
    args = parser.parse_args()
    check_output_dir(args.output_dir)   # a read-only folder must stop the job now, not after hours

    for city in ([args.city] if args.city else CITY_NAMES):
        print("\n" + "=" * 70 + f"\nTUNING LIGHTGBM FOR: {city.upper()} ({args.scenario})\n" + "=" * 70)
        run_city(city, args)
    print("\n" + "=" * 70 + "\nALL TUNING COMPLETE\n" + "=" * 70)


if __name__ == "__main__":
    main()
