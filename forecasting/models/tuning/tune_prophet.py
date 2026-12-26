"""
Prophet Hyperparameter Tuning (random search)

Tuned for the horizon TUNE_HORIZON (environment variable, default 24 h).

Tunes: changepoint_prior_scale, seasonality_prior_scale, seasonality_mode

Seasonality: daily and weekly on, yearly off (the training window is
far shorter than one year). holidays_prior_scale is not tuned: the model has
no holidays, so it has no effect.

Usage:
    # Tune all cities:
    python forecasting/models/tuning/tune_prophet.py

    # Tune a specific city only:
    python forecasting/models/tuning/tune_prophet.py --city seoul_2024_2025

    # Override trials or seed:
    python forecasting/models/tuning/tune_prophet.py --city seoul_2024_2025 --trials 100
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # forecasting/

import argparse
import contextlib
import json
import logging
import os
import traceback
import warnings
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from cities import CITY_NAMES
from config import ForecastConfig
from evaluation.cv import TimeSeriesCV, stat_tuning_folds
from evaluation.metrics import MetricsCalculator
from run_experiments import load_and_prepare_data
from provenance import check_output_dir, save_params_json

# Silence Prophet / cmdstanpy sampler output
logging.getLogger("prophet").setLevel(logging.WARNING)
logging.getLogger("cmdstanpy").setLevel(logging.WARNING)


@contextlib.contextmanager
def _suppress_stdout():
    """Redirect stdout/stderr to /dev/null (suppresses Stan sampler noise)."""
    with open(os.devnull, "w") as devnull:
        old_out, old_err = sys.stdout, sys.stderr
        try:
            sys.stdout = devnull
            sys.stderr = devnull
            yield
        finally:
            sys.stdout = old_out
            sys.stderr = old_err


def sample_params(rng: np.random.Generator) -> Dict:
    return {
        "changepoint_prior_scale": float(
            np.exp(rng.uniform(np.log(0.001), np.log(0.5)))
        ),
        "seasonality_prior_scale": float(
            np.exp(rng.uniform(np.log(0.01), np.log(10.0)))
        ),
        "seasonality_mode": str(rng.choice(["multiplicative", "additive"])),
    }


def evaluate_params_on_fold(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    config: ForecastConfig,
    params: Dict,
    scenario: Optional[str] = None,
    fold_idx: int = 0,
    weather_proc=None,
) -> Tuple[float, float]:
    from prophet import Prophet
    if scenario:
        # Prophet with covariates (clean_only: all; weather_only: weather without holiday and season),
        # with the fold inputs of the experiments (observed weather)
        from fold_runner import prepare_fold_inputs
        from models.prophet_models import ProphetForecaster_Covariates, ProphetForecaster_WeatherOnly
        cls = ProphetForecaster_WeatherOnly if scenario == "weather_only" else ProphetForecaster_Covariates
        model = cls(yearly_seasonality=False, weekly_seasonality=True, daily_seasonality=True, **params)
        y_tr, X_tr, _, X_te = prepare_fold_inputs(config, model, weather_proc, train_df, test_df, "clean_only",
                                                  config.tune_horizon, fold_idx)
        with warnings.catch_warnings(), _suppress_stdout():
            warnings.filterwarnings("ignore")
            model.fit(y_tr, X_tr)
            y_pred = model.predict(config.tune_horizon, X_te)
        return _score(train_df, test_df, config, y_pred)

    prophet_train = pd.DataFrame({
        "ds": train_df[config.date_col].values,
        "y": train_df[config.target_col].values,
    })

    model = Prophet(
        yearly_seasonality=False,
        weekly_seasonality=True,
        daily_seasonality=True,
        **params,
    )

    with warnings.catch_warnings(), _suppress_stdout():
        warnings.filterwarnings("ignore")
        model.fit(prophet_train)

    last_train_date = prophet_train["ds"].iloc[-1]
    future_dates = pd.date_range(
        start=last_train_date + pd.Timedelta(hours=1),
        periods=config.tune_horizon,
        freq="h",
    )
    forecast = model.predict(pd.DataFrame({"ds": future_dates}))
    y_pred = forecast["yhat"].values
    return _score(train_df, test_df, config, y_pred)


def _score(train_df, test_df, config, y_pred) -> Tuple[float, float]:
    y_test = test_df[config.target_col].values[: config.tune_horizon]
    # Imputed hours (Functioning Day == 'No') are excluded from scoring
    calc = MetricsCalculator()
    metrics = calc.calculate_all(
        y_test, y_pred, train_df[config.target_col].values,
        test_mask=calc.observed_mask(test_df, config.functioning_day_col)[: config.tune_horizon],
        train_mask=calc.observed_mask(train_df, config.functioning_day_col),
    )
    return float(metrics["MAE"]), float(metrics["RMSE"])


def tune_prophet(
    df: pd.DataFrame,
    config: ForecastConfig,
    city: str,
    trials: int = 50,
    seed: int = 42,
    verbose: bool = True,
    scenario: Optional[str] = None,
) -> Dict:
    from weather.weather_processor import WeatherProcessor
    weather_proc = WeatherProcessor(config) if scenario else None
    cv = TimeSeriesCV(config)

    # Only tune on pre-cutoff data — never touch the held-out test period
    cutoff_date = cv.get_cutoff_date(df)
    tune_df = df[df[config.date_col] <= cutoff_date].copy()
    # the windows of the XGBoost tuning at TUNE_HORIZON
    splits, fold_range = stat_tuning_folds(cv, tune_df, config, cutoff_date)

    if len(splits) == 0:
        raise RuntimeError("No CV splits available for the given horizon/config.")

    if len(fold_range) == 0:
        raise RuntimeError(
            f"fold_range is empty — splits={len(splits)}, tune_folds={config.tune_folds}. "
            "Check config.tune_folds is not 0 and that enough data exists for CV splits."
        )

    rng = np.random.default_rng(seed)

    if verbose:
        print("=" * 70)
        print(
            f"PROPHET TUNING (random search) | city={city} "
            f"| horizon={config.tune_horizon}h"
        )
        print("=" * 70)
        print(f"Trials: {trials}")
        print(
            f"Folds: {len(fold_range)} "
            f"({'all' if config.tune_folds is None else config.tune_folds})"
        )
        print(f"Cutoff date (held-out test start): {cutoff_date}")
        print(f"Tuning on {len(tune_df)} observations (pre-cutoff)")
        print(f"n_train_samples: {config.n_train_samples}")
        print("=" * 70)

    best_params: Optional[Dict] = None
    best_mae = float("inf")
    best_rmse = float("inf")
    n_failed = 0

    for t in range(1, trials + 1):
        params = sample_params(rng)
        maes: List[float] = []
        rmses: List[float] = []
        failed = False

        for fold_idx in fold_range:
            train_df, test_df = splits[fold_idx]
            try:
                mae, rmse = evaluate_params_on_fold(
                    train_df, test_df, config, params, scenario, fold_idx, weather_proc
                )
                maes.append(mae)
                rmses.append(rmse)
            except Exception:
                failed = True
                n_failed += 1
                print(
                    f"\n[{t:>4}/{trials}] FAILED fold {fold_idx} "
                    f"(params: cps={params['changepoint_prior_scale']:.4f} "
                    f"sps={params['seasonality_prior_scale']:.4f} "
                    f"mode={params['seasonality_mode']}):"
                )
                traceback.print_exc()
                break

        if failed or not maes:
            continue

        mae_mean = float(np.mean(maes))
        rmse_mean = float(np.mean(rmses))

        if verbose and (t <= 10 or t % 10 == 0):
            print(
                f"[{t:>4}/{trials}] MAE={mae_mean:.2f} RMSE={rmse_mean:.2f} | "
                f"cps={params['changepoint_prior_scale']:.4f} "
                f"sps={params['seasonality_prior_scale']:.4f} "
                f"mode={params['seasonality_mode']}"
            )

        if mae_mean < best_mae:
            best_mae = mae_mean
            best_rmse = rmse_mean
            best_params = params

    if best_params is None:
        raise RuntimeError(
            f"No successful trials out of {trials} attempted ({n_failed} fold failures). "
            "Check tracebacks above for the root cause."
        )

    if verbose:
        print("\n" + "=" * 70)
        print("BEST PARAMETERS FOUND")
        print("=" * 70)
        print(f"Tuning MAE={best_mae:.2f}  RMSE={best_rmse:.2f}")
        print(json.dumps(best_params, indent=2))
        print(f"\nValidating on {len(fold_range)} folds...")

    mae_values: List[float] = []
    rmse_values: List[float] = []

    for fold_idx in fold_range:
        train_df, test_df = splits[fold_idx]
        try:
            mae, rmse = evaluate_params_on_fold(
                train_df, test_df, config, best_params, scenario, fold_idx, weather_proc
            )
            mae_values.append(mae)
            rmse_values.append(rmse)
            if verbose:
                print(f"  Fold {fold_idx}: MAE={mae:.1f}, RMSE={rmse:.1f}")
        except Exception:
            print(f"  Fold {fold_idx}: FAILED")
            traceback.print_exc()

    mae_mean = float(np.mean(mae_values)) if mae_values else float("nan")
    mae_std = float(np.std(mae_values)) if mae_values else float("nan")
    rmse_mean = float(np.mean(rmse_values)) if rmse_values else float("nan")
    rmse_std = float(np.std(rmse_values)) if rmse_values else float("nan")

    if verbose:
        print("\nValidation results:")
        print(f"  MAE:  {mae_mean:.2f} ± {mae_std:.2f}")
        print(f"  RMSE: {rmse_mean:.2f} ± {rmse_std:.2f}")

    covariates_used = []
    if scenario:
        covariates_used = [c for c in weather_proc.get_weather_columns("clean_only")
                           if scenario != "weather_only" or c not in weather_proc.get_holiday_season_columns()]
    return {
        "city": city,
        **({"scenario": scenario, "covariates_used": covariates_used} if scenario else {}),
        "n_train_samples": config.n_train_samples, "history_hours": config.history_hours,
        "tune_horizon": int(config.tune_horizon),
        "tuning_period": cv.get_tuning_period(tune_df),
        "prophet_params": best_params,
        "tuning": {
            "search_type": "random_search",
            "trials": int(trials),
            "tune_folds": len(fold_range),
            "seed": int(seed),
            "metric_optimized": "MAE",
            "best_tune_mae_mean": float(best_mae),
            "best_tune_rmse_mean": float(best_rmse),
        },
        "mae_mean": mae_mean,
        "mae_std": mae_std,
        "rmse_mean": rmse_mean,
        "rmse_std": rmse_std,
        "validation_folds": len(mae_values),
    }


def _htag(params: dict) -> str:
    """'' for the 24-h tuning, '_h<H>' for another tuning horizon"""
    h = int(params.get("tune_horizon", 24))
    return "" if h == 24 else f"_h{h}"


def save_results(params: dict, output_dir: str) -> Path:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    city, n_train = params["city"], params.get("history_hours", params["n_train_samples"])
    scen = f"_{params['scenario']}" if params.get("scenario") else ""
    output_file = out_dir / f"prophet_best_params_{city}{scen}_{n_train}{_htag(params)}_{timestamp}.json"
    # complete JSON printed to the log first (restorable if the write fails)
    return save_params_json(params, output_file)


def run_city(city: str, args) -> None:
    from cities import get_config
    config = get_config(city)

    print(f"\nLoading data for {city}...")
    df, _ = load_and_prepare_data(config)
    print(f"Loaded {len(df)} observations")

    params = tune_prophet(
        df=df,
        config=config,
        city=city,
        trials=args.trials,
        seed=args.seed,
        verbose=True,
        scenario=args.scenario,
    )
    output_file = save_results(params, args.output_dir)
    print(f"  --> config.prophet_params_file = '{output_file}'")


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune Prophet (random search)")
    parser.add_argument(
        "--city",
        type=str,
        choices=CITY_NAMES,
        default=None,
        help="City to tune (default: all cities)",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=50,
        help="Random search trials (default: 50)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--scenario", type=str, default=None, choices=["clean_only", "weather_only"],
                        help="Prophet with covariates (default: none, univariate Prophet)")
    parser.add_argument(
        "--output-dir", type=str, default="results/tuning", help="Directory to save results"
    )
    args = parser.parse_args()
    # A read-only output folder must stop the job now, not after hours of tuning
    check_output_dir(args.output_dir)

    cities = [args.city] if args.city else CITY_NAMES

    for city in cities:
        print("\n" + "=" * 70)
        print(f"TUNING PROPHET FOR: {city.upper()}")
        print("=" * 70)
        run_city(city, args)

    print("\n" + "=" * 70)
    print("ALL TUNING COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()