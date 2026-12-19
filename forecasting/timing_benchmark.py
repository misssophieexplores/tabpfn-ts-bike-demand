"""
Runtime benchmark of the revision (slurm/run_experiments.sh timing).

The runtimes in the results files come from jobs on different nodes, with different numbers of CPUs
and other jobs next to them, so they are not comparable between models. This script times every model
on the SAME sample of forecast windows, one model after another, in one process on one node:
  --device cpu: all models of the revision on CPU (CUDA hidden), the job's CPUs (OMP_NUM_THREADS)
  --device gpu: TabPFN-TS (TabPFN-3.5) on the GPU
Per (city, horizon): --folds windows spread evenly over the evaluation period, observed weather.
Before the timed windows, each model forecasts one window that is not timed (warm-up: TabPFN loads its
weights, XGBoost and torch start their thread pools). Measured: fit and predict time of each window
(fold_runner.run_fold, the same code as the experiments). Output: one row per window, with the hardware.

Run with the settings of the revision (the job sets them):
    PROTOCOL=paper1r REPETITION=0 MODEL_SEED=42 RESULTS_VERSION=r1_rep0 \\
        python forecasting/timing_benchmark.py --device cpu --out results/timing_r1_cpu.csv
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

CPU_MODELS = ["seasonal_naive", "arima", "sarimax", "prophet", "neuralprophet",
              "xgboost", "xgboost_direct", "xgboost_perlead", "xgboost_ts_calfix", "tabpfn35t_calfix",
              "xgboost_noweather", "xgboost_direct_noweather", "xgboost_perlead_noweather",
              "xgboost_ts_calfix_noweather",
              "neuralprophet_noweather", "tabpfn35t_calfix_noweather",
              "sarimax_noweather", "prophet_covariates"]   # SARIMAX_NC; Prophet with all covariates ("prophet" = Prophet_NC)
# TabPFN-TS = TabPFN-3.5 (TabPFN35T_CalFix*, server in .tabpfn35_venv)
GPU_MODELS = ["tabpfn35t_calfix", "tabpfn35t_calfix_noweather"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Runtime benchmark (revision)")
    parser.add_argument("--device", choices=["cpu", "gpu"], required=True)
    parser.add_argument("--folds", type=int, default=10, help="timed windows per city and horizon")
    parser.add_argument("--cities", nargs="+", default=None)
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""          # before torch is imported

    import numpy as np
    import pandas as pd
    from cities import CITY_NAMES, get_config
    from evaluation.cv import TimeSeriesCV
    from fold_runner import run_fold
    from provenance import get_code_version, get_hardware_info
    from run_experiments import build_models, load_and_prepare_data
    from weather.weather_processor import WeatherProcessor

    keys = args.models or (CPU_MODELS if args.device == "cpu" else GPU_MODELS)
    rows = []
    for city in args.cities or CITY_NAMES:
        config = get_config(city)
        df, _ = load_and_prepare_data(config)
        cv = TimeSeriesCV(config)
        models = build_models(config, keys)
        for horizon in config.horizons:
            splits = cv.split(df, horizon, partial_last_fold=True)
            full = [i for i, (_, te) in enumerate(splits) if len(te) == horizon]
            picks = [full[int(p)] for p in np.unique(np.linspace(0, len(full) - 1, args.folds + 1).round())]
            for model in models:
                m = model.horizon_factory[horizon]() if getattr(model, "horizon_factory", None) else model
                wp = WeatherProcessor(config)
                for n, fold in enumerate(picks):        # picks[0]: warm-up, not timed
                    train_df, test_df = splits[fold]
                    metrics, _ = run_fold(config, m, wp, train_df, test_df, "clean_only", horizon, fold,
                                          "timing", get_code_version())
                    if n == 0:
                        continue
                    rows.append({"device_requested": args.device, "dataset": city, "model": m.name,
                                 "horizon": horizon, "fold": fold, "train_hours": len(train_df),
                                 "fit_time_s": metrics["fit_time_s"], "predict_time_s": metrics["predict_time_s"],
                                 "runtime_s": metrics["runtime_s"], "MASE": metrics["MASE"],
                                 "omp_threads": os.environ.get("OMP_NUM_THREADS"),
                                 **get_code_version(), **get_hardware_info()})
                print(f"{city} | {m.name} | h={horizon}: median "
                      f"{pd.DataFrame(rows).query('model == @m.name and horizon == @horizon and dataset == @city')['runtime_s'].median():.3f} s",
                      flush=True)
                pd.DataFrame(rows).to_csv(args.out, index=False)     # after every model: nothing lost
    print(f"Written {args.out} ({len(rows)} windows)")


if __name__ == "__main__":
    main()
