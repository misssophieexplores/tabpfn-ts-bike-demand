"""
Functional check and speed test of the TabPFN-3 and TimesFM-3 models with the
REAL weights (run with the MAIN environment's Python, from the repository root;
the model servers start in their own environments):

    .venv/bin/python forecasting/testing/ext_check_server.py --groups tabpfn3 timesfm3
    .venv/bin/python forecasting/testing/ext_check_server.py --groups timesfm3 --repeat 5 --horizon 168

Uses the model classes exactly as the experiments do (models/tabpfn3_model.py,
models/timesfm3_model.py) on a synthetic hourly series (daily + weekly cycle with
noise; 720 context hours, like a CV fold; 9 covariates, only 3 of them informative,
one constant) and checks, for the with-weather and the no-weather variant, that
  - the forecast has the right length, is finite, and is closer to the truth than
    the context mean,
  - and prints the seconds per forecast with the hours the full v7 run would take
    on THIS machine (3 cities x 1,383 folds x [2 scenarios with weather + 1 without]).
The first call includes loading the model and is reported separately.
Run it on a compute node (slurm/extra_speedtest.sh) for numbers that mean anything.
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "forecasting"))

FOLDS = 3 * 1383        # 3 cities x folds over the 4 horizons (980 + 245 + 123 + 35)


def make_case(horizon, n_ctx=720, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2018-01-01", periods=n_ctx + horizon, freq="h")
    t = np.arange(n_ctx + horizon, dtype=float)
    temp = 10 + 8 * np.sin(2 * np.pi * t / 24) + rng.normal(scale=1.0, size=len(t))
    rain = np.clip(rng.normal(size=len(t)), 0, None)
    signal = 200 + 120 * np.sin(2 * np.pi * t / 24) + 60 * np.sin(2 * np.pi * t / 168) + 4 * temp - 20 * rain
    X = pd.DataFrame({
        "temperature_c": temp, "rain_mm": rain, "wind_ms": np.abs(rng.normal(3, 1, len(t))),
        "snow_depth_cm": 0.0,                                   # constant covariate
        **{f"noise_{i}": rng.normal(size=len(t)) for i in range(5)},
    }, index=idx)
    y = signal + rng.normal(scale=15, size=len(t))
    return y[:n_ctx], signal[n_ctx:], X.iloc[:n_ctx], X.iloc[n_ctx:]


def make_models(group):
    if group == "tabpfn3":
        from models.tabpfn3_model import TabPFN3Forecaster, TabPFN3Forecaster_NoWeather
        return TabPFN3Forecaster(), TabPFN3Forecaster_NoWeather()
    if group == "tabpfn35":
        from models.tabpfn3_model import (TabPFN35Forecaster, TabPFN35Forecaster_NoWeather,
                                          TabPFN35Forecaster_CalFix, TabPFN35Forecaster_CalFix_NoWeather)
        return (TabPFN35Forecaster(), TabPFN35Forecaster_NoWeather(), TabPFN35Forecaster_CalFix(),
                TabPFN35Forecaster_CalFix_NoWeather())
    if group == "tabpfn35t":       # TabPFN-3.5 on the shared feature table (main TabPFN-TS of another study)
        from models.tabpfn3_model import TabPFN35TableForecaster_CalFix, TabPFN35TableForecaster_CalFix_NoWeather
        return TabPFN35TableForecaster_CalFix(), TabPFN35TableForecaster_CalFix_NoWeather()
    from models.timesfm3_model import TimesFM3Forecaster, TimesFM3Forecaster_NoWeather
    return TimesFM3Forecaster(), TimesFM3Forecaster_NoWeather()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", nargs="+", default=["tabpfn3", "timesfm3"], choices=["tabpfn3", "tabpfn35", "tabpfn35t", "timesfm3"])
    ap.add_argument("--repeat", type=int, default=3, help="timed forecasts after the first")
    ap.add_argument("--horizon", type=int, default=24)
    args = ap.parse_args()

    print(f"python: {sys.executable}\nCPUs for the job: {os.environ.get('SLURM_CPUS_PER_TASK', '(not in a SLURM job)')}\n")
    failed = False
    rows = []
    for group in args.groups:
        mean_t = {}
        for model in make_models(group):
            times = []
            for i in range(1 + args.repeat):
                y, truth, Xtr, Xte = make_case(args.horizon, seed=i)
                t0 = time.perf_counter()
                try:
                    model.reset()
                    model.fit(y, Xtr)
                    pred = model.predict(args.horizon, Xte)
                except Exception as e:                           # noqa: BLE001
                    print(f"[FAIL] {model.name}: {type(e).__name__}: {e}")
                    failed = True
                    break
                secs = time.perf_counter() - t0
                mae = float(np.mean(np.abs(pred - truth)))
                base = float(np.mean(np.abs(y.mean() - truth)))
                good = len(pred) == args.horizon and np.all(np.isfinite(pred)) and mae < 0.5 * base
                if not good:
                    print(f"[FAIL] {model.name}: forecast check failed (len {len(pred)}, MAE {mae:.1f} vs mean-forecast {base:.1f})")
                    failed = True
                times.append(secs)
                print(f"[{model.name}] forecast {i + 1}: {secs:6.2f} s  MAE {mae:6.1f} (context-mean MAE {base:6.1f})"
                      + ("  <- first call (includes loading)" if i == 0 else ""))
            if len(times) > 1:
                mean_t[model.name] = float(np.mean(times[1:]))
        if len(mean_t) == 2:
            w, nw = list(mean_t.values())
            hours = FOLDS * (2 * w + nw) / 3600
            rows.append((group, w, nw, hours))

    print("\ngroup      s/forecast with weather   without   full run (12,447 forecasts)   fits the 8 x 48 h chain (384 h)?")
    for group, w, nw, hours in rows:
        print(f"{group:10s} {w:12.2f}  {nw:14.2f}   {hours:9.1f} h = {hours / 24:5.1f} days          {'yes' if hours < 384 else 'NO'}")
    print("\nNote: the estimate uses the chosen --horizon for all folds; h=6 / h=168 folds differ slightly in cost.")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
