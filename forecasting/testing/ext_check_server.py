"""
Functional check of TabPFN-3.5 with the real weights. Run with the main environment's
Python from the repository root; the model server starts in its own environment:

    .venv/bin/python forecasting/testing/ext_check_server.py

Uses the model classes of the experiments (models/tabpfn3_model.py) on a synthetic hourly
series (daily + weekly cycle with noise, 2,184 context hours, 9 covariates, one of them
constant) and checks, with and without weather, that the forecast has the right length,
is finite and is closer to the truth than the context mean. Prints the seconds per
forecast; the first call includes loading the model.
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


def make_case(horizon, n_ctx=2184, seed=0):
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


def make_models():
    from models.tabpfn3_model import TabPFN35TableForecaster_CalFix, TabPFN35TableForecaster_CalFix_NoWeather
    return TabPFN35TableForecaster_CalFix(), TabPFN35TableForecaster_CalFix_NoWeather()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, default=3, help="timed forecasts after the first")
    ap.add_argument("--horizon", type=int, default=24)
    args = ap.parse_args()

    print(f"python: {sys.executable}\nCPUs for the job: {os.environ.get('SLURM_CPUS_PER_TASK', '(not in a SLURM job)')}\n")
    failed = False
    for model in make_models():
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
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
