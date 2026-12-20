"""Failed fits of ARIMA and SARIMAX (rule in forecasting/models/statistical.py, guarded_forecast), checked on
the hourly forecasts files: per model, city, scenario and horizon, the windows whose forecast is not finite or
exceeds FAILED_FIT_FACTOR x the largest demand of the 2,184-h lookback window ("would fail"), and the windows
whose forecast equals the weekly Seasonal Naive forecast exactly ("fallback used").
Before the rerun with the rule: "would fail" lists the windows the rule changes. After it: "would fail" is 0
and "fallback used" counts them.

  python analysis/check_failed_fits.py --results results --version statistical_2184h_rep0
  python analysis/check_failed_fits.py --results results --version 'statistical_*'
  (a pattern checks every matching results file; the table then has one block per file). It needs the full
  hourly forecasts (not shipped: the shipped forecasts files hold only the folds with hours not scored).
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "forecasting"))
os.chdir(ROOT)

from data_loading import load_and_prepare_data          # noqa: E402
from models.statistical import FAILED_FIT_FACTOR, FALLBACK_PERIOD   # noqa: E402

CITIES = ["seoul_2024_2025", "london_2024_2025", "washington_2024_2025"]
MODELS = ["ARIMA", "SARIMAX", "SARIMAX_NoWeather", "SARIMAX_WeatherOnly"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--version", default="statistical_2184h_rep0")
    ap.add_argument("--lookback", type=int, default=2184)
    a = ap.parse_args()
    rows, hits = [], []
    for city in CITIES:
        files = sorted(Path(a.results).expanduser().glob(f"forecasts_{city}_{a.version}.csv"))
        if not files:
            print(f"not found: forecasts_{city}_{a.version}.csv")
            continue
        cfg = __import__(f"config_{city}").get_config()
        df, _ = load_and_prepare_data(cfg)
        s = pd.Series(df[cfg.target_col].astype(float).values, index=pd.to_datetime(df[cfg.date_col]))
        lookback_max = s.abs().rolling(a.lookback).max().shift(1)      # max |demand| of the hours before t
        naive = s.shift(FALLBACK_PERIOD)                                # weekly Seasonal Naive forecast of t
        for f in files:
          version = f.stem.split(f"{city}_", 1)[1]
          fc = pd.read_csv(f, usecols=["model", "horizon", "weather_scenario", "fold", "datetime", "y_pred"],
                           parse_dates=["datetime"])
          fc = fc[fc.model.isin(MODELS)]
          if fc.empty:
              continue
          fc["naive"] = naive.reindex(fc.datetime).values
          for key, g in fc.groupby(["model", "horizon", "weather_scenario", "fold"]):
            g = g.sort_values("datetime")
            limit = FAILED_FIT_FACTOR * lookback_max.get(g.datetime.iloc[0], np.nan)
            p = g.y_pred.to_numpy()
            fail = (not np.all(np.isfinite(p))) or np.max(np.abs(p)) > limit
            used = np.allclose(p, g.naive.to_numpy(), rtol=0, atol=1e-6)
            rows.append((version, key[0], city, key[2], key[1], fail, used))
            if fail or used:
                hits.append((version, key[0], city, key[2], key[1], key[3],
                             "would fail" if fail else "fallback used",
                             f"{np.nanmax(np.abs(p)):.4g}", f"{limit:.4g}"))
    if not rows:
        return
    r = pd.DataFrame(rows, columns=["version", "model", "city", "scenario", "horizon", "would_fail", "fallback_used"])
    t = r.groupby(["version", "model", "city", "scenario", "horizon"]).agg(windows=("would_fail", "size"),
                                                               would_fail=("would_fail", "sum"),
                                                               fallback_used=("fallback_used", "sum"))
    print(t.to_string())
    print(f"\nTotal: {int(t.windows.sum())} windows, would fail {int(t.would_fail.sum())}, "
          f"fallback used {int(t.fallback_used.sum())}")
    if hits:
        print("\nWindows:")
        print(pd.DataFrame(hits, columns=["version", "model", "city", "scenario", "horizon", "fold", "status", "max |forecast|",
                                          "limit"]).to_string(index=False))


if __name__ == "__main__":
    main()
