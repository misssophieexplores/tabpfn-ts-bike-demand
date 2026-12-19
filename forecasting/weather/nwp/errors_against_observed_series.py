"""
How large are the real forecast errors if they are measured against the series the bike data use as observed
weather (Open-Meteo archive, default model selection) instead of ERA5-Seamless (the reference of the
calibration, build_nwp_calibration.py)?

The calibration files store, per real ECMWF run and lead time, e_ERA5 = forecast - ERA5-Seamless at the
reference point. With D = default - ERA5-Seamless at the same point and valid time, the error against the
default series is e_default = forecast - default = e_ERA5 - D. Both are compared for the runs whose valid
times lie in 2025 (the evaluation year), per city, variable (temperature, humidity, wind speed) and
lead-time range, with each run's error reduced by the mean error of its comparable runs (same start hour,
start day of year within +/-30 days), as the simulation does (nwp_error_model.candidate_runs).

ratio = MAE against default / MAE against ERA5: below 1 = the simulated errors (measured against ERA5) are
larger than the errors a model trained on the bike data's weather would face; above 1 = smaller.

Needs internet (Open-Meteo, no key). Run from the repository root (about a minute):
    python forecasting/weather/nwp/errors_against_observed_series.py
Writes results/weather_validation/errors_against_observed_series.csv and .md.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[3]
URL = "https://archive-api.open-meteo.com/v1/archive"
VARS = ["temperature_2m", "relative_humidity_2m", "wind_speed_10m"]      # order of tqw_errors
LABEL = {"temperature_2m": "temperature (°C)", "relative_humidity_2m": "humidity (pp)",
         "wind_speed_10m": "wind speed (m/s)"}
BUCKETS = [(1, 6), (7, 24), (25, 48), (49, 168)]
CITIES = ["seoul_2024_2025", "london_2024_2025", "washington_2024_2025"]


def fetch(lat, lon, model=None):
    p = dict(latitude=lat, longitude=lon, start_date="2024-12-20", end_date="2025-12-31",
             hourly=",".join(VARS), timezone="GMT", wind_speed_unit="ms")
    if model:
        p["models"] = model
    for attempt in range(4):
        r = requests.get(URL, params=p, timeout=300)
        if r.ok:
            h = pd.DataFrame(r.json()["hourly"])
            return h.set_index(pd.to_datetime(h.pop("time")))
        time.sleep(2 ** attempt * 5)
    r.raise_for_status()


def seasonal_debias(e, hour, doy):
    """e [runs, leads]: each run minus the mean of its comparable runs (same start hour, +/-30 days)."""
    out = np.full_like(e, np.nan)
    for k in range(len(e)):
        d = np.abs(doy - doy[k]); d = np.minimum(d, 366 - d)
        c = (hour == hour[k]) & (d <= 30)
        out[k] = e[k] - np.nanmean(e[c], axis=0)
    return out


def city_rows(city, fetcher=fetch):
    sys.path.insert(0, str(ROOT / "forecasting"))
    from cities import get_config
    import weather.nwp.analyze_nwp_errors as A
    cfg = get_config(city)
    z = np.load(ROOT / "forecasting" / cfg.nwp_calibration_file, allow_pickle=True)
    e_era5 = z["tqw_errors"].astype(float)                 # [runs, lead 0..192, 3]
    ri = pd.to_datetime(z["run_init_utc"])
    lat, lon = A.CITIES[city]["lat"], A.CITIES[city]["lon"]
    default, era5 = fetcher(lat, lon), fetcher(lat, lon, "era5_seamless")
    D = (default[VARS] - era5[VARS]).astype(float)
    leads = np.arange(1, 169)
    valid = ri.to_numpy()[:, None] + leads[None, :] * np.timedelta64(1, "h")       # [runs, 168]
    in_2025 = (valid >= np.datetime64("2025-01-01")) & (valid < np.datetime64("2026-01-01"))
    keep = in_2025.all(axis=1)                                                      # runs fully in 2025
    rows = []
    for i, v in enumerate(VARS):
        e = e_era5[keep][:, 1:169, i]
        d = D[v].reindex(pd.DatetimeIndex(valid[keep].ravel())).to_numpy().reshape(e.shape)
        e_def = e - d
        ok = np.isfinite(e).all(axis=1) & np.isfinite(e_def).all(axis=1)
        h, doy = ri[keep][ok].hour.to_numpy(), ri[keep][ok].dayofyear.to_numpy()
        a, b = seasonal_debias(e[ok], h, doy), seasonal_debias(e_def[ok], h, doy)
        for lo, hi in BUCKETS:
            sl = slice(lo - 1, hi)
            m_era5, m_def = float(np.nanmean(np.abs(a[:, sl]))), float(np.nanmean(np.abs(b[:, sl])))
            rows.append(dict(city=city, variable=LABEL[v], lead=f"{lo}-{hi}", n_runs=int(ok.sum()),
                             mae_against_era5=m_era5, mae_against_default=m_def, ratio=m_def / m_era5,
                             mean_D=float(np.nanmean(d[ok][:, sl]))))
    return rows


def main():
    out = ROOT / "results" / "weather_validation"; out.mkdir(parents=True, exist_ok=True)
    rows = []
    for c in CITIES:
        rows += city_rows(c)
        print(f"{c}: done", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(out / "errors_against_observed_series.csv", index=False)
    L = ["# Real ECMWF forecast errors of 2025 against ERA5-Seamless and against the default series "
         "(the bike data's observed weather), at the reference point, seasonal bias removed\n",
         "| city | variable | lead h | runs | MAE against ERA5 | MAE against default | ratio |", "|---|---|---|---|---|---|---|"]
    for _, r in d.iterrows():
        L.append(f"| {r.city.replace('_2024_2025', '')} | {r.variable} | {r.lead} | {r.n_runs} | "
                 f"{r.mae_against_era5:.2f} | {r.mae_against_default:.2f} | {r.ratio:.2f} |")
    L.append(f"\nMedian ratio over all rows: {d.ratio.median():.2f} (range {d.ratio.min():.2f}-{d.ratio.max():.2f})")
    (out / "errors_against_observed_series.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\nWritten to {out.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
