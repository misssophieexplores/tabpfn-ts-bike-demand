"""
How different are the two "observed weather" series of this study?

  observed  = the weather columns of the bike data: Open-Meteo archive, DEFAULT model selection, at the
              weather point of data/provenance/recent/build_recent_data.py (city centre; Seoul: station 108)
  reference = what the forecast errors are measured against (build_nwp_calibration.py): Open-Meteo archive,
              model era5_seamless, at the station of forecasting/weather/nwp/analyze_nwp_errors.py
              (Seoul: station 108, the same point; London: Heathrow; Washington: Reagan National)

For 2025 (the evaluation year), per city and variable: mean absolute difference and mean difference of
  (a) observed vs reference (both differences: model selection and place)
  (b) observed vs era5_seamless at the observed point (model selection only)
next to the size of the simulated forecast errors at 24 h (results/data_numbers/weather_errors.csv).
If (a) is small against the forecast errors, measuring the errors against the reference is harmless.

Needs internet (Open-Meteo, no key). Run from the repository root (about a minute):
    python forecasting/weather/nwp/compare_observed_vs_reference.py
Writes results/weather_validation/observed_vs_reference.csv and observed_vs_reference.md.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[3]
URL = "https://archive-api.open-meteo.com/v1/archive"
VARS = {"temperature_2m": "temperature (°C)", "relative_humidity_2m": "humidity (pp)",
        "wind_speed_10m": "wind speed (m/s)", "shortwave_radiation": "solar radiation (W/m2)",
        "precipitation": "precipitation (mm/h)"}
# city: (observed point = build_recent_data.WEATHER_POINT, reference point = analyze_nwp_errors.CITIES)
POINTS = {"seoul_2024_2025": ((37.5714, 126.9658), (37.5714, 126.9658)),
          "london_2024_2025": ((51.5074, -0.1278), (51.479, -0.449)),
          "washington_2024_2025": ((38.9073, -77.0369), (38.8483, -77.0342))}
ERR_COL = {"temperature_2m": "temperature_mae_C", "relative_humidity_2m": "humidity_mae_pp",
           "wind_speed_10m": "wind_speed_mae_ms"}


def fetch(lat, lon, model=None):
    p = dict(latitude=lat, longitude=lon, start_date="2025-01-01", end_date="2025-12-31",
             hourly=",".join(VARS), timezone="GMT", wind_speed_unit="ms")
    if model:
        p["models"] = model
    for attempt in range(4):
        r = requests.get(URL, params=p, timeout=300)
        if r.ok:
            h = r.json()["hourly"]
            return pd.DataFrame(h).set_index("time")
        time.sleep(2 ** attempt * 5)
    r.raise_for_status()


def check_points():
    sys.path.insert(0, str(ROOT / "forecasting"))
    sys.path.insert(0, str(ROOT / "data" / "provenance" / "recent"))
    try:
        import weather.nwp.analyze_nwp_errors as A
        import build_recent_data as B
        for c, (obs, ref) in POINTS.items():
            city = c.replace("_2024_2025", "")
            assert tuple(B.WEATHER_POINT[city]) == obs, (c, B.WEATHER_POINT[city], obs)
            assert (A.CITIES[c]["lat"], A.CITIES[c]["lon"]) == ref, (c, A.CITIES[c], ref)
    except ImportError as e:
        print(f"(points not checked against the code: {e})")


def main():
    check_points()
    out = ROOT / "results" / "weather_validation"; out.mkdir(parents=True, exist_ok=True)
    err_file = ROOT / "results" / "data_numbers" / "weather_errors.csv"
    err = pd.read_csv(err_file) if err_file.exists() else None
    rows = []
    for c, (obs, ref) in POINTS.items():
        o = fetch(*obs)
        r_ref = fetch(*ref, model="era5_seamless")
        r_obs = fetch(*obs, model="era5_seamless")
        for v, label in VARS.items():
            a, b, b2 = o[v].astype(float), r_ref[v].astype(float), r_obs[v].astype(float)
            ok, ok2 = a.notna() & b.notna(), a.notna() & b2.notna()
            e24 = np.nan
            if err is not None and v in ERR_COL:
                e24 = float(err[(err.city == c) & (err.lead_h == 24)][ERR_COL[v]].iloc[0])
            rows.append(dict(city=c, variable=label, n_hours=int(ok.sum()),
                             mad_observed_vs_reference=float((a[ok] - b[ok]).abs().mean()),
                             mean_diff_observed_minus_reference=float((a[ok] - b[ok]).mean()),
                             mad_model_selection_only=float((a[ok2] - b2[ok2]).abs().mean()),
                             identical_share_model_selection=float((a[ok2] == b2[ok2]).mean()),
                             forecast_error_mae_24h=e24))
        print(f"{c}: done", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(out / "observed_vs_reference.csv", index=False)
    L = ["# Observed weather (bike data) vs the reference of the forecast errors, 2025\n",
         "| city | variable | mean abs. diff. observed vs reference | mean diff. | mean abs. diff., model "
         "selection only | identical hours (model selection only) | simulated forecast error, MAE 24 h |",
         "|---|---|---|---|---|---|---|"]
    for _, r in d.iterrows():
        L.append(f"| {r.city.replace('_2024_2025', '')} | {r.variable} | {r.mad_observed_vs_reference:.2f} | "
                 f"{r.mean_diff_observed_minus_reference:+.2f} | {r.mad_model_selection_only:.2f} | "
                 f"{100 * r.identical_share_model_selection:.0f} % | "
                 + ("-" if pd.isna(r.forecast_error_mae_24h) else f"{r.forecast_error_mae_24h:.2f}") + " |")
    (out / "observed_vs_reference.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\nWritten to {out.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
