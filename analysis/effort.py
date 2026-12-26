"""Computational effort of the models: forecasting and tuning times.

Inputs (in results/paper/; the tuning files in results/tuning/):
  timing/timing_cpu.csv, timing/timing_gpu.csv, timing/timing_cpu_add.csv (if present)
                                                         runtimes (forecasting/timing_benchmark.py)
  ../tuning/*.json                                       the tuning files used by the evaluation (newest per
                                                         model, city, covariate set and horizon)
  tuning_starts.csv                                  start time of every tuning search, from the logs

Forecasting time: median runtime (fit + forecast) per model and horizon over the 30 timed windows
(10 per city). Tuning time: per city, the sum over the four horizons of (end - start) of each search;
end = time stamp in the name of the tuning file (written when the search ends), start = start line of the
search in its log. A model gets a tuning time only if every search of every city ran on the server and has a
start line; otherwise n/a (tuned partly on another computer).

    python analysis/effort.py                 # table rows -> results/paper/effort.*
"""
import re
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DIR = ROOT / "results" / "paper"
TUNING = DIR.parent / "tuning"
CITIES = ("seoul", "london", "washington")
HORIZONS = (6, 24, 48, 168)

# table row -> (timing run ID, tuning: file prefix, scenario part of the file name, log key, log scenario)
ROWS = {
    "SNaive": ("Seasonal_Naive_Weekly", None),
    "ARIMA": ("ARIMA", ("arima", "", "arima", "-")),
    "SARIMAX": ("SARIMAX", ("sarimax", "_clean_only", "sarimax", "-")),
    "SARIMAX\\_NC": ("SARIMAX_NoWeather", ("sarimax", "_no_weather", "sarimax_noweather", "-")),
    "Prophet": ("Prophet_Covariates", ("prophet", "_clean_only", "prophet_covariates", "-")),
    "Prophet\\_NC": ("Prophet", ("prophet", "", "prophet", "-")),
    "Neural\\-Prophet": ("NeuralProphet", ("neuralprophet", "_clean_only", "neuralprophet", "-")),
    "Neural\\-Prophet\\_NC": ("NeuralProphet_NoWeather", ("neuralprophet", "_no_weather", "neuralprophet_noweather", "-")),
    "XGBoost": ("XGBoost_Direct", ("xgboost_direct", "_clean_only", "xgboost_direct", "clean_only")),
    "XGBoost\\_NC": ("XGBoost_Direct_NoWeather", ("xgboost_direct", "_no_weather", "xgboost_direct", "no_weather")),
    "XGBoost-TS": ("XGBoost_TS_CalFix", ("xgboost_ts_calfix", "_clean_only", "xgboost_ts_calfix", "clean_only")),
    "XGBoost-TS\\_NC": ("XGBoost_TS_CalFix_NoWeather",
                        ("xgboost_ts_calfix", "_no_weather", "xgboost_ts_calfix", "no_weather")),
    "Tab\\-PFN-TS (CPU)": ("TabPFN35T_CalFix", None),
    "Tab\\-PFN-TS\\_NC (CPU)": ("TabPFN35T_CalFix_NoWeather", None),
    "Tab\\-PFN-TS (GPU)": ("TabPFN35T_CalFix", None),
    "Tab\\-PFN-TS\\_NC (GPU)": ("TabPFN35T_CalFix_NoWeather", None),
}

T = lambda s: datetime.strptime(s, "%Y-%m-%d %H:%M:%S")  # noqa: E731


def tuning_time(starts, spec):
    """per city: total hours over the four horizons; None if a search lacks a start or did not run on the server"""
    pre, sc, key, ssc = spec
    out, cpus = {}, set()
    for city in CITIES:
        tot = 0.0
        for h in HORIZONS:
            tag = f"_h{h}_" if (h != 24 or pre.startswith("xgboost")) else "_"
            files = sorted(TUNING.glob(f"{pre}_best_params_{city}_2024_2025{sc}_2184{tag}2*.json"))
            if not files:
                return None, None
            end = datetime.strptime(re.search(r"_(\d{8}_\d{6})\.json$", files[-1].name).group(1), "%Y%m%d_%H%M%S")
            s = starts[(starts.key == key) & (starts.scenario == ssc) & (starts.city == city) & (starts.horizon == h)]
            s = s[s.start.map(T) <= end]
            if s.empty:
                return None, None
            last = s.loc[s.start.map(T).idxmax()]
            if last.machine != "server":
                return None, None
            tot += (end - T(last.start)).total_seconds() / 3600
            cpus.add(int(last.cpus))
        out[city] = tot
    return out, cpus


def fmt(v):
    return r"\(<\)0.01" if v < 0.01 else f"{v:.2f}" if v < 10 else f"{v:.1f}" if v < 100 else f"{v:.0f}"


def table():
    tim = []
    for f, dev in (("timing_cpu.csv", "CPU"), ("timing_cpu_add.csv", "CPU"), ("timing_gpu.csv", "GPU")):
        p = DIR / "timing" / f
        if p.exists():
            tim.append(pd.read_csv(p).assign(dev=dev))
    tim = pd.concat(tim)
    med = tim.groupby(["model", "dev", "horizon"]).runtime_s.median()
    starts = pd.read_csv(DIR / "tuning_starts.csv")
    rows, tex = [], []
    for name, (run_id, spec) in ROWS.items():
        dev = "GPU" if "(GPU)" in name else "CPU"
        f = [med.get((run_id, dev, h)) for h in HORIZONS]
        tt, cpus = (None, None) if spec is None else tuning_time(starts, spec)
        tune = "--" if spec is None else "n/a" if tt is None else (
            f"{min(tt.values()):.1f}" + ("" if round(min(tt.values()), 1) == round(max(tt.values()), 1)
                                         else f"--{max(tt.values()):.1f}"))
        rows.append(dict(model=name.replace("\\-", "").replace("\\", ""), tuning_h=tune, tuning_cpus=",".join(map(str, sorted(cpus or []))),
                         **{f"forecast_s_{h}h": v for h, v in zip(HORIZONS, f)},
                         **({f"tuning_h_{c}": round(v, 2) for c, v in tt.items()} if tt else {})))
        cells = [r"\textbf{?}" if v is None or pd.isna(v) else fmt(v) for v in f]
        tex.append(f"{name} & {tune} & " + " & ".join(cells) + r" \\")
    pd.DataFrame(rows).to_csv(DIR / "effort.csv", index=False)
    (DIR / "effort_rows.tex").write_text("\n".join(tex) + "\n")
    print("\n".join(tex))
    print(f"Written {DIR / 'effort.csv'} and effort_rows.tex")


if __name__ == "__main__":
    table()
