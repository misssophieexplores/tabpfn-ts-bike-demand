"""
Model families and scenarios (S1-S6) of the analysis, MASE per task, and the comparisons with bootstrap CIs.
Used by tables.py, ci_checks.py and figures.py.

Scenarios: S1 no covariates; S2 weather only (observed); S3 weather + holiday/season (observed);
S4 S3 with simulated weather-forecast errors x1; S5 x1.5; S6 x2.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from load_results import compare  # noqa: E402
from load_results import TABPFN_PREFIX as TP  # noqa: E402

ALL_SC = ["clean_only", "degraded", "degraded_x150", "degraded_x200"]
# (model name in the results, weather scenario) per model family and scenario
FAM = {
    # TabPFN-3.5 (TABPFN_TS=2.5: TabPFN-2.5; load_results.TABPFN_PREFIX)
    "TabPFN-TS": dict(S1=(TP + "_NoWeather", "clean_only"), S2=(TP + "_WeatherOnly", "clean_only"),
                      S3=(TP, "clean_only"), S4=(TP, "degraded"),
                      S5=(TP, "degraded_x150"), S6=(TP, "degraded_x200")),
    "XGBoost (direct)": dict(S1=("XGBoost_Direct_NoWeather", "clean_only"),
                             S2=("XGBoost_Direct_WeatherOnly", "clean_only"),
                             S3=("XGBoost_Direct", "clean_only"), S4=("XGBoost_Direct", "degraded"),
                             S5=("XGBoost_Direct", "degraded_x150"), S6=("XGBoost_Direct", "degraded_x200")),
    "XGBoost-TS": dict(S1=("XGBoost_TS_CalFix_NoWeather", "clean_only"),
                       S2=("XGBoost_TS_CalFix_WeatherOnly", "clean_only"),
                       S3=("XGBoost_TS_CalFix", "clean_only"), S4=("XGBoost_TS_CalFix", "degraded"),
                       S5=("XGBoost_TS_CalFix", "degraded_x150"), S6=("XGBoost_TS_CalFix", "degraded_x200")),
    "SARIMAX": dict(S1=("SARIMAX_NoWeather", "clean_only"), S2=("SARIMAX_WeatherOnly", "clean_only"),
                    S3=("SARIMAX", "clean_only"), S4=("SARIMAX", "degraded"), S5=("SARIMAX", "degraded_x150"),
                    S6=("SARIMAX", "degraded_x200")),
    "NeuralProphet": dict(S1=("NeuralProphet_NoWeather", "clean_only"),
                          S2=("NeuralProphet_WeatherOnly", "clean_only"), S3=("NeuralProphet", "clean_only"),
                          S4=("NeuralProphet", "degraded"), S5=("NeuralProphet", "degraded_x150"),
                          S6=("NeuralProphet", "degraded_x200")),
    "ARIMA": dict(S1=("ARIMA", "clean_only")),
    # Prophet: the run ID "Prophet" is the univariate model (Prophet_NC); "Prophet_Covariates" = all covariates
    "Prophet": dict(S1=("Prophet", "clean_only"), S2=("Prophet_WeatherOnly", "clean_only"),
                    S3=("Prophet_Covariates", "clean_only"), S4=("Prophet_Covariates", "degraded"),
                    S5=("Prophet_Covariates", "degraded_x150"), S6=("Prophet_Covariates", "degraded_x200")),
    "SNaive": dict(S1=("Seasonal_Naive_Weekly", "clean_only")),
}
CITY = {"seoul_2024_2025": "Seoul", "london_2024_2025": "London", "washington_2024_2025": "Washington"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.3, "pdf.fonttype": 42})


def task_mase(d):
    """MASE per task (city, horizon), model, scenario: mean over the folds of each seed, then over the seeds."""
    t = d.groupby(["rep", "dataset", "horizon", "model", "weather_scenario"]).MASE.mean().reset_index()
    return (t.groupby(["dataset", "horizon", "model", "weather_scenario"])
            .agg(MASE=("MASE", "mean"), reps=("rep", lambda r: ",".join(map(str, sorted(r))))).reset_index())


def ci_rows(ws, W):
    vs, gain = [], []
    for s in ["S1", "S2", "S3", "S4", "S5", "S6"]:
        a = FAM["TabPFN-TS"].get(s)
        for x in ("XGBoost (direct)", "XGBoost-TS"):
            b = FAM[x].get(s)
            if a and b:
                r = compare(ws, W, a[0], b[0], a[1], b[1])
                if r:
                    vs.append(dict(scenario=s, comparator=x, **r))
    for fam, sc in FAM.items():
        if "S1" not in sc:
            continue
        for s in ["S2", "S3", "S4", "S5", "S6"]:
            if s in sc:
                r = compare(ws, W, sc[s][0], sc["S1"][0], sc[s][1], sc["S1"][1])
                if r:
                    gain.append(dict(model=fam, scenario=s, **r))
    return pd.DataFrame(vs), pd.DataFrame(gain)
