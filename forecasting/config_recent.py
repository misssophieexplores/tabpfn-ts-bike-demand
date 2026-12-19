"""
Configuration of the recent-data cities of the revision (January 2024 - December 2025):
seoul_2024_2025, london_2024_2025, washington_2024_2025 (forecasting/cities.py, RECENT_CITIES).

All three data files are written by data/provenance/recent/build_recent_data.py in ONE format, so one
function configures them: timestamp (local clock), cnt (rentals per hour), season (0 spring, 1 summer,
2 autumn, 3 winter), holiday (0/1), the weather columns of Open-Meteo (as London and Washington) and
visibility from Visual Crossing, Functioning Day = No for filled-in hours.

The parameter files of the paper-1 models (ARIMA, SARIMAX, Prophet, NeuralProphet; 24-h tuning) are
the newest tuning files of the city in results/tuning (None until tuned: slurm/tune.sh with
CITIES=...); the XGBoost variants of the revision take their per-horizon files themselves.
"""
from pathlib import Path
from typing import Optional

from config import ForecastConfig

WEATHER_COVARIATES = ["temperature_c", "humidity_percent", "wind_speed_ms", "dew_point_c",
                      "solar_radiation_wm2", "precipitation_mm", "snow_depth_cm", "visibility_km"]
DEGRADATION_MAPPING = {
    "temperature_c": "temperature",
    "humidity_percent": "humidity",
    "wind_speed_ms": "wind_speed",
    "solar_radiation_wm2": "solar_radiation",
    "precipitation_mm": "precipitation",   # rain + snowfall / 0.7 (mm), Open-Meteo
    "snow_depth_cm": "snow_depth",         # snow depth on the ground (cm), Open-Meteo
    "visibility_km": "visibility",         # Visual Crossing
}
# (data file, timezone, weather-error calibration). London and Washington: the calibration of the original
# city (same station, same weather source, forecasts of 2024-26). Seoul: its own calibration against ERA5,
# because its weather columns come from Open-Meteo (forecasting/weather/nwp/).
CITY_SETTINGS = {
    "seoul_2024_2025": ("Seoul_2024_2025_BikeData.csv", "Asia/Seoul", "weather/nwp/calibration/seoul_2024_2025.npz"),
    "london_2024_2025": ("London_2024_2025_BikeData.csv", "Europe/London", "weather/nwp/calibration/london.npz"),
    "washington_2024_2025": ("Washington_2024_2025_BikeData.csv", "America/New_York",
                             "weather/nwp/calibration/washington.npz"),
    # not part of the paper
    "philadelphia_2024_2025": ("Philadelphia_2024_2025_BikeData.csv", "America/New_York",
                               "weather/nwp/calibration/philadelphia_2024_2025.npz"),
}


def newest_tuning_file(pattern: str) -> Optional[str]:
    """Newest results/tuning/<pattern> (file names end in a timestamp), or None if there is none."""
    found = sorted(Path("results/tuning").glob(pattern))
    return str(found[-1]) if found else None


def get_recent_config(city: str) -> ForecastConfig:
    data_file, tz, calibration = CITY_SETTINGS[city]
    config = ForecastConfig()
    config.data_filename = data_file
    config.dataset_name = city
    config.date_col = "timestamp"
    config.target_col = "cnt"
    config.functioning_day_col = "Functioning Day"
    config.holiday_col = "holiday"
    config.season_col = "season"
    config.season_mapping = {0: 0, 1: 1, 2: 2, 3: 3}
    config.weather_covariates = list(WEATHER_COVARIATES)
    config.weather_degradation_mapping = dict(DEGRADATION_MAPPING)
    config.timezone = tz
    config.nwp_calibration_file = calibration
    # the 2024-2025 data lie inside the period of the calibration runs: replay only runs known at the issue time
    config.nwp_past_runs_only = True
    # tuning files of the same history length (720 h, or TRAIN_HOURS, e.g. 2184 h in the this study)
    hh = config.history_hours
    config.arima_params_file = newest_tuning_file(f"arima_best_params_{city}_{hh}_2*.json")
    config.sarimax_params_file = newest_tuning_file(f"sarimax_best_params_{city}_clean_only_{hh}_2*.json")
    config.prophet_params_file = newest_tuning_file(f"prophet_best_params_{city}_{hh}_2*.json")
    config.neuralprophet_params_file = newest_tuning_file(f"neuralprophet_best_params_{city}_clean_only_{hh}_2*.json")
    config.neuralprophet_noweather_params_file = newest_tuning_file(
        f"neuralprophet_best_params_{city}_no_weather_{hh}_2*.json")
    return config
