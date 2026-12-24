"""Config for the unit tests with synthetic hourly data: the columns and weather-error calibration of Seoul,
holiday and season already in the covariates (as after load_and_prepare_data)."""
import cities


def get_config():
    config = cities.get_config("seoul_2024_2025")
    config.weather_covariates = [*config.weather_covariates, config.holiday_col, config.season_col]
    return config
