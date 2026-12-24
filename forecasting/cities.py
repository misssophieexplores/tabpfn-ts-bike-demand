"""
The cities of the study: the ONE place where a city is registered.

Every script that loops over or accepts cities (main.py, the tuning scripts, weather/nwp/*) reads them from here.
A new city = one entry below + its settings in config_recent.py.

Per city:
  config            module with get_config() (forecasting/config_<city>.py)
  label             name in tables and figures
  station           weather station for the forecast-error calibration (weather/nwp/): coordinates (forecasts are
                    taken at the nearest model grid point), NOAA ISD station id, description
  data_start/end    period of the bike data
  nwp_reference     reference ("truth") of the error calibration (weather/nwp/build_nwp_calibration.py):
                    tqw = temperature, humidity, wind; precip = precipitation. 'era5s' = ERA5 (Open-Meteo
                    era5_seamless), the source of the weather columns
  visibility_cap_km cap of the city's visibility column in km (None = no cap)

Shell scripts: `python forecasting/cities.py` prints the names, separated by spaces.
"""
import importlib

_PERIOD = dict(data_start="2024-01-01", data_end="2025-12-31", nwp_reference=dict(tqw="era5s", precip="era5s"))
CITIES = {
    "seoul_2024_2025": dict(
        config="config_seoul_2024_2025", label="Seoul", visibility_cap_km=None, **_PERIOD,
        station=dict(lat=37.5714, lon=126.9658, isd="47108099999", name="Seoul (KMA ASOS 108 / WMO 47108)")),
    "london_2024_2025": dict(
        config="config_london_2024_2025", label="London", visibility_cap_km=None, **_PERIOD,
        station=dict(lat=51.4790, lon=-0.4490, isd="03772099999", name="London Heathrow (WMO 03772)")),
    "washington_2024_2025": dict(
        config="config_washington_2024_2025", label="Washington", visibility_cap_km=16.0, **_PERIOD,
        station=dict(lat=38.8483, lon=-77.0342, isd="72405013743",
                     name="Washington Reagan National (WMO 72405 / WBAN 13743)")),
}
CITY_NAMES = list(CITIES)


def get_config(city: str):
    """The ForecastConfig of a city (config_<city>.get_config())."""
    if city not in CITIES:
        raise ValueError(f"unknown city {city!r}; registered in forecasting/cities.py: {CITY_NAMES}")
    return importlib.import_module(CITIES[city]["config"]).get_config()


if __name__ == "__main__":
    print(" ".join(CITY_NAMES))
