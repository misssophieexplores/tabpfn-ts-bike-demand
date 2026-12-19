"""
The cities of the study: the ONE place where a city is registered.

Every script that loops over or accepts cities (main.py, run_experiments.py, run_weather_baseline.py, the tuning
scripts, testing/preflight.py, weather/nwp/*, the SLURM job scripts) reads them from here. A new city = one entry
below + its config file config_<city>.py.

Per city:
  config            module with get_config() (forecasting/config_<city>.py)
  label             name in tables and figures
  station           weather station for the forecast-error calibration (weather/nwp/): coordinates (forecasts are
                    taken at the nearest model grid point), NOAA ISD station id, description
  data_start/end    period of the bike data (reanalysis for the data years, weather/nwp/fetch_nwp_data.py)
  nwp_reference     reference ("truth") of the error calibration (weather/nwp/build_nwp_calibration.py):
                    tqw = temperature, humidity, wind; precip = precipitation. 'isd' = the station,
                    'era5s' = ERA5 (Open-Meteo era5_seamless); use the source the city's weather columns come from
  visibility_cap_km cap of the city's visibility column in km (None = no cap)

Shell scripts: `python forecasting/cities.py` prints the names, separated by spaces.
"""
import importlib

CITIES = {
    "seoul": dict(
        config="config_seoul", label="Seoul",
        station=dict(lat=37.5714, lon=126.9658, isd="47108099999", name="Seoul (KMA ASOS 108 / WMO 47108)"),
        data_start="2017-12-01", data_end="2018-11-30",
        nwp_reference=dict(tqw="isd", precip="isd"), visibility_cap_km=20.0),
    "london": dict(
        config="config_london", label="London",
        station=dict(lat=51.4790, lon=-0.4490, isd="03772099999", name="London Heathrow (WMO 03772)"),
        data_start="2015-01-04", data_end="2017-01-03",
        nwp_reference=dict(tqw="era5s", precip="era5s"), visibility_cap_km=None),
    "washington": dict(
        config="config_washington", label="Washington",
        station=dict(lat=38.8483, lon=-77.0342, isd="72405013743",
                     name="Washington Reagan National (WMO 72405 / WBAN 13743)"),
        data_start="2011-01-01", data_end="2012-12-31",
        nwp_reference=dict(tqw="era5s", precip="era5s"), visibility_cap_km=16.0),
}
CITY_NAMES = list(CITIES)

# The cities of the paper, with the data of January 2024 - December 2025, built by
# data/provenance/recent/build_recent_data.py. Not part of CITIES / CITY_NAMES (the older 2011-2018 data). Choose them with
# CITIES="seoul_2024_2025 london_2024_2025 washington_2024_2025" (job scripts) or --city / --cities.
# Written one by one (not inside the dict above), so the job scripts' list of default cities, read with
# grep from the dict above, does not contain them.
RECENT_CITIES = {}
RECENT_CITIES["seoul_2024_2025"] = dict(
    config="config_seoul_2024_2025", label="Seoul 2024-25",
    station=CITIES["seoul"]["station"], data_start="2024-01-01", data_end="2025-12-31",
    # weather columns from Open-Meteo (as London and Washington), so the error calibration uses ERA5
    nwp_reference=dict(tqw="era5s", precip="era5s"), visibility_cap_km=None)
RECENT_CITIES["london_2024_2025"] = dict(
    config="config_london_2024_2025", label="London 2024-25",
    station=CITIES["london"]["station"], data_start="2024-01-01", data_end="2025-12-31",
    nwp_reference=dict(tqw="era5s", precip="era5s"), visibility_cap_km=None)
RECENT_CITIES["washington_2024_2025"] = dict(
    config="config_washington_2024_2025", label="Washington 2024-25",
    station=CITIES["washington"]["station"], data_start="2024-01-01", data_end="2025-12-31",
    nwp_reference=dict(tqw="era5s", precip="era5s"), visibility_cap_km=16.0)
# Philadelphia (Indego), a small system (about 150 rentals per hour in 2025), prepared so that it can be added if
# needed (not used in the paper). Weather station:
# Philadelphia International Airport (KPHL, NOAA ISD 72408013739). Visibility cap: Visual Crossing caps US
# stations at 16 km as for Washington; check the build report (share of hours at the maximum) before calibrating.
RECENT_CITIES["philadelphia_2024_2025"] = dict(
    config="config_philadelphia_2024_2025", label="Philadelphia 2024-25",
    station=dict(lat=39.8733, lon=-75.2268, isd="72408013739", name="Philadelphia International (WMO 72408 / WBAN 13739)"),
    data_start="2024-01-01", data_end="2025-12-31",
    nwp_reference=dict(tqw="era5s", precip="era5s"), visibility_cap_km=16.0)
ALL_CITIES = {**CITIES, **RECENT_CITIES}
ALL_CITY_NAMES = list(ALL_CITIES)


def get_config(city: str):
    """The ForecastConfig of a city (config_<city>.get_config()), original or recent data."""
    if city not in ALL_CITIES:
        raise ValueError(f"unknown city {city!r}; registered in forecasting/cities.py: {ALL_CITY_NAMES}")
    return importlib.import_module(ALL_CITIES[city]["config"]).get_config()


def get_config_function(city: str):
    """config_<city>.get_config itself (not called)."""
    return importlib.import_module(ALL_CITIES[city]["config"]).get_config


if __name__ == "__main__":
    print(" ".join(CITY_NAMES))
