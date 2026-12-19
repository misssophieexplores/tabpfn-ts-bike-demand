"""
Unit tests of the recent-data builder (data/provenance/recent/build_recent_data.py) and the recent-data
cities (forecasting/cities.py RECENT_CITIES, config_recent.py). No downloads.

Run: pytest forecasting/testing/test_recent_data_unit.py
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "forecasting"))
pytest.importorskip("requests")
_spec = importlib.util.spec_from_file_location("brd", ROOT / "data/provenance/recent/build_recent_data.py")
brd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(brd)


def test_missing_hours_and_daylight_saving():
    grid = pd.date_range(brd.START, brd.END, freq="h")
    counts = pd.Series(10.0, index=grid)
    counts[pd.Timestamp("2024-05-10 03:00")] = 0                       # one quiet hour: real
    outage = pd.date_range("2024-06-01 10:00", periods=5, freq="h")
    counts = counts.drop(outage)                                       # 5 hours without any trip: no data
    counts[pd.Timestamp("2024-06-01 10:00") - pd.Timedelta(hours=24)] = 77
    cnt, observed = brd.fill_missing(counts, "America/New_York")
    assert observed[pd.Timestamp("2024-05-10 03:00")] and cnt[pd.Timestamp("2024-05-10 03:00")] == 0
    assert not observed[outage].any() and cnt[outage[0]] == 77          # filled from 24 h earlier
    assert not observed[pd.Timestamp("2024-03-10 02:00")]               # does not exist on the US clock
    assert observed[pd.Timestamp("2024-11-03 01:00")]                   # repeated hour exists
    assert len(cnt) == 731 * 24 and cnt.notna().all()


def test_weather_to_local_clock():
    t = pd.date_range("2023-12-31 00:00", "2026-01-01 23:00", freq="h")   # UTC
    df = pd.DataFrame({"time": t.strftime("%Y-%m-%dT%H:%M"), "x": np.arange(len(t), dtype=float)})
    out = brd.to_local_clock(df, "Europe/London")
    assert len(out) == 731 * 24 and out["x"].notna().all()
    assert out.loc[pd.Timestamp("2024-01-01 00:00"), "x"] == 24           # winter: local = UTC
    summer = pd.Timestamp("2024-07-01 12:00")
    assert out.loc[summer, "x"] == df.index[df["time"] == "2024-07-01T11:00"][0]   # BST = UTC + 1


def test_seasons_and_tfl_names():
    grid = pd.DatetimeIndex(["2024-03-01", "2024-03-20", "2024-03-21", "2024-06-21", "2024-09-23", "2024-12-21"])
    assert list(brd.season_code("london", grid)) == [0, 0, 0, 1, 2, 3]
    assert list(brd.season_code("washington", grid)) == [3, 3, 0, 1, 2, 3]
    a, b = brd.tfl_extract_period("usage-stats/385JourneyDataExtract01Dec2023-14Dec2023.csv")
    assert (a, b) == (pd.Timestamp("2023-12-01"), pd.Timestamp("2023-12-14"))


def test_recent_cities_registered_but_not_default():
    import cities
    assert set(cities.RECENT_CITIES) == {"seoul_2024_2025", "london_2024_2025", "washington_2024_2025",
                                         "philadelphia_2024_2025"}
    assert cities.CITY_NAMES == ["seoul", "london", "washington"]
    import re
    text = (ROOT / "forecasting/cities.py").read_text()
    assert re.findall(r'^    "([a-z_]+)": dict\(', text, flags=re.M) == ["seoul", "london", "washington"]  # job scripts
    for city in cities.RECENT_CITIES:
        c = cities.get_config(city)
        assert c.dataset_name == city and c.data_filename.endswith("_2024_2025_BikeData.csv")
        assert set(c.weather_degradation_mapping) <= set(c.weather_covariates)


def test_paid_downloads_happen_once(tmp_path, monkeypatch):
    """Visual Crossing: one request per month, ever; a stopped run keeps its months. Open-Meteo: once."""
    monkeypatch.setattr(brd, "RAW", tmp_path)
    monkeypatch.setenv("VISUALCROSSING_KEY", "x")
    calls = []

    class Resp:
        def __init__(self, url, params):
            self.status_code, self.url, self.params = 200, url, params
            self.text = ""

        def raise_for_status(self):
            if self.status_code != 200:
                raise brd.requests.HTTPError(self.status_code)

        def json(self):
            if "visualcrossing" in self.url:
                a = pd.Timestamp(self.url.rsplit("/", 2)[-2])
                b = pd.Timestamp(self.url.rsplit("/", 1)[-1])
                return {"days": [{"datetime": d.strftime("%Y-%m-%d"),
                                  "hours": [{"datetime": f"{h:02d}:00:00", "visibility": 10.0} for h in range(24)]}
                                 for d in pd.date_range(a, b)]}
            t = pd.date_range("2023-12-31", "2026-01-01 23:00", freq="h")
            return {"hourly": {"time": list(t.strftime("%Y-%m-%dT%H:%M")),
                               **{v: [1.0] * len(t) for v in self.params["hourly"].split(",")}}}

    failed = []

    def fake_get(url, params=None, timeout=None, **kw):
        calls.append(url)
        if "visualcrossing" in url and len(calls) == 5 and not failed:   # the 5th month fails once: run stops
            failed.append(url)
            r = Resp(url, params); r.status_code = 500; return r
        return Resp(url, params)

    monkeypatch.setattr(brd.requests, "get", fake_get)
    monkeypatch.setattr(brd.time, "sleep", lambda s: None)
    with pytest.raises(SystemExit):
        brd.visibility("london")
    assert len(calls) == 5                                    # 4 months saved, the 5th failed
    calls.clear()
    vis = brd.visibility("london")
    assert len(calls) == 20 and len(vis) == 731 * 24          # only the 20 missing months
    calls.clear()
    brd.visibility("london")
    assert calls == []                                        # everything saved: no request
    brd.weather("london"); n = len(calls)
    assert n == 2                                             # weather + snow depth
    brd.weather("london")
    assert len(calls) == n                                    # second run: from the saved files


def test_mixed_time_formats_are_all_counted():
    s = pd.Series(["2024-01-25 15:49:59", "2024-01-25 15:10:01.123", "2024-01-25 15:30:00.5", "2024-01-25 16:00:00"])
    c = brd.hourly_counts(s)
    assert c[pd.Timestamp("2024-01-25 15:00")] == 3 and c[pd.Timestamp("2024-01-25 16:00")] == 1
    with pytest.raises(SystemExit):
        brd.hourly_counts(pd.Series(["2024-01-25 15:49:59"] * 10 + ["not a date"] * 5))



def test_indego_trip_files_counted_once(tmp_path):
    """Philadelphia: csv files and csv files inside zips, both time formats, each trip once."""
    import zipfile
    indego_trips, hourly_counts = brd.indego_trips, brd.hourly_counts
    (tmp_path / "indego-trips-2024-q1.csv").write_text(
        "trip_id,duration,start_time,end_time\n1,5,1/1/2024 0:05,1/1/2024 0:10\n2,5,1/1/2024 0:40,1/1/2024 0:50\n")
    with zipfile.ZipFile(tmp_path / "indego-trips-2024-q2.zip", "w") as z:
        z.writestr("indego-trips-2024-q2.csv",
                   "trip_id,duration,start_time,end_time\n2,5,1/1/2024 0:40,1/1/2024 0:50\n3,5,2024-04-01 08:15:00,x\n")
    trips = indego_trips(tmp_path)
    assert sorted(trips.trip_id) == ["1", "2", "3"]
    c = hourly_counts(trips.start_time)
    assert c[pd.Timestamp("2024-01-01 00:00")] == 2 and c[pd.Timestamp("2024-04-01 08:00")] == 1
