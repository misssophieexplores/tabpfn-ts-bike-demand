"""
Bike data of the paper, January 2024 - December 2025. One city per call; run from the repository root:

    python data/provenance/recent/build_recent_data.py --city washington
    python data/provenance/recent/build_recent_data.py --city london
    python data/provenance/recent/build_recent_data.py --city seoul

Writes data/<City>_2024_2025_BikeData.csv (forecasting/config_recent.py reads it), hourly, one row per hour
of the local clock from 2024-01-01 00:00 to 2025-12-31 23:00, and a short report next to it
(data/provenance/recent/<city>_report.txt). Downloads go to data/provenance/recent/raw/<city>/ (outside git)
and are reused when the script runs again.

Steps, the same as for the original data where the original data had them:
1. Rentals per hour: every trip counted in the hour of its start (local clock).
   - Washington: Capital Bikeshare monthly trip files (s3.amazonaws.com/capitalbikeshare-data), 24 files.
   - London: TfL Santander Cycles journey extracts (cycling.data.tfl.gov.uk), every extract that overlaps the
     period; journeys counted once (journey number).
   - Seoul: the yearly rental-history files of data.seoul.go.kr (dataset OA-15182, "서울특별시 공공자전거
     대여이력 정보"). The portal has no direct download link: download the 2024 and 2025 zip files by hand
     into data/provenance/recent/raw/seoul/ first. The script reads every CSV inside them (column 대여일시).
   - (--city philadelphia: Indego trip files; not part of the paper.)
2. Missing hours: hours without data (no trip in 3 or more consecutive hours, i.e. an outage or a missing
   file; and the hour that does not exist on the clock when daylight saving starts) are filled in from the
   same hour 24 hours earlier or, if that is filled in too, 7 days earlier, and get Functioning Day = No
   (scored nowhere, kept for training), as in the paper.
   Known issue (London, Washington): the hour that occurs twice when daylight saving ends is ONE record with
   the trips of both clock hours (about twice the normal count) and Functioning Day = Yes. The data files of
   the revision runs were built this way; the analysis does not score this hour in 2025
   (analysis/load_results.py, OUTAGES).
3. Weather: Open-Meteo Historical Weather API, as for the original London and Washington data: temperature,
   humidity, dew point, rain, snowfall, wind speed (m/s), solar radiation; precipitation_mm = rain +
   snowfall / 0.7; snow depth (cm) at the weather station of the city (forecasting/cities.py), as before.
   Downloaded in UTC and converted to the local clock (repeated autumn hour: first kept; missing spring
   hour: interpolated). Seoul: Open-Meteo at station 108 (the original Seoul data had the KMA station).
   Downloaded once: saved in raw/<city>/ and read from there in every later run.
4. Visibility (km): Visual Crossing, as for the original London and Washington data; needs your key in
   VISUALCROSSING_KEY (environment or .env). Not redistributable: the CSV stays out of public copies.
   Every month is saved as soon as it arrives (raw/<city>/visibility_visualcrossing/<month>.csv) and never
   requested again; a run that stops continues with the first month not yet saved.
5. Holiday (0/1): public holidays of the `holidays` package (US federal / England / South Korea), every hour
   of the day. Season (0 spring, 1 summer, 2 autumn, 3 winter): Seoul and London meteorological (1 March,
   1 June, 1 September, 1 December), Washington astronomical (21 March, 21 June, 23 September,
   21 December), as in the original files.
"""
import argparse
import io
import os
import re
import sys
import time
import zipfile
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import requests

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "forecasting"))
from cities import ALL_CITIES, CITIES  # noqa: E402  (the station coordinates of the cities)

START, END = pd.Timestamp("2024-01-01 00:00"), pd.Timestamp("2025-12-31 23:00")
RAW = REPO / "data" / "provenance" / "recent" / "raw"
OUT_NAME = {"seoul": "Seoul_2024_2025_BikeData.csv", "london": "London_2024_2025_BikeData.csv",
            "washington": "Washington_2024_2025_BikeData.csv", "philadelphia": "Philadelphia_2024_2025_BikeData.csv"}
TIMEZONE = {"seoul": "Asia/Seoul", "london": "Europe/London", "washington": "America/New_York",
            "philadelphia": "America/New_York"}
# Open-Meteo coordinates (the same as for the older 2011-2018 data); Seoul: station 108
# Philadelphia: City Hall (not part of the paper)
WEATHER_POINT = {"seoul": (37.5714, 126.9658), "london": (51.5074, -0.1278), "washington": (38.9073, -77.0369),
                 "philadelphia": (39.9526, -75.1652)}
VC_LOCATION = {"seoul": "Seoul,KR", "london": "London,UK", "washington": "Washington,DC",
               "philadelphia": "Philadelphia,PA"}
HOLIDAYS = {"seoul": ("KR", None), "london": ("GB", "ENG"), "washington": ("US", None), "philadelphia": ("US", None)}
MISSING_RUN_H = 3          # this many or more consecutive hours without a trip = no data


def log(msg):
    print(msg, flush=True)


def download(url: str, path: Path) -> Path:
    """Download once (kept in raw/; an interrupted download is started again); retries on network errors."""
    if path.exists() and path.stat().st_size > 0:
        return path
    log(f"  downloading {path.name} ...")
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(4):
        try:
            with requests.get(url, stream=True, timeout=600) as r:
                r.raise_for_status()
                tmp = path.with_suffix(path.suffix + ".part")
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
                tmp.rename(path)
                return path
        except requests.RequestException as e:
            log(f"  download failed ({e}); retry {attempt + 1}/3")
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"could not download {url}")


def hourly_counts(starts: pd.Series) -> pd.Series:
    """Trips per hour of their start (local clock), for the period. format="mixed": the trip files mix
    '2024-05-01 08:00:00' and '2024-05-01 08:00:00.123' (a single inferred format drops the other one).
    Stops if more than 1 % of the start times cannot be read."""
    starts = starts.dropna()
    t = pd.to_datetime(starts, format="mixed", errors="coerce")
    bad = int(t.isna().sum())
    if bad > 0.01 * max(len(t), 1):
        raise SystemExit(f"{bad:,} of {len(t):,} trip start times cannot be read, e.g. "
                         f"{starts[t.isna()].iloc[:3].tolist()}")
    t = t.dropna()
    t = t[(t >= START) & (t < END + pd.Timedelta(hours=1))]
    return t.dt.floor("h").value_counts().sort_index()


# ----------------------------------------------------------------------------- 1. trips per hour
def counts_washington() -> pd.Series:
    parts = []
    for month in pd.period_range("2024-01", "2025-12", freq="M"):
        name = f"{month.strftime('%Y%m')}-capitalbikeshare-tripdata.zip"
        path = download(f"https://s3.amazonaws.com/capitalbikeshare-data/{name}", RAW / "washington" / name)
        with zipfile.ZipFile(path) as z:
            for member in z.namelist():
                if member.endswith(".csv") and not member.startswith("__MACOSX"):
                    with z.open(member) as f:
                        df = pd.read_csv(f, usecols=["ride_id", "started_at"])
                    parts.append(df)
        log(f"  {name}: {sum(len(p) for p in parts):,} trips so far")
    trips = pd.concat(parts).drop_duplicates("ride_id")
    return hourly_counts(trips["started_at"])


def tfl_extract_period(name: str):
    """(first day, last day) of a TfL journey extract from its file name, e.g.
    385JourneyDataExtract01Dec2023-14Dec2023.csv; None if the name has no dates."""
    m = re.search(r"(\d{2}[A-Za-z]{3}\d{4})-(\d{2}[A-Za-z]{3}\d{4})", name)
    if not m:
        return None
    return tuple(pd.to_datetime(x, format="%d%b%Y") for x in m.groups())


def counts_london() -> pd.Series:
    base = "https://s3-eu-west-1.amazonaws.com/cycling.data.tfl.gov.uk/"
    keys, token = [], None
    while True:
        params = {"list-type": "2", "prefix": "usage-stats/", **({"continuation-token": token} if token else {})}
        xml = requests.get(base, params=params, timeout=120).text
        keys += re.findall(r"<Key>([^<]+)</Key>", xml)
        m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", xml)
        if not m:
            break
        token = m.group(1)
    wanted = []
    for k in keys:
        if "JourneyDataExtract" in k and k.endswith(".csv"):
            p = tfl_extract_period(k)
            if p and p[1] >= START.normalize() - pd.Timedelta(days=1) and p[0] <= END.normalize() + pd.Timedelta(days=1):
                wanted.append(k)
    log(f"  {len(wanted)} journey extracts overlap the period")
    parts = []
    for i, k in enumerate(sorted(wanted, key=lambda k: tfl_extract_period(k)[0]), 1):
        had = (RAW / "london" / Path(k).name).exists()
        path = download(base + requests.utils.quote(k), RAW / "london" / Path(k).name)
        log(f"  [{i}/{len(wanted)}] {Path(k).name}: {'from disk' if had else 'downloaded'}")
        df = pd.read_csv(path, dtype=str)
        id_col = next(c for c in df.columns if c.strip().lower() in ("number", "rental id"))
        start_col = next(c for c in df.columns if c.strip().lower() == "start date")
        # newer extracts: 2024-01-01 00:03; older ones: 01/12/2023 00:03 (day first)
        iso = df[start_col].str.match(r"^\d{4}-").fillna(False)
        t = pd.Series(pd.NaT, index=df.index)
        t[iso] = pd.to_datetime(df.loc[iso, start_col], format="mixed", errors="coerce")
        t[~iso] = pd.to_datetime(df.loc[~iso, start_col], format="mixed", dayfirst=True, errors="coerce")
        parts.append(pd.DataFrame({"id": df[id_col].str.strip(), "start": t}))
    trips = pd.concat(parts).dropna().drop_duplicates("id")
    log(f"  {len(trips):,} journeys")
    return hourly_counts(trips["start"])


def counts_seoul() -> pd.Series:
    folder = RAW / "seoul"
    zips = sorted(folder.glob("*.zip"))
    if not zips:
        raise SystemExit(f"Seoul: no zip files in {folder}. Download the 2024 and 2025 files of dataset OA-15182 "
                         "from https://data.seoul.go.kr/dataList/OA-15182/F/1/datasetView.do into that folder.")
    counts = []
    for zpath in zips:
        with zipfile.ZipFile(zpath) as z:
            for member in z.namelist():
                if not member.lower().endswith(".csv"):
                    continue
                raw = z.read(member)
                for enc in ("utf-8-sig", "cp949"):
                    try:
                        head = pd.read_csv(io.BytesIO(raw), nrows=0, encoding=enc)
                        break
                    except UnicodeDecodeError:
                        continue
                col = next((c for c in head.columns if "대여일시" in c.replace(" ", "")), None)
                if col is None:
                    raise SystemExit(f"Seoul: {zpath.name}/{member} has no column 대여일시; columns: {list(head.columns)}")
                for chunk in pd.read_csv(io.BytesIO(raw), usecols=[col], encoding=enc, chunksize=2_000_000, dtype=str):
                    counts.append(hourly_counts(chunk[col].str.strip()))
                log(f"  {zpath.name}/{member}: read")
    return pd.concat(counts).groupby(level=0).sum().sort_index()


def indego_trips(folder: Path) -> pd.DataFrame:
    """trip_id and start_time of every Indego trip file in `folder` (csv files and csv files inside zips)."""
    parts = []

    def read(f):
        d = pd.read_csv(f, usecols=lambda c: c.strip().lower() in ("trip_id", "start_time"), dtype=str)
        d.columns = [c.strip().lower() for c in d.columns]
        parts.append(d)

    for path in sorted(folder.iterdir()):
        if path.suffix.lower() == ".csv":
            read(path)
        elif path.suffix.lower() == ".zip":
            with zipfile.ZipFile(path) as z:
                for m in z.namelist():
                    if m.lower().endswith(".csv") and not m.startswith("__MACOSX"):
                        with z.open(m) as f:
                            read(f)
    if not parts:
        raise SystemExit(f"Philadelphia: no trip files in {folder}. Download the quarterly files 2024 Q1 - 2025 Q4 "
                         "from https://www.rideindego.com/about/data/ into that folder.")
    return pd.concat(parts, ignore_index=True).dropna().drop_duplicates("trip_id")


def counts_philadelphia() -> pd.Series:
    trips = indego_trips(RAW / "philadelphia")
    log(f"  {len(trips):,} trips")
    return hourly_counts(trips["start_time"])


# ----------------------------------------------------------------------------- 2. missing hours
def fill_missing(counts: pd.Series, tz: str):
    """(cnt, observed) on the hourly local-clock grid of the period. Not observed: runs of MISSING_RUN_H or
    more hours without a trip, and the hour that does not exist when daylight saving starts. Filled in from
    24 h earlier, else 7 days earlier; if neither is observed, 48 h, then 14 days earlier (in the 2024-2025
    data every filled-in hour comes from 24 h earlier)."""
    grid = pd.date_range(START, END, freq="h")
    cnt = counts.reindex(grid, fill_value=0).astype(float)
    zero = cnt.eq(0)
    run_id = (zero != zero.shift()).cumsum()
    run_len = zero.groupby(run_id).transform("size")
    missing = zero & (run_len >= MISSING_RUN_H)
    nonexistent = pd.Series(grid, index=grid).dt.tz_localize(tz, nonexistent="NaT", ambiguous=True).isna()
    missing |= nonexistent.to_numpy()
    observed = ~missing
    filled = cnt.where(observed)
    for t in grid[missing.to_numpy()]:
        for lag in (24, 168, 48, 336):
            src = t - pd.Timedelta(hours=lag)
            if src in filled.index and pd.notna(filled[src]):
                filled[t] = filled[src]
                break
    if filled.isna().any():
        raise RuntimeError(f"{int(filled.isna().sum())} hours could not be filled in")
    return filled, observed


# ----------------------------------------------------------------------------- 3. weather
def to_local_clock(df: pd.DataFrame, tz: str) -> pd.DataFrame:
    """UTC hourly values -> the local-clock grid of the period (repeated hour: first; missing hour: interpolated)."""
    df = df.copy()
    t = pd.to_datetime(df.pop("time")).dt.tz_localize("UTC").dt.tz_convert(tz).dt.tz_localize(None)
    df.index = t
    df = df[~df.index.duplicated(keep="first")]
    grid = pd.date_range(START, END, freq="h")
    return df.reindex(df.index.union(grid)).interpolate("time", limit_area="inside").reindex(grid)


def open_meteo(city, name, lat, lon, variables, tz) -> pd.DataFrame:
    """Open-Meteo hourly values (UTC), downloaded ONCE: saved to raw/<city>/open_meteo_<name>.csv and read
    from there in every later run."""
    cache = RAW / city / f"open_meteo_{name}.csv"
    if cache.exists():
        log(f"  Open-Meteo {name}: from {cache} (no download)")
        raw = pd.read_csv(cache)
    else:
        params = {"latitude": lat, "longitude": lon, "start_date": "2023-12-31", "end_date": "2026-01-01",
                  "hourly": ",".join(variables), "timezone": "GMT", "wind_speed_unit": "ms"}
        r = requests.get("https://archive-api.open-meteo.com/v1/archive", params=params, timeout=300)
        r.raise_for_status()
        raw = pd.DataFrame(r.json()["hourly"])
        cache.parent.mkdir(parents=True, exist_ok=True)
        raw.to_csv(cache, index=False)
        log(f"  Open-Meteo {name}: downloaded, saved to {cache}")
    return to_local_clock(raw, tz)


def weather(city: str) -> pd.DataFrame:
    tz = TIMEZONE[city]
    lat, lon = WEATHER_POINT[city]
    w = open_meteo(city, "weather", lat, lon, ["temperature_2m", "relative_humidity_2m", "dew_point_2m", "rain",
                                               "snowfall", "wind_speed_10m", "shortwave_radiation"], tz)
    st = (CITIES.get(city) or ALL_CITIES[f"{city}_2024_2025"])["station"]
    snow = open_meteo(city, "snow_depth", st["lat"], st["lon"], ["snow_depth"], tz)
    out = pd.DataFrame({
        "temperature_c": w["temperature_2m"], "humidity_percent": w["relative_humidity_2m"],
        "dew_point_c": w["dew_point_2m"], "rainfall_mm": w["rain"], "snowfall_cm": w["snowfall"],
        "precipitation_mm": w["rain"] + w["snowfall"] / 0.7,
        "snow_depth_cm": (snow["snow_depth"] * 100).round(0),
        "wind_speed_ms": w["wind_speed_10m"], "solar_radiation_wm2": w["shortwave_radiation"],
    })
    out["solar_radiation_mjm2"] = out["solar_radiation_wm2"] * 0.0036
    return out


# ----------------------------------------------------------------------------- 4. visibility
def visibility(city: str) -> pd.Series:
    try:
        from dotenv import load_dotenv
        load_dotenv(REPO / ".env")
    except ImportError:
        pass
    folder = RAW / city / "visibility_visualcrossing"
    folder.mkdir(parents=True, exist_ok=True)
    months = list(pd.period_range("2024-01", "2025-12", freq="M"))
    todo = [m for m in months if not (folder / f"{m}.csv").exists()]
    log(f"  visibility: {len(months) - len(todo)} of {len(months)} months already saved in {folder}, "
        f"{len(todo)} to download")
    key = os.environ.get("VISUALCROSSING_KEY")
    if todo and not key:
        raise SystemExit("VISUALCROSSING_KEY is not set (environment or .env): it is needed for visibility_km.")
    for month in todo:
        # each month is saved as soon as it arrives: a run that stops never pays for a month twice
        a, b = month.start_time.date(), month.end_time.date()
        url = (f"https://weather.visualcrossing.com/VisualCrossingWebServices/rest/services/timeline/"
               f"{VC_LOCATION[city]}/{a}/{b}")
        r = requests.get(url, params={"key": key, "unitGroup": "metric", "include": "hours",
                                      "elements": "datetime,visibility"}, timeout=300)
        if r.status_code != 200:
            raise SystemExit(f"Visual Crossing {month}: HTTP {r.status_code}: {r.text[:200]} "
                             f"(months saved so far are kept; the next run continues with {month})")
        rows = [(f"{day['datetime']} {hour['datetime']}", hour.get("visibility"))
                for day in r.json().get("days", []) for hour in day.get("hours", [])]
        tmp = folder / f"{month}.csv.part"
        pd.DataFrame(rows, columns=["timestamp", "visibility_km"]).to_csv(tmp, index=False)
        tmp.rename(folder / f"{month}.csv")
        log(f"  visibility {month}: {len(rows)} hours, saved")
        time.sleep(0.3)
    vis = pd.concat(pd.read_csv(folder / f"{m}.csv", parse_dates=["timestamp"]) for m in months)
    vis = vis.set_index("timestamp")["visibility_km"]
    vis = vis[~vis.index.duplicated(keep="first")].astype(float)
    grid = pd.date_range(START, END, freq="h")
    return vis.reindex(vis.index.union(grid)).interpolate("time", limit_area="inside").reindex(grid).ffill().bfill()


# ----------------------------------------------------------------------------- 5. holiday, season
def holiday_flag(city: str, grid: pd.DatetimeIndex) -> np.ndarray:
    import holidays
    country, subdiv = HOLIDAYS[city]
    days = holidays.country_holidays(country, subdiv=subdiv, years=[2024, 2025])
    return np.array([d in days for d in grid.date], dtype=int)


def season_code(city: str, grid: pd.DatetimeIndex) -> np.ndarray:
    """0 spring, 1 summer, 2 autumn, 3 winter."""
    if city in ("washington", "philadelphia"):                 # astronomical, as the original Washington file
        md = grid.month * 100 + grid.day
        return np.select([(md >= 321) & (md < 621), (md >= 621) & (md < 923), (md >= 923) & (md < 1221)],
                         [0, 1, 2], default=3)
    return np.select([grid.month.isin([3, 4, 5]), grid.month.isin([6, 7, 8]), grid.month.isin([9, 10, 11])],
                     [0, 1, 2], default=3)


def main():
    ap = argparse.ArgumentParser(description="Recent bike data 2024-2025 (revision)")
    ap.add_argument("--city", required=True, choices=sorted(OUT_NAME))
    ap.add_argument("--visibility-only", action="store_true",
                    help="only add visibility_km (Visual Crossing) to the existing data/ file, without a rebuild")
    args = ap.parse_args()
    city = args.city
    tz = TIMEZONE[city]
    if args.visibility_only:
        out = REPO / "data" / OUT_NAME[city]
        df = pd.read_csv(out)
        log(f"== {city}: visibility (Visual Crossing) for {out}")
        vis = visibility(city)
        if len(vis) != len(df):
            raise RuntimeError(f"{out} has {len(df)} hours, the visibility series {len(vis)}")
        df["visibility_km"] = vis.to_numpy()
        df.to_csv(out, index=False)
        log(f"Written {out} (visibility_km added)")
        return
    log(f"== {city}: rentals per hour")
    counts = {"washington": counts_washington, "london": counts_london, "seoul": counts_seoul,
              "philadelphia": counts_philadelphia}[city]()
    cnt, observed = fill_missing(counts, tz)
    grid = cnt.index
    log(f"== {city}: weather (Open-Meteo)")
    w = weather(city)
    log(f"== {city}: visibility (Visual Crossing)")
    vis = visibility(city)
    df = pd.DataFrame({"timestamp": grid.strftime("%Y-%m-%d %H:%M:%S"), "season": season_code(city, grid),
                       "holiday": holiday_flag(city, grid), "cnt": cnt.to_numpy()})
    for c in w.columns:
        df[c] = w[c].to_numpy()
    df["Functioning Day"] = np.where(observed.to_numpy(), "Yes", "No")
    df["visibility_km"] = vis.to_numpy()
    if df.drop(columns=["timestamp", "Functioning Day"]).isna().any().any():
        bad = df.columns[df.isna().any()].tolist()
        raise RuntimeError(f"missing values in {bad}")
    out = REPO / "data" / OUT_NAME[city]
    df.to_csv(out, index=False)
    n_missing = int((~observed).sum())
    report = (f"{city}: {len(df):,} hours {df['timestamp'].iloc[0]} - {df['timestamp'].iloc[-1]}\n"
              f"trips counted: {int(counts.sum()):,}; mean rentals per hour (observed hours): "
              f"{cnt[observed].mean():.1f}\n"
              f"filled-in hours (Functioning Day = No): {n_missing} ({100 * n_missing / len(df):.2f} %)\n"
              f"holiday hours: {int(df['holiday'].sum())}; visibility max {df['visibility_km'].max():.1f} km "
              f"(share at max {100 * (df['visibility_km'] == df['visibility_km'].max()).mean():.1f} %)\n")
    (REPO / "data" / "provenance" / "recent" / f"{city}_report.txt").write_text(report)
    log(report + f"Written {out}")


if __name__ == "__main__":
    main()
