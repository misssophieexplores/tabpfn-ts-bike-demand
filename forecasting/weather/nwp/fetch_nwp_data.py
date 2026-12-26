#!/usr/bin/env python3
"""
fetch_nwp_data.py - download NWP forecasts and observations for the
bike-demand forecast-error calibration (Seoul, London, Washington DC).

Not needed to reproduce the paper: its calibration files are in weather/nwp/calibration/. The last run
downloaded is 13 days before today, so a new download gives another calibration than that of the paper
(its runs: build_nwp_calibration.py).

Run this on a computer with normal internet access:

    pip install requests
    python fetch_nwp_data.py            # everything the calibration needs
    python fetch_nwp_data.py --check    # 1 test request per source, then exit

Everything is resumable: stop with Ctrl-C and start again, finished pieces
are skipped. At the end it writes  nwp_data/nwp_extracts.zip  (tens of MB)
- that zip is the input of analyze_nwp_errors.py and build_nwp_calibration.py.

Sources (all free, no account):
  1. Open-Meteo Single Runs API - ECMWF IFS HRES 9 km, every 00/12 UTC run
     since 2024-03-14, lead 0-192 h, 6 variables incl. visibility.
     https://open-meteo.com/en/docs/single-runs-api   (CC-BY 4.0, non-commercial)
  2. Open-Meteo Historical Weather API - ERA5 family reanalysis at the same
     points, for the period of the runs (reference of the errors).
     https://open-meteo.com/en/docs/historical-weather-api
  3. NOAA ISD hourly station observations: Seoul 47108, London Heathrow
     03772, Washington Reagan National 72405-13743.
     https://www.ncei.noaa.gov/data/global-hourly/access/

Raw downloads are kept under nwp_data/raw.
"""

import argparse
import csv
import datetime as dt
import io
import json
import os
import signal
import sys
import threading
import time
import zipfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # forecasting/
from cities import CITIES as _REGISTRY  # noqa: E402


def utcnow():
    return dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
from concurrent.futures import ThreadPoolExecutor

try:
    import requests
except ImportError:
    sys.exit("Please install requests first:  pip install requests")

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
# Station coordinates (forecast = nearest model grid point to the station); cities from forecasting/cities.py,
# --cities selects some of them
CITIES = {c: dict(**r["station"], data_start=r["data_start"], data_end=r["data_end"]) for c, r in _REGISTRY.items()}

OM_SINGLE_URL = "https://single-runs-api.open-meteo.com/v1/forecast"
OM_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
ISD_URL = "https://www.ncei.noaa.gov/data/global-hourly/access/{year}/{station}.csv"
# NOAA's official copy of the same files on AWS Open Data (used when NCEI returns an error page instead of data)
ISD_URL_AWS = "https://noaa-global-hourly-pds.s3.amazonaws.com/{year}/{station}.csv"


def is_isd_csv(content: bytes) -> bool:
    """True for a real ISD global-hourly CSV (header starts with "STATION"), False for an HTML error page."""
    return content.lstrip()[:12].replace(b'"', b"").startswith(b"STATION")
OM_SINGLE_VARS = ["temperature_2m", "relative_humidity_2m", "wind_speed_10m",
                  "shortwave_radiation", "precipitation", "visibility"]
OM_ARCHIVE_VARS = ["temperature_2m", "relative_humidity_2m", "wind_speed_10m",
                   "shortwave_radiation", "precipitation"]      # archive has no visibility
ECMWF_FIRST_RUN = dt.datetime(2024, 3, 14, 0)
LAG_DAYS_FOR_OBS = 13           # last run used = today - 13 days (192 h + ERA5 delay)

# Open-Meteo free tier: 600/min, 5000/h, 10000/day (weighted calls).
OM_SECONDS_PER_CALL = 0.8       # -> at most 4500 weighted calls per hour

UA = {"User-Agent": "nwp-error-calibration-research-script/1.0 (non-commercial)"}

STOP = threading.Event()
LOG_LOCK = threading.Lock()
LOGFILE = None


def log(msg):
    line = f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}  {msg}"
    with LOG_LOCK:
        print(line, flush=True)
        if LOGFILE:
            with open(LOGFILE, "a", encoding="utf-8") as f:
                f.write(line + "\n")


def _sleep_interruptible(seconds):
    end = time.time() + seconds
    while time.time() < end:
        if STOP.is_set():
            raise KeyboardInterrupt
        time.sleep(min(5.0, end - time.time()))


def http_get(session, url, params=None, headers=None, timeout=120, tries=6,
             ok_status=(200, 206)):
    """GET with retries/backoff. Returns the response (also for 400/403/404,
    the caller decides) or raises after `tries` failed attempts. Rate-limit
    answers (429) are waited out and do not count as failed attempts."""
    wait = 5
    last = RuntimeError(f"no response from {url}")
    attempt = 0
    while attempt < tries:
        if STOP.is_set():
            raise KeyboardInterrupt
        try:
            r = session.get(url, params=params, headers=headers, timeout=timeout)
            if r.status_code in ok_status:
                return r
            if r.status_code == 429:
                txt = (r.text or "").lower()
                if "daily" in txt:
                    now = utcnow()
                    nxt = (now + dt.timedelta(days=1)).replace(hour=0, minute=5, second=0,
                                                               microsecond=0)
                    log(f"  Open-Meteo DAILY limit reached - waiting until {nxt:%H:%M} UTC "
                        "(or press Ctrl-C and simply run the script again later)")
                    _sleep_interruptible((nxt - now).total_seconds())
                elif "hour" in txt:
                    log("  Open-Meteo hourly limit reached - waiting 10 min")
                    _sleep_interruptible(600)
                else:
                    log("  HTTP 429 (rate limit) - waiting 60 s")
                    _sleep_interruptible(60)
                continue
            if r.status_code in (400, 403, 404):
                return r
            last = RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
        except requests.RequestException as e:
            last = e
        attempt += 1
        _sleep_interruptible(wait)
        wait = min(wait * 2, 300)
    raise last


def atomic_write(path, data, mode="wb"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".part"
    with open(tmp, mode) as f:
        f.write(data)
    os.replace(tmp, path)


# --------------------------------------------------------------------------
# 1+2. Open-Meteo (single runs + archive), strictly sequential & rate-limited
# --------------------------------------------------------------------------
class OMLimiter:
    """Thread-safe spacing of (weighted) Open-Meteo calls."""

    def __init__(self):
        self.next_ok = 0.0
        self.lock = threading.Lock()

    def wait(self, weight):
        with self.lock:
            now = time.time()
            start = max(now, self.next_ok)
            self.next_ok = start + OM_SECONDS_PER_CALL * weight
        if start > now:
            time.sleep(start - now)


def om_weight(n_vars, n_days):
    """Open-Meteo counts >10 variables or >2 weeks as multiple calls."""
    return max(1.0, n_vars / 10.0) * max(1.0, n_days / 14.0)


def om_request(session, limiter, url, params, weight):
    limiter.wait(weight)
    r = http_get(session, url, params=params, headers=UA, timeout=180)
    try:
        js = r.json()
    except ValueError:
        js = {"error": True, "reason": f"HTTP {r.status_code}, non-JSON: {r.text[:200]}"}
    if r.status_code != 200 and "error" not in js:
        js = {"error": True, "reason": f"HTTP {r.status_code}: {r.text[:200]}"}
    return js


def single_run_list(end_run):
    runs = []
    t = ECMWF_FIRST_RUN
    while t <= end_run:
        runs.append(t)
        t += dt.timedelta(hours=12)
    return runs


def fetch_single_run(session, limiter, city, c, run, outdir):
    path = os.path.join(outdir, "raw", "openmeteo_single_runs", city,
                        f"{run:%Y%m%d%H}.json")
    if os.path.exists(path):
        return "cached"
    # The Single Runs API rejects start_hour/end_hour; forecast_days=10 returns
    # the whole 10-day run (the analysis keeps leads 1-192 h).
    params = dict(latitude=c["lat"], longitude=c["lon"], models="ecmwf_ifs",
                  hourly=",".join(OM_SINGLE_VARS), run=f"{run:%Y-%m-%dT%H:%M}",
                  forecast_days=10, wind_speed_unit="ms", cell_selection="nearest",
                  elevation="nan", timezone="GMT")
    js = om_request(session, limiter, OM_SINGLE_URL, params, 1.0)
    if js.get("error") and "forecast_days" in str(js.get("reason", "")):
        params.pop("forecast_days")
        js = om_request(session, limiter, OM_SINGLE_URL, params, 1.0)
    js["_request"] = {k: str(v) for k, v in params.items()}
    js["_url"] = OM_SINGLE_URL
    js["_downloaded_utc"] = utcnow().isoformat()
    if js.get("error"):
        # keep the error message (the run is retried on the next start)
        atomic_write(path.replace(".json", ".error.json"),
                     json.dumps(js).encode())
        return "error: " + str(js.get("reason"))[:120]
    atomic_write(path, json.dumps(js).encode())
    stale = path.replace(".json", ".error.json")
    if os.path.exists(stale):
        os.remove(stale)
    return "ok"


def year_chunks(start, end):
    """Split [start, end] (dates) into calendar-year chunks."""
    out = []
    s = start
    while s <= end:
        e = min(dt.date(s.year, 12, 31), end)
        out.append((s, e))
        s = e + dt.timedelta(days=1)
    return out


def fetch_archive(session, limiter, city, c, tag, model, start, end, variables,
                  outdir, raw_grid=True):
    results = []
    for s, e in year_chunks(start, end):
        path = os.path.join(outdir, "raw", "openmeteo_archive", city,
                            f"{tag}_{s:%Y%m%d}_{e:%Y%m%d}.json")
        if os.path.exists(path):
            results.append("cached"); continue
        params = dict(latitude=c["lat"], longitude=c["lon"],
                      start_date=f"{s:%Y-%m-%d}", end_date=f"{e:%Y-%m-%d}",
                      hourly=",".join(variables), wind_speed_unit="ms",
                      timezone="GMT")
        if model:
            params["models"] = model
        if raw_grid:
            params["cell_selection"] = "nearest"
            params["elevation"] = "nan"
        w = om_weight(len(variables), (e - s).days + 1)
        js = om_request(session, limiter, OM_ARCHIVE_URL, params, w)
        js["_request"] = {k: str(v) for k, v in params.items()}
        js["_url"] = OM_ARCHIVE_URL
        js["_downloaded_utc"] = utcnow().isoformat()
        if js.get("error"):
            log(f"  archive {city} {tag} {s}..{e}: ERROR {js.get('reason')}")
            results.append("error"); continue
        atomic_write(path, json.dumps(js).encode())
        results.append("ok")
    return results


def run_openmeteo(outdir, end_run, do_archive=True, do_single=True):
    session = requests.Session()
    limiter = OMLimiter()
    today = dt.date.today()
    if do_archive:
        log("Open-Meteo archive (reanalysis reference) ...")
        for city, c in CITIES.items():
            r0 = ECMWF_FIRST_RUN.date()
            r1 = min(end_run.date() + dt.timedelta(days=9), today - dt.timedelta(days=6))
            jobs = [
                ("recent_era5seamless", "era5_seamless", r0, r1, OM_ARCHIVE_VARS, True),
                # IFS-analysis based best match (2017+), higher resolution
                ("recent_bestmatch", "best_match", r0, r1, OM_ARCHIVE_VARS, True),
            ]
            for tag, model, s, e, vars_, raw in jobs:
                if STOP.is_set():
                    return
                res = fetch_archive(session, limiter, city, c, tag, model, s, e,
                                    vars_, outdir, raw_grid=raw)
                log(f"  {city:10s} {tag:28s} {res}")
    if do_single:
        runs = single_run_list(end_run)
        n = len(runs) * len(CITIES)
        log(f"Open-Meteo single runs: ECMWF IFS 9 km, {len(runs)} runs x "
            f"{len(CITIES)} cities = {n} requests "
            f"(~{n * OM_SECONDS_PER_CALL / 3600:.1f} h because of the free-tier rate limit)")
        done = 0
        t0 = time.time()
        errors = 0
        tl = threading.local()

        def one(args):
            run, city = args
            if STOP.is_set():
                return run, city, "stopped"
            if not hasattr(tl, "s"):
                tl.s = requests.Session()
            try:
                return run, city, fetch_single_run(tl.s, limiter, city, CITIES[city], run,
                                                   outdir)
            except KeyboardInterrupt:
                return run, city, "stopped"
            except Exception as e:
                return run, city, f"error {type(e).__name__}: {str(e)[:100]}"

        jobs = [(run, city) for run in runs for city in CITIES]
        # 3 connections share one limiter: the free-tier rate limit sets the pace,
        # not the (slower) archive response time.
        with ThreadPoolExecutor(max_workers=3) as ex:
            for run, city, st in ex.map(one, jobs):
                done += 1
                if st.startswith("error"):
                    errors += 1
                    log(f"  {city} {run:%Y-%m-%d %H}Z: {st}")
                if done % 150 == 0:
                    el = time.time() - t0
                    eta = el / done * (n - done)
                    log(f"  single runs {done}/{n}  ({errors} errors)  "
                        f"ETA {eta / 3600:.1f} h")
        log(f"Open-Meteo single runs finished ({errors} errors).")


# --------------------------------------------------------------------------
# 3. NOAA ISD station data
# --------------------------------------------------------------------------
def isd_years(c, end_run):
    d0 = dt.date.fromisoformat(c["data_start"])
    d1 = dt.date.fromisoformat(c["data_end"]) + dt.timedelta(days=8)
    years = set(range(d0.year, d1.year + 1))
    years |= set(range(ECMWF_FIRST_RUN.year, dt.date.today().year + 1))
    return sorted(years)


def run_isd(outdir, end_run):
    session = requests.Session()
    log("NOAA ISD station data ...")
    for city, c in CITIES.items():
        for y in isd_years(c, end_run):
            path = os.path.join(outdir, "raw", "isd", f"{c['isd']}_{y}.csv")
            if os.path.exists(path):
                with open(path, "rb") as f:
                    valid = is_isd_csv(f.read(64))
                if not valid:
                    os.remove(path)                   # an error page saved by an earlier run
                    log(f"  ISD {city} {y}: removed an invalid file of an earlier run")
                elif y < dt.date.today().year:
                    continue
            content = None
            for url_tpl in (ISD_URL_AWS, ISD_URL):          # NOAA on AWS first (NCEI returned error pages)
                url = url_tpl.format(year=y, station=c["isd"])
                try:
                    r = http_get(session, url, headers=UA, timeout=300)
                except Exception as e:
                    log(f"  ISD {city} {y}: FAILED {e} ({url})")
                    continue
                if r.status_code != 200:
                    log(f"  ISD {city} {y}: HTTP {r.status_code} ({url})")
                    continue
                if not is_isd_csv(r.content):
                    log(f"  ISD {city} {y}: no station data, an error page instead ({url})")
                    continue
                content = r.content
                break
            if content is None:
                log(f"  ISD {city} {y}: not available from any source (no file)")
                continue
            atomic_write(path, content)
            log(f"  ISD {city} {y}: {len(content) / 1e6:.1f} MB")


# --------------------------------------------------------------------------
# Packing
# --------------------------------------------------------------------------
ISD_KEEP_COLS = ["STATION", "DATE", "SOURCE", "REPORT_TYPE", "QUALITY_CONTROL",
                 "LATITUDE", "LONGITUDE", "ELEVATION", "NAME", "WND", "VIS", "TMP",
                 "DEW", "AA1", "AA2", "AA3", "AA4", "AJ1", "MW1", "MW2", "AU1",
                 "AU2", "AW1", "AW2", "GF1"]


def pack(outdir):
    log("Packing nwp_extracts.zip ...")
    zpath = os.path.join(outdir, "nwp_extracts.zip")
    with zipfile.ZipFile(zpath + ".part", "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        # Open-Meteo raw JSON (small)
        for sub in ("openmeteo_single_runs", "openmeteo_archive"):
            root = os.path.join(outdir, "raw", sub)
            for dp, _, fns in os.walk(root):
                for fn in sorted(fns):
                    if fn.endswith(".json"):
                        full = os.path.join(dp, fn)
                        z.write(full, os.path.relpath(full, outdir))
        # ISD: trimmed to the relevant columns (raw strings, no parsing)
        root = os.path.join(outdir, "raw", "isd")
        if os.path.isdir(root):
            for fn in sorted(os.listdir(root)):
                if not fn.endswith(".csv"):
                    continue
                with open(os.path.join(root, fn), newline="", encoding="utf-8",
                          errors="replace") as f:
                    rd = csv.DictReader(f)
                    cols = [c for c in ISD_KEEP_COLS if c in (rd.fieldnames or [])]
                    buf = io.StringIO()
                    w = csv.writer(buf)
                    w.writerow(cols)
                    for row in rd:
                        w.writerow([row.get(c, "") for c in cols])
                z.writestr(f"isd_trimmed/{fn}", buf.getvalue())
        # log + this script
        if LOGFILE and os.path.exists(LOGFILE):
            z.write(LOGFILE, "fetch_log.txt")
        z.write(os.path.abspath(__file__), "fetch_nwp_data.py")
        z.writestr("environment.json", json.dumps(dict(
            python=sys.version, platform=sys.platform,
            packed_utc=utcnow().isoformat(),
            requests=requests.__version__), indent=1))
    os.replace(zpath + ".part", zpath)
    log(f"Done: {zpath}  ({os.path.getsize(zpath) / 1e6:.1f} MB) - attach this file.")


# --------------------------------------------------------------------------
# Connectivity check
# --------------------------------------------------------------------------
def check(outdir):
    s = requests.Session()
    ok = True
    c = next(iter(CITIES.values()))
    print("Checking sources (1 small request each) ...")
    try:
        p = dict(latitude=c["lat"], longitude=c["lon"], models="ecmwf_ifs",
                 hourly=",".join(OM_SINGLE_VARS), run="2024-06-01T12:00",
                 forecast_days=10, wind_speed_unit="ms", cell_selection="nearest",
                 elevation="nan", timezone="GMT")
        js = s.get(OM_SINGLE_URL, params=p, headers=UA, timeout=60).json()
        if js.get("error"):
            print("  Open-Meteo single runs : ERROR", js.get("reason")); ok = False
        else:
            h = js["hourly"]
            nn = {v: sum(x is not None for x in h.get(v, [])) for v in OM_SINGLE_VARS}
            first = next((t for t, v in zip(h["time"], h["temperature_2m"]) if v is not None), None)
            last = [t for t, v in zip(h["time"], h["temperature_2m"]) if v is not None][-1:]
            print("  Open-Meteo single runs : OK, run 2024-06-01 12Z has data from", first,
                  "to", last[0] if last else None, "| values per variable:", nn)
    except Exception as e:
        print("  Open-Meteo single runs : FAILED", e); ok = False
    try:
        p = dict(latitude=c["lat"], longitude=c["lon"], start_date="2015-06-01",
                 end_date="2015-06-01", hourly=",".join(OM_ARCHIVE_VARS),
                 models="era5_seamless", wind_speed_unit="ms")
        js = s.get(OM_ARCHIVE_URL, params=p, headers=UA, timeout=60).json()
        print("  Open-Meteo archive     :", "ERROR " + str(js.get("reason")) if js.get("error")
              else f"OK, {len(js['hourly']['time'])} hours")
    except Exception as e:
        print("  Open-Meteo archive     : FAILED", e); ok = False
    try:
        r = s.get(ISD_URL.format(year=2015, station=c["isd"]), headers=dict(UA, Range="bytes=0-2000"),
                  timeout=60)
        print("  NOAA ISD               :", "OK" if r.status_code in (200, 206)
              else f"HTTP {r.status_code}", r.text.splitlines()[0][:100])
    except Exception as e:
        print("  NOAA ISD               : FAILED", e); ok = False
    print("All sources OK." if ok else "Some sources failed - see above.")
    return ok


# --------------------------------------------------------------------------
def main():
    global LOGFILE
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="nwp_data", help="output folder (default nwp_data)")
    ap.add_argument("--only", default="isd,archive,single",
                    help="comma list of parts: isd,archive,single")
    ap.add_argument("--check", action="store_true", help="test each source and exit")
    ap.add_argument("--pack-only", action="store_true", help="only (re)build the zip")
    ap.add_argument("--cities", nargs="+", default=list(CITIES), choices=list(CITIES),
                    help="only these cities (default: all in forecasting/cities.py)")
    a = ap.parse_args()
    for city in list(CITIES):
        if city not in a.cities:
            del CITIES[city]

    os.makedirs(a.out, exist_ok=True)
    LOGFILE = os.path.join(a.out, "fetch_log.txt")
    if a.check:
        sys.exit(0 if check(a.out) else 1)
    if a.pack_only:
        pack(a.out); return

    def handler(sig, frm):
        if STOP.is_set():
            sys.exit(1)
        log("Stopping after current downloads (Ctrl-C again to abort hard) ...")
        STOP.set()
    signal.signal(signal.SIGINT, handler)

    parts = set(x.strip() for x in a.only.split(","))
    t_start = time.time()
    today = utcnow().replace(hour=0, minute=0, second=0, microsecond=0)
    end_run = today - dt.timedelta(days=LAG_DAYS_FOR_OBS) + dt.timedelta(hours=12)
    log(f"Start. Output: {os.path.abspath(a.out)}; ECMWF runs "
        f"{ECMWF_FIRST_RUN:%Y-%m-%d} .. {end_run:%Y-%m-%d %H}Z")

    if "isd" in parts:
        run_isd(a.out, end_run)
    if "archive" in parts or "single" in parts:
        try:
            run_openmeteo(a.out, end_run, "archive" in parts, "single" in parts)
        except KeyboardInterrupt:
            pass
    pack(a.out)
    log(f"Total time {(time.time() - t_start) / 3600:.2f} h")


if __name__ == "__main__":
    main()
