"""
Which bike types do the trip records of 2024-2025 contain (e.g. electric bikes), and what share of the trips?
For the paper (limitations): whether the rental counts include e-bike trips.

Reads the raw trip files that build_recent_data.py downloaded (data/provenance/recent/raw/<city>/; no
download). Per city, the column with the bike type, if the files have one:
  Washington: rideable_type (Capital Bikeshare monthly trip files)
  London:     a column whose name contains "bike model" (TfL journey extracts); journeys counted once
  Seoul:      a column whose name contains 자전거 (bike) and 구분/종류 (type); otherwise the columns are listed
  Philadelphia: bike_type (Indego quarterly trip files), if the files are there
Run from the repository root (minutes; reads all trip files):
    python data/provenance/recent/count_bike_types.py
Writes data/provenance/recent/bike_types_report.txt (and prints it).
"""
import io
import zipfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"


def washington():
    counts, files = pd.Series(dtype=float), sorted((RAW / "washington").glob("*-capitalbikeshare-tripdata.zip"))
    for path in files:
        with zipfile.ZipFile(path) as z:
            for m in z.namelist():
                if m.endswith(".csv") and not m.startswith("__MACOSX"):
                    with z.open(m) as f:
                        d = pd.read_csv(f, usecols=["ride_id", "rideable_type"]).drop_duplicates("ride_id")
                    counts = counts.add(d.rideable_type.value_counts(), fill_value=0)
    return counts, f"rideable_type, {len(files)} monthly files"


def london():
    seen, counts = set(), pd.Series(dtype=float)
    files = sorted((RAW / "london").glob("*JourneyDataExtract*.csv"))
    col_used = None
    for path in files:
        d = pd.read_csv(path, dtype=str)
        id_col = next(c for c in d.columns if c.strip().lower() in ("number", "rental id"))
        col = next((c for c in d.columns if "bike model" in c.strip().lower()), None)
        if col is None:
            continue
        col_used = col
        d = d[~d[id_col].isin(seen)]
        seen.update(d[id_col])
        counts = counts.add(d[col].str.strip().value_counts(), fill_value=0)
    return counts, f"{col_used!r}, {len(files)} extracts (journeys counted once; extracts without the column skipped)"


def seoul():
    counts, cols_seen, col_used = pd.Series(dtype=float), set(), None
    zips = sorted((RAW / "seoul").glob("*.zip"))
    for zpath in zips:
        with zipfile.ZipFile(zpath) as z:
            for m in z.namelist():
                if not m.lower().endswith(".csv"):
                    continue
                raw = z.read(m)
                for enc in ("utf-8-sig", "cp949"):
                    try:
                        head = pd.read_csv(io.BytesIO(raw), nrows=0, encoding=enc)
                        break
                    except UnicodeDecodeError:
                        continue
                cols_seen.update(head.columns)
                col = next((c for c in head.columns if "자전거" in c and ("구분" in c or "종류" in c)), None)
                if col is None:
                    continue
                col_used = col
                for chunk in pd.read_csv(io.BytesIO(raw), usecols=[col], encoding=enc, chunksize=2_000_000, dtype=str):
                    counts = counts.add(chunk[col].str.strip().value_counts(), fill_value=0)
    note = f"{col_used!r}, {len(zips)} zip files" if col_used else f"no bike-type column; columns: {sorted(cols_seen)}"
    return counts, note


def philadelphia():
    counts, files = pd.Series(dtype=float), 0
    seen = set()
    for path in sorted((RAW / "philadelphia").iterdir()):
        srcs = []
        if path.suffix.lower() == ".csv":
            srcs = [path]
        elif path.suffix.lower() == ".zip":
            z = zipfile.ZipFile(path)
            srcs = [z.open(m) for m in z.namelist() if m.lower().endswith(".csv") and not m.startswith("__MACOSX")]
        for f in srcs:
            d = pd.read_csv(f, usecols=lambda c: c.strip().lower() in ("trip_id", "bike_type"), dtype=str)
            d.columns = [c.strip().lower() for c in d.columns]
            d = d[~d.trip_id.isin(seen)]; seen.update(d.trip_id)
            counts = counts.add(d.bike_type.str.strip().value_counts(), fill_value=0); files += 1
    return counts, f"bike_type, {files} trip files"


def main():
    lines = ["# Bike types in the trip records 2024-2025 (data/provenance/recent/count_bike_types.py)\n"]
    for name, fn in [("Washington", washington), ("London", london), ("Seoul", seoul), ("Philadelphia", philadelphia)]:
        try:
            counts, note = fn()
        except (FileNotFoundError, StopIteration, ValueError) as e:
            lines.append(f"## {name}\nnot counted: {e}\n")
            continue
        lines.append(f"## {name} ({note})")
        total = counts.sum()
        for k, v in counts.sort_values(ascending=False).items():
            lines.append(f"- {k}: {int(v):,} trips ({100 * v / total:.1f} %)")
        lines.append("")
        print(f"{name}: done", flush=True)
    text = "\n".join(lines) + "\n"
    (HERE / "bike_types_report.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
