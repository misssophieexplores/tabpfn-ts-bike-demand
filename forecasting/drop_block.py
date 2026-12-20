"""Remove one block (city, model, horizon, weather scenario) of a results version, so that main.py runs it
again: its rows in results_master_, detailed_results_master_ and forecasts_<city>_ of the version and its
entry in the checkpoint. The old files are kept as copies with the suffix .before_drop.

  python forecasting/drop_block.py --version statistical_2184h_rep0 --city washington_2024_2025 \
      --model ARIMA --horizon 6 --scenario clean_only
"""
import argparse
import json
import shutil
from pathlib import Path

import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--version", required=True)
    ap.add_argument("--city", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--horizon", type=int, required=True)
    ap.add_argument("--scenario", required=True)
    a = ap.parse_args()
    r = Path(a.results)
    for f in [r / f"results_master_{a.version}.csv", r / f"detailed_results_master_{a.version}.csv",
              r / f"forecasts_{a.city}_{a.version}.csv"]:
        d = pd.read_csv(f, low_memory=False)
        hit = ((d.model == a.model) & (d.horizon.astype(int) == a.horizon) & (d.weather_scenario == a.scenario)
               & (d.dataset == a.city))
        shutil.copy2(f, str(f) + ".before_drop")
        d[~hit].to_csv(f, index=False)
        print(f"{f.name}: {int(hit.sum())} rows removed, {int((~hit).sum())} kept")
    c = r / f"checkpoint_{a.city}_{a.version}.json"
    data = json.load(open(c))
    key = [a.city, a.model, a.horizon, a.scenario]
    n = len(data["completed"])
    data["completed"] = [x for x in data["completed"] if list(x) != key]
    shutil.copy2(c, str(c) + ".before_drop")
    json.dump(data, open(c, "w"), indent=2)
    print(f"{c.name}: {n - len(data['completed'])} entry removed")


if __name__ == "__main__":
    main()
