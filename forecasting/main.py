"""
Runs the forecasts, one city after another (run_weather_baseline.py).

Without options: every model of PAPER_MODEL_KEYS (run_experiments.py) in every weather scenario, repetition 0 (seed 42).
These are not exactly the runs of the paper: here, weather-only models also run with simulated forecast errors. The
runs of the paper: run_paper_experiments.sh. Results: results/detailed_results_master_<RESULTS_VERSION>.csv.

Usage:
    python forecasting/main.py
    python forecasting/main.py --cities seoul_2024_2025 --models xgboost_direct xgboost_direct_noweather
"""
import argparse
import os
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

# Settings of the paper, before the models are imported (they read MODEL_SEED at import). Repetitions 1 and 2 need
# the seeds of results/seeds.json (run_paper_experiments.sh sets them).
os.environ.setdefault("STAT_PER_HORIZON", "1")
if os.environ.get("REPETITION", "0") == "0":
    os.environ.setdefault("MODEL_SEED", "42")

from run_weather_baseline import main as run_baseline  # noqa: E402


# ---------------------------------------------------------------------------
# Cities: registered in cities.py
# ---------------------------------------------------------------------------
from cities import CITY_NAMES, get_config as city_config


def get_configs():
    """All city configs as a dict (cities.py)."""
    return {city: city_config(city) for city in CITY_NAMES}


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Run forecasting experiments for all cities sequentially."
    )
    parser.add_argument(
        "--cities",
        nargs="+",
        choices=CITY_NAMES,
        default=CITY_NAMES,
        help="Which cities to run (default: all).",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Only these model keys (docs/USAGE.md, table), e.g. xgboost_direct tabpfn35t_calfix. "
             "Default: the models of the paper (run_experiments.py, PAPER_MODEL_KEYS). "
             "Completed experiments are skipped.",
    )
    args = parser.parse_args()
    if args.models is not None:
        from run_experiments import APPENDIX_MODEL_KEYS, PAPER_MODEL_KEYS
        args.models = list(dict.fromkeys(args.models))
        unknown = [m for m in args.models if m not in PAPER_MODEL_KEYS + APPENDIX_MODEL_KEYS]
        if unknown:
            parser.error(f"unknown model keys {unknown}; available: {PAPER_MODEL_KEYS + APPENDIX_MODEL_KEYS}")

    configs = get_configs()
    selected = {city: configs[city] for city in args.cities}

    first_config = next(iter(selected.values()))
    error_log_path = Path(first_config.output_dir) / f"errors_{first_config.results_version}.log"
    error_log_path.parent.mkdir(exist_ok=True)

    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] MULTI-CITY FORECASTING | Cities: {', '.join(selected.keys())}")

    results = {}
    overall_start = time.time()

    for city, config in selected.items():
        print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] STARTING: {city.upper()}")

        start = time.time()
        try:
            run_baseline(config=config, no_confirm=True, model_keys=args.models)
            elapsed = time.time() - start
            print(f"\n[OK] {city} completed in {elapsed / 60:.1f} min")
            results[city] = "OK"
        except Exception:
            elapsed = time.time() - start
            print(f"\n[FAILED] {city} failed after {elapsed / 60:.1f} min")
            print(f"  See {error_log_path} for details")
            with open(error_log_path, "a") as f:
                f.write(f"\n{'='*80}\n")
                f.write(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] FAILED: {city}\n")
                f.write(f"{'='*80}\n")
                traceback.print_exc(file=f)
            results[city] = "FAILED"

    # ------------------------------------------------------------------
    # Diagnostic summary, not in the paper (its comparisons: analysis/) — once, pooled across all cities in
    # results_master_{version}.csv; computed only if all selected cities
    # succeeded (with --cities: also when other cities have not run yet)
    # ------------------------------------------------------------------
    from run_experiments import compute_and_log_comparative_metrics
    if results and all(s == "OK" for s in results.values()):
        print(f"\n[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Diagnostic summary against the daily seasonal naive (not in the paper; its tables: analysis/run_all.sh)")
        try:
            comp = compute_and_log_comparative_metrics(first_config, log_wandb=False)
            cols = ['model', 'weather_scenario', 'n_tasks', 'win_rate', 'skill_score']
            if comp is not None and set(cols) <= set(comp.columns):
                print(comp[cols].to_string(index=False))
            else:   # e.g. only the baseline in the results file so far: nothing to compare yet (not an error)
                print("Comparative metrics: nothing to compare yet (they are recomputed in the analysis).")
        except (ValueError, KeyError) as e:
            # the results are saved before this step; a summary problem must not fail the run
            print(f"[SKIPPED] comparative metrics: {e}")


    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    total_elapsed = time.time() - overall_start
    print(f"\n[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] ALL CITIES COMPLETE")
    for city, status in results.items():
        print(f"  [{status:6s}]  {city}")
    print(f"\n  Total wall time: {total_elapsed / 60:.1f} min")

    if any(s == "FAILED" for s in results.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()