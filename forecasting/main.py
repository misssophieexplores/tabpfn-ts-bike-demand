"""
main.py — Multi-city forecasting orchestrator.

Runs run_weather_baseline.py sequentially for each city, passing in the
appropriate city config. No manual file swapping needed.

Usage:
    # Run all cities
    python forecasting/main.py

    # Run a subset
    python forecasting/main.py --cities seoul washington

    # Only some models
    python forecasting/main.py --models kumo_large kumo_large_noweather

    # All models of v8 (run_experiments.V8_MODEL_KEYS; may be mixed with other keys)
    python forecasting/main.py --models v8

    # Protocol of the paper (PROTOCOL=paper1r; all runs: run_paper_experiments.sh)
    PROTOCOL=paper1r REPETITION=0 MODEL_SEED=42 RESULTS_VERSION=r1_rep0 python forecasting/main.py --models r1

    # Holiday + season variants, not part of this paper (run_experiments.HOLSEASON_MODEL_KEYS)
    python forecasting/main.py --models tabpfn_holseason xgboost_holseason xgboost_ts_holseason
"""
import argparse
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

from run_weather_baseline import main as run_baseline


# ---------------------------------------------------------------------------
# Cities: registered in cities.py
# ---------------------------------------------------------------------------
from cities import ALL_CITY_NAMES, CITY_NAMES, get_config as city_config


def get_configs():
    """All city configs as a dict (cities.py)."""
    return {city: city_config(city) for city in ALL_CITY_NAMES}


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
        choices=ALL_CITY_NAMES,
        default=CITY_NAMES,
        help="Which cities to run (default: all).",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Only these model keys (run_experiments.MODEL_KEYS), e.g. tabpfn3 timesfm3 kumo_small "
             "kumo_small_noweather; 'v8' = all models of v8 (run_experiments.V8_MODEL_KEYS); 'r1' / "
             "'r1_expanding' = the revision (R1_MODEL_KEYS / R1_EXPANDING_KEYS). "
             "Default: the 12 variants of the main run. Results go "
             "into the same results files and checkpoint; completed experiments are skipped.",
    )
    args = parser.parse_args()
    if args.models is not None:
        from run_experiments import MODEL_KEYS, V8_MODEL_KEYS, R1_MODEL_KEYS, R1_EXPANDING_KEYS, R1_REPEAT_KEYS
        sets = {"v8": V8_MODEL_KEYS, "r1": R1_MODEL_KEYS, "r1_expanding": R1_EXPANDING_KEYS,
                "r1_repeat": R1_REPEAT_KEYS}
        expanded = []
        for m in args.models:
            for k in sets.get(m, [m]):
                if k not in expanded:
                    expanded.append(k)
        args.models = expanded
        unknown = [m for m in args.models if m not in MODEL_KEYS]
        if unknown:
            parser.error(f"unknown model keys {unknown}; available: {MODEL_KEYS}")

    configs = get_configs()
    selected = {city: configs[city] for city in args.cities}

    # Set up error log file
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
    # Comparative metrics — once, pooled across all cities in
    # results_master_{version}.csv; computed only if all selected cities
    # succeeded (with --cities: also when other cities have not run yet)
    # ------------------------------------------------------------------
    from run_experiments import compute_and_log_comparative_metrics
    if results and all(s == "OK" for s in results.values()):
        print(f"\n[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Computing comparative metrics (pooled across cities)")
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