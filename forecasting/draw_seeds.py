"""
Draw the random seeds of the repeated runs of this study, once, and save them:
repetition 0 (the main results) keeps model seed 42 and weather seed 42; every further repetition gets a model
seed and a weather-error seed drawn at random from the operating system's random source (secrets module).
The weather seeds are kept at least REPETITION_SEED_STEP apart (and from 42), so the seeds of the test windows
(weather seed + 10,000 x horizon + fold) of two repetitions never coincide.

Run once, from the repository root:  python forecasting/draw_seeds.py
Writes results/seeds.json (refuses to overwrite it). The job scripts read it (slurm/run_experiments.sh).
"""
import json
import secrets
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "forecasting"))
from config import REPETITION_SEED_STEP  # noqa: E402

OUT = ROOT / "results" / "seeds.json"
N_REPS = 3
MAX_SEED = 2 ** 31 - 1 - 10_000 * 168 - 10_000      # weather seed + offsets stays a valid 32-bit seed


def main():
    if OUT.exists():
        raise SystemExit(f"{OUT} exists: the seeds are drawn once and never redrawn.")
    reps = {"0": dict(model_seed=42, weather_seed=42)}
    used = [42]
    for r in range(1, N_REPS):
        while True:
            w = secrets.randbelow(MAX_SEED)
            if all(abs(w - u) >= REPETITION_SEED_STEP for u in used):
                break
        used.append(w)
        reps[str(r)] = dict(model_seed=secrets.randbelow(2 ** 31 - 1), weather_seed=w)
    data = dict(design="y25", drawn_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                method="repetition 0: fixed 42 (main results); others: secrets.randbelow (operating-system randomness)",
                repetitions=reps)
    OUT.write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
