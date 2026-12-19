"""
Settings of the NVIDIA Kumo Tabular models (pure Python: imported by the main
environment, never imports torch or sdm).

Three sizes of the pretrained regressor (nvidia/Kumo-Tabular on Hugging Face,
~28M / ~62M / ~215M parameters). Each size is its own model in the results
(Kumo_Small, Kumo_Medium, Kumo_Large, each also _NoWeather), so several sizes
can be run one after another without touching each other's results.

num_estimators = size of the ensemble (differently pre-processed copies of the
same context, averaged). The values are the defaults of NVIDIA's own TabArena
benchmark (structured-data-models/benchmark/tabular/model.py).
"""
import os


KUMO_SIZES = {
    # size: num_estimators
    "small": 8,
    "medium": 8,
    "large": 16,
}

KUMO_SEED = int(os.environ.get("MODEL_SEED") or 42)          # generator seed of every forecast (as the project seed)
KUMO_POINT = "q500"     # point forecast = median (quantile 0.5), as TabPFN and TimesFM

# structured-data-models commit the environment is built from (slurm/setup_kumo_env.sh)
SDM_COMMIT = "70fe7e6722569e2c5be697cc390622e8cf124ec9"


def kumo_model_name(size: str, weather: bool) -> str:
    """'Kumo_Large' / 'Kumo_Large_NoWeather'."""
    if size not in KUMO_SIZES:
        raise ValueError(f"Unknown Kumo size {size!r}; available: {list(KUMO_SIZES)}")
    return f"Kumo_{size.capitalize()}" + ("" if weather else "_NoWeather")


def kumo_model_keys() -> list:
    """['kumo_small', 'kumo_small_noweather', 'kumo_medium', ...] (keys of run_experiments.MODEL_KEYS)."""
    return [f"kumo_{s}{suffix}" for s in KUMO_SIZES for suffix in ("", "_noweather")]
