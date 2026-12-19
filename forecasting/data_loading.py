"""
Loading and preparing a city's dataset (light imports, usable without the model libraries;
run_experiments re-exports it).
"""
from pathlib import Path

import pandas as pd

from config import ForecastConfig


def load_and_prepare_data(config: ForecastConfig) -> tuple[pd.DataFrame, str]:
    """
    Load and prepare dataset using paths and column names from config.

    Returns
    --------
    tuple[pd.DataFrame, str]
        Prepared dataset and dataset name extracted from filename
    """
    filepath = Path("data") / config.data_filename
    df = pd.read_csv(filepath)

    # Parse datetime and sort
    df[config.date_col] = pd.to_datetime(df[config.date_col])
    # Stable sort: keep="first" below then keeps the file's first occurrence
    # of a repeated autumn hour (daylight-saving time, as to_utc reads it);
    # the default quicksort does not guarantee which one survives
    df = df.sort_values(config.date_col, kind="stable").reset_index(drop=True)

    # Drop duplicate timestamps (e.g. DST clock-back hours)
    n_dupes = df[config.date_col].duplicated().sum()
    if n_dupes > 0:
        df = df.drop_duplicates(subset=config.date_col, keep="first").reset_index(drop=True)
        if config.verbose:
            print(f"Dropped {n_dupes} duplicate timestamps (DST)")

    # Extract dataset name from filename (stem without extension)
    dataset_name = Path(config.data_filename).stem

    # Apply column-specific scale factors if defined in config
    for col, factor in config.column_scale_factors.items():
        if col in df.columns:
            df[col] = df[col] * factor

    # Normalize and append holiday column (→ 0/1 int)
    if config.holiday_col and config.holiday_col in df.columns:
        col = df[config.holiday_col]
        if not pd.api.types.is_numeric_dtype(col):
            df[config.holiday_col] = col.map(config.holiday_mapping).astype(int)
        else:
            df[config.holiday_col] = pd.to_numeric(col, errors='coerce').fillna(0).astype(int)
        if config.holiday_col not in config.weather_covariates:
            config.weather_covariates.append(config.holiday_col)
            if config.verbose:
                print(f"Holiday column '{config.holiday_col}' added to weather_covariates")
    elif config.holiday_col:
        if config.verbose:
            print(f"Warning: holiday_col '{config.holiday_col}' not found in dataset — skipping")

    # Normalize and append season column (→ 0–3 int) using explicit per-dataset mapping
    if config.season_col and config.season_col in df.columns:
        if config.season_mapping is None:
            raise ValueError(
                f"season_col '{config.season_col}' is set but season_mapping is None. "
                f"Please define season_mapping in your config for this dataset."
            )
        mapped = df[config.season_col].map(config.season_mapping)
        if mapped.isna().any():
            unmapped = df[config.season_col][mapped.isna()].unique().tolist()
            raise ValueError(
                f"season_mapping produced NaN values — these raw values are not covered: "
                f"{unmapped}. Check config.season_mapping."
            )
        df[config.season_col] = mapped.astype(int)
        if config.season_col not in config.weather_covariates:
            config.weather_covariates.append(config.season_col)
            if config.verbose:
                print(f"Season column '{config.season_col}' added to weather_covariates")
    elif config.season_col:
        if config.verbose:
            print(f"Warning: season_col '{config.season_col}' not found in dataset — skipping")

    if config.verbose:
        print(f"Loaded data: {len(df)} observations")
        print(f"Date range: {df[config.date_col].min()} to {df[config.date_col].max()}")
        print(f"Dataset name: {dataset_name}")

    return df, dataset_name
