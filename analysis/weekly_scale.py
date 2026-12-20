"""
MASE of this study scaled by the WEEKLY seasonal naive (lag 168), the scale of the paper.

The runs of this study (PROTOCOL=paper1r) store MASE scaled by the daily seasonal naive (lag 24). In every
fold MASE = MAE / scale, and the scale depends only on the fold's training window (target values and
observed mask), not on the model. So the weekly MASE of a fold is its stored MAE divided by the weekly
scale of its training window, rebuilt here with the same data, CV split and scale window as the runs.

Check: a row is rescaled only if MAE / daily scale reproduces its stored MASE; a row whose MASE already
equals MAE / weekly scale is kept; any other row stops the analysis (training windows not rebuilt as in
the runs). Used by load_results.py and model_variants.py; nothing is written.
"""
import os
import sys
from functools import lru_cache
from pathlib import Path

# the settings of the y25 runs that determine the folds and the scale window
for k, v in dict(TRAIN_HOURS="2184", N_FOLDS="52", TUNE_FOLDS="91", SCALE_ON_HISTORY="1",
                 RESULTS_VERSION="paper_2184h_scale").items():
    os.environ.setdefault(k, v)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "forecasting"))

import numpy as np            # noqa: E402
import pandas as pd           # noqa: E402

DAILY, WEEKLY = 24, 168


@lru_cache(maxsize=None)
def fold_scales(city: str, horizon: int):
    """{fold: (daily scale, weekly scale)} of the experiments' CV folds of one city and horizon."""
    from cities import get_config
    from evaluation.cv import TimeSeriesCV
    from evaluation.metrics import MetricsCalculator as M
    config = get_config(city)
    df = _data(city)
    n = config.scale_hours
    out = {}
    for fold, (train_df, _) in enumerate(TimeSeriesCV(config).split(df, int(horizon), partial_last_fold=True)):
        y = np.asarray(train_df[config.target_col].values)[-n:]
        mask = np.asarray(M.observed_mask(train_df, config.functioning_day_col))[-n:]
        out[fold] = (M.naive_scale(y, DAILY, mask), M.naive_scale(y, WEEKLY, mask))
    return out


@lru_cache(maxsize=None)
def _data(city):
    from cities import get_config
    from data_loading import load_and_prepare_data
    df, _ = load_and_prepare_data(get_config(city))
    return df


def to_weekly(d: pd.DataFrame) -> pd.DataFrame:
    """Rows (dataset, horizon, fold, MAE, MASE) with MASE scaled by the weekly naive; see module doc."""
    d = d.copy()
    sd = np.full(len(d), np.nan)
    sw = np.full(len(d), np.nan)
    for (city, h), idx in d.groupby(["dataset", "horizon"]).groups.items():
        sc = fold_scales(city, int(h))
        folds = d.loc[idx, "fold"].astype(int).to_numpy()
        missing = sorted(set(folds) - set(sc))
        if missing:
            raise RuntimeError(f"{city} {h} h: folds {missing[:5]} not in the rebuilt CV split")
        pos = d.index.get_indexer(idx)
        sd[pos] = [sc[f][0] for f in folds]
        sw[pos] = [sc[f][1] for f in folds]
    mae, mase = d.MAE.to_numpy(float), d.MASE.to_numpy(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        daily, weekly = mae / sd, mae / sw
    close = lambda a, b: np.isclose(a, b, rtol=1e-6, atol=1e-12) | (np.isnan(a) & np.isnan(b))  # noqa: E731
    is_daily, is_weekly = close(daily, mase), close(weekly, mase)
    bad = ~(is_daily | is_weekly)
    if bad.any():
        raise RuntimeError(
            f"{int(bad.sum())} of {len(d)} folds: stored MASE is neither MAE / daily scale nor MAE / weekly "
            f"scale, so the training windows are not rebuilt as in the runs. First rows:\n"
            f"{d.loc[bad, ['dataset', 'model', 'horizon', 'weather_scenario', 'fold', 'MAE', 'MASE']].head(10)}")
    d["MASE"] = np.where(is_daily & ~is_weekly, weekly, mase)
    return d
