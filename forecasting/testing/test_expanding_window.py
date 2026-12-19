"""Expanding training window (TRAIN_WINDOW=expanding; not used in this paper)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cities import get_config
from data_loading import load_and_prepare_data
from evaluation.cv import TimeSeriesCV
from fold_runner import run_fold
from models.direct_models import (LightGBMDirectForecaster, direct_predict_matrix, direct_predict_table,
                                  direct_training_matrix, direct_training_table)
from models.statistical import SeasonalNaiveForecaster
from weather.weather_processor import WeatherProcessor

CODE = {"git_commit": "test", "git_dirty": True}


@pytest.fixture(scope="module")
def seoul():
    cfg_r = get_config("seoul")
    df, _ = load_and_prepare_data(cfg_r)
    cfg_e = get_config("seoul")
    cfg_e.train_window, cfg_e.results_version = "expanding", "v8exp_test"
    return df, cfg_r, cfg_e


def test_matrix_equals_table():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 500, 900).astype(float)
    X = pd.DataFrame({"a": rng.random(900), "b": np.arange(900.0)})
    T, yt, _, _ = direct_training_table(y, X, 24, 6)
    M, names, ym, _, _ = direct_training_matrix(y, X, 24, 6, dtype=np.float64)
    assert list(T.columns) == names and np.allclose(T.values, M) and np.array_equal(yt, ym)
    P = direct_predict_table(y, X.iloc[:6], 24, 6)
    assert np.allclose(P.values, direct_predict_matrix(y, X.iloc[:6], 24, 6, np.float64))


def test_expanding_needs_own_results_version():
    cfg = get_config("seoul")
    with pytest.raises(ValueError):
        type(cfg)(**{**cfg.__dict__, "train_window": "expanding", "results_version": "v8"})


@pytest.mark.parametrize("h", [6, 48, 168])
def test_splits(seoul, h):
    df, cfg_r, cfg_e = seoul
    sr = TimeSeriesCV(cfg_r).split(df, h, partial_last_fold=True)
    se = TimeSeriesCV(cfg_e).split(df, h, partial_last_fold=True)
    assert len(sr) == len(se) and all(len(tr) == 720 for tr, _ in sr)
    for (tr1, te1), (tr2, te2) in zip(sr, se):
        assert te1.equals(te2)
        assert tr2.iloc[-720:].reset_index(drop=True).equals(tr1.reset_index(drop=True))
    assert se[0][0][cfg_e.date_col].min() == df[cfg_e.date_col].min()


def test_mase_scale_and_forecast_weather_unchanged(seoul):
    df, cfg_r, cfg_e = seoul
    sr = TimeSeriesCV(cfg_r).split(df, 24, partial_last_fold=True)
    se = TimeSeriesCV(cfg_e).split(df, 24, partial_last_fold=True)
    for i in (0, 120, 244):
        mr, _ = run_fold(cfg_r, SeasonalNaiveForecaster(seasonal_period=168, name="S"), WeatherProcessor(cfg_r),
                         *sr[i], "degraded", 24, i, "t", CODE)
        me, _ = run_fold(cfg_e, SeasonalNaiveForecaster(seasonal_period=168, name="S"), WeatherProcessor(cfg_e),
                         *se[i], "degraded", 24, i, "t", CODE)
        assert np.isclose(mr["MASE"], me["MASE"], equal_nan=True)
        wr, we = WeatherProcessor(cfg_r), WeatherProcessor(cfg_e)
        wr.prepare_weather_data(sr[i][0], "degraded", 24, i, "train")
        we.prepare_weather_data(se[i][0], "degraded", 24, i, "train")
        a = wr.prepare_weather_data(sr[i][1], "degraded", 24, i, "test")
        b = we.prepare_weather_data(se[i][1], "degraded", 24, i, "test")
        assert np.allclose(a.values.astype(float), b.values.astype(float), equal_nan=True)


def test_weekly_refit(seoul):
    df, _, cfg_e = seoul
    splits = TimeSeriesCV(cfg_e).split(df, 6, partial_last_fold=True)[:60]   # 360 h
    m = LightGBMDirectForecaster(n_lags=24, n_estimators=20, num_leaves=15)
    m.refit_every = 168
    wp = WeatherProcessor(cfg_e)
    for i, (tr, te) in enumerate(splits):
        run_fold(cfg_e, m, wp, tr, te, "clean_only", 6, i, "t", CODE)
    assert m.n_refits == 3                                   # at +0, +168, +336 h
    # a new run of the same combination starts again with a refit
    run_fold(cfg_e, m, wp, *splits[0], "clean_only", 6, 0, "t", CODE)
    assert m.n_refits == 4


def test_ts_features_use_whole_history():
    """The library cuts the context to 4096 h; the expanding window must not be cut."""
    pytest.importorskip("tabpfn_time_series")
    from models.ts_features import NO_CONTEXT_LIMIT, context_df, featurize, future_df
    from models.lightgbm_models import LightGBMTSForecaster_CalFix
    cfg = get_config("london")
    cfg.train_window, cfg.results_version = "expanding", "v8exp_test"
    df, _ = load_and_prepare_data(cfg)
    tr, te = TimeSeriesCV(cfg).split(df, 24, partial_last_fold=True)[-1]
    assert len(tr) > 4096
    idx_tr = pd.DatetimeIndex(tr[cfg.date_col].values)
    idx_te = pd.DatetimeIndex(te[cfg.date_col].values)
    y = tr[cfg.target_col].values.astype(float)
    train_X, _, _ = featurize(context_df(y, pd.DataFrame(index=idx_tr), False),
                              future_df(pd.DataFrame(index=idx_te), 24, False),
                              calfix=True, max_context_length=NO_CONTEXT_LIMIT)
    assert len(train_X) == len(tr)
    m = LightGBMTSForecaster_CalFix(n_estimators=20)
    m.max_context_length = NO_CONTEXT_LIMIT
    m.fit(y, tr[cfg.weather_covariates].set_axis(idx_tr))
    assert len(m.predict(24, te[cfg.weather_covariates].set_axis(idx_te))) == 24
