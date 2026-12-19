"""
Unit tests of the v8 additions: LightGBM / LightGBM_TS (model classes, tuning =
experiment, search space, params lookup), the weekly seasonal naive baseline and
the v7 -> v8 migration (MASE rescaled to the weekly naive). Synthetic data only.

They need lightgbm (and xgboost: the tuning scripts share tune_xgboost.py), but
not torch or tabpfn-time-series: run_experiments (which imports every model
library) is replaced by a stand-in for the tuning scripts, the TabPFN-TS feature
builder by a deterministic function of the timestamps. The two tests that need
the real run_experiments (build_models) are skipped without tabpfn-time-series.

Run: pytest forecasting/testing/test_lightgbm_unit.py
"""
import json
import os
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # forecasting/

pytest.importorskip("lightgbm")

from config_seoul import get_config                                        # noqa: E402
from evaluation.cv import TimeSeriesCV                                     # noqa: E402
from evaluation.metrics import MetricsCalculator as M                      # noqa: E402
from models.base import uses_weather                                       # noqa: E402
import models.lightgbm_models as lgbm                                      # noqa: E402

COVS = ["Temperature", "Humidity", "Wind speed", "Dew point temperature",
        "Solar Radiation", "precipitation_mm", "snow_depth_cm", "Visibility"]


def make_df(n=8760, seed=0):
    """Seoul-like data (as test_pipeline_unit.make_df), weekly pattern included"""
    rng = np.random.default_rng(seed)
    ts = pd.date_range("2017-12-01", periods=n, freq="h")
    df = pd.DataFrame({
        "Date": ts,
        "Rented Bike Count": (500 + 400 * np.sin(2 * np.pi * ts.hour.values / 24)
                              + 150 * (ts.dayofweek.values >= 5) + rng.normal(0, 50, n)).clip(0),
        "Functioning Day": "Yes",
        "Holiday": (rng.random(n) < 0.03).astype(int),
        "Seasons": (ts.month.values % 12) // 3,
    })
    for c in COVS:
        df[c] = rng.normal(size=n)
    df["Solar Radiation"] = df["Solar Radiation"].abs()
    df["precipitation_mm"] = df["precipitation_mm"].clip(0)
    df["snow_depth_cm"] = df["snow_depth_cm"].clip(0)
    return df


@pytest.fixture()
def tuning(monkeypatch):
    """tune_lightgbm / tune_lightgbm_ts with a stand-in run_experiments (no torch)"""
    pytest.importorskip("xgboost")
    pytest.importorskip("optuna")
    rx = types.ModuleType("run_experiments")
    rx.load_and_prepare_data = lambda config: (None, None)
    monkeypatch.setitem(sys.modules, "run_experiments", rx)
    for name in ("models.tuning.tune_xgboost", "models.tuning.tune_xgboost_ts",
                 "models.tuning.tune_lightgbm", "models.tuning.tune_lightgbm_ts"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    import models.tuning.tune_lightgbm as tl
    import models.tuning.tune_lightgbm_ts as tlt
    return tl, tlt


SMALL = {"n_estimators": 30, "num_leaves": 15, "learning_rate": 0.1, "n_jobs": 1}


# --------------------------------------------------------------------- model classes
def test_names_and_flags():
    m, nw, hs = lgbm.LightGBMForecaster(), lgbm.LightGBMForecaster_NoWeather(), lgbm.LightGBMForecaster_HolSeason()
    assert [x.name for x in (m, nw, hs)] == ["LightGBM", "LightGBM_NoWeather", "LightGBM_HolSeason"]
    assert all(x.use_time_features for x in (m, nw, hs))          # XGBoost features: calendar appended
    assert uses_weather(m) and not uses_weather(nw) and not uses_weather(hs)
    assert hs.use_covariates and hs.holiday_season_only
    t, tnw, ths = lgbm.LightGBMTSForecaster(), lgbm.LightGBMTSForecaster_NoWeather(), lgbm.LightGBMTSForecaster_HolSeason()
    assert [x.name for x in (t, tnw, ths)] == ["LightGBM_TS", "LightGBM_TS_NoWeather", "LightGBM_TS_HolSeason"]
    assert all(x.needs_datetime and not x.use_time_features for x in (t, tnw, ths))
    assert uses_weather(t) and not uses_weather(tnw) and not uses_weather(ths)
    p = lgbm.LightGBMForecaster(n_lags=48, num_leaves=7).lgb_params
    assert p["num_leaves"] == 7 and p["random_state"] == 42 and p["deterministic"] and p["verbose"] == -1
    assert lgbm.LightGBMForecaster(n_lags=48).n_lags == 48


def test_lightgbm_recursive_forecast_uses_lags():
    rng = np.random.default_rng(1)
    n, h = 720, 48
    t = np.arange(n + h)
    y = 100 + 50 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 2, n + h)
    X = pd.DataFrame({"hour": t % 24, "temp": rng.normal(size=n + h)})
    m = lgbm.LightGBMForecaster(n_lags=24, **SMALL)
    m.fit(y[:n], X.iloc[:n])
    pred = m.predict(h, X.iloc[n:])
    assert pred.shape == (h,) and np.all(np.isfinite(pred))
    assert m.feature_names[:24] == [f"lag_{i}" for i in range(1, 25)] and m.feature_names[24:] == ["hour", "temp"]
    assert np.mean(np.abs(pred - y[n:])) < 0.3 * np.mean(np.abs(y[n:] - y[:n].mean()))
    m.reset()
    assert m.model is None and not m._is_fitted


def _fake_featurize(context_df, future_df):
    cov = [c for c in context_df.columns if c not in ("item_id", "timestamp", "target")]
    assert cov == [c for c in future_df.columns if c not in ("item_id", "timestamp")]

    def table(df, start):
        T = pd.DataFrame({"running_index": np.arange(start, start + len(df)),
                          "hour": pd.to_datetime(df["timestamp"]).dt.hour.to_numpy()})
        for c in cov:
            T[c] = df[c].to_numpy()
        return T
    return table(context_df, 0), context_df["target"].to_numpy(dtype=float), table(future_df, len(context_df))


def test_lightgbm_ts_direct_fit_and_noweather(monkeypatch):
    # featurize is looked up in the module that defines XGBoostTSForecaster.predict
    seen = {}

    def spy(context_df, future_df):
        seen.setdefault("ctx", []).append(list(context_df.columns))
        return _fake_featurize(context_df, future_df)
    monkeypatch.setitem(lgbm.LightGBMTSForecaster.predict.__globals__, "featurize", spy)
    n, h = 720, 24
    idx = pd.date_range("2018-01-01", periods=n + h, freq="h")
    X = pd.DataFrame({"temp": np.random.default_rng(0).normal(size=n + h), "Holiday": 0.0}, index=idx)
    y = 100 + 50 * np.sin(2 * np.pi * idx.hour.to_numpy() / 24) + 3 * X["temp"].to_numpy()
    m = lgbm.LightGBMTSForecaster(**SMALL)
    m.fit(y[:n], X.iloc[:n])
    pred = m.predict(h, X.iloc[n:])
    assert pred.shape == (h,) and np.all(np.isfinite(pred))
    assert m.feature_names == ["running_index", "hour", "temp", "Holiday"]          # no lag columns
    assert np.mean(np.abs(pred - y[n:])) < 0.5 * np.mean(np.abs(y[n:] - y[:n].mean()))
    nw = lgbm.LightGBMTSForecaster_NoWeather(**SMALL)
    nw.fit(y[:n], X.iloc[:n])
    assert len(nw.predict(h, X.iloc[n:])) == h
    assert seen["ctx"][-1] == ["item_id", "timestamp", "target"]                    # covariates ignored


# --------------------------------------------------------------------- tuning
@pytest.mark.parametrize("scenario", ["clean_only", "no_weather", "holiday_season"])
def test_lightgbm_tuning_equals_experiment(tuning, scenario):
    """tune_lightgbm (no early stopping) and the experiment path (prepare_fold_inputs,
    LightGBMForecaster*) give identical forecasts for the same parameters."""
    tl, _ = tuning
    from fold_runner import prepare_fold_inputs
    from weather.weather_processor import WeatherProcessor

    df = make_df()
    cfg_tune = get_config()
    cfg_tune.weather_covariates = tl.select_covariates(cfg_tune, df, scenario)
    cv = TimeSeriesCV(cfg_tune)
    train_df, test_df = cv.split(df[df["Date"] <= cv.get_cutoff_date(df)], 24)[-1]
    params = lgbm.lgb_params(SMALL)

    captured = {}
    orig = tl.iterative_forecast
    tl.iterative_forecast = lambda *a, **kw: captured.setdefault("pred", orig(*a, **kw))
    try:
        tl.evaluate_params_on_fold(train_df, test_df, cfg_tune, params, 24, 8000, use_early_stopping=False)
    finally:
        tl.iterative_forecast = orig

    cfg_exp = get_config()
    cfg_exp.weather_covariates = COVS + ["Holiday", "Seasons"]          # as after load_and_prepare_data
    cls = {"clean_only": lgbm.LightGBMForecaster, "no_weather": lgbm.LightGBMForecaster_NoWeather,
           "holiday_season": lgbm.LightGBMForecaster_HolSeason}[scenario]
    model = cls(n_lags=24, **SMALL)
    y_train, X_train, _, X_test = prepare_fold_inputs(
        cfg_exp, model, WeatherProcessor(cfg_exp), train_df, test_df, "clean_only", 24, 0)
    model.fit(y_train, X_train)
    pred = model.predict(len(test_df), X_test)
    np.testing.assert_allclose(pred, captured["pred"], rtol=0, atol=1e-9)


def test_search_space_and_final_params(tuning):
    tl, _ = tuning
    import optuna
    trial = optuna.trial.FixedTrial({
        "learning_rate": 0.05, "num_leaves": 31, "max_depth": 6, "min_child_samples": 20,
        "subsample": 0.8, "colsample_bytree": 0.9, "min_split_gain": 1.0, "reg_lambda": 1.0,
        "reg_alpha": 1e-3, "objective": "huber", "huber_alpha": 30.0})      # loss search (L2, L1, Huber)
    p = tl.suggest_params(trial)
    assert p["n_estimators"] == tl.MAX_ESTIMATORS and p["subsample_freq"] == 1   # bagging active
    assert p["objective"] == "huber" and p["alpha"] == 30.0 and p["metric"] == "l1" and p["random_state"] == 42
    f = tl.final_params(trial.params, 123)
    assert f["n_estimators"] == 123 and f["num_leaves"] == 31 and f["subsample_freq"] == 1
    assert f["objective"] == "huber" and f["alpha"] == 30.0 and "huber_alpha" not in f and f["metric"] == "l1"
    assert "early_stopping_rounds" not in f


def test_early_stopping_and_ts_fold_evaluation(tuning, monkeypatch):
    tl, tlt = tuning
    monkeypatch.setattr(sys.modules["models.tuning.tune_xgboost_ts"], "featurize", _fake_featurize)
    df = make_df(n=2000)
    config = get_config()
    config.weather_covariates = ["Temperature", "Holiday"]
    cv = TimeSeriesCV(config)
    splits = cv.split(df, 24)
    df.loc[splits[-1][1].index[:3], "Functioning Day"] = "No"                # imputed test hours
    splits = cv.split(df, 24)
    tab = tlt.build_fold_tables(splits, [len(splits) - 1], config, with_covariates=True)[0]
    assert tab["test_mask"].sum() == 21
    params = lgbm.lgb_params({**SMALL, "n_estimators": 2000, "learning_rate": 0.3})
    mae, rmse, best = tlt.evaluate_params_on_fold(tab, params, use_early_stopping=True)
    assert 1 <= best < 2000 and rmse >= mae > 0                            # early stopping acted
    _, _, fixed = tlt.evaluate_params_on_fold(tab, lgbm.lgb_params(SMALL), use_early_stopping=False)
    assert fixed == 30


def test_ts_trial_is_scored_with_a_refit_on_the_whole_window(tuning, monkeypatch):
    """Methods review R1: early stopping only gives the number of trees; the forecast that scores the trial
    comes from a refit on the whole training window, as in the experiment."""
    tl, tlt = tuning
    monkeypatch.setattr(sys.modules["models.tuning.tune_xgboost_ts"], "featurize", _fake_featurize)
    df = make_df(n=2000)
    config = get_config()
    config.weather_covariates = ["Temperature", "Holiday"]
    splits = TimeSeriesCV(config).split(df, 24)
    tab = tlt.build_fold_tables(splits, [len(splits) - 1], config, with_covariates=True)[0]
    params = lgbm.lgb_params({**SMALL, "n_estimators": 2000, "learning_rate": 0.3})
    mae, rmse, best = tlt.evaluate_params_on_fold(tab, params, use_early_stopping=True)
    mae_fixed, rmse_fixed, _ = tlt.evaluate_params_on_fold(tab, {**params, "n_estimators": best},
                                                           use_early_stopping=False)
    assert (mae, rmse) == pytest.approx((mae_fixed, rmse_fixed), abs=1e-9)
    # ... and not from the early-stopped model, which has not seen the last 15 % of the window
    stale = lgbm.NumpyLGBMRegressor(**params)
    tl.fit_with_early_stopping(stale, tab["train_X"], tab["train_y"])
    stale_pred = stale.predict(tab["test_X"])
    stale_mae = np.mean(np.abs(stale_pred - tab["y_test"])[np.asarray(tab["test_mask"])])
    assert abs(stale_mae - mae) > 1e-6
    assert tl.TRIAL_SCORING == "refit_full_history"


# --------------------------------------------------------------------- weekly naive + v8 registry
def test_weekly_seasonal_naive():
    from models.statistical import SeasonalNaiveForecaster
    y = np.arange(720.0)
    m = SeasonalNaiveForecaster(seasonal_period=168, name="Seasonal_Naive_Weekly")
    m.fit(y)
    pred = m.predict(200)
    np.testing.assert_array_equal(pred[:168], y[-168:])
    np.testing.assert_array_equal(pred[168:], y[-168:-136])
    assert m.name == "Seasonal_Naive_Weekly" and not m.use_covariates
    assert SeasonalNaiveForecaster().name == "Seasonal_Naive"
    cfg = get_config()
    assert cfg.mase_seasonal_period == 168 and cfg.baseline_model == "Seasonal_Naive_Weekly"
    assert cfg.results_version == os.environ.get("RESULTS_VERSION", "run")


def test_v8_registry_and_lightgbm_params_lookup(tmp_path, monkeypatch):
    pytest.importorskip("tabpfn_time_series")      # run_experiments imports every model library
    import run_experiments as rx
    mig = pytest.importorskip("migrate_v7_to_v8")   # older data only (not in the public copy)
    assert rx.WEEKLY_NAIVE_KEY in rx.V8_MODEL_KEYS and set(rx.V8_MODEL_KEYS) <= set(rx.MODEL_KEYS)
    assert len(rx.V8_MODEL_KEYS) == 1 + 3 * 10
    assert not {"lightgbm", "lightgbm_noweather", "lightgbm_holseason"} & set(rx.V8_MODEL_KEYS)  # recursive: not in v8
    # the migrated models are the v8 models v7 already ran
    names = [m.name for m in rx.build_models(get_config(), [k for k in rx.V8_MODEL_KEYS if not k.startswith(
        ("lightgbm", "xgboost", "seasonal"))])]
    assert set(names) <= set(mig.V8_REUSED_MODELS)

    config = get_config()
    monkeypatch.chdir(tmp_path)
    d = tmp_path / "results" / "tuning"
    d.mkdir(parents=True)
    for prefix, scen in [("lightgbm", "clean_only"), ("lightgbm_ts", "no_weather")]:
        p = {"city": "seoul", "scenario": scen, "n_lags": 48, "lgb_params": {"num_leaves": 9},
             "provenance": {"git_commit": "x", "git_dirty": False}}
        (d / f"{prefix}_best_params_seoul_{scen}_720_20261024_100000.json").write_text(json.dumps(p))
    models = rx.build_models(config, ["lightgbm", "lightgbm_ts_noweather", "seasonal_naive_weekly"])
    assert [m.name for m in models] == ["LightGBM", "LightGBM_TS_NoWeather", "Seasonal_Naive_Weekly"]
    assert models[0].n_lags == 48 and models[0].lgb_params["num_leaves"] == 9
    assert models[1].lgb_params["num_leaves"] == 9 and models[2].seasonal_period == 168
    with pytest.raises(ValueError, match="tune_lightgbm"):
        rx.build_models(config, ["lightgbm_holseason"])                    # no params file yet


# --------------------------------------------------------------------- migration v7 -> v8
def test_migration_rescales_mase_to_weekly_naive():
    mig = pytest.importorskip("migrate_v7_to_v8")   # older data only (not in the public copy)
    config = get_config()
    df = make_df()
    df.loc[5000:5010, "Functioning Day"] = "No"
    scales = mig.fold_scales(config, df, [24], 168)
    train_df, _ = TimeSeriesCV(config).split(df, 24, partial_last_fold=True)[3]
    mask = M.observed_mask(train_df, config.functioning_day_col)
    y = train_df[config.target_col].values
    assert scales[(24, 3)] == (M.naive_scale(y, 24, mask), M.naive_scale(y, 168, mask))

    rows = []
    for fold in range(4):
        d, w = scales[(24, fold)]
        for model, mae in [("TabPFN", 30.0 + fold), ("XGBoost", 40.0)]:
            rows.append(dict(dataset="seoul", model=model, horizon=24, weather_scenario="clean_only",
                             fold=fold, MAE=mae, MASE=mae / d))
    rows.append(dict(dataset="seoul", model="XGBoost", horizon=24, weather_scenario="clean_only",
                     fold=4, MAE=np.nan, MASE=np.nan))                       # fully imputed test window
    det = pd.DataFrame(rows)
    new = mig.migrate_detailed(det, {"seoul": scales})
    expected = [r["MAE"] / scales[(24, r["fold"])][1] for _, r in det.iterrows()]
    np.testing.assert_allclose(new["MASE"], expected)
    assert new.drop(columns="MASE").equals(det.drop(columns="MASE"))       # nothing else changes

    agg = det.groupby(mig.KEY, as_index=False).agg(MASE_mean=("MASE", "mean"), MASE_std=("MASE", "std"))
    agg_new = mig.migrate_aggregated(agg, det, new)
    exp = new.groupby(mig.KEY)["MASE"].agg(["mean", "std"])
    np.testing.assert_allclose(agg_new["MASE_mean"], exp["mean"].to_numpy())
    np.testing.assert_allclose(agg_new["MASE_std"], exp["std"].to_numpy())

    broken = det.copy()
    broken.loc[0, "MASE"] *= 1.01                    # stored MASE not reproduced -> nothing written
    with pytest.raises(RuntimeError, match="not rebuilt"):
        mig.migrate_detailed(broken, {"seoul": scales})
