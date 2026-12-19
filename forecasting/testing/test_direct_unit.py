"""
Unit tests of the direct multi-step XGBoost / LightGBM (v8, models/direct_models.py,
tune_direct.py): the (origin, lead) table uses only lags known at the origin and the
covariates of the target hour, the forecast is one prediction of all hours, the
early-stopping split has no target in both parts, and tuning = experiment.
Synthetic data; run_experiments is replaced by a stand-in (no torch needed).

Run: pytest forecasting/testing/test_direct_unit.py
"""
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # forecasting/

pytest.importorskip("lightgbm")
pytest.importorskip("xgboost")

from config_seoul import get_config                                        # noqa: E402
from evaluation.cv import TimeSeriesCV                                     # noqa: E402
from models.base import uses_weather                                       # noqa: E402
import models.direct_models as dm                                          # noqa: E402
from test_lightgbm_unit import COVS, make_df                               # noqa: E402

SMALL = {"n_estimators": 30, "learning_rate": 0.1, "n_jobs": 1}


def test_training_table_has_no_leakage():
    y = np.arange(100.0)                     # y[t] = t: every value says where it comes from
    X = pd.DataFrame({"x": np.arange(100.0) + 1000})
    feats, target, origins, targets = dm.direct_training_table(y, X, n_lags=5, horizon=3)
    assert list(feats.columns) == ["lag_1", "lag_2", "lag_3", "lag_4", "lag_5", "x", "lead"]
    np.testing.assert_array_equal(feats["lag_1"], origins)                  # lag_1 = y at the origin
    np.testing.assert_array_equal(feats["lag_5"], origins - 4)
    assert (feats[[f"lag_{i}" for i in range(1, 6)]].to_numpy() <= origins[:, None]).all()
    np.testing.assert_array_equal(targets, origins + feats["lead"])
    np.testing.assert_array_equal(target, targets)                          # target = y[t+h]
    np.testing.assert_array_equal(feats["x"], targets + 1000)               # covariates of the target hour
    assert set(feats["lead"]) == {1, 2, 3} and origins.min() == 4 and targets.max() == 99
    assert len(feats) == sum(100 - 4 - h for h in (1, 2, 3))


def test_predict_table_uses_origin_lags_for_all_leads():
    y = np.arange(50.0)
    Xf = pd.DataFrame({"x": [7.0, 8.0, 9.0, 10.0]})
    t = dm.direct_predict_table(y, Xf, n_lags=3, horizon=4)
    assert (t["lag_1"] == 49).all() and (t["lag_3"] == 47).all()             # no predictions fed back
    assert list(t["lead"]) == [1, 2, 3, 4] and list(t["x"]) == [7, 8, 9, 10]
    with pytest.raises(ValueError):
        dm.direct_predict_table(y, Xf, n_lags=3, horizon=5)                  # too few future rows


@pytest.mark.parametrize("cls", [dm.XGBoostDirectForecaster, dm.LightGBMDirectForecaster])
def test_direct_forecast_and_names(cls):
    rng = np.random.default_rng(0)
    n, h = 720, 48
    t = np.arange(n + h)
    y = 100 + 50 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 2, n + h)
    X = pd.DataFrame({"hour": t % 24})
    m = cls(n_lags=24, **SMALL)
    m.fit(y[:n], X.iloc[:n])
    pred = m.predict(h, X.iloc[n:])
    assert pred.shape == (h,) and np.all(np.isfinite(pred))
    assert np.mean(np.abs(pred - y[n:])) < 0.3 * np.mean(np.abs(y[n:] - y[:n].mean()))
    assert m.feature_names[-1] == "lead" and m.use_time_features and uses_weather(m)
    m.reset()
    assert m.model is None and not m._is_fitted


def test_variant_names_and_flags():
    names = [c().name for c in (dm.XGBoostDirectForecaster, dm.XGBoostDirectForecaster_NoWeather,
                                dm.XGBoostDirectForecaster_HolSeason, dm.LightGBMDirectForecaster,
                                dm.LightGBMDirectForecaster_NoWeather, dm.LightGBMDirectForecaster_HolSeason)]
    assert names == ["XGBoost_Direct", "XGBoost_Direct_NoWeather", "XGBoost_Direct_HolSeason",
                     "LightGBM_Direct", "LightGBM_Direct_NoWeather", "LightGBM_Direct_HolSeason"]
    assert not uses_weather(dm.XGBoostDirectForecaster_NoWeather())
    hs = dm.LightGBMDirectForecaster_HolSeason()
    assert hs.use_covariates and hs.holiday_season_only and not uses_weather(hs)
    assert dm.LightGBMDirectForecaster(num_leaves=7).params["num_leaves"] == 7
    assert dm.XGBoostDirectForecaster(max_depth=3).params["max_depth"] == 3


@pytest.fixture()
def tuning(monkeypatch):
    pytest.importorskip("optuna")
    rx = types.ModuleType("run_experiments")
    rx.load_and_prepare_data = lambda config: (None, None)
    monkeypatch.setitem(sys.modules, "run_experiments", rx)
    for name in ("models.tuning.tune_xgboost", "models.tuning.tune_lightgbm", "models.tuning.tune_direct"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    import models.tuning.tune_direct as td
    return td


def test_early_stopping_split_has_no_shared_targets(tuning, monkeypatch):
    td = tuning
    seen = {}
    orig = td.direct_training_table

    def spy(*a, **kw):
        out = orig(*a, **kw)
        seen["table"] = out
        return out
    monkeypatch.setattr(td, "direct_training_table", spy)
    y = 100 + 10 * np.sin(np.arange(720) * 2 * np.pi / 24)
    X = pd.DataFrame({"hour": np.arange(720) % 24})
    for lib, params in [("xgboost", {**SMALL, "n_estimators": 500, "early_stopping_rounds": 10}),
                        ("lightgbm", dm.lgb_params({**SMALL, "n_estimators": 500}))]:
        model, best = td.fit_early_stopping(lib, params, y, X, n_lags=24, horizon=24)
        assert 1 <= best <= 500
    _, _, origins, targets = seen["table"]
    split = 720 - max(td.MIN_EVAL_SIZE, int(720 * td.EVAL_FRAC))
    fit_targets, es_targets = set(targets[targets < split]), set(targets[origins >= split])
    assert fit_targets and es_targets and not fit_targets & es_targets


@pytest.mark.parametrize("library", ["xgboost", "lightgbm"])
@pytest.mark.parametrize("scenario", ["clean_only", "no_weather", "holiday_season"])
def test_direct_tuning_equals_experiment(tuning, library, scenario):
    td = tuning
    from fold_runner import prepare_fold_inputs
    from weather.weather_processor import WeatherProcessor

    df = make_df()
    cfg_tune = get_config()
    cfg_tune.weather_covariates = td.select_covariates(cfg_tune, df, scenario)
    cv = TimeSeriesCV(cfg_tune)
    train_df, test_df = cv.split(df[df["Date"] <= cv.get_cutoff_date(df)], 24)[-1]
    params = dict(SMALL) if library == "xgboost" else dm.lgb_params(SMALL)
    fold = td.fold_inputs(train_df, test_df, cfg_tune)
    mae_tune, _, _ = td.evaluate_params_on_fold(fold, library, params, 24, use_early_stopping=False)

    cfg_exp = get_config()
    cfg_exp.weather_covariates = COVS + ["Holiday", "Seasons"]          # as after load_and_prepare_data
    prefix = "XGBoost" if library == "xgboost" else "LightGBM"
    suffix = {"clean_only": "", "no_weather": "_NoWeather", "holiday_season": "_HolSeason"}[scenario]
    cls = getattr(dm, f"{prefix}DirectForecaster{suffix}")
    model = cls(n_lags=24, **params)
    y_train, X_train, y_test, X_test = prepare_fold_inputs(
        cfg_exp, model, WeatherProcessor(cfg_exp), train_df, test_df, "clean_only", 24, 0)
    assert list(X_train.columns) == list(fold["X_train"].columns)            # same inputs
    model.fit(y_train, X_train)
    pred = model.predict(len(test_df), X_test)
    assert np.mean(np.abs(pred - y_test)) == pytest.approx(mae_tune, abs=1e-9)


@pytest.mark.parametrize("library", ["xgboost", "lightgbm"])
@pytest.mark.parametrize("refit_every", [0, 168])
def test_trial_is_scored_with_a_refit_on_the_whole_window(tuning, library, refit_every):
    """Methods review R1: early stopping only gives the number of trees; the forecast that scores the trial
    comes from a refit on all rows of the training window = the experiment's model with that number."""
    td = tuning
    df = make_df()
    cfg = get_config()
    cfg.weather_covariates = td.select_covariates(cfg, df, "no_weather")
    cv = TimeSeriesCV(cfg)
    train_df, test_df = cv.split(df[df["Date"] <= cv.get_cutoff_date(df)], 24)[-1]
    fold = td.fold_inputs(train_df, test_df, cfg)
    if library == "xgboost":
        params = {**SMALL, "n_estimators": 500, "learning_rate": 0.3, "early_stopping_rounds": 10}
        fixed = lambda n: {**SMALL, "learning_rate": 0.3, "n_estimators": n}            # noqa: E731
    else:
        params = dm.lgb_params({**SMALL, "n_estimators": 500, "learning_rate": 0.3})
        fixed = lambda n: {**params, "n_estimators": n}                                 # noqa: E731
    if refit_every:      # expanding window: float32 matrix, refit every 168 h
        res, iters = td.evaluate_folds_refit_every([fold], library, params, 24, refit_every, True)
        res_fixed, _ = td.evaluate_folds_refit_every([fold], library, fixed(iters[0]), 24, refit_every, False)
        mae, mae_fixed, best = res[0][0], res_fixed[0][0], iters[0]
    else:
        mae, _, best = td.evaluate_params_on_fold(fold, library, params, 24, use_early_stopping=True)
        mae_fixed, _, _ = td.evaluate_params_on_fold(fold, library, fixed(best), 24, use_early_stopping=False)
    assert 1 <= best < 500
    assert mae == pytest.approx(mae_fixed, abs=1e-9)
    # the early-stopped model itself (no refit) gives another forecast
    stale, _ = td.fit_early_stopping(library, params, fold["y_train"], fold["X_train"], 24, 24)
    stale_pred = np.asarray(stale.predict(td.direct_predict_table(fold["y_train"], fold["X_test"], 24, 24)), dtype=float)
    assert abs(np.mean(np.abs(stale_pred - fold["y_test"])) - mae) > 1e-6
