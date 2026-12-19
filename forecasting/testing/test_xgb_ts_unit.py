"""
Unit tests of XGBoost_TS (XGBoost on the TabPFN-TS feature table): the model
class, the fold tables / fold evaluation of tune_xgboost_ts.py and the params
lookup of run_experiments.build_models. They run without xgboost, optuna and
tabpfn-time-series: xgboost is replaced by a small stand-in (a sklearn
regressor with the same fit/predict/best_iteration interface) and the TabPFN-TS
feature builder by a deterministic function of the timestamps. What they test is
what is ours: which rows go to the fit and which to the prediction, that no
lagged demand and no target of the forecast hours is used, that the NoWeather
variant gets no covariates, scoring masks, names and the params-file lookup.

The one test that needs the real tabpfn-time-series (feature construction) is
skipped when it is not installed.

Run: pytest forecasting/testing/test_xgb_ts_unit.py
"""
import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


class _FakeXGBRegressor:
    """interface of xgboost.XGBRegressor used here, on top of sklearn"""
    def __init__(self, **params):
        from sklearn.ensemble import GradientBoostingRegressor
        self.params = params
        self._m = GradientBoostingRegressor(n_estimators=20, random_state=0)
        self.best_iteration = 7

    def fit(self, X, y, eval_set=None, verbose=False):
        self._m.fit(np.asarray(X, dtype=float), np.asarray(y, dtype=float))
        return self

    def predict(self, X):
        return self._m.predict(np.asarray(X, dtype=float))


@pytest.fixture()
def fake_xgboost(monkeypatch):
    pytest.importorskip("sklearn")
    mod = types.ModuleType("xgboost")
    mod.XGBRegressor = _FakeXGBRegressor
    monkeypatch.setitem(sys.modules, "xgboost", mod)
    sys.modules.pop("models.xgboost_ts_model", None)
    import models.xgboost_ts_model as m
    monkeypatch.setattr(m.xgb, "XGBRegressor", _FakeXGBRegressor)
    return m


def fake_featurize(context_df, future_df):
    """running index + hour + the covariates, as the real feature table is built (no target in the test rows)"""
    cov = [c for c in context_df.columns if c not in ("item_id", "timestamp", "target")]
    assert cov == [c for c in future_df.columns if c not in ("item_id", "timestamp")]
    n = len(context_df)

    def table(df, start):
        T = pd.DataFrame({"running_index": np.arange(start, start + len(df)),
                          "hour": pd.to_datetime(df["timestamp"]).dt.hour.to_numpy()})
        for c in cov:
            T[c] = df[c].to_numpy()
        return T
    return table(context_df, 0), context_df["target"].to_numpy(dtype=float), table(future_df, n)


def _data(n=720, h=24):
    idx = pd.date_range("2018-01-01", periods=n + h, freq="h")
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"temp": rng.normal(size=n + h), "holiday": 0.0}, index=idx)
    hour = idx.hour.to_numpy()
    y = 100 + 50 * np.sin(2 * np.pi * hour / 24) + 3 * X["temp"].to_numpy()
    return y[:n], y[n:], X.iloc[:n], X.iloc[n:], h


def test_with_weather_predicts_direct_from_the_feature_table(fake_xgboost, monkeypatch):
    m = fake_xgboost
    seen = {}

    def spy(context_df, future_df):
        out = fake_featurize(context_df, future_df)
        seen["train_cols"] = list(out[0].columns)
        seen["n_train"], seen["n_test"] = len(out[0]), len(out[2])
        return out
    monkeypatch.setattr(m, "featurize", spy)
    y, truth, Xtr, Xte, h = _data()
    model = m.XGBoostTSForecaster(max_depth=3)
    model.fit(y, Xtr)
    pred = model.predict(h, Xte)
    assert len(pred) == h and np.all(np.isfinite(pred))
    assert seen["train_cols"] == ["running_index", "hour", "temp", "holiday"]     # no lag columns
    assert (seen["n_train"], seen["n_test"]) == (720, 24)
    assert np.mean(np.abs(pred - truth)) < 0.5 * np.mean(np.abs(y.mean() - truth))   # it uses the features
    assert model.name == "XGBoost_TS" and model.use_covariates and model.needs_datetime
    assert not model.use_time_features
    assert model.xgb_params["max_depth"] == 3 and model.xgb_params["random_state"] == 42


def test_noweather_gets_no_covariates(fake_xgboost, monkeypatch):
    m = fake_xgboost
    cols = {}

    def spy(context_df, future_df):
        cols["ctx"] = list(context_df.columns)
        cols["fut"] = list(future_df.columns)
        return fake_featurize(context_df, future_df)
    monkeypatch.setattr(m, "featurize", spy)
    y, truth, Xtr, Xte, h = _data()
    model = m.XGBoostTSForecaster_NoWeather()
    model.fit(y, Xtr)                       # X_train still has the weather columns: they must be ignored
    pred = model.predict(h, Xte)
    assert cols["ctx"] == ["item_id", "timestamp", "target"] and cols["fut"] == ["item_id", "timestamp"]
    assert len(pred) == h
    assert model.name == "XGBoost_TS_NoWeather" and not model.use_covariates


def test_partial_horizon_and_errors(fake_xgboost, monkeypatch):
    m = fake_xgboost
    monkeypatch.setattr(m, "featurize", fake_featurize)
    y, truth, Xtr, Xte, h = _data(h=48)
    model = m.XGBoostTSForecaster()
    model.fit(y, Xtr)
    assert len(model.predict(30, Xte)) == 30
    with pytest.raises(RuntimeError):
        m.XGBoostTSForecaster().predict(h, Xte)                      # not fitted
    with pytest.raises(ValueError):
        m.XGBoostTSForecaster().fit(y, Xtr.reset_index(drop=True))   # no DatetimeIndex
    bad = y.copy(); bad[5] = np.nan
    with pytest.raises(ValueError):
        m.XGBoostTSForecaster().fit(bad, Xtr)
    model.reset()
    assert not model._is_fitted and model.model is None


def test_real_feature_table_has_no_lags_and_matches_tabpfn_ts():
    pytest.importorskip("tabpfn_time_series")
    from models.ts_features import context_df, featurize, future_df
    y, truth, Xtr, Xte, h = _data()
    train_X, train_y, test_X = featurize(context_df(y, Xtr, True), future_df(Xte, h, True))
    assert len(train_X) == 720 and len(test_X) == h and list(train_X.columns) == list(test_X.columns)
    assert {"temp", "holiday"} <= set(train_X.columns)
    assert not any(c.startswith("lag") for c in train_X.columns)
    np.testing.assert_allclose(train_y, y)


# --------------------------------------------------------------------- tuning script
@pytest.fixture()
def tuning(fake_xgboost, monkeypatch):
    """tune_xgboost_ts with stand-ins for optuna, run_experiments and tune_xgboost (heavy imports)"""
    optuna = types.ModuleType("optuna")
    optuna.logging = types.SimpleNamespace(set_verbosity=lambda *_: None, WARNING=0)
    monkeypatch.setitem(sys.modules, "optuna", optuna)
    rx = types.ModuleType("run_experiments")
    rx.load_and_prepare_data = lambda config: (None, None)
    monkeypatch.setitem(sys.modules, "run_experiments", rx)
    tx = types.ModuleType("models.tuning.tune_xgboost")
    tx.EARLY_STOPPING_ROUNDS, tx.EVAL_FRAC, tx.MAX_ESTIMATORS, tx.MIN_EVAL_SIZE = 50, 0.15, 3000, 24
    tx.select_covariates = lambda config, df, scenario: [] if scenario == "no_weather" else ["temp", "holiday"]
    monkeypatch.setitem(sys.modules, "models.tuning.tune_xgboost", tx)
    sys.modules.pop("models.tuning.tune_xgboost_ts", None)
    import models.tuning.tune_xgboost_ts as t
    monkeypatch.setattr(t, "featurize", fake_featurize)
    return t


def _fold(config, n=720, h=24, imputed=()):
    idx = pd.date_range("2018-01-01", periods=n + h, freq="h")
    y, truth, Xtr, Xte, _ = _data(n, h)
    df = pd.DataFrame({config.date_col: idx, config.target_col: np.concatenate([y, truth]),
                       "temp": np.concatenate([Xtr["temp"], Xte["temp"]]), "holiday": 0.0,
                       "Functioning Day": "Yes"})
    for i in imputed:
        df.loc[n + i, "Functioning Day"] = "No"
    return df.iloc[:n], df.iloc[n:]


def test_fold_tables_and_evaluation(tuning):
    t = tuning
    from config import ForecastConfig
    config = ForecastConfig()
    config.date_col, config.target_col, config.functioning_day_col = "date", "y", "Functioning Day"
    config.weather_covariates = ["temp", "holiday"]
    tr, te = _fold(config, imputed=(0, 1, 2))
    tables = t.build_fold_tables([(tr, te)], [0], config, with_covariates=True)
    tab = tables[0]
    assert list(tab["train_X"].columns) == ["running_index", "hour", "temp", "holiday"]
    assert list(tab["test_X"].columns) == list(tab["train_X"].columns)
    assert len(tab["train_X"]) == 720 and len(tab["test_X"]) == 24
    assert tab["test_mask"].sum() == 21 and tab["train_mask"].all()          # imputed hours not scored
    mae, rmse, best = t.evaluate_params_on_fold(tab, {"n_estimators": 10}, use_early_stopping=True)
    assert best == 8 and mae < 30 and rmse >= mae                           # fake best_iteration 7 + 1
    mae2, _, best2 = t.evaluate_params_on_fold(tab, {"n_estimators": 10}, use_early_stopping=False)
    assert best2 == 10

    nw = t.build_fold_tables([(tr, te)], [0], config, with_covariates=False)[0]
    assert list(nw["train_X"].columns) == ["running_index", "hour"]


# --------------------------------------------------------------------- params lookup
def test_params_lookup_newest_file_and_checks(fake_xgboost, tmp_path, monkeypatch):
    pytest.importorskip("tabpfn_time_series")      # run_experiments imports every model library
    import run_experiments as rx
    from config import ForecastConfig
    config = ForecastConfig(); config.dataset_name = "seoul"; config.n_train_samples = 720
    monkeypatch.chdir(tmp_path)
    tuning_dir = tmp_path / "results" / "tuning"; tuning_dir.mkdir(parents=True)

    def write(name, city="seoul", scenario="clean_only", prov=True, depth=3):
        d = {"city": city, "scenario": scenario, "xgb_params": {"max_depth": depth}}
        if prov:
            d["provenance"] = {"git_commit": "x", "git_dirty": False}
        (tuning_dir / name).write_text(json.dumps(d))

    with pytest.raises(ValueError, match="tune_xgboost_ts"):
        rx._xgb_ts_params(config, "clean_only")
    write("xgboost_ts_best_params_seoul_clean_only_720_20261010_100000.json", depth=3)
    write("xgboost_ts_best_params_seoul_clean_only_720_20261011_100000.json", depth=5)
    assert rx._xgb_ts_params(config, "clean_only")["xgb_params"]["max_depth"] == 5       # newest
    write("xgboost_ts_best_params_seoul_no_weather_720_20261010_100000.json", scenario="clean_only")
    with pytest.raises(ValueError, match="not 'seoul', 'no_weather'"):
        rx._xgb_ts_params(config, "no_weather")                                          # wrong scenario inside
    write("xgboost_ts_best_params_seoul_no_weather_720_20261012_100000.json", scenario="no_weather", prov=False)
    with pytest.raises(ValueError, match="provenance"):
        rx._xgb_ts_params(config, "no_weather")
