"""
Corrected TabPFN-TS calendar features (models/calendar_fix.py, the _CalFix models):
every hour, weekday and month gets its own sin/cos code (the library's
CalendarFeature maps hour 23 to hour 0, Sunday to Monday, December to January), the
columns are those of the library, and the TabPFN_CalFix models use them.
The feature and registry tests need tabpfn-time-series (skipped without it); the
plumbing tests (which models ask for the corrected features) run without it. Run: pytest forecasting/testing/test_calfix_unit.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # forecasting/



def _frame(ts):
    return pd.DataFrame({"target": 0.0}, index=pd.MultiIndex.from_arrays(
        [["s"] * len(ts), ts], names=["item_id", "timestamp"]))


def test_fixed_calendar_feature_has_no_collisions():
    pytest.importorskip("tabpfn_time_series")
    from models.calendar_fix import FixedCalendarFeature, CALFIX_FEATURES
    from tabpfn_time_series.features import AutoSeasonalFeature, RunningIndexFeature
    from tabpfn_time_series.features.basic_features import CalendarFeature
    ts = pd.date_range("2017-12-25", "2019-01-08", freq="h")
    fixed, orig = FixedCalendarFeature().generate(_frame(ts)), CalendarFeature().generate(_frame(ts))
    assert list(fixed.columns) == list(orig.columns)
    for feat, n in [("hour_of_day", 24), ("day_of_week", 7), ("month_of_year", 12)]:
        codes = lambda t: pd.DataFrame(np.round(t[[f"{feat}_sin", f"{feat}_cos"]].to_numpy(), 9) + 0.0)
        assert len(codes(fixed).drop_duplicates()) == n
        assert len(codes(orig).drop_duplicates()) == n - 1          # the library bug this fixes
    assert [type(g) for g in CALFIX_FEATURES] == [RunningIndexFeature, FixedCalendarFeature, AutoSeasonalFeature]


def test_calfix_models():
    pytest.importorskip("tabpfn_time_series")
    pytest.importorskip("torch")
    import run_experiments as rx
    from models.calendar_fix import CALFIX_FEATURES
    models = rx.build_models(None, ["tabpfn_calfix", "tabpfn_calfix_noweather", "tabpfn_calfix_weatheronly"])
    assert [m.name for m in models] == ["TabPFN_CalFix", "TabPFN_CalFix_NoWeather", "TabPFN_CalFix_WeatherOnly"]
    assert all(m.temporal_features is CALFIX_FEATURES for m in models)
    assert models[2].weather_only and not models[1].use_covariates
    base = rx.build_models(None, ["tabpfn"])[0]
    from tabpfn_time_series.pipeline import TABPFN_TS_DEFAULT_FEATURES
    assert base.temporal_features is TABPFN_TS_DEFAULT_FEATURES and base.name == "TabPFN"   # unchanged


# ------------------------------------------------- plumbing (no tabpfn-time-series needed)
def _data(n=48, h=6):
    idx = pd.date_range("2018-01-01", periods=n + h, freq="h")
    X = pd.DataFrame({"temp": np.arange(n + h, dtype=float)}, index=idx)
    return np.arange(n, dtype=float), X.iloc[:n], X.iloc[n:], h


def _fake_featurize(seen):
    def f(context_df, future_df, calfix=False):
        seen.append(calfix)
        tr = pd.DataFrame({"running_index": np.arange(len(context_df), dtype=float)})
        te = pd.DataFrame({"running_index": np.arange(len(context_df), len(context_df) + len(future_df), dtype=float)})
        return tr, context_df["target"].to_numpy(dtype=float), te
    return f


def test_ts_models_ask_for_corrected_features(monkeypatch):
    pytest.importorskip("xgboost")
    import models.xgboost_ts_model as xts
    seen = []
    monkeypatch.setitem(xts.XGBoostTSForecaster_CalFix.predict.__globals__, "featurize", _fake_featurize(seen))
    y, Xtr, Xte, h = _data()
    classes = [xts.XGBoostTSForecaster_CalFix, xts.XGBoostTSForecaster_CalFix_NoWeather,
               xts.XGBoostTSForecaster_CalFix_WeatherOnly]
    for cls in classes:
        m = cls(n_estimators=5)
        m.fit(y, Xtr)
        assert len(m.predict(h, Xte)) == h and seen[-1] is True, cls
    assert [c().name for c in classes] == ["XGBoost_TS_CalFix", "XGBoost_TS_CalFix_NoWeather",
                                           "XGBoost_TS_CalFix_WeatherOnly"]
    assert not xts.XGBoostTSForecaster_CalFix_NoWeather().use_covariates


def test_calfix_tuning_uses_corrected_features_and_own_files(monkeypatch, tmp_path):
    pytest.importorskip("optuna")
    import types
    rx = types.ModuleType("run_experiments")
    rx.load_and_prepare_data = lambda config: (None, None)
    monkeypatch.setitem(sys.modules, "run_experiments", rx)
    for name in ("models.tuning.xgb_tuning_common", "models.tuning.tune_xgboost_ts"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    import models.tuning.tune_xgboost_ts as txt
    from synthetic_city import get_config
    seen = []
    monkeypatch.setattr(txt, "featurize", _fake_featurize(seen))
    config = get_config()
    config.weather_covariates = []
    n = 800
    df = pd.DataFrame({config.date_col: pd.date_range("2018-01-01", periods=n, freq="h"),
                       config.target_col: np.arange(n, dtype=float), config.functioning_day_col: "Yes"})
    splits = [(df.iloc[:720], df.iloc[720:744])]
    txt.build_fold_tables(splits, [0], config, with_covariates=False)
    assert seen == [True]
    params = {"city": "seoul_2024_2025", "scenario": "clean_only", "window_tag": "2184_h24"}
    assert txt.save_results(params, tmp_path).name.startswith(
        "xgboost_ts_calfix_best_params_seoul_2024_2025_clean_only_2184_h24_")


def test_tabpfn35_table_model_sends_the_shared_feature_table(monkeypatch):
    """TabPFN35T* sends the table of models/ts_features.py to the server, with the corrected encoding in the
    _CalFix models, and only the covariates of its variant."""
    import models.tabpfn3_model as t3
    calls, sent = [], {}

    def feat(context_df, future_df, calfix=False):
        calls.append((calfix, list(context_df.columns)))
        cols = [c for c in context_df.columns if c not in ("item_id", "timestamp", "target")]
        n, h = len(context_df), len(future_df)
        tr = pd.DataFrame({"running_index": np.arange(n, dtype=float), **{c: context_df[c].to_numpy() for c in cols}})
        te = pd.DataFrame({"running_index": np.arange(n, n + h, dtype=float), **{c: future_df[c].to_numpy() for c in cols}})
        sent["table"] = np.vstack([tr.to_numpy(float), te.to_numpy(float)])
        return tr, context_df["target"].to_numpy(dtype=float), te

    def fake_request(arrays, expected_len):
        sent["X"], sent["y"] = arrays["X"].copy(), arrays["y"].copy()
        return np.zeros(expected_len)
    monkeypatch.setattr(t3, "_featurize", feat)
    monkeypatch.setattr(t3._server, "request", fake_request)

    y, Xtr, Xte, h = _data()
    for cls, calfix, name in [(t3.TabPFN35TableForecaster_CalFix, True, "TabPFN35T_CalFix"),
                              (t3.TabPFN35TableForecaster_CalFix_NoWeather, True, "TabPFN35T_CalFix_NoWeather"),
                              (t3.TabPFN35TableForecaster_CalFix_WeatherOnly, True, "TabPFN35T_CalFix_WeatherOnly"),
                              (t3.TabPFN35TableForecaster, False, "TabPFN35T"),
                              (t3.TabPFN35TableForecaster_NoWeather, False, "TabPFN35T_NoWeather")]:
        m = cls()
        m.fit(y, Xtr)
        assert m.predict(h, Xte).shape == (h,) and m.name == name
        assert calls[-1][0] is calfix and ("temp" in calls[-1][1]) is m.use_covariates
        assert np.array_equal(sent["X"], sent["table"])
        assert np.array_equal(sent["y"][:len(y)], y) and np.isnan(sent["y"][len(y):]).all()
