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
    models = rx.build_models(None, [k for k in rx.CALFIX_MODEL_KEYS if k.startswith(("tabpfn", "kumo"))])
    assert [m.name for m in models][:3] == ["TabPFN_CalFix", "TabPFN_CalFix_NoWeather", "TabPFN_CalFix_HolSeason"]
    assert not [k for k in rx.CALFIX_MODEL_KEYS if k.startswith("tabpfn3")]
    assert all(m.temporal_features is CALFIX_FEATURES for m in models[:3])
    assert models[2].holiday_season_only and not models[1].use_covariates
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
    pytest.importorskip("lightgbm")
    import models.lightgbm_models as lgbm
    import models.xgboost_ts_model as xts
    seen = []
    monkeypatch.setitem(xts.XGBoostTSForecaster.predict.__globals__, "featurize", _fake_featurize(seen))
    y, Xtr, Xte, h = _data()
    cases = [(lgbm.LightGBMTSForecaster, False), (lgbm.LightGBMTSForecaster_CalFix, True),
             (lgbm.LightGBMTSForecaster_CalFix_NoWeather, True), (lgbm.LightGBMTSForecaster_CalFix_HolSeason, True)]
    for cls, expected in cases:
        m = cls(n_estimators=5, verbose=-1)
        m.fit(y, Xtr)
        assert len(m.predict(h, Xte)) == h and seen[-1] is expected, cls
    names = [c().name for c in (xts.XGBoostTSForecaster_CalFix, xts.XGBoostTSForecaster_CalFix_NoWeather,
                                xts.XGBoostTSForecaster_CalFix_HolSeason, lgbm.LightGBMTSForecaster_CalFix_HolSeason)]
    assert names == ["XGBoost_TS_CalFix", "XGBoost_TS_CalFix_NoWeather", "XGBoost_TS_CalFix_HolSeason",
                     "LightGBM_TS_CalFix_HolSeason"]
    assert xts.XGBoostTSForecaster_CalFix_HolSeason.holiday_season_only
    assert not xts.XGBoostTSForecaster_CalFix_NoWeather()._with_covariates


def test_kumo_models_ask_for_corrected_features(monkeypatch):
    import models.kumo_model as km
    seen = []

    def stop(context_df, future_df, calfix=False):
        seen.append(calfix)
        raise RuntimeError("stop")
    monkeypatch.setattr(km, "_featurize", stop)
    y, Xtr, Xte, h = _data()
    for cls, expected in [(km.KumoForecaster, False), (km.KumoForecaster_NoWeather, False),
                          (km.KumoForecaster_CalFix, True), (km.KumoForecaster_CalFix_NoWeather, True),
                          (km.KumoForecaster_CalFix_HolSeason, True)]:
        m = cls("small")
        m.fit(y, Xtr)
        with pytest.raises(RuntimeError, match="stop"):
            m.predict(h, Xte)
        assert seen[-1] is expected, cls
    assert [c("large").name for c in (km.KumoForecaster_CalFix, km.KumoForecaster_CalFix_NoWeather,
                                      km.KumoForecaster_CalFix_HolSeason)] == [
        "Kumo_Large_CalFix", "Kumo_Large_CalFix_NoWeather", "Kumo_Large_CalFix_HolSeason"]
    assert not km.KumoForecaster_CalFix_NoWeather("small").use_covariates


def test_tabpfn3_has_no_calfix_variant():
    """TabPFN-TS-3 is fine-tuned on the library's encoding: no corrected variant."""
    import models.tabpfn3_model as t3
    assert not [n for n in dir(t3) if "CalFix" in n and not n.startswith("TabPFN35")]   # TabPFN-3.5 has both encodings


def test_calfix_tuning_uses_corrected_features_and_own_files(monkeypatch, tmp_path):
    pytest.importorskip("lightgbm")
    pytest.importorskip("optuna")
    import types
    rx = types.ModuleType("run_experiments")
    rx.load_and_prepare_data = lambda config: (None, None)
    monkeypatch.setitem(sys.modules, "run_experiments", rx)
    for name in ("models.tuning.tune_xgboost", "models.tuning.tune_xgboost_ts", "models.tuning.tune_lightgbm",
                 "models.tuning.tune_lightgbm_ts"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    import models.tuning.tune_xgboost_ts as txt
    import models.tuning.tune_lightgbm_ts as tlt
    from config_seoul import get_config
    seen = []
    monkeypatch.setattr(txt, "featurize", _fake_featurize(seen))
    config = get_config()
    config.weather_covariates = []
    n = 800
    df = pd.DataFrame({config.date_col: pd.date_range("2018-01-01", periods=n, freq="h"),
                       config.target_col: np.arange(n, dtype=float), config.functioning_day_col: "Yes"})
    splits = [(df.iloc[:720], df.iloc[720:744])]
    txt.build_fold_tables(splits, [0], config, with_covariates=False)
    txt.build_fold_tables(splits, [0], config, with_covariates=False, calfix=True)
    assert seen == [False, True]
    assert txt.model_name("no_weather", True) == "XGBoost_TS_CalFix_NoWeather"
    assert tlt.model_name("holiday_season", True) == "LightGBM_TS_CalFix_HolSeason"
    assert tlt.model_name("clean_only", False) == "LightGBM_TS"
    base = {"city": "seoul", "scenario": "clean_only", "n_train_samples": 720}
    assert txt.save_results({**base, "calfix": True}, tmp_path).name.startswith("xgboost_ts_calfix_best_params_seoul_clean_only_720_")
    assert tlt.save_results({**base, "calfix": False}, tmp_path).name.startswith("lightgbm_ts_best_params_seoul_clean_only_720_")


def test_tabpfn35_table_gets_the_table_of_kumo(monkeypatch):
    """Main TabPFN-TS of another study (TabPFN35T*): TabPFN-3.5 gets exactly the feature table that Kumo-TS gets
    (same featurize call, same matrix and target), with the corrected encoding in the _CalFix models."""
    import models.kumo_model as km
    import models.tabpfn3_model as t3

    calls = {"kumo": [], "tabpfn": []}

    def feat(tag):
        def f(context_df, future_df, calfix=False, max_context_length=None):
            calls[tag].append((calfix, max_context_length, list(context_df.columns), list(future_df.columns)))
            tr = pd.DataFrame({"running_index": np.arange(len(context_df), dtype=float),
                               **{c: context_df[c].to_numpy(dtype=float) for c in context_df.columns
                                  if c not in ("item_id", "timestamp", "target")}})
            te = pd.DataFrame({"running_index": np.arange(len(context_df), len(context_df) + len(future_df), dtype=float),
                               **{c: future_df[c].to_numpy(dtype=float) for c in future_df.columns
                                  if c not in ("item_id", "timestamp")}})
            return tr, context_df["target"].to_numpy(dtype=float), te
        return f
    monkeypatch.setattr(km, "_featurize", feat("kumo"))
    monkeypatch.setattr(t3, "_featurize", feat("tabpfn"))

    sent = {}

    class FakeKumoProc:
        pass

    def fake_request(arrays, expected_len):
        sent["tabpfn"] = (arrays["X"].copy(), arrays["y"].copy())
        return np.zeros(expected_len)
    monkeypatch.setattr(t3._server35_table, "request", fake_request)

    def fake_savez(path, X, y):
        sent["kumo"] = (X.copy(), y.copy())
        raise RuntimeError("stop")
    monkeypatch.setattr(km.np, "savez", fake_savez)
    monkeypatch.setattr(km, "_server", lambda size: object())

    y, Xtr, Xte, h = _data()
    for t_cls, k_cls in [(t3.TabPFN35TableForecaster_CalFix, km.KumoForecaster_CalFix),
                         (t3.TabPFN35TableForecaster_CalFix_NoWeather, km.KumoForecaster_CalFix_NoWeather),
                         (t3.TabPFN35TableForecaster_CalFix_HolSeason, km.KumoForecaster_CalFix_HolSeason),
                         (t3.TabPFN35TableForecaster, km.KumoForecaster)]:
        t, k = t_cls(), k_cls("large")
        for m in (t, k):
            m.max_context_length = 10**9           # as build_models sets it in an expanding run
            m.fit(y, Xtr)
        assert t.predict(h, Xte).shape == (h,)
        with pytest.raises(RuntimeError, match="stop"):
            k.predict(h, Xte)
        assert calls["tabpfn"][-1] == calls["kumo"][-1]                     # same featurize call
        assert calls["tabpfn"][-1][0] is t.calfix
        for a, b in zip(sent["tabpfn"], sent["kumo"]):                     # same matrix, same target
            assert np.array_equal(a, b, equal_nan=True)
        assert (t.use_covariates, getattr(t, "holiday_season_only", False)) == \
               (k.use_covariates, getattr(k, "holiday_season_only", False))
    names = [c().name for c in (t3.TabPFN35TableForecaster_CalFix, t3.TabPFN35TableForecaster_CalFix_NoWeather,
                                t3.TabPFN35TableForecaster_CalFix_HolSeason, t3.TabPFN35TableForecaster,
                                t3.TabPFN35TableForecaster_NoWeather, t3.TabPFN35TableForecaster_HolSeason)]
    assert names == ["TabPFN35T_CalFix", "TabPFN35T_CalFix_NoWeather", "TabPFN35T_CalFix_HolSeason",
                     "TabPFN35T", "TabPFN35T_NoWeather", "TabPFN35T_HolSeason"]
