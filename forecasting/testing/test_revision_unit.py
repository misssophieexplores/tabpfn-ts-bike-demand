"""
Unit tests of the run protocol of the paper (PROTOCOL=paper1r):
- weather-only variants: inputs = the weather columns without holiday and season, the SAME (degraded)
  weather as the full variant, never skipped in the degraded scenarios
- tuning at each horizon: the folds lie in the same 90-day tuning period, end before the evaluation
  period; 24 h = the folds of the 24-h tuning; 6 h one window per day with rotating start hour
- repetitions: degradation seeds differ between repetitions and never collide across cities,
  horizons and folds; PROTOCOL=paper1r settings and checks
- params lookup per horizon (file names, checks), model seeds, merged checkpoints of parallel processes

Run: pytest forecasting/testing/test_revision_unit.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))                      # forecasting/

import config as config_module  # noqa: E402
import config_seoul  # noqa: E402
from evaluation.cv import TimeSeriesCV  # noqa: E402
from fold_runner import prepare_fold_inputs  # noqa: E402
from models.base import BaseForecaster, uses_weather  # noqa: E402
from weather.weather_processor import WeatherProcessor, city_seed_term  # noqa: E402


def seoul_df(n=8760, seed=0):
    """Synthetic Seoul data as after load_and_prepare_data (holiday 0/1, season 0-3)"""
    rng = np.random.default_rng(seed)
    ts = pd.date_range("2017-12-01", periods=n, freq="h")
    df = pd.DataFrame({
        "Date": ts,
        "Rented Bike Count": (500 + 400 * np.sin(2 * np.pi * ts.hour.values / 24)
                              + rng.normal(0, 50, n)).clip(0),
        "Functioning Day": "Yes",
        "Holiday": (rng.random(n) < 0.03).astype(int),
        "Seasons": ((ts.month.values - 3) % 12) // 3,
    })
    for c in ["Temperature", "Humidity", "Wind speed", "Dew point temperature", "Solar Radiation",
              "precipitation_mm", "snow_depth_cm", "Visibility"]:
        df[c] = np.abs(rng.normal(size=n))
    return df


def _split(config, df, h=24, which=-1):
    cv = TimeSeriesCV(config)
    return cv.split(df, h, partial_last_fold=True)[which]


WEATHER = ["Temperature", "Humidity", "Wind speed", "Solar Radiation", "precipitation_mm",
           "snow_depth_cm", "Visibility"]


def _rx():
    pytest.importorskip("wandb")
    pytest.importorskip("tabpfn_time_series")
    import run_experiments as rx
    return rx


class _Model(BaseForecaster):
    needs_datetime = True

    def __init__(self, weather_only=False):
        super().__init__("X", use_covariates=True)
        self.weather_only = weather_only

    def fit(self, y_train, X_train=None):
        pass

    def predict(self, horizon, X_future=None):
        return np.zeros(horizon)


# ----------------------------------------------------------------------------- weather only
@pytest.mark.parametrize("scenario", ["clean_only", "degraded", "degraded_x200"])
def test_weather_only_gets_the_weather_of_the_full_variant(scenario):
    config = config_seoul.get_config()
    df = seoul_df()
    train_df, test_df = _split(config, df, h=24, which=-5)
    wp = WeatherProcessor(config)
    _, X_tr_full, _, X_te_full = prepare_fold_inputs(config, _Model(), wp, train_df, test_df, scenario, 24, 3)
    hash_full = wp.last_test_hash
    _, X_tr, _, X_te = prepare_fold_inputs(config, _Model(weather_only=True), wp, train_df, test_df, scenario, 24, 3)
    assert list(X_tr.columns) == WEATHER == list(X_te.columns)
    pd.testing.assert_frame_equal(X_tr, X_tr_full[WEATHER])
    pd.testing.assert_frame_equal(X_te, X_te_full[WEATHER])          # same simulated forecast weather
    assert wp.last_test_hash == hash_full                             # same fingerprint
    if scenario != "clean_only":
        assert not np.allclose(X_te.to_numpy(float), test_df[WEATHER].to_numpy(float))


def test_weather_only_runs_the_degraded_scenarios():
    assert uses_weather(_Model(weather_only=True)) is True


def test_weather_only_tuning_covariates():
    pytest.importorskip("optuna")
    pytest.importorskip("xgboost")
    pytest.importorskip("tabpfn_time_series")          # tune_xgboost imports run_experiments
    from models.tuning.tune_xgboost import select_covariates
    config = config_seoul.get_config()
    df = seoul_df()
    assert select_covariates(config, df, "weather_only") == WEATHER
    assert select_covariates(config, df, "clean_only") == WEATHER + ["Holiday", "Seasons"]


# ----------------------------------------------------------------------------- tuning per horizon
def _tuning_splits(h):
    config = config_seoul.get_config()
    df = seoul_df(n=24 * 400)
    cv = TimeSeriesCV(config)
    cutoff = cv.get_cutoff_date(df)
    tune_df = df[df["Date"] <= cutoff]
    return config, cv, cutoff, cv.split(tune_df, h)


def test_tuning_folds_24h_equal_the_24h_tuning():
    config, cv, cutoff, splits = _tuning_splits(24)
    assert cv.tune_fold_indices_for_horizon(splits, 24, cutoff) == cv.tune_fold_indices(splits)
    assert len(cv.tune_fold_indices(splits)) == 90


@pytest.mark.parametrize("h,n", [(6, 90), (24, 90), (48, 44), (168, 12)])
def test_tuning_folds_lie_in_the_same_period(h, n):
    config, cv, cutoff, splits = _tuning_splits(h)
    idx = cv.tune_fold_indices_for_horizon(splits, h, cutoff)
    assert len(idx) == n
    start = cutoff - pd.Timedelta(days=90)
    for i in idx:
        train_df, test_df = splits[i]
        dates = pd.to_datetime(test_df["Date"])
        assert len(test_df) == h
        assert dates.min() > start and dates.max() <= cutoff                 # in the tuning period
        assert pd.to_datetime(train_df["Date"]).max() < dates.min()          # no look-ahead
        assert len(train_df) == config.n_train_samples
    tests = [pd.to_datetime(splits[i][1]["Date"]) for i in idx]
    for a, b in zip(tests, tests[1:]):                                        # windows never overlap
        assert a.max() < b.min()


def test_tuning_folds_6h_rotate_the_start_hour():
    config, cv, cutoff, splits = _tuning_splits(6)
    idx = cv.tune_fold_indices_for_horizon(splits, 6, cutoff)
    starts = [pd.to_datetime(splits[i][1]["Date"]).min() for i in idx]       # first forecast hour
    days = [o.normalize() for o in starts]
    assert len(set(days)) == 90                                               # one window per day
    hours = [o.hour for o in starts]
    assert set(hours) == {0, 6, 12, 18}
    assert all(hours.count(x) >= 22 for x in (0, 6, 12, 18))                  # evenly rotated


# ----------------------------------------------------------------------------- repetitions, protocol
def test_repetition_seeds_never_collide(monkeypatch):
    seeds = set()
    for rep in range(config_module.MAX_REPETITION + 1):
        base = 42 + config_module.REPETITION_SEED_STEP * rep
        for city in ("seoul", "london", "washington"):
            for h, n_folds in ((6, 980), (24, 245), (48, 123), (168, 35)):
                s = {base + 10000 * h + f + city_seed_term(city) for f in range(n_folds)}
                assert not (s & seeds)
                seeds |= s


def test_repetition_changes_only_the_degradation_seed(monkeypatch):
    monkeypatch.delenv("PROTOCOL", raising=False)
    monkeypatch.setenv("REPETITION", "2")
    c = config_module.ForecastConfig()
    assert c.degradation_seed == 42 + 2 * config_module.REPETITION_SEED_STEP
    monkeypatch.setenv("REPETITION", "9")
    with pytest.raises(ValueError, match="REPETITION"):
        config_module.ForecastConfig()


def test_protocol_paper1r(monkeypatch):
    monkeypatch.setenv("PROTOCOL", "paper1r")
    monkeypatch.setenv("REPETITION", "1")
    monkeypatch.setenv("RESULTS_VERSION", "r1_rep1")
    monkeypatch.delenv("MODEL_SEED", raising=False)
    with pytest.raises(ValueError, match="MODEL_SEED"):
        config_module.ForecastConfig()
    monkeypatch.setenv("MODEL_SEED", "43")
    c = config_module.ForecastConfig()
    assert (c.mase_seasonal_period, c.baseline_model) == (24, "Seasonal_Naive")
    assert list(c.degradation_scales.values()) == [1.0, 1.5, 2.0]
    assert c.log_run_info and c.per_horizon_tuning
    monkeypatch.setenv("RESULTS_VERSION", "r1_rep0")
    with pytest.raises(ValueError, match="rep1"):
        config_module.ForecastConfig()


def test_degraded_weather_differs_between_repetitions(monkeypatch):
    monkeypatch.delenv("PROTOCOL", raising=False)
    df = seoul_df()
    out = []
    for rep in (0, 1):
        monkeypatch.setenv("REPETITION", str(rep))
        config = config_seoul.get_config()
        train_df, test_df = _split(config, df, h=24, which=-5)
        _, _, _, X_te = prepare_fold_inputs(config, _Model(), WeatherProcessor(config),
                                            train_df, test_df, "degraded", 24, 3)
        out.append(X_te)
    assert not np.allclose(out[0]["Temperature"], out[1]["Temperature"])


# ----------------------------------------------------------------------------- params, seeds, checkpoints
def _write_params(dirpath, name, city, scenario, h, covs, calfix=False, window="rolling"):
    d = {"city": city, "scenario": scenario, "train_window": window, "n_lags": 24,
         "xgb_params": {"n_estimators": 10, "random_state": 42, "max_depth": 3},
         "tuning": {"tune_horizon": h}, "covariates_used": covs, "calfix": calfix,
         "provenance": {"git_commit": "x", "git_dirty": False}}
    (dirpath / name).write_text(json.dumps(d))


def test_horizon_params_lookup(tmp_path, monkeypatch):
    rx = _rx()
    monkeypatch.chdir(tmp_path)
    tune = tmp_path / "results" / "tuning"
    tune.mkdir(parents=True)
    config = config_seoul.get_config()
    config.weather_covariates = config.weather_covariates   # holiday/season already listed for Seoul
    for h in (6, 24):
        _write_params(tune, f"xgboost_best_params_seoul_weather_only_720_h{h}_20261201_000000.json",
                      "seoul", "weather_only", h, WEATHER)
    # a 24-h file of papers 1/2 (no _h) is never used for a horizon, and vice versa
    _write_params(tune, "xgboost_best_params_seoul_weather_only_720_20261101_000000.json",
                  "seoul", "weather_only", 24, WEATHER)
    cfg, path = rx.horizon_params(config, "xgboost", "weather_only", 6)
    assert path.endswith("_h6_20261201_000000.json") and cfg["tuning"]["tune_horizon"] == 6
    assert rx.tuning_params_glob(config, "xgboost", "weather_only").endswith("_720_2*.json")
    assert not list(tune.glob(rx.tuning_params_glob(config, "xgboost", "weather_only")))[0].name.count("_h")
    with pytest.raises(ValueError, match="No params file"):
        rx.horizon_params(config, "xgboost", "weather_only", 168)
    _write_params(tune, "xgboost_best_params_seoul_weather_only_720_h48_20261201_000000.json",
                  "seoul", "weather_only", 48, WEATHER + ["Holiday"])
    with pytest.raises(ValueError, match="covariates"):
        rx.horizon_params(config, "xgboost", "weather_only", 48)


def test_model_seed(monkeypatch):
    rx = _rx()
    from models.ml_models import XGBoostForecaster
    from models.direct_models import XGBoostDirectForecaster
    monkeypatch.setenv("MODEL_SEED", "44")
    assert rx.apply_model_seed(XGBoostForecaster(random_state=42)).xgb_params["random_state"] == 44
    assert rx.apply_model_seed(XGBoostDirectForecaster(random_state=42)).params["random_state"] == 44
    monkeypatch.delenv("MODEL_SEED")
    assert rx.apply_model_seed(XGBoostForecaster(random_state=42)).xgb_params["random_state"] == 42


def test_checkpoints_of_parallel_processes_are_merged(tmp_path):
    rx = _rx()
    a = object.__new__(rx.ForecastingExperiment)
    b = object.__new__(rx.ForecastingExperiment)
    for e in (a, b):
        e.config = config_seoul.get_config()
        e.checkpoint_file = tmp_path / "checkpoint_seoul_r1_rep0.json"
        e.code_version = {"git_commit": "x", "git_dirty": False}
        e.completed_experiments = set()
    a._save_checkpoint("XGBoost", 6, "clean_only")
    b._save_checkpoint("TabPFN_CalFix", 6, "clean_only")      # b never loaded a's entry
    done = {tuple(x) for x in json.loads(a.checkpoint_file.read_text())["completed"]}
    assert done == {("seoul", "XGBoost", 6, "clean_only"), ("seoul", "TabPFN_CalFix", 6, "clean_only")}


def test_revision_model_sets():
    rx = _rx()
    assert len(rx.MODEL_KEYS) == len(set(rx.MODEL_KEYS))                       # no key twice
    for key in rx.R1_MODEL_KEYS + rx.R1_EXPANDING_KEYS + rx.R1_REPEAT_KEYS:
        assert key in rx.MODEL_KEYS, key
    assert set(rx.R1_EXPANDING_KEYS) <= set(rx.EXPANDING_MODEL_KEYS)
    assert "tabpfn_calfix_weatheronly" in rx.R1_MODEL_KEYS and "xgboost_ts_calfix_weatheronly" in rx.R1_MODEL_KEYS


# ----------------------------------------------------------------------------- direct, one model per lead time
def _perlead_data(n=400, h=12, seed=1):
    rng = np.random.default_rng(seed)
    t = np.arange(n + h)
    y = 100 + 50 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 5, n + h)
    X = pd.DataFrame({"temp": rng.normal(size=n + h), "hour": t % 24})
    return y[:n], X.iloc[:n], X.iloc[n:].reset_index(drop=True), y[n:]


def test_perlead_model_is_one_fit_per_lead_time():
    xgb = pytest.importorskip("xgboost")
    from models.direct_models import XGBoostPerLeadForecaster, direct_training_table, direct_predict_table, LEAD_COL
    y, X, Xf, _ = _perlead_data()
    params = {"n_estimators": 20, "max_depth": 3, "random_state": 0, "n_jobs": 1}
    m = XGBoostPerLeadForecaster(n_lags=24, **params)
    m.fit(y, X)
    pred = m.predict(12, Xf)
    feats, target, origins, targets = direct_training_table(y, X, 24, 12)
    te = direct_predict_table(y, Xf, 24, 12)
    for h in (1, 6, 12):
        rows = feats[LEAD_COL].to_numpy() == h
        ref = xgb.XGBRegressor(objective="reg:squarederror", learning_rate=0.1, **params)
        ref.fit(feats[rows].drop(columns=LEAD_COL), target[rows])
        exp = ref.predict(te.drop(columns=LEAD_COL).iloc[[h - 1]])[0]
        assert pred[h - 1] == pytest.approx(float(exp), rel=1e-6)
        assert (origins[rows] + h == targets[rows]).all()                      # lags known at the origin
        assert (origins[rows] <= len(y) - 1 - h).all()                          # target inside the window
    assert m.name == "XGBoost_PerLead"


def test_perlead_variants_and_tuning_path():
    pytest.importorskip("xgboost")
    pytest.importorskip("optuna")
    pytest.importorskip("lightgbm")
    pytest.importorskip("tabpfn_time_series")      # tune_direct imports run_experiments
    from models.direct_models import (XGBoostPerLeadForecaster_HolSeason, XGBoostPerLeadForecaster_NoWeather,
                                      XGBoostPerLeadForecaster_WeatherOnly)
    from models.tuning.tune_direct import predict_per_lead_early_stopping, xgb_final_params
    assert XGBoostPerLeadForecaster_NoWeather().use_covariates is False
    assert XGBoostPerLeadForecaster_HolSeason().holiday_season_only and not uses_weather(XGBoostPerLeadForecaster_HolSeason())
    assert XGBoostPerLeadForecaster_WeatherOnly().weather_only and uses_weather(XGBoostPerLeadForecaster_WeatherOnly())
    y, X, Xf, truth = _perlead_data()
    params = {**xgb_final_params({"max_depth": 3, "learning_rate": 0.1}, 3000), "early_stopping_rounds": 10, "n_jobs": 1}
    pred, best = predict_per_lead_early_stopping(params, y, X, Xf, 24, 12)
    assert pred.shape == (12,) and np.isfinite(pred).all() and 1 <= best <= 3000
    assert np.mean(np.abs(pred - truth)) < 30                                    # learns the daily cycle


def test_perlead_keys():
    rx = _rx()
    assert "xgboost_perlead_weatheronly" in rx.R1_MODEL_KEYS and "xgboost_perlead" in rx.R1_REPEAT_KEYS
    assert {"xgboost_perlead", "xgboost_perlead_noweather"} <= set(rx.R1_EXPANDING_KEYS)
    assert {"xgboost_perlead", "xgboost_perlead_noweather"} <= set(rx.EXPANDING_MODEL_KEYS)


def test_perlead_tuning_leads():
    pytest.importorskip("optuna")
    pytest.importorskip("lightgbm")
    pytest.importorskip("tabpfn_time_series")
    from models.tuning.tune_direct import tuning_leads
    assert tuning_leads(168, 4) == [1, 57, 112, 168]
    assert tuning_leads(24, 4) == [1, 9, 16, 24]
    assert tuning_leads(6, 4) == [1, 3, 4, 6]
    assert tuning_leads(6, 0) == [1, 2, 3, 4, 5, 6]


# ----------------------------------------------------------------------------- expanding window from the period start
def test_expanding_window_starts_30_days_before_the_period(monkeypatch):
    monkeypatch.delenv("PROTOCOL", raising=False)
    monkeypatch.setenv("EXPANDING_START", "period")
    config = config_seoul.get_config()
    config.train_window = "expanding"
    df = seoul_df(n=24 * 400)
    cv = TimeSeriesCV(config)
    cutoff = cv.get_cutoff_date(df)
    splits = cv.split(df, 24, partial_last_fold=True)                         # evaluation period
    assert len(splits[0][0]) == 720                                            # first forecast: 30 days
    assert len(splits[-1][0]) == 720 + 24 * (len(splits) - 1)                  # grows by every hour since
    start = pd.Timestamp(cutoff) - pd.Timedelta(hours=719)
    assert all(pd.to_datetime(tr["Date"]).min() == start for tr, _ in splits)  # earlier data never used
    from evaluation.cv import tuning_folds
    tune_df = df[df["Date"] <= cutoff]
    tsplits, idx = tuning_folds(cv, tune_df, config, 24, cutoff)               # tuning period
    assert len(tsplits[idx[0]][0]) == 720 and len(tsplits[idx[-1]][0]) == 720 + 24 * 89
    assert config.window_tag() == "expperiod"
    monkeypatch.setenv("EXPANDING_START", "data")
    c2 = config_seoul.get_config(); c2.train_window = "expanding"
    assert len(TimeSeriesCV(c2).split(df, 24)[0][0]) > 720 and c2.window_tag() == "expanding"


def test_perlead_weekly_refit_reuses_models_with_new_lags():
    pytest.importorskip("xgboost")
    from models.direct_models import XGBoostPerLeadForecaster
    y, X, Xf, _ = _perlead_data(n=600, h=6)
    m = XGBoostPerLeadForecaster(n_lags=24, n_estimators=10, max_depth=2, random_state=0, n_jobs=1)
    m.refit_every = 168
    m.reset(); m.fit(y[:500], X.iloc[:500]); p1 = m.predict(6, X.iloc[500:506].reset_index(drop=True))
    m.reset(); m.fit(y[:506], X.iloc[:506]); p2 = m.predict(6, X.iloc[506:512].reset_index(drop=True))
    assert m.n_refits == 1                                       # 6 new hours < 168: models reused
    fresh = XGBoostPerLeadForecaster(n_lags=24, n_estimators=10, max_depth=2, random_state=0, n_jobs=1)
    fresh.fit(y[:500], X.iloc[:500])
    ref_models, names = fresh._fit_lead_models(6)
    from models.direct_models import direct_predict_table, LEAD_COL
    te = direct_predict_table(y[:506], X.iloc[506:512].reset_index(drop=True), 24, 6).drop(columns=LEAD_COL)[names]
    exp = [float(ref_models[h].predict(te.iloc[[h]])[0]) for h in range(6)]
    np.testing.assert_allclose(p2, exp, rtol=1e-6)               # old models, lags of the new origin
    m.reset(); m.fit(y[:594], X.iloc[:594]); m.predict(6, X.iloc[594:600].reset_index(drop=True))
    assert m.n_refits == 1                                       # 94 new hours < 168: still reused
    m.refit_every = 50
    m.reset(); m.fit(y[:594], X.iloc[:594]); m.predict(6, X.iloc[594:600].reset_index(drop=True))
    assert m.n_refits == 2                                       # 94 >= 50: refitted


def test_fixed_longer_history(monkeypatch):
    monkeypatch.delenv("PROTOCOL", raising=False)
    monkeypatch.delenv("TRAIN_WINDOW", raising=False)
    monkeypatch.setenv("TRAIN_HOURS", "2880")
    monkeypatch.setenv("RESULTS_VERSION", "r1_2880h_rep0")
    config = config_seoul.get_config()
    assert config.history_hours == 2880 and config.window_tag() == "2880"
    df = seoul_df(n=24 * 400)
    splits = TimeSeriesCV(config).split(df, 24, partial_last_fold=True)
    assert {len(tr) for tr, _ in splits} == {2880}                              # same length in every window
    monkeypatch.setenv("TRAIN_HOURS", "0")
    c30 = config_seoul.get_config()
    s30 = TimeSeriesCV(c30).split(df, 24, partial_last_fold=True)
    assert [te.index.tolist() for _, te in s30] == [te.index.tolist() for _, te in splits]   # same windows
    monkeypatch.setenv("TRAIN_HOURS", "2880")
    monkeypatch.setenv("RESULTS_VERSION", "r1_rep0")
    with pytest.raises(ValueError, match="2880h"):
        config_seoul.get_config()


# --------------------------------------------------------------------------- R8b: past runs only
def test_past_runs_only_replays_no_future_run():
    """2024-2025 data: every replayed ECMWF run (and the bias) must be known at the issue time."""
    import numpy as np
    import pandas as pd
    from pathlib import Path
    from weather.nwp_error_model import load_error_model, fresh_start_and_leads
    calib = Path(__file__).resolve().parents[1] / "weather/nwp/calibration/london.npz"
    if not calib.exists():
        import pytest
        pytest.skip("no calibration file")
    m = load_error_model(calib)
    times = pd.date_range("2025-06-10 08:00", periods=168, freq="h")
    issue = times[0] - pd.Timedelta(hours=1)
    _, start_hour, leads = fresh_start_and_leads(times)
    all_c, _ = m.candidate_runs(start_hour, issue.dayofyear, leads, 30)
    past, _ = m.candidate_runs(start_hour, issue.dayofyear, leads, 30, known_by=issue)
    assert set(past) < set(all_c)                      # later runs (June 2025, 2026) dropped
    last = m.run_init[past] + pd.to_timedelta(int(leads.max()), unit="h")
    assert (last <= issue).all()


def test_recent_config_uses_past_runs_only():
    from config_recent import CITY_SETTINGS  # noqa: F401
    from cities import get_config
    for city in ("seoul_2024_2025", "london_2024_2025", "washington_2024_2025"):
        cfg = get_config(city)
        assert cfg.nwp_past_runs_only is True
        assert "past_runs" in cfg.degradation_label()
    assert get_config("london").nwp_past_runs_only is False


def test_train_loss_mae_sets_absolute_error(monkeypatch):
    """TRAIN_LOSS=mae : every XGBoost model trains with absolute error and stops on MAE,
    NeuralProphet gets the MAE loss; unset: squared error as in the original submission."""
    from models.training_loss import xgb_loss_params, neuralprophet_loss_kwargs
    from models.direct_models import XGBoostDirectForecaster
    monkeypatch.delenv("TRAIN_LOSS", raising=False)
    assert xgb_loss_params() == {"objective": "reg:squarederror", "eval_metric": "rmse"}
    assert neuralprophet_loss_kwargs() == {}
    monkeypatch.setenv("TRAIN_LOSS", "mae")
    assert xgb_loss_params() == {"objective": "reg:absoluteerror", "eval_metric": "mae"}
    assert neuralprophet_loss_kwargs() == {"loss_func": "MAE"}
    assert XGBoostDirectForecaster._default_params({})["objective"] == "reg:absoluteerror"


def test_weather_seed_overrides_the_repetition_rule(monkeypatch):
    """WEATHER_SEED (results/seeds.json) replaces 42 + REPETITION_SEED_STEP * repetition."""
    import config as config_module
    monkeypatch.setenv("WEATHER_SEED", "1106911446")
    monkeypatch.setenv("REPETITION", "1")
    c = config_module.ForecastConfig()
    assert c.degradation_seed == 1106911446
    monkeypatch.delenv("WEATHER_SEED")
    c = config_module.ForecastConfig()
    assert c.degradation_seed == 42 + config_module.REPETITION_SEED_STEP


def test_seeds_file():
    """Repetition 0 keeps 42; the others are drawn at random and far enough apart."""
    import json
    from pathlib import Path
    import config as config_module
    s = json.load(open(Path(__file__).resolve().parents[2] / "results" / "seeds.json"))["repetitions"]
    assert s["0"] == {"model_seed": 42, "weather_seed": 42}
    w = [s[k]["weather_seed"] for k in sorted(s)]
    assert all(abs(a - b) >= config_module.REPETITION_SEED_STEP for i, a in enumerate(w) for b in w[i + 1:])
