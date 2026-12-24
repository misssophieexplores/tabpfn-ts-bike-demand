"""
Unit tests of the run protocol of the paper (PROTOCOL=paper1r):
- weather-only variants: inputs = the weather columns without holiday and season, the SAME (degraded)
  weather as the full variant, never skipped in the degraded scenarios
- tuning at each horizon: the folds lie in the same tuning period, end before the evaluation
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
from evaluation.cv import TimeSeriesCV  # noqa: E402
from fold_runner import prepare_fold_inputs  # noqa: E402
from models.base import BaseForecaster, uses_weather  # noqa: E402
from synthetic_city import get_config  # noqa: E402
from weather.weather_processor import WeatherProcessor, city_seed_term  # noqa: E402


def synthetic_df(n=8760, seed=0):
    """Synthetic data as after load_and_prepare_data (holiday 0/1, season 0-3)"""
    rng = np.random.default_rng(seed)
    ts = pd.date_range("2024-12-01", periods=n, freq="h")
    df = pd.DataFrame({
        "timestamp": ts,
        "cnt": (500 + 400 * np.sin(2 * np.pi * ts.hour.values / 24)
                              + rng.normal(0, 50, n)).clip(0),
        "Functioning Day": "Yes",
        "holiday": (rng.random(n) < 0.03).astype(int),
        "season": ((ts.month.values - 3) % 12) // 3,
    })
    for c in ["temperature_c", "humidity_percent", "wind_speed_ms", "dew_point_c", "solar_radiation_wm2",
              "precipitation_mm", "snow_depth_cm", "visibility_km"]:
        df[c] = np.abs(rng.normal(size=n))
    return df


def _split(config, df, h=24, which=-1):
    cv = TimeSeriesCV(config)
    return cv.split(df, h, partial_last_fold=True)[which]


WEATHER = ["temperature_c", "humidity_percent", "wind_speed_ms", "solar_radiation_wm2", "precipitation_mm",
           "snow_depth_cm", "visibility_km"]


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
    config = get_config()
    df = synthetic_df()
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
    pytest.importorskip("tabpfn_time_series")          # xgb_tuning_common imports the models
    from models.tuning.xgb_tuning_common import select_covariates
    config = get_config()
    df = synthetic_df()
    assert select_covariates(config, df, "weather_only") == WEATHER
    assert select_covariates(config, df, "clean_only") == WEATHER + ["holiday", "season"]


# ----------------------------------------------------------------------------- tuning per horizon
def _tuning_splits(h):
    config = get_config()
    df = synthetic_df(n=24 * 400)
    cv = TimeSeriesCV(config)
    cutoff = cv.get_cutoff_date(df)
    tune_df = df[df["timestamp"] <= cutoff]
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
        dates = pd.to_datetime(test_df["timestamp"])
        assert len(test_df) == h
        assert dates.min() > start and dates.max() <= cutoff                 # in the tuning period
        assert pd.to_datetime(train_df["timestamp"]).max() < dates.min()          # no look-ahead
        assert len(train_df) == config.n_train_samples
    tests = [pd.to_datetime(splits[i][1]["timestamp"]) for i in idx]
    for a, b in zip(tests, tests[1:]):                                        # windows never overlap
        assert a.max() < b.min()


def test_tuning_folds_6h_rotate_the_start_hour():
    config, cv, cutoff, splits = _tuning_splits(6)
    idx = cv.tune_fold_indices_for_horizon(splits, 6, cutoff)
    starts = [pd.to_datetime(splits[i][1]["timestamp"]).min() for i in idx]       # first forecast hour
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
        for city in ("seoul_2024_2025", "london_2024_2025", "washington_2024_2025"):
            for h, n_folds in ((6, 1456), (24, 364), (48, 182), (168, 52)):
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
    assert c.log_run_info
    monkeypatch.setenv("RESULTS_VERSION", "r1_rep0")
    with pytest.raises(ValueError, match="rep1"):
        config_module.ForecastConfig()


def test_degraded_weather_differs_between_repetitions(monkeypatch):
    monkeypatch.delenv("PROTOCOL", raising=False)
    df = synthetic_df()
    out = []
    for rep in (0, 1):
        monkeypatch.setenv("REPETITION", str(rep))
        config = get_config()
        train_df, test_df = _split(config, df, h=24, which=-5)
        _, _, _, X_te = prepare_fold_inputs(config, _Model(), WeatherProcessor(config),
                                            train_df, test_df, "degraded", 24, 3)
        out.append(X_te)
    assert not np.allclose(out[0]["temperature_c"], out[1]["temperature_c"])


# ----------------------------------------------------------------------------- params, seeds, checkpoints
def _write_params(dirpath, name, city, scenario, h, covs, calfix=False):
    d = {"city": city, "scenario": scenario, "n_lags": 24,
         "xgb_params": {"n_estimators": 10, "random_state": 42, "max_depth": 3},
         "tuning": {"tune_horizon": h}, "covariates_used": covs, "calfix": calfix,
         "provenance": {"git_commit": "x", "git_dirty": False}}
    (dirpath / name).write_text(json.dumps(d))


def test_horizon_params_lookup(tmp_path, monkeypatch):
    rx = _rx()
    monkeypatch.chdir(tmp_path)
    tune = tmp_path / "results" / "tuning"
    tune.mkdir(parents=True)
    config = get_config()
    for h in (6, 24):
        _write_params(tune, f"xgboost_direct_best_params_seoul_2024_2025_weather_only_720_h{h}_20261201_000000.json",
                      "seoul_2024_2025", "weather_only", h, WEATHER)
    # a 24-h file (no _h) is never used for a horizon, and vice versa
    _write_params(tune, "xgboost_direct_best_params_seoul_2024_2025_weather_only_720_20261101_000000.json",
                  "seoul_2024_2025", "weather_only", 24, WEATHER)
    cfg, path = rx.horizon_params(config, "xgboost_direct", "weather_only", 6)
    assert path.endswith("_h6_20261201_000000.json") and cfg["tuning"]["tune_horizon"] == 6
    assert rx.tuning_params_glob(config, "xgboost_direct", "weather_only").endswith("_720_2*.json")
    assert not list(tune.glob(rx.tuning_params_glob(config, "xgboost_direct", "weather_only")))[0].name.count("_h")
    with pytest.raises(ValueError, match="No params file"):
        rx.horizon_params(config, "xgboost_direct", "weather_only", 168)
    _write_params(tune, "xgboost_direct_best_params_seoul_2024_2025_weather_only_720_h48_20261201_000000.json",
                  "seoul_2024_2025", "weather_only", 48, WEATHER + ["holiday"])
    with pytest.raises(ValueError, match="covariates"):
        rx.horizon_params(config, "xgboost_direct", "weather_only", 48)
    # corrected calendar encoding, provenance and scenario inside the file are checked
    _write_params(tune, "xgboost_ts_calfix_best_params_seoul_2024_2025_weather_only_720_h6_20261201_000000.json",
                  "seoul_2024_2025", "weather_only", 6, WEATHER, calfix=False)
    with pytest.raises(ValueError):
        rx.horizon_params(config, "xgboost_ts_calfix", "weather_only", 6)
    newest = tune / "xgboost_direct_best_params_seoul_2024_2025_weather_only_720_h6_20261202_000000.json"
    _write_params(tune, newest.name, "seoul_2024_2025", "clean_only", 6, WEATHER)
    with pytest.raises(ValueError):
        rx.horizon_params(config, "xgboost_direct", "weather_only", 6)
    d = json.loads(newest.read_text())
    d["scenario"] = "weather_only"
    del d["provenance"]
    newest.write_text(json.dumps(d))
    with pytest.raises(ValueError, match="provenance"):
        rx.horizon_params(config, "xgboost_direct", "weather_only", 6)


def test_model_seed(monkeypatch):
    rx = _rx()
    from models.direct_models import XGBoostDirectForecaster
    from models.xgboost_ts_model import XGBoostTSForecaster_CalFix
    monkeypatch.setenv("MODEL_SEED", "44")
    assert rx.apply_model_seed(XGBoostTSForecaster_CalFix(random_state=42)).xgb_params["random_state"] == 44
    assert rx.apply_model_seed(XGBoostDirectForecaster(random_state=42)).params["random_state"] == 44
    monkeypatch.delenv("MODEL_SEED")
    assert rx.apply_model_seed(XGBoostTSForecaster_CalFix(random_state=42)).xgb_params["random_state"] == 42


def test_checkpoints_of_parallel_processes_are_merged(tmp_path):
    rx = _rx()
    a = object.__new__(rx.ForecastingExperiment)
    b = object.__new__(rx.ForecastingExperiment)
    for e in (a, b):
        e.config = get_config()
        e.checkpoint_file = tmp_path / "checkpoint_seoul_2024_2025_r1_rep0.json"
        e.code_version = {"git_commit": "x", "git_dirty": False}
        e.completed_experiments = set()
    a._save_checkpoint("XGBoost", 6, "clean_only")
    b._save_checkpoint("TabPFN_CalFix", 6, "clean_only")      # b never loaded a's entry
    done = {tuple(x) for x in json.loads(a.checkpoint_file.read_text())["completed"]}
    assert done == {("seoul_2024_2025", "XGBoost", 6, "clean_only"), ("seoul_2024_2025", "TabPFN_CalFix", 6, "clean_only")}


def test_model_sets():
    rx = _rx()
    assert len(rx.MODEL_KEYS) == len(set(rx.MODEL_KEYS))                       # no key twice
    for key in rx.PAPER_MODEL_KEYS + rx.APPENDIX_MODEL_KEYS:
        assert key in rx.MODEL_KEYS, key


def test_fixed_longer_history(monkeypatch):
    monkeypatch.delenv("PROTOCOL", raising=False)
    monkeypatch.setenv("TRAIN_HOURS", "2880")
    monkeypatch.setenv("RESULTS_VERSION", "r1_2880h_rep0")
    config = get_config()
    assert config.history_hours == 2880 and config.window_tag() == "2880"
    df = synthetic_df(n=24 * 400)
    splits = TimeSeriesCV(config).split(df, 24, partial_last_fold=True)
    assert {len(tr) for tr, _ in splits} == {2880}                              # same length in every window
    monkeypatch.setenv("TRAIN_HOURS", "0")
    c30 = get_config()
    s30 = TimeSeriesCV(c30).split(df, 24, partial_last_fold=True)
    assert [te.index.tolist() for _, te in s30] == [te.index.tolist() for _, te in splits]   # same windows
    monkeypatch.setenv("TRAIN_HOURS", "2880")
    monkeypatch.setenv("RESULTS_VERSION", "r1_rep0")
    with pytest.raises(ValueError, match="2880h"):
        get_config()


# ----------------------------------------------------------------------------- past runs only
def test_past_runs_only_replays_no_future_run():
    """2024-2025 data: every replayed ECMWF run (and the bias) must be valid by the issue time."""
    import pandas as pd
    from pathlib import Path
    from weather.nwp_error_model import load_error_model, fresh_start_and_leads
    calib = Path(__file__).resolve().parents[1] / "weather/nwp/calibration/london_2024_2025.npz"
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
    from cities import get_config
    for city in ("seoul_2024_2025", "london_2024_2025", "washington_2024_2025"):
        cfg = get_config(city)
        assert cfg.nwp_past_runs_only is True
        assert "past_runs" in cfg.degradation_label()


def test_train_loss_mae_sets_absolute_error(monkeypatch):
    """TRAIN_LOSS=mae : every XGBoost model trains with absolute error and stops on MAE,
    NeuralProphet gets the MAE loss (default); TRAIN_LOSS=default: squared error."""
    from models.training_loss import xgb_loss_params, neuralprophet_loss_kwargs
    from models.direct_models import XGBoostDirectForecaster
    monkeypatch.setenv("TRAIN_LOSS", "default")
    assert xgb_loss_params() == {"objective": "reg:squarederror", "eval_metric": "rmse"}
    assert neuralprophet_loss_kwargs() == {}
    monkeypatch.delenv("TRAIN_LOSS")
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
