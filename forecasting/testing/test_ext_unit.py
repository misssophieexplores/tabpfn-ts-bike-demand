"""
Unit tests of the TabPFN-3 and TimesFM-3 forecasters (no model weights, no
tabpfn / timesfm3 / torch needed): the servers are started with small stand-ins
for `torch`, `tabpfn_time_series` and `timesfm3` (written to a temp folder) that
predict a known function of the inputs. They test what is ours: the client/server
protocol, timestamps and covariate order, dropping of constant covariates
(TimesFM-3), the checkpoint passed to TabPFN-3, error handling, model names,
build_models/MODEL_KEYS and that the 12 default variants are unchanged.

Run: pytest forecasting/testing/test_ext_unit.py
"""
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models import ext_server, ext_settings, tabpfn3_model, timesfm3_model  # noqa: E402

TORCH_STUB = '''
class _Cuda:
    @staticmethod
    def is_available(): return False
cuda = _Cuda()
def set_num_threads(n): pass
def get_num_threads(): return 1
'''

TABPFN_STUB = '''
import pandas as pd
class TabPFNMode:
    LOCAL = "local"
    CLIENT = "client"
class TabPFNTSPipeline:
    """target = mean of the context + sum of the covariates of the forecast hour + 0.5 per hour index"""
    def __init__(self, max_context_length, tabpfn_mode, tabpfn_output_selection, tabpfn_model_config):
        assert tabpfn_mode == TabPFNMode.LOCAL
        assert tabpfn_output_selection == "median"
        assert tabpfn_model_config["model_path"].endswith("tabpfn-v3-regressor-v3_20260506_timeseries.ckpt")
    def predict_df(self, context_df, future_df):
        assert list(context_df.columns)[:3] == ["item_id", "timestamp", "target"]
        assert list(future_df.columns)[:2] == ["item_id", "timestamp"]
        assert list(context_df.columns)[3:] == list(future_df.columns)[2:]
        assert context_df["timestamp"].is_monotonic_increasing
        assert future_df["timestamp"].iloc[0] > context_df["timestamp"].iloc[-1]
        cov = future_df.drop(columns=["item_id", "timestamp"])
        add = cov.sum(axis=1).to_numpy() if cov.shape[1] else 0.0
        return pd.DataFrame({"target": context_df["target"].mean() + add + 0.5 * pd.RangeIndex(len(future_df)).to_numpy()})
'''

TIMESFM3_STUB = '''
import numpy as np
from dataclasses import dataclass
@dataclass
class ModelConfig:
    checkpoint_path: str = ""
    per_core_batch_size: int = 4
    device: str = "cpu"
@dataclass
class Out:
    forecast: object
    quantiles: object = None
class TimesFM3Evaluator:
    """forecast = mean of the context + sum of the forecast-hour covariates + 1000 * (number of covariate channels)"""
    def __init__(self, config):
        assert config.checkpoint_path == "google/timesfm-3.0-pytorch"
    def predict_batch(self, contexts, horizon, past_future_covariates=None, return_quantiles=True,
                      use_symmetric_averaging=True, make_positive=True, sort_quantiles=True,
                      use_znorm=False, padding_mode="none"):
        assert (return_quantiles, use_symmetric_averaging, make_positive, sort_quantiles, use_znorm, padding_mode) \\
            == (False, True, True, True, False, "none")
        y = contexts[0]
        assert y.ndim == 1 and y.dtype == np.float32
        f = np.full(horizon, float(y.mean()))
        if past_future_covariates is not None:
            cov = past_future_covariates[0]
            assert cov.shape[1] == len(y) + horizon
            f = f + cov[:, len(y):].sum(axis=0) + 1000 * cov.shape[0]
        yield Out(forecast=f)
'''


@pytest.fixture()
def stubs(tmp_path, monkeypatch):
    (tmp_path / "torch.py").write_text(TORCH_STUB)
    (tmp_path / "tabpfn_time_series.py").write_text(TABPFN_STUB)
    (tmp_path / "timesfm3.py").write_text(TIMESFM3_STUB)
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    for mod in (tabpfn3_model, timesfm3_model):
        srv = mod._server
        monkeypatch.setattr(srv, "python", Path(sys.executable))
        srv.proc = None
    yield
    for mod in (tabpfn3_model, timesfm3_model):
        srv = mod._server
        if srv.proc and srv.proc.poll() is None:
            srv.proc.terminate()
        srv.proc = None


_NO_TIMESFM = pytest.mark.skipif(not timesfm3_model._server.script.exists(),
                                  reason="the TimesFM-3 server script is not in the repository")


def _data(n=720, h=24, cols=("temp", "snow")):
    idx = pd.date_range("2018-01-01", periods=n + h, freq="h")
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"temp": rng.normal(size=n + h)}, index=idx)
    X["snow"] = 0.0          # constant covariate
    y = 100 + rng.normal(size=n)
    return y, X.iloc[:n], X.iloc[n:], h


# ------------------------------------------------------------------ TabPFN-3
def test_tabpfn3_with_weather(stubs):
    y, Xtr, Xte, h = _data()
    m = tabpfn3_model.TabPFN3Forecaster()
    m.fit(y, Xtr)
    pred = m.predict(h, Xte)
    expect = y.mean() + Xte["temp"].to_numpy() + Xte["snow"].to_numpy() + 0.5 * np.arange(h)
    np.testing.assert_allclose(pred, expect)
    assert m.name == "TabPFN3" and m.use_covariates
    assert tabpfn3_model._server.info["ckpt"] == ext_settings.TABPFN3_CKPT


def test_tabpfn3_noweather_ignores_covariates(stubs):
    y, Xtr, Xte, h = _data()
    m = tabpfn3_model.TabPFN3Forecaster_NoWeather()
    m.fit(y, Xtr)
    pred = m.predict(h, Xte)
    np.testing.assert_allclose(pred, y.mean() + 0.5 * np.arange(h))
    assert m.name == "TabPFN3_NoWeather" and not m.use_covariates


def test_tabpfn3_partial_horizon_and_errors(stubs):
    y, Xtr, Xte, h = _data(h=48)
    m = tabpfn3_model.TabPFN3Forecaster()
    m.fit(y, Xtr)
    assert len(m.predict(30, Xte)) == 30                 # fewer steps than X_future rows
    with pytest.raises(ValueError):
        m.predict(100, Xte)                              # more steps than rows
    bad = y.copy(); bad[3] = np.nan
    m2 = tabpfn3_model.TabPFN3Forecaster(); m2.fit(bad, Xtr)
    with pytest.raises(ValueError):
        m2.predict(h, Xte)
    with pytest.raises(ValueError):
        tabpfn3_model.TabPFN3Forecaster().fit(y, Xtr.reset_index(drop=True))   # no DatetimeIndex
    with pytest.raises(RuntimeError):
        tabpfn3_model.TabPFN3Forecaster().predict(h, Xte)                      # not fitted


# ------------------------------------------------------------------ TimesFM-3
@_NO_TIMESFM
def test_timesfm3_drops_constant_covariate(stubs):
    y, Xtr, Xte, h = _data()
    m = timesfm3_model.TimesFM3Forecaster()
    m.fit(y, Xtr)
    pred = m.predict(h, Xte)
    # one varying channel (temp) kept, the constant one (snow) dropped
    np.testing.assert_allclose(pred, y.mean() + Xte["temp"].to_numpy() + 1000)
    assert m.name == "TimesFM3" and m.use_covariates and not m.needs_datetime


@_NO_TIMESFM
def test_timesfm3_constant_over_context_but_varying_in_horizon_is_kept(stubs):
    y, Xtr, Xte, h = _data()
    Xte = Xte.copy(); Xte["snow"] = np.linspace(0.0, 3.0, h)
    m = timesfm3_model.TimesFM3Forecaster(); m.fit(y, Xtr)
    pred = m.predict(h, Xte)
    np.testing.assert_allclose(pred, y.mean() + Xte["temp"].to_numpy() + Xte["snow"].to_numpy() + 2000)


@_NO_TIMESFM
def test_timesfm3_noweather_univariate(stubs):
    y, Xtr, Xte, h = _data()
    m = timesfm3_model.TimesFM3Forecaster_NoWeather()
    m.fit(y, Xtr)
    np.testing.assert_allclose(m.predict(h, Xte), np.full(h, y.mean()))
    assert m.name == "TimesFM3_NoWeather" and not m.use_covariates


@_NO_TIMESFM
def test_timesfm3_errors(stubs):
    y, Xtr, Xte, h = _data()
    m = timesfm3_model.TimesFM3Forecaster(); m.fit(y, Xtr)
    with pytest.raises(ValueError):
        m.predict(h + 1, Xte)                            # fewer covariate rows than horizon
    bad = y.copy(); bad[0] = np.inf
    m2 = timesfm3_model.TimesFM3Forecaster_NoWeather(); m2.fit(bad)
    with pytest.raises(ValueError):
        m2.predict(h)


def test_missing_environment_message(monkeypatch, tmp_path):
    srv = ext_server.ExtServer("X", ".does_not_exist_venv", "run_tabpfn3_server.py", "bash setup_x.sh")
    ext_server._servers.remove(srv)
    with pytest.raises(RuntimeError, match="bash setup_x.sh"):
        srv.get()


# ------------------------------------------------------------------ registry
def test_keys_names_and_defaults(monkeypatch):
    # run_experiments imports every model library of the main environment
    pytest.importorskip("tabpfn_time_series")
    pytest.importorskip("xgboost")
    import run_experiments as re_

    assert set(re_.V3_MODEL_KEYS) <= set(ext_settings.ext_model_keys())
    for k in re_.V3_MODEL_KEYS:
        assert k in re_.MODEL_KEYS and k not in re_.DEFAULT_MODEL_KEYS
    assert len(re_.DEFAULT_MODEL_KEYS) == 12
    assert {"TabPFN3", "TabPFN3_NoWeather", "TimesFM3", "TimesFM3_NoWeather"} <= set(ext_settings.EXT_KEYS.values())
    models = re_.build_models(None, keys=re_.V3_MODEL_KEYS)
    assert [m.name for m in models] == [ext_settings.EXT_KEYS[k] for k in re_.V3_MODEL_KEYS]
