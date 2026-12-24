"""
Unit tests of the TabPFN-3.5 server process (servers/run_tabpfn3_server.py, models/ext_server.py; no model
weights, tabpfn or torch needed): the server is started with small stand-ins for torch, tabpfn and
tabpfn_time_series (written to a temp folder) that predict a known function of the inputs. They test the
client/server protocol, the checkpoint check, error handling and the model names.

Run: pytest forecasting/testing/test_ext_unit.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models import ext_server, tabpfn3_model  # noqa: E402

STUBS = {
    "torch.py": """
class cuda:
    @staticmethod
    def is_available(): return False
def set_num_threads(n): pass
def get_num_threads(): return 1
""",
    "tabpfn.py": """
import numpy as np
class TabPFNRegressor:
    # forecast = mean of y + sum of the features of the forecast row + random_state
    def __init__(self, model_path, random_state=0):
        self.random_state = random_state
    def fit(self, X, y):
        assert np.isfinite(y).all() and len(X) == len(y)
        self.mean = y.mean()
    def predict(self, X, output_type, quantiles):
        assert output_type == "main"
        return {"median": self.mean + X.sum(axis=1) + self.random_state}
""",
    "tabpfn_time_series/__init__.py": "",
    "tabpfn_time_series/defaults.py": """
import os
TABPFN_DEFAULT_CONFIG = {}
TABPFN_MODEL_VERSION = "v3.5"
DEFAULT_QUANTILE_CONFIG = [0.5]
def resolve_default_model_path(cfg, client):
    assert client is False
    return {**cfg, "model_path": "/cache/" + os.environ.get("STUB_CKPT", "tabpfn-v3.5-20260909.safetensors")}
""",
    "tabpfn_time_series/worker/__init__.py": "",
    "tabpfn_time_series/worker/model_adapters/__init__.py": "",
    "tabpfn_time_series/worker/model_adapters/tabpfn_adapter.py": """
class TabPFNModelAdapter:
    @staticmethod
    def _init_local_tabpfn_regressor(cfg): pass
""",
}


@pytest.fixture()
def server(tmp_path, monkeypatch):
    for name, text in STUBS.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    monkeypatch.delenv("MODEL_SEED", raising=False)
    srv = tabpfn3_model._server
    monkeypatch.setattr(srv, "python", Path(sys.executable))
    srv.proc = None
    yield srv
    if srv.proc and srv.proc.poll() is None:
        srv.proc.terminate()
        srv.proc.wait()
    srv.proc = None


def _table(n=100, h=24):
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(n + h, 3)), 100 + rng.normal(size=n)
    return X, y, h


def test_forecast_is_the_median_of_the_regressor(server):
    X, y, h = _table()
    pred = server.request({"X": X, "y": np.concatenate([y, np.full(h, np.nan)])}, expected_len=h)
    np.testing.assert_allclose(pred, y.mean() + X[-h:].sum(axis=1))
    assert server.info["ckpt"] == "tabpfn-v3.5-20260909.safetensors" and server.info["mode"] == "table"


def test_model_seed_reaches_the_regressor(server, monkeypatch):
    monkeypatch.setenv("MODEL_SEED", "7")
    X, y, h = _table()
    pred = server.request({"X": X, "y": np.concatenate([y, np.full(h, np.nan)])}, expected_len=h)
    np.testing.assert_allclose(pred, y.mean() + X[-h:].sum(axis=1) + 7)


def test_wrong_input_is_reported_and_the_server_continues(server):
    X, y, h = _table()
    with pytest.raises(RuntimeError, match="context-first"):
        server.request({"X": X, "y": np.concatenate([np.full(h, np.nan), y])}, expected_len=h)
    ok = {"X": X, "y": np.concatenate([y, np.full(h, np.nan)])}
    assert len(server.request(ok, expected_len=h)) == h
    with pytest.raises(RuntimeError, match="expected 25"):
        server.request(ok, expected_len=h + 1)


def test_other_checkpoint_is_refused(server, monkeypatch):
    monkeypatch.setenv("STUB_CKPT", "other.safetensors")
    X, y, h = _table()
    with pytest.raises(RuntimeError, match="failed to start"):
        server.request({"X": X, "y": np.concatenate([y, np.full(h, np.nan)])}, expected_len=h)


def test_forecaster_input_checks():
    idx = pd.date_range("2025-01-01", periods=48, freq="h")
    X = pd.DataFrame({"temp": np.zeros(48)}, index=idx)
    m = tabpfn3_model.TabPFN35TableForecaster_CalFix()
    with pytest.raises(ValueError):
        m.fit(np.zeros(48), X.reset_index(drop=True))            # no DatetimeIndex
    with pytest.raises(RuntimeError):
        m.predict(24, X)                                          # not fitted


def test_missing_environment_message():
    srv = ext_server.ExtServer("X", ".does_not_exist_venv", "run_tabpfn3_server.py", "bash setup_x.sh")
    ext_server._servers.remove(srv)
    with pytest.raises(RuntimeError, match="bash setup_x.sh"):
        srv.get()


def test_keys_and_names():
    pytest.importorskip("tabpfn_time_series")       # run_experiments imports every model library
    pytest.importorskip("xgboost")
    import run_experiments as rx
    keys = [k for k in rx.MODEL_KEYS if k.startswith("tabpfn35t")]
    assert [m.name for m in rx.build_models(None, keys=keys)] == [
        "TabPFN35T_CalFix", "TabPFN35T_CalFix_NoWeather", "TabPFN35T_CalFix_WeatherOnly",
        "TabPFN35T", "TabPFN35T_NoWeather"]
