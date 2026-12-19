"""
NVIDIA Kumo Tabular forecasters.
forecasting/models/kumo_model.py

Kumo Tabular is a tabular in-context regressor (like TabPFN), not a time-series
model. It is used exactly like TabPFN-TS: the features are the ones TabPFN-TS
builds (running index, calendar features, automatically detected seasonality)
plus, in the weather variant, every covariate column. They are computed here
with the tabpfn-time-series code itself (same functions, same defaults as
TabPFNTSPipeline), so the only difference to TabPFN is the model.

The model runs in a persistent server process in its own environment
(.kumo_venv, run_kumo_server.py), one server per model size, started on first
use. Zero-shot, no tuning. Point forecast = median.

Three sizes (kumo_settings.KUMO_SIZES), each its own model in the results:
  KumoForecaster(size)            -> "Kumo_Small" / "Kumo_Medium" / "Kumo_Large"
  KumoForecaster_NoWeather(size)  -> "..._NoWeather" (temporal features only)
  KumoForecaster_HolSeason(size)  -> "..._HolSeason" (+ holiday and season, no weather; not part of this paper)

needs_datetime = True: run_experiments attaches a real DatetimeIndex to
X_train/X_test, as for TabPFN.
"""
import atexit
import os
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from models.base import BaseForecaster, HOLSEASON_NAME_SUFFIX
from models.kumo_settings import KUMO_SEED, KUMO_SIZES, kumo_model_name

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_VENV_PYTHON = _REPO_ROOT / ".kumo_venv" / "bin" / "python"
_SERVER = _REPO_ROOT / "forecasting" / "servers" / "run_kumo_server.py"

# TabPFN-TS features (shared with the XGBoost_TS models): models/ts_features.py
from models.ts_features import (  # noqa: E402
    context_df as _context_df,
    featurize as _featurize,
    future_df as _future_df,
)


# ---------------------------------------------------------------------------
# Persistent server processes (one per size)
# ---------------------------------------------------------------------------
class _Server:
    def __init__(self, size: str):
        self.size = size
        self.proc = None
        self.stderr = None
        self.info = {}      # key=value pairs of the READY line
        self.lock = threading.Lock()

    def stderr_tail(self, n_lines: int = 30) -> str:
        if self.stderr is None:
            return ""
        try:
            self.stderr.seek(0)
            text = self.stderr.read().decode("utf-8", errors="replace")
        except (OSError, ValueError):
            return ""
        lines = [l for l in text.splitlines() if l.strip()]
        if not lines:
            return ""
        return "\nKumo server stderr (last lines):\n" + "\n".join(lines[-n_lines:])

    def get(self):
        with self.lock:
            if self.proc is None or self.proc.poll() is not None:
                if not _VENV_PYTHON.exists():
                    raise RuntimeError(f"{_VENV_PYTHON} not found. Create the Kumo environment: "
                                       f"bash slurm/setup_kumo_env.sh")
                if self.stderr is not None:
                    self.stderr.close()
                self.stderr = tempfile.TemporaryFile()
                self.proc = subprocess.Popen(
                    [str(_VENV_PYTHON), str(_SERVER), "--size", self.size,
                     "--num-estimators", str(KUMO_SIZES[self.size]), "--seed", str(KUMO_SEED)],
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.stderr, text=True,
                )
                ready = self.proc.stdout.readline().strip()
                if not ready.startswith("READY|"):
                    raise RuntimeError(f"Kumo server failed to start: {ready!r}{self.stderr_tail()}")
                self.info = dict(kv.split("=", 1) for kv in ready.split("|")[1:])
                if (self.info.get("size") != self.size
                        or self.info.get("num_estimators") != str(KUMO_SIZES[self.size])):
                    raise RuntimeError(f"Kumo server started with other settings than asked: {ready!r}")
                print(f"Kumo server: {ready}", flush=True)
        return self.proc


_servers = {}


def _server(size: str) -> _Server:
    if size not in _servers:
        _servers[size] = _Server(size)
    return _servers[size]


@atexit.register
def _cleanup():
    for s in _servers.values():
        if s.proc and s.proc.poll() is None:
            s.proc.terminate()


# ---------------------------------------------------------------------------
# Shared inference helper
# ---------------------------------------------------------------------------
def _run_kumo(size: str, context_df: pd.DataFrame, future_df: pd.DataFrame, horizon: int,
              calfix: bool = False, max_context_length: Optional[int] = None) -> np.ndarray:
    # calfix only when set: the call of the uncorrected models stays as it was
    train_X, train_y, test_X = _featurize(context_df, future_df, **({"calfix": True} if calfix else {}),
                                          **({"max_context_length": max_context_length} if max_context_length else {}))
    if len(test_X) != horizon:
        raise RuntimeError(f"{len(test_X)} future rows, expected {horizon}")
    if not np.all(np.isfinite(train_y)):
        raise ValueError("y_train contains NaN/inf")

    # server input: feature matrix (column names do not matter to the model),
    # context rows first, then the forecast rows with y = NaN
    X = pd.concat([train_X, test_X], ignore_index=True).to_numpy(dtype=float)
    y_all = np.concatenate([train_y, np.full(horizon, np.nan)])

    fd_in, in_path = tempfile.mkstemp(suffix=".npz")
    fd_out, out_path = tempfile.mkstemp(suffix=".npy")
    os.close(fd_in)
    os.close(fd_out)
    srv = _server(size)
    try:
        np.savez(in_path, X=X, y=y_all)
        proc = srv.get()
        proc.stdin.write(f"{in_path}|{out_path}\n")
        proc.stdin.flush()
        response = proc.stdout.readline().strip()
        if response != f"OK|{out_path}":
            tail = "" if response.startswith("ERROR|") else srv.stderr_tail()
            raise RuntimeError(f"Kumo server error: {response!r}{tail}")
        y_pred = np.load(out_path)
    finally:
        for p in (in_path, out_path):
            try:
                os.remove(p)
            except OSError:
                pass

    if len(y_pred) != horizon:
        raise RuntimeError(f"Kumo returned {len(y_pred)} values, expected {horizon}")
    if not np.all(np.isfinite(y_pred)):
        raise RuntimeError("Kumo returned non-finite values")
    return y_pred


# ---------------------------------------------------------------------------
# With covariates
# ---------------------------------------------------------------------------
class KumoForecaster(BaseForecaster):

    needs_datetime = True
    calfix = False      # True: corrected calendar features (models/calendar_fix.py)

    def __init__(self, size: str):
        super().__init__(kumo_model_name(size, weather=True), use_covariates=True)
        self.size = size
        self._context = None

    def fit(self, y_train: np.ndarray, X_train: Optional[pd.DataFrame] = None) -> None:
        if X_train is None or not isinstance(X_train.index, pd.DatetimeIndex):
            raise ValueError("KumoForecaster requires X_train with a DatetimeIndex "
                             "(needs_datetime is handled in run_experiments)")
        self._context = _context_df(y_train, X_train, with_covariates=True)
        self._is_fitted = True

    def predict(self, horizon: int, X_future: Optional[pd.DataFrame] = None) -> np.ndarray:
        if not self._is_fitted:
            raise RuntimeError("Must call fit() before predict()")
        if X_future is None or not isinstance(X_future.index, pd.DatetimeIndex):
            raise ValueError("KumoForecaster requires X_future with a DatetimeIndex")
        return _run_kumo(self.size, self._context, _future_df(X_future, horizon, True), horizon,
                         **({"calfix": True} if self.calfix else {}),
                         max_context_length=getattr(self, "max_context_length", None))

    def reset(self) -> None:
        super().reset()
        self._context = None


# ---------------------------------------------------------------------------
# Holiday + season, no weather (not part of this paper)
# ---------------------------------------------------------------------------
class KumoForecaster_HolSeason(KumoForecaster):
    """"Kumo_<Size>_HolSeason": same model and features as KumoForecaster; the
    experiment passes only the holiday and season columns (holiday_season_only),
    and the degraded scenarios are skipped."""

    holiday_season_only = True

    def __init__(self, size: str):
        super().__init__(size)
        self.name = kumo_model_name(size, weather=True) + HOLSEASON_NAME_SUFFIX


# ---------------------------------------------------------------------------
# No covariates
# ---------------------------------------------------------------------------
class KumoForecaster_NoWeather(BaseForecaster):

    needs_datetime = True
    calfix = False      # True: corrected calendar features (models/calendar_fix.py)

    def __init__(self, size: str):
        super().__init__(kumo_model_name(size, weather=False), use_covariates=False)
        self.size = size
        self._context = None

    def fit(self, y_train: np.ndarray, X_train: Optional[pd.DataFrame] = None) -> None:
        if X_train is None or not isinstance(X_train.index, pd.DatetimeIndex):
            raise ValueError("KumoForecaster_NoWeather requires X_train with a DatetimeIndex")
        self._context = _context_df(y_train, X_train, with_covariates=False)
        self._is_fitted = True

    def predict(self, horizon: int, X_future: Optional[pd.DataFrame] = None) -> np.ndarray:
        if not self._is_fitted:
            raise RuntimeError("Must call fit() before predict()")
        if X_future is None or not isinstance(X_future.index, pd.DatetimeIndex):
            raise ValueError("KumoForecaster_NoWeather requires X_future with a DatetimeIndex")
        return _run_kumo(self.size, self._context, _future_df(X_future, horizon, False), horizon,
                         **({"calfix": True} if self.calfix else {}),
                         max_context_length=getattr(self, "max_context_length", None))

    def reset(self) -> None:
        super().reset()
        self._context = None


# ---------------------------------------------------------------------------
# Corrected calendar features (models/calendar_fix.py): "Kumo_<Size>_CalFix",
# "..._CalFix_NoWeather", "..._CalFix_HolSeason"; new names, same model and server
# ---------------------------------------------------------------------------
class KumoForecaster_CalFix(KumoForecaster):
    calfix = True

    def __init__(self, size: str):
        super().__init__(size)
        self.name = kumo_model_name(size, weather=True) + "_CalFix"


class KumoForecaster_CalFix_NoWeather(KumoForecaster_NoWeather):
    calfix = True

    def __init__(self, size: str):
        super().__init__(size)
        self.name = kumo_model_name(size, weather=True) + "_CalFix_NoWeather"


class KumoForecaster_CalFix_HolSeason(KumoForecaster_CalFix):
    holiday_season_only = True

    def __init__(self, size: str):
        super().__init__(size)
        self.name = kumo_model_name(size, weather=True) + "_CalFix" + HOLSEASON_NAME_SUFFIX

