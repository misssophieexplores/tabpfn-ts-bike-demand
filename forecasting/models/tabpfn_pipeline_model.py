"""
TabPFN-TS Pipeline forecasting models (new API).

Uses TabPFNTSPipeline introduced in the updated tabpfn-time-series release.
Covariates are passed directly as extra columns — no manual FeatureTransformer needed.
Context length and truncation are handled internally by the pipeline.

Three variants:
  - TabPFNPipelineForecaster:            WITH weather covariates     (model name "TabPFN")
  - TabPFNPipelineForecaster_NoWeather:  WITHOUT weather covariates  (model name "TabPFN_NoWeather")
  - TabPFNPipelineForecaster_HolSeason:  holiday + season, no weather (model name "TabPFN_HolSeason", not part of this paper)

The TabPFN model is pinned to TabPFN v2.5 (TABPFN_MODEL_CONFIG). Without the
pin, the checkpoint depends on the installed tabpfn-time-series version
(e.g. 1.0.10: TabPFN v2; 1.1.0 and 1.2.0: TabPFN v3; 1.3.0: TabPFN v3.5).

Both set needs_datetime = True so run_experiments.py attaches a real
DatetimeIndex to X_train/X_test from the dataset's date column.
"""

import os
os.environ['TABPFN_ALLOW_CPU_LARGE_DATASET'] = '1'

import torch
# torch.set_num_threads(1)

from tqdm import tqdm
from functools import partialmethod
tqdm.__init__ = partialmethod(tqdm.__init__, disable=True)

import numpy as np
import pandas as pd
from typing import Optional

from models.base import BaseForecaster, HOLSEASON_NAME_SUFFIX, WEATHERONLY_NAME_SUFFIX
from tabpfn_time_series import TabPFNTSPipeline, TabPFNMode
from tabpfn_time_series.pipeline import TABPFN_TS_DEFAULT_FEATURES
from models.calendar_fix import CALFIX_FEATURES

# TabPFN v2.5 regressor, default checkpoint (tabpfn downloads it on first use)
TABPFN_MODEL_CONFIG = {"model_path": "tabpfn-v2.5-regressor-v2.5_default.ckpt"}
if os.environ.get("MODEL_SEED"):           # seed runs (methods review R8); unset = TabPFN's default seed
    TABPFN_MODEL_CONFIG["random_state"] = int(os.environ["MODEL_SEED"])


def free_gpu_memory():
    """Return the GPU memory cached by PyTorch to the driver after every forecast. Several model processes
    (servers of other models, TabPFN-2.5 in the main process) share ONE GPU in a job; PyTorch keeps its peak
    memory cached, so a model that ran first would otherwise starve the next ones (out of memory, run of
    15 Nov). Does not change any forecast."""
    try:
        import gc
        import torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


class TabPFNPipelineForecaster(BaseForecaster):
    """
    TabPFN-TS forecaster using the new TabPFNTSPipeline API, WITH weather covariates.

    Covariates are included as extra columns in context_df and future_df.
    Context length is handled internally by the pipeline.
    """

    needs_datetime = True
    # feature generators of the pipeline: the library default; the _CalFix models
    # use the corrected calendar feature (models/calendar_fix.py)
    temporal_features = TABPFN_TS_DEFAULT_FEATURES

    def __init__(self, tabpfn_mode: TabPFNMode = TabPFNMode.LOCAL):
        super().__init__("TabPFN", use_covariates=True)
        self.tabpfn_mode = tabpfn_mode
        self.pipeline = None
        self.context_df = None
        self.last_timestamp = None

    def fit(self, y_train: np.ndarray, X_train: Optional[pd.DataFrame] = None) -> None:
        """
        Store training context. Pipeline is zero-shot — no actual training occurs.

        Parameters
        ----------
        y_train : np.ndarray
            Training target values.
        X_train : pd.DataFrame
            Must have a DatetimeIndex (set by run_experiments.py).
            Weather covariates are included as extra columns.
        """
        if hasattr(torch.backends, 'mps'):
            torch.backends.mps.is_available = lambda: False

        if X_train is None or not isinstance(X_train.index, pd.DatetimeIndex):
            raise ValueError(
                "TabPFNPipelineForecaster requires X_train with a DatetimeIndex. "
                "Ensure needs_datetime=True is handled in run_experiments.py."
            )

        context_df = pd.DataFrame({
            'item_id': 'series_1',
            'timestamp': X_train.index,
            'target': y_train,
        })

        for col in X_train.columns:
            context_df[col] = X_train[col].values

        self.context_df = context_df
        self.last_timestamp = X_train.index[-1]
        self.pipeline = TabPFNTSPipeline(
            tabpfn_mode=self.tabpfn_mode,
            tabpfn_model_config=TABPFN_MODEL_CONFIG,
            temporal_features=self.temporal_features,
            **({"max_context_length": self.max_context_length} if getattr(self, "max_context_length", None) else {}),
        )
        self._is_fitted = True

    def predict(self, horizon: int, X_future: Optional[pd.DataFrame] = None) -> np.ndarray:
        """
        Parameters
        ----------
        horizon : int
        X_future : pd.DataFrame
            Must have a DatetimeIndex. Weather covariates as columns.
        """
        if not self._is_fitted:
            raise RuntimeError("Model must be fitted before predicting")

        if X_future is None or not isinstance(X_future.index, pd.DatetimeIndex):
            raise ValueError(
                "TabPFNPipelineForecaster requires X_future with a DatetimeIndex."
            )

        future_df = pd.DataFrame({
            'item_id': 'series_1',
            'timestamp': X_future.index[:horizon],
        })

        for col in X_future.columns:
            future_df[col] = X_future[col].values[:horizon]

        try:
            pred_df = self.pipeline.predict_df(
                context_df=self.context_df,
                future_df=future_df,
            )
        finally:
            free_gpu_memory()

        return pred_df['target'].values

    def reset(self) -> None:
        super().reset()
        self.pipeline = None
        self.context_df = None
        self.last_timestamp = None


class TabPFNPipelineForecaster_HolSeason(TabPFNPipelineForecaster):
    """
    TabPFN-TS with holiday and season, without weather (model name
    "TabPFN_HolSeason", not part of this paper). Same model and pipeline as TabPFN; the
    experiment passes only the holiday and season columns (holiday_season_only),
    and the degraded scenarios are skipped.
    """

    holiday_season_only = True

    def __init__(self, tabpfn_mode: TabPFNMode = TabPFNMode.LOCAL):
        super().__init__(tabpfn_mode=tabpfn_mode)
        self.name = "TabPFN" + HOLSEASON_NAME_SUFFIX


class TabPFNPipelineForecaster_NoWeather(BaseForecaster):
    """
    TabPFN-TS forecaster using the new TabPFNTSPipeline API, WITHOUT weather covariates.

    Univariate only — X_train columns are ignored, but DatetimeIndex is still used
    for timestamps.
    """

    needs_datetime = True
    temporal_features = TABPFN_TS_DEFAULT_FEATURES   # see TabPFNPipelineForecaster

    def __init__(self, tabpfn_mode: TabPFNMode = TabPFNMode.LOCAL):
        super().__init__("TabPFN_NoWeather", use_covariates=False)
        self.tabpfn_mode = tabpfn_mode
        self.pipeline = None
        self.context_df = None
        self.last_timestamp = None

    def fit(self, y_train: np.ndarray, X_train: Optional[pd.DataFrame] = None) -> None:
        """
        Parameters
        ----------
        y_train : np.ndarray
        X_train : pd.DataFrame
            Must have a DatetimeIndex. Columns are ignored (univariate).
        """
        if hasattr(torch.backends, 'mps'):
            torch.backends.mps.is_available = lambda: False

        if X_train is None or not isinstance(X_train.index, pd.DatetimeIndex):
            raise ValueError(
                "TabPFNPipelineForecaster_NoWeather requires X_train with a DatetimeIndex. "
                "Ensure needs_datetime=True is handled in run_experiments.py."
            )

        self.context_df = pd.DataFrame({
            'item_id': 'series_1',
            'timestamp': X_train.index,
            'target': y_train,
        })

        self.last_timestamp = X_train.index[-1]
        self.pipeline = TabPFNTSPipeline(
            tabpfn_mode=self.tabpfn_mode,
            tabpfn_model_config=TABPFN_MODEL_CONFIG,
            temporal_features=self.temporal_features,
            **({"max_context_length": self.max_context_length} if getattr(self, "max_context_length", None) else {}),
        )
        self._is_fitted = True

    def predict(self, horizon: int, X_future: Optional[pd.DataFrame] = None) -> np.ndarray:
        """
        Parameters
        ----------
        horizon : int
        X_future : pd.DataFrame
            Must have a DatetimeIndex. Columns are ignored (univariate).
        """
        if not self._is_fitted:
            raise RuntimeError("Model must be fitted before predicting")

        if X_future is None or not isinstance(X_future.index, pd.DatetimeIndex):
            raise ValueError(
                "TabPFNPipelineForecaster_NoWeather requires X_future with a DatetimeIndex."
            )

        future_df = pd.DataFrame({
            'item_id': 'series_1',
            'timestamp': X_future.index[:horizon],
        })

        try:
            pred_df = self.pipeline.predict_df(
                context_df=self.context_df,
                future_df=future_df,
            )
        finally:
            free_gpu_memory()

        return pred_df['target'].values

    def reset(self) -> None:
        super().reset()
        self.pipeline = None
        self.context_df = None
        self.last_timestamp = None


# ---------------------------------------------------------------------------
# Corrected calendar features (models/calendar_fix.py): same model, pipeline and
# inputs; only the calendar sin/cos use 2*pi*index/period instead of the library's
# period - 1. New names, so the results of the models above stay as they are.
# ---------------------------------------------------------------------------
class TabPFNPipelineForecaster_CalFix(TabPFNPipelineForecaster):
    """TabPFN-TS with weather covariates, corrected calendar features ("TabPFN_CalFix")."""

    temporal_features = CALFIX_FEATURES

    def __init__(self, tabpfn_mode: TabPFNMode = TabPFNMode.LOCAL):
        super().__init__(tabpfn_mode=tabpfn_mode)
        self.name = "TabPFN_CalFix"


class TabPFNPipelineForecaster_CalFix_NoWeather(TabPFNPipelineForecaster_NoWeather):
    """TabPFN-TS without covariates, corrected calendar features ("TabPFN_CalFix_NoWeather")."""

    temporal_features = CALFIX_FEATURES

    def __init__(self, tabpfn_mode: TabPFNMode = TabPFNMode.LOCAL):
        super().__init__(tabpfn_mode=tabpfn_mode)
        self.name = "TabPFN_CalFix_NoWeather"


class TabPFNPipelineForecaster_CalFix_HolSeason(TabPFNPipelineForecaster_CalFix):
    """TabPFN-TS with holiday + season, corrected calendar features ("TabPFN_CalFix_HolSeason")."""

    holiday_season_only = True

    def __init__(self, tabpfn_mode: TabPFNMode = TabPFNMode.LOCAL):
        super().__init__(tabpfn_mode=tabpfn_mode)
        self.name = "TabPFN_CalFix" + HOLSEASON_NAME_SUFFIX



class TabPFNPipelineForecaster_CalFix_WeatherOnly(TabPFNPipelineForecaster_CalFix):
    """TabPFN-TS with the weather covariates, without holiday and season, corrected calendar
    features ("TabPFN_CalFix_WeatherOnly", revision). Degraded like TabPFN_CalFix."""

    weather_only = True

    def __init__(self, tabpfn_mode: TabPFNMode = TabPFNMode.LOCAL):
        super().__init__(tabpfn_mode=tabpfn_mode)
        self.name = "TabPFN_CalFix" + WEATHERONLY_NAME_SUFFIX
