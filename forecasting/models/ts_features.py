"""
The TabPFN-TS feature table (Hoo et al.), built with the tabpfn-time-series code
itself. Shared by the models that treat the time series as a table: Kumo
(kumo_model.py) and XGBoost_TS (xgboost_ts_model.py, tune_xgboost_ts.py).

Features = running index, calendar features and automatically detected seasonality
(the default feature generators of TabPFNTSPipeline), plus every covariate column
that is present in both the context and the future frame. No lagged demand.

Needs tabpfn-time-series (1.0.9 in the main environment); imported lazily so that
the module can be imported without it.
"""
import numpy as np
import pandas as pd

ITEM = "series_1"          # same item id as the TabPFN wrappers
MAX_CONTEXT_LENGTH = 4096  # TabPFNTSPipeline default (never reached: context = 2,184 h)
# Expanding training window (config.train_window): no cut, the whole history is used
NO_CONTEXT_LIMIT = 10**9


def featurize(context_df: pd.DataFrame, future_df: pd.DataFrame, calfix: bool = False,
              max_context_length: int = MAX_CONTEXT_LENGTH):
    """
    (train_X, train_y, test_X) exactly as TabPFNTSPipeline.predict() hands them
    to TabPFN (tabpfn-time-series 1.0.9): the same preprocessing functions and
    the same default feature generators (RunningIndexFeature, CalendarFeature,
    AutoSeasonalFeature). calfix=True: the corrected calendar feature instead
    (models/calendar_fix.py, the _CalFix models); everything else unchanged.
    """
    from tabpfn_time_series import FeatureTransformer, TimeSeriesDataFrame
    from tabpfn_time_series.pipeline import (
        TABPFN_TS_DEFAULT_FEATURES,
        _preprocess_context,
        _preprocess_covariates,
        _preprocess_future,
    )

    context_tsdf = TimeSeriesDataFrame.from_data_frame(context_df)
    future_tsdf = TimeSeriesDataFrame.from_data_frame(future_df)

    context_tsdf = _preprocess_context(context_tsdf, max_context_length)
    future_tsdf = _preprocess_future(future_tsdf)
    context_tsdf, future_tsdf = _preprocess_covariates(context_tsdf, future_tsdf)
    if calfix:
        from models.calendar_fix import CALFIX_FEATURES as features
    else:
        features = TABPFN_TS_DEFAULT_FEATURES
    context_tsdf, future_tsdf = FeatureTransformer(features).transform(
        context_tsdf, future_tsdf
    )

    train = pd.DataFrame(context_tsdf).reset_index(drop=True)
    test = pd.DataFrame(future_tsdf).reset_index(drop=True)
    train_y = train["target"].to_numpy(dtype=float)
    train_X = train.drop(columns=["target"])
    test_X = test.drop(columns=["target"])
    if list(train_X.columns) != list(test_X.columns):
        raise RuntimeError("train and test feature columns differ")
    return train_X, train_y, test_X


def context_df(y_train, X_train: pd.DataFrame, with_covariates: bool) -> pd.DataFrame:
    df = pd.DataFrame({"item_id": ITEM, "timestamp": X_train.index, "target": np.asarray(y_train, dtype=float)})
    if with_covariates:
        for col in X_train.columns:
            df[col] = X_train[col].values
    return df


def future_df(X_future: pd.DataFrame, horizon: int, with_covariates: bool) -> pd.DataFrame:
    df = pd.DataFrame({"item_id": ITEM, "timestamp": X_future.index[:horizon]})
    if with_covariates:
        for col in X_future.columns:
            df[col] = X_future[col].values[:horizon]
    return df
