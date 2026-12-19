"""
Base forecaster class that all models inherit from.
"""
from abc import ABC, abstractmethod
from typing import Optional
import numpy as np
import pandas as pd

# Holiday + season variants (not part of this paper): covariates = holiday and
# season only, no weather. Model name = name of the weather variant + HOLSEASON_NAME_SUFFIX
# (e.g. "TabPFN_HolSeason"), model key + HOLSEASON_KEY_SUFFIX (e.g. "tabpfn_holseason"),
# tuning scenario HOLSEASON_SCENARIO (tune_xgboost.py / tune_xgboost_ts.py --scenario).
HOLSEASON_NAME_SUFFIX = "_HolSeason"
HOLSEASON_KEY_SUFFIX = "_holseason"
HOLSEASON_SCENARIO = "holiday_season"
# Weather-only variants (revision): the weather covariates WITHOUT holiday and
# season; degraded like the full variants. Model name = weather variant + WEATHERONLY_NAME_SUFFIX
# (e.g. "XGBoost_WeatherOnly"), key + WEATHERONLY_KEY_SUFFIX, tuning scenario WEATHERONLY_SCENARIO.
WEATHERONLY_NAME_SUFFIX = "_WeatherOnly"
WEATHERONLY_KEY_SUFFIX = "_weatheronly"
WEATHERONLY_SCENARIO = "weather_only"


def uses_weather(model) -> bool:
    """True if the model gets weather covariates, i.e. its degraded-scenario run
    differs from clean_only. False for models without covariates and for the
    holiday + season variants (holiday and season are never degraded)."""
    return bool(model.use_covariates) and not getattr(model, "holiday_season_only", False)


class BaseForecaster(ABC):
    """
    Abstract base class for all forecasting models.
    Ensures consistent interface across different model types.
    """

    # True: the experiment fits this model's CV folds in parallel worker
    # processes (fold_runner.py), one math thread each. Only for CPU-bound
    # models that fit each fold from scratch (SARIMAX); False runs the folds
    # one after another.
    parallel_folds = False

    # True (with use_covariates=True): the covariates are holiday + season only, in
    # every scenario (fold_runner.prepare_fold_inputs). The degraded scenarios are
    # skipped, as for models without covariates (see uses_weather()).
    holiday_season_only = False

    # True (with use_covariates=True): the weather covariates only, without holiday and season
    # (fold_runner.prepare_fold_inputs); the degraded scenarios run as for the full variant.
    weather_only = False

    def __init__(self, name: str, use_covariates: bool = False, use_time_features: bool = False):
        """
        Initialize the forecaster.
        
        Parameters:
        -----------
        name : str
            Name identifier for the model
        use_covariates : bool
            Whether this model uses exogenous covariates
        use_time_features : bool
            Whether calendar time features (hour, dayofweek, etc.) should be
            appended to X by the pipeline. Only True for XGBoost — TabPFN
            generates its own internally, SARIMAX handles seasonality via its
            seasonal order.
        """
        self.name = name
        self.use_covariates = use_covariates
        self.use_time_features = use_time_features
        self._is_fitted = False
        
    @abstractmethod
    def fit(self, y_train: np.ndarray, X_train: Optional[pd.DataFrame] = None) -> None:
        """
        Fit the forecasting model.
        
        Parameters:
        -----------
        y_train : np.ndarray
            Training target values (historical observations)
        X_train : pd.DataFrame, optional
            Training covariates/features (if model uses them)
        """
        pass
    
    @abstractmethod
    def predict(self, horizon: int, X_future: Optional[pd.DataFrame] = None) -> np.ndarray:
        """
        Generate forecasts for future time steps.
        
        Parameters:
        -----------
        horizon : int
            Number of steps ahead to forecast
        X_future : pd.DataFrame, optional
            Future covariates (if model uses them)
            
        Returns:
        --------
        np.ndarray
            Forecast values of shape (horizon,)
        """
        pass
    
    def reset(self) -> None:
        """
        Reset model state between CV folds.
        Override if model maintains internal state.
        """
        self._is_fitted = False
    
    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name='{self.name}', use_covariates={self.use_covariates})"