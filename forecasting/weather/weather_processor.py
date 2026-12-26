"""
Weather inputs of a scenario: selects the columns and, in the degraded scenarios, adds the simulated forecast
errors to the test window (nwp_error_model.py).
"""

import zlib

import pandas as pd
from typing import List, Optional
from config import ForecastConfig
from weather.weather_degradation import (
    prepare_degradation_parameters,
)
from weather.nwp_error_model import load_error_model, to_utc



def city_seed_term(dataset_name):
    """City part of the degradation seed: 10,000,000 x (CRC32 of the dataset name mod 1000), so the cities draw
    different random numbers for the same horizon and fold. 0 if no name."""
    if not dataset_name:
        return 0
    return 10_000_000 * (zlib.crc32(str(dataset_name).encode()) % 1000)


class WeatherProcessor:
    """
    Orchestrates weather data preparation for different scenarios.

    Scenarios: clean_only (observed weather) and the keys of config.degradation_scales (simulated forecast errors in the
    test window). All use the same columns: weather, holiday and season.

    Parameters
    ----------
    config : ForecastConfig
        Configuration object with weather settings

    Attributes
    ----------
    config : ForecastConfig
        Stored configuration
    degradation_params : dict or None
        Cached degradation parameters (computed from training data)
    """
    
    def __init__(self, config: ForecastConfig):
        self.config = config
        self.degradation_params = None
        # What the last degraded test window used (forecast start, lead times, replayed run, settings)
        self.last_degradation_info = None

    def get_weather_columns(self, scenario: str) -> List[str]:
        """
        Get list of weather columns for a given scenario.

        Parameters
        ----------
        scenario : str
            'clean_only' or a degraded scenario (config.degradation_scales)

        Returns
        -------
        List[str]
            Weather column names to use for this scenario
        """
        if scenario == "clean_only" or self.config.is_degraded(scenario):
            degradable_vars = list(self.config.weather_degradation_mapping.keys())

            # Ensure order matches original weather_covariates
            ordered_vars = [
                var for var in self.config.weather_covariates
                if var in degradable_vars
            ]

            # Also include non-degradable covariates (e.g. holiday, season)
            for col in [self.config.holiday_col, self.config.season_col]:
                if col and col in self.config.weather_covariates:
                    ordered_vars.append(col)

            return ordered_vars

        else:
            raise ValueError(
                f"Unknown scenario: {scenario}. "
                f"Must be one of: {self.config.weather_scenarios}"
            )

    def get_holiday_season_columns(self) -> List[str]:
        """
        [holiday_col, season_col]: the covariates that the weather-only variants do not get.
        Needs config.weather_covariates after load_and_prepare_data() (which appends holiday and
        season). Raises if either column is missing.
        """
        cols = [c for c in (self.config.holiday_col, self.config.season_col)
                if c and c in self.config.weather_covariates]
        if len(cols) != 2:
            raise ValueError(
                f"expected holiday_col {self.config.holiday_col!r} and "
                f"season_col {self.config.season_col!r} in config.weather_covariates, found {cols}. "
                f"Load the data with load_and_prepare_data() first."
            )
        return cols

    def prepare_weather_data(
        self,
        df: pd.DataFrame,
        scenario: str,
        horizon: int,
        fold_idx: int,
        split: str = "train"
    ) -> Optional[pd.DataFrame]:
        """
        Prepare weather data for a specific scenario and fold.

        Parameters
        ----------
        df : pd.DataFrame
            Full dataframe (train or test) with all columns
        scenario : str
            'clean_only' or a degraded scenario (config.degradation_scales)
        horizon : int
            Forecast horizon in hours
        fold_idx : int
            CV fold index for seed generation
        split : str, default='train'
            'train': observed weather in every scenario, as an operator has it for past periods.
            'test': simulated forecast errors in the degraded scenarios; needs config.date_col in df.

        Returns
        -------
        pd.DataFrame
            Weather covariates prepared for this scenario
            Contains only the selected weather columns

        Notes
        -----
        The train split must be prepared before the test split of the same fold.

        Examples
        --------
        >>> processor = WeatherProcessor(config)
        >>> # Training data — always clean (observed weather)
        >>> X_train = processor.prepare_weather_data(
        ...     train_df, 'degraded', horizon=24, fold_idx=5, split='train'
        ... )
        >>> # Test data — simulated forecast errors
        >>> X_test = processor.prepare_weather_data(
        ...     test_df, 'degraded', horizon=24, fold_idx=5, split='test'
        ... )
        """
        weather_cols = self.get_weather_columns(scenario)
        
        weather_df = df[weather_cols].copy()

        degraded = self.config.is_degraded(scenario)

        # Degradation parameters (solar cap, wet-hour share) come from the clean training fold,
        # which is always prepared before the test fold.
        if degraded and split == "train":
            # over the last scale_hours hours
            self.degradation_params = prepare_degradation_parameters(
                weather_df.iloc[-self.config.scale_hours:],
                self.config.weather_degradation_mapping
            )

        if degraded and split == "test":
            date_col = self.config.date_col
            timestamps = df[date_col] if date_col and date_col in df.columns else None
            weather_df = self.degrade_dataframe(
                weather_df,
                horizon,
                fold_idx,
                noise_scale=self.config.degradation_scales[scenario],
                timestamps=timestamps,
            )
        
        return weather_df
    
    def degrade_dataframe(
        self,
        df: pd.DataFrame,
        horizon: int,
        fold_idx: int,
        noise_scale: float = 1.0,
        timestamps=None,
    ) -> pd.DataFrame:
        """
        Add simulated forecast errors to the weather of one test window.

        Parameters
        ----------
        df : pd.DataFrame
            Weather dataframe with degradable columns (test split only)
        horizon : int
            Forecast horizon in hours.  Also the number of
            rows in df for a single test window.
        fold_idx : int
            CV fold index for seed generation
        noise_scale : float, default=1.0
            Factor applied to the error magnitudes (config.degradation_scales
            of the scenario; 1.0 = calibrated error model)
        timestamps : array-like, optional
            Local timestamps of the rows (config.date_col, time zone
            config.timezone). Required for the measured NWP model.

        Returns
        -------
        pd.DataFrame
            Degraded weather dataframe

        Notes
        -----
        Seed calculation:
        - seed = base_seed + 10000 * horizon + fold_idx
          + city_seed_term(config.dataset_name), so the cities draw different
          random numbers
        - The seed does not depend on noise_scale, so all degraded scenarios
          of a (horizon, fold) use the same random numbers; only the error
          magnitude differs (common random numbers).
        - Unique per (horizon, fold) as long as fold_idx < 10000.

        Lead times and settings of the errors (config.nwp_*): weather/nwp_error_model.py.
        """
        # Seed unique per (horizon, fold): fold_idx < 10000 for all horizons
        if not 0 <= fold_idx < 10000:
            raise ValueError(
                f"fold_idx={fold_idx} out of range [0, 10000): degradation seeds "
                f"would collide across horizons"
            )
        horizon_seed = self.config.degradation_seed + 10000 * horizon + fold_idx

        # Degradation parameters computed from the training fold
        if self.degradation_params is None:
            raise RuntimeError(
                "degradation_params not set: prepare the train split of this fold "
                "(degraded scenario) before the test split"
            )

        # One total-precipitation column per city (mm, rain + melted snow);
        # snow depth has its own type ('snow_depth', persistence forecast)
        precip_cols = [c for c, t in self.config.weather_degradation_mapping.items()
                       if t == "precipitation"]
        if len(precip_cols) > 1:
            raise ValueError(
                f"weather_degradation_mapping has {len(precip_cols)} precipitation columns "
                f"{precip_cols}; expected one total-precipitation column (snow depth: "
                f"type 'snow_depth')"
            )

        if timestamps is None:
            raise ValueError(
                "The measured NWP error model needs the timestamps of the test "
                f"rows (column {self.config.date_col!r})"
            )
        if not self.config.nwp_calibration_file:
            raise ValueError("config.nwp_calibration_file is not set for this city")
        model = load_error_model(self.config.nwp_calibration_file)
        times_utc = to_utc(timestamps, self.config.timezone)
        # different random numbers per city
        horizon_seed += city_seed_term(self.config.dataset_name)
        df_degraded, info = model.degrade(
            df,
            times_utc,
            self.config.weather_degradation_mapping,
            self.degradation_params,
            seed=horizon_seed,
            noise_scale=noise_scale,
            run_hours=tuple(self.config.nwp_run_hours_utc),
            delay_h=self.config.nwp_availability_delay_h,
            season_days=self.config.nwp_season_window_days,
            fresh_forecast=self.config.nwp_fresh_forecast,
            remove_bias=self.config.nwp_remove_bias,
            seasonal_rain=self.config.nwp_seasonal_rain,
            rain_intensity_dependent=self.config.nwp_rain_intensity_dependent,
            rain_frequency_unbiased=self.config.nwp_rain_frequency_unbiased,
            rain_amount_unbiased=self.config.nwp_rain_amount_unbiased,
            mean_preserving_caps=self.config.nwp_mean_preserving_caps,
            past_runs_only=getattr(self.config, "nwp_past_runs_only", False),
        )
        self.last_degradation_info = info
        return df_degraded
