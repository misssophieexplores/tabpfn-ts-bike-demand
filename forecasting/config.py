"""
Shared base configuration for forecasting experiments.

Dataset-specific fields (data_filename, dataset_name, column names,
season_mapping, weather_covariates, model parameter files) are set to None
here and must be overridden in each city config via get_config().

Fields that are truly shared across all datasets (wandb_project,
results_version, horizons, n_folds, etc.) are defined here once.
"""
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional

# Repetitions of the simulated forecast errors (config.repetition): seed offset per repetition.
# The degradation seed of a fold is base + 10,000 x horizon + fold (< 1.7 million) + the city term
# (multiples of 10 million; London 1,810,000,000 and Washington 1,820,000,000 are only 10 million
# apart). Offsets up to 4 x 2 million + 1.7 million stay below 10 million, so no two (city,
# repetition, horizon, fold) share a seed.
REPETITION_SEED_STEP = 2_000_000
MAX_REPETITION = 4


@dataclass
class ForecastConfig:
    """Configuration for time series forecasting experiments"""

    # --- Data (dataset-specific — override in city config) ---
    data_filename: Optional[str] = None
    date_col: Optional[str] = None
    target_col: Optional[str] = None
    dataset_name: Optional[str] = None
    functioning_day_col: Optional[str] = None
    holiday_col: Optional[str] = None
    holiday_mapping: Optional[Dict] = field(default_factory=lambda: {'Yes': 1, 'No': 0})
    season_col: Optional[str] = None
    season_mapping: Optional[Dict] = None
    weather_covariates: Optional[List[str]] = None
    weather_degradation_mapping: Optional[Dict[str, str]] = None
    # Variable types in weather_degradation_mapping: temperature, humidity,
    # wind_speed, solar_radiation, visibility, precipitation (total
    # precipitation incl. melted snow, mm; one column per city) and snow_depth
    # (snow on the ground, cm; persistence forecast). There is
    # no rain/snow split and no rain_col / snow_col.
    # Local time zone of the date column (IANA name); the measured NWP error
    # model converts the test hours to UTC to find the ECMWF run in use
    timezone: Optional[str] = None
    # Calibration file of the measured NWP error model (path relative to
    # forecasting/), built by weather/nwp/build_nwp_calibration.py
    nwp_calibration_file: Optional[str] = None
    column_scale_factors: Dict[str, float] = field(default_factory=dict)

    # --- Model parameters (dataset-specific — override in city config) ---
    arima_params_file: Optional[str] = None
    sarimax_params_file: Optional[str] = None
    xgb_params_file: Optional[str] = None
    xgb_noweather_params_file: Optional[str] = None
    prophet_params_file: Optional[str] = None
    neuralprophet_params_file: Optional[str] = None
    neuralprophet_noweather_params_file: Optional[str] = None
    # XGBoost_TS (XGBoost on the TabPFN-TS feature table, tune_xgboost_ts.py). None = the newest
    # results/tuning/xgboost_ts_best_params_<city>_<scenario>_<n_train>_*.json is used
    xgb_ts_params_file: Optional[str] = None
    xgb_ts_noweather_params_file: Optional[str] = None
    # Holiday + season variants (not part of this paper): XGBoost_HolSeason (tune_xgboost.py) and
    # XGBoost_TS_HolSeason (tune_xgboost_ts.py), both --scenario holiday_season.
    # None = the newest results/tuning/xgboost[_ts]_best_params_<city>_holiday_season_<n_train>_*.json
    xgb_holseason_params_file: Optional[str] = None
    xgb_ts_holseason_params_file: Optional[str] = None
    # LightGBM (v8): LightGBM with the XGBoost features (lagged demand + calendar
    # features; tune_lightgbm.py) and LightGBM_TS on the TabPFN-TS feature table
    # (tune_lightgbm_ts.py), each with weather (clean_only), without (no_weather) and
    # with holiday + season only (holiday_season). None = the newest
    # results/tuning/lightgbm[_ts]_best_params_<city>_<scenario>_<n_train>_*.json
    lgb_params_file: Optional[str] = None
    lgb_noweather_params_file: Optional[str] = None
    lgb_holseason_params_file: Optional[str] = None
    lgb_ts_params_file: Optional[str] = None
    lgb_ts_noweather_params_file: Optional[str] = None
    lgb_ts_holseason_params_file: Optional[str] = None
    # Direct multi-step XGBoost / LightGBM (v8; models/direct_models.py, tune_direct.py):
    # all forecast hours at once, lead time as a feature. None = the newest
    # results/tuning/{xgboost,lightgbm}_direct_best_params_<city>_<scenario>_<n_train>_*.json
    xgb_direct_params_file: Optional[str] = None
    xgb_direct_noweather_params_file: Optional[str] = None
    xgb_direct_holseason_params_file: Optional[str] = None
    lgb_direct_params_file: Optional[str] = None
    lgb_direct_noweather_params_file: Optional[str] = None
    lgb_direct_holseason_params_file: Optional[str] = None

    # # --- Forecasting (shared) --- 
    horizons: List[int] = field(default_factory=lambda: [6, 24, 48, 168])
    # Period of the daily Seasonal_Naive model (lag 24)
    seasonal_period: int = 24
    # MASE scaling and baseline of win rate / skill score (v8): the weekly seasonal
    # naive (lag 168). MASE = MAE / mean |y_t - y_(t-168)| over the fold's training
    # window (observed pairs only); comparisons are against Seasonal_Naive_Weekly.
    # PROTOCOL=paper1r stores the MASE with lag 24 (rescaled to 168 by the analysis).
    mase_seasonal_period: int = 168
    baseline_model: str = "Seasonal_Naive_Weekly"
    # # lookback window 4096
    # n_folds: int = 20 # for n_train_samples=4096 (circa 0.74 of the data)
    # n_train_samples: int = 4096
    # lookback window 720
    # N_FOLDS: folds at the longest horizon (168 h): 35 = 245 days (the paper); 52 = 364 days (revision design
    # "y25": evaluation year 2025)
    n_folds: int = int(os.environ.get("N_FOLDS", "35"))
    n_train_samples: int = 720 # 30 days (30*24=720)
    # Training window (the paper uses "rolling" with TRAIN_HOURS=2184):
    #   "rolling"   (default): the last n_train_samples hours before each origin
    #   "expanding": all hours from the start of the series up to each origin (LightGBM, XGBoost and the
    #               foundation models; their context: fm_context_h below; build_models refuses other models).
    # n_train_samples stays the minimum training length, the MASE scale window and
    # the window of the weather-degradation statistics, so MASE and the simulated
    # forecast weather are identical to the rolling runs.
    train_window: str = os.environ.get("TRAIN_WINDOW", "rolling")
    # Expanding window only: where the growing window starts.
    #   "data"  : the first hour of the data file
    #   "period": n_train_samples hours before the first forecast of the period (revision): the first
    #             forecast of the tuning period and of the evaluation period has exactly 30 days of history,
    #             which then grows with every later forecast; earlier data is never used, so all cities get
    #             the same history lengths. Set by EXPANDING_START.
    expanding_start: str = field(default_factory=lambda: os.environ.get("EXPANDING_START", "data"))
    # Rolling window only: hours of history per forecast (TRAIN_HOURS, e.g. 2880 = 120 days, the
    # longer-history analysis of the revision). 0 = n_train_samples (720 h). The MASE scale and
    # the statistics of the simulated weather errors stay on the last n_train_samples hours, so they are
    # identical to the 30-day runs; only the history the models learn from is longer.
    train_hours: int = field(default_factory=lambda: int(os.environ.get("TRAIN_HOURS", "0")))
    # SCALE_ON_HISTORY=1: the MASE scale and the statistics of the simulated weather errors use the whole
    # rolling window (history_hours) instead of the last n_train_samples hours (revision design "y25":
    # one history length, 91 days, for everything)
    scale_on_history: bool = field(default_factory=lambda: os.environ.get("SCALE_ON_HISTORY", "0") == "1")
    # Expanding window only: the direct lag models (XGBoost_Direct, LightGBM_Direct)
    # refit when at least refit_every_h new hours are available, otherwise they
    # reuse the last fit with the lags of the current origin. 0 = refit every fold.
    refit_every_h: int = int(os.environ.get("REFIT_EVERY_H", "168"))
    # Expanding window only: context of the foundation models (TabPFN-TS, Kumo-TS) in hours,
    # the last fm_context_h hours before the origin; 0 = the whole history. Default 720 = as in v8.
    fm_context_h: int = int(os.environ.get("FM_CONTEXT_H", "720"))
    # Run only these horizons (e.g. ONLY_HORIZONS=24 for a pilot). The evaluation period and the
    # windows stay those of all horizons.
    only_horizons: List[int] = field(default_factory=lambda: [
        int(h) for h in os.environ.get("ONLY_HORIZONS", "").split(",") if h.strip()])




    # --- Weather degradation (shared) ---
    degradation_seed: int = 42
    # Error model of the degraded scenarios:
    #   "nwp_measured": per-city errors measured from real ECMWF IFS HRES
    #       forecasts (weather/nwp_error_model.py; paper, Section 3.3 and Appendix B)
    #   "literature": the earlier model with published error sizes, the same
    #       for every city (weather_degradation.degrade_weather_dataset)
    degradation_model: str = "nwp_measured"
    # Measured model. Default = an operator with an up-to-date, locally
    # corrected weather forecast:
    #   nwp_fresh_forecast=True: the weather forecast starts when the demand
    #       forecast is made, so test hour i gets the error of an (i+1)-hour
    #       forecast in every city. False: the newest ECMWF run available at
    #       that time is used (start hours nwp_run_hours_utc, available
    #       nwp_availability_delay_h hours later), i.e. a 6-17 h old forecast.
    #   nwp_remove_bias=True: the average error (lean) of the forecasts is
    #       removed, e.g. Seoul's forecast being on average 1.5 C too cold.
    # The replayed run comes from the same time of year (+/- nwp_season_window_days).
    #   nwp_seasonal_rain=True: rain miss rate, false-alarm ratio and amount
    #       error of the time of year (monthly bins); False: year-round values.
    nwp_fresh_forecast: bool = True
    nwp_remove_bias: bool = True
    nwp_seasonal_rain: bool = True
    #   nwp_rain_intensity_dependent=True: precipitation miss probability
    #       uses two calibrated observed-intensity classes (<1 and >=1 mm/h).
    #       False: one miss-rate curve for all intensities.
    nwp_rain_intensity_dependent: bool = True
    #   nwp_rain_frequency_unbiased=True: the forecast is wet as often as
    #       observed (false alarms = misses), i.e. the rain-frequency bias of
    #       the raw forecast is removed like the temperature/humidity/wind
    #       bias. Seoul's raw forecast is wet about 2.1 times as often as the
    #       station (24 h). False: measured false-alarm ratio.
    nwp_rain_frequency_unbiased: bool = True
    #   nwp_rain_amount_unbiased=True (with nwp_rain_frequency_unbiased):
    #       false-alarm amounts are sized so that false alarms add as much
    #       precipitation as misses remove, in expectation (training fold's
    #       light/strong amounts). False: measured false-alarm amounts, much
    #       smaller than the missed amounts in Seoul (total about x0.84).
    nwp_rain_amount_unbiased: bool = True
    #   nwp_mean_preserving_caps=True: with nwp_remove_bias, every degraded
    #       covariate keeps the clean value on average after its caps and
    #       bounds: visibility (hours below the cap; cap or training maximum),
    #       rain-hit amounts (max(training maximum, 2 x observed)), humidity
    #       (0-100), wind (>= 0) and solar radiation (0 to the training cap).
    #       Hours at a bound are not changed. False: mean-preserving before
    #       the cut, so the cuts shift the averages (paper, Appendix B,
    #       section "Clip").
    nwp_mean_preserving_caps: bool = True
    # True: replay only ECMWF runs whose errors were known when the demand forecast is issued (data inside
    # the calibration period of the runs, Mar 2024 - Sep 2026: the 2024-2025 cities, config_recent.py)
    nwp_past_runs_only: bool = False
    nwp_run_hours_utc: List[int] = field(default_factory=lambda: [0, 12])
    nwp_availability_delay_h: int = 6
    nwp_season_window_days: int = 30
    # Degraded scenarios -> factor applied to the calibrated error magnitudes.
    # 'degraded' is the calibrated error model. v8 adds the ablations
    # degraded_x150 / degraded_x200: 1.5 x / 2 x the calibrated error
    # magnitudes (v7 ran 'degraded' only). All degraded scenarios of a
    # (horizon, fold) use the same random numbers, so they differ in error
    # magnitude only; rain detection (misses, false alarms) is not scaled
    # (weather/weather_processor.py).
    degradation_scales: Dict[str, float] = field(default_factory=lambda: {
        "degraded": 1.0,
        "degraded_x150": 1.5,
        "degraded_x200": 2.0,
    })
    weather_scenarios: List[str] = field(default_factory=lambda: [
        "all_weather",
        "clean_only",
        "degraded",
        "degraded_x150",
        "degraded_x200",
    ])

    # --- Output (shared) ---
    output_dir: str = "results"
    # Name of the result files (detailed_results_master_<version>.csv); set by RESULTS_VERSION
    # (run_paper_experiments.sh sets it for every run)
    results_version: str = field(default_factory=lambda: os.environ.get("RESULTS_VERSION", "run"))
    verbose: bool = False

    # --- W&B (shared) ---
    wandb_project: str = "bike-forecasting"
    experiment_name: Optional[str] = None

    # Tuning parameters:
    tune_folds: Optional[int] = int(os.environ.get("TUNE_FOLDS", "90"))   # tuning period in days (y25: 91)
    # TUNE_HORIZON: tuning of ARIMA, SARIMAX, Prophet and NeuralProphet at another horizon (revision, sensitivity
    # check of the 24-h tuning); the files get the tag _h<H>. 24 = the main tuning (files without tag).
    tune_horizon: int = field(default_factory=lambda: int(os.environ.get("TUNE_HORIZON", "24")))
    # STAT_PER_HORIZON=1: ARIMA, SARIMAX, Prophet and NeuralProphet use the settings tuned at each horizon
    # (files _h<H>; at 24 h the main file), instead of the 24-h settings for every horizon
    stat_per_horizon: bool = field(default_factory=lambda: os.environ.get("STAT_PER_HORIZON", "0") == "1")

    # --- Protocol of the paper (PROTOCOL=paper1r) ---
    # PROTOCOL=paper1r: the metric settings of the paper (MASE scaled by the daily seasonal naive,
    # lag 24; baseline Seasonal_Naive), the three forecast-error sizes (x1, x1.5, x2), the XGBoost
    # variants with parameters tuned per horizon (results/tuning/*_h<H>_*.json) and the
    # run-information columns (seeds, hardware). Empty = the defaults above (not used in this paper).
    protocol: str = field(default_factory=lambda: os.environ.get("PROTOCOL", ""))
    # Repetition r (REPETITION=r, 0..MAX_REPETITION): the simulated forecast errors are drawn with
    # the weather seed of the repetition (WEATHER_SEED), and the models with seed MODEL_SEED (both from
    # results/seeds.json, set by the run scripts). Repetition 0 = seed 42.
    repetition: int = field(default_factory=lambda: int(os.environ.get("REPETITION", "0")))
    # Run only these weather scenarios (ONLY_SCENARIOS=clean_only,degraded), e.g. the expanding-window
    # sensitivity. Empty = clean_only + every degraded scenario of degradation_scales.
    only_scenarios: List[str] = field(default_factory=lambda: [
        s.strip() for s in os.environ.get("ONLY_SCENARIOS", "").split(",") if s.strip()])
    # Per-horizon tuning: use the parameters tuned at this horizon for EVERY horizon (PARAMS_HORIZON=24,
    # e.g. for the expanding-window sensitivity, where tuning at every horizon would take weeks).
    # 0 = each horizon its own parameters.
    params_horizon: int = field(default_factory=lambda: int(os.environ.get("PARAMS_HORIZON", "0")))

    def __post_init__(self):
        if self.protocol not in ("", "paper1r"):
            raise ValueError(f"PROTOCOL must be '' or 'paper1r', not {self.protocol!r}")
        if not 0 <= self.repetition <= MAX_REPETITION:
            raise ValueError(f"REPETITION must be 0..{MAX_REPETITION} (the seed ranges of the cities would "
                             f"overlap beyond), not {self.repetition}")
        if self.protocol == "paper1r":
            self.mase_seasonal_period = 24
            self.baseline_model = "Seasonal_Naive"
            if not os.environ.get("MODEL_SEED"):
                raise ValueError("PROTOCOL=paper1r needs MODEL_SEED (set by the job scripts), "
                                 "so that XGBoost, TabPFN and NeuralProphet are seeded explicitly")
            if f"rep{self.repetition}" not in self.results_version:
                raise ValueError(f"PROTOCOL=paper1r: results_version {self.results_version!r} must contain "
                                 f"'rep{self.repetition}' (one set of results files per repetition)")
        # WEATHER_SEED (results/seeds.json): the weather-error seed of this repetition, drawn at
        # random once (forecasting/draw_seeds.py); otherwise 42 + REPETITION_SEED_STEP * repetition
        if os.environ.get("WEATHER_SEED"):
            self.degradation_seed = int(os.environ["WEATHER_SEED"])
        else:
            self.degradation_seed = self.degradation_seed + REPETITION_SEED_STEP * self.repetition
        if self.train_hours and self.train_hours < self.n_train_samples:
            raise ValueError(f"TRAIN_HOURS={self.train_hours} is shorter than n_train_samples={self.n_train_samples}")
        if self.train_hours and self.train_hours != self.n_train_samples:
            if self.expanding:
                raise ValueError("TRAIN_HOURS is for the rolling window only, not with TRAIN_WINDOW=expanding")
            if f"{self.train_hours}h" not in self.results_version:
                raise ValueError(f"TRAIN_HOURS={self.train_hours}: results_version {self.results_version!r} must "
                                 f"contain '{self.train_hours}h' (own results files)")
        if self.expanding_start not in ("data", "period"):
            raise ValueError(f"EXPANDING_START must be 'data' or 'period', not {self.expanding_start!r}")
        if self.train_window not in ("rolling", "expanding"):
            raise ValueError(f"train_window must be 'rolling' or 'expanding', not {self.train_window!r}")
        if "exp" in self.results_version and self.train_window != "expanding":     #
            raise ValueError(f"results_version {self.results_version!r} is reserved for expanding-window runs; "
                             "set TRAIN_WINDOW=expanding (or use a version name without 'exp')")
        if self.train_window == "expanding" and "exp" not in self.results_version:
            raise ValueError("TRAIN_WINDOW=expanding needs its own results files: set RESULTS_VERSION "
                             f"to a name containing 'exp' (e.g. v8exp), not {self.results_version!r}")
        if self.experiment_name is None:
            self.experiment_name = f"{self.dataset_name}_{self.results_version}"

    @property
    def expanding(self) -> bool:
        return self.train_window == "expanding"

    @property
    def log_run_info(self) -> bool:
        """Write the run-information columns (weather fingerprint, window, context, seed): every expanding run
        and every PROTOCOL=paper1r run; not the older result files, whose columns stay unchanged."""
        return self.expanding or str(self.results_version).startswith("v9") or self.protocol == "paper1r"

    @property
    def per_horizon_tuning(self) -> bool:
        """XGBoost variants use parameters tuned at each horizon (revision)."""
        return self.protocol == "paper1r"

    @property
    def scale_hours(self) -> int:
        """Hours of the MASE scale and of the weather-error statistics (see scale_on_history)."""
        return int(self.history_hours if self.scale_on_history and not self.expanding else self.n_train_samples)

    @property
    def history_hours(self) -> int:
        """Hours of history per forecast in the rolling window (TRAIN_HOURS, else n_train_samples)."""
        return int(self.train_hours or self.n_train_samples)

    def window_tag(self) -> str:
        """Training-window part of the tuning file names: '720' (rolling), 'expanding' (from the first hour of
        the data) or 'expperiod' (from 30 days before the period, EXPANDING_START=period)."""
        if not self.expanding:
            return str(self.history_hours)
        return "expperiod" if self.expanding_start == "period" else "expanding"

    def is_degraded(self, scenario: str) -> bool:
        """True if the scenario degrades the test covariates (a key of degradation_scales)."""
        return scenario in self.degradation_scales

    def degradation_label(self) -> str:
        """Error model and its settings, as written to the results
        ('degradation_model' column), e.g.
        'nwp_measured(fresh,no_bias,seasonal_rain,intensity_miss,rain_freq_unbiased,
        rain_amount_unbiased,cap_mean)'. rain_amount_unbiased only with
        nwp_rain_frequency_unbiased, cap_mean only with nwp_remove_bias (where they act)."""
        if self.degradation_model != "nwp_measured":
            return self.degradation_model
        age = "fresh" if self.nwp_fresh_forecast else f"age_delay{self.nwp_availability_delay_h}h"
        bias = "no_bias" if self.nwp_remove_bias else "with_bias"
        rain = "seasonal_rain" if self.nwp_seasonal_rain else "yearround_rain"
        if self.nwp_rain_intensity_dependent:
            rain += ",intensity_miss"
        if self.nwp_rain_frequency_unbiased:
            rain += ",rain_freq_unbiased"
            if self.nwp_rain_amount_unbiased:
                rain += ",rain_amount_unbiased"
        caps = ",cap_mean" if self.nwp_mean_preserving_caps and self.nwp_remove_bias else ""
        past = ",past_runs" if self.nwp_past_runs_only else ""
        return f"nwp_measured({age},{bias},{rain}{caps}{past})"
