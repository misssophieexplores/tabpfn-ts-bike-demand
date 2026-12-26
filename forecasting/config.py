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
# (weather_processor.city_seed_term, a multiple of 10 million). Offsets up to 4 x 2 million + 1.7 million stay
# below 10 million, so no two (city, repetition, horizon, fold) share a seed.
REPETITION_SEED_STEP = 2_000_000
MAX_REPETITION = 4


def _default_results_version() -> str:
    """run_<history hours>h_rep<repetition>, e.g. run_2184h_rep0"""
    hours = int(os.environ.get("TRAIN_HOURS", "2184"))
    return f"run_{hours or 720}h_rep{os.environ.get('REPETITION', '0')}"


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
    # (snow on the ground, cm; persistence forecast).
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
    prophet_params_file: Optional[str] = None
    neuralprophet_params_file: Optional[str] = None
    neuralprophet_noweather_params_file: Optional[str] = None
    # The XGBoost models find their tuning files (one per horizon) in results/tuning themselves

    # --- Forecasting (shared) ---
    horizons: List[int] = field(default_factory=lambda: [6, 24, 48, 168])
    # Period of the daily Seasonal_Naive model (lag 24)
    seasonal_period: int = 24
    # Season of the MASE scale (hours) and baseline of the diagnostic summary. The analysis of the paper rescales MASE
    # to lag 168 (analysis/weekly_scale.py).
    mase_seasonal_period: int = 24
    baseline_model: str = "Seasonal_Naive"
    # N_FOLDS: folds at the longest horizon (168 h): 52 = 364 days (the paper: evaluation year 2025)
    n_folds: int = int(os.environ.get("N_FOLDS", "52"))
    n_train_samples: int = 720   # minimum training length (30 days); the history of a forecast is train_hours
    # Hours of history per forecast: the last train_hours hours before each origin (TRAIN_HOURS; the paper:
    # 2184 = 91 days). 0 = n_train_samples (720 h).
    train_hours: int = field(default_factory=lambda: int(os.environ.get("TRAIN_HOURS", "2184")))
    # SCALE_ON_HISTORY=1 (the paper): the MASE scale and the statistics of the simulated weather errors use the
    # whole training window (history_hours); 0: only its last n_train_samples hours
    scale_on_history: bool = field(default_factory=lambda: os.environ.get("SCALE_ON_HISTORY", "1") == "1")
    # Run only these horizons (e.g. ONLY_HORIZONS=24). The evaluation period and the
    # windows stay those of all horizons.
    only_horizons: List[int] = field(default_factory=lambda: [
        int(h) for h in os.environ.get("ONLY_HORIZONS", "").split(",") if h.strip()])

    # --- Weather degradation (shared) ---
    degradation_seed: int = 42
    # Settings of the measured error model (explained in weather/nwp_error_model.py)
    nwp_fresh_forecast: bool = True
    nwp_remove_bias: bool = True
    nwp_seasonal_rain: bool = True
    nwp_rain_intensity_dependent: bool = True
    nwp_rain_frequency_unbiased: bool = True
    nwp_rain_amount_unbiased: bool = True
    nwp_mean_preserving_caps: bool = True
    nwp_past_runs_only: bool = False   # config_recent.py sets True
    nwp_run_hours_utc: List[int] = field(default_factory=lambda: [0, 12])
    nwp_availability_delay_h: int = 6
    nwp_season_window_days: int = 30
    # Degraded scenarios -> factor on the size of the measured errors. They use the same random numbers;
    # rain detection (misses, false alarms) is not scaled.
    degradation_scales: Dict[str, float] = field(default_factory=lambda: {
        "degraded": 1.0,
        "degraded_x150": 1.5,
        "degraded_x200": 2.0,
    })
    weather_scenarios: List[str] = field(default_factory=lambda: [
        "clean_only",
        "degraded",
        "degraded_x150",
        "degraded_x200",
    ])

    # --- Output (shared) ---
    output_dir: str = "results"
    # Name of the result files (detailed_results_master_<version>.csv); set by RESULTS_VERSION
    # (run_paper_experiments.sh sets it for every run)
    results_version: str = field(default_factory=lambda: os.environ.get("RESULTS_VERSION") or _default_results_version())
    verbose: bool = False

    # --- W&B (shared) ---
    wandb_project: str = "bike-forecasting"
    experiment_name: Optional[str] = None

    # Tuning parameters:
    tune_folds: Optional[int] = int(os.environ.get("TUNE_FOLDS", "91"))   # tuning period in days (the paper: 91)
    # TUNE_HORIZON: horizon (h) of a tuning run of ARIMA, SARIMAX, Prophet or NeuralProphet; the paper tunes at
    # 6, 24, 48 and 168. The files get the tag _h<H>, those of 24 h have no tag.
    tune_horizon: int = field(default_factory=lambda: int(os.environ.get("TUNE_HORIZON", "24")))
    # STAT_PER_HORIZON=1: ARIMA, SARIMAX, Prophet and NeuralProphet use the settings tuned at each horizon
    # (files _h<H>; at 24 h the main file), instead of the 24-h settings for every horizon
    stat_per_horizon: bool = field(default_factory=lambda: os.environ.get("STAT_PER_HORIZON", "0") == "1")

    # --- Repetitions and scenarios ---
    # Repetition r (REPETITION=r, 0..MAX_REPETITION): the simulated forecast errors are drawn with
    # the weather seed of the repetition (WEATHER_SEED), and the models with seed MODEL_SEED (both from
    # results/seeds.json, set by the run scripts). Repetition 0 = seed 42.
    repetition: int = field(default_factory=lambda: int(os.environ.get("REPETITION", "0")))
    # Run only these weather scenarios (ONLY_SCENARIOS=clean_only,degraded).
    # Empty = clean_only + every degraded scenario of degradation_scales.
    only_scenarios: List[str] = field(default_factory=lambda: [
        s.strip() for s in os.environ.get("ONLY_SCENARIOS", "").split(",") if s.strip()])

    def __post_init__(self):
        if not 0 <= self.repetition <= MAX_REPETITION:
            raise ValueError(f"REPETITION must be 0..{MAX_REPETITION} (the seed ranges of the cities would "
                             f"overlap beyond), not {self.repetition}")
        # WEATHER_SEED (results/seeds.json): the weather-error seed of this repetition, drawn at
        # random once (forecasting/draw_seeds.py); otherwise 42 + REPETITION_SEED_STEP * repetition
        if os.environ.get("WEATHER_SEED"):
            self.degradation_seed = int(os.environ["WEATHER_SEED"])
        else:
            self.degradation_seed = self.degradation_seed + REPETITION_SEED_STEP * self.repetition
        if self.train_hours and self.train_hours < self.n_train_samples:
            raise ValueError(f"TRAIN_HOURS={self.train_hours} is shorter than n_train_samples={self.n_train_samples}")
        if self.train_hours and self.train_hours != self.n_train_samples:
            if f"{self.train_hours}h" not in self.results_version:
                raise ValueError(f"TRAIN_HOURS={self.train_hours}: results_version {self.results_version!r} must "
                                 f"contain '{self.train_hours}h' (own results files)")
        if self.experiment_name is None:
            self.experiment_name = f"{self.dataset_name}_{self.results_version}"

    @property
    def scale_hours(self) -> int:
        """Hours of the MASE scale and of the weather-error statistics (see scale_on_history)."""
        return int(self.history_hours if self.scale_on_history else self.n_train_samples)

    @property
    def history_hours(self) -> int:
        """Hours of history per forecast (TRAIN_HOURS, else n_train_samples)."""
        return int(self.train_hours or self.n_train_samples)

    def window_tag(self) -> str:
        """History length in the tuning file names, e.g. '2184'."""
        return str(self.history_hours)

    def is_degraded(self, scenario: str) -> bool:
        """True if the scenario degrades the test covariates (a key of degradation_scales)."""
        return scenario in self.degradation_scales

    def degradation_label(self) -> str:
        """Error model and its settings, as written to the results
        ('degradation_model' column), e.g.
        'nwp_measured(fresh,no_bias,seasonal_rain,intensity_miss,rain_freq_unbiased,
        rain_amount_unbiased,cap_mean)'. rain_amount_unbiased only with
        nwp_rain_frequency_unbiased, cap_mean only with nwp_remove_bias (where they act)."""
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
