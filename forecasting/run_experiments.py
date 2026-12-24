"""
Experiment runner with W&B logging and checkpointing.
"""
import pandas as pd
from pathlib import Path
from typing import List, Optional
import warnings
import json
import os
import time
from datetime import datetime
from dotenv import load_dotenv
import wandb


warnings.filterwarnings('ignore')

from config import ForecastConfig
from models.base import BaseForecaster, WEATHERONLY_KEY_SUFFIX, WEATHERONLY_SCENARIO, uses_weather
from models.statistical import (SeasonalNaiveForecaster, ARIMAForecaster, SARIMAXForecaster, trend_from_intercept,
                                SARIMAXForecaster_NoWeather, SARIMAXForecaster_WeatherOnly)
from models.tabpfn_pipeline_model import (TabPFNPipelineForecaster, TabPFNPipelineForecaster_NoWeather,
                                          TabPFNPipelineForecaster_CalFix, TabPFNPipelineForecaster_CalFix_NoWeather,
                                          TabPFNPipelineForecaster_CalFix_WeatherOnly)
from models.prophet_models import (ProphetForecaster, NeuralProphetForecaster, NeuralProphetForecaster_NoWeather,
                                   ProphetForecaster_Covariates, ProphetForecaster_WeatherOnly,
                                   NeuralProphetForecaster_WeatherOnly)
from evaluation.cv import TimeSeriesCV
from evaluation.metrics import MetricsCalculator
from weather.weather_processor import WeatherProcessor
from models.tabpfn3_model import (TabPFN35TableForecaster, TabPFN35TableForecaster_NoWeather,
                                  TabPFN35TableForecaster_CalFix, TabPFN35TableForecaster_CalFix_NoWeather,
                                  TabPFN35TableForecaster_CalFix_WeatherOnly)
from models.xgboost_ts_model import (XGBoostTSForecaster_CalFix, XGBoostTSForecaster_CalFix_NoWeather,
                                     XGBoostTSForecaster_CalFix_WeatherOnly)
from models.direct_models import (XGBoostDirectForecaster, XGBoostDirectForecaster_NoWeather,
                                  XGBoostDirectForecaster_WeatherOnly)
from provenance import get_code_version, get_library_versions, get_hardware_info
# load_and_prepare_data lives in data_loading.py (light imports); imported from here by the tuning
# scripts and tests
from data_loading import load_and_prepare_data  # noqa: F401
# prepare_fold_inputs is imported from here by the tuning scripts and tests
from fold_runner import prepare_fold_inputs, run_fold, run_folds_parallel, fold_workers  # noqa: F401


# Load environment variables
load_dotenv()

# Lag of Seasonal_Naive_Weekly (hours), the baseline of skill_score / win_rate (config.baseline_model)
WEEKLY_PERIOD = 168

# Weekly seasonal naive (lag 168): SNaive of the paper
WEEKLY_NAIVE_KEY = "seasonal_naive_weekly"
# TabPFN models (zero-shot, no tuning files). "_calfix" = corrected calendar encoding (models/calendar_fix.py)
TABPFN_CLASSES = {
    # TabPFN-3.5: TabPFN-TS of the paper
    "tabpfn35t_calfix": TabPFN35TableForecaster_CalFix,
    "tabpfn35t_calfix_noweather": TabPFN35TableForecaster_CalFix_NoWeather,
    "tabpfn35t_calfix" + WEATHERONLY_KEY_SUFFIX: TabPFN35TableForecaster_CalFix_WeatherOnly,
    "tabpfn35t": TabPFN35TableForecaster,
    "tabpfn35t_noweather": TabPFN35TableForecaster_NoWeather,
    # TabPFN-2.5 (appendix)
    "tabpfn_calfix": TabPFNPipelineForecaster_CalFix,
    "tabpfn_calfix_noweather": TabPFNPipelineForecaster_CalFix_NoWeather,
    "tabpfn_calfix" + WEATHERONLY_KEY_SUFFIX: TabPFNPipelineForecaster_CalFix_WeatherOnly,
    "tabpfn": TabPFNPipelineForecaster,
    "tabpfn_noweather": TabPFNPipelineForecaster_NoWeather,
}
# Covariate variants of the XGBoost models: key suffix -> tuning scenario
VARIANT_SCENARIOS = {"": "clean_only", "_noweather": "no_weather", WEATHERONLY_KEY_SUFFIX: WEATHERONLY_SCENARIO}
# The XGBoost models, with parameters tuned at each horizon:
# family key = params-file prefix -> (uses n_lags, class per variant suffix)
PER_HORIZON_FAMILIES = {
    "xgboost_direct": (True, {
        "": XGBoostDirectForecaster, "_noweather": XGBoostDirectForecaster_NoWeather,
        WEATHERONLY_KEY_SUFFIX: XGBoostDirectForecaster_WeatherOnly}),
    "xgboost_ts_calfix": (False, {
        "": XGBoostTSForecaster_CalFix, "_noweather": XGBoostTSForecaster_CalFix_NoWeather,
        WEATHERONLY_KEY_SUFFIX: XGBoostTSForecaster_CalFix_WeatherOnly}),
}
PER_HORIZON_KEYS = {fam + suffix: (fam, suffix) for fam, (_, classes) in PER_HORIZON_FAMILIES.items()
                    for suffix in classes}
# The models of the paper (default of main.py), as in run_paper_experiments.sh; the appendix models: main.py --models
PAPER_MODEL_KEYS = [
    "tabpfn35t_calfix", "tabpfn35t_calfix_noweather", "tabpfn35t_calfix_weatheronly",
    "xgboost_direct", "xgboost_direct_noweather", "xgboost_direct_weatheronly",
    "xgboost_ts_calfix", "xgboost_ts_calfix_noweather", "xgboost_ts_calfix_weatheronly",
    "seasonal_naive", WEEKLY_NAIVE_KEY, "arima", "sarimax", "sarimax_noweather", "sarimax_weatheronly",
    "prophet", "prophet_covariates", "prophet_weatheronly",
    "neuralprophet", "neuralprophet_noweather", "neuralprophet_weatheronly"]
# Appendix: TabPFN-2.5, and both TabPFN versions with the calendar encoding as released
APPENDIX_MODEL_KEYS = ["tabpfn_calfix", "tabpfn_calfix_weatheronly", "tabpfn_calfix_noweather", "tabpfn",
                       "tabpfn_noweather", "tabpfn35t", "tabpfn35t_noweather"]
# Model keys accepted by build_models()
MODEL_KEYS = PAPER_MODEL_KEYS + APPENDIX_MODEL_KEYS


def tuning_params_glob(config: ForecastConfig, prefix: str, scenario: str, horizon: Optional[int] = None) -> str:
    """File name pattern of the tuning files of one (model, city, scenario[, horizon]) in results/tuning.
    Without horizon: the files of the 24-h tuning (timestamp right after the window tag, so the
    per-horizon files *_h<H>_* are never picked up by mistake)."""
    tag = config.window_tag() + (f"_h{int(horizon)}" if horizon else "")
    return f"{prefix}_best_params_{config.dataset_name}_{scenario}_{tag}_2*.json"


def horizon_params(config: ForecastConfig, prefix: str, scenario: str, horizon: int) -> tuple:
    """(params dict, path) of the newest per-horizon tuning file, checked: provenance, city, scenario,
    horizon, history length, corrected encoding (_calfix) and covariates."""
    pattern = tuning_params_glob(config, prefix, scenario, horizon)
    found = sorted(Path("results/tuning").glob(pattern))
    if not found:
        raise ValueError(f"No params file results/tuning/{pattern}: tune at horizon "
                         f"{horizon} h first (forecasting/models/tuning/)")
    path = str(found[-1])
    cfg = _load_params(path, "per-horizon params file", "Re-tune.")
    tuned_h = cfg.get("tuning", {}).get("tune_horizon")
    if (cfg.get("city"), cfg.get("scenario"), tuned_h) != (config.dataset_name, scenario, int(horizon)):
        raise ValueError(f"{path} was tuned for {cfg.get('city')}, {cfg.get('scenario')}, {tuned_h} h; "
                         f"expected {config.dataset_name}, {scenario}, {horizon} h")
    if prefix.endswith("_calfix") and cfg.get("calfix") is not True:
        raise ValueError(f"{path} was not tuned on the corrected calendar features (no 'calfix': true).")
    if int(cfg.get("history_hours") or 720) != config.history_hours:
        raise ValueError(f"{path} was tuned with {cfg.get('history_hours') or 720} hours of history, the "
                         f"experiment uses {config.history_hours} (TRAIN_HOURS).")
    if prefix.startswith("xgboost_direct"):
        from models.direct_models import origin_stride
        if int(cfg.get("origin_stride_h") or 1) != origin_stride():
            raise ValueError(f"{path} was tuned with training origins every {cfg.get('origin_stride_h') or 1} h, "
                             f"the experiment uses {origin_stride()} h (DIRECT_ORIGIN_STRIDE).")
    wp = WeatherProcessor(config)
    expected = {"clean_only": wp.get_weather_columns("clean_only"), "no_weather": [],
                WEATHERONLY_SCENARIO: [c for c in wp.get_weather_columns("clean_only")
                                       if c not in wp.get_holiday_season_columns()]}[scenario]
    if list(cfg.get("covariates_used") or []) != list(expected):
        raise ValueError(f"{path} was tuned with covariates {cfg.get('covariates_used')}, "
                         f"the experiment uses {expected}.")
    return cfg, path


def apply_model_seed(model: BaseForecaster) -> BaseForecaster:
    """MODEL_SEED (seed repetitions): the random_state of the XGBoost models (TabPFN and
    NeuralProphet read MODEL_SEED themselves). Unset = the tuned random_state (42)."""
    seed = os.environ.get("MODEL_SEED")
    if seed:
        for attr in ("xgb_params", "params"):
            p = getattr(model, attr, None)
            if isinstance(p, dict) and "random_state" in p:
                p["random_state"] = int(seed)
    return model


def _per_horizon_model(config: ForecastConfig, key: str) -> BaseForecaster:
    """Model of a PER_HORIZON_KEYS key whose parameters are tuned at each horizon: the returned
    model carries horizon_factory = {horizon: function returning a new model with that horizon's
    parameters}; run_single_experiment uses it. All files are checked here, before any run starts."""
    prefix, suffix = PER_HORIZON_KEYS[key]
    has_lags, classes = PER_HORIZON_FAMILIES[prefix]
    cls, scenario = classes[suffix], VARIANT_SCENARIOS[suffix]
    horizons = [h for h in config.horizons if not config.only_horizons or h in config.only_horizons]
    factory = {}
    for h in horizons:
        cfg, path = horizon_params(config, prefix, scenario, h)

        def make(cfg=cfg, path=path, h=h):
            m = cls(n_lags=cfg["n_lags"], **cfg["xgb_params"]) if has_lags else cls(**cfg["xgb_params"])
            m.tuned_params_file, m.tuned_horizon = path, h
            return apply_model_seed(m)
        factory[h] = make
    model = factory[horizons[0]]()
    model.horizon_factory = factory
    return model


# ARIMA, SARIMAX, Prophet, NeuralProphet: key -> (config attribute of the 24-h tuning file, file-name prefix
# incl. the tuning scenario, as written by their tuning scripts)
STAT_KEYS = {"arima": ("arima_params_file", "arima"), "sarimax": ("sarimax_params_file", "sarimax"),
             "prophet": ("prophet_params_file", "prophet"),
             "neuralprophet": ("neuralprophet_params_file", "neuralprophet"),
             "neuralprophet_noweather": ("neuralprophet_noweather_params_file", "neuralprophet")}
_STAT_SCENARIO = {"sarimax": "clean_only", "neuralprophet": "clean_only", "neuralprophet_noweather": "no_weather"}
# Covariate variants (every model with every covariate set: none, weather only, all).
# Tuned per horizon only (STAT_PER_HORIZON=1); the 24-h file is the newest one without _h<H>.
COV_STAT_KEYS = {"sarimax_noweather": ("sarimax", "no_weather"),
                 "sarimax_weatheronly": ("sarimax", WEATHERONLY_SCENARIO),
                 "neuralprophet_weatheronly": ("neuralprophet", WEATHERONLY_SCENARIO),
                 "prophet_covariates": ("prophet", "clean_only"),
                 "prophet_weatheronly": ("prophet", WEATHERONLY_SCENARIO)}
STAT_KEYS.update({k: (None, prefix) for k, (prefix, _) in COV_STAT_KEYS.items()})
_STAT_SCENARIO.update({k: scen for k, (_, scen) in COV_STAT_KEYS.items()})


def _stat_model(key: str, cfg: dict) -> BaseForecaster:
    """ARIMA, SARIMAX, Prophet or NeuralProphet(_NoWeather) with the settings of one tuning file."""
    if key == "arima":
        order = tuple(cfg["order"])
        # Intercept selected during tuning -> statsmodels trend. A params file without with_intercept
        # raises KeyError: re-run tuning.
        return ARIMAForecaster(order=order, trend=trend_from_intercept(cfg["with_intercept"], order, (0, 0, 0, 0)))
    if key.startswith("sarimax"):
        order, seasonal_order = tuple(cfg["order"]), tuple(cfg["seasonal_order"])
        trend = trend_from_intercept(cfg["with_intercept"], order, seasonal_order, sarimax=True)
        cls = {"sarimax": SARIMAXForecaster, "sarimax_noweather": SARIMAXForecaster_NoWeather,
               "sarimax_weatheronly": SARIMAXForecaster_WeatherOnly}[key]
        return cls(order=order, seasonal_order=seasonal_order, trend=trend)
    if key.startswith("prophet"):
        cls = {"prophet": ProphetForecaster, "prophet_covariates": ProphetForecaster_Covariates,
               "prophet_weatheronly": ProphetForecaster_WeatherOnly}[key]
        return cls(**cfg["prophet_params"])
    if key == "neuralprophet_weatheronly":
        return NeuralProphetForecaster_WeatherOnly(n_lags=cfg["n_lags"], **cfg["neuralprophet_params"])
    if key == "neuralprophet":
        return NeuralProphetForecaster(n_lags=cfg["n_lags"], **cfg["neuralprophet_params"])
    if key == "neuralprophet_noweather":
        return NeuralProphetForecaster_NoWeather(n_lags=cfg["n_lags"], **cfg["neuralprophet_params"])
    raise ValueError(key)


def stat_horizon_params(config: ForecastConfig, key: str, horizon: int) -> tuple:
    """(params dict, path) of ARIMA, SARIMAX, Prophet or NeuralProphet tuned at `horizon` (STAT_PER_HORIZON):
    24 h = the main tuning file of the config; other horizons = the newest file with the tag _h<H>
    (TUNE_HORIZON=<H> in the tuning scripts), checked: city, scenario, tuning horizon."""
    attr, prefix = STAT_KEYS[key]
    if int(horizon) == 24 and key not in COV_STAT_KEYS:
        path = getattr(config, attr)
    else:
        scen = f"_{_STAT_SCENARIO[key]}" if key in _STAT_SCENARIO else ""
        htag = "" if int(horizon) == 24 else f"_h{int(horizon)}"
        pattern = f"{prefix}_best_params_{config.dataset_name}{scen}_{config.window_tag()}{htag}_2*.json"
        found = sorted(Path("results/tuning").glob(pattern))
        if not found:
            raise ValueError(f"No params file results/tuning/{pattern}: tune with TUNE_HORIZON={horizon}")
        path = str(found[-1])
    cfg = _load_params(path, attr or prefix, "Run its tuning script.")
    got = (cfg.get("city"), cfg.get("scenario", _STAT_SCENARIO.get(key)), int(cfg.get("tune_horizon", 24)))
    if got != (config.dataset_name, _STAT_SCENARIO.get(key), int(horizon)):
        raise ValueError(f"{path} was tuned for {got}, not {(config.dataset_name, _STAT_SCENARIO.get(key), horizon)}")
    return cfg, path


def _stat_per_horizon_model(config: ForecastConfig, key: str) -> BaseForecaster:
    """ARIMA, SARIMAX, Prophet or NeuralProphet with the settings tuned at each horizon (STAT_PER_HORIZON=1),
    as horizon_factory like the XGBoost versions. All files are checked here, before any run starts."""
    horizons = [h for h in config.horizons if not config.only_horizons or h in config.only_horizons]
    factory, same = {}, {}
    # same_as_24h: the settings tuned at that horizon equal those tuned at 24 h (information only); the covariate
    # variants are tuned at every horizon on their own, their 24-h tuning is not needed to run another horizon
    cfg24 = None if key in COV_STAT_KEYS else stat_horizon_params(config, key, 24)[0]
    for h in horizons:
        cfg, path = stat_horizon_params(config, key, h)
        same[h] = cfg24 is not None and _stat_settings(key, cfg) == _stat_settings(key, cfg24)

        def make(cfg=cfg, path=path, h=h):
            m = _stat_model(key, cfg)
            m.tuned_params_file, m.tuned_horizon = path, h
            return apply_model_seed(m)
        factory[h] = make
    model = factory[horizons[0]]()
    model.horizon_factory, model.same_as_24h = factory, same
    return model


def _stat_settings(key: str, cfg: dict) -> tuple:
    """The settings of a tuning file that change the model (to compare the tunings of two horizons)."""
    if key == "arima":
        return tuple(cfg["order"]), cfg["with_intercept"]
    if key.startswith("sarimax"):
        return tuple(cfg["order"]), tuple(cfg["seasonal_order"]), cfg["with_intercept"]
    if key.startswith("prophet"):
        return tuple(sorted(cfg["prophet_params"].items()))
    return cfg["n_lags"], tuple(sorted(cfg["neuralprophet_params"].items()))


from contextlib import contextmanager


@contextmanager
def file_lock(path) -> None:
    """Exclusive lock on <path>.lock for the duration of the block, so several processes (e.g. the
    cities and model groups of one results_version, run side by side) can write the same results
    files and checkpoints. Processes that write different files never wait for each other."""
    import fcntl
    with open(str(path) + ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def _append_rows(path: Path, rows: pd.DataFrame) -> None:
    """Append rows to a CSV; refuse if the existing header has other columns. Under file_lock."""
    with file_lock(path):
        if path.exists():
            existing_cols = list(pd.read_csv(path, nrows=0).columns)
            if existing_cols != list(rows.columns):
                raise RuntimeError(
                    f"{path} has different columns than the rows being written. "
                    f"Move it away or use a new results_version."
                )
        rows.to_csv(path, mode='a', header=not path.exists(), index=False)


def _load_params(path: Optional[str], field: str, how_to_create: str) -> dict:
    if not path:  # None or "" (open("") would only say "No such file: ''")
        raise ValueError(f"config.{field} is not set ({path!r}). {how_to_create}")
    with open(path) as f:
        params = json.load(f)
    # Params files from older tuning code (no provenance) were tuned with a
    # different procedure and must not be used for paper runs.
    if "provenance" not in params:
        raise ValueError(
            f"config.{field} = {path} was written by older tuning code (no "
            f"'provenance'). Re-tune. {how_to_create}"
        )
    # XGBoost and NeuralProphet: the file must be tuned with the training loss of this run (TRAIN_LOSS;
    # files without the field were tuned with the default loss)
    if Path(path).name.startswith(("xgboost", "neuralprophet")):
        from models.training_loss import train_loss
        if (params.get("train_loss") or "default") != train_loss():
            raise ValueError(f"{path} was tuned with training loss '{params.get('train_loss') or 'default'}', "
                             f"the experiment uses '{train_loss()}' (TRAIN_LOSS). Re-tune. {how_to_create}")
    if params["provenance"].get("git_dirty"):
        print(f"WARNING: {path} was tuned with uncommitted code changes "
              f"(commit {params['provenance'].get('git_commit')})")
    return params


def build_models(config: ForecastConfig, keys: Optional[List[str]] = None) -> List[BaseForecaster]:
    """
    Build the forecasters with the tuned parameters of results/tuning. Single source of truth for
    run_weather_baseline.py, the verification and the tests. keys=None builds PAPER_MODEL_KEYS; only the
    params files of the requested models are read (checked: provenance, city, scenario, horizon, history).
    """
    if config is None:          # models without params files only (the tests)
        config = ForecastConfig()
    keys = list(PAPER_MODEL_KEYS) if keys is None else list(keys)
    unknown = [k for k in keys if k not in MODEL_KEYS]
    if unknown:
        raise ValueError(f"Unknown model keys {unknown}; available: {MODEL_KEYS}")

    models = []
    for key in keys:
        if key in PER_HORIZON_KEYS:
            models.append(_per_horizon_model(config, key))
        elif key in TABPFN_CLASSES:
            models.append(TABPFN_CLASSES[key]())
        elif key == "seasonal_naive":
            models.append(SeasonalNaiveForecaster(seasonal_period=config.seasonal_period))
        elif key == WEEKLY_NAIVE_KEY:
            models.append(SeasonalNaiveForecaster(seasonal_period=WEEKLY_PERIOD, name="Seasonal_Naive_Weekly"))
        elif config.stat_per_horizon:
            models.append(_stat_per_horizon_model(config, key))
        elif key in COV_STAT_KEYS:
            raise ValueError(f"{key} is tuned per horizon only: run it with STAT_PER_HORIZON=1")
        else:       # ARIMA, SARIMAX, Prophet, NeuralProphet with the settings of the 24-h tuning
            models.append(_stat_model(key, stat_horizon_params(config, key, 24)[0]))
    return models


class ForecastingExperiment:
    """Manages and runs forecasting experiments with W&B logging"""
    
    def __init__(
        self, 
        config: ForecastConfig, 
        output_dir: str = None,
        experiment_name: Optional[str] = None
    ):
        self.config = config
        self.cv = TimeSeriesCV(config)
        self.metrics_calc = MetricsCalculator()
        self.results = []
        self.failed_experiments = []

        
        # Setup output directory
        self.output_dir = Path(output_dir or config.output_dir)
        self.output_dir.mkdir(exist_ok=True)

        
        # Git commit of the code, written to every results row
        self.code_version = get_code_version()
        self.library_versions = get_library_versions()

        # Weights & Biases logging: off unless WANDB_MODE is set (online needs a W&B account)
        os.environ.setdefault("WANDB_MODE", "disabled")
        self.run_name = experiment_name or f"exp_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        wandb.init(
            project=config.wandb_project,
            entity=os.getenv('WANDB_ENTITY'),
            name=self.run_name,
            config={
                "dataset": config.dataset_name,
                "horizons": config.horizons,
                "n_folds": config.n_folds,
                "n_train_samples": config.n_train_samples,
                **self.code_version,
                "library_versions": self.library_versions,
            }
        )
        
        # Checkpoint file for recovery
        self.checkpoint_file = self.output_dir / f"checkpoint_{self.run_name}.json"
        self.completed_experiments = self._load_checkpoint()
        
        if config.verbose:
            print(f"W&B run: {wandb.run.url}")
            print(f"Run name: {self.run_name}")
        
    def _load_checkpoint(self) -> set:
        """Load completed experiments from checkpoint"""
        if self.checkpoint_file.exists():
            with open(self.checkpoint_file, 'r') as f:
                data = json.load(f)
            # A checkpoint from older code would silently skip experiments
            if 'code_version' not in data:
                raise RuntimeError(
                    f"{self.checkpoint_file} was written by older code (no code_version). "
                    f"Move it away (with the results files) or use a new results_version."
                )
            if data['code_version'].get('git_commit') != self.code_version['git_commit']:
                print(f"WARNING: resuming checkpoint from commit "
                      f"{data['code_version'].get('git_commit')}; current commit "
                      f"{self.code_version['git_commit']}. Completed experiments keep their old commit.")
            return set(tuple(x) for x in data.get('completed', []))
        return set()
    
    def _save_checkpoint(self, model_name: str, horizon: int, scenario: str):
        """Save checkpoint after completing experiment. Under file_lock, merged with what other
        processes of the same city and results_version (other model groups) wrote meanwhile."""
        self.completed_experiments.add((self.config.dataset_name, model_name, horizon, scenario))
        with file_lock(self.checkpoint_file):
            if self.checkpoint_file.exists():
                try:
                    with open(self.checkpoint_file) as f:
                        self.completed_experiments |= set(tuple(x) for x in json.load(f).get('completed', []))
                except (json.JSONDecodeError, OSError):
                    pass
            tmp = Path(str(self.checkpoint_file) + f".tmp{os.getpid()}")
            with open(tmp, 'w') as f:
                json.dump({
                    'completed': sorted(list(x) for x in self.completed_experiments),
                    'last_updated': datetime.now().isoformat(),
                    'code_version': self.code_version,
                }, f, indent=2)
            os.replace(tmp, self.checkpoint_file)
    

    def _run_info_columns(self, model) -> dict:
        """Run information rows: protocol, repetition, seeds, the tuning file
        and horizon of the parameters, and where the run ran (runtimes are comparable only on the
        same hardware; gpu = the GPU torch sees, None = CPU only)."""
        return {
            'protocol': self.config.protocol,
            'repetition': self.config.repetition,
            'model_seed': os.environ.get("MODEL_SEED"),
            'mase_seasonal_period': self.config.mase_seasonal_period,
            'tuned_horizon': getattr(model, "tuned_horizon", None),
            'tuned_params_file': getattr(model, "tuned_params_file", None),
            **get_hardware_info(),
        }

    def _log_fold_error(self, model, horizon, fold_idx, error, traceback_text):
        error_msg = f"Error in {model.name} h={horizon} fold={fold_idx}: {error}"
        print(f"\n[ERROR] {error_msg}")
        error_log_path = Path(self.config.output_dir) / f"errors_{self.config.results_version}.log"
        with open(error_log_path, "a") as f:
            f.write(f"\n{'='*80}\n")
            f.write(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] ERROR: {error_msg}\n")
            f.write(f"{'='*80}\n")
            f.write(traceback_text)
        wandb.log({"error": error_msg})

    def run_single_experiment(
        self,
        model: BaseForecaster,
        df: pd.DataFrame,
        horizon: int,
        weather_scenario: str = "clean_only",
        verbose: bool = True
    ) -> Optional[tuple]:
        """
        Run CV for one model-horizon-scenario combination with W&B logging.
        
        Parameters
        ----------
        model : BaseForecaster
            Forecasting model to evaluate
        df : pd.DataFrame
            Full dataset
        horizon : int
            Forecast horizon in hours
        weather_scenario : str, default='clean_only'
            Weather scenario: 'clean_only' or a degraded
            scenario (a key of config.degradation_scales)
        verbose : bool, default=True
            Print progress messages
            
        Returns
        -------
        Optional[tuple]
            (aggregated results dict, list of fold-level dicts), or None if
            skipped. A failed fold raises (the whole run is aborted).
        """

        # Skip if model doesn't use weather covariates and scenario is degraded
        # (degraded, degraded_x150, degraded_x200)
        if not uses_weather(model) and self.config.is_degraded(weather_scenario):
            if verbose:
                print(f"[SKIP] {model.name} | h={horizon} | {weather_scenario} "
                    f"(model doesn't use weather covariates, equivalent to clean_only)")
            return None

        # Skip if already completed
        if (self.config.dataset_name, model.name, horizon, weather_scenario) in self.completed_experiments:
            if verbose:
                print(f"[SKIP] {model.name} | h={horizon} | {weather_scenario} (already completed)")
            return None

        if verbose:
            print(f"[RUN] {model.name} | h={horizon} | {weather_scenario}", end="", flush=True)

        # Revision: the model with the parameters tuned at this horizon
        factory = getattr(model, "horizon_factory", None)
        if factory:
            if horizon not in factory:
                raise RuntimeError(f"{model.name}: no parameters tuned at {horizon} h")
            model = factory[horizon]()

        # Initialize weather processor
        weather_proc = WeatherProcessor(self.config)

        # partial_last_fold=True: if the evaluation period is not a multiple of
        # the horizon, the last fold is scored on the remaining hours instead of
        # being dropped, so every horizon covers the same evaluation period.
        splits = self.cv.split(df, horizon, partial_last_fold=True)
        expected_folds = self.cv.expected_n_folds(horizon)
        eval_hours = self.cv.get_eval_hours()
        covered_hours = sum(len(test_df) for _, test_df in splits)
        if len(splits) != expected_folds or covered_hours != eval_hours:
            raise RuntimeError(
                f"{self.config.dataset_name} h={horizon}: {len(splits)} CV folds covering "
                f"{covered_hours} h, expected {expected_folds} folds covering {eval_hours} h. "
                f"Check the data for missing hourly timestamps."
            )
        fold_results = []
        fold_forecasts = []  # hourly forecasts, one DataFrame per successful fold

        # Models with parallel_folds (SARIMAX) fit their folds in parallel
        # worker processes, one math thread each; the folds are independent,
        # so the results are the same as one after another (fold_runner.py).
        n_workers = fold_workers() if getattr(model, "parallel_folds", False) else 1
        t_start = time.time()
        print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] START {self.config.dataset_name} | "
              f"{model.name} | h={horizon} | {weather_scenario} | {len(splits)} folds"
              + (f" | {n_workers} workers" if n_workers > 1 else ""), flush=True)

        if n_workers > 1:
            outcomes = run_folds_parallel(
                self.config, model, weather_proc, splits, weather_scenario,
                horizon, self.run_name, self.code_version, n_workers,
            )
            for fold_idx, outcome in enumerate(outcomes):
                if outcome[0] == "error":
                    # First failing fold, as in a sequential run
                    self._log_fold_error(model, horizon, fold_idx, outcome[1], outcome[2])
                    raise RuntimeError(outcome[1])
                fold_results.append(outcome[1])
                fold_forecasts.append(outcome[2])
        else:
            for fold_idx, (train_df, test_df) in enumerate(splits):
                try:
                    # Inside the try: an error in the input preparation (e.g. the
                    # weather degradation) is written to the errors log with its
                    # traceback, like a model error.
                    metrics, forecasts = run_fold(
                        self.config, model, weather_proc, train_df, test_df,
                        weather_scenario, horizon, fold_idx, self.run_name, self.code_version,
                    )
                except Exception as e:
                    import traceback
                    self._log_fold_error(model, horizon, fold_idx, str(e), traceback.format_exc())
                    # Abort only this model/horizon/scenario. run_all_experiments()
                    # catches the exception, leaves it uncheckpointed, and continues.
                    raise
                fold_results.append(metrics)
                fold_forecasts.append(forecasts)

                if verbose and (fold_idx + 1) % 5 == 0:
                    print(".", end="", flush=True)

        # Not reachable at present: a fold error re-raises above, so every
        # completed run has all folds (n_failed_folds = 0; the column is kept
        # for schema compatibility).
        if len(fold_results) == 0:
            print(" [FAILED] All folds failed")
            return None
        n_failed_folds = expected_folds - len(fold_results)
        if n_failed_folds > 0:
            # Would mean fewer folds than the other models (not comparable).
            print(f"\n[WARN] {model.name} | h={horizon} | {weather_scenario}: "
                  f"{n_failed_folds}/{expected_folds} folds failed (see errors log)")

        # Aggregate fold results. Folds whose test window is fully imputed
        # have NaN metrics; pandas mean/std skip them (skipna).
        results_df = pd.DataFrame(fold_results)
        aggregated = {
            'dataset': self.config.dataset_name,
            'run_name': self.run_name,
            'version': self.config.results_version,
            **self.code_version,
            'library_versions': json.dumps(self.library_versions, sort_keys=True),
            'timestamp': datetime.now().isoformat(),
            'model': model.name,
            'horizon': horizon,
            'weather_scenario': weather_scenario,
            **({'train_window': 'rolling'} if self.config.log_run_info else {}),
            **(self._run_info_columns(model) if self.config.protocol == "paper1r" else {}),
            'model_uses_covariates': model.use_covariates,
            'degradation_seed': self.config.degradation_seed,
            'degradation_model': self.config.degradation_label(),
            'num_weather_vars': results_df['num_weather_vars'].iloc[0] if len(results_df) > 0 else 0,
            'n_folds': len(fold_results),
            'n_failed_folds': n_failed_folds,
            'MAE_mean': results_df['MAE'].mean(),
            'MAE_std': results_df['MAE'].std(),
            'RMSE_mean': results_df['RMSE'].mean(),
            'RMSE_std': results_df['RMSE'].std(),
            'MASE_mean': results_df['MASE'].mean(),
            'MASE_std': results_df['MASE'].std(),
            'sMAPE_mean': results_df['sMAPE'].mean(),
            'sMAPE_std': results_df['sMAPE'].std(),
            'total_test_imputed': results_df['test_imputed'].sum(),
            'total_train_imputed': results_df['train_imputed'].sum(),
            'folds_with_imputed_test': (results_df['test_imputed'] > 0).sum(),
            'total_test_hours': results_df['test_hours'].sum(),
            'partial_folds': (results_df['test_hours'] < horizon).sum(),
            'total_test_scored': results_df['test_scored'].sum(),
            'folds_without_scored_test': (results_df['test_scored'] == 0).sum(),
            'folds_with_convergence_warnings': int((results_df['convergence_warnings'] > 0).sum()),
            # Runtime (seconds) over successful folds
            'fit_time_mean_s': results_df['fit_time_s'].mean(),
            'predict_time_mean_s': results_df['predict_time_s'].mean(),
            'runtime_mean_s': results_df['runtime_s'].mean(),
            'runtime_std_s': results_df['runtime_s'].std(),
            'fit_time_total_s': results_df['fit_time_s'].sum(),
            'predict_time_total_s': results_df['predict_time_s'].sum(),
            'runtime_total_s': results_df['runtime_s'].sum(),
        }

        # Log aggregated results to W&B
        wandb.log({
            f"{model.name}_{weather_scenario}_h{horizon}_MAE": aggregated['MAE_mean'],
            f"{model.name}_{weather_scenario}_h{horizon}_RMSE": aggregated['RMSE_mean'],
            f"{model.name}_{weather_scenario}_h{horizon}_MASE": aggregated['MASE_mean'],
            f"{model.name}_{weather_scenario}_h{horizon}_sMAPE": aggregated['sMAPE_mean'],
            f"{model.name}_{weather_scenario}_h{horizon}_runtime_mean_s": aggregated['runtime_mean_s'],
            f"{model.name}_{weather_scenario}_h{horizon}_runtime_total_s": aggregated['runtime_total_s'],
        })

        # Write results after every experiment, BEFORE the checkpoint: an
        # interrupted run (e.g. cluster time limit) then loses nothing, and a
        # checkpointed experiment always has its rows on disk. The forecasts
        # file is written first, so a failure there leaves the results files
        # untouched.
        self.results.append(aggregated)
        filename_agg = self.output_dir / f"results_master_{self.config.results_version}.csv"
        filename_detailed = self.output_dir / f"detailed_results_master_{self.config.results_version}.csv"
        filename_forecasts = (self.output_dir /
                              f"forecasts_{self.config.dataset_name}_{self.config.results_version}.csv")
        _append_rows(filename_forecasts, pd.concat(fold_forecasts, ignore_index=True))
        _append_rows(filename_detailed, pd.DataFrame(fold_results))
        _append_rows(filename_agg, pd.DataFrame([aggregated]))
        self._save_checkpoint(model.name, horizon, weather_scenario)

        # Log all folds as table
        try:   # W&B is a log only (the results are saved above)
            fold_table = wandb.Table(dataframe=pd.DataFrame(fold_results).astype(str))
            wandb.log({f"{model.name}_{weather_scenario}_h{horizon}_folds": fold_table})
        except Exception as e:  # noqa: BLE001
            print(f"WARNING: W&B fold table not logged ({type(e).__name__}: {e})")

        if verbose:
            print(f" [DONE] ({len(fold_results)} folds) | MAE: {aggregated['MAE_mean']:.1f}")
        n_conv = aggregated['folds_with_convergence_warnings']
        print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] DONE  {self.config.dataset_name} | "
              f"{model.name} | h={horizon} | {weather_scenario} | MAE {aggregated['MAE_mean']:.1f} | "
              f"{(time.time() - t_start) / 60:.1f} min"
              + (f" | not converged in {n_conv} folds" if n_conv else ""), flush=True)

        return aggregated, fold_results

    def run_all_experiments(
        self,
        models: List[BaseForecaster],
        df: pd.DataFrame,
        scenarios: List[str] = None,
        verbose: bool = True
    ) -> pd.DataFrame:
        """
        Run all model-horizon-scenario combinations.
        
        Parameters
        ----------
        models : List[BaseForecaster]
            List of forecasting models to evaluate
        df : pd.DataFrame
            Full dataset
        scenarios : List[str], optional
            List of weather scenarios to test. If None, uses config.weather_scenarios
        verbose : bool, default=True
            Print progress messages
            
        Returns
        -------
        pd.DataFrame
            Results dataframe with all completed experiments
        """
        if scenarios is None:
            scenarios = self.config.weather_scenarios

        # On resume, reload previously completed results from CSV
        filename_agg = self.output_dir / f"results_master_{self.config.results_version}.csv"
        if filename_agg.exists():
            existing = pd.read_csv(filename_agg)
            self.results = existing.to_dict('records')
            # Rows from other code versions must not be mixed into one paper run
            if 'git_commit' not in existing.columns:
                raise RuntimeError(
                    f"{filename_agg} has no git_commit column (written by older code). "
                    f"Move it and its checkpoint/detailed files away, or use a new results_version."
                )
            other = sorted(set(existing['git_commit'].dropna()) - {self.code_version['git_commit']})
            if other:
                print(f"WARNING: {filename_agg} contains rows from other commits: {other}. "
                      f"Current commit: {self.code_version['git_commit']}")

        
        # Calculate total experiments (accounting for skipped combinations)
        total = 0
        for scenario in scenarios:
            for model in models:
                # Count only if model will run
                if not (not uses_weather(model) and self.config.is_degraded(scenario)):
                    total += len(self.config.horizons)
        
        completed = len(self.completed_experiments)
        
        if verbose:
            print(f"Experiments: {len(models)} models x {len(self.config.horizons)} horizons x {len(scenarios)} scenarios")
            print(f"Total: {total} (some skipped for models without covariates)")
            if completed > 0:
                print(f"Resuming from checkpoint: {completed} already completed")

        all_fold_results = []
        
        for scenario in scenarios:
            for model in models:
                # Skip models without (weather) covariates for the degraded scenarios
                if not uses_weather(model) and self.config.is_degraded(scenario):
                    if verbose:
                        print(f"[SKIP] {model.name} for {scenario} (no weather covariates)\n")
                    continue
                
                for horizon in self.config.horizons:
                    if self.config.only_horizons and horizon not in self.config.only_horizons:
                        continue
                    try:
                        result = self.run_single_experiment(
                            model, df, horizon, scenario, verbose
                        )
                    except Exception as e:
                        # Fail only this model/horizon/scenario. Successful
                        # experiments are already saved/checkpointed; this one is
                        # deliberately left uncheckpointed so a rerun retries it.
                        self.failed_experiments.append(
                            (model.name, horizon, scenario, str(e))
                        )
                        print(
                            f"[FAILED EXPERIMENT] {model.name} | h={horizon} | "
                            f"{scenario}: {e}"
                        )
                        result = None

                    if result is not None:
                        aggregated, fold_results = result
                        all_fold_results.extend(fold_results)
                    completed += 1

                    if verbose:
                        print(f"Progress: {completed}/{total}\n")
        
        results_df = pd.DataFrame(self.results)
        
        # Log final results table to W&B
        # (W&B is a log only; the results are in the CSV files. Rows reloaded from the CSV files and new rows
        # can differ in type, e.g. model_seed as a number or as text, which wandb.Table rejects: log the table
        # as text, and never let W&B fail a run whose results are saved.)
        if len(results_df) > 0:
            try:
                summary = results_df.groupby(['model', 'weather_scenario'])[['MAE_mean', 'RMSE_mean', 'MASE_mean']].mean()
                wandb.log({
                    "results_table": wandb.Table(dataframe=results_df.astype(str)),
                    "results_summary": wandb.Table(dataframe=summary.reset_index())
                })
            except Exception as e:  # noqa: BLE001
                print(f"WARNING: W&B results table not logged ({type(e).__name__}: {e}); the CSV results are complete.")



        # Save detailed fold results
        self.detailed_results = all_fold_results

        if self.failed_experiments:
            failed = ", ".join(
                f"{model}/h{horizon}/{scenario}"
                for model, horizon, scenario, _ in self.failed_experiments
            )
            raise RuntimeError(
                f"{len(self.failed_experiments)} experiment(s) failed: {failed}. "
                "Successful experiments were saved and checkpointed; rerun main.py "
                "to retry the failed combinations."
            )

        return results_df
    

    def save_results(self, results_df: pd.DataFrame) -> str:
        """
        Rewrite the aggregated results file without duplicate rows. Aggregated
        and fold-level rows are already written after every experiment
        (run_single_experiment), so nothing is lost if this is never reached.
        """

        # Aggregated results - APPEND mode
        filename_agg = self.output_dir / f"results_master_{self.config.results_version}.csv"
        with file_lock(filename_agg):      # other processes may append to the same file meanwhile
            if filename_agg.exists():
                existing = pd.read_csv(filename_agg)
                results_df = pd.concat([existing, results_df], ignore_index=True)
                results_df = results_df.drop_duplicates(
                    subset=['dataset', 'model', 'horizon', 'weather_scenario', 'run_name'],
                    keep='last'
                )
            results_df.to_csv(filename_agg, index=False)

        if self.config.verbose:
            print(f"Results appended to: {filename_agg}")
        return str(filename_agg)

    def finish(self):
        """Cleanly close the W&B run. Safe to call multiple times."""
        if wandb.run is not None:
            wandb.finish()
            

def compute_and_log_comparative_metrics(config, log_wandb=True):
    """Compute + save comparative metrics from the AGGREGATED results file.

    Tasks are (dataset, horizon, weather_scenario), pooled across all
    datasets; one comparison per (model, weather_scenario). Run this ONCE
    after all cities have finished (main.py calls it when all *selected*
    cities succeeded; it uses whatever rows results_master_{version}.csv
    holds at that moment).
    """
    filename_agg = Path(config.output_dir) / f"results_master_{config.results_version}.csv"
    comparative_df = MetricsCalculator.compute_and_save_comparative_metrics(
        filename_agg, config.output_dir, config.results_version,
        baseline_model=config.baseline_model,
    )
    if log_wandb and wandb.run is not None:
        wandb.log({"comparative_metrics": wandb.Table(dataframe=comparative_df)})
        for _, row in comparative_df.iterrows():
            # scenario in the key: one comparison per (model, scenario)
            key = f"{row['model']}_{row['weather_scenario']}_vs_{row['baseline']}"
            wandb.log({
                f"{key}_win_rate": row['win_rate'],
                f"{key}_win_rate_ci_lower": row['win_rate_ci_lower'],
                f"{key}_win_rate_ci_upper": row['win_rate_ci_upper'],
                f"{key}_skill_score": row['skill_score'],
                f"{key}_skill_score_ci_lower": row['skill_score_ci_lower'],
                f"{key}_skill_score_ci_upper": row['skill_score_ci_upper'],
            })
    if config.verbose:
        print("\nComparative metrics vs", config.baseline_model)
        print(comparative_df[['model', 'weather_scenario', 'n_tasks', 'win_rate', 'skill_score']].to_string(index=False))
    return comparative_df
