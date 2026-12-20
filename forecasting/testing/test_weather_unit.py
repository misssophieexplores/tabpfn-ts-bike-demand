"""
Unit tests for weather degradation functions.

Run with: pytest test_weather_unit.py -v
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import pytest

from config import ForecastConfig
from weather.weather_degradation import (
    degrade_weather_forecast,
    prepare_degradation_parameters,
    degrade_weather_dataset,
    precipitation_detection_rates,
    precipitation_event_statistics,
)
from weather.weather_processor import WeatherProcessor

# Noise-magnitude sensitivity scenarios: not in the default config, but the mechanism stays available and tested.
SENSITIVITY_SCALES = {"degraded": 1.0, "degraded_x050": 0.5, "degraded_x150": 1.5}


class TestWeatherDegradation:
    """Unit tests for individual degradation functions"""
    
    def test_temperature_degradation_reasonable(self):
        """Test temperature degradation produces reasonable values"""
        rng = np.random.default_rng(seed=42)
        actual = 15.0
        degraded = degrade_weather_forecast(actual, 'temperature', 24, rng=rng)
        
        # Should be within reasonable range (e.g., ±10°C)
        assert abs(degraded - actual) < 10.0, f"Degraded temp {degraded} too far from actual {actual}"
    
    def test_wind_speed_non_negative(self):
        """Test wind speed is never negative"""
        rng = np.random.default_rng(seed=42)
        
        # Test multiple values
        for actual in [0.5, 1.0, 5.0]:
            degraded = degrade_weather_forecast(actual, 'wind_speed', 168, rng=rng)
            assert degraded >= 0, f"Wind speed {degraded} is negative!"
    
    def test_reproducibility(self):
        """Test same seed produces identical results"""
        rng1 = np.random.default_rng(seed=42)
        rng2 = np.random.default_rng(seed=42)
        
        actual = 15.0
        deg1 = degrade_weather_forecast(actual, 'temperature', 24, rng=rng1)
        deg2 = degrade_weather_forecast(actual, 'temperature', 24, rng=rng2)
        
        assert deg1 == deg2, "Same seed should produce identical results"
    
    def test_different_seeds_different_results(self):
        """Test different seeds produce different results"""
        rng1 = np.random.default_rng(seed=42)
        rng2 = np.random.default_rng(seed=99)
        
        actual = 15.0
        deg1 = degrade_weather_forecast(actual, 'temperature', 24, rng=rng1)
        deg2 = degrade_weather_forecast(actual, 'temperature', 24, rng=rng2)
        
        assert deg1 != deg2, "Different seeds should produce different results"
    
    def test_precipitation_event_detection(self):
        """Dry hours get false alarms with P(false alarm | dry), wet hours are
        missed with the miss rate (single-value function)."""
        wet_fraction = 0.06
        miss_rate, fa_prob = precipitation_detection_rates(24, wet_fraction)
        rng = np.random.default_rng(seed=42)
        n = 20000
        dry = np.array([degrade_weather_forecast(0.0, 'precipitation', 24, rng=rng,
                                                 wet_fraction=wet_fraction) for _ in range(n)])
        wet = np.array([degrade_weather_forecast(2.0, 'precipitation', 24, rng=rng,
                                                 wet_fraction=wet_fraction) for _ in range(n)])
        assert (dry > 0).mean() == pytest.approx(fa_prob, abs=0.005)
        assert (wet == 0).mean() == pytest.approx(miss_rate, abs=0.015)

    def test_precipitation_requires_wet_fraction(self):
        with pytest.raises(ValueError):
            degrade_weather_forecast(0.0, 'precipitation', 24, rng=np.random.default_rng(0))

    def test_event_statistics_hit_cited_values(self):
        """Miss rate and FAR pass through the cited Sukovich et al. (2014)
        values: Day 1 (24 h) 35 %, Day 2 (48 h) 45 %, 50 % cap from 60 h
        (Day 3: 45-55 %)."""
        for h, expected in [(24, 0.35), (48, 0.45), (60, 0.50), (72, 0.50), (168, 0.50)]:
            miss_rate, far = precipitation_event_statistics(h)
            assert miss_rate == pytest.approx(expected)
            assert far == pytest.approx(expected)

    def test_false_alarm_probability_formula(self):
        """P(false alarm | dry) = FAR / (1 - FAR) * POD * p / (1 - p), with FAR
        the false alarm RATIO of Sukovich et al. (2014)."""
        h, p = 24, 0.06
        miss_rate_src, far = precipitation_event_statistics(h)
        pod = 1 - miss_rate_src
        miss_rate, fa_prob = precipitation_detection_rates(h, p)
        assert miss_rate == pytest.approx(1 - pod)
        assert fa_prob == pytest.approx(far / (1 - far) * pod * p / (1 - p))
        assert fa_prob < 0.05                      # a few percent, not ~35%
        assert precipitation_detection_rates(h, 0.0)[1] == 0.0
        assert precipitation_detection_rates(h, 1.0)[1] == 0.0
        with pytest.raises(ValueError):
            precipitation_detection_rates(h, 1.5)

    def test_simulated_forecasts_reproduce_source_far_and_pod(self):
        """The degraded series must reproduce the published statistics
        (Day 1: FAR 0.35, POD 0.65; Day 2: FAR 0.45, POD 0.55):
        FAR = false alarms / forecast events, POD = hits / observed events."""
        rng = np.random.default_rng(1)
        n, p = 100_000, 0.06
        rain = np.where(rng.random(n) < p, rng.gamma(0.7, 1.5, n) + 0.1, 0.0)
        df = pd.DataFrame({'Rainfall': rain})
        mapping = {'Rainfall': 'precipitation'}
        params = {'solar_cap': 1.0, 'wet_fraction': float((rain > 0).mean())}
        obs = rain > 0
        for h, far_source, pod_source in [(24, 0.35, 0.65), (48, 0.45, 0.55)]:
            deg = degrade_weather_dataset(df, h, params, mapping, seed=h)['Rainfall'].to_numpy()
            fc = deg > 0
            hits, false_alarms = (obs & fc).sum(), (~obs & fc).sum()
            assert false_alarms / (false_alarms + hits) == pytest.approx(far_source, abs=0.02)
            assert hits / obs.sum() == pytest.approx(pod_source, abs=0.02)

    def test_wet_fraction_ignores_snow_depth(self):
        """Wet hour = precipitation > 0. Snow depth (type 'snow_depth') is not
        precipitation: not in the wet-hour share or the rain cap; its value in
        the last training hour is the persistence forecast."""
        df = pd.DataFrame({
            'Solar Radiation': np.ones(10),
            'Rainfall': [0, 1, 0, 0, 0, 2, 0, 0, 0, 0],
            'Snowfall': [0, 1, 0, 3, 5, 5, 4, 4, 3, 2],
        })
        mapping = {'Solar Radiation': 'solar_radiation',
                   'Rainfall': 'precipitation', 'Snowfall': 'snow_depth'}
        params = prepare_degradation_parameters(df, mapping)
        assert params['wet_fraction'] == pytest.approx(0.2)
        assert params['precip_max'] == {'Rainfall': 2.0}
        assert params['persist'] == {'Snowfall': 2.0}

    def test_prepare_degradation_parameters(self):
        """Test degradation parameter computation"""
        column_mapping = {
            'Temperature': 'temperature',
            'Solar Radiation': 'solar_radiation',
        }

        df = pd.DataFrame({
            'Temperature': np.random.randn(100) * 10 + 15,
            'Solar Radiation': np.random.rand(100) * 3
        })
        
        params = prepare_degradation_parameters(df, column_mapping)
        
        assert 'solar_cap' in params
        assert params['solar_cap'] > 0
    
    def test_degrade_dataframe(self):
        """Test dataframe degradation"""
        column_mapping = {
            'Temperature': 'temperature',
            'Humidity': 'humidity',
            'Wind speed': 'wind_speed',
            'Solar Radiation': 'solar_radiation',
        }

        df = pd.DataFrame({
            'Temperature': [15.0, 16.0, 17.0],
            'Humidity': [60.0, 65.0, 70.0],
            'Wind speed': [2.0, 3.0, 4.0],
            'Solar Radiation': [1.5, 2.0, 2.5]
        })
        
        params = prepare_degradation_parameters(df, column_mapping)
        
        df_degraded = degrade_weather_dataset(
            df, 24, params, column_mapping,
            seed=42
        )
        
        assert df_degraded.shape == df.shape
        assert list(df_degraded.columns) == list(df.columns)
        assert not df_degraded.equals(df)

    def _make_weather_processor(self):
        """Helper: minimal config + WeatherProcessor that doesn't need real data.
        These tests cover the "literature" error model (no timestamps needed);
        the measured NWP model is tested in TestMeasuredNWPModel."""
        config = ForecastConfig()
        config.dataset_name = "test"
        config.degradation_model = "literature"
        config.degradation_seed = 42
        config.weather_covariates = [
            'Temperature', 'Humidity', 'Wind speed', 'Solar Radiation',
            'Rainfall', 'Snowfall',
        ]
        config.weather_degradation_mapping = {
            'Temperature': 'temperature',
            'Humidity': 'humidity',
            'Wind speed': 'wind_speed',
            'Solar Radiation': 'solar_radiation',
            'Rainfall': 'precipitation',
            'Snowfall': 'snow_depth',
        }
        config.holiday_col = None
        config.season_col = None
        return WeatherProcessor(config)

    def _make_test_df(self, n_rows=24):
        """Helper: synthetic weather DataFrame with n_rows rows."""
        rng = np.random.default_rng(seed=0)
        return pd.DataFrame({
            'Temperature':    rng.normal(15, 5, n_rows),
            'Humidity':       rng.uniform(40, 90, n_rows),
            'Wind speed':     rng.uniform(0.5, 8, n_rows),
            'Solar Radiation': rng.uniform(0, 3, n_rows),
            'Rainfall':       np.zeros(n_rows),
            'Snowfall':       np.zeros(n_rows),
        })

    def test_train_data_never_degraded(self):
        """Training data must be identical for clean_only and degraded scenarios.

        In an operational setting the model is trained on observed weather, not
        NWP forecasts.  Degrading training covariates would conflate fitting-time
        and inference-time uncertainty, so prepare_weather_data(..., split='train')
        must always return clean data regardless of scenario.
        """
        processor = self._make_weather_processor()
        df = self._make_test_df()

        X_train_clean = processor.prepare_weather_data(
            df, 'clean_only', horizon=24, fold_idx=0, split='train'
        )
        # every degraded scenario, including optional sensitivity ones
        processor.config.degradation_scales = dict(SENSITIVITY_SCALES)
        for scenario in processor.config.degradation_scales:
            X_train_deg = processor.prepare_weather_data(
                df, scenario, horizon=24, fold_idx=0, split='train'
            )

            pd.testing.assert_frame_equal(
                X_train_clean.reset_index(drop=True),
                X_train_deg.reset_index(drop=True),
                check_like=True,
                obj=f"Training data should be identical for clean_only and {scenario}"
            )

    def test_noise_grows_with_lead_time(self):
        """Test error magnitude increases from first to last row of the test window.

        Row i is degraded with lead time (i+1) hours, so the second half of the
        test window should have larger absolute errors than the first half on
        average.  Verified across multiple fold seeds to guard against stochastic
        failures on any single seed.
        """
        processor = self._make_weather_processor()
        horizon = 48
        df = self._make_test_df(n_rows=horizon)

        wins = 0
        n_trials = 10
        for fold_idx in range(n_trials):
            # The train split provides the degradation parameters (solar cap)
            processor.prepare_weather_data(
                df, 'degraded', horizon=horizon, fold_idx=fold_idx, split='train'
            )
            X_clean = processor.prepare_weather_data(
                df, 'clean_only', horizon=horizon, fold_idx=fold_idx, split='test'
            )
            X_deg = processor.prepare_weather_data(
                df, 'degraded', horizon=horizon, fold_idx=fold_idx, split='test'
            )

            errors = (X_deg['Temperature'] - X_clean['Temperature']).abs()
            first_half  = errors.iloc[:horizon // 2].mean()
            second_half = errors.iloc[horizon // 2:].mean()
            if second_half > first_half:
                wins += 1

        # Expect the second half to be noisier in the large majority of trials
        assert wins >= 7, (
            f"Expected noise to grow with lead time in ≥7/10 trials, got {wins}/10"
        )
    # ------------------------------------------------------------------
    # Regression tests for fixes that change results
    # ------------------------------------------------------------------
    def test_degraded_test_requires_train_split(self):
        """The test split cannot be degraded before the train split of the fold."""
        processor = self._make_weather_processor()
        with pytest.raises(RuntimeError):
            processor.prepare_weather_data(
                self._make_test_df(), 'degraded', horizon=24, fold_idx=0, split='test'
            )

    def test_solar_cap_from_training_fold(self):
        """Degraded solar radiation is capped at the 99.5th percentile of the
        clean TRAINING fold, not of the test window."""
        processor = self._make_weather_processor()
        train = self._make_test_df(n_rows=720)
        train['Solar Radiation'] = np.linspace(0, 1.0, 720)
        test = self._make_test_df(n_rows=168)
        test['Solar Radiation'] = 3.0          # far above the training cap
        processor.prepare_weather_data(train, 'degraded', horizon=168, fold_idx=0, split='train')
        cap = np.percentile(train['Solar Radiation'], 99.5)
        assert processor.degradation_params['solar_cap'] == pytest.approx(cap)
        X_deg = processor.prepare_weather_data(test, 'degraded', horizon=168, fold_idx=0, split='test')
        assert X_deg['Solar Radiation'].max() <= cap + 1e-12

    def test_seeds_unique_across_horizons(self):
        """fold 18 at h=6 and fold 0 at h=24 had the same seed with the old
        formula (base_seed + fold_idx + horizon); they must differ now."""
        processor = self._make_weather_processor()
        df = self._make_test_df(n_rows=6)
        out = []
        for horizon, fold_idx in [(6, 18), (24, 0)]:
            processor.prepare_weather_data(df, 'degraded', horizon=horizon, fold_idx=fold_idx, split='train')
            X = processor.prepare_weather_data(df, 'degraded', horizon=horizon, fold_idx=fold_idx, split='test')
            out.append(X['Temperature'].values - df['Temperature'].values)
        assert not np.allclose(out[0], out[1])

    def test_dry_cold_window_float_columns(self):
        """Cold, dry test window: the precipitation and snow-depth columns
        come out as float (pandas >= 3 rejects floats in an int column)."""
        processor = self._make_weather_processor()
        df = self._make_test_df(n_rows=6)
        df['Temperature'] = -5.0
        for fold_idx in range(50):
            processor.prepare_weather_data(df, 'degraded', horizon=6, fold_idx=fold_idx, split='train')
            X = processor.prepare_weather_data(df, 'degraded', horizon=6, fold_idx=fold_idx, split='test')
            assert X['Rainfall'].dtype.kind == 'f' and X['Snowfall'].dtype.kind == 'f'

    def test_one_false_alarm_draw_per_hour(self):
        """Dry test window: the share of hours with forecast precipitation
        equals P(false alarm | dry). The wet-hour share comes from the
        training fold; snow lying on the ground does not make an hour wet."""
        processor = self._make_weather_processor()
        horizon, n_folds = 24, 400
        train = self._make_test_df(n_rows=720)
        train['Rainfall'] = np.where(np.arange(720) % 20 == 0, 1.0, 0.0)   # 5 % wet hours
        train['Snowfall'] = 3.0                                           # snow on the ground: not wet
        test = self._make_test_df(n_rows=horizon)                         # completely dry
        shares = []
        for fold_idx in range(n_folds):
            processor.prepare_weather_data(train, 'degraded', horizon=horizon, fold_idx=fold_idx, split='train')
            X = processor.prepare_weather_data(test, 'degraded', horizon=horizon, fold_idx=fold_idx, split='test')
            shares.append((X['Rainfall'] > 0).mean())
            assert (X['Snowfall'] == 3.0).all()                           # persistence
        assert processor.degradation_params['wet_fraction'] == pytest.approx(0.05)
        expected = np.mean([precipitation_detection_rates(lt, 0.05)[1] for lt in range(1, horizon + 1)])
        assert np.mean(shares) == pytest.approx(expected, abs=0.006)

    def test_dry_training_fold_gives_no_false_alarms(self):
        """No wet hour in the training fold: wet-hour share 0, no false alarms."""
        processor = self._make_weather_processor()
        df = self._make_test_df(n_rows=48)
        for fold_idx in range(20):
            processor.prepare_weather_data(df, 'degraded', horizon=48, fold_idx=fold_idx, split='train')
            X = processor.prepare_weather_data(df, 'degraded', horizon=48, fold_idx=fold_idx, split='test')
            assert (X['Rainfall'] == 0).all() and (X['Snowfall'] == 0).all()

    # ------------------------------------------------------------------
    # Noise-magnitude sensitivity (degraded scenarios with noise_scale)
    # ------------------------------------------------------------------
    def test_degraded_scenarios_in_config(self):
        """'degraded' is the calibrated model (1.0); v8 adds the ablations
        1.5 x and 2 x; every degraded scenario is in weather_scenarios and
        recognised by is_degraded()."""
        config = ForecastConfig()
        assert config.degradation_scales == {'degraded': 1.0, 'degraded_x150': 1.5, 'degraded_x200': 2.0}
        assert config.weather_scenarios == ['all_weather', 'clean_only', 'degraded',
                                            'degraded_x150', 'degraded_x200']
        for scenario in config.degradation_scales:
            assert config.is_degraded(scenario)
            assert scenario in config.weather_scenarios
        assert not config.is_degraded('clean_only')
        assert not config.is_degraded('all_weather')

    def test_degraded_is_unscaled_model(self):
        """'degraded' passes noise_scale=1.0: its output equals
        degrade_weather_dataset with the default noise_scale (the calibrated
        error model, same seed)."""
        processor = self._make_weather_processor()
        horizon, fold_idx = 24, 5
        df = self._make_test_df(n_rows=horizon)
        df['Rainfall'] = np.tile([0.0, 2.0], horizon // 2)
        processor.prepare_weather_data(df, 'degraded', horizon=horizon, fold_idx=fold_idx, split='train')
        X = processor.prepare_weather_data(df, 'degraded', horizon=horizon, fold_idx=fold_idx, split='test')
        expected = degrade_weather_dataset(
            df[X.columns], horizon, processor.degradation_params,
            processor.config.weather_degradation_mapping,
            seed=processor.config.degradation_seed + 10000 * horizon + fold_idx,
            lead_times=np.arange(1, horizon + 1),
        )
        pd.testing.assert_frame_equal(X, expected)

    def test_noise_scales_share_random_numbers(self):
        """All degraded scenarios of a (horizon, fold) use the same random
        numbers; only the error magnitude differs. Temperature errors
        (additive Gaussian, no clipping) are proportional to the scale, and
        the wet/dry pattern of precipitation (event detection, not scaled) is
        the same in every scenario."""
        processor = self._make_weather_processor()
        processor.config.degradation_scales = dict(SENSITIVITY_SCALES)
        horizon = 48
        df = self._make_test_df(n_rows=horizon)
        df['Temperature'] = 25.0
        df['Rainfall'] = np.tile([0.0, 2.0], horizon // 2)
        out = {}
        for scenario in processor.config.degradation_scales:
            processor.prepare_weather_data(df, scenario, horizon=horizon, fold_idx=3, split='train')
            out[scenario] = processor.prepare_weather_data(
                df, scenario, horizon=horizon, fold_idx=3, split='test'
            )
        err_1 = out['degraded']['Temperature'] - df['Temperature']
        wet_1 = out['degraded']['Rainfall'] > 0
        for scenario, scale in processor.config.degradation_scales.items():
            err = out[scenario]['Temperature'] - df['Temperature']
            np.testing.assert_allclose(err, scale * err_1, rtol=1e-9, atol=1e-9)
            wet = out[scenario]['Rainfall'] > 0
            assert (wet == wet_1).all(), f"{scenario}: precipitation events differ from 'degraded'"

    def test_negative_noise_scale_raises(self):
        with pytest.raises(ValueError):
            degrade_weather_forecast(15.0, 'temperature', 24,
                                     rng=np.random.default_rng(0), noise_scale=-0.5)

    def test_fold_idx_out_of_range(self):
        processor = self._make_weather_processor()
        df = self._make_test_df()
        processor.prepare_weather_data(df, 'degraded', horizon=24, fold_idx=0, split='train')
        with pytest.raises(ValueError):
            processor.prepare_weather_data(df, 'degraded', horizon=24, fold_idx=10000, split='test')

    def test_no_phase_correction_snow_depth_persistence(self):
        """London/Washington column names: precipitation stays in the
        precipitation column at any temperature (no rain/snow phase
        correction); snow depth is the value of the last training hour in
        every test hour, whatever the test window's own snow depth."""
        config = ForecastConfig()
        config.dataset_name = "test"
        config.weather_covariates = ['temperature_c', 'solar_radiation_wm2', 'precipitation_mm', 'snow_depth_cm']
        config.weather_degradation_mapping = {
            'temperature_c': 'temperature', 'solar_radiation_wm2': 'solar_radiation',
            'precipitation_mm': 'precipitation', 'snow_depth_cm': 'snow_depth',
        }
        config.holiday_col = None
        config.season_col = None
        config.degradation_seed = 42
        config.degradation_model = "literature"
        processor = WeatherProcessor(config)
        n = 48
        train = pd.DataFrame({'temperature_c': np.full(720, -5.0),
                              'solar_radiation_wm2': np.full(720, 100.0),
                              'precipitation_mm': np.where(np.arange(720) % 4 == 0, 1.0, 0.0),
                              'snow_depth_cm': np.linspace(10.0, 6.0, 720)})
        test = pd.DataFrame({'temperature_c': np.full(n, -5.0),         # cold: the old code moved rain to snow
                             'solar_radiation_wm2': np.full(n, 100.0),
                             'precipitation_mm': np.full(n, 2.0),
                             'snow_depth_cm': np.linspace(0.0, 20.0, n)})
        processor.prepare_weather_data(train, 'degraded', horizon=n, fold_idx=0, split='train')
        X = processor.prepare_weather_data(test, 'degraded', horizon=n, fold_idx=0, split='test')
        assert (X['precipitation_mm'] > 0).sum() > n // 3      # hits stay precipitation
        assert (X['snow_depth_cm'] == 6.0).all()                # last training hour

    def test_two_precipitation_columns_rejected(self):
        """Snowfall or snow depth mapped as 'precipitation' next to rain is
        rejected (one total-precipitation column per city)."""
        processor = self._make_weather_processor()
        processor.config.weather_degradation_mapping['Snowfall'] = 'precipitation'
        df = self._make_test_df()
        processor.prepare_weather_data(df, 'degraded', horizon=24, fold_idx=0, split='train')
        with pytest.raises(ValueError):
            processor.prepare_weather_data(df, 'degraded', horizon=24, fold_idx=0, split='test')


# ======================================================================
# Measured NWP error model (config.degradation_model = "nwp_measured")
# ======================================================================
import importlib
import json
from weather.nwp_error_model import (
    load_error_model, run_init_and_leads, fresh_start_and_leads, to_utc, ar1, MAX_LEAD,
    capped_mean_log, capped_lognormal, clipped_mean_shift, clipped_normal_shift, RAIN_CAP_FACTOR,
)

CITY_MODULES = {"seoul": "config_seoul", "london": "config_london", "washington": "config_washington"}


def _city_config(city):
    config = importlib.import_module(CITY_MODULES[city]).get_config()
    calib = Path(__file__).resolve().parent.parent / str(config.nwp_calibration_file)
    if not calib.exists():   # the Seoul calibration of the 2011-2018 data is not in the public repository
        pytest.skip(f"{calib.name} not in the repository")
    return config


def _precip_col(config):
    """The city's total-precipitation column (exactly one)."""
    cols = [c for c, t in config.weather_degradation_mapping.items() if t == "precipitation"]
    assert len(cols) == 1, cols
    return cols[0]


def _synthetic_city_data(config, start, n_hours, seed=0, rain_every=None):
    """Clean weather in the city's own columns, with its date column."""
    rng = np.random.default_rng(seed)
    m = config.weather_degradation_mapping
    t = pd.date_range(start, periods=n_hours, freq="h")
    df = pd.DataFrame({config.date_col: t})
    for col, typ in m.items():
        if typ == "temperature":
            df[col] = 12 + 6 * np.sin(2 * np.pi * (t.hour - 9) / 24) + rng.normal(0, 1, n_hours)
        elif typ == "humidity":
            df[col] = rng.uniform(40, 90, n_hours)
        elif typ == "wind_speed":
            df[col] = rng.uniform(0.5, 6, n_hours)
        elif typ == "solar_radiation":
            df[col] = np.where((t.hour >= 7) & (t.hour <= 17), 300.0, 0.0)
        elif typ == "visibility":
            df[col] = rng.uniform(2, 30, n_hours)
        elif typ in ("precipitation", "snow_depth"):
            df[col] = 0.0
    if rain_every:
        df[_precip_col(config)] = np.where(np.arange(n_hours) % rain_every == 0, 1.5, 0.0)
    for col in [config.holiday_col, config.season_col]:
        if col:
            df[col] = 0
    return df


def _processor(city, fresh=True, remove_bias=True):
    config = _city_config(city)
    config.nwp_fresh_forecast = fresh
    config.nwp_remove_bias = remove_bias
    config.weather_covariates = list(config.weather_degradation_mapping) + [
        c for c in [config.holiday_col, config.season_col] if c]
    return WeatherProcessor(config)


class TestMeasuredNWPModel:
    """Per-city error model measured from real ECMWF IFS HRES forecasts."""

    def test_default_model_and_city_settings(self):
        cfg = ForecastConfig()
        assert cfg.degradation_model == "nwp_measured"
        assert cfg.nwp_fresh_forecast and cfg.nwp_remove_bias and cfg.nwp_seasonal_rain
        assert cfg.nwp_rain_intensity_dependent
        assert cfg.nwp_rain_frequency_unbiased
        assert cfg.nwp_mean_preserving_caps and cfg.nwp_rain_amount_unbiased
        assert cfg.degradation_label() == ("nwp_measured(fresh,no_bias,seasonal_rain,intensity_miss,"
                                           "rain_freq_unbiased,rain_amount_unbiased,cap_mean)")
        cfg.nwp_remove_bias = False                  # cap_mean needs the bias removed
        assert cfg.degradation_label() == ("nwp_measured(fresh,with_bias,seasonal_rain,intensity_miss,"
                                           "rain_freq_unbiased,rain_amount_unbiased)")
        cfg.nwp_rain_frequency_unbiased = False      # amounts are balanced only with frequencies
        assert cfg.degradation_label() == "nwp_measured(fresh,with_bias,seasonal_rain,intensity_miss)"
        for city in CITY_MODULES:
            config = _city_config(city)
            assert config.timezone
            model = load_error_model(config.nwp_calibration_file)
            assert model.tqw_errors.shape[1:] == (MAX_LEAD + 1, 3)
            assert np.isfinite(model.tqw_errors[:, 1:, :]).all(axis=(1, 2)).sum() > 500

    def test_run_and_lead_times(self):
        """Issue time = first test hour - 1 h; newest 00/12 UTC run that is
        6 h old by then. Lead of the first hour 7..18 h, for every start hour."""
        cases = {  # first test hour (UTC) -> (run start, first lead)
            "2015-06-01 12:00": ("2015-06-01 00:00", 12),
            "2015-06-01 19:00": ("2015-06-01 12:00", 7),
            "2015-06-01 18:00": ("2015-06-01 00:00", 18),
            "2015-06-01 03:00": ("2015-05-31 12:00", 15),
        }
        for first, (init, lead0) in cases.items():
            times = pd.date_range(first, periods=24, freq="h")
            got_init, leads = run_init_and_leads(times)
            assert got_init == pd.Timestamp(init)
            assert leads[0] == lead0 and (np.diff(leads) == 1).all()
        for h in range(24):
            times = pd.date_range(pd.Timestamp("2016-01-10") + pd.Timedelta(hours=h), periods=168, freq="h")
            _, leads = run_init_and_leads(times)
            assert 7 <= leads[0] <= 18 and leads[-1] <= MAX_LEAD

    def test_seasonal_rain_parameters(self):
        """Rain error rates per time of year: 12 monthly bins, linear
        interpolation by day of year (weights sum to 1, a bin centre gets its
        own values); year-round values when switched off. Seoul rain is
        measured against the station, London and Washington against ERA5.
        Washington's forecast misses summer rain more often than winter rain."""
        for city in CITY_MODULES:
            model = load_error_model(_city_config(city).nwp_calibration_file)
            assert model.season_doy is not None and model.miss_rate_seasonal.shape == (12, MAX_LEAD + 1)
            assert model.has_intensity_miss
            assert model.intensity_split_mm == pytest.approx(1.0)
            assert model.miss_rate_intensity.shape == (2, MAX_LEAD + 1)
            assert model.miss_rate_intensity_seasonal.shape == (12, 2, MAX_LEAD + 1)
            for doy in [1, 15, 100, 196, 300, 365]:
                w = model.season_weights(doy)
                assert w.sum() == pytest.approx(1.0) and (w >= 0).all() and (w > 0).sum() <= 2
            k = 6                                                      # 15 July
            np.testing.assert_allclose(model.rain_params(model.season_doy[k])[0],
                                       model.miss_rate_seasonal[k])
            for got, year_round in zip(model.rain_params(196, seasonal=False),
                                       (model.miss_rate, model.far, model.hit_mean_log, model.hit_sd_log)):
                assert got is year_round
            for arr in (model.miss_rate_seasonal, model.far_seasonal, model.hit_sd_log_seasonal):
                assert np.isfinite(arr[:, 1:169]).all()
            assert np.isfinite(model.miss_rate_intensity[:, 1:169]).all()
            assert np.isfinite(model.miss_rate_intensity_seasonal[:, :, 1:169]).all()
            # The measured effect motivating the two-class model: light
            # precipitation is missed more often at 24 h in every city.
            assert model.miss_rate_intensity[0, 24] > model.miss_rate_intensity[1, 24]
            ref = json.loads(model.summary)["precipitation"]["reference"]
            assert ("NOAA ISD" in ref) if city == "seoul" else ("era5" in ref.lower())
        dc = load_error_model(_city_config("washington").nwp_calibration_file)
        assert dc.rain_params(196)[0][24] > dc.rain_params(15)[0][24]

    def test_rain_intensity_switch_changes_miss_detection(self):
        """With intensity dependence on, the same random draw can miss light
        precipitation and detect >=1 mm/h precipitation. With it off both
        hours use the same previous overall miss rate."""
        model = load_error_model(_city_config("seoul").nwp_calibration_file)
        intensity = model.rain_miss_rates(196, seasonal=True, intensity_dependent=True)
        L = 24
        assert intensity[0, L] > intensity[1, L]
        u = (intensity[0, L] + intensity[1, L]) / 2.0
        precip = pd.DataFrame({"precipitation_mm": [0.5, 2.0]})
        common = dict(
            precip=precip, leads=np.array([L, L]), wet_fraction=0.1,
            u_miss=np.array([u, u]), u_fa=np.ones(2), z_hit=np.zeros(2),
            z_fa_amount=np.zeros(2), s=0.0, fa_col="precipitation_mm",
            remove_bias=True, params=model.rain_params(196), frequency_unbiased=False,
        )
        got = model._precipitation(**common, intensity_miss=intensity)
        assert got.loc[0, "precipitation_mm"] == 0.0
        assert got.loc[1, "precipitation_mm"] == pytest.approx(2.0)

        old = model._precipitation(
            **common,
            intensity_miss=model.rain_miss_rates(196, seasonal=True,
                                                 intensity_dependent=False),
        )
        assert (old["precipitation_mm"] > 0).nunique() == 1

    def test_rain_frequency_option(self):
        """nwp_rain_frequency_unbiased (default on): false alarms equal misses,
        so the degraded data are wet about as often as the clean data;
        off: the measured false-alarm ratio (Seoul's raw forecast is wet
        about twice as often as the station)."""
        assert ForecastConfig().nwp_rain_frequency_unbiased
        ratio = {}
        for unbiased in (False, True):
            proc = _processor("seoul")
            proc.config.nwp_rain_frequency_unbiased = unbiased
            n_obs = n_fc = 0
            for fold in range(120):
                start = pd.Timestamp("2018-06-01") + pd.Timedelta(hours=int(31 * fold))
                df = _synthetic_city_data(proc.config, start, 720 + 48, seed=fold, rain_every=9)
                train, test = df.iloc[:720], df.iloc[720:].reset_index(drop=True)
                proc.prepare_weather_data(train, "degraded", horizon=48, fold_idx=fold, split="train")
                X = proc.prepare_weather_data(test, "degraded", horizon=48, fold_idx=fold, split="test")
                assert proc.last_degradation_info["rain_frequency_unbiased"] == unbiased
                n_obs += int((test["precipitation_mm"] > 0).sum())
                n_fc += int((X["precipitation_mm"] > 0).sum())
            ratio[unbiased] = n_fc / n_obs
        assert ratio[True] == pytest.approx(1.0, abs=0.2)
        assert ratio[False] > 1.4

    def test_intensity_misses_and_false_alarm_balance_mixed_rain(self):
        """Intensity-dependent misses with light (<1 mm/h) and stronger rain
        mixed (70 / 30 % in training and test): each class is missed at its
        calibrated rate, and false alarms balance the combined misses, so the
        degraded data are wet about as often as the clean data; with
        nwp_rain_amount_unbiased their amounts also balance the missed amounts."""
        h = 48
        for city in CITY_MODULES:
            proc = _processor(city)
            cfg = proc.config
            assert cfg.nwp_rain_intensity_dependent and cfg.nwp_rain_frequency_unbiased
            col = _precip_col(cfg)
            model = load_error_model(cfg.nwp_calibration_file)
            rng = np.random.default_rng(7)
            n = dict(wl=0, ml=0, ws=0, ms=0, obs=0, fc=0)
            exp_l, exp_s = [], []
            for fold in range(300):
                start = pd.Timestamp("2018-07-01") + pd.Timedelta(hours=7 * fold)
                df = _synthetic_city_data(cfg, start, 720 + h, seed=fold)
                wet = rng.random(len(df)) < 0.12
                light = rng.random(len(df)) < 0.7
                df[col] = np.where(wet, np.where(light, 0.3, 2.5), 0.0)
                train, test = df.iloc[:720], df.iloc[720:].reset_index(drop=True)
                proc.prepare_weather_data(train, "degraded", horizon=h, fold_idx=fold, split="train")
                X = proc.prepare_weather_data(test, "degraded", horizon=h, fold_idx=fold, split="test")
                info = proc.last_degradation_info
                assert info["rain_intensity_dependent"]
                leads = np.arange(info["lead_first"], info["lead_last"] + 1)
                rates = model.rain_miss_rates(pd.Timestamp(info["forecast_start_utc"]).dayofyear,
                                              True, True)
                o, f = test[col].to_numpy(), X[col].to_numpy()
                lt, st = (o > 0) & (o < 1), o >= 1
                n["wl"] += lt.sum(); n["ml"] += (lt & (f == 0)).sum()
                n["ws"] += st.sum(); n["ms"] += (st & (f == 0)).sum()
                n["obs"] += (o > 0).sum(); n["fc"] += (f > 0).sum()
                n["miss_mm"] = n.get("miss_mm", 0) + o[(o > 0) & (f == 0)].sum()
                n["fa_mm"] = n.get("fa_mm", 0) + f[(o == 0) & (f > 0)].sum()
                exp_l += list(rates[0, leads][lt]); exp_s += list(rates[1, leads][st])
            assert n["ml"] / n["wl"] == pytest.approx(np.mean(exp_l), abs=0.06), city
            assert n["ms"] / n["ws"] == pytest.approx(np.mean(exp_s), abs=0.06), city
            assert n["ml"] / n["wl"] > n["ms"] / n["ws"], city
            assert n["fc"] / n["obs"] == pytest.approx(1.0, abs=0.15), city
            # nwp_rain_amount_unbiased: false alarms add about what misses remove
            assert n["fa_mm"] / n["miss_mm"] == pytest.approx(1.0, abs=0.25), city

    def test_seoul_winter_split_station_and_forecast(self):
        """Seoul November-March: the station's 3-hour totals (at 00, 03, ...,
        21 KST) are split over their three hours, and the forecast is split
        over the same windows (sum of the run's three hours / 3), so both
        sides are compared alike. The month is taken in Korean time at the
        end of the window, as for the bike data (data/build_weather_v7.py)."""
        nwp_dir = str(Path(__file__).resolve().parent.parent / "weather" / "nwp")
        if nwp_dir not in sys.path:
            sys.path.insert(0, nwp_dir)
        import analyze_nwp_errors as A
        # window end and the Korean-time month rule
        t = pd.DatetimeIndex(["2024-12-01 01:00", "2024-12-01 03:00", "2024-12-01 04:00"])
        assert list(A.seoul_window_end(t)) == list(pd.DatetimeIndex(
            ["2024-12-01 03:00", "2024-12-01 03:00", "2024-12-01 06:00"]))
        utc = pd.DatetimeIndex(["2024-10-31 14:00",   # 31 Oct 23 KST, window ends 1 Nov 00 KST
                                "2024-10-31 11:00",   # 31 Oct 20 KST, window ends 31 Oct 21 KST
                                "2025-03-31 14:00",   # 31 Mar 23 KST, window ends 1 Apr 00 KST
                                "2025-03-31 11:00"])  # 31 Mar 20 KST, window ends 31 Mar 21 KST
        assert list(A.seoul_winter(utc)) == [True, False, False, True]
        # station: a 3-hour total at 1 Nov 03 KST is split, one at 1 Apr 03 KST is not
        idx = pd.date_range("2024-10-31 12:00", periods=12, freq="h").append(
            pd.date_range("2025-03-31 12:00", periods=12, freq="h"))
        s = pd.Series(0.0, index=idx)
        s[pd.Timestamp("2024-10-31 18:00")] = 0.6
        s[pd.Timestamp("2025-03-31 18:00")] = 0.6
        r = A.spread_seoul_winter_precip(s)
        np.testing.assert_allclose(r[pd.date_range("2024-10-31 16:00", periods=3, freq="h")], 0.2)
        assert r[pd.Timestamp("2025-03-31 18:00")] == 0.6
        assert r[pd.Timestamp("2025-03-31 17:00")] == 0.0
        # forecast: split per run over the same windows; incomplete window -> NaN;
        # April-October unchanged
        v = pd.date_range("2024-12-01 01:00", periods=8, freq="h")
        p = pd.DataFrame({"init": pd.Timestamp("2024-12-01 00:00"), "valid": v,
                          "fc": [0.1, 0.0, 0.2, 0.3, 0.0, 0.0, 0.9, 0.0]})
        q = A.split_seoul_winter_forecast(p)
        np.testing.assert_allclose(q.fc[:6], [0.1, 0.1, 0.1, 0.1, 0.1, 0.1])
        assert q.fc[6:].isna().all()                     # window 07-09 UTC has only 2 hours
        assert abs(q.fc[:6].sum() - p.fc[:6].sum()) < 1e-12  # totals kept
        p2 = p.assign(init=pd.Timestamp("2024-07-01 00:00"),
                      valid=v - pd.Timestamp("2024-12-01") + pd.Timestamp("2024-07-01"))
        pd.testing.assert_series_equal(A.split_seoul_winter_forecast(p2).fc, p2.fc)
        # two runs are split separately
        p3 = pd.concat([p.iloc[:3], p.iloc[:3].assign(init=pd.Timestamp("2024-11-30 12:00"),
                                                      fc=[0.3, 0.3, 0.3])])
        np.testing.assert_allclose(A.split_seoul_winter_forecast(p3).fc, [0.1] * 3 + [0.3] * 3)

    def test_seoul_winter_wet_rule_same_for_station_and_forecast(self):
        """Wet-hour rule of the calibration: Seoul winter split hours are wet
        if their 3-hour total is >= 0.1 mm (split value >= 0.1/3), for the
        station and the forecast alike; otherwise >= 0.1 mm/h."""
        nwp_dir = str(Path(__file__).resolve().parent.parent / "weather" / "nwp")
        if nwp_dir not in sys.path:
            sys.path.insert(0, nwp_dir)
        import build_nwp_calibration as B
        vals = [0.1 / 3, 0.03, 0.05, 0.1]
        winter = pd.DataFrame({"valid": pd.Timestamp("2025-01-10 03:00"), "ob": vals, "fc": vals})
        summer = winter.assign(valid=pd.Timestamp("2025-07-10 03:00"))
        ow, fw = B.precipitation_wet_masks(winter, "seoul")
        assert list(ow) == list(fw) == [True, False, True, True]
        ow, fw = B.precipitation_wet_masks(summer, "seoul")
        assert list(ow) == list(fw) == [False, False, False, True]
        ow, fw = B.precipitation_wet_masks(winter, "london")
        assert list(ow) == list(fw) == [False, False, False, True]

    def test_rain_capped_at_training_maximum(self):
        """Degraded rain never exceeds the training fold's maximum of the
        column or, if larger, RAIN_CAP_FACTOR (2) x the hour's measured amount
        with nwp_mean_preserving_caps (default; the hour's measured amount
        without it): the lognormal amount error has no upper limit. With the
        switch, an hour above the training maximum keeps an amount error."""
        for caps_on, factor in ((True, RAIN_CAP_FACTOR), (False, 1.0)):
            proc = _processor("seoul")
            cfg = proc.config
            cfg.nwp_mean_preserving_caps = caps_on
            n_below = n_wet = 0
            heavy = []
            for fold in range(60):
                df = _synthetic_city_data(cfg, pd.Timestamp("2018-07-01") + pd.Timedelta(hours=37 * fold),
                                          720 + 168, seed=fold, rain_every=3)
                df.loc[df.index < 720, "precipitation_mm"] = np.where(df.index[df.index < 720] % 3 == 0, 2.0, 0.0)
                df.loc[df.index == 720 + 30, "precipitation_mm"] = 10.0     # above the training maximum
                train, test = df.iloc[:720], df.iloc[720:].reset_index(drop=True)
                proc.prepare_weather_data(train, "degraded", horizon=168, fold_idx=fold, split="train")
                assert proc.degradation_params["precip_max"] == {"precipitation_mm": 2.0}
                X = proc.prepare_weather_data(test, "degraded", horizon=168, fold_idx=fold, split="test")
                cap = np.maximum(2.0, factor * test["precipitation_mm"].to_numpy())
                tot = X["precipitation_mm"].to_numpy()
                assert (tot <= cap + 1e-9).all()
                wet = (test["precipitation_mm"] > 0).to_numpy() & (tot > 0)
                n_wet += int(wet.sum()); n_below += int((tot[wet] < cap[wet] - 1e-9).sum())
                if tot[30] > 0:
                    heavy.append(tot[30])
            assert n_below > 0.3 * n_wet          # the cap does not flatten every hour
            heavy = np.array(heavy)
            assert len(heavy) > 20
            if caps_on:
                assert (heavy != 10.0).all() and (heavy <= 20.0).all() and (heavy > 10.0).any()
            else:
                assert (heavy <= 10.0).all()

    def test_heavy_rain_hit_keeps_amount_error(self):
        """nwp_mean_preserving_caps: a hit hour above the training maximum gets
        an amount different from its observed x, at most RAIN_CAP_FACTOR x
        (2x), and its Monte Carlo mean over z is within 1 % of x. Without the
        switch the cap is x (only downward errors)."""
        model = load_error_model(_city_config("seoul").nwp_calibration_file)
        n, L, x, tmax = 100_000, 24, 10.0, 4.0
        common = dict(precip=pd.DataFrame({"precipitation_mm": np.full(n, x)}), leads=np.full(n, L),
                      wet_fraction=0.1, u_miss=np.ones(n), u_fa=np.ones(n),
                      z_hit=np.random.default_rng(9).standard_normal(n), z_fa_amount=np.zeros(n),
                      s=1.0, fa_col="precipitation_mm", remove_bias=True,
                      params=model.rain_params(196), caps={"precipitation_mm": tmax})
        on = model._precipitation(**common, mean_preserving_caps=True)["precipitation_mm"].to_numpy()
        assert (on != x).all() and (on > 0).all() and on.max() <= RAIN_CAP_FACTOR * x
        assert on.mean() == pytest.approx(x, rel=0.01)
        assert (on > x).any() and (on < x).any()
        off = model._precipitation(**common, mean_preserving_caps=False)["precipitation_mm"].to_numpy()
        assert off.max() <= x and off.mean() < 0.9 * x

    def test_city_seed_term(self):
        """Measured model: the three cities get different random numbers for
        the same horizon and fold; the same city always the same."""
        from weather.weather_processor import city_seed_term
        terms = {c: city_seed_term(c) for c in CITY_MODULES}
        assert len(set(terms.values())) == 3 and city_seed_term(None) == 0
        out = []
        for name in ("seoul", "seoul", "london"):
            proc = _processor("seoul")
            proc.config.dataset_name = name
            df = _synthetic_city_data(proc.config, "2018-05-01", 720 + 24)
            train, test = df.iloc[:720], df.iloc[720:].reset_index(drop=True)
            proc.prepare_weather_data(train, "degraded", horizon=24, fold_idx=3, split="train")
            X = proc.prepare_weather_data(test, "degraded", horizon=24, fold_idx=3, split="test")
            out.append(X["Temperature"].to_numpy())
        np.testing.assert_array_equal(out[0], out[1])
        assert not np.allclose(out[0], out[2])

    def test_fresh_forecast_leads(self):
        """Fresh forecast: lead times 1..n for any start hour; errors replayed
        from the 00/12 UTC run closest to the issue time of day (tie: the
        earlier one)."""
        cases = {  # first test hour (UTC) -> replay start hour
            "2015-06-01 01:00": 0, "2015-06-01 06:00": 0, "2015-06-01 07:00": 0,
            "2015-06-01 08:00": 12, "2015-06-01 13:00": 12, "2015-06-01 19:00": 12,
            "2015-06-01 20:00": 0, "2015-06-02 00:00": 0,
        }
        for first, hour in cases.items():
            times = pd.date_range(first, periods=48, freq="h")
            issue, start_hour, leads = fresh_start_and_leads(times)
            assert issue == times[0] - pd.Timedelta(hours=1)
            assert start_hour == hour, first
            assert list(leads) == list(range(1, 49))

    def test_local_time_to_utc(self):
        t = ["2015-07-01 12:00", "2015-01-15 12:00"]
        assert list(to_utc(t, "Asia/Seoul").hour) == [3, 3]
        assert list(to_utc(t, "Europe/London").hour) == [11, 12]
        assert list(to_utc(t, "America/New_York").hour) == [16, 17]
        # repeated autumn hour (read as daylight-saving time = the first
        # occurrence, kept by load_and_prepare_data) and missing spring hour
        assert to_utc(["2015-10-25 01:00"], "Europe/London")[0] == pd.Timestamp("2015-10-25 00:00")
        assert to_utc(["2012-11-04 01:00"], "America/New_York")[0] == pd.Timestamp("2012-11-04 05:00")
        assert len(to_utc(["2015-03-29 01:00"], "Europe/London")) == 1

    # Test windows across a clock change: naive local hours as in the data
    # after load_and_prepare_data (repeated autumn hour once, non-existent
    # spring hour present). (city, time zone, first test hour, change)
    DST_WINDOWS = [
        ("london", "Europe/London", "2016-03-26 22:00", "spring"),          # 27 Mar 2016 01:00
        ("london", "Europe/London", "2016-10-30 00:00", "autumn"),          # v7 fold
        ("washington", "America/New_York", "2012-03-10 22:00", "spring"),   # 11 Mar 2012 02:00
        ("washington", "America/New_York", "2012-11-04 00:00", "autumn"),   # v7 fold
    ]

    def test_leads_count_rows_across_clock_change(self):
        """Lead time of row i = i + 1 (fresh) or run age + i + 1 (newest run),
        also when the window spans a clock change (in UTC: a 2-h step in
        autumn, a repeated hour in spring). UTC only selects the run: issue
        time = UTC of the first hour - 1 h."""
        for _, tz, first, change in self.DST_WINDOWS:
            for n in (6, 24, 48, 168):
                utc = to_utc(pd.date_range(first, periods=n, freq="h"), tz)
                step = np.diff(utc) / pd.Timedelta(hours=1)
                assert (step == (2 if change == "autumn" else 0)).sum() == 1
                assert (step == 1).sum() == n - 2
                issue, _, leads = fresh_start_and_leads(utc)
                assert issue == utc[0] - pd.Timedelta(hours=1)
                assert list(leads) == list(range(1, n + 1)), (tz, first, n)
                init, leads = run_init_and_leads(utc)
                age = int((issue - init) / pd.Timedelta(hours=1))
                assert init.hour in (0, 12) and 6 <= age <= 17
                assert list(leads) == list(range(age + 1, age + n + 1)), (tz, first, n)

    def test_degrade_across_clock_change(self):
        """End to end (h = 24, fresh and newest run): the replayed temperature
        errors are those of lead times 1..24, or run age + 1..24, also when
        the window spans a clock change."""
        for city, tz, first, _ in self.DST_WINDOWS:
            for fresh in (True, False):
                proc = _processor(city, fresh)
                cfg = proc.config
                df = _synthetic_city_data(cfg, pd.Timestamp(first) - pd.Timedelta(hours=720), 744)
                train, test = df.iloc[:720], df.iloc[720:].reset_index(drop=True)
                proc.prepare_weather_data(train, "degraded", horizon=24, fold_idx=0, split="train")
                X = proc.prepare_weather_data(test, "degraded", horizon=24, fold_idx=0, split="test")
                info = proc.last_degradation_info
                start = pd.Timestamp(info["forecast_start_utc"])
                issue = to_utc(test[cfg.date_col].iloc[:1], tz)[0] - pd.Timedelta(hours=1)
                age = 0 if fresh else int((issue - start) / pd.Timedelta(hours=1))
                leads = age + np.arange(1, 25)
                assert (info["lead_first"], info["lead_last"]) == (leads[0], leads[-1])
                model = load_error_model(cfg.nwp_calibration_file)
                k = np.flatnonzero(model.run_init == pd.Timestamp(info["replayed_run_utc"]))[0]
                cand, _ = model.candidate_runs(info["start_hour_utc"], start.dayofyear, leads,
                                               cfg.nwp_season_window_days)
                expected = model.tqw_errors[k, leads, 0] - model.tqw_errors[cand][:, leads, 0].mean(axis=0)
                tcol = [c for c, t in cfg.weather_degradation_mapping.items() if t == "temperature"][0]
                np.testing.assert_allclose(X[tcol] - test[tcol], expected, atol=1e-9)

    def test_replays_real_errors_of_one_run(self):
        """Temperature, humidity and wind get the actual errors of one ECMWF run
        with the matching start hour and season, minus the average error of
        all such runs (default), or unchanged (nwp_remove_bias=False). The run
        is reported in last_degradation_info."""
        for city in CITY_MODULES:
            for fresh, remove_bias in [(True, True), (False, False), (True, False)]:
                proc = _processor(city, fresh, remove_bias)
                cfg = proc.config
                df = _synthetic_city_data(cfg, "2016-07-10 05:00", 720 + 48)
                train, test = df.iloc[:720], df.iloc[720:].reset_index(drop=True)
                proc.prepare_weather_data(train, "degraded", horizon=48, fold_idx=1, split="train")
                X = proc.prepare_weather_data(test, "degraded", horizon=48, fold_idx=1, split="test")
                info = proc.last_degradation_info
                assert info["fresh_forecast"] == fresh and info["remove_bias"] == remove_bias
                model = load_error_model(cfg.nwp_calibration_file)
                k = np.flatnonzero(model.run_init == pd.Timestamp(info["replayed_run_utc"]))[0]
                times = to_utc(test[cfg.date_col], cfg.timezone)
                if fresh:
                    start, hour, leads = fresh_start_and_leads(times)
                    assert list(leads) == list(range(1, 49))
                else:
                    start, leads = run_init_and_leads(times)
                    hour = start.hour
                    assert 7 <= leads[0] <= 18
                assert str(start) == info["forecast_start_utc"] and hour == info["start_hour_utc"]
                assert model.run_init[k].hour == hour
                d = abs(model.run_init[k].dayofyear - start.dayofyear)
                assert min(d, 366 - d) <= info["season_window_days"]
                expected = model.tqw_errors[k, leads, 0]
                if remove_bias:
                    cand, _ = model.candidate_runs(hour, start.dayofyear, leads, cfg.nwp_season_window_days)
                    assert len(cand) == info["n_candidate_runs"]
                    expected = expected - model.tqw_errors[cand][:, leads, 0].mean(axis=0)
                tcol = [c for c, t in cfg.weather_degradation_mapping.items() if t == "temperature"][0]
                np.testing.assert_allclose(X[tcol] - test[tcol], expected, atol=1e-9)

    def test_needs_timestamps(self):
        proc = _processor("london")
        df = _synthetic_city_data(proc.config, "2016-01-01", 744)
        proc.prepare_weather_data(df.iloc[:720], "degraded", horizon=24, fold_idx=0, split="train")
        with pytest.raises(ValueError):
            proc.degrade_dataframe(df.iloc[720:][list(proc.config.weather_degradation_mapping)], 24, 0)

    def test_noise_scales_share_random_numbers(self):
        """Same run and same random numbers in every degraded scenario:
        temperature errors proportional to the scale, identical rain events
        and identical visibility-below-cap decisions."""
        proc = _processor("seoul")
        cfg = proc.config
        cfg.degradation_scales = dict(SENSITIVITY_SCALES)
        df = _synthetic_city_data(cfg, "2018-03-01", 720 + 168, rain_every=7)
        df.loc[df.index % 3 == 0, "Visibility"] = 20.0            # at the Seoul cap
        train, test = df.iloc[:720], df.iloc[720:].reset_index(drop=True)
        out = {}
        for scen in cfg.degradation_scales:
            proc.prepare_weather_data(train, scen, horizon=168, fold_idx=4, split="train")
            out[scen] = proc.prepare_weather_data(test, scen, horizon=168, fold_idx=4, split="test")
        e1 = out["degraded"]["Temperature"] - test["Temperature"]
        wet1 = out["degraded"]["precipitation_mm"] > 0
        below1 = out["degraded"]["Visibility"] < 20.0 - 1e-9
        for scen, scale in cfg.degradation_scales.items():
            np.testing.assert_allclose(out[scen]["Temperature"] - test["Temperature"], scale * e1, atol=1e-9)
            assert ((out[scen]["precipitation_mm"] > 0) == wet1).all()
            at = test["Visibility"] >= 20.0
            assert ((out[scen]["Visibility"] < 20.0 - 1e-9)[at] == below1[at]).all() or scale == 0

    def test_bounds(self):
        """Humidity 0..100, wind >= 0, solar 0 at night and <= training cap,
        visibility <= the city's cap (Seoul 20 km, Washington 16 km) or the
        training maximum (London; the hour's clean value if larger, with
        nwp_mean_preserving_caps)."""
        for city in CITY_MODULES:
            proc = _processor(city)
            cfg = proc.config
            m = cfg.weather_degradation_mapping
            col = {t: c for c, t in m.items() if t != "precipitation"}
            cfg.degradation_scales = dict(SENSITIVITY_SCALES)
            df = _synthetic_city_data(cfg, "2016-11-01", 720 + 168)
            if city == "seoul":
                df[col["visibility"]] = np.minimum(df[col["visibility"]], 20.0)
            if city == "washington":
                df[col["visibility"]] = np.minimum(df[col["visibility"]], 16.0)
            train, test = df.iloc[:720], df.iloc[720:].reset_index(drop=True)
            for fold in range(5):
                proc.prepare_weather_data(train, "degraded_x150", horizon=168, fold_idx=fold, split="train")
                X = proc.prepare_weather_data(test, "degraded_x150", horizon=168, fold_idx=fold, split="test")
                assert X[col["humidity"]].between(0, 100).all()
                assert (X[col["wind_speed"]] >= 0).all()
                night = test[col["solar_radiation"]] <= 0
                assert (X.loc[night, col["solar_radiation"]] == 0).all()
                assert X[col["solar_radiation"]].max() <= proc.degradation_params["solar_cap"] + 1e-9
                vmax = {"seoul": 20.0, "washington": 16.0}.get(
                    city, np.maximum(proc.degradation_params["visibility_max"], test[col["visibility"]]))
                assert (X[col["visibility"]] <= vmax + 1e-9).all()

    def test_reproduces_measured_error_statistics(self):
        """With intensity dependence disabled, over many test windows the
        simulated errors reproduce the overall (all intensities) rain calibration:
        precipitation miss rate and false-alarm ratio (of the time of year), visibility falling
        below the Seoul cap, and the temperature error: average ~0 with the
        lean removed (default), the measured Seoul lean (about -1 C or more)
        with nwp_remove_bias=False; spread as in the replayed runs."""
        for remove_bias in (True, False):
            proc = _processor("seoul", fresh=True, remove_bias=remove_bias)
            cfg = proc.config
            cfg.nwp_rain_intensity_dependent = False
            cfg.nwp_rain_frequency_unbiased = False      # measured false-alarm ratio
            model = load_error_model(cfg.nwp_calibration_file)
            horizon, n_folds = 24, 300
            t_err, leads_all, exp_var, exp_miss, exp_far = [], [], [], [], []
            H = M = F = 0
            vis_below, vis_at = 0, 0
            for fold in range(n_folds):
                start = pd.Timestamp("2018-01-01") + pd.Timedelta(hours=int(29 * fold))
                df = _synthetic_city_data(cfg, start, 720 + horizon, seed=fold, rain_every=6)
                df["Visibility"] = 20.0
                train, test = df.iloc[:720], df.iloc[720:].reset_index(drop=True)
                proc.prepare_weather_data(train, "degraded", horizon=horizon, fold_idx=fold, split="train")
                X = proc.prepare_weather_data(test, "degraded", horizon=horizon, fold_idx=fold, split="test")
                info = proc.last_degradation_info
                leads = np.arange(info["lead_first"], info["lead_last"] + 1)
                assert info["lead_first"] == 1 and len(leads) == horizon
                t_err.append((X["Temperature"] - test["Temperature"]).to_numpy())
                leads_all.append(leads)
                fs = pd.Timestamp(info["forecast_start_utc"])
                assert info["seasonal_rain"]
                miss_r, far_r, _, _ = model.rain_params(fs.dayofyear)
                exp_miss.append(miss_r[leads].mean()); exp_far.append(far_r[leads].mean())
                cand, _ = model.candidate_runs(info["start_hour_utc"], fs.dayofyear, leads, cfg.nwp_season_window_days)
                exp_var.append(model.tqw_errors[cand][:, leads, 0].var(axis=0).mean())
                ow = test["precipitation_mm"] > 0
                fw = X["precipitation_mm"] > 0
                H += int((ow & fw).sum()); M += int((ow & ~fw).sum()); F += int((~ow & fw).sum())
                vis_below += int((X["Visibility"] < 20.0 - 1e-9).sum()); vis_at += len(X)
            leads_all = np.concatenate(leads_all)
            assert M / (H + M) == pytest.approx(np.mean(exp_miss), abs=0.06)
            assert F / (H + F) == pytest.approx(np.mean(exp_far), abs=0.08)
            assert vis_below / vis_at == pytest.approx(model.vis_at_cap_p_below, abs=0.06)
            e = np.concatenate(t_err)
            if remove_bias:
                assert abs(e.mean()) < 0.25
                # spread around the run-pool average, as in the replayed runs
                assert e.std() == pytest.approx(np.sqrt(np.mean(exp_var)), rel=0.2)
            else:
                assert e.mean() < -0.5

    def test_snow_depth_persistence_all_cities(self):
        """Every city has one total-precipitation column (mm)
        and one snow-depth column (cm), both covariates. Snow depth gets the
        value of the last training hour in every test hour; it is not
        precipitation (not in the wet-hour share, the rain cap or the event
        draw); precipitation is never moved between columns, also below 2 °C."""
        for city in CITY_MODULES:                                     # same names in every city
            pcol, scol = "precipitation_mm", "snow_depth_cm"
            cfg_full = _city_config(city)
            assert pcol in cfg_full.weather_covariates and scol in cfg_full.weather_covariates
            assert not hasattr(cfg_full, "rain_col") and not hasattr(cfg_full, "snow_col")
            proc = _processor(city)
            cfg = proc.config
            assert _precip_col(cfg) == pcol
            assert [c for c, t in cfg.weather_degradation_mapping.items() if t == "snow_depth"] == [scol]
            tcol = [c for c, t in cfg.weather_degradation_mapping.items() if t == "temperature"][0]
            n_hit = 0
            for fold in range(10):
                df = _synthetic_city_data(cfg, pd.Timestamp("2016-01-05") + pd.Timedelta(hours=53 * fold),
                                          720 + 48, seed=fold, rain_every=5)
                df[tcol] = -5.0                                       # cold: the old code moved rain to snow
                df[scol] = np.where(df.index < 720, 4.0 + fold, 0.0)  # snow on the ground until the issue time
                train, test = df.iloc[:720], df.iloc[720:].reset_index(drop=True)
                proc.prepare_weather_data(train, "degraded", horizon=48, fold_idx=fold, split="train")
                assert proc.degradation_params["wet_fraction"] == pytest.approx(0.2)
                assert set(proc.degradation_params["precip_max"]) == {pcol}
                X = proc.prepare_weather_data(test, "degraded", horizon=48, fold_idx=fold, split="test")
                assert (X[scol] == 4.0 + fold).all()
                n_hit += int(((test[pcol] > 0) & (X[pcol] > 0)).sum())
            assert n_hit > 0                                          # cold precipitation stays in its column

    def test_capped_lognormal_mean_preserving(self):
        """E[min(x * exp(m + sigma * Z), c)] = x with m = capped_mean_log:
        Monte Carlo mean within 1 % of x. Special cases: c = inf gives the
        uncapped -sigma^2/2; c == x or sigma == 0 gives the forecast x."""
        z = np.random.default_rng(3).standard_normal(1_000_000)
        for q in (0.2, 0.5, 0.9, 0.99):                          # x / c
            for sigma in (0.5, 1.0, 1.5):
                x, c = 2.0 * q, 2.0
                y = capped_lognormal(x, c, sigma, z)
                assert y.max() <= c
                assert y.mean() == pytest.approx(x, rel=0.01), (q, sigma)
                assert np.minimum(x * np.exp(capped_mean_log(x, c, sigma) + sigma * z), c).mean() \
                    == pytest.approx(x, rel=0.01)
        assert capped_mean_log(3.0, np.inf, 0.8) == -0.5 * 0.8 ** 2
        assert (capped_lognormal(3.0, 3.0, 0.8, z[:5]) == 3.0).all()
        assert (capped_lognormal(3.0, 7.0, 0.0, z[:5]) == 3.0).all()
        # vectorised: one m per element, the same as element by element
        xs, cs, sds = np.array([0.5, 1.0, 4.0]), np.array([1.0, 1.1, 20.0]), np.array([0.3, 1.2, 0.9])
        np.testing.assert_allclose(capped_mean_log(xs, cs, sds),
                                   [capped_mean_log(a, b, s) for a, b, s in zip(xs, cs, sds)])

    def test_mean_preserving_caps_switch(self):
        """nwp_mean_preserving_caps changes only the capped or bounded
        values: visibility below the cap, rain-hit amounts, humidity, wind and
        solar radiation inside their bounds. Hours at the visibility cap, at
        humidity 0 / 100 and calm wind, night hours, rain misses, false alarms
        and their amounts, temperature and snow depth stay bit-identical.
        Degraded values stay within the caps (London visibility: the training
        maximum or the hour's value). No effect with nwp_remove_bias=False."""
        changing = ("visibility", "precipitation", "humidity", "wind_speed", "solar_radiation")
        for city, cap in (("seoul", 20.0), ("washington", 16.0), ("london", None)):
            for remove_bias in (True, False):
                out = {}
                for caps_on in (False, True):
                    proc = _processor(city, remove_bias=remove_bias)
                    cfg = proc.config
                    cfg.nwp_mean_preserving_caps = caps_on
                    m = cfg.weather_degradation_mapping
                    col = {t: c for c, t in m.items()}
                    vcol, pcol = col["visibility"], _precip_col(cfg)
                    df = _synthetic_city_data(cfg, "2018-04-01", 720 + 168, rain_every=4)
                    # 0.2..3.0 mm in train and test (training maximum 3.0)
                    df[pcol] = np.where(df.index % 4 == 0, 0.2 + 0.4 * ((df.index // 4) % 8), 0.0)
                    if cap is not None:
                        df[vcol] = np.minimum(df[vcol], cap)
                        df.loc[df.index % 3 == 0, vcol] = cap               # hours at the cap
                    df.loc[df.index % 5 == 0, col["humidity"]] = 100.0      # saturated
                    df.loc[df.index % 5 == 1, col["humidity"]] = 97.0       # near saturation
                    df.loc[df.index % 7 == 0, col["wind_speed"]] = 0.0      # calm
                    sol = col["solar_radiation"]                            # varied daylight values
                    df[sol] = np.where(df[sol] > 0, 50.0 + 550.0 * ((df.index * 7) % 11) / 10, 0.0)
                    train, test = df.iloc[:720], df.iloc[720:].reset_index(drop=True)
                    proc.prepare_weather_data(train, "degraded", horizon=168, fold_idx=2, split="train")
                    out[caps_on] = proc.prepare_weather_data(test, "degraded", horizon=168,
                                                            fold_idx=2, split="test")
                    assert proc.last_degradation_info["mean_preserving_caps"] == (caps_on and remove_bias)
                off, on = out[False], out[True]
                for c in off.columns:
                    if m.get(c) not in changing or not remove_bias:
                        assert off[c].to_numpy().tobytes() == on[c].to_numpy().tobytes(), (city, c)
                # unchanged at the bounds, changed inside them
                for t, at in (("humidity", test[col["humidity"]] >= 100.0),
                              ("wind_speed", test[col["wind_speed"]] <= 0.0),
                              ("solar_radiation", test[sol] <= 0.0)):
                    c = col[t]
                    assert at.any() and (on[c][at] == off[c][at]).all(), (city, t)
                    assert (on[c][~at] != off[c][~at]).any() or not remove_bias, (city, t)
                assert on[col["humidity"]].between(0, 100).all() and (on[col["wind_speed"]] >= 0).all()
                assert on[sol].max() <= proc.degradation_params["solar_cap"] + 1e-9
                x = test[vcol].to_numpy()
                below = np.ones(len(x), bool) if cap is None else x < cap - 1e-6
                assert cap is None or (on[vcol][~below] == off[vcol][~below]).all()
                assert (on[vcol][below] != off[vcol][below]).any() or not remove_bias
                vmax = cap if cap is not None else np.maximum(proc.degradation_params["visibility_max"], x)
                assert (on[vcol] <= vmax + 1e-9).all()
                wet = test[pcol].to_numpy() > 0
                assert ((on[pcol] > 0) == (off[pcol] > 0)).all()              # same misses, false alarms
                assert (on[pcol][~wet] == off[pcol][~wet]).all()              # false-alarm amounts
                hit = wet & (off[pcol] > 0).to_numpy()
                assert hit.sum() > 5 and ((on[pcol][hit] != off[pcol][hit]).any() or not remove_bias)
                rain_cap = np.maximum(proc.degradation_params["precip_max"][pcol],
                                      (RAIN_CAP_FACTOR if remove_bias else 1.0) * test[pcol])
                assert (on[pcol] <= rain_cap + 1e-9).all()

    def test_clipped_mean_shift(self):
        """Humidity and wind (replayed errors): with the shift, the clipped
        forecast keeps x exactly on average over the candidate runs' errors.
        Hours at a bound and hours without errors get no shift."""
        rng = np.random.default_rng(5)
        e = rng.standard_normal((80, 9)) * 9.0
        e -= e.mean(axis=0)                                       # bias removed
        x = np.array([0.0, 2.0, 30.0, 60.0, 88.0, 95.0, 99.0, 99.9, 100.0])
        d = clipped_mean_shift(x, e, 0.0, 100.0)
        inside = (x > 0) & (x < 100)
        np.testing.assert_allclose(np.clip(x + d + e, 0, 100).mean(axis=0)[inside], x[inside], atol=1e-9)
        assert d[0] == d[-1] == 0.0 and d[3] == pytest.approx(0.0, abs=1e-9)   # bounds; far from them
        assert d[1] < 0 < d[5] < d[6] < d[7]                     # pushed away from the near bound
        w = np.array([0.0, 0.2, 1.0, 5.0])
        ew = rng.standard_normal((80, 4)) * 1.5
        ew -= ew.mean(axis=0)
        dw = clipped_mean_shift(w, ew, 0.0)
        np.testing.assert_allclose(np.maximum(w + dw + ew, 0).mean(axis=0)[1:], w[1:], atol=1e-9)
        assert dw[0] == 0.0 and (clipped_mean_shift(w, np.zeros((5, 4)), 0.0) == 0).all()

    def test_clipped_normal_shift(self):
        """Solar radiation: E[clip(x (1 + b + sd Z), 0, cap)] = x with the
        shift b (Monte Carlo within 0.5 %); no shift at night, at or above the
        cap, or without error."""
        z = np.random.default_rng(6).standard_normal(1_000_000)
        cap = 900.0
        for x in (50.0, 300.0, 700.0, 850.0, 890.0):
            for sd in (0.1, 0.3, 0.8):
                b = clipped_normal_shift(x, sd, cap)
                assert np.clip(x * (1 + b + sd * z), 0, cap).mean() == pytest.approx(x, rel=0.005), (x, sd)
        assert (clipped_normal_shift([0.0, 900.0, 950.0, 300.0], [0.3, 0.3, 0.3, 0.0], cap) == 0).all()

    def test_rain_amount_unbiased(self):
        """nwp_rain_amount_unbiased: a false alarm's mean amount (after the
        cap) is the expected amount of a missed hour from the training fold,
        q m_l a_l + (1-q) m_s a_s over q m_l + (1-q) m_s; the log SD stays the
        measured one. Only false-alarm amounts change."""
        model = load_error_model(_city_config("seoul").nwp_calibration_file)
        miss = model.rain_miss_rates(196, seasonal=True, intensity_dependent=True)
        L, n = 24, 100_000
        q, a_l, a_s, cap = 0.6, 0.4, 3.0, 8.0
        common = dict(precip=pd.DataFrame({"precipitation_mm": np.zeros(n)}), leads=np.full(n, L),
                      wet_fraction=0.1, u_miss=np.ones(n), u_fa=np.zeros(n), z_hit=np.zeros(n),
                      z_fa_amount=np.random.default_rng(8).standard_normal(n), s=1.0,
                      fa_col="precipitation_mm", remove_bias=True, params=model.rain_params(196),
                      frequency_unbiased=True, caps={"precipitation_mm": cap}, intensity_miss=miss,
                      light_fraction=q, class_means=(a_l, a_s))
        got = model._precipitation(**common, amount_unbiased=True)["precipitation_mm"]
        w_l, w_s = q * miss[0, L], (1 - q) * miss[1, L]
        assert (got > 0).all() and got.max() <= cap
        assert got.mean() == pytest.approx((w_l * a_l + w_s * a_s) / (w_l + w_s), rel=0.01)
        assert np.log(got[got < cap]).std() == pytest.approx(model.fa_sd_log, rel=0.1)
        old = model._precipitation(**common, amount_unbiased=False)["precipitation_mm"]
        assert old.mean() == pytest.approx(np.exp(model.fa_mean_log + model.fa_sd_log ** 2 / 2), rel=0.05)
        # needs the frequency balance: off without it
        common["frequency_unbiased"] = False
        assert model._precipitation(**common, amount_unbiased=True).equals(
            model._precipitation(**common, amount_unbiased=False))
        # through the processor: only false-alarm amounts change
        out = {}
        for on in (False, True):
            proc = _processor("seoul")
            proc.config.nwp_rain_amount_unbiased = on
            df = _synthetic_city_data(proc.config, "2018-07-01", 720 + 168)
            amounts = np.array([0.3, 0.6, 2.0, 4.0])[(df.index // 6) % 4]
            df["precipitation_mm"] = np.where(df.index % 6 == 0, amounts, 0.0)
            train, test = df.iloc[:720], df.iloc[720:].reset_index(drop=True)
            proc.prepare_weather_data(train, "degraded", horizon=168, fold_idx=3, split="train")
            assert proc.degradation_params["precip_light_mean"] == pytest.approx(0.45)
            assert proc.degradation_params["precip_strong_mean"] == pytest.approx(3.0)
            out[on] = proc.prepare_weather_data(test, "degraded", horizon=168, fold_idx=3, split="test")
            assert proc.last_degradation_info["rain_amount_unbiased"] == on
        pcol = "precipitation_mm"
        dry = (test[pcol] == 0).to_numpy()
        for c in out[False].columns:
            if c != pcol:
                assert out[False][c].equals(out[True][c]), c
        assert out[False][pcol][~dry].equals(out[True][pcol][~dry])
        fa = dry & (out[False][pcol] > 0).to_numpy()
        assert ((out[True][pcol] > 0).to_numpy() == (out[False][pcol] > 0).to_numpy()).all()
        assert fa.sum() > 3 and (out[True][pcol][fa] != out[False][pcol][fa]).mean() > 0.8

    def test_ar1_persistence(self):
        z = ar1(200000, 0.8, np.random.default_rng(1))
        assert np.corrcoef(z[:-1], z[1:])[0, 1] == pytest.approx(0.8, abs=0.01)
        assert z.std() == pytest.approx(1.0, abs=0.01)


if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, "-v"])


@pytest.mark.parametrize("city", ["seoul_2024_2025", "london_2024_2025", "washington_2024_2025"])
def test_paper_calibrations_degrade_2025(city):
    """The calibrations of the paper (2024-2025 cities) load and degrade a 2025 week: errors are added,
    humidity stays in 0..100, wind >= 0, no missing values."""
    import cities
    config = cities.get_config(city)
    config.weather_covariates = list(config.weather_degradation_mapping) + [
        c for c in [config.holiday_col, config.season_col] if c]
    proc = WeatherProcessor(config)
    col = {t: c for c, t in config.weather_degradation_mapping.items() if t != "precipitation"}
    df = _synthetic_city_data(config, "2025-05-01", 720 + 168)
    train, test = df.iloc[:720], df.iloc[720:].reset_index(drop=True)
    proc.prepare_weather_data(train, "degraded", horizon=168, fold_idx=0, split="train")
    X = proc.prepare_weather_data(test, "degraded", horizon=168, fold_idx=0, split="test")
    degraded = list(config.weather_degradation_mapping)
    assert not X[degraded].isna().any().any()
    assert (X[col["temperature"]] != test[col["temperature"]]).mean() > 0.9
    assert X[col["humidity"]].between(0, 100).all()
    assert (X[col["wind_speed"]] >= 0).all()
