"""
Time series cross-validation with dynamic fold calculation (rolling window).
"""
import pandas as pd
import numpy as np
from typing import List, Optional, Tuple
from config import ForecastConfig
from evaluation.metrics import MetricsCalculator


class TimeSeriesCV:
    """
    Time series cross-validation with rolling window.
    
    Automatically calculates first fold date and actual number of folds
    based on available data and minimum training requirements.
    Each fold uses a fixed-size training window that advances with the fold.
    Tracks which folds contain imputed data.
    """
    
    def __init__(self, config: ForecastConfig):
        """
        Initialize CV splitter.
        
        Parameters:
        -----------
        config : ForecastConfig
            Configuration object with CV parameters
        """
        self.config = config
        self._first_fold_date = None
        self._actual_n_folds = None
        self._imputed_fold_info = []
        self._incomplete_folds = []

    def get_cutoff_date(self, df: pd.DataFrame) -> pd.Timestamp:
        """
        Return the first fold cutoff date (start of held-out test period).

        This is the single source of truth for the cutoff calculation.
        split() calls this method internally to guarantee consistency.

        The cutoff timestamp itself is NOT part of the test period: split()
        builds test windows as (test_start, test_end] with test_start = cutoff
        for fold 0, so the cutoff is the last training hour of fold 0 and the
        held-out test period is (cutoff, data_end]. Tuning data is therefore
        selected with `<= cutoff`.

        Parameters:
        -----------
        df : pd.DataFrame
            Full dataset with datetime index or column

        Returns:
        --------
        pd.Timestamp
            Cutoff date separating tuning/training data from held-out test period
        """
        df = df.copy()
        df[self.config.date_col] = pd.to_datetime(df[self.config.date_col])
        data_end = df[self.config.date_col].max()
        n_eval_hours = self.get_eval_hours()
        return data_end - pd.Timedelta(hours=n_eval_hours)

    def get_eval_hours(self) -> int:
        """Length of the evaluation period in hours: n_folds * max(horizons)."""
        return self.config.n_folds * max(self.config.horizons)

    def expected_n_folds(self, horizon: int) -> int:
        """
        Number of evaluation folds for this horizon with partial_last_fold=True:
        ceil(eval_hours / horizon). If eval_hours is not a multiple of horizon,
        the last fold is partial (eval_hours % horizon test hours).
        """
        return int(np.ceil(self.get_eval_hours() / horizon))

    def tune_fold_indices(self, splits: List[Tuple[pd.DataFrame, pd.DataFrame]]) -> List[int]:
        """
        Tuning folds, used by every tuning script: indices into `splits`
        (from split(tune_df, tune_horizon)) of the last config.tune_folds folds
        (all folds if None), without folds whose test window is fully imputed
        (nothing to score).
        """
        n = len(splits)
        start = 0 if self.config.tune_folds is None else n - min(self.config.tune_folds, n)
        return [
            i for i in range(start, n)
            if MetricsCalculator.observed_mask(splits[i][1], self.config.functioning_day_col).any()
        ]

    def tune_fold_indices_for_horizon(self, splits: List[Tuple[pd.DataFrame, pd.DataFrame]],
                                      horizon: int, cutoff: pd.Timestamp) -> List[int]:
        """
        Tuning folds for tuning at a given horizon (revision, --horizon of the XGBoost tuning
        scripts). `splits` = split(tune_df, horizon), cutoff = get_cutoff_date(full data) (the last
        tuning hour). The tuning PERIOD is the same for every horizon: the last config.tune_folds x 24
        hours up to the cutoff (90 days), the period of the 24-h tuning.
        Kept: the folds whose whole test window lies in that period and that have an observed hour.
          - 24 h: the last 90 daily folds, identical to tune_fold_indices (checked in the tests)
          - 48 h / 168 h: every window in the period (44 / 12 windows; non-overlapping, as in the evaluation)
          - 6 h (shorter than a day): one window per day, its start hour rotating over the day
            (00, 06, 12, 18, 00, ...), so the number of fits equals the 24-h tuning and every start
            hour of the evaluation is tuned on
        """
        if not splits:
            return []
        period_h = int(self.config.tune_folds) * 24
        period_start = pd.Timestamp(cutoff) - pd.Timedelta(hours=period_h)   # exclusive
        per_day = max(1, 24 // horizon) if horizon < 24 else 1
        keep = []
        for i, (_, test_df) in enumerate(splits):
            dates = pd.to_datetime(test_df[self.config.date_col])
            if len(test_df) != horizon or dates.min() <= period_start:
                continue
            if not MetricsCalculator.observed_mask(test_df, self.config.functioning_day_col).any():
                continue
            if per_day > 1:
                first = dates.min() - pd.Timedelta(hours=1)               # origin of the window
                day = int((first - period_start) // pd.Timedelta(hours=24))
                slot = int(((first - period_start) % pd.Timedelta(hours=24)) // pd.Timedelta(hours=horizon))
                if slot != day % per_day:
                    continue
            keep.append(i)
        return keep

    @staticmethod
    def spread_fold_indices(fold_indices: List[int], n: int) -> List[int]:
        """
        n folds spread evenly over fold_indices (first and last included), for
        searches that cannot afford all tune folds (NeuralProphet, ARIMA/SARIMAX
        order search). Same n -> same folds in every script.
        """
        if not fold_indices or n < 1:
            return []
        n = min(n, len(fold_indices))
        pos = np.unique(np.round(np.linspace(0, len(fold_indices) - 1, n)).astype(int))
        return [fold_indices[p] for p in pos]

    def get_tuning_period(self, tune_df: pd.DataFrame) -> dict:
        """
        First and last timestamp of the tuning data (ISO strings, for the
        tuning JSON). The last timestamp equals get_cutoff_date() of the full data.
        """
        dates = pd.to_datetime(tune_df[self.config.date_col])
        return {
            "first_timestamp": dates.min().isoformat(),
            "last_timestamp": dates.max().isoformat(),
        }

    def split(
        self,
        df: pd.DataFrame,
        horizon: int,
        partial_last_fold: bool = False,
        period_start: Optional[pd.Timestamp] = None,
    ) -> List[Tuple[pd.DataFrame, pd.DataFrame]]:
        """
        Generate train/test splits for time series cross-validation.
        
        Dynamically calculates the first fold date and number of folds
        based on available data. Tracks which folds contain imputed data.
        Uses all available data from the first fold date onward.
        
        Parameters:
        -----------
        df : pd.DataFrame
            Full dataset with datetime index or column
        horizon : int
            Forecast horizon (number of hours)
        partial_last_fold : bool, default=False
            If the period from the first fold date to the end of the data is
            not a multiple of horizon, keep the last fold with a shorter test
            window (only the remaining hours, from the regular fold origin)
            instead of dropping it. Used for evaluation (run_experiments.py),
            so every horizon covers the full evaluation period. Tuning scripts
            use the default (full-horizon folds only).
        period_start : pd.Timestamp, optional
            Expanding window with config.expanding_start = "period" only: the origin of the first
            forecast of the period (tuning period: the cutoff minus its length; default: the first
            fold date = the start of the evaluation period). The window then starts
            n_train_samples hours before it; folds before the period get their rolling window.
            
        Returns:
        --------
        List[Tuple[pd.DataFrame, pd.DataFrame]]
            List of (train_df, test_df) tuples, one per fold
        """
        # Validate input
        if self.config.date_col not in df.columns:
            raise ValueError(f"Column '{self.config.date_col}' not found in dataframe")
        
        df = df.copy()
        df[self.config.date_col] = pd.to_datetime(df[self.config.date_col])
        df = df.sort_values(self.config.date_col).reset_index(drop=True)
        
        data_start = df[self.config.date_col].min()
        data_end = df[self.config.date_col].max()

        # Use get_cutoff_date as single source of truth for first fold date
        first_fold_date = self.get_cutoff_date(df)
        
        # Calculate available testing hours
        total_hours = len(df)
        available_for_testing = total_hours - self.config.n_train_samples
        
        # Calculate maximum possible folds for this horizon
        longest_horizon = max(self.config.horizons)
        max_possible_folds = int(np.floor(available_for_testing / longest_horizon))
        
        # Store for reporting
        self._first_fold_date = first_fold_date
        self._actual_n_folds = None  # set after loop
        self._imputed_fold_info = []
        self._incomplete_folds = []  # (train_start, test_end) of folds dropped because of gaps
        
        if self.config.verbose:
            print(f"CV Info for horizon={horizon}h:")
            print(f"  Data: {data_start} to {data_end} ({total_hours} hours)")
            print(f"  First fold date: {first_fold_date}")
            print(f"  Available for testing: {available_for_testing} hours")
            print(f"  Max possible folds: {max_possible_folds}")
            print(f"  Requested folds: {self.config.n_folds}")
            print(f"  Using all available data from first fold date onward")
  
        # Generate splits — run until data is exhausted
        splits = []
        fold = 0

        while True:
            # Calculate fold boundaries
            test_start = first_fold_date + pd.Timedelta(hours=fold * horizon)
            test_end = test_start + pd.Timedelta(hours=horizon)
            
            # Break if we've run out of data. With partial_last_fold, a last
            # fold that extends past data_end is truncated to data_end.
            if test_start >= data_end:
                break
            if test_end > data_end:
                if not partial_last_fold:
                    break
                test_end = data_end
            n_test_hours = int((test_end - test_start) / pd.Timedelta(hours=1))
            
            # Create train/test split. Rolling: fixed-size window ending at
            # test_start. Expanding: everything from the start of the data.
            train_end = test_start
            if getattr(self.config, "train_window", "rolling") == "expanding":
                if getattr(self.config, "expanding_start", "data") == "period":
                    p0 = pd.Timestamp(period_start) if period_start is not None else first_fold_date
                    train_start = min(p0, train_end) - pd.Timedelta(hours=self.config.n_train_samples)
                else:
                    train_start = data_start - pd.Timedelta(hours=1)
            else:
                train_start = train_end - pd.Timedelta(hours=getattr(self.config, "history_hours",
                                                                     self.config.n_train_samples))
            train_mask = (df[self.config.date_col] > train_start) & (df[self.config.date_col] <= train_end)
            test_mask = (df[self.config.date_col] > test_start) & (df[self.config.date_col] <= test_end)
            
            train_df = df[train_mask].copy()
            test_df = df[test_mask].copy()

            # Verify training size and valid test size (horizon hours, or the
            # remaining hours for a partial last fold)
            need = (self.config.n_train_samples if getattr(self.config, "train_window", "rolling") == "expanding"
                    else getattr(self.config, "history_hours", self.config.n_train_samples))
            if len(train_df) >= need and len(test_df) == n_test_hours:
                # Imputation info, one entry per KEPT fold ('fold' = index in splits)
                train_imputed = 0
                test_imputed = 0
                fday = self.config.functioning_day_col
                if fday and fday in train_df.columns:
                    train_imputed = int((train_df[fday] == 'No').sum())
                    test_imputed = int((test_df[fday] == 'No').sum())
                self._imputed_fold_info.append({
                    'fold': len(splits),
                    'train_imputed': train_imputed,
                    'test_imputed': test_imputed,
                    'train_total': len(train_df),
                    'test_total': len(test_df)
                })
                splits.append((train_df, test_df))
            elif (train_end - pd.Timedelta(hours=need - 1)) >= data_start:
                # The windows lie fully inside the data, so rows are missing
                # (gap in the hourly timestamps). Dropping the fold silently
                # would change the fold set; always report it.
                self._incomplete_folds.append((train_start, test_end))
                print(f"WARNING: fold with test window ({test_start}, {test_end}] dropped: "
                      f"{len(train_df)}/{need} training rows, "
                      f"{len(test_df)}/{n_test_hours} test rows (missing hourly timestamps)")

            fold += 1

        self._actual_n_folds = len(splits)

        if self.config.verbose:
            print(f"  Actual folds generated: {self._actual_n_folds}")

        # Report imputation summary
        imputed_folds = [info for info in self._imputed_fold_info if info['test_imputed'] > 0]
        if imputed_folds and self.config.verbose:
            print(f"\n  Imputation info:")
            print(f"    Folds with imputed test data: {len(imputed_folds)}/{len(splits)}")
            for info in imputed_folds:
                print(f"      Fold {info['fold']}: {info['test_imputed']}/{info['test_total']} test observations imputed")
                
        return splits
    
    def get_split_info(self, splits: List[Tuple[pd.DataFrame, pd.DataFrame]]) -> pd.DataFrame:
        """
        Get summary information about the splits including imputation info.
        
        Parameters:
        -----------
        splits : List[Tuple[pd.DataFrame, pd.DataFrame]]
            List of (train_df, test_df) tuples
            
        Returns:
        --------
        pd.DataFrame
            Summary with train/test sizes, date ranges, and imputation info
        """
        info = []
        for i, (train_df, test_df) in enumerate(splits):
            fold_info = {
                'fold': i,
                'train_size': len(train_df),
                'test_size': len(test_df),
                'train_start': train_df[self.config.date_col].min(),
                'train_end': train_df[self.config.date_col].max(),
                'test_start': test_df[self.config.date_col].min(),
                'test_end': test_df[self.config.date_col].max()
            }
            
            # Add imputation info if available
            if i < len(self._imputed_fold_info):
                fold_info['train_imputed'] = self._imputed_fold_info[i]['train_imputed']
                fold_info['test_imputed'] = self._imputed_fold_info[i]['test_imputed']
            
            info.append(fold_info)
            
        return pd.DataFrame(info)
    
    def get_imputation_summary(self) -> pd.DataFrame:
        """
        Get summary of imputed data across all folds.
        
        Returns:
        --------
        pd.DataFrame
            Summary of imputation by fold
        """
        if not self._imputed_fold_info:
            return pd.DataFrame()
        
        return pd.DataFrame(self._imputed_fold_info)


def tuning_folds(cv: "TimeSeriesCV", tune_df: pd.DataFrame, config, horizon: Optional[int],
                 cutoff_date) -> Tuple[list, List[int]]:
    """(splits, tuning fold indices) of every XGBoost tuning script.
    horizon None: the 24-h tuning of papers 1 and 2 (last config.tune_folds daily folds).
    horizon H (revision, --horizon): windows of H hours in the same 90-day tuning period
    (TimeSeriesCV.tune_fold_indices_for_horizon); sets config.tune_horizon = H."""
    # expanding window from the start of the tuning period (config.expanding_start = "period")
    p0 = pd.Timestamp(cutoff_date) - pd.Timedelta(hours=int(config.tune_folds) * 24)
    if horizon is None:
        splits = cv.split(tune_df, config.tune_horizon, period_start=p0)
        return splits, (cv.tune_fold_indices(splits) if splits else [])
    config.tune_horizon = int(horizon)
    splits = cv.split(tune_df, int(horizon), period_start=p0)
    return splits, cv.tune_fold_indices_for_horizon(splits, int(horizon), cutoff_date)


def stat_tuning_folds(cv: "TimeSeriesCV", tune_df: pd.DataFrame, config, cutoff_date) -> Tuple[list, List[int]]:
    """(splits, tuning fold indices) of the ARIMA, SARIMAX, Prophet and NeuralProphet tuning at
    config.tune_horizon: 24 h = the main tuning (last config.tune_folds daily folds, unchanged); any other
    horizon = the windows of the XGBoost tuning at that horizon (tuning_folds), in the same period."""
    if int(config.tune_horizon) == 24:
        splits = cv.split(tune_df, 24)
        return splits, (cv.tune_fold_indices(splits) if splits else [])
    return tuning_folds(cv, tune_df, config, int(config.tune_horizon), cutoff_date)


def stat_horizon_tag(config) -> str:
    """'' for the main 24-h tuning, '_h<H>' for the tuning at another horizon (TUNE_HORIZON)."""
    return "" if int(config.tune_horizon) == 24 else f"_h{int(config.tune_horizon)}"


def params_file_tag(config, horizon: Optional[int]) -> str:
    """Window part of the tuning file names: '720' / 'expanding', plus '_h<H>' when tuned at a horizon."""
    return config.window_tag() + (f"_h{int(horizon)}" if horizon else "")
