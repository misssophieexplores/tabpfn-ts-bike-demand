"""Settings of the unit tests: short synthetic series (one year), so 30 days of history, 35 weekly folds and 90
tuning days instead of the settings of the paper. test_paper_defaults.py checks the defaults."""
import os

os.environ.update(TRAIN_HOURS="0", N_FOLDS="35", TUNE_FOLDS="90", SCALE_ON_HISTORY="0", DIRECT_ORIGIN_STRIDE="1",
                  TRAIN_LOSS="default", RESULTS_VERSION="run")
