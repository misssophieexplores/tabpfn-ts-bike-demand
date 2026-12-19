# Command-line scripts named test_*.py, not pytest tests (run them directly,
# see their docstrings): test_max_degradation.py parses its arguments on
# import, test_weather_single_model.py's test function takes a config.
collect_ignore = ["test_max_degradation.py", "test_weather_single_model.py"]

import pytest

# Tests written for the 2011-2018 data: the public repository has neither those data files nor the Seoul
# calibration of that period, so these tests are skipped there instead of failing.
_OLD_FILES = ("SeoulBikeData.csv", "LondonBikeData.csv", "WashingtonBikeData.csv", "calibration/seoul.npz")


def _skip_if_old_file_missing(e):
    if any(n in str(e) for n in _OLD_FILES):
        pytest.skip("needs the 2011-2018 data or calibration, not in this repository")


@pytest.hookimpl(wrapper=True)
def pytest_runtest_setup(item):
    try:
        return (yield)
    except FileNotFoundError as e:
        _skip_if_old_file_missing(e)
        raise


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    try:
        return (yield)
    except FileNotFoundError as e:
        _skip_if_old_file_missing(e)
        raise
