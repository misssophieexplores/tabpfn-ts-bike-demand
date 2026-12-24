"""The defaults of the code are the settings of the paper: cities, models, periods, history, loss and tuning files,
as in run_paper_experiments.sh.

Run: pytest forecasting/testing/test_paper_defaults.py
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = (ROOT / "run_paper_experiments.sh").read_text(encoding="utf-8")
SETTINGS = ("PROTOCOL", "REPETITION", "MODEL_SEED", "WEATHER_SEED", "RESULTS_VERSION", "TRAIN_HOURS", "N_FOLDS",
            "TUNE_FOLDS", "SCALE_ON_HISTORY", "DIRECT_ORIGIN_STRIDE", "TRAIN_LOSS", "ONLY_SCENARIOS",
            "ONLY_HORIZONS", "STAT_PER_HORIZON", "TUNE_HORIZON")


def _python(code, **env):
    """Output (JSON) of code in a new process in the repository root, without any of the settings except env."""
    clean = {k: v for k, v in os.environ.items() if k not in SETTINGS}
    out = subprocess.run([sys.executable, "-c", "import sys, json; sys.path.insert(0, 'forecasting')\n" + code],
                         cwd=ROOT, env={**clean, **env}, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-2000:]
    return json.loads(out.stdout.strip().splitlines()[-1])


READ = """
from cities import CITY_NAMES, get_config
from models.direct_models import origin_stride
from models.training_loss import train_loss
def settings(c):
    return [c.history_hours, c.scale_hours, c.n_folds, c.tune_folds, origin_stride(), train_loss(), c.window_tag()]
"""


def test_default_settings_are_those_of_the_run_script():
    pytest.importorskip("xgboost")
    line = next(x for x in SCRIPT.splitlines() if "TRAIN_HOURS=" in x)
    env = dict(re.findall(r"([A-Z_]+)=(\w+)", line))
    assert env == dict(TRAIN_HOURS="2184", N_FOLDS="52", TUNE_FOLDS="91", SCALE_ON_HISTORY="1",
                       DIRECT_ORIGIN_STRIDE="6", TRAIN_LOSS="mae")
    code = READ + "print(json.dumps({c: settings(get_config(c)) for c in CITY_NAMES}))"
    default = _python(code)
    assert default == _python(code, RESULTS_VERSION="run_2184h_rep0", **env)
    assert set(map(tuple, default.values())) == {(2184, 2184, 52, 91, 6, "mae", "2184")}


def test_default_cities_and_data():
    names = _python("import cities; print(json.dumps(cities.CITY_NAMES))")
    assert names == re.search(r'^CITIES="([^"]+)"', SCRIPT, flags=re.M).group(1).split()
    files = _python("from cities import CITY_NAMES, get_config; "
                    "print(json.dumps([get_config(c).data_filename for c in CITY_NAMES]))")
    assert all((ROOT / "data" / f).is_file() for f in files)


def test_main_runs_the_models_of_the_paper():
    """main.py without options: every model of the run script, each built from the shipped tuning files."""
    pytest.importorskip("tabpfn_time_series")
    got = _python("""
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    import main
    from run_experiments import APPENDIX_MODEL_KEYS, PAPER_MODEL_KEYS, build_models, load_and_prepare_data
    from cities import CITY_NAMES, get_config
    n = []
    for name in CITY_NAMES:
        c = get_config(name)
        load_and_prepare_data(c)            # adds holiday and season to the covariates
        n.append(len(build_models(c)))
print(json.dumps(dict(paper=PAPER_MODEL_KEYS, appendix=APPENDIX_MODEL_KEYS, n=n, version=c.results_version,
                      seed=c.degradation_seed, protocol=c.protocol, scenarios=list(c.degradation_scales))))
""")
    keys = set()
    for call in re.findall(r'^\s*(?:for r in [\d ]+; do )?run (\w+) .*"([^"]+)"(?:; done)?$', SCRIPT, flags=re.M):
        keys |= {(call[0] == "appendix", k) for k in call[1].split()}
    assert set(got["paper"]) == {k for appendix, k in keys if not appendix}
    assert set(got["appendix"]) == {k for appendix, k in keys if appendix}
    assert got["n"] == [len(got["paper"])] * 3
    assert (got["version"], got["seed"], got["protocol"]) == ("run_2184h_rep0", 42, "paper1r")
    assert got["scenarios"] == ["degraded", "degraded_x150", "degraded_x200"]
