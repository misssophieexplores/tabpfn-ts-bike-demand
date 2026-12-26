#!/usr/bin/env python3
"""
Reproduction check of this repository: do the published code, data and settings give the published numbers?

    cd <this repository> && VERIFY_DATA=/absolute/path/to/data_with_visibility python3 verification/verify_reproduction.py

Run it on the login node of a SLURM cluster. It checks the setup, submits one GPU job and returns. The same
command continues a stopped run, repeats only forecasts that did not finish, and says where the report is.

The job (nothing in the repository's tracked files is changed):
  1. checks: committed code, package versions of .venv and .tabpfn35_venv, data, disk space, GPU, TabPFN weights
  2. unit tests
  3. sample forecasts: 3 fixed windows per city and horizon, repetition 0, shipped tuning files
  4. comparison of every forecast error with the published one in results/*.csv.gz
  5. analysis/run_all.sh on the shipped results; comparison with an untouched copy of the reference files
  6. verification/verification_report.md, forecast_comparison.csv, table_comparison.csv
Everything runs in a separate working copy next to this repository, <name of this folder>-work, readable only by
its owner. Progress: STATUS.txt in that folder.

Visibility (visibility_km) may not be redistributed. It is read from the folder VERIFY_DATA (read only) and written
only into the separate working copy, never into this repository. It is deleted there at the end, also when the job
is stopped. No visibility value is written to the report files. The last check: git status of this repository
shows no changed file.
"""
import csv
import gzip
import hashlib
import json
import math
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
from collections import OrderedDict
from pathlib import Path

# ------------------------------------------------------------------------------------------- fixed before the run
# TOLERANCES. Fixed in the committed script before the run; the job stops if the script differs from the commit.
TOL_FORECAST = 0.01      # relative difference of the MAE of one forecast window, every fitted model
TOL_SNAIVE = 1e-9        # the same, SNaive
TOL_TABLE = 1e-6         # relative difference of a number in a CSV table
TOL_DATA = 1e-9          # absolute difference of a data value (shipped data file against the file with visibility)
TOL_REASONS = [
    ("Forecast error (MAE) of one window, fitted models: 1 %",
     "Seeds, settings and package versions are the same. Fitted models can still differ between machines. "
     "1 % is less than the median change "
     "from another random seed in the published results (NeuralProphet without covariates 1.7 %, all other seeded "
     "models 6-10 %)."),
    ("Forecast error of one window, SNaive: 1e-9 (relative)",
     "It copies past values; there is nothing to estimate."),
    ("Numbers in CSV tables: 1e-6 (relative)",
     "Same input and fixed bootstrap seed. Only rounding in the last digits is possible; the paper prints at most "
     "three decimals."),
    ("Reports and LaTeX tables: equal as printed", "They are already rounded as in the paper."),
    ("Simulated and observed weather input: identical fingerprint",
     "The random numbers of the weather errors are seeded; the fingerprint is computed on values rounded to six decimals."),
]
# WINDOWS. The centres of the first, second and third third of the evaluation year (index n*1/6, n*3/6, n*5/6),
# chosen by position only: about 3 March, 2 July and 31 October 2025.
WINDOWS = {6: [242, 728, 1213], 24: [60, 182, 303], 48: [30, 91, 151], 168: [8, 26, 43]}
CITIES = ["seoul_2024_2025", "london_2024_2025", "washington_2024_2025"]
DATA_FILES = ["Seoul_2024_2025_BikeData.csv", "London_2024_2025_BikeData.csv", "Washington_2024_2025_BikeData.csv"]
OBS, SIM = "clean_only", "degraded"
SCENARIO_LABEL = {"none": "no covariates", OBS: "observed weather", SIM: "simulated weather errors"}
# (model key, name in the results, name in the paper, result group, covariates?)
MODELS = [
    ("tabpfn35t_calfix_noweather", "TabPFN35T_CalFix_NoWeather", "TabPFN-TS", "tabpfn_ts", False),
    ("tabpfn35t_calfix", "TabPFN35T_CalFix", "TabPFN-TS", "tabpfn_ts", True),
    ("xgboost_direct_noweather", "XGBoost_Direct_NoWeather", "XGBoost", "gradient_boosting", False),
    ("xgboost_direct", "XGBoost_Direct", "XGBoost", "gradient_boosting", True),
    ("xgboost_ts_calfix_noweather", "XGBoost_TS_CalFix_NoWeather", "XGBoost-TS", "gradient_boosting", False),
    ("xgboost_ts_calfix", "XGBoost_TS_CalFix", "XGBoost-TS", "gradient_boosting", True),
    ("sarimax_noweather", "SARIMAX_NoWeather", "SARIMAX", "statistical", False),
    ("sarimax", "SARIMAX", "SARIMAX", "statistical", True),
    ("arima", "ARIMA", "ARIMA", "statistical", False),
    ("prophet", "Prophet", "Prophet", "statistical", False),
    ("prophet_covariates", "Prophet_Covariates", "Prophet", "statistical", True),
    ("neuralprophet_noweather", "NeuralProphet_NoWeather", "NeuralProphet", "neural", False),
    ("neuralprophet", "NeuralProphet", "NeuralProphet", "neural", True),
    ("seasonal_naive_weekly", "Seasonal_Naive_Weekly", "SNaive", "statistical", False),
]
# Outputs of analysis/run_all.sh: (folder or file it writes, reference). None = the same path (overwritten).
REBUILT = [("paper_check/core", "results/paper/core"), ("paper_check/tables", "results/paper/tables"),
           ("paper_check/ci_checks", "results/paper/ci_checks"),
           ("paper_check/figures/figure_numbers.csv", "results/paper/figure_numbers.csv")]
OVERWRITTEN = ["results/paper/effort.csv", "results/paper/effort_rows.tex",
               "results/paper/hyperparameters_stat_rows.tex", "results/paper/hyperparameters_xgb_rows.tex",
               "results/data_numbers/calibration_runs.csv", "results/data_numbers/candidates.csv",
               "results/data_numbers/climate.csv", "results/data_numbers/demand_levels.csv",
               "results/data_numbers/london_outage_hours.csv",
               "results/data_numbers/weather_biases_24h.csv", "results/data_numbers/weather_errors.csv",
               "results/weather_validation/comparison.csv",
               "results/weather_validation/scale_factor_tqw.csv",
               "results/weather_validation/table_weather_validation_rows.tex"]
# Main results shown in the report: (label, table, filter, statistics)
KEY_NUMBERS = [
    ("MASE, TabPFN-TS, no covariates", "ranking.csv", {"scenario": "S1", "family": "TabPFN-TS"}),
    ("MASE, XGBoost, no covariates", "ranking.csv", {"scenario": "S1", "family": "XGBoost (direct)"}),
    ("MASE, TabPFN-TS, observed weather", "ranking.csv", {"scenario": "S3", "family": "TabPFN-TS"}),
    ("MASE, XGBoost, observed weather", "ranking.csv", {"scenario": "S3", "family": "XGBoost (direct)"}),
    ("TabPFN-TS vs XGBoost, no covariates", "comparisons.csv", {"comparison": "TabPFN-TS vs XGBoost (direct), S1", "scope": "all"}),
    ("TabPFN-TS vs XGBoost, observed weather", "comparisons.csv", {"comparison": "TabPFN-TS vs XGBoost (direct), S3", "scope": "all"}),
    ("TabPFN-TS vs XGBoost, simulated errors", "comparisons.csv", {"comparison": "TabPFN-TS vs XGBoost (direct), S4", "scope": "all"}),
    ("TabPFN-TS vs SNaive, observed weather", "comparisons.csv", {"comparison": "TabPFN-TS vs SNaive, S3", "scope": "all"}),
    ("TabPFN-TS, observed weather vs none", "comparisons.csv", {"comparison": "TabPFN-TS, S3 vs S1 (gain)", "scope": "all"}),
    ("TabPFN-TS, simulated errors vs observed", "comparisons.csv", {"comparison": "TabPFN-TS, S4 vs S3 (loss)", "scope": "all"}),
]
CHECKPOINT = "tabpfn-v3.5-20260909.safetensors"
SETTINGS = dict(REPETITION="0", TRAIN_HOURS="2184", N_FOLDS="52", TUNE_FOLDS="91",
                SCALE_ON_HISTORY="1", DIRECT_ORIGIN_STRIDE="6", TRAIN_LOSS="mae", STAT_PER_HORIZON="1",
                RESULTS_VERSION="verification_2184h_rep0", WANDB_MODE="disabled")

# ---------------------------------------------------------------------------------------------------------- places
SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parents[1]
OUT = SCRIPT.parent
WORK = Path(os.environ.get("VERIFY_WORK", str(ROOT) + "-work"))     # outside the repository, only for its owner
TMP = WORK / "tmp"               # temporary files of the models (they contain the weather input)
RUN = WORK / "run"               # exported copy of the commit; everything runs here
REF = WORK / "reference"         # second exported copy (results/, data/), never written to
UNITS = WORK / "forecasts"       # one JSON file per finished forecast
LOGS = WORK / "logs"
STATUS = WORK / "STATUS.txt"
STATE = WORK / "state.json"
VENV, VENV35 = ROOT / ".venv", ROOT / ".tabpfn35_venv"
DATA_SRC = Path(os.environ.get("VERIFY_DATA", "")).absolute()       # required, see check_work_folder()
JOB_NAME = "tabpfn_verify"
SLURM = ["--partition=gpu", "--gres=gpu:h100:1", "--nodes=1", "--ntasks=1", "--cpus-per-task=16", "--mem=96G",
         "--time=08:00:00", "--signal=B:TERM@300"]
FREE_GB = 5
CHUNK_TIMEOUT_S = 3 * 3600
REHEARSAL = os.environ.get("VERIFY_REHEARSAL") == "1"      # test without SLURM, marked in the report
ONLY = [m for m in os.environ.get("VERIFY_MODELS", "").split(",") if m] if REHEARSAL else []


CHILDREN, STOPPING = set(), []


class Stop(Exception):
    """A problem that makes the run impossible, with a message for the user."""


def say(msg):
    line = "%s  %s" % (time.strftime("%Y-%m-%d %H:%M"), msg)
    print(line, flush=True)
    if (WORK / ".verification_work").exists():
        with open(str(STATUS), "a") as f:
            f.write(line + "\n")


def sh(args, **kw):
    """(exit code, output) of a short command."""
    p = subprocess.run([str(a) for a in args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       universal_newlines=True, **kw)
    return p.returncode, p.stdout.strip()


def git(*args):
    rc, out = sh(["git", "-C", ROOT] + list(args))
    if rc != 0:
        raise Stop("git %s failed: %s" % (args[0], out[-300:]))
    return out


def load_state():
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def save_state(**kw):
    s = load_state()
    s.update(kw)
    write_atomic(STATE, json.dumps(s, indent=1))
    return s


def write_atomic(path, text):
    tmp = Path("%s.tmp%d" % (path, os.getpid()))
    tmp.write_text(text)
    os.replace(str(tmp), str(path))


def clean_env(**extra):
    """Environment of every subprocess: only what is listed, so that no setting of the user's shell changes a run."""
    keep = ("HOME", "USER", "LOGNAME", "PATH", "LANG", "LC_ALL", "LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES",
            "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "no_proxy", "SSL_CERT_FILE",
            "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE", "HF_TOKEN", "HF_TOKEN_PATH", "HF_HOME",
            "HUGGING_FACE_HUB_TOKEN", "TABPFN_TOKEN", "TABPFN_MODEL_CACHE_DIR", "XDG_CACHE_HOME")
    env = {k: v for k, v in os.environ.items() if k in keep or k.startswith(("SLURM_JOB_ID", "NVIDIA_"))}
    env.update(PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1", TABPFN_NO_BROWSER="1",
               MPLCONFIGDIR=str(WORK / "mpl"), MPLBACKEND="Agg", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", TMPDIR=str(TMP))
    env.update(extra)
    return env


def logged(name, args, timeout=None, env=None):
    """Run a command in the work copy, output to logs/<name>.log. Exit code (-1: stopped at the time limit)."""
    if STOPPING:
        return -1
    with open(str(LOGS / (name + ".log")), "a") as log:
        log.write("== %s\n" % time.strftime("%Y-%m-%d %H:%M:%S"))
        log.flush()
        p = subprocess.Popen([str(a) for a in args], stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                             cwd=str(RUN), env=env or clean_env(), start_new_session=True)
        CHILDREN.add(p.pid)
        if STOPPING:
            kill_group(p.pid)
        try:
            return p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            kill_group(p.pid)
            p.wait()
            log.write("stopped after %d s\n" % timeout)
            return -1
        finally:
            CHILDREN.discard(p.pid)


def kill_group(pid):
    try:
        os.killpg(pid, signal.SIGKILL)
    except OSError:
        pass


def on_stop_signal(signum, frame):
    """Time limit or scancel: stop the running models, so that the visibility data are deleted before the job ends."""
    if not STOPPING:
        STOPPING.append(signum)
        for pid in list(CHILDREN):
            kill_group(pid)
        raise Stop("the job was stopped from outside (time limit or cancelled). Use the same command again; it continues.")


# ---------------------------------------------------------------------------------------------------------- checks
def script_sha(text_bytes):
    return hashlib.sha256(text_bytes.replace(b"\r\n", b"\n")).hexdigest()


def check_repository():
    """The commit; stops if the script or the code differs from it."""
    commit = git("rev-parse", "HEAD")
    dirty = git("status", "--porcelain", "--untracked-files=no", "--", "forecasting", "analysis", "data", "results",
                "slurm", "requirements.txt", "requirements-tabpfn35.txt")
    if dirty:
        raise Stop("Tracked files were changed in this clone:\n%s\nUndo with: git checkout -- <file>" % dirty[:600])
    p = subprocess.run(["git", "-C", str(ROOT), "show", "HEAD:verification/verify_reproduction.py"],
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if (p.returncode != 0 or script_sha(p.stdout) != script_sha(SCRIPT.read_bytes())) and not REHEARSAL:
        raise Stop("This script is not the committed version, so the tolerances are not fixed. "
                   "Commit and push it, then: git pull")
    return commit


VERSIONS_CODE = r"""
import importlib.metadata as m, json, re, sys
want, bad, have = 0, [], {}
for line in open(sys.argv[1]):
    line = line.split("#")[0].strip()
    if "==" not in line: continue
    want += 1
    name, v = [x.strip() for x in line.split(";")[0].split("==")]
    name = name.split("[")[0]
    try: got = m.version(name)
    except m.PackageNotFoundError: got = None
    have[name.lower().replace("_", "-")] = got
    if got is None or got.split("+")[0] != v.split("+")[0]: bad.append("%s: required %s, installed %s" % (name, v, got))
print(json.dumps(dict(want=want, bad=bad, have=have, python=sys.version.split()[0])))
"""


def check_versions():
    """Installed packages against the two requirements files. {venv: info}"""
    out = {}
    for venv, req in ((VENV, "requirements.txt"), (VENV35, "requirements-tabpfn35.txt")):
        py = venv / "bin" / "python"
        if not py.exists():
            raise Stop("%s is missing. Install it (docs/USAGE.md, Setup), then use the same command "
                       "again." % venv.name)
        rc, txt = sh([py, "-c", VERSIONS_CODE, ROOT / req], env=clean_env(), cwd=str(ROOT))
        if rc != 0:
            raise Stop("%s does not start: %s" % (venv.name, txt[-300:]))
        info = json.loads(txt.splitlines()[-1])
        if info["bad"]:
            raise Stop("%s: %d of %d packages of %s are missing or have another version. "
                       "Setup: docs/USAGE.md.\n  %s" % (venv.name, len(info["bad"]), info["want"], req,
                                                            "\n  ".join(info["bad"][:8])))
        if not info["python"].startswith("3.11."):
            raise Stop("%s has Python %s, docs/USAGE.md asks for 3.11" % (venv.name, info["python"]))
        info["created"] = time.strftime("%Y-%m-%d", time.gmtime((venv / "pyvenv.cfg").stat().st_mtime))
        out[venv.name] = info
    return out


def check_work_folder():
    """The working copy: outside the repository and the data folder, readable only by its owner."""
    if not os.environ.get("VERIFY_DATA"):
        raise Stop("VERIFY_DATA is not set. It is the folder of the data files with visibility: "
                   "VERIFY_DATA=/absolute/path python3 verification/verify_reproduction.py")
    w = Path(os.path.realpath(str(WORK)))
    for p in (ROOT, Path(os.path.realpath(str(DATA_SRC.parent)))):
        if w == p or p in w.parents:
            raise Stop("The working copy must be outside %s (VERIFY_WORK)." % p)
    if WORK.exists() and any(WORK.iterdir()) and not (WORK / ".verification_work").exists():
        raise Stop("%s exists and was not made by this script. Other folder: VERIFY_WORK=<folder>" % WORK)
    WORK.mkdir(mode=0o700, exist_ok=True)
    os.chmod(str(WORK), 0o700)
    if WORK.stat().st_mode & 0o077:
        raise Stop("%s cannot be made private." % WORK)
    (WORK / ".verification_work").write_text("")
    (WORK / ".gitignore").write_text("*\n")


def delete_visibility():
    """Remove every trace of visibility from the working copy: data files, temporary files. Stops if one is left."""
    if TMP.exists():
        shutil.rmtree(str(TMP), ignore_errors=True)
    if (RUN / "data").exists():
        for f in (RUN / "data").glob("*.tmp*"):
            f.unlink()
        for name in DATA_FILES:
            f = RUN / "data" / name
            if f.exists() and has_visibility(f):
                f.unlink()                        # deleted first: nothing is left even if the next line fails
        if (REF / ".complete").exists():
            set_visibility(None)
        left = [f.name for f in (RUN / "data").rglob("*.csv") if has_visibility(f)]
        if left or TMP.exists():
            raise Stop("visibility data could not be deleted from the working copy (%s). Delete the folder by hand: rm -r %s"
                       % (", ".join(left) or "tmp", WORK))


def has_visibility(f):
    with open(str(f), errors="replace") as g:
        return "visibility" in g.readline().lower()


def check_clone_clean():
    """git status of the repository: no changed file, no new file in data/, no visibility in its data files."""
    bad = git("status", "--porcelain", "--untracked-files=no").splitlines()
    bad += [l for l in git("status", "--porcelain", "--untracked-files=all", "--ignored", "--", "data").splitlines() if l not in bad]
    own = "verification/"                         # the report of an earlier run may be committed
    bad = [l for l in bad if not l[3:].startswith(own)]
    bad += ["visibility_km in %s" % f.relative_to(ROOT) for f in (ROOT / "data").rglob("*.csv") if has_visibility(f)]
    return bad


def check_disk():
    free = shutil.disk_usage(str(WORK)).free / 1e9
    if free < FREE_GB:
        raise Stop("Only %.1f GB free for the working copy, %d GB needed." % (free, FREE_GB))
    if shutil.which("fallocate"):                 # a quota is not visible in the free space: reserve and release
        probe = WORK / "disk_probe"
        rc, txt = sh(["fallocate", "-l", "%dG" % FREE_GB, probe])
        if probe.exists():
            probe.unlink()
        if rc != 0 and re.search("quota|no space", txt, re.I):
            raise Stop("Cannot reserve %d GB for the working copy: %s" % (FREE_GB, txt[-200:]))


def is_same(a, b, tol):
    if a == b:
        return True, 0.0
    try:
        d = abs(float(a) - float(b))
    except ValueError:
        return False, float("inf")
    return d <= tol, d


def compare_data():
    """The data files with visibility against the published files (HEAD): every other column must be identical.
    {file: [visibility values in row order]}"""
    vis, worst = {}, 0.0
    for name in DATA_FILES:
        src = DATA_SRC / name
        if not src.is_file():
            raise Stop("Data file with visibility not found: %s (folder: VERIFY_DATA)" % src)
        with open(str(src), newline="") as f:
            a = list(csv.reader(f))
        b = list(csv.reader(git("show", "HEAD:data/" + name).splitlines()))
        if "visibility_km" not in a[0]:
            raise Stop("%s has no column visibility_km" % src)
        i = a[0].index("visibility_km")
        a = [r for r in a if r]
        rest = [r[:i] + r[i + 1:] for r in a]
        if rest[0] != b[0] or len(rest) != len(b):
            raise Stop("%s: columns or number of rows differ from the published file" % name)
        bad = []
        for n, (r, q) in enumerate(zip(rest, b)):
            for col, x, y in zip(b[0], r, q):
                ok, d = is_same(x, y, TOL_DATA)
                if ok:
                    worst = max(worst, d)
                else:
                    bad.append("row %d, %s: %s (published %s)" % (n + 1, col, x, y))
        if bad:
            raise Stop("%s differs from the published file in %d values (visibility not counted), e.g.\n  %s"
                       % (name, len(bad), "\n  ".join(bad[:5])))
        vis[name] = [r[i] for r in a[1:]]
        try:
            ok = all(math.isfinite(float(v)) for v in vis[name])
        except ValueError:
            ok = False
        if not ok:
            raise Stop("%s: visibility_km has empty or invalid values" % name)
    return vis, worst


def reachable(host):
    try:
        import urllib.request
        import urllib.error
        try:
            urllib.request.urlopen("https://%s" % host, timeout=15)
        except urllib.error.HTTPError as e:
            return e.code != 407 and "proxy" not in str(e).lower()
        return True
    except Exception:
        return False


def weights_file():
    """The TabPFN-3.5 weights in tabpfn's cache folder, or None."""
    dirs = [os.environ.get("TABPFN_MODEL_CACHE_DIR"),
            os.path.join(os.environ["XDG_CACHE_HOME"], "tabpfn") if os.environ.get("XDG_CACHE_HOME") else None,
            str(Path.home() / ".cache" / "tabpfn")]
    d = [x for x in dirs if x][0]                 # tabpfn's own order; it looks in the first one only
    f = Path(d) / CHECKPOINT
    return f if f.is_file() else None


DOWNLOAD_CODE = r"""
from tabpfn.model_loading import download_model, resolve_model_path, resolve_model_version
from tabpfn_time_series.defaults import resolve_default_model_path
path = resolve_default_model_path({}, client=False)["model_path"]
version = resolve_model_version(path)
paths, _, names, which = resolve_model_path(path, which="regressor", version=version.value)
print("file:", names[0])
if not paths[0].exists():
    r = download_model(to=paths[0], which=which, version=version, model_name=names[0])
    if r != "ok":
        for e in r: print("%s: %s" % (type(e).__name__, e))
"""


def get_weights():
    """Download the TabPFN-3.5 weights with tabpfn's own function if they are missing. (The published server also
    starts without weights and fails only at the first forecast, so the file itself is checked.)"""
    if weights_file():
        return "weights found on this machine"
    _, txt = sh([VENV35 / "bin" / "python", "-c", DOWNLOAD_CODE], env=clean_env(), cwd=str(ROOT), stdin=subprocess.DEVNULL)
    if weights_file():
        return "weights downloaded"
    off = [h for h in ("huggingface.co", "api.priorlabs.ai") if not reachable(h)]
    raise Stop("TabPFN-3.5 weights (%s) are missing and cannot be downloaded.\n%s\nLast lines:\n  %s" % (
        CHECKPOINT,
        "No connection to: %s" % ", ".join(off) if off else
        "Internet works. Accept the licence at https://ux.priorlabs.ai, then set HF_TOKEN (Hugging Face) and TABPFN_TOKEN "
        "(API key of ux.priorlabs.ai) with export, and use the same command again.",
        "\n  ".join([l for l in txt.splitlines() if l.strip()][-8:])))


def check_tabpfn():
    """GPU, weights and one real test forecast with the published check script."""
    rc, txt = sh([VENV35 / "bin/python", "-c", "import torch; print(torch.cuda.is_available() and torch.cuda.get_device_name(0))"],
                 env=clean_env(), cwd=str(RUN))
    if rc != 0 or txt.splitlines()[-1] == "False":
        raise Stop("torch in .tabpfn35_venv sees no GPU: %s" % txt[-300:])
    say("OK  GPU: %s" % txt.splitlines()[-1])
    say("OK  TabPFN-3.5 " + get_weights())
    rc = logged("tabpfn_check", [RUN / ".venv/bin/python", "forecasting/testing/ext_check_server.py",
                                 "--repeat", "0"], timeout=1200, env=clean_env(MODEL_SEED="42"))
    if rc != 0:
        raise Stop("the test forecast with TabPFN-3.5 failed (logs/tabpfn_check.log):\n  %s"
                   % "\n  ".join((LOGS / "tabpfn_check.log").read_text().splitlines()[-12:])[:1500])
    say("OK  TabPFN-3.5 test forecast")


# ---------------------------------------------------------------------------------------------------- login node
def my_jobs(extra):
    rc, out = sh(["squeue", "-h", "-u", os.environ.get("USER") or os.environ.get("LOGNAME", ""), "-o", "%i"] + extra)
    if rc != 0:
        raise Stop("squeue failed: %s" % out[-200:])
    return out.split()


def missing_units():
    return [u for u in all_units() if not unit_done(u)]


def submit():
    if not REHEARSAL:
        for tool in ("sbatch", "squeue"):
            if not shutil.which(tool):
                raise Stop("%s not found. Run this command on the login node of the cluster." % tool)
        running = my_jobs(["-n", JOB_NAME])
        if running:
            print("Already submitted: job %s. Nothing changed." % ", ".join(running))
            print("Progress: cat %s" % STATUS)
            return
    commit = check_repository()
    check_work_folder()
    delete_visibility()                           # left over only if an earlier job was killed without warning
    s = load_state()
    if s and (s.get("commit"), s.get("script")) != (commit, script_sha(SCRIPT.read_bytes())):
        if UNITS.exists() and any(UNITS.glob("*.json")):
            raise Stop("The commit or this script changed since this run started (commit %s, now %s). Mixed results are not "
                       "allowed. To start again: rm -r %s" % (s.get("commit", "?")[:10], commit[:10], WORK))
        shutil.rmtree(str(WORK))
        check_work_folder()
    if load_state().get("finished"):
        passed = bool(load_state().get("passed"))
        print(FINISHED[passed])
        return passed
    for d in (UNITS, LOGS):
        d.mkdir(exist_ok=True)
    say("Checks on the login node, commit %s" % commit[:10])
    check_disk()
    say("OK  disk space")
    v = check_versions()
    say("OK  package versions: " + ", ".join("%s %d of %d" % (k, i["want"], i["want"]) for k, i in sorted(v.items())))
    _, worst = compare_data()
    say("OK  data with visibility found; all other columns identical (largest difference %.0e)" % worst)
    if weights_file():
        say("OK  TabPFN-3.5 weights found")
    elif not REHEARSAL:
        say("TabPFN-3.5 weights not found, downloading")
        say("OK  TabPFN-3.5 " + get_weights())
    save_state(commit=commit, script=script_sha(SCRIPT.read_bytes()), finished=False)
    if REHEARSAL:
        return job()
    dep = my_jobs(["-p", "gpu"])
    args = ["sbatch", "--parsable", "--job-name=" + JOB_NAME, "--output=" + str(LOGS / "job_%j.log")] + SLURM
    if dep:
        args.append("--dependency=afterany:" + ":".join(j.split("_")[0] for j in dep))
    args.append("--wrap=cd '%s' && export VERIFY_WORK='%s' VERIFY_DATA='%s' && exec .venv/bin/python -B verification/verify_reproduction.py job" % (ROOT, WORK, DATA_SRC))
    rc, out = sh(args)
    if rc != 0:
        raise Stop("sbatch failed: %s" % out[-400:])
    say("Submitted: job %s%s" % (out.splitlines()[-1].split(";")[0],
                                 " (starts after your GPU job %s)" % ", ".join(dep) if dep else ""))
    print("\nThe job checks everything again in its first minutes. Look then with:\n  cat %s" % STATUS)


# ------------------------------------------------------------------------------------------------------ forecasts
def all_units():
    """Every forecast: (key, city, horizon, fold, scenario)."""
    return [(key, c, h, fold, sc) for key, _, _, _, cov in MODELS for h in (168, 48, 24, 6) for c in CITIES
            for fold in WINDOWS[h] for sc in ((OBS, SIM) if cov else (OBS,))]


def unit_file(u):
    return UNITS / ("__".join(str(x) for x in u) + ".json")


def unit_done(u):
    f = unit_file(u)
    return f.exists() and "MAE" in json.loads(f.read_text())


def make_chunks(units):
    """Units run by one process. TabPFN-TS: one process (one GPU). SARIMAX: one per window. Others: city x horizon."""
    chunks = OrderedDict()
    for u in units:
        key, c, h, fold, sc = u
        if ONLY and key not in ONLY:
            continue
        name = ("tabpfn" if key.startswith("tabpfn") else
                "%s_%s_%dh" % (key, c.split("_")[0], h) + ("_%d_%s" % (fold, sc) if key.startswith("sarimax") else ""))
        chunks.setdefault(name, []).append(u)
    return chunks


def forecast_worker(units):
    """Runs in .venv, in the work copy: the published run_fold() for each unit, one JSON file per forecast."""
    import traceback
    sys.path.insert(0, str(RUN / "forecasting"))
    import numpy as np
    from cities import get_config
    from evaluation.cv import TimeSeriesCV
    from evaluation.metrics import MetricsCalculator as M
    from fold_runner import run_fold
    from run_experiments import build_models, load_and_prepare_data
    from weather.weather_processor import WeatherProcessor
    failed, cities = 0, {}
    for u in units:
        key, city, h, fold, sc = u
        if unit_done(u):
            continue
        t0 = time.time()
        try:
            if city not in cities:
                cfg = get_config(city)
                cities[city] = [cfg, load_and_prepare_data(cfg)[0], {}, {}]
            cfg, df, splits, models = cities[city]
            if h not in splits:
                splits[h] = TimeSeriesCV(cfg).split(df, h, partial_last_fold=True)
            if key not in models:
                models[key] = build_models(cfg, [key])[0]
            m = models[key]
            m = m.horizon_factory[h]() if getattr(m, "horizon_factory", None) else m
            train, test = splits[h][fold]
            r, _ = run_fold(cfg, m, WeatherProcessor(cfg), train, test, sc, h, fold, "verification", {"git_commit": None})
            n = cfg.scale_hours
            weekly = M.naive_scale(np.asarray(train[cfg.target_col].values)[-n:], 168,
                                   np.asarray(M.observed_mask(train, cfg.functioning_day_col))[-n:])
            out = {k: float(r[k]) for k in ("MAE", "RMSE", "MASE", "sMAPE", "runtime_s")}
            out.update(name=m.name, test_weather_hash=r["test_weather_hash"], weekly_scale=float(weekly),
                       first_hour=str(test[cfg.date_col].min()))
            print("OK    %s MAE %.6g (%.0f s)" % (" ".join(map(str, u)), out["MAE"], time.time() - t0), flush=True)
        except Exception as e:
            failed += 1
            out = {"error": ("%s: %s" % (type(e).__name__, e))[:400]}
            print("ERROR %s\n%s" % (" ".join(map(str, u)), traceback.format_exc()), flush=True)
        write_atomic(unit_file(u), json.dumps(out))
    sys.exit(1 if failed else 0)


def run_forecasts(gpu_ok):
    from concurrent.futures import ThreadPoolExecutor
    seeds = json.loads((RUN / "results" / "seeds.json").read_text())["repetitions"]["0"]
    env = clean_env(MODEL_SEED=str(seeds["model_seed"]), WEATHER_SEED=str(seeds["weather_seed"]), **SETTINGS)
    chunks = make_chunks(missing_units())
    if not gpu_ok:
        chunks.pop("tabpfn", None)
    total = sum(len(u) for u in chunks.values())
    say("Forecasts: %d to run" % total)

    def one(item):
        name, units = item
        e = dict(env)
        if name != "tabpfn":
            e["CUDA_VISIBLE_DEVICES"] = ""
        for _ in range(2):                        # a second try for a crashed process; finished forecasts are kept
            left = [u for u in units if not unit_done(u)]
            if left:
                logged("forecast_" + name, [RUN / ".venv/bin/python", "-B", SCRIPT, "worker", json.dumps(left)],
                       timeout=CHUNK_TIMEOUT_S, env=e)
        left = [u for u in units if not unit_done(u)] if not STOPPING else []
        for u in left:
            if not unit_file(u).exists():
                write_atomic(unit_file(u), json.dumps({"error": "process stopped (crash, memory or time limit)"}))
        if left:
            say("PROBLEM  %s: %d of %d forecasts failed, the others continue (logs/forecast_%s.log)"
                % (name, len(left), len(units), name))

    cpus = int(os.environ.get("SLURM_CPUS_PER_TASK") or os.cpu_count() or 1)
    items = list(chunks.items())
    items.sort(key=lambda it: (not it[0].startswith("tabpfn"), not it[0].startswith("sarimax"), -it[1][0][2]))
    done, t0 = 0, time.time()
    with ThreadPoolExecutor(max(1, cpus - 1 if "tabpfn" in chunks else cpus)) as pool:
        for n, _ in enumerate(pool.map(one, items)):
            done += len(items[n][1])
            if time.time() - t0 > 600:
                say("Forecasts: about %d of %d" % (done, total))
                t0 = time.time()


# ----------------------------------------------------------------------------------------------------- comparison
def published_rows():
    want = {}
    for key, name, _, group, _ in MODELS:
        want.setdefault(group, {})[name] = key
    rows = {}
    for group, names in want.items():
        with gzip.open(str(REF / "results" / ("detailed_results_master_%s_2184h_rep0.csv.gz" % group)), "rt") as f:
            for r in csv.DictReader(f):
                h, fold = int(r["horizon"]), int(r["fold"])
                if r["model"] in names and fold in WINDOWS[h] and r["weather_scenario"] in (OBS, SIM):
                    if (r["model_seed"], r["degradation_seed"]) != ("42", "42"):
                        raise Stop("published row with another seed: %s" % r["model"])
                    u = (names[r["model"]], r["dataset"], h, fold, r["weather_scenario"])
                    if u in rows:
                        raise Stop("published row found twice: %s" % (u,))
                    rows[u] = r
    return rows


def compare_forecasts():
    """One row per forecast, also for forecasts that did not finish."""
    old, out = published_rows(), []
    label = {m[0]: m for m in MODELS}
    for u in all_units():
        key, city, h, fold, sc = u
        o = old[u]
        cov = label[key][4]
        r = OrderedDict(model=label[key][2], covariates=SCENARIO_LABEL[sc if cov else "none"], city=city.split("_")[0].title(),
                        horizon_h=h, window=fold, seed=42)
        n = json.loads(unit_file(u).read_text()) if unit_file(u).exists() else {"error": "not run"}
        tol = TOL_SNAIVE if key.startswith("seasonal_naive") else TOL_FORECAST
        a = float(o["MAE"])
        r["first_hour"] = n.get("first_hour", "")
        r["MAE_published"] = a
        if "MAE" in n:
            b, w = n["MAE"], n["weekly_scale"]
            d = (b - a) / a
            daily_old, daily_new = a / float(o["MASE"]), b / n["MASE"]
            r.update(MAE_rerun=b, difference_pct=100 * d, tolerance_pct=100 * tol, MASE_published=a / w, MASE_rerun=b / w,
                     RMSE_published=float(o["RMSE"]), RMSE_rerun=n["RMSE"],
                     weather_input=("" if not cov else "identical" if n["test_weather_hash"] == o["test_weather_hash"]
                                    else "DIFFERENT"),
                     history_scale="identical" if abs(daily_new / daily_old - 1) < 1e-9 else "DIFFERENT",
                     result="pass" if abs(d) <= tol else "FAIL", note="")
        else:
            r.update(MAE_rerun="", difference_pct="", tolerance_pct=100 * tol, MASE_published="", MASE_rerun="",
                     RMSE_published=float(o["RMSE"]), RMSE_rerun="", weather_input="", history_scale="",
                     result="NOT RUN", note=n["error"])
        out.append(r)
    return out


HIDDEN = "a visibility statistic differs (value not shown, licence)"
NUM = re.compile(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")


def compare_file(new, ref):
    """(numbers compared, largest difference, [mismatch texts]) of one rebuilt file and its reference."""
    if not new.is_file():
        return 0, 0.0, ["not produced"]
    n, worst, bad = 0, 0.0, []
    if ref.suffix == ".csv":
        with open(str(new), newline="") as f, open(str(ref), newline="") as g:
            a, b = list(csv.reader(f)), list(csv.reader(g))
        if a[0] != b[0] or len(a) != len(b):
            return 0, 0.0, ["columns or number of rows differ (%d rows, reference %d)" % (len(a) - 1, len(b) - 1)]
        for i, (r, q) in enumerate(zip(a[1:], b[1:])):
            if len(r) != len(q):
                bad.append("row %d: number of columns differs" % (i + 1))
                continue
            hide = "visib" in " ".join(q).lower()
            for col, x, y in zip(b[0], r, q):
                try:
                    fx, fy = float(x), float(y)
                except ValueError:
                    if x != y:
                        bad.append("row %d, %s: '%s', reference '%s'" % (i + 1, col, x[:60], y[:60]))
                    continue
                if math.isnan(fx) and math.isnan(fy):
                    continue
                n += 1
                d = abs(fx - fy) / max(abs(fx), abs(fy), 1e-3) if fx != fy else 0.0    # near zero: absolute
                worst = max(worst, d)
                if not d <= TOL_TABLE:
                    bad.append("row %d, %s: %s" % (i + 1, col, HIDDEN if hide or "visib" in col.lower() else "%s, reference %s" % (x, y)))
    else:
        a, b = new.read_text().splitlines(), ref.read_text().splitlines()
        if len(a) != len(b):
            return 0, 0.0, ["number of lines differs (%d, reference %d)" % (len(a), len(b))]
        for i, (x, y) in enumerate(zip(a, b)):
            nx, ny = [float(v) for v in NUM.findall(x)], [float(v) for v in NUM.findall(y)]
            n += len(ny)
            if nx != ny or NUM.sub("#", x) != NUM.sub("#", y):
                k = max(0, len(os.path.commonprefix([x, y])) - 30)
                bad.append("line %d: %s" % (i + 1, HIDDEN if "visib" in (x + y).lower() else
                                            "'%s', reference '%s'" % (x[k:k + 90], y[k:k + 90])))
    return n, worst, bad


def compare_tables():
    rows = []
    pairs = []
    for new, ref in REBUILT:
        if (REF / ref).is_dir():
            pairs += [(new + "/" + str(f.relative_to(REF / ref)), str(f.relative_to(REF)))
                      for f in sorted((REF / ref).rglob("*")) if f.is_file()]
        else:
            pairs.append((new, ref))
    pairs += [(f, f) for f in OVERWRITTEN]
    for new, ref in pairs:
        n, worst, bad = compare_file(RUN / new, REF / ref)
        rows.append(OrderedDict(file=ref, numbers=n, largest_relative_difference=worst, mismatches=len(bad),
                                result="FAIL" if bad else "pass", details=" | ".join(bad)))
    return rows


# --------------------------------------------------------------------------------------------------------- report
def hardware():
    cpu = "unknown"
    try:
        cpu = [l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")][0]
    except (OSError, IndexError):
        pass
    gpu = "none"
    if shutil.which("nvidia-smi"):
        rc, out = sh(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"])
        if rc == 0 and out:
            gpu = out.splitlines()[0].replace(", ", ", driver ")
    return {"cpu": cpu, "cores": int(os.environ.get("SLURM_CPUS_PER_TASK") or os.cpu_count() or 0), "gpu": gpu}


def scrub(text):
    """No personal path, user name or host name in a published file."""
    for p in sorted({str(ROOT), str(WORK), os.path.realpath(str(WORK)), str(DATA_SRC), str(DATA_SRC.parent), str(Path.home()), os.path.realpath(str(Path.home()))}, key=len, reverse=True):
        if len(p) > 1:
            text = text.replace(p, "<folder>")
    names = {os.environ.get("USER", ""), os.environ.get("LOGNAME", ""), Path.home().name, socket.gethostname(),
             socket.gethostname().split(".")[0], socket.getfqdn(), os.environ.get("SLURMD_NODENAME", ""),
             os.environ.get("SLURM_SUBMIT_HOST", ""), os.environ.get("SLURM_CLUSTER_NAME", "")}
    for n in sorted((x for x in names if len(x) > 2), key=len, reverse=True):
        text = re.sub(r"(?<![A-Za-z0-9])%s(?![A-Za-z0-9])" % re.escape(n), "<removed>", text)
    return text


def write_csv(path, rows):
    import io
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    write_atomic(path, scrub(buf.getvalue()))


def key_number(folder, table, where):
    f = folder / table
    if not f.is_file():
        return None
    with open(str(f), newline="") as g:
        hit = [r for r in csv.DictReader(g) if all(r[k] == v for k, v in where.items())]
    if len(hit) != 1:
        return None
    r = hit[0]
    return [float(r["MASE"])] if table == "ranking.csv" else [float(r[k]) for k in ("change_pct", "ci_low", "ci_high")]


def fmt_key(v):
    return "-" if v is None else "%.3f" % v[0] if len(v) == 1 else "%.1f %% [%.1f, %.1f]" % tuple(v)


def report(tests, analysis_rc, clone_bad):
    s = load_state()
    fc, tb = compare_forecasts(), compare_tables()
    write_csv(OUT / "forecast_comparison.csv", fc)
    write_csv(OUT / "table_comparison.csv", tb)
    n_all = len(fc)
    n_run = sum(r["result"] != "NOT RUN" for r in fc)
    n_ok = sum(r["result"] == "pass" for r in fc)
    wx = [r for r in fc if r["weather_input"]]
    wx_ok = sum(r["weather_input"] == "identical" for r in wx)
    hist_ok = sum(r["history_scale"] == "identical" for r in fc)
    t_ok = sum(r["result"] == "pass" for r in tb)
    numbers = sum(r["numbers"] for r in tb)
    tests_ok = tests["failed"] == 0 and tests["passed"] > 0
    parts = [tests_ok, n_ok == n_all, wx_ok == len(wx) and hist_ok == n_run and n_run == n_all, t_ok == len(tb) and analysis_rc == 0,
             not clone_bad]
    pf = lambda ok: "pass" if ok else "**FAIL**"                                                    # noqa: E731
    hw, v = s["hardware"], s["versions"]
    a, b = v[".venv"], v[".tabpfn35_venv"]
    ver = lambda i, names: ", ".join("%s %s" % (n, i["have"].get(n)) for n in names)                # noqa: E731
    L = ["# Verification report"]
    if REHEARSAL:
        L += ["", "**REHEARSAL. Test of the script on another machine. Not a verification.**"]
    L += ["", "Repository `tabpfn-ts-bike-demand` (DOI, all versions: 10.5281/zenodo.23617423), commit `%s`." % s["commit"],
          "Date: %s (UTC). Script: `verification/verify_reproduction.py`; its tolerances are part of this commit and were fixed "
          "before the run." % time.strftime("%d %B %Y", time.gmtime()), "",
          "## Result", "",
          "**%s**" % ("All checks passed." if all(parts) else "%d of 5 checks passed. Every deviation is listed below." % sum(parts)), "",
          "| Check | Result | |", "|---|---|---|",
          "| Unit tests | %d passed, %d failed, %d skipped | %s |" % (tests["passed"], tests["failed"], tests["skipped"], pf(parts[0])),
          "| Sample forecasts within tolerance | %d of %d%s | %s |"
          % (n_ok, n_all, "" if n_run == n_all else " (%d did not run)" % (n_all - n_run), pf(parts[1])),
          "| Input of the forecasts identical (weather; scale of the history) | %d of %d; %d of %d | %s |"
          % (wx_ok, sum(r["covariates"] != "no covariates" for r in fc), hist_ok, n_all, pf(parts[2])),
          "| Tables and statistics rebuilt from the shipped results | %d of %d files, %s numbers compared | %s |"
          % (t_ok, len(tb), format(numbers, ","), pf(parts[3])),
          "| Repository unchanged after the run (`git status`; no visibility in it) | %s | %s |"
          % ("no changed file" if not clone_bad else "%d changed: %s" % (len(clone_bad), "; ".join(clone_bad[:5])), pf(parts[4])), "",
          "## Environment", "",
          "- Git clone of the repository without changed files, with two environments from `requirements.txt` (%d packages, installed %s) and "
          "`requirements-tabpfn35.txt` (%d packages, installed %s). All installed versions equal the required ones."
          % (a["want"], a["created"], b["want"], b["created"]),
          "- Hardware: %s, %d cores used; GPU: %s." % (hw["cpu"], hw["cores"], hw["gpu"]),
          "- Main environment: Python %s, %s." % (a["python"], ver(a, ["numpy", "pandas", "statsmodels", "pmdarima", "prophet",
                                                                      "neuralprophet", "xgboost", "torch"])),
          "- TabPFN-TS: Python %s, %s; weights `%s`." % (b["python"], ver(b, ["numpy", "torch", "tabpfn", "tabpfn-time-series"]), CHECKPOINT),
          "- Data: the published files. Visibility is not published (licence); this one column was added from the authors' "
          "files, whose other columns are identical to the published ones (largest difference %.0e). It was used only in a private working copy outside the "
          "repository and deleted there after the run." % s["data_worst"], "",
          "## Tolerances (fixed before the run)", ""]
    L += ["- **%s.** %s" % x for x in TOL_REASONS]
    L += ["", "## Sample forecasts", "",
          "Three fixed windows (early March, early July, end of October 2025) for each of 3 cities and 4 horizons (6, 24, 48, "
          "168 h): 36 forecasts per row, repetition 0 (seed 42), published tuning files. Each forecast is compared with the "
          "published one of the same model, city, horizon, scenario, window and seed. MASE: mean of the 36 forecasts, for "
          "orientation; the test is on every single forecast.", "",
          "| Model | Covariates | MASE published | MASE rerun | Difference | Largest single difference | Within tolerance | |",
          "|---|---|---|---|---|---|---|---|"]
    groups = OrderedDict()
    for r in fc:
        groups.setdefault((r["model"], r["covariates"]), []).append(r)
    order = {l: i for i, l in enumerate(SCENARIO_LABEL.values())}
    names = list(OrderedDict((m[2], 0) for m in MODELS))
    for (m, c), g in sorted(groups.items(), key=lambda kv: (names.index(kv[0][0]), order[kv[0][1]])):
        done = [r for r in g if r["result"] != "NOT RUN"]
        ok = sum(r["result"] == "pass" for r in g)
        if done:
            x, y = [sum(r[k] for r in done) / len(done) for k in ("MASE_published", "MASE_rerun")]
            cells = "%.4f | %.4f | %+.2f %% | %.2g %%" % (x, y, 100 * (y / x - 1), max(abs(r["difference_pct"]) for r in done))
        else:
            cells = "- | - | - | -"
        L.append("| %s | %s | %s | %d of %d | %s |" % (m, c, cells, ok, len(g), pf(ok == len(g))))
    bad = [r for r in fc if r["result"] == "FAIL"]
    if bad:
        L += ["", "Forecasts outside the tolerance (%d):" % len(bad), ""]
        lines = OrderedDict()
        for r in bad:
            lines.setdefault("%s, %s" % (r["model"], r["covariates"]), []).append(
                "%s %d h window %d (MAE %.4g, published %.4g, %+.1f %%)" % (r["city"], r["horizon_h"], r["window"], r["MAE_rerun"],
                                                                          r["MAE_published"], r["difference_pct"]))
        L += ["- %s: %s" % (k, "; ".join(x)) for k, x in lines.items()]
    lost = [r for r in fc if r["result"] == "NOT RUN"]
    if lost:
        L += ["", "Forecasts that did not run (%d):" % len(lost), ""]
        lines = OrderedDict()
        for r in lost:
            k = ("%s, %s" % (r["model"], r["covariates"]), r["note"].splitlines()[0][:160])
            lines[k] = lines.get(k, 0) + 1
        L += ["- %s: %d (%s)" % (k[0], n, k[1]) for k, n in lines.items()]
    odd = [r for r in fc if "DIFFERENT" in (r["weather_input"], r["history_scale"])]
    if odd:
        L += ["", "Forecasts with a different input (%d): see `forecast_comparison.csv`, columns weather_input and history_scale." % len(odd)]
    L += ["", "## Main results of the paper, rebuilt from the shipped results", "",
          "`analysis/run_all.sh` (10,000 bootstrap resamples). Differences in %, negative = lower MASE of the first; [95 % confidence interval].", "",
          "| Number | Published | Rebuilt | Largest difference | |", "|---|---|---|---|---|"]
    for lab, table, where in KEY_NUMBERS:
        x = key_number(REF / "results/paper/tables", table, where)
        y = key_number(RUN / "paper_check/tables", table, where)
        ok = x is not None and y is not None and all(abs(p - q) <= TOL_TABLE * max(abs(p), abs(q)) for p, q in zip(x, y))
        L.append("| %s | %s | %s | %s | %s |" % (lab, fmt_key(x), fmt_key(y), "-" if not (x and y) else
                                                 "%.0e" % max(abs(p - q) for p, q in zip(x, y)), pf(ok)))
    L += ["", "All %d rebuilt files (tables, LaTeX rows, figure numbers, bootstrap checks, runtimes, tuned settings, data numbers, "
          "validation of the simulated weather errors): %d equal to the reference copies within the tolerance; largest relative "
          "difference %.0e." % (len(tb), t_ok, max(r["largest_relative_difference"] for r in tb))]
    if analysis_rc != 0:
        L.append("`analysis/run_all.sh` stopped with an error (exit code %s)." % analysis_rc)
    for r in tb:
        if r["result"] != "pass":
            first = r["details"].split(" | ")
            L.append("- `%s`: %d mismatches: %s%s" % (r["file"], r["mismatches"], "; ".join(first[:3]), " ..." if len(first) > 3 else ""))
    L += ["", "## Not repeated", "",
          "- The tuning. The published tuning files were used.",
          "- The full set of forecasts: 6,162 windows per model and scenario, repetitions 1 and 2, weather-only variants, simulated "
          "errors x1.5 and x2, the appendix models (TabPFN-2.5, released calendar encoding). The tables were rebuilt from the "
          "shipped results of all these runs.",
          "- The construction of the data files, the weather-error calibration and the runtime measurement; the list of failed fits "
          "(needs all hourly forecasts).",
          "", "Every single comparison: `forecast_comparison.csv` (%d forecasts), `table_comparison.csv` (%d files, all mismatches)." % (n_all, len(tb))]
    write_atomic(OUT / "verification_report.md", scrub("\n".join(L) + "\n"))
    return all(parts), n_ok, n_run, n_all, t_ok, len(tb)


# ------------------------------------------------------------------------------------------------------------ job
def export(target, paths=()):
    """Copy of the committed files (git archive), without .git."""
    if (target / ".complete").exists():
        return
    if target.exists():
        shutil.rmtree(str(target))
    target.mkdir(parents=True)
    p = subprocess.Popen(["git", "-C", str(ROOT), "archive", load_state()["commit"]] + list(paths), stdout=subprocess.PIPE)
    rc = subprocess.call(["tar", "-x", "-C", str(target)], stdin=p.stdout)
    if p.wait() != 0 or rc != 0:
        raise Stop("copying the committed files failed (disk space?)")
    (target / ".complete").write_text("")


def set_visibility(vis):
    """vis given: add the column to the data files of the work copy. None: the published files again."""
    for name in DATA_FILES:
        lines = (REF / "data" / name).read_text().splitlines()
        if vis:
            lines = [lines[0] + ",visibility_km"] + [l + "," + x for l, x in zip(lines[1:], vis[name])]
        write_atomic(RUN / "data" / name, "\n".join(lines) + "\n")


def unit_tests():
    f = WORK / "tests.json"
    if f.exists():
        return json.loads(f.read_text())
    rc = logged("unit_tests", [RUN / ".venv/bin/python", "-m", "pytest", "forecasting/testing", "-q", "-p", "no:cacheprovider"],
                timeout=3600, env=clean_env(CUDA_VISIBLE_DEVICES=""))
    last = [l for l in (LOGS / "unit_tests.log").read_text().splitlines() if re.search(r"\d+ (passed|failed|error)", l)]
    count = lambda w: sum(int(x) for x in re.findall(r"(\d+) %s" % w, last[-1])) if last else 0      # noqa: E731
    t = dict(passed=count("passed"), failed=count("failed") + count("error"), skipped=count("skipped"))
    if rc != 0 and t["failed"] == 0:
        t["failed"] = 1                           # pytest itself stopped
    write_atomic(f, json.dumps(t))
    return t


def rebuild_tables():
    f = WORK / "analysis_rc.json"
    if f.exists():
        return json.loads(f.read_text())
    old = 946684800                               # 1 January 2000: marks the files that are not rebuilt yet
    for name in OVERWRITTEN:                      # (not deleted: data_numbers.py reads one of them before it is rebuilt)
        shutil.copyfile(str(REF / name), str(RUN / name))
        os.utime(str(RUN / name), (old, old))
    if (RUN / "paper_check").exists():
        shutil.rmtree(str(RUN / "paper_check"))
    rc = logged("run_all", ["bash", "analysis/run_all.sh", "results", "paper_check"], timeout=2 * 3600,
                env=clean_env(PYTHON=str(RUN / ".venv/bin/python"), CUDA_VISIBLE_DEVICES=""))
    for name in OVERWRITTEN:                      # an old copy must not count as rebuilt
        if (RUN / name).exists() and (RUN / name).stat().st_mtime <= old:
            (RUN / name).unlink()
    if rc == 0:
        write_atomic(f, "0")
    return rc


FINISHED = {True: "FINISHED, ALL CHECKS PASSED. Report: verification/verification_report.md",
            False: "FINISHED, NOT ALL CHECKS PASSED. See the report: verification/verification_report.md"}


def job():
    """The checks and the report. True if every check passed."""
    signal.signal(signal.SIGTERM, on_stop_signal)
    check_work_folder()
    say("Job started%s" % (" (rehearsal)" if REHEARSAL else ""))
    commit = check_repository()
    s = load_state()
    if (s["commit"], s["script"]) != (commit, script_sha(SCRIPT.read_bytes())):
        raise Stop("The repository changed after the job was submitted. Use the same command again.")
    check_disk()
    versions = check_versions()
    say("OK  disk space and package versions")
    export(REF, ["results", "data"])
    export(RUN)
    for v in (VENV, VENV35):
        link = RUN / v.name
        if not link.exists():
            link.symlink_to(v)
    TMP.mkdir(mode=0o700, exist_ok=True)
    vis, worst = compare_data()
    say("OK  data: visibility taken, all other columns identical")
    save_state(versions=versions, data_worst=worst, hardware=hardware())
    gpu_ok = True
    try:
        check_tabpfn()
    except Stop as e:
        gpu_ok = False
        for l in str(e).splitlines():
            say("PROBLEM  " + l)
        say("PROBLEM  TabPFN-TS is left out for now, the other models run. Fix it, wait for the end, use the same command again.")
    say("First checks finished. Everything else runs without you.")
    set_visibility(None)
    tests = unit_tests()
    say("%s  unit tests: %d passed, %d failed, %d skipped" % ("OK" if not tests["failed"] else "PROBLEM", tests["passed"], tests["failed"], tests["skipped"]))
    try:
        TMP.mkdir(mode=0o700, exist_ok=True)
        set_visibility(vis)
        run_forecasts(gpu_ok)
        say("Forecasts finished. Rebuilding tables and statistics")
        rc = rebuild_tables()
        say("%s  analysis/run_all.sh" % ("OK" if rc == 0 else "PROBLEM"))
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        delete_visibility()
        say("OK  visibility deleted from the working copy")
    clone_bad = check_clone_clean()
    say("OK  git status of the repository: no changed data file" if not clone_bad else
        "PROBLEM  git status of the repository:\n  " + "\n  ".join(clone_bad))
    passed, n_ok, n_run, n_all, t_ok, t_all = report(tests, rc, clone_bad)
    say("Forecasts: %d of %d within tolerance. Tables: %d of %d files equal." % (n_ok, n_all, t_ok, t_all))
    if n_run == n_all and rc == 0 and not clone_bad:
        save_state(finished=True, passed=passed)
        say(FINISHED[passed])
    else:
        say("INCOMPLETE%s: %d forecasts did not run%s. Use the same command again; it repeats only these. Report so far: "
            "verification/verification_report.md" % (" (changed files in the repository, see above)" if clone_bad else "", n_all - n_run, "" if rc == 0 else ", run_all.sh stopped (logs/run_all.log)"))
        passed = False
    return passed


def main():
    if sys.version_info < (3, 6):
        sys.exit("Python 3.6 or newer is needed.")
    os.umask(0o077)
    mode = sys.argv[1] if len(sys.argv) > 1 else "submit"
    if mode not in ("submit", "job", "worker"):
        sys.exit(__doc__)
    if mode == "worker":
        return forecast_worker([tuple(u) for u in json.loads(sys.argv[2])])
    try:
        if {"submit": submit, "job": job}[mode]() is False:
            sys.exit(1)
    except Stop as e:
        for l in ("STOPPED: " + str(e)).splitlines():
            say(l)
        sys.exit(1)
    except Exception as e:
        say("STOPPED: unexpected error, %s: %s. The same command continues." % (type(e).__name__, e))
        raise


if __name__ == "__main__":
    main()
