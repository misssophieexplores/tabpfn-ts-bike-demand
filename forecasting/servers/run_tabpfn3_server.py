"""
forecasting/servers/run_tabpfn3_server.py — Persistent TabPFN-3 server.

Never call directly: managed by the forecasters in tabpfn3_model.py. The TabPFN-TS of the paper is the
variant "table" below (.tabpfn35_venv: tabpfn-time-series 1.4.0, tabpfn 10.0.0). The TabPFN-3 variant
(not used in the paper) runs with .tabpfn3_venv (tabpfn-time-series 1.1.0, tabpfn >= 8).

It is the TabPFN-TS pipeline of the main environment (TabPFNTSPipeline,
local mode, point forecast = median, features = running index, calendar,
automatic seasonality), with the TabPFN-3 time-series checkpoint
(models/ext_settings.TABPFN3_CKPT) instead of TabPFN v2.5. Zero-shot, no tuning.

Variant TabPFN-3.5 (argument --version 3.5, run with .tabpfn35_venv: tabpfn-time-series 1.4.0):
the library's own defaults, which pin TabPFN-3.5; --calfix replaces the library's calendar feature
by the corrected one (models/calendar_fix.FixedCalendarFeature), everything else unchanged.

Variant "table" (--version 3.5 --table, the TabPFN-TS of this paper): TabPFN-3.5 (the checkpoint that
tabpfn-time-series 1.4.0 pins) as a plain tabular regressor on a feature table that the client has
already built: the SAME table that Kumo-TS and LGBM-TS get (models/ts_features.featurize). The regressor
is called as the library's local worker calls it (fit, predict(output_type="main"), median). Input .npz:
X (context rows first, then the forecast rows), y (NaN for the forecast rows), as for the Kumo server.

Protocol: see models/ext_server.py.
Input .npz (pipeline variants):
    ts_ctx   int64   context timestamps (ns)
    y        float   context target
    X_ctx    float   (n_ctx, k) covariates of the context (k = 0 without weather)
    ts_fut   int64   forecast timestamps (ns)
    X_fut    float   (horizon, k) covariates of the forecast hours
    cols     str     covariate names (k)
Output .npy: the point forecast (horizon values).
"""
import os
import sys
from importlib import metadata
from pathlib import Path

os.environ.setdefault("TABPFN_ALLOW_CPU_LARGE_DATASET", "1")

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent.parent      # forecasting/
sys.path.insert(0, str(HERE))
from models.ext_settings import TABPFN3_CACHE_DIR, TABPFN3_CKPT, TABPFN3_MAX_CONTEXT  # noqa: E402

ITEM = "series_1"


def _ver(package: str) -> str:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return "unknown"


def checkpoint_path() -> str:
    """Local copy in <repo>/.tabpfn3_cache if present, else the file name (tabpfn finds / downloads it)."""
    local = HERE.parent / TABPFN3_CACHE_DIR / TABPFN3_CKPT
    return str(local) if local.is_file() else TABPFN3_CKPT


VERSION = sys.argv[sys.argv.index("--version") + 1] if "--version" in sys.argv else "3"
CALFIX = "--calfix" in sys.argv
TABLE = "--table" in sys.argv


def load_table_config() -> dict:
    """Model configuration of the table variant: the checkpoint that tabpfn-time-series pins (TabPFN-3.5),
    resolved and downloaded exactly as the library's local mode does."""
    if VERSION != "3.5":
        raise RuntimeError("--table needs --version 3.5")
    from tabpfn_time_series.defaults import TABPFN_DEFAULT_CONFIG, resolve_default_model_path
    from tabpfn_time_series.worker.model_adapters.tabpfn_adapter import TabPFNModelAdapter
    cfg = resolve_default_model_path(dict(TABPFN_DEFAULT_CONFIG), client=False)
    TabPFNModelAdapter._init_local_tabpfn_regressor(cfg)        # resolves the path, downloads if missing
    # the checkpoint of the paper's runs; TABPFN_ANY_CHECKPOINT=1 allows another one
    ckpt = Path(str(cfg.get("model_path"))).name
    if ckpt != "tabpfn-v3.5-20260909.safetensors" and os.environ.get("TABPFN_ANY_CHECKPOINT") != "1":
        raise RuntimeError(f"checkpoint {ckpt}, the paper used tabpfn-v3.5-20260909.safetensors "
                           f"(requirements-tabpfn35.txt; TABPFN_ANY_CHECKPOINT=1 to run anyway)")
    if os.environ.get("MODEL_SEED"):
        cfg["random_state"] = int(os.environ["MODEL_SEED"])
    return cfg


def run_table(cfg, in_path, out_path):
    from tabpfn import TabPFNRegressor
    from tabpfn_time_series.defaults import DEFAULT_QUANTILE_CONFIG
    with np.load(in_path, allow_pickle=False) as d:
        X = d["X"].astype(np.float64)
        y = d["y"].astype(np.float64)
    is_ctx = ~np.isnan(y)
    n_ctx, horizon = int(is_ctx.sum()), int((~is_ctx).sum())
    if n_ctx == 0 or horizon == 0:
        raise RuntimeError(f"need context and forecast rows, got {n_ctx} and {horizon}")
    if not (is_ctx[:n_ctx].all() and not is_ctx[n_ctx:].any()):
        raise RuntimeError("rows are not ordered context-first")
    model = TabPFNRegressor(**cfg)
    model.fit(X[:n_ctx], y[:n_ctx])
    out = model.predict(X[n_ctx:], output_type="main", quantiles=DEFAULT_QUANTILE_CONFIG)
    y_pred = np.asarray(out["median"], dtype=float).ravel()
    if len(y_pred) != horizon:
        raise RuntimeError(f"TabPFN-3.5 returned {len(y_pred)} values, expected {horizon}")
    np.save(out_path, y_pred)


def load_pipeline_35():
    """tabpfn-time-series 1.4.0 with its defaults (TabPFN-3.5 pinned, LOCAL mode, median, default
    features); --calfix: the same features with the corrected calendar feature."""
    from tabpfn_time_series import TabPFNMode, TabPFNTSPipeline
    from tabpfn_time_series.pipeline import TABPFN_TS_DEFAULT_FEATURES
    from tabpfn_time_series.features import CalendarFeature
    kw = {}
    if CALFIX:
        from models.calendar_fix import FixedCalendarFeature
        feats = [FixedCalendarFeature() if type(f) is CalendarFeature else f for f in TABPFN_TS_DEFAULT_FEATURES]
        if sum(type(f) is FixedCalendarFeature for f in feats) != 1:
            raise RuntimeError(f"calendar feature not found in {TABPFN_TS_DEFAULT_FEATURES}")
        kw["temporal_features"] = feats
    if os.environ.get("MODEL_SEED"):       # seed runs (methods review R8)
        kw["tabpfn_model_config"] = {"random_state": int(os.environ["MODEL_SEED"])}
    #: no context cut inside the library (the experiment passes the context it wants)
    return TabPFNTSPipeline(tabpfn_mode=TabPFNMode.LOCAL, tabpfn_output_selection="median",
                            max_context_length=10**9, **kw)


def load_pipeline():
    try:
        import torch
        torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", torch.get_num_threads())))
    except Exception:
        pass
    if VERSION == "3.5":
        return load_pipeline_35()
    from tabpfn_time_series import TabPFNMode, TabPFNTSPipeline

    return TabPFNTSPipeline(
        max_context_length=TABPFN3_MAX_CONTEXT,
        tabpfn_mode=TabPFNMode.LOCAL,
        tabpfn_output_selection="median",
        tabpfn_model_config={"model_path": checkpoint_path(),
                             **({"random_state": int(os.environ["MODEL_SEED"])} if os.environ.get("MODEL_SEED") else {})},
    )


def run_inference(pipeline, in_path, out_path):
    d = np.load(in_path, allow_pickle=False)
    cols = [str(c) for c in d["cols"]]
    y = d["y"].astype(float)
    if not np.all(np.isfinite(y)):
        raise ValueError("y contains NaN/inf")
    ts_ctx = pd.to_datetime(d["ts_ctx"])
    ts_fut = pd.to_datetime(d["ts_fut"])

    context_df = pd.DataFrame({"item_id": ITEM, "timestamp": ts_ctx, "target": y})
    future_df = pd.DataFrame({"item_id": ITEM, "timestamp": ts_fut})
    for i, c in enumerate(cols):
        context_df[c] = d["X_ctx"][:, i]
        future_df[c] = d["X_fut"][:, i]

    pred = pipeline.predict_df(context_df=context_df, future_df=future_df)
    y_pred = np.asarray(pred["target"].values, dtype=float)
    if len(y_pred) != len(ts_fut):
        raise RuntimeError(f"TabPFN-3 returned {len(y_pred)} values, expected {len(ts_fut)}")
    np.save(out_path, y_pred)


def free_gpu_memory():
    """Return the GPU memory cached by PyTorch to the driver after every forecast. Several model processes
    (servers of other models, TabPFN-2.5 in the main process) share ONE GPU in a job; PyTorch keeps its peak
    memory cached, so a model that ran first would otherwise starve the next ones (out of memory, run of
    15 Nov). Does not change any forecast."""
    try:
        import gc
        import torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def main():
    versions = "|".join(f"{p}={_ver(p)}" for p in ("tabpfn-time-series", "tabpfn", "torch"))
    if TABLE:
        pipeline = load_table_config()               # a configuration, not a pipeline
        import tabpfn_time_series.defaults as dflt
        print(f"READY|{versions}|model=TabPFN-{getattr(dflt, 'TABPFN_MODEL_VERSION', '?')}|mode=table"
              f"|ckpt={Path(str(pipeline.get('model_path'))).name}", flush=True)
    else:
        pipeline = load_pipeline()
    if TABLE:
        pass
    elif VERSION == "3.5":
        import tabpfn_time_series.defaults as dflt
        model = f"TabPFN-{getattr(dflt, 'TABPFN_MODEL_VERSION', '?')} (library default)"
        print(f"READY|{versions}|model={model}|calfix={CALFIX}", flush=True)
    else:
        print(f"READY|{versions}|ckpt={Path(checkpoint_path()).name}", flush=True)

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        in_path, out_path = line.split("|", 1)
        try:
            (run_table if TABLE else run_inference)(pipeline, in_path, out_path)
            print(f"OK|{out_path}", flush=True)
        except Exception as e:
            print(f"ERROR|{type(e).__name__}: {e}".replace("\n", " "), flush=True)
        finally:
            free_gpu_memory()


if __name__ == "__main__":
    main()
