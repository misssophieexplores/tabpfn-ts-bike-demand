"""
forecasting/servers/run_tabpfn3_server.py: persistent TabPFN-3.5 server.

Never call directly: started by the forecasters in models/tabpfn3_model.py, with the Python of
.tabpfn35_venv (tabpfn-time-series 1.4.0, tabpfn 10.0.0).

TabPFN-3.5 (the checkpoint that tabpfn-time-series 1.4.0 pins) as a plain tabular regressor on a
feature table that the client has already built: the same table as XGBoost-TS
(models/ts_features.featurize). The regressor is called as the library's local worker calls it
(fit, predict(output_type="main"), median).

Protocol: see models/ext_server.py.
Input .npz: X (context rows first, then the forecast rows), y (NaN for the forecast rows).
Output .npy: the point forecast (horizon values).
"""
import os
import sys
from importlib import metadata
from pathlib import Path

os.environ.setdefault("TABPFN_ALLOW_CPU_LARGE_DATASET", "1")

import numpy as np


def _ver(package: str) -> str:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return "unknown"


def load_model_config() -> dict:
    """Model configuration: the checkpoint that tabpfn-time-series pins (TabPFN-3.5),
    resolved and downloaded exactly as the library's local mode does."""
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


def run_inference(cfg, in_path, out_path):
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


def free_gpu_memory():
    """Return the GPU memory cached by PyTorch to the driver after every forecast. Several model processes
    (servers of other models, TabPFN-2.5 in the main process) share ONE GPU in a job; PyTorch keeps its peak
    memory cached, so a model that ran first would otherwise starve the next ones (out of memory).
    Does not change any forecast."""
    try:
        import gc
        import torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def main():
    try:
        import torch
        torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", torch.get_num_threads())))
    except Exception:
        pass
    versions = "|".join(f"{p}={_ver(p)}" for p in ("tabpfn-time-series", "tabpfn", "torch"))
    cfg = load_model_config()
    import tabpfn_time_series.defaults as dflt
    print(f"READY|{versions}|model=TabPFN-{getattr(dflt, 'TABPFN_MODEL_VERSION', '?')}|mode=table"
          f"|ckpt={Path(str(cfg.get('model_path'))).name}", flush=True)

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        in_path, out_path = line.split("|", 1)
        try:
            run_inference(cfg, in_path, out_path)
            print(f"OK|{out_path}", flush=True)
        except Exception as e:
            print(f"ERROR|{type(e).__name__}: {e}".replace("\n", " "), flush=True)
        finally:
            free_gpu_memory()


if __name__ == "__main__":
    main()
