"""
Training loss of the learned models, set with the environment variable TRAIN_LOSS.

  TRAIN_LOSS=mae (revision this study, set by slurm/tune.sh and slurm/run_experiments.sh): every XGBoost model
      (recursive, direct, XGBoost-TS) trains with absolute error (objective reg:absoluteerror) and stops
      early on the MAE of the early-stopping rows; NeuralProphet trains with the MAE loss. The point
      forecast is then the median, like TabPFN-TS's (its median output), which is what MASE and MAE reward.
  unset / TRAIN_LOSS=default: squared error for XGBoost (early stopping on RMSE) and NeuralProphet's own
      default loss, as in the original submission and in another study.
LightGBM searches its objective in tuning (tune_lightgbm.OBJECTIVES) and is not affected.
Prophet, ARIMA and SARIMAX have a Gaussian likelihood and no choice of loss.
"""
import os

_XGB = {"mae": ("reg:absoluteerror", "mae"), "default": ("reg:squarederror", "rmse")}


def train_loss() -> str:
    v = (os.environ.get("TRAIN_LOSS") or "default").strip().lower()
    if v not in _XGB:
        raise ValueError(f"TRAIN_LOSS must be 'mae' or 'default', not {v!r}")
    return v


def xgb_objective() -> str:
    return _XGB[train_loss()][0]


def xgb_loss_params() -> dict:
    """{'objective', 'eval_metric'} of every XGBoost model and its tuning."""
    obj, metric = _XGB[train_loss()]
    return {"objective": obj, "eval_metric": metric}


def neuralprophet_loss_kwargs() -> dict:
    """Extra NeuralProphet() arguments: {'loss_func': 'MAE'} with TRAIN_LOSS=mae, else none (its default)."""
    return {"loss_func": "MAE"} if train_loss() == "mae" else {}
