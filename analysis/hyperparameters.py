"""Rows of Tables hyperparameters_stat and hyperparameters_xgb : tuned settings per model,
covariate set, horizon and city, read from the tuning files the evaluation used (results/paper/tuning/,
newest file per model, city, covariate set and horizon).

    python analysis/hyperparameters.py
    # -> results/paper/hyperparameters_stat_rows.tex, hyperparameters_xgb_rows.tex

XGBoost cells: lags / trees / learning rate / max depth (XGBoost-TS without lags).

Cells: ARIMA (p,d,q), c = with constant; SARIMAX (p,d,q)(P,D,Q)_24, c = with constant;
Prophet changepoint prior / seasonality prior / mode (m multiplicative, a additive);
NeuralProphet lags / learning rate.
"""
import json
from pathlib import Path

DIR = Path(__file__).resolve().parent.parent / "results" / "paper"
# tuning files: results/paper/tuning (working repository) or results/tuning (publication copy)
TUNING = DIR / "tuning" if (DIR / "tuning").is_dir() else DIR.parent / "tuning"
CITIES = ("seoul", "london", "washington")
ROWS = [("ARIMA", "arima", ""), ("SARIMAX", "sarimax", "_clean_only"), ("SARIMAX\\_NC", "sarimax", "_no_weather"),
        ("SARIMAX\\_WO", "sarimax", "_weather_only"), ("Prophet", "prophet", "_clean_only"),
        ("Prophet\\_NC", "prophet", ""), ("Prophet\\_WO", "prophet", "_weather_only"),
        ("Neural\\-Prophet", "neuralprophet", "_clean_only"), ("Neural\\-Prophet\\_NC", "neuralprophet", "_no_weather"),
        ("Neural\\-Prophet\\_WO", "neuralprophet", "_weather_only")]
XGB_ROWS = [("XGBoost", "xgboost_direct", "_clean_only"), ("XGBoost\\_WO", "xgboost_direct", "_weather_only"),
            ("XGBoost\\_NC", "xgboost_direct", "_no_weather"), ("XGBoost-TS", "xgboost_ts_calfix", "_clean_only"),
            ("XGBoost-TS\\_WO", "xgboost_ts_calfix", "_weather_only"),
            ("XGBoost-TS\\_NC", "xgboost_ts_calfix", "_no_weather")]


def g(v):
    return f"{v:#.3g}"


def cell(fam, d):
    if fam == "arima":
        o = d["order"]
        return rf"\(({o[0]},{o[1]},{o[2]})\), " + ("c" if d.get("with_intercept") else "--")
    if fam == "sarimax":
        o, s = d["order"], d["seasonal_order"]
        return rf"\(({o[0]},{o[1]},{o[2]})({s[0]},{s[1]},{s[2]})_{{24}}\), " + ("c" if d.get("with_intercept") else "--")
    if fam == "prophet":
        p = d["prophet_params"]
        return (f"{g(p['changepoint_prior_scale'])} / {g(p['seasonality_prior_scale'])} / "
                + ("m" if p["seasonality_mode"] == "multiplicative" else "a"))
    if fam == "neuralprophet":
        return f"{d['n_lags']} / {g(d['neuralprophet_params']['learning_rate'])}"
    x = d["xgb_params"]
    core = f"{x['n_estimators']} / {x['learning_rate']:.3f} / {x['max_depth']}"
    return core if fam == "xgboost_ts_calfix" else f"{d['n_lags']} / {core}"


def rows(table, out_name):
    out = []
    for name, fam, sc in table:
        for i, h in enumerate((6, 24, 48, 168)):
            cells = []
            for c in CITIES:
                # the 24-h searches of the statistical models ran before the per-horizon tuning: no _h24 tag
                tag = f"h{h}_2" if (h != 24 or fam.startswith("xgboost")) else "2"
                f = sorted(TUNING.glob(f"{fam}_best_params_{c}_2024_2025{sc}_2184_{tag}*.json"))
                if not f:
                    raise SystemExit(f"no tuning file for {fam}{sc} {c} {h} h")
                cells.append(cell(fam, json.loads(f[-1].read_text())))
            out.append(f"{name if i == 0 else ''} & {h} & " + " & ".join(cells) + r" \\")
        out.append(r"\midrule")
    text = "\n".join(out[:-1]) + "\n"
    (DIR / out_name).write_text(text)
    print(text + f"Written {DIR / out_name}")


def main():
    rows(ROWS, "hyperparameters_stat_rows.tex")
    rows(XGB_ROWS, "hyperparameters_xgb_rows.tex")


if __name__ == "__main__":
    main()
