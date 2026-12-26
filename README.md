# TabPFN-TS bike-sharing demand forecasting

Code, data and results of *A Pretrained Foundation Model for Weather-Aware Bike-Sharing Demand Forecasting and Operational Decision Support* (Dächer and Bação, under review). DOI of all versions: https://doi.org/10.5281/zenodo.23617423

## Tables and figures from the saved results

This needs Python 3.11 and takes a few minutes, without a GPU or key.

**Note:** the script overwrites `results/data_numbers/` and, in `results/paper/`, `effort.csv` and the `*_rows.tex` files.

```bash
python -m venv .venv_analysis
.venv_analysis/bin/pip install -r requirements-analysis.txt
PYTHON=.venv_analysis/bin/python bash analysis/run_all.sh results paper_check
```

The new outputs are in `paper_check/`. Compare them with `results/paper/`.

The script skips the comparison of simulated and real weather errors, because that needs visibility. The saved outputs are in `results/weather_validation/`.

## New forecasts

Instructions: [docs/USAGE.md](docs/USAGE.md). Repeating all runs takes several weeks. What you need depends on the model:

- **TabPFN-TS:** a licence and tokens from Prior Labs. A GPU is recommended.
- **Every model with weather data:** a Visual Crossing key, because the visibility data may not be redistributed.
- **All other models:** only a CPU.

## Folders

| Path | Content |
|---|---|
| `data/` | hourly data of the three cities, without visibility; sources in [data/SOURCES.md](data/SOURCES.md) |
| `forecasting/` | models, experiment runner, tuning, simulated weather forecast errors, tests |
| `analysis/` | scripts for the tables and figures |
| `results/` | results per forecast window, tuned settings, reference outputs ([results/paper/](results/paper/README.md)) |
| `slurm/` | setup of the TabPFN-TS environment |
| `verification/` | repeats a sample of the forecasts and compares them with `results/` ([docs/USAGE.md](docs/USAGE.md)) |

## Licence

Code: MIT ([LICENSE](LICENSE)). Data and model weights: terms of their sources ([data/SOURCES.md](data/SOURCES.md)).
