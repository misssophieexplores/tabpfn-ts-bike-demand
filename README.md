# TabPFN-TS bike-sharing demand forecasting

Code, data and results of *A Pretrained Foundation Model for Weather-Aware Bike-Sharing Demand Forecasting and
Operational Decision Support* (Dächer and Bação, under review). DOI: https://doi.org/10.5281/zenodo.23617423

Releases 2.x belong to the revised paper, releases 1.x to the first submission.

## Tables and figures from the saved results

Python 3.11, a few minutes:

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
source .venv/bin/activate
bash analysis/run_all.sh results paper_check
```

New outputs go to `paper_check/`; compare them with `results/paper/`. The script also overwrites
`results/data_numbers/` and some files in `results/paper/`.

## New forecasts

See [docs/USAGE.md](docs/USAGE.md). All runs take several weeks and need a GPU and a Visual Crossing key.

## Folders

| Path | Content |
|---|---|
| `data/` | hourly data of the three cities, without visibility; sources in [data/SOURCES.md](data/SOURCES.md) |
| `forecasting/` | models, experiment runner, tuning, simulated weather forecast errors, tests |
| `analysis/` | scripts for the tables and figures |
| `results/` | results per forecast window, tuned settings, reference outputs ([results/paper/](results/paper/README.md)) |
| `slurm/` | setup of the TabPFN-TS environment |
| `verification/` | repeats a sample of the forecasts and compares them with `results/` ([docs/PROVENANCE.md](docs/PROVENANCE.md)) |

## Licence

Code: MIT ([LICENSE](LICENSE)). Data and model weights: terms of their sources ([data/SOURCES.md](data/SOURCES.md)).
