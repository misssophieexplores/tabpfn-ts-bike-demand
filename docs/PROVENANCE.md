# Where the results come from

- **Code.** The runs were made in a development repository that is not public. Most result and tuning files carry
  `git_dirty: true`: that checkout had uncommitted changes, and the flag does not say which.
- **Rerun in 2.1.0.** Part of the ARIMA, SARIMAX and Prophet runs of 2.0.0 came from a second machine, and these fits
  depend on the machine. 95,706 windows were repeated on the cluster with the same tuned settings. Their rows carry
  the code ID `code:10cfaa14c0a33e44`. The seasonal naive forecasts of the second machine were kept.
- **Code ID of 2.1.0:** `code:a29bc3456cfc4aa6` (`python forecasting/provenance.py`). Compared with the one above, unused models,
  settings and earlier data were removed, the default settings are now those of the runs, and comments and weather
  validation scripts changed; the forecasting algorithms did not.

## Checks

- Repeat of 720 windows with the code of the rerun: 705 matched within the tolerances. The rerun replaced 198 of the saved
  windows, including the 15 that did not match; all 198 equal the values of the check. Both used the same cluster.
- On another CPU (AMD EPYC 9V74, Python 3.12): 36 of 36 seasonal naive and 31 of 36 ARIMA windows matched. Five
  ARIMA windows for Washington differ by more than 1 % (at most 21.58 %), cause unknown.
- The tuning was not repeated.

To repeat the first check on a SLURM cluster, use a Git clone (not a ZIP), both environments of
[USAGE.md](USAGE.md) and a folder with the three data files including visibility:

```bash
VERIFY_DATA=/absolute/path/to/data_with_visibility python3 verification/verify_reproduction.py
```

Set the SLURM options at the top of the script first.
