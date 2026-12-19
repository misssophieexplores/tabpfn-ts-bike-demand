# Observed weather (bike data) vs the reference of the forecast errors, 2025
(output of forecasting/weather/nwp/compare_observed_vs_reference.py)

| city | variable | mean abs. diff. observed vs reference | mean diff. | mean abs. diff., model selection only | identical hours (model selection only) | simulated forecast error, MAE 24 h |
|---|---|---|---|---|---|---|
| seoul | temperature (°C) | 0.99 | +0.43 | 0.99 | 4 % | 0.84 |
| seoul | humidity (pp) | 6.68 | -2.84 | 6.68 | 6 % | 6.33 |
| seoul | wind speed (m/s) | 0.66 | -0.44 | 0.66 | 1 % | 0.55 |
| seoul | solar radiation (W/m2) | 23.79 | +1.64 | 23.79 | 49 % | - |
| seoul | precipitation (mm/h) | 0.14 | -0.01 | 0.14 | 82 % | - |
| london | temperature (°C) | 0.85 | +0.67 | 0.89 | 5 % | 0.67 |
| london | humidity (pp) | 5.31 | -3.77 | 5.46 | 7 % | 4.36 |
| london | wind speed (m/s) | 1.01 | -0.96 | 0.96 | 0 % | 0.53 |
| london | solar radiation (W/m2) | 21.53 | +8.41 | 20.88 | 51 % | - |
| london | precipitation (mm/h) | 0.06 | +0.00 | 0.06 | 83 % | - |
| washington | temperature (°C) | 0.98 | -0.34 | 0.93 | 4 % | 0.97 |
| washington | humidity (pp) | 6.13 | -1.52 | 5.94 | 7 % | 6.43 |
| washington | wind speed (m/s) | 0.53 | +0.00 | 0.51 | 1 % | 0.64 |
| washington | solar radiation (W/m2) | 25.00 | -1.06 | 25.45 | 50 % | - |
| washington | precipitation (mm/h) | 0.15 | +0.02 | 0.15 | 82 % | - |
