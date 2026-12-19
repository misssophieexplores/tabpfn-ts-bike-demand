# Simulated vs real weather forecast errors (evaluation year 2025)

Simulated: 168-h test windows of 2025, seeds [42, 1106911446, 1145620942]. Real: ECMWF runs of 2025 (temperature, humidity, wind) and the calibration statistics (solar, precipitation, visibility). Temperature, humidity and wind replay real errors, so agreement there is expected by construction.


## seoul_2024_2025 (730 real runs of 2025; 52 windows x 3 seeds)

| variable | lead h | MAE sim | MAE real (bias removed) | MAE real (raw) | mean real (raw) | Wasserstein sim vs real | lag-1 corr sim / real |
|---|---|---|---|---|---|---|---|
| dT (°C) | 1-6 | 0.96 | 1.05 | 1.13 | +0.62 | 0.10 | 0.93 / 0.93 |
| dT (°C) | 7-24 | 0.81 | 0.90 | 0.92 | +0.33 | 0.11 | 0.85 / 0.90 |
| dT (°C) | 25-48 | 0.98 | 1.05 | 1.07 | +0.26 | 0.13 | 0.91 / 0.92 |
| dT (°C) | 49-168 | 1.33 | 1.46 | 1.49 | +0.35 | 0.13 | 0.96 / 0.96 |
| dRH (%-pts) | 1-6 | 5.56 | 6.70 | 7.12 | -3.07 | 1.22 | 0.93 / 0.92 |
| dRH (%-pts) | 7-24 | 5.65 | 5.87 | 6.23 | -3.27 | 0.97 | 0.86 / 0.90 |
| dRH (%-pts) | 25-48 | 6.39 | 6.49 | 6.89 | -3.48 | 0.60 | 0.90 / 0.91 |
| dRH (%-pts) | 49-168 | 7.88 | 8.81 | 9.12 | -3.18 | 0.99 | 0.94 / 0.95 |
| dWS (m/s) | 1-6 | 0.44 | 0.52 | 0.71 | -0.57 | 0.08 | 0.60 / 0.71 |
| dWS (m/s) | 7-24 | 0.51 | 0.53 | 0.64 | -0.37 | 0.03 | 0.58 / 0.66 |
| dWS (m/s) | 25-48 | 0.54 | 0.59 | 0.70 | -0.41 | 0.05 | 0.69 / 0.72 |
| dWS (m/s) | 49-168 | 0.72 | 0.78 | 0.88 | -0.45 | 0.08 | 0.85 / 0.86 |

| check | lead h | simulated | real (calibration) |
|---|---|---|---|
| solar, relative MAE (daylight) | 1-6 | night only | 0.14 |
| precipitation, missed wet hours | 1-6 | 33% | 29% |
| precipitation, false wet hours | 1-6 | 22% | 28% |
| corr(temperature, humidity errors) | 1-6 | -0.69 | -0.66 |
| solar, relative MAE (daylight) | 7-24 | 0.14 | 0.16 |
| precipitation, missed wet hours | 7-24 | 32% | 30% |
| precipitation, false wet hours | 7-24 | 36% | 27% |
| corr(temperature, humidity errors) | 7-24 | -0.68 | -0.69 |
| solar, relative MAE (daylight) | 25-48 | 0.17 | 0.17 |
| precipitation, missed wet hours | 25-48 | 42% | 36% |
| precipitation, false wet hours | 25-48 | 36% | 30% |
| corr(temperature, humidity errors) | 25-48 | -0.68 | -0.63 |
| solar, relative MAE (daylight) | 49-168 | 0.24 | 0.24 |
| precipitation, missed wet hours | 49-168 | 49% | 50% |
| precipitation, false wet hours | 49-168 | 49% | 44% |
| corr(temperature, humidity errors) | 49-168 | -0.40 | -0.41 |
| visibility, SD of log error below the cap | all | 0.76 | 0.88 |

## london_2024_2025 (719 real runs of 2025; 52 windows x 3 seeds)

| variable | lead h | MAE sim | MAE real (bias removed) | MAE real (raw) | mean real (raw) | Wasserstein sim vs real | lag-1 corr sim / real |
|---|---|---|---|---|---|---|---|
| dT (°C) | 1-6 | 0.61 | 0.73 | 0.78 | +0.45 | 0.15 | 0.93 / 0.90 |
| dT (°C) | 7-24 | 0.59 | 0.68 | 0.73 | +0.42 | 0.12 | 0.85 / 0.89 |
| dT (°C) | 25-48 | 0.70 | 0.75 | 0.79 | +0.38 | 0.09 | 0.88 / 0.89 |
| dT (°C) | 49-168 | 1.29 | 1.24 | 1.26 | +0.27 | 0.07 | 0.97 / 0.96 |
| dRH (%-pts) | 1-6 | 2.88 | 4.60 | 4.67 | -2.36 | 1.72 | 0.88 / 0.89 |
| dRH (%-pts) | 7-24 | 3.89 | 4.54 | 4.63 | -2.28 | 0.77 | 0.85 / 0.89 |
| dRH (%-pts) | 25-48 | 4.44 | 4.90 | 4.96 | -2.03 | 0.63 | 0.89 / 0.89 |
| dRH (%-pts) | 49-168 | 6.05 | 6.74 | 6.82 | -1.84 | 0.70 | 0.94 / 0.94 |
| dWS (m/s) | 1-6 | 0.40 | 0.45 | 0.84 | -0.79 | 0.10 | 0.70 / 0.70 |
| dWS (m/s) | 7-24 | 0.52 | 0.52 | 0.87 | -0.78 | 0.04 | 0.67 / 0.73 |
| dWS (m/s) | 25-48 | 0.59 | 0.58 | 0.91 | -0.80 | 0.02 | 0.76 / 0.78 |
| dWS (m/s) | 49-168 | 0.95 | 1.01 | 1.23 | -0.81 | 0.07 | 0.92 / 0.94 |

| check | lead h | simulated | real (calibration) |
|---|---|---|---|
| solar, relative MAE (daylight) | 1-6 | night only | 0.18 |
| precipitation, missed wet hours | 1-6 | 16% | 36% |
| precipitation, false wet hours | 1-6 | 42% | 27% |
| corr(temperature, humidity errors) | 1-6 | -0.46 | -0.74 |
| solar, relative MAE (daylight) | 7-24 | 0.16 | 0.17 |
| precipitation, missed wet hours | 7-24 | 38% | 38% |
| precipitation, false wet hours | 7-24 | 39% | 29% |
| corr(temperature, humidity errors) | 7-24 | -0.69 | -0.71 |
| solar, relative MAE (daylight) | 25-48 | 0.19 | 0.20 |
| precipitation, missed wet hours | 25-48 | 42% | 41% |
| precipitation, false wet hours | 25-48 | 43% | 33% |
| corr(temperature, humidity errors) | 25-48 | -0.66 | -0.69 |
| solar, relative MAE (daylight) | 49-168 | 0.25 | 0.28 |
| precipitation, missed wet hours | 49-168 | 57% | 60% |
| precipitation, false wet hours | 49-168 | 59% | 53% |
| corr(temperature, humidity errors) | 49-168 | -0.24 | -0.38 |
| visibility, SD of log error below the cap | all | 0.82 | 0.94 |

## washington_2024_2025 (719 real runs of 2025; 52 windows x 3 seeds)

| variable | lead h | MAE sim | MAE real (bias removed) | MAE real (raw) | mean real (raw) | Wasserstein sim vs real | lag-1 corr sim / real |
|---|---|---|---|---|---|---|---|
| dT (°C) | 1-6 | 0.79 | 0.93 | 0.93 | +0.03 | 0.17 | 0.91 / 0.88 |
| dT (°C) | 7-24 | 0.85 | 0.98 | 0.98 | -0.04 | 0.18 | 0.87 / 0.89 |
| dT (°C) | 25-48 | 1.01 | 1.14 | 1.14 | -0.09 | 0.13 | 0.90 / 0.91 |
| dT (°C) | 49-168 | 1.57 | 1.80 | 1.80 | -0.07 | 0.23 | 0.96 / 0.97 |
| dRH (%-pts) | 1-6 | 5.33 | 5.92 | 6.02 | -1.28 | 1.01 | 0.92 / 0.89 |
| dRH (%-pts) | 7-24 | 5.34 | 6.31 | 6.54 | -2.29 | 1.28 | 0.87 / 0.89 |
| dRH (%-pts) | 25-48 | 5.81 | 7.04 | 7.15 | -2.25 | 1.30 | 0.89 / 0.91 |
| dRH (%-pts) | 49-168 | 7.78 | 9.74 | 9.78 | -2.19 | 2.06 | 0.94 / 0.95 |
| dWS (m/s) | 1-6 | 0.47 | 0.47 | 0.48 | -0.08 | 0.08 | 0.60 / 0.60 |
| dWS (m/s) | 7-24 | 0.49 | 0.56 | 0.56 | +0.00 | 0.09 | 0.61 / 0.65 |
| dWS (m/s) | 25-48 | 0.59 | 0.63 | 0.63 | +0.00 | 0.05 | 0.72 / 0.72 |
| dWS (m/s) | 49-168 | 0.82 | 0.90 | 0.90 | +0.01 | 0.09 | 0.88 / 0.89 |

| check | lead h | simulated | real (calibration) |
|---|---|---|---|
| solar, relative MAE (daylight) | 1-6 | night only | 0.12 |
| precipitation, missed wet hours | 1-6 | 23% | 36% |
| precipitation, false wet hours | 1-6 | 39% | 30% |
| corr(temperature, humidity errors) | 1-6 | -0.63 | -0.65 |
| solar, relative MAE (daylight) | 7-24 | 0.15 | 0.15 |
| precipitation, missed wet hours | 7-24 | 38% | 40% |
| precipitation, false wet hours | 7-24 | 48% | 28% |
| corr(temperature, humidity errors) | 7-24 | -0.70 | -0.73 |
| solar, relative MAE (daylight) | 25-48 | 0.17 | 0.16 |
| precipitation, missed wet hours | 25-48 | 45% | 44% |
| precipitation, false wet hours | 25-48 | 45% | 33% |
| corr(temperature, humidity errors) | 25-48 | -0.62 | -0.69 |
| solar, relative MAE (daylight) | 49-168 | 0.21 | 0.22 |
| precipitation, missed wet hours | 49-168 | 57% | 57% |
| precipitation, false wet hours | 49-168 | 58% | 50% |
| corr(temperature, humidity errors) | 49-168 | -0.45 | -0.41 |
| visibility, SD of log error below the cap | all | 0.63 | 1.03 |
