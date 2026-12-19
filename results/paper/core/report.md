# Core comparison , repetitions found: 0, 1, 2; 10,000 resamples of 4-week blocks (circular moving-block bootstrap)

Negative % = TabPFN-TS has the lower MASE. Geometric mean of the task ratios; [95 % CI]; win rate = share of tasks TabPFN-TS wins. n = tasks (of 12) in the number.

- observed weather, all covariates: TabPFN35T_CalFix vs XGBoost_Direct: -18.8 % [-24.3, -14.0], win rate 100 % [75, 100], n = 12; per repetition rep0:-18.0%;rep1:-19.4%;rep2:-19.1%
- observed weather, no covariates: TabPFN35T_CalFix_NoWeather vs XGBoost_Direct_NoWeather: -8.7 % [-12.2, -5.6], win rate 92 % [67, 100], n = 12; per repetition rep0:-8.8%;rep1:-8.1%;rep2:-9.2%
- observed weather, all covariates: TabPFN35T_CalFix vs XGBoost_TS_CalFix: -25.7 % [-29.7, -22.2], win rate 100 % [100, 100], n = 12; per repetition rep0:-25.1%;rep1:-26.3%;rep2:-25.8%
- observed weather, no covariates: TabPFN35T_CalFix_NoWeather vs XGBoost_TS_CalFix_NoWeather: -19.0 % [-21.5, -16.9], win rate 100 % [92, 100], n = 12; per repetition rep0:-19.2%;rep1:-18.6%;rep2:-19.2%
- forecast weather (errors x1), all covariates: TabPFN35T_CalFix vs XGBoost_Direct: -20.1 % [-24.5, -16.2], win rate 100 % [100, 100], n = 12; per repetition rep0:-20.2%;rep1:-20.7%;rep2:-19.4%
- forecast weather (errors x1), no covariates: TabPFN35T_CalFix_NoWeather vs XGBoost_Direct_NoWeather: -8.7 % [-12.2, -5.6], win rate 92 % [67, 100], n = 12; per repetition rep0:-8.8%;rep1:-8.1%;rep2:-9.2%
- forecast weather (errors x1), all covariates: TabPFN35T_CalFix vs XGBoost_TS_CalFix: -24.4 % [-28.0, -21.2], win rate 100 % [100, 100], n = 12; per repetition rep0:-24.7%;rep1:-25.0%;rep2:-23.7%
- forecast weather (errors x1), no covariates: TabPFN35T_CalFix_NoWeather vs XGBoost_TS_CalFix_NoWeather: -19.0 % [-21.5, -16.9], win rate 100 % [92, 100], n = 12; per repetition rep0:-19.2%;rep1:-18.6%;rep2:-19.2%
- observed weather, all covariates: TabPFN35T vs XGBoost_Direct: -3.0 % [-9.3, +3.2], win rate 42 % [25, 75], n = 12; per repetition rep0:-3.0%
- observed weather, all covariates: TabPFN35T vs XGBoost_TS_CalFix: -11.4 % [-16.3, -6.5], win rate 58 % [33, 83], n = 12; per repetition rep0:-11.4%
- observed weather, all covariates: TabPFN35T vs TabPFN35T_CalFix: +18.4 % [+15.9, +21.1], win rate 0 % [0, 0], n = 12; per repetition rep0:+18.4%
- observed weather, no covariates: TabPFN35T_NoWeather vs XGBoost_Direct_NoWeather: -2.4 % [-6.0, +0.9], win rate 42 % [25, 67], n = 12; per repetition rep0:-2.4%
- observed weather, no covariates: TabPFN35T_NoWeather vs XGBoost_TS_CalFix_NoWeather: -13.6 % [-16.1, -10.9], win rate 75 % [58, 100], n = 12; per repetition rep0:-13.6%
- observed weather, no covariates: TabPFN35T_NoWeather vs TabPFN35T_CalFix_NoWeather: +7.0 % [+5.7, +8.6], win rate 0 % [0, 8], n = 12; per repetition rep0:+7.0%
- forecast weather (errors x1), all covariates: TabPFN35T vs XGBoost_Direct: -7.9 % [-12.7, -3.6], win rate 75 % [42, 83], n = 12; per repetition rep0:-7.9%
- forecast weather (errors x1), all covariates: TabPFN35T vs XGBoost_TS_CalFix: -13.1 % [-16.9, -9.3], win rate 75 % [42, 92], n = 12; per repetition rep0:-13.1%
- forecast weather (errors x1), all covariates: TabPFN35T vs TabPFN35T_CalFix: +15.4 % [+13.5, +17.4], win rate 0 % [0, 0], n = 12; per repetition rep0:+15.4%
- forecast weather (errors x1), no covariates: TabPFN35T_NoWeather vs XGBoost_Direct_NoWeather: -2.4 % [-6.0, +0.9], win rate 42 % [25, 67], n = 12; per repetition rep0:-2.4%
- forecast weather (errors x1), no covariates: TabPFN35T_NoWeather vs XGBoost_TS_CalFix_NoWeather: -13.6 % [-16.1, -10.9], win rate 75 % [58, 100], n = 12; per repetition rep0:-13.6%
- forecast weather (errors x1), no covariates: TabPFN35T_NoWeather vs TabPFN35T_CalFix_NoWeather: +7.0 % [+5.7, +8.6], win rate 0 % [0, 8], n = 12; per repetition rep0:+7.0%
- observed weather, all covariates: TabPFN35T_CalFix vs TabPFN_CalFix: +3.2 % [+0.1, +6.4], win rate 33 % [33, 42], n = 12; per repetition rep0:+3.9%;rep1:+2.5%;rep2:+3.4%
- observed weather, no covariates: TabPFN35T_CalFix_NoWeather vs TabPFN_CalFix_NoWeather: -8.8 % [-11.0, -6.5], win rate 100 % [83, 100], n = 12; per repetition rep0:-8.8%;rep1:-8.8%;rep2:-8.7%
- forecast weather (errors x1), all covariates: TabPFN35T_CalFix vs TabPFN_CalFix: +0.7 % [-2.6, +3.9], win rate 33 % [33, 58], n = 12; per repetition rep0:+0.3%;rep1:-0.5%;rep2:+2.3%
- forecast weather (errors x1), no covariates: TabPFN35T_CalFix_NoWeather vs TabPFN_CalFix_NoWeather: -8.8 % [-11.0, -6.5], win rate 100 % [83, 100], n = 12; per repetition rep0:-8.8%;rep1:-8.8%;rep2:-8.7%

## Gain from the covariates (MASE with / without; negative = covariates help)

- TabPFN35T_CalFix, observed weather: -28.2 % [-32.0, -23.8], n = 12
- TabPFN35T_CalFix, forecast weather (errors x1): -17.2 % [-21.9, -12.0], n = 12
- XGBoost_Direct, observed weather: -19.2 % [-22.5, -15.7], n = 12
- XGBoost_Direct, forecast weather (errors x1): -5.4 % [-10.5, +0.3], n = 12
- XGBoost_TS_CalFix, observed weather: -21.7 % [-25.7, -17.7], n = 12
- XGBoost_TS_CalFix, forecast weather (errors x1): -11.3 % [-16.3, -6.0], n = 12

## Check of the week bootstrap: lag-1 correlation of the weekly MASE difference (median over tasks [min, max]); the bootstrap blocks keep neighbouring weeks together

- observed weather: TabPFN35T_CalFix - XGBoost_Direct: +0.28 [+0.10, +0.63], n = 12
- observed weather: TabPFN35T_CalFix_NoWeather - XGBoost_Direct_NoWeather: +0.22 [-0.15, +0.35], n = 12
- observed weather: TabPFN35T_CalFix - XGBoost_TS_CalFix: +0.31 [+0.03, +0.64], n = 12
- observed weather: TabPFN35T_CalFix_NoWeather - XGBoost_TS_CalFix_NoWeather: +0.06 [-0.34, +0.40], n = 12
- forecast weather (errors x1): TabPFN35T_CalFix - XGBoost_Direct: +0.19 [+0.06, +0.62], n = 12
- forecast weather (errors x1): TabPFN35T_CalFix_NoWeather - XGBoost_Direct_NoWeather: +0.22 [-0.15, +0.35], n = 12
- forecast weather (errors x1): TabPFN35T_CalFix - XGBoost_TS_CalFix: +0.27 [-0.01, +0.56], n = 12
- forecast weather (errors x1): TabPFN35T_CalFix_NoWeather - XGBoost_TS_CalFix_NoWeather: +0.06 [-0.34, +0.40], n = 12

## Spread over the repetitions: geometric mean of the task MASE per repetition

- TabPFN35T, observed weather: rep0 0.589 (range 0.589-0.589)
- TabPFN35T, forecast weather (errors x1): rep0 0.655 (range 0.655-0.655)
- TabPFN35T_CalFix, observed weather: rep0 0.497, rep1 0.489, rep2 0.492 (range 0.489-0.497)
- TabPFN35T_CalFix, forecast weather (errors x1): rep0 0.568, rep1 0.563, rep2 0.573 (range 0.563-0.573)
- TabPFN35T_CalFix_NoWeather, observed weather: rep0 0.685, rep1 0.689, rep2 0.684 (range 0.684-0.689)
- TabPFN35T_CalFix_NoWeather, forecast weather (errors x1): rep0 0.685, rep1 0.689, rep2 0.684 (range 0.684-0.689)
- TabPFN35T_NoWeather, observed weather: rep0 0.733 (range 0.733-0.733)
- TabPFN35T_NoWeather, forecast weather (errors x1): rep0 0.733 (range 0.733-0.733)
- TabPFN_CalFix, observed weather: rep0 0.479, rep1 0.478, rep2 0.476 (range 0.476-0.479)
- TabPFN_CalFix, forecast weather (errors x1): rep0 0.566, rep1 0.566, rep2 0.560 (range 0.560-0.566)
- TabPFN_CalFix_NoWeather, observed weather: rep0 0.752, rep1 0.756, rep2 0.749 (range 0.749-0.756)
- TabPFN_CalFix_NoWeather, forecast weather (errors x1): rep0 0.752, rep1 0.756, rep2 0.749 (range 0.749-0.756)
- XGBoost_Direct, observed weather: rep0 0.607, rep1 0.607, rep2 0.609 (range 0.607-0.609)
- XGBoost_Direct, forecast weather (errors x1): rep0 0.712, rep1 0.711, rep2 0.711 (range 0.711-0.712)
- XGBoost_Direct_NoWeather, observed weather: rep0 0.751, rep1 0.750, rep2 0.754 (range 0.750-0.754)
- XGBoost_Direct_NoWeather, forecast weather (errors x1): rep0 0.751, rep1 0.750, rep2 0.754 (range 0.750-0.754)
- XGBoost_TS_CalFix, observed weather: rep0 0.664, rep1 0.664, rep2 0.664 (range 0.664-0.664)
- XGBoost_TS_CalFix, forecast weather (errors x1): rep0 0.754, rep1 0.751, rep2 0.751 (range 0.751-0.754)
- XGBoost_TS_CalFix_NoWeather, observed weather: rep0 0.849, rep1 0.847, rep2 0.847 (range 0.847-0.849)
- XGBoost_TS_CalFix_NoWeather, forecast weather (errors x1): rep0 0.849, rep1 0.847, rep2 0.847 (range 0.847-0.849)
