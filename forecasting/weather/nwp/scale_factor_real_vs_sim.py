"""
Real vs simulated error size: factor = MAE of the real ECMWF errors of 2025 / MAE of the simulated
errors, temperature, humidity and wind, per city and lead-time range. The real errors get the same bias
removal as the simulation (mean of the candidate runs: same start hour, +/-30 days, only runs whose last
lead time was valid by then). Run from the repository root, after compare_sim_vs_real.py. Writes
results/weather_validation/scale_factor_tqw.csv and, with its comparison.csv, the rows of the paper's
table (table_weather_validation_rows.tex).
"""
import os, sys
os.environ.update(TRAIN_HOURS="2184", N_FOLDS="52", TUNE_FOLDS="91", SCALE_ON_HISTORY="1", RESULTS_VERSION="paper_2184h_validation")
sys.path.insert(0, "forecasting"); sys.path.insert(0, "forecasting/weather/nwp")
import numpy as np, pandas as pd
import compare_sim_vs_real as C
out=[]
for city in C.CITIES:
    sim, model = C.simulate(city)
    E = model.tqw_errors; init = model.run_init
    sel = np.flatnonzero(init.year == 2025)
    # real errors with the simulation's bias removal: mean of the candidate runs (same start hour, +/-30 days, valid by then)
    leads = np.arange(1, 169)
    deb = []
    for k in sel:
        e = E[k, 1:169, :]
        if not np.isfinite(e).all(): continue
        cand, _ = model.candidate_runs(init[k].hour, init[k].dayofyear, leads, 30, known_by=init[k])
        cand = cand[cand != k]
        if len(cand) < 5: continue
        deb.append(e - np.nanmean(E[cand][:, 1:169, :], axis=0))
    deb = np.array(deb)
    for i, v in enumerate(["dT", "dRH", "dWS"]):
        for lo, hi in C.BUCKETS:
            s = sim[(sim.lead >= lo) & (sim.lead <= hi)][v].abs().mean()
            r = np.abs(deb[:, lo-1:hi, i]).mean()
            out.append(dict(city=city.split("_")[0], var=v, lead=f"{lo}-{hi}", sim=s, real=r, factor=r/s, n_real=len(deb)))
d = pd.DataFrame(out)
print(d.round(3).to_string(index=False))
print("\nfactor (real MAE / simulated MAE), geometric mean over lead ranges:")
print(d.groupby(["city","var"]).factor.apply(lambda x: np.exp(np.log(x).mean())).unstack().round(2))
print("overall geometric mean:", round(float(np.exp(np.log(d.factor).mean())), 3), " range:", round(d.factor.min(),2), "-", round(d.factor.max(),2))
d.to_csv("results/weather_validation/scale_factor_tqw.csv", index=False)
with open("results/weather_validation/table_weather_validation_rows.tex", "w", encoding="utf-8") as f:
    f.write(C.table_rows(pd.read_csv("results/weather_validation/comparison.csv"), d))
