"""
Settings of TabPFN-3.5, the TabPFN-TS of the paper (pure Python: never imports torch or tabpfn).
It runs in its own virtual environment, because its libraries conflict with the main environment
(tabpfn-time-series 1.0.9, tabpfn 6.4.1).
"""
# tabpfn-time-series 1.4.0 pins TabPFN-3.5 as its default model; tabpfn 10.0.0 (requirements-tabpfn35.txt)
TABPFN35_TPTS_VERSION = "1.4.0"           # exact version of .tabpfn35_venv (slurm/setup_tabpfn3_env.sh)
TABPFN35_VENV = ".tabpfn35_venv"
# Model name in the results; T = the shared feature table (models/ts_features.py)
TABPFN35_TABLE_NAME = "TabPFN35T"
