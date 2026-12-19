"""
Display names of the models in the figures and tables of the revision .

Rule: model name + suffix for the covariate set; no suffix = all covariates.
  _WO  weather only            (scenario S2)
  _NC  no covariates           (scenario S1)
  SNaive = the weekly Seasonal Naive forecast
Only display names: the run IDs in the results (e.g. TabPFN35T_CalFix_NoWeather, Seasonal_Naive_Weekly) are
unchanged (Prophet without covariates has the run ID "Prophet", with all covariates "Prophet_Covariates").
Models with a single covariate set (ARIMA, SNaive) carry no suffix.
"""
SNAIVE = "SNaive"
SUFFIX = {"S1": "_NC", "S2": "_WO"}      # scenario -> suffix; S3-S6: all covariates, no suffix
SINGLE = {"ARIMA", SNAIVE}                  # one covariate set only: no suffix


def display(base: str, scenario: str, single: bool = None) -> str:
    """base name + covariate suffix of the scenario (no suffix for models with a single covariate set)"""
    single = base in SINGLE if single is None else single
    return base + ("" if single else SUFFIX.get(scenario, ""))


def tex(name: str) -> str:
    """LaTeX form of a display name (underscores escaped)"""
    return name.replace("_", r"\_")
