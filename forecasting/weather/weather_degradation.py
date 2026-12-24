"""
Inputs of the weather-error model (nwp_error_model.py) that come from the training window:
statistics of the observed weather and the persistence forecast of snow depth.
"""

import numpy as np


def prepare_degradation_parameters(training_data, column_mapping=None):
    """
    Extract data-dependent parameters needed for degradation.
    
    This function computes statistics from training data that are required
    for physically consistent degradation (e.g., maximum solar radiation).
    
    Parameters
    ----------
    training_data : pd.DataFrame
        Training dataset with solar radiation column
    column_mapping : dict, optional
        Maps actual column names to variable types.
        If None, assumes column is named 'solar_radiation'
    
    Returns
    -------
    dict
        Dictionary containing:
        - 'solar_cap': 99.5th percentile of observed solar radiation
        - 'wet_fraction': share of hours with precipitation > 0 (columns of
          type 'precipitation'; snow depth is not precipitation); only if
          column_mapping has precipitation columns present in training_data.
          Converts the false alarm ratio into a probability per dry hour.
        - 'precip_light_fraction': among wet hours, share with total
          precipitation < 1 mm/h. Used by the measured NWP model to combine
          the two intensity-dependent miss rates when rain-frequency bias is
          removed (false alarms = misses in expectation).
        - 'precip_light_mean', 'precip_strong_mean': mean precipitation of
          the wet hours < 1 mm/h and >= 1 mm/h (0 if there are none). Used
          by the measured NWP model to size false-alarm amounts so that they
          add as much as misses remove, in expectation (rain_amount_unbiased).
        - 'precip_max': {column: largest value in the training data} for the
          precipitation columns; upper limit of degraded precipitation in the
          measured NWP error model (an hour's measured value is never cut).
        - 'visibility_max': largest visibility of the training data; only if
          column_mapping has a visibility column present in training_data.
          Upper limit of degraded visibility in the measured NWP error model
          for cities without a visibility cap (London).
        - 'persist': {column: value of the last training hour} for the
          snow-depth columns (type 'snow_depth'): the persistence forecast
          of snow depth, see persistence_forecast().

    Examples
    --------
    >>> import pandas as pd
    >>> # With column mapping
    >>> mapping = {'Solar Radiation': 'solar_radiation'}
    >>> params = prepare_degradation_parameters(train_df, mapping)
    >>> 
    >>> # Without mapping (assumes 'solar_radiation' column exists)
    >>> params = prepare_degradation_parameters(train_df)
    """
    
    # Find solar radiation column name
    solar_col = None
    if column_mapping:
        for col_name, var_type in column_mapping.items():
            if var_type == 'solar_radiation':
                solar_col = col_name
                break
    
    # Fallback to default name if no mapping provided
    if solar_col is None:
        solar_col = 'solar_radiation'
    
    params = {
        'solar_cap': np.percentile(training_data[solar_col], 99.5)
    }

    # Share of wet hours (precipitation > 0): base rate for the
    # false-alarm probability of the weather-error model
    precip_cols = [
        c for c, t in (column_mapping or {}).items()
        if t == 'precipitation' and c in training_data.columns
    ]
    if precip_cols:
        precip_total = training_data[precip_cols].clip(lower=0).sum(axis=1)
        wet = precip_total > 0
        params['wet_fraction'] = float(wet.mean())
        params['precip_light_fraction'] = (
            float((precip_total[wet] < 1.0).mean()) if wet.any() else 0.0
        )
        # mean amount of the light (<1 mm/h) and stronger wet hours (0 if none)
        light, strong = precip_total[wet & (precip_total < 1.0)], precip_total[precip_total >= 1.0]
        params['precip_light_mean'] = float(light.mean()) if len(light) else 0.0
        params['precip_strong_mean'] = float(strong.mean()) if len(strong) else 0.0
        params['precip_max'] = {c: float(training_data[c].max()) for c in precip_cols}

    vis_cols = [
        c for c, t in (column_mapping or {}).items()
        if t == 'visibility' and c in training_data.columns
    ]
    if vis_cols:
        params['visibility_max'] = float(training_data[vis_cols].max().max())

    # Snow depth: value at the issue time (last training hour), held for the
    # whole test window (persistence_forecast())
    depth_cols = [
        c for c, t in (column_mapping or {}).items()
        if t == 'snow_depth' and c in training_data.columns
    ]
    if depth_cols:
        params['persist'] = {c: float(training_data[c].iloc[-1]) for c in depth_cols}

    return params


def persistence_forecast(col, degradation_params, n):
    """
    Snow-depth forecast: the value observed at the issue time (the last hour
    of the training fold, degradation_params['persist'][col]) for all n test
    rows. No forecast errors of snow depth were measured; persistence is the
    forecast an operator has without a snow model.
    """
    persist = degradation_params.get('persist', {})
    if col not in persist:
        raise ValueError(
            f"degradation_params has no persistence value for '{col}': compute it "
            f"with prepare_degradation_parameters(training_data, column_mapping)"
        )
    return np.full(n, persist[col], dtype=float)
