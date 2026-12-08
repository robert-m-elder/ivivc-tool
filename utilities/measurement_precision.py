"""Input-only conversion of replicate SD/CV to absolute observation SD/SEM.

The fitting/propagation core continues to consume absolute standard uncertainty.
CV is supplied as a fraction and evaluated at the original observed response,
not at a fitted value. Supplied SEM is never divided by counts again.
"""
from __future__ import annotations

import numpy as np

from ivivc_core import (
    ObservationUncertainty, ResolvedObservationUncertainty,
    resolve_observation_uncertainty,
)


INTERPRETATIONS = ('individual_sd', 'individual_cv', 'mean_sd', 'mean_cv', 'mean_sem')


def resolve_measurement_precision(response, error, interpretation, *, counts=None,
                                  row_mask=None, source='user', response_units=None):
    """Validate selected rows and convert once on the supplied response scale."""
    if interpretation not in INTERPRETATIONS:
        raise ValueError('Choose individual SD/CV, mean SD/CV with count, or mean SEM.')
    response = np.asarray(response, dtype=float)
    if response.ndim != 1:
        raise ValueError('Response must be one-dimensional.')
    mean = interpretation.startswith('mean_')
    if interpretation in ('mean_sd', 'mean_cv') and counts is None:
        raise ValueError('Means with replicate SD or CV require independent replicate counts.')
    supplied = ObservationUncertainty(error, response_kind='mean' if mean else 'individual',
                                     replicate_counts=counts, source=source,
                                     response_units=response_units)
    resolved = resolve_observation_uncertainty(supplied, len(response), row_mask=row_mask)
    sigma = resolved.sigma.copy()
    cv = interpretation.endswith('_cv')
    with np.errstate(over='ignore', under='ignore', invalid='ignore', divide='ignore'):
        if cv:
            selected_response = response if row_mask is None else response[row_mask]
            if np.any(~np.isfinite(selected_response)) or np.any(selected_response == 0):
                raise ValueError('CV requires finite, nonzero original responses. Supply absolute SD/SEM for zero responses; no SD floor is added.')
            sigma *= np.abs(selected_response)
        if interpretation in ('mean_sd', 'mean_cv'):
            sigma /= np.sqrt(resolved.replicate_counts.astype(float))
    if np.any(~np.isfinite(sigma)) or np.any(sigma <= 0):
        raise ValueError('Converted observation SD/SEM must be finite and strictly positive.')
    pointwise = cv or (interpretation == 'mean_sd' and np.ndim(counts) != 0)
    return ResolvedObservationUncertainty(
        sigma, response_kind=resolved.response_kind,
        input_form='pointwise' if pointwise else resolved.input_form,
        replicate_counts=resolved.replicate_counts, source=source,
        response_units=response_units,
    )
