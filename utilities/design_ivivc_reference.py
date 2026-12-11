"""Deterministic relationship overlays from already analyzed central references.

These values are not medians of sampled study truths. No models are fitted,
reference draws selected, or relationship coordinates added here.
"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from study_design_core.calibration_performance import (
    _inverse_reference, _reference_values, _time_mapping_truth,
)
from study_design_core.types import ReferenceTrajectoryEnsemble

from .design_recovery_inspection import _values


def _central_reference(reference):
    """Use the explicit central curve with the original support/interpolation."""
    return ReferenceTrajectoryEnsemble(
        time_grid=reference.time_grid,
        value_draws=reference.central_curve[None, :], valid_draws=[True],
        central_curve=reference.central_curve,
        supported_time_range=reference.supported_time_range,
        interpolation=reference.interpolation,
    )


def central_generating_relation(references, method, coordinate):
    """Return a finite native-coordinate relation, preserving unavailable gaps.

    References and requested coordinates must already use the analysis scales.
    In particular, any ``one_minus`` preprocessing must not be applied again.
    A finite trajectory does not define the infinite-horizon time integrals
    needed for a time-constant ratio, so that central relation is unavailable.
    """
    try:
        grid = np.asarray(coordinate, dtype=float)
    except (TypeError, ValueError, OverflowError):
        grid = np.array([], dtype=float)
    if grid.ndim != 1:
        grid = np.array([], dtype=float)
    result = dict(available=False, x=_values(grid), y=[None] * len(grid),
                  message='', source='central_generating_reference')
    if method == 'tau_ratio':
        result['message'] = ('Central generating relation unavailable: a finite reference grid '
                             'does not define the zero-to-infinity integrals needed for the '
                             'time-constant ratio.')
        return result
    required = {'value_ratio': ('in_vitro', 'in_vivo'),
                'time_mapping': ('in_vitro', 'in_vivo'),
                'observed_response_inverse': ('in_vivo',)}.get(method)
    if required is None:
        result['message'] = 'No central generating relation is defined for this method.'
        return result
    if not np.isfinite(grid).any():
        result['message'] = 'No finite relationship coordinates were supplied.'
        return result
    references = references if isinstance(references, Mapping) else {}
    missing = [side.replace('_', ' ') for side in required
               if not isinstance(references.get(side), ReferenceTrajectoryEnsemble)]
    if missing:
        result['message'] = ('Central generating relation unavailable: a generating reference '
                             'is missing for ' + ' and '.join(missing) + '.')
        return result
    central = {side: _central_reference(references[side]) for side in required}
    reason = {
        'value_ratio': 'both references must support each time, with a nonzero in vitro response',
        'time_mapping': ('the in vitro time must be supported and its central response '
                         'must have a unique supported in vivo time'),
        'observed_response_inverse': 'each response level must have a unique supported in vivo time',
    }[method]
    try:
        if method == 'value_ratio':
            first = _reference_values(central['in_vitro'], [0], grid, 1, False)
            second = _reference_values(central['in_vivo'], [0], grid, 1, False)
            with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
                dependent = (second / first)[0]
        elif method == 'time_mapping':
            dependent = _time_mapping_truth(
                central['in_vitro'], central['in_vivo'], [0], [0], grid, 1, False)[0]
        else:
            dependent = _inverse_reference(central['in_vivo'], [0], grid, 1, False)[0]
    except (TypeError, ValueError, FloatingPointError, OverflowError):
        result['message'] = 'Central generating relation could not be evaluated; ' + reason + '.'
        return result
    usable = np.isfinite(grid) & np.isfinite(dependent)
    result['y'] = _values(np.where(usable, dependent, np.nan))
    result['available'] = bool(usable.any())
    if usable.all():
        result['message'] = ('The dashed relation is evaluated from the central generating '
                             'reference trajectories at the requested coordinates.')
    elif usable.any():
        result['message'] = ('The central generating relation is available at '
                             f'{np.count_nonzero(usable)} of {len(grid)} requested coordinates. '
                             'Unavailable coordinates remain gaps: ' + reason + '.')
    else:
        result['message'] = 'Central generating relation unavailable at these coordinates; ' + reason + '.'
    return result
