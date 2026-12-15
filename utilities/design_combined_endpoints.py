"""Combined endpoint reporting from retained recovery fits and reference draws.

This adapter only evaluates existing models at an exact baseline or horizon
missing from the recovery grid. It never fits models or samples another draw.
"""
from __future__ import annotations

import numpy as np

from .design_endpoints import (
    _crossings, _paired_summary, _quantiles, _study_summary,
    endpoint_definitions, reference_endpoint_summary,
)


_EVALUATION_ERRORS = (ValueError, TypeError, FloatingPointError, OverflowError, RuntimeError)


def _assessment_curves(result, side, recovery, baseline, horizon):
    """Evaluate missing boundaries within reference or retained-data support.

    Without a reference, retained observations define the assessment range;
    an earlier baseline does not silently extrapolate a historical-only fit.
    """
    original = np.asarray(recovery.evaluation_times, dtype=float)
    grid = np.union1d([baseline, horizon], original[
        (original > baseline) & (original < horizon)])
    shape = (recovery.n_trials, len(grid))
    truth, fitted = np.full(shape, np.nan), np.full(shape, np.nan)
    reference = result.references.get(side)
    lower = original[0] if reference is None else reference.supported_time_range[0]
    if not np.isfinite(baseline) or not lower <= baseline <= horizon:
        return grid, truth, fitted

    positions = np.searchsorted(original, grid)
    present = positions < len(original)
    present[present] &= original[positions[present]] == grid[present]
    fitted[:, present] = recovery.fitted_curves[:, positions[present]]
    if recovery.true_curves is not None:
        truth[:, present] = recovery.true_curves[:, positions[present]]
    missing = ~present
    if np.any(missing):
        if reference is not None and recovery.true_curves is not None:
            plan = result.comparison.simulation_plans[side]
            try:
                truth[:, missing] = reference.evaluate(
                    grid[missing], draw_indices=plan.trajectory_draw_indices)
            except _EVALUATION_ERRORS:
                # A failed boundary evaluation makes this endpoint unavailable;
                # it does not discard independently retained recovery results.
                pass
        for index in np.flatnonzero(recovery.fit_available):
            try:
                with np.errstate(all='ignore'):
                    fitted[index, missing] = recovery.fits[index].predict(grid[missing])
            except _EVALUATION_ERRORS:
                continue
    return grid, truth, fitted


def _reference_summary(reference, definition, baseline):
    try:
        return reference_endpoint_summary(reference, definition, baseline)
    except _EVALUATION_ERRORS:
        return dict(quantiles=_quantiles([], invalid_status='unavailable'),
                    reached_weight=None, invalid_weight=None, range_available=False)


def build_combined_endpoint_inspection(result):
    """Summarize shared Tx definitions separately in each recovery environment.

    The reference summary retains its original draw weights. Candidate outcomes
    are equally weighted simulated studies, paired to the same per-environment
    reference draw indices used to generate those studies. Missing truth never
    becomes a zero timing error, and noncrossings retain their beyond-horizon mass.
    """
    definitions = endpoint_definitions(result.settings)
    if not definitions or result.comparison is None:
        return {}
    variants = result.settings.get('candidate_manifest', {}).get('variants')
    identifiers = ({name: str(item['variant_id']) for name, item in variants.items()}
                   if variants else {name: f'candidate-{index}'
                                     for index, name in enumerate(result.designs)})
    inspection = {}
    for side in result.settings['recovery_models']:
        reference = result.references.get(side)
        recoveries = [(name, candidate.recovery[side])
                      for name, candidate in result.comparison.results.items()]
        baseline = float(result.settings.get('recovery_baselines', {}).get(side,
            result.settings.get('sampling', {}).get(side, {}).get('baseline_time', 0.)))
        horizon = (float(reference.supported_time_range[1]) if reference is not None else
                   float(recoveries[0][1].evaluation_times[-1]) if recoveries else None)
        lower = (float(reference.supported_time_range[0]) if reference is not None else
                 float(recoveries[0][1].evaluation_times[0]) if recoveries else None)
        section = dict(baseline_time=baseline, horizon=horizon,
                       support_start=lower,
                       has_reference=reference is not None, reference=[], candidates=[])
        if reference is not None:
            section['reference'] = [dict(definition=dict(definition),
                summary=_reference_summary(reference, definition, baseline))
                for definition in definitions]
        for name, recovery in recoveries:
            grid, truth_curves, fitted_curves = _assessment_curves(
                result, side, recovery, baseline, horizon)
            success = recovery.fit_available
            endpoints = []
            for definition in definitions:
                truth = _crossings(grid, truth_curves, definition)
                recovered = _crossings(grid, fitted_curves, definition)
                endpoints.append(dict(
                    definition=dict(definition), n_simulations=int(recovery.n_trials),
                    truth_available=recovery.true_curves is not None,
                    truth=_study_summary(truth),
                    recovered=_study_summary(recovered, success),
                    paired=_paired_summary(truth, recovered, success)))
            section['candidates'].append(dict(id=identifiers[name], name=name, endpoints=endpoints))
        inspection[side] = section
    return inspection
