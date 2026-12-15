"""Numerical sampling coordinates for selected Combined schedule timelines."""
from __future__ import annotations

import numpy as np

from .design_calibration_results import SIDE_LABELS
from .design_schedule_explanations import build_schedule_points
from .design_schedule_inspection import _requirements, _schedule_requirements


def _timeline_requirements(details, evaluation, anchors):
    requirements = _requirements(details)
    if evaluation is not None:
        return _schedule_requirements(evaluation.requirements, requirements, anchors)
    # Resolution can retain useful bounds even when no schedule was obtained.
    # Keep that information separate from an assessment of actual sampling.
    return [dict(row, resolution_status=row['status'], resolution_message=row['message'],
                 status='not_evaluated', message='No schedule timing evaluation is available.',
                 achieved_count=None, qualifying_times=[],
                 deadline=row['upper'] if row['kind'] == 'latest_before' else None,
                 selected_time=None, deadline_slack=None, latest_selected=False)
            for row in requirements]


def build_combined_timelines(result, candidate_ids):
    """Preserve per-environment schedules, including incomplete combinations.

    Common retained coordinates are stored once per environment. New measurements
    at a retained coordinate stay separate points rather than replacing history.
    Historical row counts do not stand in for unreported independent units.
    Reference grids and requested allocation counts never create sampled times.
    """
    outcomes = {(row['candidate'], row['side']): row for row in result.generation_outcomes}
    compared = {} if result.comparison is None else result.comparison.results
    timelines = []
    for side in result.settings['active_sides']:
        old = result.analyzed_existing.get(side)
        retained = build_schedule_points(old, (), None)['completed_points']
        fixed = result.settings['modes'][side] == 'fixed'
        schedules = []
        for name, identifier in candidate_ids.items():
            outcome = outcomes.get((name, side), {})
            design = result.designs.get(name)
            available = fixed or design is not None or outcome.get('status') == 'available'
            times, replicates = (), None
            if design is not None:
                times = getattr(design, side + '_times')
                model = getattr(design, side + '_observation_model')
                replicates = None if model is None else model.replicates_per_time
            elif available and not fixed:
                times, replicates = outcome.get('times', ()), outcome.get('replicates')
            kind = 'retained_only' if fixed else str(outcome.get('kind', 'unknown'))
            spec = result.settings.get('sampling', {}).get(side, {})
            # Inactive manual controls do not assign baseline or timing roles.
            # Mandatory times and anchors come only from the retained outcome.
            constrained = kind == 'generated' or spec.get('manual_constraints_enabled', False)
            baseline = spec.get('baseline_time') if constrained else None
            details = outcome.get('timing_details') or {}
            resolved = details.get('resolved')
            timing_baselines = ([] if resolved is None else
                                [float(time) for time in resolved.context.baseline_times])
            evaluation = outcome.get('requirement_evaluation')
            anchors = outcome.get('anchors', ())
            zero = outcome.get('zero_time_default')
            points = build_schedule_points(
                old, times, replicates, kind=kind,
                required_times=outcome.get('required_times', ()), anchors=anchors,
                evaluation=evaluation, baseline_time=baseline,
                timing_baseline_times=timing_baselines,
                default_zero=bool(zero and zero['included'] and zero['status'] == 'included'))
            timing_requirements = (_timeline_requirements(details, evaluation, anchors)
                                   if constrained else [])
            schedules.append(dict(
                id=str(identifier), name=str(name), available=available, simulated=name in compared,
                status='available' if available else str(outcome.get('status', 'unavailable')),
                message=' '.join(filter(None, [str(outcome.get('message', '')),
                    zero['message'] if zero and zero['status'] in ('unavailable', 'relaxed') else ''])),
                zero_time_default=zero,
                kind=kind, completed_points=points['completed_points'], points=points['points'],
                baseline_time=None if baseline is None else float(baseline),
                timing_baseline_times=timing_baselines,
                timing_status=(details.get('status') if evaluation is None else str(evaluation.status)),
                timing_message=(details.get('message', '') if evaluation is None else str(evaluation.message)),
                timing_requirements=timing_requirements))
        data = dict(schedules=schedules, completed_points=retained, requirements=[],
                    latest_completed_time=None if old is None else float(np.max(old.time)),
                    # Generated and unconstrained manual candidates can obey
                    # different policies in this same environment.
                    future_policy=None)
        timelines.append(dict(side=side, label=SIDE_LABELS[side],
            identifier='combined-timeline-' + side,
            inspection=dict(schema_version=1, schedule_data=data)))
    return timelines
