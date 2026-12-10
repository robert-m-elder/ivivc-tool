"""Numerical sampling coordinates for selected Combined schedule timelines."""
from __future__ import annotations

import numpy as np

from .design_calibration_results import SIDE_LABELS


def _retained_points(course):
    if course is None:
        return []
    points = []
    precision = course.observation_uncertainty
    for time in np.unique(course.time):
        rows = course.time == time
        count = int(np.count_nonzero(rows))
        units = None
        if precision is not None:
            if precision.response_kind == 'individual':
                units = count
            elif precision.replicate_counts is not None:
                units = sum(int(value) for value in precision.replicate_counts[rows])
        points.append(dict(time=float(time), completed=True, roles=['completed'],
                           completed_rows=count, completed_units=units, new_replicates=0,
                           user_fixed=False, latest_before=[]))
    return points


def _new_points(times, replicates, outcome):
    required = np.asarray(outcome.get('required_times', ()), dtype=float)
    anchors = outcome.get('anchors', ())
    points = []
    for value in times:
        time = float(value)
        fixed = bool(np.any(np.isclose(required, time, rtol=0., atol=1e-12)))
        latest = [str(anchor['label']) for anchor in anchors
                  if anchor.get('status') == 'selected' and anchor.get('selected_time') is not None
                  and np.isclose(anchor['selected_time'], time, rtol=0., atol=1e-12)]
        points.append(dict(time=time, completed=False, roles=['new'],
                           completed_rows=0, completed_units=None,
                           new_replicates=None if replicates is None else int(replicates),
                           user_fixed=fixed, latest_before=latest))
    return points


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
        retained = _retained_points(old)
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
            schedules.append(dict(
                id=str(identifier), name=str(name), available=available, simulated=name in compared,
                status='available' if available else str(outcome.get('status', 'unavailable')),
                message=str(outcome.get('message', '')),
                points=_new_points(times, replicates, outcome)))
        data = dict(schedules=schedules, completed_points=retained, requirements=[],
                    latest_completed_time=None if old is None else float(np.max(old.time)),
                    # Generated and unconstrained manual candidates can obey
                    # different policies in this same environment.
                    future_policy=None)
        timelines.append(dict(side=side, label=SIDE_LABELS[side],
            identifier='combined-timeline-' + side,
            inspection=dict(schema_version=1, schedule_data=data)))
    return timelines
