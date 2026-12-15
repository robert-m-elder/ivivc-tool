"""Describe retained schedule evidence without choosing or moving any time.

Timing contributions report the retained evaluator's qualifying coordinates.
They do not establish why a point was chosen; latest-before attribution needs
an explicit selected anchor. Retained and newly proposed measurements remain
separate, including when they share a time coordinate.
"""
from __future__ import annotations

from collections.abc import Mapping
import math

import numpy as np


_TIME_ATOL = 1e-12


def _finite(value):
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def _times(values):
    if values is None:
        return []
    try:
        return [time for value in values if (time := _finite(value)) is not None]
    except TypeError:
        return []


def _field(value, name, default=None):
    return value.get(name, default) if isinstance(value, Mapping) else getattr(value, name, default)


def _contains(values, time):
    return any(abs(value - time) <= _TIME_ATOL for value in values)


def _labels(evaluations, kind, time):
    return list(dict.fromkeys(str(_field(row, 'label', '')) for row in evaluations
                              if _field(row, 'kind') == kind
                              and _contains(_times(_field(row, 'qualifying_times', ())), time)))


def build_schedule_points(existing, times, replicates, *, kind='manual', required_times=(),
                          anchors=(), evaluation=None, baseline_time=None,
                          timing_baseline_times=(), default_zero=False):
    """Return finite point roles using only supplied schedule evidence.

    ``completed_points`` groups original rows at each exact historical time.
    Unknown historical unit counts remain ``None``. ``points`` preserves the
    supplied proposed coordinates and their order, including repeated times.
    A baseline setting annotates a sampled point; it never creates one.
    ``default_zero`` attributes an actual generated zero to its retained default
    selection record, separately from an explicit user requirement.
    """
    required = _times(required_times)
    timing_baselines = _times(timing_baseline_times)
    baseline = _finite(baseline_time)
    evaluations = () if evaluation is None else _field(evaluation, 'requirements', ())
    selected = [(str(_field(anchor, 'label', '')), time) for anchor in anchors or ()
                if _field(anchor, 'status') == 'selected'
                and (time := _finite(_field(anchor, 'selected_time'))) is not None]
    historical_times = [] if existing is None else _times(existing.time)
    proposed_replicates = _finite(replicates)
    proposed_replicates = (int(proposed_replicates) if proposed_replicates is not None
                           and proposed_replicates >= 1 and proposed_replicates.is_integer() else None)

    def point(time, *, completed=False, rows=0, units=None):
        is_baseline = baseline is not None and abs(time - baseline) <= _TIME_ATOL
        timing_baseline = _contains(timing_baselines, time)
        fixed = not completed and _contains(required, time)
        automatic_zero = (default_zero and kind == 'generated' and not completed
                          and not fixed and abs(time) <= _TIME_ATOL)
        repeated = not completed and _contains(historical_times, time)
        latest = ([] if completed else list(dict.fromkeys(
            label for label, selected_time in selected if abs(selected_time - time) <= _TIME_ATOL)))
        windows = _labels(evaluations, 'window', time)
        eligible = [] if completed else _labels(evaluations, 'latest_before', time)
        roles = ['completed' if completed else 'new']
        explanations = ['Retained observation; original values and precision are unchanged.'
                        if completed else 'Proposed new measurement.']
        if is_baseline:
            roles.append('baseline')
            explanations.append('Sampled at the milestone response baseline.')
        if timing_baseline:
            roles.append('timing_baseline')
            explanations.append('Fixed timing baseline; excluded from timing requirement counts.')
        if fixed:
            roles.append('user_fixed')
            explanations.append('Required by the user as a mandatory new sampling time.')
        if automatic_zero:
            roles.append('default_zero')
            explanations.append('Included by the time-zero default for a generated new study; '
                                'this measurement counts within N.')
        if latest:
            roles.append('latest_before')
            explanations.extend('Selected by the explicit latest-before rule: ' + label + '.'
                                for label in latest)
        if not completed:
            if kind == 'manual':
                explanations.append('Specified in this manual schedule.')
            elif kind == 'generated' and not (fixed or latest or automatic_zero):
                explanations.append('Included in the schedule generated by the local '
                                    'curve-recovery information heuristic.')
            elif kind not in ('manual', 'generated') and not (fixed or latest):
                explanations.append('The selection origin was not retained for this proposed time.')
            if repeated:
                roles.append('repeated_existing')
                explanations.append('This repeats a retained time: it adds measurements, '
                                    'not another distinct sampling time.')
        explanations.extend('This distinct time contributes to window count: ' + label +
                            '; contribution alone does not mean it was individually mandated.'
                            for label in windows)
        explanations.extend('Eligible before deadline: ' + label +
                            '; eligibility alone does not establish latestness.'
                            for label in eligible if label not in latest)
        origin = ('completed' if completed else 'user_fixed' if fixed else
                  'default_zero' if automatic_zero else
                  'latest_before' if latest else kind if kind in ('manual', 'generated') else 'unavailable')
        return dict(time=time, completed=completed, completed_rows=rows,
                    completed_units=units, new_replicates=0 if completed else proposed_replicates,
                    user_fixed=fixed, latest_before=latest, roles=roles, origin=origin,
                    repeated_existing=repeated,
                    baseline=is_baseline, timing_baseline=timing_baseline,
                    contributes_to=windows, deadline_eligibility=eligible,
                    explanations=explanations)

    completed_points = []
    if existing is not None:
        precision = existing.observation_uncertainty
        for time in sorted(set(historical_times)):
            at_time = np.asarray(existing.time) == time
            rows = int(np.count_nonzero(at_time))
            units = None
            if precision is not None:
                if precision.response_kind == 'individual':
                    units = rows
                elif precision.replicate_counts is not None:
                    units = sum(int(count) for count in precision.replicate_counts[at_time])
            completed_points.append(point(time, completed=True, rows=rows, units=units))
    return dict(completed_points=completed_points,
                points=[point(time) for time in _times(times)])
