"""Exact sampling times and retained reasons for calibration comparisons.

These records describe entered or generated schedules, independently of fit
availability. Generating-source observations do not become retained measurements.
"""
from __future__ import annotations

from .design_schedule_explanations import build_schedule_points


_SIDES = (('in_vitro', 'In vitro'), ('in_vivo', 'In vivo'))


def build_calibration_schedules(result):
    """Return native-time records using the existing inspection identities."""
    comparison = result.comparison
    compared = {} if comparison is None else comparison.results
    names = list(compared) if comparison is not None else list(result.designs)
    outcomes = {(row['candidate'], row['side']): row
                for row in result.generation_outcomes}
    environments = []
    for side, label in _SIDES:
        existing = result.analyzed_existing.get(side)
        fixed = (result.source_details.get(side, {}).get('mode') == 'fixed' or
                 result.settings['varied_environment'] not in (side, 'both'))
        retained = build_schedule_points(existing, (), None, kind='retained')['completed_points']
        schedules = []
        for index, name in enumerate(names):
            outcome = outcomes.get((name, side), {})
            design = result.designs.get(name)
            available = fixed or design is not None or outcome.get('status') == 'available'
            times, replicates = (), None
            if design is not None:
                times = getattr(design, side + '_times')
                observation = getattr(design, side + '_observation_model')
                replicates = None if observation is None else observation.replicates_per_time
            elif available and not fixed:
                times = outcome.get('times', ())
                replicates = outcome.get('replicates')
            kind = 'retained' if fixed else outcome.get('kind', 'unknown')
            points = build_schedule_points(existing, times, replicates, kind=kind)['points']
            message = str(outcome.get('message', ''))
            if not points and available:
                message = ('Retained calibration observations stay fixed in every study.' if fixed else
                           'No new measurements are proposed in this environment.')
            schedules.append(dict(
                id=f'calibration-design-{index}', name=str(name), kind=kind,
                available=available, simulated=name in compared,
                status='available' if available else str(outcome.get('status', 'unavailable')),
                message=message, points=points, timing_requirements=[]))
        environments.append(dict(
            side=side, label=label, identifier='calibration-schedule-' + side,
            fixed=fixed, completed_points=retained, schedules=schedules))
    return environments
