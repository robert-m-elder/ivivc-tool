"""A completed calculation's data paths, built only from retained metadata."""
from __future__ import annotations

from ivivc_core import get_approach_spec

from .design_reference_sources import METHOD_LABELS
from .design_result_details import _times, _variability
from .design_combined_initialization import initialization_description


_SIDES = ('in_vitro', 'in_vivo')
_LABELS = {'in_vitro': 'In vitro', 'in_vivo': 'In vivo'}
_STATES = {'prepared': 'Prepared', 'selected': 'Selected', 'fixed': 'Held fixed',
           'run': 'Run', 'assessed': 'Assessed', 'summaries': 'Summaries',
           'not_run': 'Not run', 'unavailable': 'Unavailable'}


def _node(key, title, summary, *, state='selected', lines=(), models=(), steps=(), references=()):
    return dict(key=key, title=title, summary=summary, state=state, status=_STATES[state],
                lines=list(lines), models=[dict(item) for item in models],
                steps=list(steps), references=list(references))


def _models(section, predicate):
    return [dict(item) for item in section['models'] if predicate(item['role'])]


def _reference_node(result, side, section):
    if result.references.get(side) is None:
        return None
    title = _LABELS[side]
    details = result.source_details[side]
    kind = details['source_kind']
    lines = ['Reference curves describe assumed behavior; they do not add study measurements.']
    if kind == 'ivivc':
        lines.extend(label + ': ' + value + '.' for label, value in details['reference_source']['rows']
                     if label in ('IVIVC approach', 'Prediction method'))
        if details['reference_source'].get('deterministic'):
            lines.append('One deterministic IVIVC prediction; calibration and interpolation uncertainty are not quantified.')
        steps = [dict(title='Reference-building in vitro/in vivo calibration data and target in vitro data', models=[]),
                 dict(title='Apply the reference-building IVIVC',
                      models=_models(section, lambda role: role.startswith('Generating-reference')))]
        fitted = _models(section, lambda role: 'fitted generating-reference' in role.lower())
        if fitted:
            steps.append(dict(title='Fit the in vivo reference model to the prediction trajectories', models=fitted))
        steps.append(dict(title='Assumed in vivo reference trajectories', models=[]))
        summary = 'IVIVC predictions and fitted reference' if fitted else 'IVIVC prediction reference'
    elif kind == 'scaling':
        steps = [dict(title='In vitro source data', models=[]),
                 dict(title='Fit the in vitro source model',
                      models=_models(section, lambda role: 'time-scaling source model' in role)),
                 dict(title='Apply the supplied in vivo/in vitro time-scale ratios and weights', models=[]),
                 dict(title='Assumed in vivo reference trajectories', models=[])]
        summary = 'Empirical time scaling'
    else:
        steps = [dict(title='Retained observations' if kind == 'existing' else 'Separate measured source data', models=[]),
                 dict(title='Fit the source model', models=_models(section, lambda role: role == title + ' source model')),
                 dict(title='Assumed ' + title.lower() + ' reference trajectories', models=[])]
        summary = 'Fit retained observations' if kind == 'existing' else 'Fit a measured source'
    if details.get('reference_update') == 'reweight_prior':
        steps.insert(-1, dict(title='Update the separate reference trajectory weights once using retained observations', models=[]))
    return _node('reference-' + side, title + ' expected behavior', summary,
                 state='prepared', lines=lines, steps=steps)


def completed_calculation_map(result, overview):
    """Describe requested paths and actual execution without fitting or sampling.

    A complete retained-only baseline can be assessed even when every proposed
    generated schedule failed. New-observation and analysis states therefore
    come from different records rather than one overall success flag.
    """
    sections = {item['key']: item for item in overview['sections']}
    settings = result.settings
    sides = tuple(side for side in _SIDES if side in settings['active_sides'])
    compared = {} if result.comparison is None else result.comparison.results
    assessed = bool(compared)
    requested_future = [side for side in sides if result.source_details[side]['mode'] == 'prospective'
                        or side in settings.get('generated_sides', ())
                        or any(row['side'] == side and len(row.get('times', ()))
                               for row in result.generation_outcomes)]
    simulated_future = [side for side in sides if any(
        candidate.sampling_counts[side].new_measurements > 0 for candidate in compared.values())]
    references = {side: _reference_node(result, side, sections['expected_behavior']) for side in sides}
    retained = []
    for side in sides:
        if result.analyzed_existing.get(side) is not None:
            retained.append(_node('retained-' + side, _LABELS[side] + ' retained observations',
                'Responses and recorded precision remain fixed', state='fixed',
                lines=[line for line in sections['retained_measurements']['lines'] if line.startswith(_LABELS[side] + ':')]))
    allocations = _node('allocations', 'Candidate allocations', 'Entered schedules, generated times, and replicate choices',
                        lines=sections['compared_designs']['lines'], models=sections['compared_designs']['models'])
    simulation = None
    if requested_future:
        lines = []
        for side in requested_future:
            model = result.source_details[side].get('future_model')
            if model is not None:
                lines.extend(_LABELS[side] + ': ' + label + ' = ' + value + '.'
                             for label, value in _variability(model)
                             if label not in ('SD profile times', 'Individual SD at profile times'))
        lines.append('Candidate replicate counts apply to proposed measurements only; retained observations are not resimulated.')
        simulation = _node('simulation', 'Simulate proposed measurements',
            ('New measurements in ' + ' and '.join(_LABELS[side].lower() for side in simulated_future))
            if simulated_future else 'No proposed measurements were simulated',
            state='run' if simulated_future else 'not_run', lines=lines)
    if not assessed:
        observation_summary = 'No complete candidate was assessed'
    elif simulated_future and retained:
        observation_summary = 'Retained observations plus simulated additions'
    elif simulated_future:
        observation_summary = 'Simulated proposed observations'
    else:
        observation_summary = 'Retained observations only; no new measurements simulated'
    observations = _node('observations', 'Study observations', observation_summary,
        state='assessed' if assessed else 'not_run',
        lines=['Every selected assessment uses the same observations within a study. '
               'Observation and fit failures retain their own availability counts.'] if assessed else
              ['Source preparation and schedule diagnostics remain available; no study analyses ran.'])
    available = [side for side in sides if references[side] is not None]
    missing = [side for side in sides if references[side] is None]
    truth_lines = ['References supply assumed truth for error and coverage where supported. '
                   'Fitting uses study observations; truth curves are used for evaluation.']
    truth_lines.extend(_LABELS[side] + ': no generating reference; truth-dependent outcomes are unavailable.' for side in missing)
    truth = _node('truth', 'Assumed truth for assessment',
        ', '.join(_LABELS[side] for side in available) if available else 'No generating reference',
        state='prepared' if available else 'unavailable', lines=truth_lines,
        references=[references[side] for side in sides if side not in requested_future and references[side] is not None])
    analyses = []
    stage_state = 'assessed' if assessed else 'not_run'
    output_state = 'summaries' if assessed else 'not_run'
    for side in sides:
        if side not in settings['recovery_models']:
            continue
        chosen = _models(sections['study_analysis'], lambda role: role.startswith(_LABELS[side]) and 'recovery' in role.lower())
        fit = _node('recovery-' + side, 'Recover the ' + _LABELS[side].lower() + ' curve',
                    '; '.join(item['label'] for item in chosen), state=stage_state,
                    lines=['Fit the selected recovery model when the study observations are usable.'], models=chosen)
        lines = ['Recovered curves and fitted mean-curve interval summaries, with availability and failure counts.']
        if references[side] is not None:
            lines.append('Compare each recovered curve with that study\'s own assumed generating trajectory.')
        else:
            lines.append('Curve errors are unavailable without a generating reference.')
        endpoints = ', '.join(item['label'] for item in settings.get('recovery_endpoints', ()))
        if endpoints:
            lines.append('Selected endpoints: ' + endpoints + '; timing error requires a finite true–recovered crossing pair.')
        output = _node('recovery-output-' + side, _LABELS[side] + ' recovery outcomes',
                       'Curve summaries' + (' and ' + endpoints if endpoints else ''), state=output_state, lines=lines)
        analyses.append(dict(kind='recovery', fit=fit, outputs=[output]))
    if settings['assess_ivivc']:
        chosen = _models(sections['study_analysis'], lambda role: role.startswith('Assessed IVIVC'))
        lines = ['Fit the selected IVIVC to each study\'s calibration observations when its inputs are usable.']
        lines.append('IVIVC initialization: ' + initialization_description(settings) + '.')
        if any(result.source_details[side]['source_kind'] == 'ivivc' for side in sides):
            lines.append('This assessed IVIVC has a separate role from the reference-building IVIVC above.')
        if settings['approach_id'] == 'approach1':
            lines.append('Calibration interpolation: ' + settings['interpolation'] + '.')
        fit = _node('assessed-ivivc', 'Fit the assessed IVIVC',
                    get_approach_spec(settings['approach_id']).display_name + '; ' + METHOD_LABELS[settings['method']],
                    state=stage_state, lines=lines, models=chosen)
        outputs = []
        if settings.get('relationship'):
            lines = ['Error and coverage are reported only where generating truth is available.']
            for key, label in (('evaluation_times', 'Evaluation times'), ('response_levels', 'Response levels')):
                if key in settings:
                    lines.append(label + ': ' + _times(settings[key]) + '.')
            outputs.append(_node('relationship-output', 'IVIVC relationship', 'Relationship precision and variation across studies',
                state=output_state, lines=lines))
        if settings.get('assess_target'):
            outputs.append(_node('target-output', 'Independent target predictions', 'Fitted IVIVC plus independent target in vitro data',
                state=output_state, lines=['Use the same independent assessment target across candidate designs. '
                    'Report prediction precision, error where truth is available, and calculation availability.'],
                steps=[dict(title='Independent assessment target in vitro data', models=[]),
                       dict(title='Predict using this study\'s assessed IVIVC', models=[])]))
        analyses.append(dict(kind='ivivc', fit=fit, outputs=outputs))
    calculated = sections['calculated_results']['lines']
    return dict(phase='completed', assessed=assessed, proposed=bool(requested_future),
                simulated=bool(simulated_future),
                references=[references[side] for side in requested_future if references[side] is not None],
                retained=retained, allocations=allocations, simulation=simulation,
                observations=observations, truth=truth, analyses=analyses,
                results=_node('results', 'Comparison results', calculated[0],
                              state=output_state, lines=calculated[1:]))
