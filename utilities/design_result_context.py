"""Plain-language context for completed study-design comparisons.

Descriptions use retained source, sampling, and assessment metadata. They do
not infer observations from reference curves or treat assessed fits as successes.
"""
from __future__ import annotations

from .design_combined_overview import completed_combined_overview


_SIDES = ('in_vitro', 'in_vivo')
_LABELS = {'in_vitro': 'In vitro', 'in_vivo': 'In vivo'}
_MODES = {'prospective': 'New study', 'additions': 'Add to retained observations',
          'fixed': 'Retained observations only'}
_SOURCES = {'measured': 'Measured in vivo source data', 'file': 'Separate measured source data',
            'existing': 'Retained observations', 'none': 'No generating reference',
            'ivivc': 'IVIVC prediction from target in vitro data',
            'scaling': 'In vitro source with supplied time-scale ratios'}


def _join(values):
    values = list(values)
    if len(values) < 2:
        return ''.join(values)
    return ', '.join(values[:-1]) + ' and ' + values[-1]


def _models(descriptions, roles):
    """Use the supplied registry display names while retaining environment roles."""
    rows = [item for item in descriptions if roles(item['role'])]
    labels = []
    for item in rows:
        role, label = item['role'], item['label']
        side = ('In vitro' if 'in vitro' in role.lower() else
                'In vivo' if 'in vivo' in role.lower() else '')
        text = side + ': ' + label if side else label
        if text not in labels:
            labels.append(text)
    return '; '.join(labels)


def _reference(kind, side, *, completed=False):
    label = _LABELS[side].lower()
    if kind == 'ivivc':
        return ('The specified reference-building IVIVC was applied to target in vitro data '
                'to predict the assumed in vivo reference.')
    if kind == 'scaling':
        return ('Fitted in vitro behavior was scaled using the supplied time-scale ratios '
                'to form the assumed in vivo reference.')
    if kind == 'none':
        return f'Retained {label} observations were used without an assumed generating reference.'
    if kind == 'existing' or completed:
        return f'A model fitted to the retained {label} observations supplied the assumed {label} reference.'
    return f'A model fitted to measured {label} source data supplied the assumed {label} reference.'


def _outcomes(settings, *, combined=False):
    outcomes = []
    if combined:
        outcomes.extend(_LABELS[side].lower() + ' curve recovery'
                        for side in _SIDES if side in settings.get('recovery_models', {}))
    if not combined or settings.get('assess_ivivc'):
        if settings.get('relationship'):
            outcomes.append('the IVIVC relationship')
        if settings.get('assess_target'):
            outcomes.append('independent target predictions')
    return outcomes


def _has_additions(designs, sides):
    return any(len(getattr(design, side + '_times')) for design in designs.values() for side in sides)


def _planning_additions(result):
    if result.completed_observations is None:
        return bool(result.schedules)
    retained = result.completed_observations.time
    for times in result.schedules.values():
        for time in times:
            if all(abs(float(time) - float(old)) > 1e-12 for old in retained):
                return True
    return False


def _calculation(result, requested):
    comparison = result.comparison
    assessed = 0 if comparison is None else len(comparison.results)
    noun = 'design' if requested == 1 else 'designs'
    if not assessed:
        return f'{requested} {noun} requested; none assessed.'
    count = comparison.metadata.get('n_simulations')
    if count is None:
        counts = {getattr(item, 'n_simulations', None) for item in comparison.results.values()}
        if len(counts) == 1:
            count = counts.pop()
    text = f'{requested} {noun} requested; {assessed} assessed.'
    if count is not None:
        text += f' {int(count)} simulated studies per assessed design.'
    return text


def _interpretation(*, missing_truth=False):
    return [
        'Results depend on the supplied references, models, and measurement assumptions.',
        ('Outcomes are not combined into an overall ranking; errors and coverage that need '
         'missing generating truth remain unavailable.' if missing_truth else
         'The comparison reports separate outcomes and does not assign an overall ranking.'),
    ]


def _planning(result, descriptions):
    settings, details = result.settings, result.source_details
    completed = result.completed_observations is not None
    refit = details.get('adaptive', {}).get('mode') == 'refit_completed'
    kind = settings['reference_source']
    source = 'Retained in vivo observations' if refit else _SOURCES[kind]
    narrative = [_reference(kind, 'in_vivo', completed=refit)]
    if completed and not refit:
        narrative[0] += ' The retained in vivo observations updated the reference weights once.'
    assessed = result.comparison is not None and bool(result.comparison.results)
    if assessed:
        new_times = _planning_additions(result)
        if new_times:
            workflow = ('Candidate in vivo sampling schedules were compared by simulating new measurements '
                        'and checking how well the recovery model recovered the assumed behavior.')
            if completed:
                workflow += ' Retained observations stayed fixed.'
        else:
            workflow = ('The candidate schedules used the retained observations unchanged; '
                        'no new measurements were simulated.')
    else:
        workflow = ('No candidate schedules were assessed. Available reference information and '
                    'schedule diagnostics remain available.')
    narrative.append(workflow)
    choices = [('Reference source', source),
               ('Study mode', 'Add to retained in vivo observations' if completed else 'New in vivo study')]
    recovery = _models(descriptions, lambda role: 'recovery' in role.lower())
    if recovery:
        choices.append(('Generation and recovery model', recovery))
    reference = _models(descriptions, lambda role: 'recovery' not in role.lower())
    if reference:
        choices.append(('Reference-building models', reference))
    if kind == 'ivivc' and not reference:
        choices.append(('Reference construction', 'IVIVC prediction without a fitted model family'))
    choices.append(('Assessment', 'In vivo curve recovery'))
    requested = ((settings['max_times'] - settings['min_times'] + 1) *
                 (2 if settings.get('include_even') else 1) +
                 len(settings.get('manual_schedules', {})))
    return dict(narrative=narrative, choices=choices, interpretation=_interpretation(),
                calculation=_calculation(result, requested))


def _comparison(result, task, descriptions):
    combined = task == 'combined'
    settings = result.settings
    sides = tuple(side for side in _SIDES if side in settings.get('active_sides', _SIDES))
    source_sentences, choices = [], []
    missing_truth = False
    retained = False
    for side in sides:
        details = result.source_details[side]
        kind, mode = details['source_kind'], details['mode']
        model_reference = details.get('reference_source', {}).get('reference_model_name')
        if combined and kind == 'ivivc' and model_reference:
            source_sentences.append(
                'The specified reference-building IVIVC predicted in vivo trajectories from '
                'target in vitro data. A fitted in vivo reference model supplied the assumed '
                'behavior used for study design and assessment.')
        else:
            source_sentences.append(_reference(kind, side))
        retained = retained or result.analyzed_existing.get(side) is not None
        missing_truth = missing_truth or kind == 'none'
        value = _MODES[mode] + '; ' + _SOURCES[kind]
        if details.get('reference_update') == 'reweight_prior':
            value += '; retained observations reweight the prior once'
        choices.append((_LABELS[side] + ' study and reference', value))
    narrative = [' '.join(source_sentences)]
    assessed = result.comparison is not None and bool(result.comparison.results)
    outcomes = _outcomes(settings, combined=combined)
    if assessed:
        if _has_additions(result.designs, sides):
            workflow = 'Simulated studies compared candidate measurement allocations for ' + _join(outcomes) + '.'
            if retained:
                workflow += ' Retained observations stayed fixed; only proposed measurements were simulated.'
        else:
            workflow = ('Candidate allocations were assessed for ' + _join(outcomes) +
                        ' using retained observations unchanged; no new measurements were simulated.')
    else:
        workflow = ('No complete candidate schedule was available, so the requested assessments '
                    'were not simulated. Known sampling times and generation diagnostics remain available.')
    narrative.append(workflow)
    reference = _models(descriptions, lambda role: 'source model' in role.lower() or
                        role.startswith('Generating-reference'))
    if reference:
        choices.append(('Reference-building models', reference))
    fitted_reference = _models(descriptions, lambda role: 'fitted generating-reference' in role.lower())
    if fitted_reference:
        choices.append(('Fitted generating-reference models', fitted_reference))
    recovery = _models(descriptions, lambda role: 'recovery' in role.lower())
    if recovery:
        choices.append(('Generation and recovery models', recovery))
    generation = _models(descriptions, lambda role: 'schedule-generation' in role.lower()
                         and 'recovery' not in role.lower())
    if generation:
        choices.append(('Schedule-generation models', generation))
    assessed_models = _models(descriptions, lambda role: role.startswith('Assessed IVIVC'))
    if assessed_models:
        choices.append(('Assessed IVIVC models', assessed_models))
    choices.append(('Assessments', _join(outcomes)))
    requested = settings.get('requested_candidate_count', len(result.designs))
    context = dict(narrative=narrative, choices=choices,
                   interpretation=_interpretation(missing_truth=missing_truth),
                   calculation=_calculation(result, requested))
    if combined:
        context['overview'] = completed_combined_overview(result, descriptions, context)
    return context


def build_result_context(result, task, model_descriptions):
    """Return concise context from the actual retained result and model roles."""
    if task == 'study':
        return _planning(result, model_descriptions)
    if task in ('calibration', 'combined'):
        return _comparison(result, task, model_descriptions)
    raise ValueError('Unknown design task: ' + str(task))
