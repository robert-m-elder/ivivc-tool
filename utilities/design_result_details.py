"""Shared model identities and active-setting records for design results.

Only retained inputs and prepared metadata are read here. This module never
fits a curve, changes precision, or interprets an inactive form control.
"""
from __future__ import annotations

import math

import numpy as np

from ivivc_core import get_model_spec


_SIDES = ('in_vitro', 'in_vivo')
_LABELS = {'in_vitro': 'In vitro', 'in_vivo': 'In vivo'}
_MODES = {'prospective': 'New study', 'additions': 'Add measurements to retained observations',
          'fixed': 'Retained observations only'}
_SOURCES = {'file': 'Separate measured source', 'existing': 'Retained observations',
            'none': 'No generating reference', 'ivivc': 'IVIVC prediction',
            'scaling': 'Empirical time scaling', 'measured': 'Measured in vivo data'}
_POLICIES = {'future_only': 'After the latest retained time', 'gap_fill': 'Earlier unmeasured times allowed'}
_UPDATES = {'none': 'No reweighting', 'reweight_prior': 'Reweight the independent prior once',
            'refit_completed': 'Fit retained observations once'}


def _number(value):
    if value is None:
        return 'Not recorded'
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return str(value)
    return f'{value:.8g}' if math.isfinite(value) else 'Unavailable'


def _times(values):
    return ', '.join(_number(value) for value in values) or 'None'


def _yes(value):
    return 'Yes' if value else 'No'


def _group(groups, label, rows):
    if rows:
        groups.append(dict(label=label, rows=rows))


def _model(models, role, key):
    if not key or any(item['role'] == role and item['model_name'] == key for item in models):
        return
    spec = get_model_spec(key)
    models.append(dict(role=role, model_name=spec.key, label=spec.display_name,
                       equation=spec.latex_equation or ''))


def _ivivc_models(models, prefix, settings):
    selection = settings.get('selection', '')
    approach = settings.get('approach_id') or selection.partition(':')[0]
    pair = settings.get('model_pair')
    token = selection.partition(':')[2]
    if approach == 'approach2':
        names = token.split('|') if token else []
        for index, side in enumerate(_SIDES):
            key = (pair.get(side + '_model') if pair else
                   names[min(index, len(names) - 1)] if names else settings.get('model_name'))
            _model(models, prefix + ' — ' + _LABELS[side].lower() + ' model', key)
    elif approach == 'approach1':
        _model(models, prefix + ' — time-mapping model', token or settings.get('model_name'))


def _derived_reference(models, groups, details, *, fit=None):
    kind = details.get('kind')
    rows = []
    if kind == 'ivivc':
        _ivivc_models(models, 'Generating-reference IVIVC', details)
        model = details.get('reference_model_name')
        if model is not None:
            _model(models, 'In vivo fitted generating-reference model', model)
            rows.extend([
                ('Generating-reference representation', 'Model fitted to IVIVC prediction trajectories'),
                ('Reference-model fit time range', _times(details['reference_model_fit_range'])),
                ('Fitted reference assessment time range', _times(details['reference_requested_range'])),
                ('Fitted reference extrapolation allowed', _yes(details['reference_allow_extrapolation'])),
                ('Fitted reference extrapolation used', _yes(details['reference_extrapolation_used'])),
            ])
            summary = details['reference_model_fit_summary']
            rows.extend([
                ('Usable fitted IVIVC trajectories / requested',
                 f"{summary['successful_draws']} / {summary['requested_draws']}"),
                ('Unavailable reference-model trajectories', str(summary['failed_draws'])),
                ('Original reference weight excluded by model fitting or evaluation',
                 f"{100 * summary['lost_weight']:.3g}%"),
            ])
        for key, label in (('selection', 'Generating-reference IVIVC selection'),
                           ('method', 'Generating-reference prediction method')):
            if key in details:
                rows.append((label, str(details[key])))
        if details.get('deterministic') is not None:
            rows.append(('Deterministic generating-reference construction', _yes(details['deterministic'])))
        if 'available_time_range' in details:
            rows.append(('Original IVIVC prediction time range' if model is not None else
                         'Available generating-reference in vivo time range',
                         _times(details['available_time_range'])))
    elif kind == 'scaling':
        key = getattr(fit, 'model_name', None)
        if key is None:
            key = next((value for label, value in details.get('rows', ()) if label == 'In vitro source model'), None)
        _model(models, 'In vitro time-scaling source model', key)
    # These rows retain controls that are not otherwise present in settings,
    # while fitted parameters/metrics stay in their existing source tables.
    wanted = {'Calibration interpolation', 'Time-scale ratio', 'Empirical ratio records',
              'Positive-weight ratio records', 'Fitted source extrapolation allowed'}
    rows.extend((label, str(value)) for label, value in details.get('rows', ()) if label in wanted)
    _group(groups, 'Generating-reference construction', rows)


def _precision(course):
    if course is None:
        return []
    precision = getattr(course, 'observation_uncertainty', None)
    rows = [('Retained rows / distinct times', f'{len(course.time)} / {len(np.unique(course.time))}')]
    if precision is None:
        rows.append(('Retained observation precision', 'Unspecified'))
    else:
        mean = precision.response_kind == 'mean'
        text = 'SEM of reported means' if mean else 'Individual observation SD'
        if precision.source == 'future_model_assumption':
            text += '; explicitly assumed from the future variability model'
        rows.append(('Retained observation precision', text))
        counts = precision.replicate_counts
        rows.append(('Reported independent counts per retained row', 'Not reported' if counts is None else _times(counts)))
    return rows


def _variability(model):
    if model is None:
        return []
    if model.kind == 'constant_cv':
        rows = [('Future individual CV (fraction)', _number(model.value)),
                ('Minimum future individual SD (floor)', _number(model.minimum_sd))]
    elif model.kind == 'time_profile_sd':
        rows = [('Future individual variability', 'Time-dependent SD; nearest-time lookup with endpoint extension'),
                ('SD profile times', _times(model.profile_times)), ('Individual SD at profile times', _times(model.profile_sd))]
    else:
        rows = [('Future individual SD', _number(model.value))]
    return rows


def _assessment_groups(groups, settings):
    if not settings.get('assess_ivivc', 'approach_id' in settings):
        return
    rows = []
    for key, label in (('relationship', 'Assess relationship'), ('assess_target', 'Assess independent targets')):
        if key in settings:
            rows.append((label, _yes(settings[key])))
    if settings.get('relationship'):
        for key, label in (('evaluation_times', 'Relationship evaluation times'),
                           ('response_levels', 'Relationship response levels')):
            if key in settings:
                rows.append((label, _times(settings[key])))
    _group(groups, 'Requested IVIVC outputs', rows)
    target = settings.get('target_input') if settings.get('assess_target') else None
    if target is not None:
        rows = []
        for key, label in (('rows', 'Target input rows'), ('time_range', 'Target input time range'),
                           ('response_kind', 'Target response interpretation'),
                           ('precision', 'Target input precision'),
                           ('supplied_sigma_range', 'Supplied target uncertainty range'),
                           ('analyzed_sigma_range', 'Analyzed target uncertainty range'),
                           ('independent_count_range', 'Reported target independent-count range')):
            if key in target:
                value = target[key]
                text = 'Not reported' if value is None else (_times(value) if isinstance(value, (list, tuple, np.ndarray)) else str(value))
                rows.append((label, text))
        _group(groups, 'Independent target inputs', rows)


def _timing_rows(details):
    rows = []
    for requirement in details.get('requirements', ()):
        rule = str(requirement.get('kind', '')).replace('_', ' ')
        lower = requirement.get('lower_description')
        upper = requirement.get('upper_description')
        bounds = f'{lower} to {upper}' if lower is not None and upper is not None else ''
        count = requirement.get('minimum_count')
        scope = requirement.get('count_scope')
        description = '; '.join(value for value in (rule, bounds,
            '' if count is None else 'required count ' + _number(count),
            '' if scope is None else 'count scope ' + str(scope)) if value)
        rows.append((str(requirement.get('label', 'Timing requirement')), description))
    return rows


def _sampling_groups(groups, settings, outcomes):
    for side, spec in settings.get('sampling', {}).items():
        rows = []
        for key, label in (('first_time_mode', 'First opportunity selected by'),
                           ('first_time', 'First opportunity'), ('last_time', 'Last opportunity bound'),
                           ('time_step', 'Opportunity step'), ('baseline_time', 'Milestone baseline')):
            if key in spec:
                rows.append((label, str(spec[key]).replace('_', ' ') if key == 'first_time_mode' else _number(spec[key])))
        if 'future_policy' in spec:
            rows.append(('Addition policy', _POLICIES.get(spec['future_policy'], spec['future_policy'])))
        if 'manual_constraints_enabled' in spec:
            rows.append(('Inspect timing constraints for manual schedules', _yes(spec['manual_constraints_enabled'])))
        if spec.get('generated_requested') and 'include_zero' in spec:
            rows.append(('Time zero in generated new studies',
                         ('Include when feasible; counts within N' if spec['include_zero'] else
                          'No automatic zero requirement; explicit required times remain')
                         if settings.get('modes', {}).get(side) == 'prospective' else
                         'Not applicable; retained observations stay separate from N'))
        for key, label in (('fixed_times', 'Mandatory times'), ('excluded_times', 'Excluded new times')):
            if key in spec:
                rows.append((label, _times(spec[key])))
        _group(groups, _LABELS[side] + ' sampling controls', rows)
        # Bounds resolved for a given environment are common across candidate
        # outcomes; keep each retained requirement once instead of per design.
        timing = next((outcome.get('timing_details', {}) for outcome in outcomes
                       if outcome.get('side') == side and outcome.get('timing_details', {}).get('requirements')), {})
        _group(groups, _LABELS[side] + ' timing definitions', _timing_rows(timing))


def _planning(result, models, groups):
    settings = result.settings
    details = result.source_details
    kind = settings['reference_source']
    _model(models, 'In vivo schedule-generation and recovery model', settings['model_name'])
    if kind == 'measured':
        _model(models, 'In vivo measured-source model', getattr(result.fit, 'model_name', None))
    else:
        _derived_reference(models, groups, details, fit=result.fit)
    rows = [('Minimum / maximum total sampling times',
             f'{settings["min_times"]} / {settings["max_times"]}'),
            ('Include evenly spaced comparisons', _yes(settings['include_even']))]
    for key, label in (('manual_schedules', 'Manual schedules'),):
        if key in settings:
            rows.append((label, '; '.join(name + ': ' + _times(times)
                                         for name, times in settings[key].items()) or 'None'))
    if settings.get('has_completed'):
        adaptive = details.get('adaptive', {})
        if 'mode' in adaptive:
            rows.append(('Completed-observation reference update', _UPDATES.get(adaptive['mode'], adaptive['mode'])))
        for key, label in (('completed_error_mode', 'Missing completed-observation precision'),
                           ('first_time_mode', 'First opportunity selected by')):
            if key in settings:
                rows.append((label, str(settings[key]).replace('_', ' ')))
        rows.append(('Addition policy', _POLICIES.get(settings['future_policy'], settings['future_policy'])))
        rows.extend(_precision(result.completed_observations))
    if result.observation_model.kind == 'time_profile_sd':
        rows.extend(_variability(result.observation_model))
    _group(groups, 'Active planning choices', rows)
    _group(groups, 'Timing definitions', _timing_rows(result.timing_details))


def _comparison(result, task, models, groups):
    settings = result.settings
    combined = task == 'combined'
    active = settings.get('active_sides', _SIDES)
    outcomes = result.generation_outcomes
    if not combined or settings.get('assess_ivivc'):
        _ivivc_models(models, 'Assessed IVIVC', settings)
    for side in active:
        details = result.source_details[side]
        label = _LABELS[side]
        source_key = details.get('model')
        source_fit = result.source_fits.get(side)
        if source_key is None and source_fit is not None:
            source_key = source_fit.model_name
        if details['source_kind'] not in ('none', 'ivivc', 'scaling'):
            _model(models, label + ' source model', source_key)
        generation = settings.get('generation_models', {}).get(side)
        recovery = settings.get('recovery_models', {}).get(side)
        if combined:
            if generation is not None and generation == recovery:
                _model(models, label + ' schedule-generation and recovery model', generation)
            else:
                _model(models, label + ' schedule-generation model', generation)
                _model(models, label + ' independent recovery model', recovery)
        elif any(outcome['side'] == side and outcome['kind'] == 'generated' for outcome in outcomes):
            _model(models, label + ' schedule-generation model', source_key)
        derived = details.get('reference_source')
        if derived:
            fits = details.get('source_fits', {})
            _derived_reference(models, groups, derived, fit=fits.get('In vitro source'))
        rows = [('Study mode', _MODES.get(details['mode'], details['mode'])),
                ('Source of expected behavior', _SOURCES.get(details['source_kind'], details['source_kind']))]
        if 'reference_update' in details:
            rows.append(('Reference update', _UPDATES.get(details['reference_update'], details['reference_update'])))
        for key, text in (('allow_extrapolation', 'Fitted source extrapolation allowed'),
                          ('extrapolation_used', 'Fitted source extrapolation used')):
            if key in details:
                rows.append((text, _yes(details[key])))
        transform = details.get('normalization')
        if transform is not None:
            rows.append(('Fixed source/retained response transformation',
                         'Analyzed response = ' + _number(transform['slope']) +
                         ' × supplied response + ' + _number(transform['intercept'])))
        elif details['source_kind'] in ('ivivc', 'scaling'):
            rows.append(('Retained response scale', 'Supplied on the analyzed reference scale; not normalized again'))
        rows.extend(_precision(result.analyzed_existing.get(side)))
        # Future variability is common except for the candidate-specific
        # replicate allocation already recorded with each actual schedule.
        model = details.get('future_model')
        if model is None:
            model = next((getattr(design, side + '_observation_model') for design in result.designs.values()
                      if getattr(design, side + '_observation_model') is not None), None)
        variability = _variability(model)
        if details['mode'] == 'fixed':
            variability = [(label.replace('Future individual', 'Historical-precision model individual')
                            .replace('Minimum future individual', 'Historical-precision model minimum individual'), value)
                           for label, value in variability]
        rows.extend(variability)
        grid = details.get('generation_grid')
        if grid is not None and not combined:
            rows.extend((text, _number(grid[key])) for key, text in (
                ('first_time', 'First candidate-generation opportunity'),
                ('last_time_bound', 'Last candidate-generation opportunity bound'),
                ('time_step', 'Candidate-generation step')) if key in grid)
        _group(groups, label + ' active source and measurement settings', rows)
    _sampling_groups(groups, settings, outcomes)
    _assessment_groups(groups, settings)


def build_result_details(result, task):
    """Describe active roles and complementary settings without altering results.

    Existing task-specific input/provenance and candidate-allocation tables
    retain their full contents. These groups add settings that were missing
    from their principal input record, while fitted values remain elsewhere.
    """
    models, groups = [], []
    if task == 'study':
        _planning(result, models, groups)
    elif task in ('calibration', 'combined'):
        _comparison(result, task, models, groups)
    else:
        raise ValueError('Unknown design task: ' + str(task))
    return dict(model_descriptions=models, settings_groups=groups)
