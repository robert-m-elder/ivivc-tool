"""Prepare Combined references without changing the simulation contracts.

Measured sources keep the calibration task's fixed transformation. Derived
in vivo references reuse planning's builders; their retained observations
already use the analyzed reference scale. Only independent priors are updated.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from ivivc_core import TimeCourse
from study_design_core import (
    EmpiricalTimeScaleDistribution, existing_observations_from_time_course,
)

from .design_calibration import (
    SIDES, PreparedCalibrationEnvironment, _course, _future_model,
    _prepare_calibration_environment, _seed,
)
from .design_planning import (
    PlanningInputError, _checked, _number, _prepare_completed, _update_reference,
)
from .design_reference_sources import build_ivivc_reference, build_scaling_reference


def _combined_reference_field(field, side, form):
    if field == 'ivivc_interpolation' and form.get('combined_reference_ivivc_approach', 'approach2') == 'approach2':
        # Approach 2 has no interpolation control. Its preprocessing errors
        # must point to the active response-scaling controls instead.
        return 'combined_normalization'
    roles = {
        'ivivc-calibration-file': 'combined-reference-calibration-file',
        'prediction-file': 'combined-reference-target-file',
        'scaling-source-file': 'combined-scaling-source-file',
        'time-scale-file': 'combined-time-scale-file',
        'completed-target-file': 'combined-existing-' + side.replace('_', '-') + '-file',
        'completed_error_mode': 'combined_' + side + '_historical_error',
        'normalization': 'combined_normalization',
        'first_time': 'combined_reference_first_time',
        'last_time': 'combined_reference_last_time',
        'reference_model_name': 'combined_in_vivo_model',
        'reference_allow_extrapolation': 'combined_in_vivo_allow_extrapolation',
    }
    if field in roles:
        return roles[field]
    if field is not None and field.startswith(('ivivc_', 'scaling_')):
        return 'combined_reference_' + field
    return field


def _reference_grid(form, candidates, old, sampling=None):
    first = _number(form, 'combined_reference_first_time', 0., minimum=0.)
    last = _number(form, 'combined_reference_last_time', 52., minimum=0.)
    if last <= first:
        raise PlanningInputError('Use an increasing in vivo reference range.',
                                 'combined_reference_last_time')
    if old is not None and (np.any(old.time < first) or np.any(old.time > last)):
        raise PlanningInputError(
            'Retained in vivo observations must lie within the selected reference range. '
            'No observation or reference boundary was moved.',
            'combined-existing-in-vivo-file')
    for row in candidates:
        request = row['sides'].get('in_vivo')
        if request is None or request['kind'] != 'manual':
            continue
        times = request['times']
        if np.any(times < first) or np.any(times > last):
            raise PlanningInputError(
                'Proposed in vivo times must lie within the selected reference range. '
                'No requested time or reference boundary was moved.', request['field'] + 'times')
    if sampling is not None:
        for field, values in (
            ('first_time', [sampling['first_time']]),
            ('last_time', [sampling['last_time']]),
            ('baseline_time', [sampling['baseline_time']]),
            ('fixed_times', sampling['fixed_times']),
        ):
            if np.any(np.asarray(values) < first) or np.any(np.asarray(values) > last):
                if field == 'first_time' and sampling['first_time_mode'] == 'latest_completed':
                    field = 'first_time_mode'
                raise PlanningInputError(
                    'Sampling opportunities, the milestone baseline, and required times must '
                    'lie within the explicit in vivo reference range.', 'combined_in_vivo_' + field)
    return np.linspace(first, last, 101)


def _derived_environment(form, canonical, settings, candidates, *, existing=None,
                         profile=None, reference_in_vitro=None, reference_in_vivo=None,
                         reference_prediction=None, scaling_source=None, distribution=None,
                         sampling=None):
    side = 'in_vivo'
    mode, source_kind = settings['modes'][side], settings['sources'][side]
    old = None if mode == 'prospective' else _course(existing, 'combined-existing-in-vivo-file')
    if old is not None:
        # No source-derived normalization belongs on these analyzed responses.
        old = TimeCourse(old.time, old.value, label=old.label,
                         observation_uncertainty=old.observation_uncertainty)
    grid = _reference_grid(form, candidates, old, sampling)
    controls = {key[len('combined_reference_'):]: value
                for key, value in form.items() if key.startswith('combined_reference_')}
    source_settings = {key: settings[key]
                       for key in ('normalization', 'one_minus', 'reference_draws')}
    source_settings.update(
        random_seed=_seed(settings['random_seed'], 20 + SIDES.index(side)),
        completed_times=() if old is None else old.time,
    )
    if source_kind == 'ivivc':
        for course, field in (
            (reference_in_vitro, 'combined-reference-calibration-file'),
            (reference_in_vivo, 'combined-reference-calibration-file'),
            (reference_prediction, 'combined-reference-target-file'),
        ):
            _course(course, field)
        if (reference_prediction.observation_uncertainty is not None
                and (reference_prediction is reference_in_vitro
                     or reference_prediction is reference_in_vivo)):
            raise PlanningInputError(
                'Target prediction measurements with SD/SEM must be independent of calibration measurements.',
                'combined-reference-target-file')
        reference_model_name = form.get('combined_in_vivo_model', 'exponential')
        if reference_model_name is None:
            raise PlanningInputError('Choose a registered in vivo reference model.',
                                     'combined_in_vivo_model')
        inputs = build_ivivc_reference(reference_in_vitro, reference_in_vivo,
            reference_prediction, controls, source_settings, grid,
            reference_model_name=reference_model_name,
            allow_reference_extrapolation=_checked(form, 'combined_in_vivo_allow_extrapolation'))
    else:
        _course(scaling_source, 'combined-scaling-source-file')
        if not isinstance(distribution, EmpiricalTimeScaleDistribution):
            raise PlanningInputError('Import the empirical time-scale distribution.',
                                     'combined-time-scale-file')
        inputs = build_scaling_reference(scaling_source, distribution, controls, source_settings, grid)
    future = (_future_model(canonical, side, profile)
              if side in settings['future_required_sides'] else None)
    details = dict(
        mode=mode, source_kind=source_kind, normalization=None, analyzed_source=None,
        reference_source=dict(inputs.details), source_fits=dict(inputs.source_fits),
        source_preprocessing=inputs.preprocessing,
        reference_time_range=inputs.reference.supported_time_range,
        source_parameter_draws=inputs.reference.n_draws,
    )
    warnings = list(inputs.warnings)
    warnings.append('Future independent measurement variability is simulated separately from '
                    'the generating reference.')
    if old is not None:
        warnings.append('Retained in vivo responses and SD/SEM use the analyzed reference scale '
                        'and are not normalized again.')
    return PreparedCalibrationEnvironment(inputs.reference, None, old, future, details, warnings)


def _completed_precision(course, canonical, settings, candidates, side, future, *, update):
    """Resolve explicit missing precision once; preserve unsupported outcomes otherwise."""
    if course is None or (not update and (course.observation_uncertainty is not None
                                         or settings['modes'][side] == 'fixed')):
        return course, []
    field = 'cal_' + side + '_historical_error'
    historical = canonical.get(field, 'supplied')
    if course.observation_uncertainty is None and historical not in ('supplied', 'future_model'):
        raise PlanningInputError('Choose a historical precision assumption.', field)
    if update or historical == 'future_model':
        completed_settings = dict(has_completed=True, completed_error_mode=historical)
        course, _, warnings = _prepare_completed(course, completed_settings, future, normalize=False)
        return course, [side + ': ' + warning for warning in warnings]
    added = any(row['sides'].get(side, {}).get('kind') == 'generated' or
                len(row['sides'].get(side, {}).get('times', ())) for row in candidates)
    if added:
        return course, [f'{side}: historical precision is unspecified. Assessments requiring a '
                        'common SD/SEM interpretation may be unavailable when new observations '
                        'are added; original observations and independent assessment outcomes are retained.']
    if settings.get('approach_id') == 'approach1':
        return course, [f'{side}: Approach 1 retains historical observations without supplied '
                        'precision; its ordinary mapping fit does not use response SD/SEM.']
    return course, []


def prepare_combined_environments(form, canonical, settings, candidates, *,
                                  existing_in_vitro=None, existing_in_vivo=None,
                                  in_vitro_source=None, in_vivo_source=None,
                                  in_vitro_profile=None, in_vivo_profile=None,
                                  reference_in_vitro=None, reference_in_vivo=None,
                                  reference_prediction=None, scaling_source=None,
                                  distribution=None, sampling=None):
    """Prepare references for candidate schedules and optional prior updates."""
    existing = dict(in_vitro=existing_in_vitro, in_vivo=existing_in_vivo)
    sources = dict(in_vitro=in_vitro_source, in_vivo=in_vivo_source)
    profiles = dict(in_vitro=in_vitro_profile, in_vivo=in_vivo_profile)
    prepared = {}
    for side in settings['active_sides']:
        spec = (sampling or {}).get(side)
        source_kind = settings['sources'][side]
        update = (settings['reference_updates'][side] == 'reweight_prior'
                  and settings['modes'][side] != 'prospective'
                  and source_kind not in ('existing', 'none'))
        prior_inputs = ((reference_in_vitro, reference_in_vivo, reference_prediction)
                        if source_kind == 'ivivc' else (scaling_source,)
                        if source_kind == 'scaling' else (sources[side],))
        try:
            if update and existing[side] is not None and any(
                    existing[side] is item for item in prior_inputs):
                raise PlanningInputError(
                    'Updating requires a reference built from independent source observations. '
                    'The retained observations cannot also supply that prior.',
                    'combined_' + side + '_reference_update')
            if source_kind in ('file', 'existing', 'none'):
                environment = _prepare_calibration_environment(
                    canonical, settings, candidates, side, existing=existing[side],
                    source=sources[side], profile=profiles[side], permit_incomplete_precision=True,
                    grid=None if spec is None else spec['grid'],
                    required_reference_times=None if spec is None else spec['required_reference_times'])
            else:
                environment = _derived_environment(
                    form, canonical, settings, candidates, existing=existing[side],
                    profile=profiles[side], reference_in_vitro=reference_in_vitro,
                    reference_in_vivo=reference_in_vivo, reference_prediction=reference_prediction,
                    scaling_source=scaling_source, distribution=distribution, sampling=spec)
            future = environment.future_model
            if future is None and side in settings['future_required_sides']:
                future = _future_model(canonical, side, profiles[side])
            old, historical_warnings = _completed_precision(
                environment.analyzed_existing, canonical, settings, candidates, side, future,
                update=update)
            warnings = environment.warnings + historical_warnings
            details = dict(environment.details, reference_update='none')
            reference = environment.reference
            if update:
                observations = existing_observations_from_time_course(old)
                reference, changed, prior = _update_reference(
                    reference, observations, future, source_kind=source_kind)
                details.update(reference_update='reweight_prior', prior_reference=prior,
                               adaptive_update=changed)
                warnings.append(f'{side}: cumulative retained observations reweight the independent '
                                'original reference once. Complete trajectory shapes stay unchanged, '
                                'and the same observed rows remain fixed in every simulated study.')
                if reference.n_draws == 1:
                    warnings.append(f'{side}: a deterministic reference cannot learn a new trajectory '
                                    'shape through reweighting. Inspect its agreement with retained observations.')
            elif source_kind == 'existing':
                details['reference_update'] = 'refit_completed'
                warnings.append(f'{side}: retained observations define the fitted reference once and '
                                'are not used again as a likelihood update. They remain fixed in every simulated study.')
            prepared[side] = replace(environment, reference=reference, analyzed_existing=old,
                                     future_model=future, details=details,
                                     warnings=list(dict.fromkeys(warnings)))
        except PlanningInputError as error:
            raise PlanningInputError(str(error), _combined_reference_field(error.field_id, side, form)) from error
    return prepared
