"""Request-scoped combined curve recovery and optional IVIVC assessment.

The adapter reuses calibration source preparation and observation contracts.
Only selected environments are prepared, and the combined runner generates
each proposed dataset once for all selected assessments.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from ivivc_core import iter_model_specs
from study_design_core import (
    CombinedEnvironment, CombinedStudyRequest, compare_combined_designs,
)

from .design_calibration import (
    SIDES, CalibrationComparisonResult, _assessment_options,
    _build_calibration_candidates, _candidate_budget, _candidate_requests,
    _seed, _settings as _calibration_settings, _validate_prediction_and_workload,
)
from .design_planning import PlanningInputError, _checked, _number
from .design_combined_references import prepare_combined_environments


@dataclass
class CombinedComparisonResult(CalibrationComparisonResult):
    request: CombinedStudyRequest


def combined_input_settings(form: Mapping) -> dict:
    """Resolve active uploads without fitting or inspecting inactive controls."""
    if form.get('task', 'combined') != 'combined':
        raise PlanningInputError('Choose the combined study-assessment task.', 'task')
    recover = {side: _checked(form, 'combined_recover_' + side) for side in SIDES}
    ivivc = _checked(form, 'combined_ivivc')
    active = tuple(side for side in SIDES if recover[side] or ivivc)
    if not active:
        raise PlanningInputError('Select curve recovery for an environment or an IVIVC assessment.',
                                 'combined-assessments')
    modes, sources, updates = {}, {}, {}
    future_required = []
    for side in active:
        prefix = 'combined_' + side + '_'
        mode = form.get(prefix + 'mode', 'prospective')
        if mode not in ('prospective', 'additions', 'fixed'):
            raise PlanningInputError('Choose a prospective study, additions, or fixed existing observations.',
                                     prefix + 'mode')
        source = form.get(prefix + 'source', 'file' if mode == 'prospective' else 'existing')
        supported = ('file', 'existing', 'none', 'ivivc', 'scaling') if side == 'in_vivo' else ('file', 'existing', 'none')
        if (source not in supported
                or (source == 'existing' and mode == 'prospective')
                or (source == 'none' and mode != 'fixed')):
            raise PlanningInputError('Choose an available source; only a fixed environment may omit its reference.',
                                     prefix + 'source')
        modes[side], sources[side] = mode, source
        update = (form.get(prefix + 'reference_update', 'none')
                  if mode != 'prospective' and source in ('file', 'ivivc', 'scaling') else 'none')
        if update not in ('none', 'reweight_prior'):
            raise PlanningInputError('Choose whether retained observations update the separate prior.',
                                     prefix + 'reference_update')
        updates[side] = update
        historical = (form.get(prefix + 'historical_error', 'supplied')
                      if mode == 'additions' or update == 'reweight_prior' else 'supplied')
        if historical not in ('supplied', 'future_model'):
            raise PlanningInputError('Choose a historical precision assumption.', prefix + 'historical_error')
        if mode != 'fixed' or (update == 'reweight_prior' and historical == 'future_model'):
            future_required.append(side)
    varied = tuple(side for side in active if modes[side] != 'fixed')
    return dict(
        active_sides=active, modes=modes, sources=sources,
        reference_updates=updates, future_required_sides=tuple(future_required),
        recover_in_vitro=recover['in_vitro'], recover_in_vivo=recover['in_vivo'],
        assess_ivivc=ivivc,
        varied_environment='both' if len(varied) == 2 else varied[0] if varied else 'none',
    )


def _canonical_form(form, choices):
    """Map this task's controls to shared helpers without reading old task values."""
    canonical = {'cal_' + key[len('combined_'):]: value
                 for key, value in form.items() if key.startswith('combined_')}
    for name in ('reference_draws', 'n_simulations', 'random_seed'):
        if name in form:
            canonical[name] = form[name]
    canonical.update(task='calibration', varied_environment=choices['varied_environment'])
    for side in choices['active_sides']:
        canonical['cal_' + side + '_mode'] = choices['modes'][side]
        canonical['cal_' + side + '_source'] = choices['sources'][side]
    return canonical


def _settings(form, canonical, choices):
    if choices['assess_ivivc']:
        # The legacy task always varies a side. Its IVIVC validation is also
        # applicable when this task compares fixed-only baselines.
        settings = _calibration_settings(dict(canonical,
            varied_environment=(choices['varied_environment']
                                if choices['varied_environment'] != 'none' else 'in_vivo')))
    else:
        normalization = form.get('combined_normalization', 'none')
        if normalization not in ('none', 'initial_value', 'min_max'):
            raise PlanningInputError('Choose a supported fixed response normalization.',
                                     'combined_normalization')
        settings = dict(
            normalization=normalization, one_minus=_checked(form, 'combined_one_minus'),
            reference_draws=_number(form, 'reference_draws', 100, integer=True, minimum=2, maximum=200),
            n_simulations=_number(form, 'n_simulations', 100, integer=True, minimum=2, maximum=200),
            random_seed=_number(form, 'random_seed', 12345, integer=True, minimum=0, maximum=2**32-1),
        )
    settings.update(choices)
    registered = {spec.key for spec in iter_model_specs()}
    recovery_models = {}
    for side in SIDES:
        if not choices['recover_' + side]:
            continue
        field = 'combined_' + side + '_recovery_model'
        model = form.get(field, 'exponential')
        if model not in registered:
            raise PlanningInputError('Choose a registered independent curve-recovery model.', field)
        recovery_models[side] = model
    settings['recovery_models'] = recovery_models
    return settings


def _combined_field(field):
    """Keep shared-helper validation attached to this task's visible control."""
    if field is None:
        return None
    roles = {'cal-target-file': 'combined-target-file',
             'calibration-candidates': 'combined-candidates'}
    for side in SIDES:
        name = side.replace('_', '-')
        roles.update({
            'existing-' + name + '-file': 'combined-existing-' + name + '-file',
            'cal-' + name + '-source-file': 'combined-' + name + '-source-file',
            'calibration-' + name + '-sd-profile-file': 'combined-' + name + '-sd-profile-file',
        })
    if field in roles:
        return roles[field]
    if field.startswith('cal_'):
        return 'combined_' + field[len('cal_'):]
    return field


def _recovery_options(settings, prepared):
    options = {}
    for index, side in enumerate(SIDES):
        if side not in settings['recovery_models']:
            continue
        reference = prepared.references.get(side)
        if reference is not None:
            times = reference.time_grid.copy()
        else:
            times = np.unique(prepared.analyzed_existing[side].time)
            if len(times) > 101:
                # Retain actual observed coordinates and both endpoints. The
                # fixed data have no reference from which to invent truth.
                times = times[np.linspace(0, len(times) - 1, 101, dtype=int)]
                prepared.warnings.append(
                    f'{side}: curve precision is evaluated at 101 retained time coordinates spanning the fixed observations.')
        options[side] = dict(
            evaluation_times=times, fallback_grid_search=True,
            grid_search_config=dict(num_points=25, num_cores=1,
                                    random_state=_seed(settings['random_seed'], 50 + index)),
        )
        prepared.source_details[side]['recovery_model'] = settings['recovery_models'][side]
        prepared.source_details[side]['recovery_evaluation_times'] = times.copy()
    return options


def run_combined_comparison(form: Mapping, *, existing_in_vitro=None, existing_in_vivo=None,
                            in_vitro_source=None, in_vivo_source=None,
                            in_vitro_profile=None, in_vivo_profile=None, prediction=None,
                            reference_in_vitro=None, reference_in_vivo=None,
                            reference_prediction=None, scaling_source=None, distribution=None):
    """Prepare manual candidates and retain separate outcomes for each assessment."""
    choices = combined_input_settings(form)
    canonical = _canonical_form(form, choices)
    try:
        settings = _settings(form, canonical, choices)
        candidates = _candidate_requests(canonical, settings, generation_only=True)
        for candidate in candidates:
            for side, request in candidate['sides'].items():
                if request['kind'] != 'manual':
                    raise PlanningInputError('Enter explicit sampling times for this combined candidate.',
                                             request['field'] + 'times')
                if settings['modes'][side] == 'prospective' and not len(request['times']):
                    raise PlanningInputError('A prospective dataset requires proposed sampling times.',
                                             request['field'] + 'times')
        _candidate_budget(settings, candidates)
        if settings['assess_ivivc']:
            _validate_prediction_and_workload(settings, candidates, prediction=prediction,
                existing_in_vitro=existing_in_vitro, existing_in_vivo=existing_in_vivo)
        environments = prepare_combined_environments(form, canonical, settings, candidates,
            existing_in_vitro=existing_in_vitro, existing_in_vivo=existing_in_vivo,
            in_vitro_source=in_vitro_source, in_vivo_source=in_vivo_source,
            in_vitro_profile=in_vitro_profile, in_vivo_profile=in_vivo_profile,
            reference_in_vitro=reference_in_vitro, reference_in_vivo=reference_in_vivo,
            reference_prediction=reference_prediction, scaling_source=scaling_source,
            distribution=distribution)
        prepared = _build_calibration_candidates(canonical, settings, candidates,
            active_sides=settings['active_sides'], permit_incomplete_precision=True,
            prepared_environments=environments)
        assessment = (_assessment_options(settings, prediction=prediction, warnings=prepared.warnings)
                      if settings['assess_ivivc'] else None)
        environments = {
            side: CombinedEnvironment(
                existing=prepared.analyzed_existing.get(side), reference=prepared.references.get(side),
                recovery_model_name=settings['recovery_models'].get(side))
            for side in settings['active_sides']
        }
        recovery = _recovery_options(settings, prepared)
        try:
            study = CombinedStudyRequest(prepared.designs, ivivc_options=assessment, **environments)
            comparison = compare_combined_designs(study, n_simulations=settings['n_simulations'],
                random_state=_seed(settings['random_seed'], 30), recovery_options=recovery)
        except (ValueError, RuntimeError, TypeError, FloatingPointError) as error:
            raise PlanningInputError(f'Combined comparison could not be completed: {error}',
                                     'combined-candidates') from error
    except PlanningInputError as error:
        raise PlanningInputError(str(error), _combined_field(error.field_id)) from error

    warnings = prepared.warnings
    if len(settings['active_sides']) == 2:
        warnings.append('Generating references in the two environments are assumed independent. Existing observations remain fixed; only proposed independent observations are simulated.')
    else:
        warnings.append('Existing observations remain fixed; only proposed independent observations are simulated. Source observations do not become study measurements unless explicitly retained as existing data.')
    if settings['assess_ivivc']:
        if settings['approach_id'] == 'approach1':
            warnings.append('Approach 1 uses the ordinary shared interpolation and time-mapping fit. Experimental response uncertainty drives simulated measurements, not weighting or propagation within that fit. Independent curve recovery keeps its own precision requirements and outcomes.')
        for key, requested in (('relationship', settings['relationship']), ('prediction', settings['assess_target'])):
            if requested and all(np.sum(summary['ivivc'].get(key, {}).get('truth_counts', ())) == 0
                                 for summary in comparison.summaries.values()):
                warnings.append(f'No generating truth was available for {key} evaluation. Precision and calculation availability remain assessable; error and coverage are unavailable, rather than zero.')
    for side in SIDES:
        prepared.references.setdefault(side, None)
        prepared.analyzed_existing.setdefault(side, None)
    return CombinedComparisonResult(settings, comparison, prepared.designs, prepared.references,
        prepared.source_fits, prepared.analyzed_existing, prepared.source_details,
        list(dict.fromkeys(warnings)), prepared.generation_outcomes, study)
