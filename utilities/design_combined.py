"""Request-scoped combined curve recovery and optional IVIVC assessment.

The adapter reuses calibration source preparation and observation contracts.
Only selected environments are prepared, and the combined runner generates
each proposed dataset once for all selected assessments.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from ivivc_core import DEFAULT_PREDICTION_METHODS, iter_model_specs
from study_design_core import (
    CombinedEnvironment, CombinedStudyRequest, compare_combined_designs,
)

from .design_calibration import (
    SIDES, CalibrationComparisonResult, _assessment_options,
    _build_calibration_candidates, _seed, _settings as _calibration_settings,
)
from .design_planning import PlanningInputError, _checked, _number, _recovery_endpoints
from .design_combined_references import prepare_combined_environments
from .design_combined_candidates import discover_generated_sides, expand_combined_candidates
from .design_combined_schedules import parse_combined_sampling, generate_combined_schedules
from .design_combined_workload import validate_combined_workload
from .design_combined_initialization import DEFAULT_RANDOM_STARTS, MAX_RANDOM_STARTS


@dataclass
class CombinedComparisonResult(CalibrationComparisonResult):
    request: CombinedStudyRequest | None


def _explicit_ivivc_choices(form, prefix, approaches):
    """Require the active Combined choices before shared helpers apply defaults."""
    approach = form.get(prefix + 'approach', '')
    if approach not in approaches:
        raise PlanningInputError('Choose an available IVIVC approach.', prefix + 'approach')
    if form.get(prefix + 'method', '') not in DEFAULT_PREDICTION_METHODS[approach]:
        raise PlanningInputError('Choose a prediction method available for this approach.', prefix + 'method')
    if approach == 'approach1' and form.get(prefix + 'interpolation', '') not in ('default', 'alternative', 'none'):
        raise PlanningInputError('Choose an Approach 1 interpolation scheme.', prefix + 'interpolation')


def combined_input_settings(form: Mapping, *, generation_only=False) -> dict:
    """Resolve active uploads without fitting or inspecting inactive controls."""
    if form.get('task', 'combined') != 'combined':
        raise PlanningInputError('Choose the combined study-assessment task.', 'task')
    recover = {side: _checked(form, 'combined_recover_' + side) for side in SIDES}
    ivivc = _checked(form, 'combined_ivivc')
    active = tuple(side for side in SIDES if recover[side] or ivivc)
    if not active:
        raise PlanningInputError('Select curve recovery for an environment or an IVIVC assessment.',
                                 'combined-assessments')
    candidate_sides = tuple(side for side in active
                           if form.get('combined_' + side + '_mode', 'prospective') != 'fixed')
    generated = discover_generated_sides(form, candidate_sides)
    if generation_only:
        active = generated
        if not active:
            raise PlanningInputError('Choose generation for at least one active candidate environment.',
                                     'combined-candidates')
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
    if ivivc and not generation_only:
        _explicit_ivivc_choices(form, 'combined_', ('approach1', 'approach2'))
    if sources.get('in_vivo') == 'ivivc':
        _explicit_ivivc_choices(form, 'combined_reference_ivivc_', ('approach1', 'approach2', 'approach3'))
    varied = tuple(side for side in active if modes[side] != 'fixed')
    return dict(
        active_sides=active, modes=modes, sources=sources,
        reference_updates=updates, future_required_sides=tuple(future_required),
        generated_sides=generated, generation_only=generation_only,
        candidate_sides=candidate_sides,
        recover_in_vitro=recover['in_vitro'], recover_in_vivo=recover['in_vivo'],
        assess_ivivc=ivivc and not generation_only,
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
            n_simulations=(0 if choices['generation_only'] else
                           _number(form, 'n_simulations', 100, integer=True, minimum=2, maximum=200)),
            random_seed=_number(form, 'random_seed', 12345, integer=True, minimum=0, maximum=2**32-1),
        )
    settings.update(choices)
    if choices['assess_ivivc']:
        settings['ivivc_random_initialization'] = _checked(form, 'combined_random_initialization')
        settings['ivivc_random_starts'] = (_number(form, 'combined_random_starts', DEFAULT_RANDOM_STARTS,
            integer=True, minimum=1, maximum=MAX_RANDOM_STARTS)
            if settings['ivivc_random_initialization'] else 0)
    registered = {spec.key for spec in iter_model_specs()}
    recovery_models, generation_models = {}, {}
    for side in choices['active_sides']:
        recover = choices['recover_' + side] and not choices['generation_only']
        generate = side in choices['generated_sides']
        if not recover and not generate:
            continue
        field = 'combined_' + side + '_recovery_model'
        model = form.get(field, 'exponential')
        if model not in registered:
            raise PlanningInputError('Choose a registered curve-recovery and schedule-generation model.', field)
        if recover:
            recovery_models[side] = model
        if generate:
            generation_models[side] = model
    settings['recovery_models'] = recovery_models
    settings['generation_models'] = generation_models
    # Endpoint reporting reuses the planning definitions, without accepting
    # response thresholds shared across different environment response scales.
    endpoint_fields = ('recovery_endpoints_present', 'recovery_t50',
                       'recovery_t90', 'recovery_tx_custom')
    if recovery_models:
        endpoint_form = {name: form['combined_' + name] for name in endpoint_fields
                         if 'combined_' + name in form}
        try:
            settings['recovery_endpoints'] = _recovery_endpoints(endpoint_form)
        except PlanningInputError as error:
            raise PlanningInputError(str(error), 'combined_' + error.field_id) from error
        settings['recovery_baselines'] = {
            side: _number(form, 'combined_' + side + '_baseline_time', 0., minimum=0.)
            for side in recovery_models
        } if settings['recovery_endpoints'] else {}
    else:
        settings['recovery_endpoints'], settings['recovery_baselines'] = [], {}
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


def _prepare_combined_candidates(form, *, generation_only=False, **inputs):
    """Use identical reference and schedule preparation for preview and comparison."""
    choices = combined_input_settings(form, generation_only=generation_only)
    canonical = _canonical_form(form, choices)
    try:
        settings = _settings(form, canonical, choices)
        candidates, manifest = expand_combined_candidates(form, canonical, settings)
        settings['candidate_manifest'] = manifest
        settings['requested_specification_count'] = manifest['specification_count']
        settings['requested_candidate_count'] = len(candidates)
        for candidate in candidates:
            for side, request in candidate['sides'].items():
                if (request['kind'] == 'manual' and settings['modes'][side] == 'prospective'
                        and not len(request['times'])):
                    raise PlanningInputError('A prospective dataset requires proposed sampling times.',
                                             request['field'] + 'times')
        settings['workload'] = validate_combined_workload(settings, candidates,
            prediction=inputs.get('prediction'), existing_in_vitro=inputs.get('existing_in_vitro'),
            existing_in_vivo=inputs.get('existing_in_vivo'))
        sampling = parse_combined_sampling(form, settings, candidates,
            existing_in_vitro=inputs.get('existing_in_vitro'), existing_in_vivo=inputs.get('existing_in_vivo'))
        settings['sampling'] = sampling
        source_inputs = {key: value for key, value in inputs.items() if key != 'prediction'}
        environments = prepare_combined_environments(
            form, canonical, settings, candidates, sampling=sampling, **source_inputs)
        resolved, outcomes, warnings = generate_combined_schedules(
            form, settings, candidates, environments, sampling)
        prepared = _build_calibration_candidates(canonical, settings, resolved,
            active_sides=settings['active_sides'], permit_incomplete_precision=True,
            prepared_environments=environments)
        combined = {(row['candidate'], row['side']): row for row in prepared.generation_outcomes}
        for row in outcomes:
            key = (row['candidate'], row['side'])
            combined[key] = {**combined.get(key, {}), **row}
        order = {row['name']: index for index, row in enumerate(candidates)}
        for outcome in combined.values():
            outcome.update(manifest['variants'][outcome['candidate']])
        prepared.generation_outcomes = sorted(combined.values(),
            key=lambda row: (order[row['candidate']], SIDES.index(row['side'])))
        prepared.warnings = list(dict.fromkeys(prepared.warnings + warnings))
        if len(prepared.designs) < len(candidates):
            prepared.warnings.append(
                'A candidate with an unavailable generated environment is not simulated. '
                'Its generation diagnostics remain listed; other complete candidates retain their assessments.')
        return prepared
    except PlanningInputError as error:
        raise PlanningInputError(str(error), _combined_field(error.field_id)) from error


def run_combined_generation(form: Mapping, **inputs):
    """Generate reviewable schedules without requiring companion or assessment inputs."""
    return _prepare_combined_candidates(form, generation_only=True, **inputs)


def run_combined_comparison(form: Mapping, *, existing_in_vitro=None, existing_in_vivo=None,
                            in_vitro_source=None, in_vivo_source=None,
                            in_vitro_profile=None, in_vivo_profile=None, prediction=None,
                            reference_in_vitro=None, reference_in_vivo=None,
                            reference_prediction=None, scaling_source=None, distribution=None,
                            progress_callback=None):
    """Generate or retain candidates, then assess each available complete combination."""
    if progress_callback is not None and not callable(progress_callback):
        raise TypeError('progress_callback must be callable or None.')
    if progress_callback is not None:
        progress_callback(dict(stage='preparing', completed=0, total=None))
    prepared = _prepare_combined_candidates(form,
        existing_in_vitro=existing_in_vitro, existing_in_vivo=existing_in_vivo,
        in_vitro_source=in_vitro_source, in_vivo_source=in_vivo_source,
        in_vitro_profile=in_vitro_profile, in_vivo_profile=in_vivo_profile, prediction=prediction,
        reference_in_vitro=reference_in_vitro, reference_in_vivo=reference_in_vivo,
        reference_prediction=reference_prediction, scaling_source=scaling_source, distribution=distribution)
    settings = prepared.settings
    total = len(prepared.designs) * settings['n_simulations']
    requested_total = settings['requested_candidate_count'] * settings['n_simulations']

    def report(event):
        if progress_callback is not None:
            progress_callback(dict(event, requested_total=requested_total,
                                   skipped=requested_total - total))

    report(dict(stage='preparing', completed=0, total=total))
    study = comparison = None
    try:
        assessment = (_assessment_options(settings, prediction=prediction, warnings=prepared.warnings)
                      if settings['assess_ivivc'] else None)
        if assessment is not None:
            assessment['analysis_config']['grid_search_num_points'] = settings['ivivc_random_starts']
        environments = {
            side: CombinedEnvironment(
                existing=prepared.analyzed_existing.get(side), reference=prepared.references.get(side),
                recovery_model_name=settings['recovery_models'].get(side))
            for side in settings['active_sides']
        }
        recovery = _recovery_options(settings, prepared)
        try:
            if prepared.designs:
                study = CombinedStudyRequest(prepared.designs, ivivc_options=assessment, **environments)
                comparison = compare_combined_designs(study, n_simulations=settings['n_simulations'],
                    random_state=_seed(settings['random_seed'], 30), recovery_options=recovery,
                    progress_callback=report if progress_callback is not None else None)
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
            if comparison is not None and requested and all(np.sum(summary['ivivc'].get(key, {}).get('truth_counts', ())) == 0
                                 for summary in comparison.summaries.values()):
                warnings.append(f'No generating truth was available for {key} evaluation. Precision and calculation availability remain assessable; error and coverage are unavailable, rather than zero.')
    for side in SIDES:
        prepared.references.setdefault(side, None)
        prepared.analyzed_existing.setdefault(side, None)
    report(dict(stage='summarizing', completed=total, total=total))
    return CombinedComparisonResult(settings, comparison, prepared.designs, prepared.references,
        prepared.source_fits, prepared.analyzed_existing, prepared.source_details,
        list(dict.fromkeys(warnings)), prepared.generation_outcomes, study)
