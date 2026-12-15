"""Generate and inspect Combined schedules using the shared numerical APIs.

Environment references and retained observations arrive already prepared. This
adapter never refits a source, changes historical precision, or chooses an IVIVC.
The returned explicit requests reuse the ordinary candidate assembly path.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import re

import numpy as np

from study_design_core import (
    DesignConstraints, PlanningContext, SamplingWindow,
    evaluate_timing_requirements, existing_observations_from_time_course,
    fit_reference_model_ensemble, optimize_local_i_optimal_designs,
    optimize_timing_constrained_designs, resolve_timing_requirements,
)

from .design_calibration import SIDES, _course, _seed
from .design_planning import PlanningInputError, _checked, _number, _times
from .design_timing import MAX_TIMING_SEARCH_STATES, _description, parse_timing_requirements


_TIME_ATOL = 1e-12


def _matches(times, other):
    return np.isclose(np.asarray(times)[:, None], np.asarray(other)[None, :],
                      rtol=0., atol=_TIME_ATOL)


def _without(times, other):
    values = np.asarray(times, dtype=float)
    return values[~_matches(values, other).any(axis=1)]


def _field(request, suffix):
    field = request['field'] + suffix
    return 'combined_' + field[4:] if field.startswith('cal_') else field


def _timing_field(side, field):
    return (f'combined-{side}-timing-requirements' if field == 'timing-requirements'
            else f'combined_{side}_' + field if field else None)


def parse_combined_sampling(form, settings, candidates, *, existing_in_vitro=None,
                            existing_in_vivo=None):
    """Parse only active per-environment controls, without fitting a source.

    ``grid`` retains the raw opportunities, including exclusions, so reference
    preparation sees the full requested horizon. ``fixed_times`` are explicit
    mandatory coordinates; a coordinate already in history adds no measurement.
    """
    supplied = dict(in_vitro=existing_in_vitro, in_vivo=existing_in_vivo)
    sampling = {}
    for side in settings['active_sides']:
        if settings['modes'][side] == 'fixed':
            continue
        prefix = f'combined_{side}_'
        generated = any(row['sides'].get(side, {}).get('kind') == 'generated'
                        for row in candidates)
        manual_constraints = _checked(form, prefix + 'constraints')
        if not generated and not manual_constraints:
            continue
        retained = settings['modes'][side] == 'additions'
        include_zero = False
        if generated and not retained:
            choice = form.get(prefix + 'include_zero', 'on')
            if choice not in ('on', 'off'):
                raise PlanningInputError('Choose whether generated new studies include time zero when feasible.',
                                         prefix + 'include_zero')
            include_zero = choice == 'on'
        old = (_course(supplied[side], 'combined-existing-' + side.replace('_', '-') + '-file')
               if retained else None)
        history = np.array([], dtype=float) if old is None else np.unique(old.time)
        latest = None if old is None else float(history[-1])
        mode = form.get(prefix + 'first_time_mode', 'specified') if retained else 'specified'
        if mode not in ('specified', 'latest_completed'):
            raise PlanningInputError('Choose a specified first time or the latest retained time.',
                                     prefix + 'first_time_mode')
        first = (latest if mode == 'latest_completed' else
                 _number(form, prefix + 'first_time', 0., minimum=0.))
        last = _number(form, prefix + 'last_time', 52., minimum=0.)
        step = _number(form, prefix + 'time_step', 2., minimum=0.)
        baseline = _number(form, prefix + 'baseline_time', 0., minimum=0.)
        if first > last or baseline >= last:
            raise PlanningInputError('The last time must follow the milestone baseline and not precede the first opportunity.',
                                     prefix + 'last_time')
        if step <= 0:
            raise PlanningInputError('Use a positive time step.', prefix + 'time_step')
        span = (last - first) / step
        if not np.isfinite(span) or span >= 500 - 1e-10:
            raise PlanningInputError('Use at most 500 candidate opportunities.', prefix + 'time_step')
        grid = first + np.arange(int(np.floor(span + 1e-10)) + 1) * step
        grid[np.isclose(grid, last, rtol=0., atol=1e-10 * max(1., last))] = last
        if len(grid) > 1 and np.any(np.diff(grid) <= _TIME_ATOL):
            raise PlanningInputError('Use opportunities distinct at the time-matching tolerance of 1e-12.',
                                     prefix + 'time_step')
        fixed = _times(form.get(prefix + 'fixed_times', ''), prefix + 'fixed_times')
        excluded = _times(form.get(prefix + 'excluded_times', ''), prefix + 'excluded_times')
        for values, name in ((fixed, 'fixed_times'), (excluded, 'excluded_times')):
            if np.any(values < 0) or (len(values) > 1 and np.any(np.diff(values) <= _TIME_ATOL)):
                raise PlanningInputError('Use nonnegative times distinct at the time-matching tolerance of 1e-12.',
                                         prefix + name)
        proposed_fixed = _without(fixed, history)
        if np.any(proposed_fixed < first) or np.any(proposed_fixed > last):
            raise PlanningInputError('Mandatory new times must lie within the opportunity range.',
                                     prefix + 'fixed_times')
        if _matches(proposed_fixed, excluded).any():
            raise PlanningInputError('An excluded time is also mandatory for a new measurement.',
                                     prefix + 'fixed_times')
        policy = form.get(prefix + 'future_policy', 'future_only') if retained else 'future_only'
        if policy not in ('future_only', 'gap_fill'):
            raise PlanningInputError('Choose future-only additions or gap filling.', prefix + 'future_policy')
        if retained and policy == 'future_only' and np.any(proposed_fixed <= latest + _TIME_ATOL):
            raise PlanningInputError('Mandatory new times must follow the latest retained time, or use gap filling.',
                                     prefix + 'fixed_times')
        timing_form = {key[len(prefix):]: value for key, value in form.items()
                       if key.startswith(prefix + 'timing_')}
        try:
            requirements = parse_timing_requirements(timing_form,
                dict(baseline_time=baseline, first_time=first))
        except PlanningInputError as error:
            raise PlanningInputError(str(error), _timing_field(side, error.field_id)) from error
        if requirements and retained and policy == 'gap_fill':
            raise PlanningInputError('Timing requirements currently apply to future-only additions. '
                                     'Choose future-only planning or remove the timing requirements.',
                                     prefix + 'future_policy')
        sampling[side] = dict(
            grid=grid, first_time=first, last_time=last, time_step=step,
            first_time_mode=mode, baseline_time=baseline, fixed_times=fixed,
            excluded_times=excluded, future_policy=policy, timing_form=timing_form,
            requirements=requirements, generated_requested=generated,
            include_zero=include_zero,
            manual_constraints_enabled=manual_constraints,
            completed_times=history, latest_completed_time=latest,
            required_reference_times=np.unique(np.concatenate(
                (grid[[0, -1]], [first, last, baseline], proposed_fixed))),
        )
    return sampling


def _opportunities(spec, history):
    available = _without(_without(spec['grid'], spec['excluded_times']), history)
    if len(history) and spec['future_policy'] == 'future_only':
        available = available[available > history[-1] + _TIME_ATOL]
    return available


def _timing_details(spec, resolved):
    indices = sorted(int(match[1]) for key in spec['timing_form']
                     if (match := re.fullmatch(r'timing_(\d+)_kind', key)))
    rows = []
    for index, requirement in zip(indices, resolved.requirements):
        request = requirement.request
        upper = request.upper_bound if isinstance(request, SamplingWindow) else request.deadline
        rows.append(dict(
            index=index, label=requirement.label, kind=requirement.kind,
            lower=requirement.lower_bound, upper=requirement.upper_bound,
            effective_lower=requirement.effective_lower_bound,
            count_scope=requirement.count_scope, minimum_count=requirement.minimum_count,
            status=requirement.status, message=requirement.message,
            fixed_times=requirement.fixed_qualifying_times,
            eligible_count=len(requirement.eligible_times),
            lower_description=_description(request.lower_bound), upper_description=_description(upper),
        ))
    return dict(resolved=resolved, requirements=rows, outcomes=[], evaluations={})


def _resolve(spec, reference, constraints, history):
    baseline = spec['baseline_time']
    context = PlanningContext(
        baseline_times=tuple(constraints.fixed_times[np.isclose(
            constraints.fixed_times, baseline, rtol=0., atol=_TIME_ATOL)]),
        completed_times=tuple(history),
        planning_start=float(history[-1]) if len(history) else min(spec['first_time'], baseline),
    )
    resolved = resolve_timing_requirements(spec['requirements'], reference, constraints, context=context)
    return resolved, _timing_details(spec, resolved)


def _base_outcome(row, side, request, environment, history):
    requested = request.get('number_of_times') if request['kind'] == 'generated' else None
    return dict(candidate=row['name'], candidate_index=row['index'], side=side,
        kind=request['kind'], status='available', message='', times=np.array([], dtype=float),
        fixed_times=history.copy(), existing_times=history.copy(),
        required_times=np.array([], dtype=float), requested_additional_times=requested,
        requested_total_times=None if requested is None else len(history) + requested,
        additional_times=None, total_times=None, existing_time_count=len(history),
        proposed_measurement_times=0, new_units=0, replicates=request['replicates'],
        observation_model=environment.future_model,
        criterion=None, information_criterion=None, timing_details={}, requirement_evaluation=None,
        anchors=[], optimization_status='not_run', feasibility_status=None,
        reference_time_range=(None if environment.reference is None else
                              environment.reference.supported_time_range))


def _record_times(outcome, times, history):
    outcome['times'] = np.asarray(times, dtype=float).copy()
    outcome['additional_times'] = len(_without(outcome['times'], history))
    outcome['total_times'] = len(history) + outcome['additional_times']
    outcome['proposed_measurement_times'] = len(outcome['times'])
    outcome['new_units'] = len(outcome['times']) * outcome['replicates']


def _constraints(reference, available, fixed, size, replicates):
    return DesignConstraints(
        available if len(available) else fixed.copy(), fixed_times=fixed,
        min_time=reference.supported_time_range[0], max_time=reference.supported_time_range[1],
        min_number_of_times=size, max_number_of_times=size, replicates_per_time=replicates)


def _inspect_manual(row, side, request, environment, spec, history):
    times = request['times']
    repeated = _matches(times, history).any(axis=1)
    proposed = times[~repeated]
    mandatory = _without(spec['fixed_times'], history)
    # Retaining a historical row is automatic, but collecting another response
    # there is a new measurement and obeys the explicit manual constraints.
    allowed = np.union1d(_without(spec['grid'], spec['excluded_times']), mandatory)
    if len(history) and spec['future_policy'] == 'future_only' and np.any(times <= history[-1] + _TIME_ATOL):
        raise PlanningInputError('Proposed measurements must follow the latest retained time under future-only constraints. '
                                 'Choose gap filling to repeat a retained time.', _field(request, 'times'))
    if len(history) and spec['future_policy'] == 'future_only':
        allowed = allowed[allowed > history[-1] + _TIME_ATOL]
    if not _matches(times, allowed).any(axis=1).all():
        raise PlanningInputError('A proposed measurement is not at an allowed opportunity or mandatory new time. '
                                 'This also applies to new measurements at retained times.',
                                 _field(request, 'times'))
    if not _matches(mandatory, proposed).any(axis=1).all():
        raise PlanningInputError('This candidate omits a mandatory new sampling time.', _field(request, 'times'))
    outcome = _base_outcome(row, side, request, environment, history)
    outcome.update(required_times=mandatory.copy(), fixed_times=np.union1d(history, mandatory))
    _record_times(outcome, times, history)
    outcome['message'] = 'Explicit sampling times are unchanged; applicable timing requirements are inspected separately.'
    if not spec['requirements']:
        return outcome
    if environment.reference is None:
        outcome['timing_details'] = dict(status='unavailable', message='Timing requirements need a generating reference.')
        return outcome
    total = np.union1d(history, proposed)
    fixed = np.union1d(history, mandatory)
    # An explicitly entered baseline is an actual measurement in this manual
    # candidate. Mark its role without adding or deleting a proposed time.
    fixed = np.union1d(fixed, total[np.isclose(total, spec['baseline_time'], rtol=0., atol=_TIME_ATOL)])
    try:
        constraints = _constraints(environment.reference, np.union1d(allowed, total), fixed,
                                   len(total), request['replicates'])
        resolved, details = _resolve(spec, environment.reference, constraints, history)
        assessment = evaluate_timing_requirements(total, resolved, constraints)
    except (ValueError, RuntimeError, FloatingPointError) as error:
        raise PlanningInputError(f'Timing requirements could not inspect this candidate: {error}',
                                 _field(request, 'times')) from error
    details['evaluations'][row['name']] = assessment
    outcome.update(timing_details=details, requirement_evaluation=assessment)
    return outcome


def _generate_schedule_once(row, side, request, environment, spec, history, settings, fitted_models):
    """Calculate one side allocation; caller-specific identities are attached later."""
    old = environment.analyzed_existing
    outcome = _base_outcome(row, side, request, environment, history)
    mandatory = _without(spec['fixed_times'], history)
    outcome.update(required_times=mandatory.copy(), fixed_times=np.union1d(history, mandatory))
    reference = environment.reference
    if reference is None or environment.future_model is None:
        outcome.update(status='unavailable', message='Schedule generation requires a reference and a future variability model.')
    else:
        fixed = np.union1d(history, _without(spec['fixed_times'], history))
        available = _without(_opportunities(spec, history), fixed)
        size = len(history) + request['number_of_times']
        if len(fixed) > size:
            outcome.update(status='infeasible', message='Mandatory new times exceed the requested additional distinct-time count.')
        elif len(np.union1d(available, fixed)) < size:
            outcome.update(status='infeasible', message='The requested additional distinct times exceed the available unmeasured opportunities.')
        else:
            try:
                constraints = _constraints(reference, available, fixed, size, request['replicates'])
                observation = replace(environment.future_model, replicates_per_time=request['replicates'])
                historical = None if old is None else existing_observations_from_time_course(old)
                future_times = _without(constraints.all_available_times, history)
                sigma = observation.standard_deviation(reference.evaluate_central(future_times), times=future_times)
                if not np.isfinite(sigma).all() or np.any(sigma <= 0):
                    raise ValueError('Future individual SD must be positive at every selectable time.')
                if side not in fitted_models:
                    model_name = settings['generation_models'][side]
                    seed_fit = environment.fit
                    try:
                        fitted_models[side] = fit_reference_model_ensemble(
                            reference, model_name=model_name,
                            initial_parameters=(seed_fit.parameter_vector if seed_fit is not None
                                                and seed_fit.model_name == model_name else None),
                            fallback_grid_search=True,
                            grid_search_config=dict(num_points=25, num_cores=1,
                                                    random_state=_seed(settings['random_seed'], 60 + SIDES.index(side))),
                        )
                    except (ValueError, RuntimeError, TypeError, FloatingPointError) as error:
                        fitted_models[side] = error
                fitted = fitted_models[side]
                if isinstance(fitted, Exception):
                    raise ValueError(f'The selected generation model could not represent the reference: {fitted}')
                outcome['generation_model'] = fitted.model_name
                if spec['requirements']:
                    resolved, details = _resolve(spec, reference, constraints, history)
                    outcome['timing_details'] = details
                    constrained = optimize_timing_constrained_designs(
                        fitted, observation, constraints, resolved, number_of_times=size,
                        existing_observations=historical, refine=True, max_exchange_iterations=10,
                        max_search_states=MAX_TIMING_SEARCH_STATES,
                        max_anchor_search_states=MAX_TIMING_SEARCH_STATES)
                    selected = constrained.result_for_n(size)
                    anchors = [] if selected.latest_before_selection is None else [
                        dict(label=point.label, selected_time=point.selected_time, deadline=point.deadline,
                             deadline_slack=point.deadline_slack, priority=point.priority,
                             status=point.status, message=point.message)
                        for point in selected.latest_before_selection.points]
                    details['constrained'] = constrained
                    details['outcomes'].append(dict(number_of_times=size, status=selected.status,
                        message=selected.message, optimization_status=selected.optimization_status,
                        times=selected.times, anchors=anchors, evaluation=selected.requirement_evaluation))
                    outcome.update(anchors=anchors, requirement_evaluation=selected.requirement_evaluation,
                        optimization_status=selected.optimization_status, feasibility_status=selected.status,
                        message=selected.message)
                    if selected.status != 'feasible':
                        outcome['status'] = selected.status
                else:
                    optimized = optimize_local_i_optimal_designs(
                        fitted, observation, constraints, existing_observations=historical,
                        refine=True, max_exchange_iterations=10)
                    selected = optimized.design_for_n(size, refined=True)
                    outcome.update(feasibility_status='feasible', optimization_status=(
                        'complete' if selected.metadata.get('converged', True) else 'exchange_limit'))
                if outcome['status'] == 'available':
                    times = _without(np.asarray(selected.times), history)
                    if len(times) != request['number_of_times']:
                        raise RuntimeError('Generated schedule did not preserve the requested additional distinct-time count.')
                    _record_times(outcome, times, history)
                    criterion = float(selected.score.criterion)
                    outcome.update(criterion=criterion, information_criterion=criterion)
                    outcome['message'] = (outcome['message'] + ' Generated using a curve-recovery information heuristic; '
                                          'IVIVC performance is assessed separately.').strip()
            except (ValueError, RuntimeError, TypeError, FloatingPointError) as error:
                outcome.update(status='failed', message=f'Curve-recovery schedule generation failed: {error}')
    return outcome


def _generate_schedule(row, side, request, environment, spec, history, settings, fitted_models):
    """Prefer a feasible time-zero measurement without relaxing user requirements.

    The default consumes one of the requested new times. It is applied only
    after source preparation, so it cannot widen reference support or create
    an observation from a normalized baseline. A second search releases only
    this default; it reuses the existing fitted-model cache and search limits.
    """
    requested = spec.get('include_zero', False)
    mandatory = _without(spec['fixed_times'], history)

    def generate(active_spec):
        return _generate_schedule_once(row, side, request, environment, active_spec,
                                       history, settings, fitted_models)

    def record(outcome, status, message):
        outcome['zero_time_default'] = dict(
            requested=bool(requested),
            included=bool(outcome['status'] == 'available' and
                          np.any(np.isclose(outcome['times'], 0., rtol=0., atol=_TIME_ATOL))),
            status=status, message=message)
        return outcome

    if _matches(mandatory, [0.]).any():
        return record(generate(spec), 'explicit',
                      'Time zero is an explicitly required proposed time and counts within N.')
    if not requested:
        status = 'optional' if settings['modes'][side] == 'prospective' else 'not_applicable'
        return record(generate(spec), status,
                      'Generation may choose time zero, but the default does not require it.' if status == 'optional'
                      else 'The time-zero default applies only to generated new studies; retained times stay separate from N.')
    if _matches(spec['excluded_times'], [0.]).any():
        return record(generate(spec), 'unavailable',
                      'Time zero is excluded from proposed measurements; the default was not applied.')
    if not np.any(np.asarray(spec['grid']) == 0.):
        return record(generate(spec), 'unavailable',
                      'Time zero is not a sampling opportunity; the default was not applied.')
    reference = environment.reference
    if reference is None or not reference.supported_time_range[0] <= 0. <= reference.supported_time_range[1]:
        return record(generate(spec), 'unavailable',
                      'The generating reference does not support time zero; its support was not extended.')
    if len(mandatory) >= request['number_of_times']:
        return record(generate(spec), 'relaxed',
                      'Explicitly required new times fill or exceed N; the default does not add another required time.')

    with_zero = dict(spec, fixed_times=np.union1d(spec['fixed_times'], [0.]))
    outcome = generate(with_zero)
    # Keep user-supplied requirements distinct from the automatic default.
    outcome['required_times'] = mandatory.copy()
    if outcome['status'] == 'available':
        return record(outcome, 'included',
                      'The generated new study includes time zero within N, leaving N − 1 later times.')
    outcome = generate(spec)
    return record(outcome, 'relaxed',
                  'No available schedule was found with time zero required under the current rules and search limits. '
                  'Only the automatic time-zero requirement was released; explicit requirements are unchanged.')


def generate_combined_schedules(form, settings, candidates, environments, sampling):
    """Return explicit available combinations, rich side outcomes, and warnings.

    A failed generated side removes its entire named combination from assembly,
    while retaining diagnostics and other available candidate combinations.
    Original requests and prepared observations are never mutated.
    """
    resolved_candidates, outcomes, warnings = [], [], []
    fitted_models, generated = {}, {}
    for side, spec in sampling.items():
        old = environments[side].analyzed_existing
        if spec['generated_requested'] and old is not None and old.observation_uncertainty is None:
            raise PlanningInputError('Schedule generation requires supplied historical SD/SEM or the explicit '
                                     'future-variability assumption for missing precision.',
                                     f'combined_{side}_historical_error')
    for row in candidates:
        clone = dict(row, sides={side: dict(request) for side, request in row['sides'].items()})
        complete = True
        for side, request in row['sides'].items():
            environment = environments[side]
            old = environment.analyzed_existing
            history = np.array([], dtype=float) if old is None else np.unique(old.time)
            spec = sampling.get(side)
            if request['kind'] == 'manual':
                if spec is not None and spec['manual_constraints_enabled']:
                    outcomes.append(_inspect_manual(row, side, request, environment, spec, history))
                else:
                    # Keep explicit companion coordinates even if another side
                    # later makes the complete candidate unavailable.
                    outcome = _base_outcome(row, side, request, environment, history)
                    _record_times(outcome, request['times'], history)
                    outcome['message'] = 'Explicitly specified added observations.'
                    outcomes.append(outcome)
                continue
            key = (side, request['number_of_times'], request['replicates'])
            if key not in generated:
                generated[key] = _generate_schedule(
                    row, side, request, environment, spec, history, settings, fitted_models)
            # An allocation may appear in several explicit combinations. Reuse
            # its numerical search, not its identity or mutable diagnostics.
            outcome = deepcopy(generated[key])
            outcome.update(candidate=row['name'], candidate_index=row['index'])
            outcomes.append(outcome)
            if outcome['status'] == 'available':
                clone['sides'][side] = dict(request, kind='manual', times=outcome['times'].copy())
                if not np.isfinite(outcome['information_criterion']):
                    warnings.append(f'{row["name"]} ({side}): the generated schedule has rank-deficient local information. '
                                    'Its times remain available for comparison; consider more distinct times or another curve model.')
            if outcome['status'] != 'available':
                complete = False
        if complete:
            resolved_candidates.append(clone)
    return resolved_candidates, outcomes, list(dict.fromkeys(warnings))
