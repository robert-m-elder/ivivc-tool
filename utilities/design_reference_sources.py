"""Build planning references using the shared IVIVC and time-scaling APIs.

Inputs are already interpreted time courses. This adapter applies the selected
response preprocessing once and never adds future measurement noise.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ivivc_core import (
    DEFAULT_PREDICTION_METHODS, TimeCourse, fit_ivivc, get_model_spec,
    iter_approach_specs, iter_model_specs, prepare_ivivc_data, prepare_time_course,
)
from study_design_core import (
    EmpiricalTimeScaleDistribution, ReferenceTrajectoryEnsemble,
    fit_reference_model_ensemble, fit_reference_profile,
    reference_from_ivivc, reference_from_time_scaling,
)

from .design_planning import PlanningInputError
from .design_model_selection import design_model_selection


@dataclass
class ReferenceInputs:
    reference: ReferenceTrajectoryEnsemble
    analyzed_source: TimeCourse | None = None
    preprocessing: Any = None
    fit: Any = None
    warnings: list[str] = field(default_factory=list)
    details: dict = field(default_factory=dict)
    analysis: Any = None
    source_fits: dict = field(default_factory=dict)


METHOD_LABELS = {
    'time_mapping': 'Map in vitro time to in vivo time',
    'value_ratio': 'Response ratio',
    'tau_ratio': 'Time-constant ratio',
    'observed_response_inverse': 'Inverse response mapping',
    'value_scaling': 'Response scaling',
    'time_scaling': 'Time scaling',
}


def reference_options():
    def models(specs):
        return [{'id': spec.key, 'label': spec.display_name} for spec in specs]
    return {
        'approaches': [
            {'id': approach.key, 'label': approach.display_name,
             'models': models(iter_model_specs(approach.key)),
             'methods': [{'id': method, 'label': METHOD_LABELS[method]}
                         for method in DEFAULT_PREDICTION_METHODS[approach.key]]}
            for approach in iter_approach_specs()
        ],
        'models': models(iter_model_specs()),
    }


def _normalizations(settings):
    result = ([] if settings['normalization'] == 'none' else [settings['normalization']])
    if settings.get('one_minus'):
        result.append('one_minus')
    return result


def _config(settings):
    return {'cv_scheme': 'none', 'grid_search_num_points': 25,
            'grid_search_num_cores': 1, 'grid_search_random_state': settings['random_seed']}


def _course(course, name, *, minimum_rows=2):
    if not isinstance(course, TimeCourse):
        raise TypeError(f'{name} must be an imported TimeCourse.')
    if len(course.time) > 5000:
        raise PlanningInputError('Use at most 5000 observations per source dataset.', name)
    if (len(course.time) < minimum_rows or len(np.unique(course.time)) < 2
            or not np.isfinite(course.time).all() or not np.isfinite(course.value).all()):
        raise PlanningInputError(
            f'This source needs at least {minimum_rows} finite observations and two distinct times.', name)


def _prepared(course, settings, name):
    try:
        analyzed, metadata = prepare_time_course(
            course.time, course.value, label=course.label,
            observation_uncertainty=course.observation_uncertainty,
            selected_normalizations=_normalizations(settings),
        )
    except (ValueError, KeyError, FloatingPointError) as error:
        raise PlanningInputError(f'Response preprocessing could not be applied: {error}', 'normalization') from error
    if not np.isfinite(analyzed.value).all():
        raise PlanningInputError('Response normalization produced nonfinite values.', 'normalization')
    return analyzed, metadata


def _fit_is_usable(fit, control):
    if not np.isfinite(fit.covariance).all():
        raise PlanningInputError(
            'Fitted parameter covariance is unavailable. Check the source data or select a simpler model.', control)


def _normalization_warnings(metadata):
    warnings = []
    for record in metadata.normalizations:
        for constants in (record.in_vitro_parameters, record.in_vivo_parameters):
            if (record.name == 'initial_value' and constants is not None
                    and not constants.get('applied', True)):
                warnings.append('An initial response was zero; initial-value normalization was not applied to that dataset.')
    return warnings


def _fit_rows(fits):
    rows = []
    for label, fit in fits.items():
        rows.append((f'{label}: model', fit.model_name))
        rows.append((f'{label}: RMSE', fit.fit_metrics.get('rmse', np.nan)))
        rows.append((f'{label}: parameters', ', '.join(f'{name}={value:.5g}' for name, value in fit.parameters.items())))
    return rows


def _fit_parameters(fits):
    rows = []
    for label, fit in fits.items():
        for index, (name, value) in enumerate(fit.parameters.items()):
            variance = fit.covariance[index, index]
            rows.append({'label': label, 'parameter': name, 'value': value,
                         'se': float(np.sqrt(variance)) if np.isfinite(variance) and variance >= 0 else None})
    return rows


def _curve(label, course, fit=None, *, environment=None):
    curve = {'label': label, 'time': course.time, 'value': course.value, 'environment': environment}
    if fit is not None:
        grid = np.linspace(np.min(fit.time), np.max(fit.time), 101)
        values = get_model_spec(fit.model_name).model_function(grid, *fit.parameter_vector)
        if np.isfinite(values).all():
            curve.update(fitted_time=grid, fitted_value=values)
    return curve


def _model_ivivc_reference(natural, grid, model_name, allow_extrapolation, settings):
    """Fit complete existing trajectories, then evaluate the same models throughout.

    The existing ensemble fitter excludes unsuccessful fits. Keep original row
    identities and weights here, including zero-weight rows, so subsequent study
    simulations still sample complete joint trajectories without another draw.
    """
    try:
        fitted = fit_reference_model_ensemble(
            natural, model_name=model_name, fallback_grid_search=True,
            grid_search_config=dict(num_points=25, num_cores=1,
                                    random_state=settings['random_seed']))
        spec = get_model_spec(model_name)
        with np.errstate(all='ignore'):
            central = np.asarray(spec.model_function(grid, *fitted.central_parameters), dtype=float)
        if central.shape != grid.shape or not np.isfinite(central).all():
            raise ValueError('The central fitted curve is not finite throughout the requested range.')
    except (ValueError, RuntimeError, TypeError, FloatingPointError, OverflowError) as error:
        raise PlanningInputError(
            f'The selected in vivo reference model could not represent the IVIVC predictions: {error}',
            'reference_model_name') from error

    indices = np.asarray(fitted.metadata['source_draw_indices'], dtype=int)
    values = np.full((natural.n_draws, len(grid)), np.nan)
    valid = np.zeros(natural.n_draws, dtype=bool)
    for row, index in enumerate(indices):
        if not fitted.valid_draws[row]:
            continue
        try:
            with np.errstate(all='ignore'):
                curve = np.asarray(spec.model_function(grid, *fitted.parameter_draws[row]), dtype=float)
            if curve.shape == grid.shape and np.isfinite(curve).all():
                values[index], valid[index] = curve, True
        except (ValueError, RuntimeError, TypeError, FloatingPointError, OverflowError):
            continue
    weights = natural.draw_weights.copy()
    lost_weight = float(weights[~valid].sum())
    weights[~valid] = 0.
    if not np.any(weights > 0):
        raise PlanningInputError(
            'No positive-weight fitted in vivo reference trajectory is finite throughout the '
            'requested range. Shorten the range or choose another reference model.',
            'reference_model_name')
    lower, upper = natural.supported_time_range
    tolerance = 1e-12 * max(1., abs(lower), abs(upper))
    extrapolated = bool(grid[0] < lower - tolerance or grid[-1] > upper + tolerance)
    successful = int(np.count_nonzero(valid))
    fitted_count = int(np.count_nonzero(fitted.valid_draws))
    summary = dict(requested_draws=int(len(indices)), successful_draws=successful,
                   failed_draws=int(len(indices) - successful),
                   failed_fits=int(len(indices) - fitted_count),
                   nonfinite_evaluations=fitted_count - successful, lost_weight=lost_weight)
    reference = ReferenceTrajectoryEnsemble(
        grid, values, valid, draw_weights=weights, central_curve=central,
        interpolation=natural.interpolation,
        metadata={**natural.metadata, 'ivivc_available_time_range': (lower, upper),
                  'reference_representation': 'fitted_model', 'reference_model_name': model_name,
                  'reference_model_fit_range': (lower, upper),
                  'reference_allow_extrapolation': bool(allow_extrapolation),
                  'reference_extrapolation_used': extrapolated,
                  'reference_model_source_draw_indices': indices.copy(),
                  'reference_model_fit_summary': dict(summary)},
    )
    details = dict(
        ivivc_prediction_reference=natural, reference_model_name=model_name,
        reference_model_fit_range=(lower, upper),
        reference_requested_range=(float(grid[0]), float(grid[-1])),
        reference_allow_extrapolation=bool(allow_extrapolation),
        reference_extrapolation_used=extrapolated,
        reference_model_ensemble=fitted, reference_model_fit_summary=summary)
    warnings = []
    if summary['failed_draws']:
        warnings.append(
            f"{summary['failed_draws']} of {summary['requested_draws']} positive-weight IVIVC "
            f'trajectories could not supply a finite fitted reference over the requested range '
            f"({summary['failed_fits']} model-fit failures; {summary['nonfinite_evaluations']} "
            f'nonfinite model evaluations; {100 * lost_weight:.3g}% of original weight excluded). Surviving weights were '
            'renormalized; no replacement trajectories were sampled.')
    if extrapolated:
        warnings.append(
            f'The fitted in vivo reference model extends beyond the IVIVC prediction support '
            f'({lower:.6g} to {upper:.6g}). This explicitly enabled extrapolation is conditional '
            'on the selected reference model; the IVIVC mapping itself was not extended.')
    return reference, details, warnings


def build_ivivc_reference(in_vitro, in_vivo, prediction, form, settings, time_grid, *,
                          reference_model_name=None, allow_reference_extrapolation=False):
    """Fit one IVIVC, optionally representing its predictions with response models.

    The ordinary planning default retains the original joint trajectories.
    Combined supplies a response model, fitted on the full original support
    before evaluating its curves over the requested planning range.
    """
    if (reference_model_name is not None
            and reference_model_name not in {spec.key for spec in iter_model_specs()}):
        raise PlanningInputError('Choose a registered in vivo reference model.',
                                 'reference_model_name')
    if reference_model_name is not None and not isinstance(allow_reference_extrapolation, (bool, np.bool_)):
        raise PlanningInputError('Explicitly select whether fitted reference extrapolation is allowed.',
                                 'reference_allow_extrapolation')
    approach = form.get('ivivc_approach', 'approach2')
    catalog = {item['id']: item for item in reference_options()['approaches']}
    if approach not in catalog:
        raise PlanningInputError('Select a supported IVIVC approach.', 'ivivc_approach')
    default_methods = {'approach1': 'time_mapping', 'approach2': 'value_ratio', 'approach3': 'value_scaling'}
    method = form.get('ivivc_method', default_methods[approach])
    if method not in DEFAULT_PREDICTION_METHODS[approach]:
        raise PlanningInputError('Select a prediction method available for this IVIVC approach.', 'ivivc_method')
    selection, identity = design_model_selection(form, 'ivivc', approach, default='exponential')
    component_models = ({'in_vitro': identity.in_vitro_model, 'in_vivo': identity.in_vivo_model}
                        if approach == 'approach2' else {})
    explicit_pair = approach == 'approach2' and 'ivivc_in_vitro_model' in form
    model_control = 'ivivc_in_vitro_model' if explicit_pair else 'ivivc_model'
    interpolation = 'none' if approach == 'approach2' else form.get('ivivc_interpolation', 'default')
    if interpolation not in ('default', 'alternative', 'none'):
        raise PlanningInputError('Select a supported interpolation method.', 'ivivc_interpolation')
    for course, name, side in ((in_vitro, 'ivivc-calibration-file', 'in_vitro'),
                               (in_vivo, 'ivivc-calibration-file', 'in_vivo'),
                               (prediction, 'prediction-file', None)):
        minimum = (len(get_model_spec(component_models[side]).parameter_names) + 1
                   if side is not None and approach == 'approach2' else 2)
        try:
            _course(course, name, minimum_rows=minimum)
        except PlanningInputError as error:
            label = side.replace('_', ' ') + ' calibration' if side else 'target prediction'
            raise PlanningInputError(f'{label.capitalize()}: {error}', name) from error
        if approach != 'approach2' and course.observation_uncertainty is not None:
            raise PlanningInputError(
                'Supplied response SD/SEM is supported only for Approach 2 IVIVC references. '
                'Choose Approach 2, or explicitly select unspecified uncertainty for this dataset.', name)
    if prediction is in_vitro and prediction.observation_uncertainty is not None:
        raise PlanningInputError('Target prediction measurements with SD/SEM must be independent of calibration measurements.', 'prediction-file')
    try:
        prepared = prepare_ivivc_data(
            in_vitro, in_vivo, selected_normalizations=_normalizations(settings),
            selected_interpolation=[interpolation],
        )
    except (ValueError, KeyError, TypeError, FloatingPointError) as error:
        raise PlanningInputError(f'IVIVC preprocessing could not be applied: {error}', 'ivivc_interpolation') from error
    target, target_preprocessing = _prepared(prediction, settings, 'prediction-file')
    try:
        analysis = fit_ivivc(prepared, selections=selection, selected_metrics=['rmse'],
                             analysis_config=_config(settings), fail_fast=True)
    except (ValueError, RuntimeError, TypeError, FloatingPointError) as error:
        raise PlanningInputError(f'The selected IVIVC could not be fitted: {error}', model_control if identity is not None else 'ivivc_approach') from error
    selected = analysis.model_results[selection]
    fits = ({'In vitro calibration': selected.in_vitro_fit,
             'In vivo calibration': selected.in_vivo_fit} if approach == 'approach2'
            else {'Time mapping': selected.time_mapping_fit} if approach == 'approach1' else {})
    contributors = ([selected.in_vivo_fit] if approach == 'approach2' and method == 'observed_response_inverse'
                    else list(fits.values()))
    for fit in contributors:
        control = ('ivivc_in_vivo_model' if explicit_pair and fit is selected.in_vivo_fit
                   else model_control)
        _fit_is_usable(fit, control)
    try:
        natural = reference_from_ivivc(
            analysis, target, selection=selection, method=method,
            n_samples=settings['reference_draws'], random_state=settings['random_seed'],
        )
    except (ValueError, RuntimeError, TypeError, FloatingPointError) as error:
        raise PlanningInputError(f'The selected IVIVC prediction could not supply a reference: {error}', 'ivivc_method') from error
    grid = np.asarray(time_grid, dtype=float)
    lower, upper = natural.supported_time_range
    tolerance = 1e-12 * max(1., abs(lower), abs(upper))
    outside = grid[0] < lower - tolerance or grid[-1] > upper + tolerance
    if outside and reference_model_name is not None and not allow_reference_extrapolation:
        raise PlanningInputError(
            f'The IVIVC predictions support in vivo times {lower:.6g} to {upper:.6g}. '
            'Keep the reference range within this domain or explicitly allow fitted in vivo '
            'reference extrapolation. No requested time was moved.', 'reference_allow_extrapolation')
    if outside and reference_model_name is None:
        field = 'first_time' if grid[0] < lower - tolerance else 'last_time'
        if grid[0] < lower - tolerance:
            completed_times = settings.get('completed_times', ())
            if len(completed_times) and min(completed_times) < lower - tolerance:
                field = 'completed-target-file'
            elif 'baseline_time' in settings and settings['baseline_time'] < lower - tolerance:
                field = 'baseline_time'
        raise PlanningInputError(
            f'The selected IVIVC reference supports in vivo times {lower:.6g} to {upper:.6g}. '
            'Set the planning range inside this domain or revise the prediction data/method. '
            'No baseline or requested time was moved.', field)
    model_details, model_warnings = {}, []
    if reference_model_name is not None:
        reference, model_details, model_warnings = _model_ivivc_reference(
            natural, grid, reference_model_name, allow_reference_extrapolation, settings)
    else:
        # Keep the same complete draws and source diagnostics; do not sample again.
        try:
            reference = ReferenceTrajectoryEnsemble(
                grid, natural.evaluate(grid), natural.valid_draws,
                draw_weights=natural.draw_weights, central_curve=natural.evaluate_central(grid),
                interpolation=natural.interpolation,
                metadata={**natural.metadata, 'ivivc_available_time_range': (lower, upper)},
            )
        except (ValueError, RuntimeError, FloatingPointError) as error:
            raise PlanningInputError(
                f'The selected IVIVC trajectories could not cover the requested planning grid: {error}',
                'ivivc_method') from error
    warnings = _normalization_warnings(prepared.preprocessing) + _normalization_warnings(target_preprocessing)
    if approach == 'approach1':
        warnings.append('Approach 1 uses the shared time-mapping fit and its fitted uncertainty. Experimental response SD/SEM is not propagated by that approach.')
    if approach == 'approach3':
        warnings.append('Approach 3 supplies one deterministic reference trajectory; its calibration and interpolation uncertainty are not quantified. Future measurement variability is still simulated separately.')
    if any(np.linalg.matrix_rank(fit.covariance) < fit.n_parameters for fit in contributors):
        warnings.append('An IVIVC fitted parameter covariance is rank deficient; reference draws may underrepresent uncertainty. Review the calibration data and model in the IVIVC app.')
    if not prepared.in_vivo.time.min() <= grid[0] or grid[-1] > prepared.in_vivo.time.max():
        warnings.append('The planning horizon extends beyond the in vivo calibration time range. Model or mapping extrapolation may contribute to this IVIVC reference.')
    source_reference = natural if reference_model_name is not None else reference
    if source_reference.n_valid_draws < source_reference.n_draws:
        warnings.append('Some IVIVC draws could not supply complete trajectories and have zero reference weight.')
    warnings.extend(model_warnings)
    details = {
        'kind': 'ivivc', 'label': 'IVIVC prediction', 'selection': selection, 'method': method,
        'deterministic': approach == 'approach3', 'fit_rows': _fit_parameters(fits),
        'available_time_range': (lower, upper), 'prediction_preprocessing': target_preprocessing,
        'rows': [('IVIVC approach', catalog[approach]['label']), ('IVIVC selection', selection),
                 ('Prediction method', METHOD_LABELS[method]), ('Calibration interpolation', interpolation),
                 ('Available IVIVC in vivo time range', f'{lower:.6g}–{upper:.6g}'), *_fit_rows(fits)],
        'source_curves': [_curve('In vitro calibration', prepared.in_vitro,
                                selected.in_vitro_fit if approach == 'approach2' else None,
                                environment='in_vitro'),
                          _curve('In vivo calibration', prepared.in_vivo,
                                selected.in_vivo_fit if approach == 'approach2' else None,
                                environment='in_vivo'),
                          _curve('Target in vitro', target, environment='in_vitro')],
    }
    if approach == 'approach2' and not identity.is_same_model:
        details['model_pair'] = {
            'in_vitro_model': identity.in_vitro_model, 'in_vivo_model': identity.in_vivo_model}
    details.update(model_details)
    if model_details:
        summary = model_details['reference_model_fit_summary']
        details['rows'].extend([
            ('In vivo reference model', reference_model_name),
            ('Reference-model fit time range', f'{lower:.6g}–{upper:.6g}'),
            ('Reference-model extrapolation allowed', 'Yes' if allow_reference_extrapolation else 'No'),
            ('Reference-model extrapolation used', 'Yes' if model_details['reference_extrapolation_used'] else 'No'),
            ('Usable fitted reference trajectories', f"{summary['successful_draws']} / {summary['requested_draws']}"),
            ('Excluded reference trajectory weight', summary['lost_weight']),
        ])
    return ReferenceInputs(reference, None, prepared.preprocessing, None,
                           list(dict.fromkeys(warnings)), details, analysis, fits)


def build_scaling_reference(source, distribution, form, settings, time_grid):
    """Cross source-parameter draws with every positive-weight empirical ratio."""
    if not isinstance(distribution, EmpiricalTimeScaleDistribution):
        raise TypeError('distribution must be an interpreted empirical distribution.')
    if len(distribution.ratios) > 5000:
        raise PlanningInputError('Use at most 5000 empirical ratio records.', 'time-scale-file')
    active_count = int(np.count_nonzero(distribution.weights))
    if active_count * settings['reference_draws'] > 2000:
        raise PlanningInputError(
            'Limit empirical references to 2000 complete curves per request: reduce parameter draws '
            'or the number of positive-weight ratio records. All supplied positive weights are retained.', 'reference_draws')
    model = form.get('scaling_model', 'exponential')
    if model not in {spec.key for spec in iter_model_specs()}:
        raise PlanningInputError('Select a registered in vitro source model.', 'scaling_model')
    _course(source, 'scaling-source-file', minimum_rows=len(get_model_spec(model).parameter_names) + 1)
    analyzed, preprocessing = _prepared(source, settings, 'scaling-source-file')
    allow_extrapolation = str(form.get('scaling_allow_extrapolation', '')).lower() in ('1', 'true', 'on', 'yes')
    try:
        fit = fit_reference_profile(analyzed, model_name=model, analysis_config=_config(settings))
    except (ValueError, RuntimeError, TypeError, FloatingPointError) as error:
        raise PlanningInputError(f'The in vitro source could not be fitted: {error}', 'scaling_model') from error
    _fit_is_usable(fit, 'scaling_model')
    try:
        reference = reference_from_time_scaling(
            fit, distribution, time_grid, n_parameter_draws=settings['reference_draws'],
            random_state=settings['random_seed'], allow_extrapolation=allow_extrapolation,
        )
    except (ValueError, RuntimeError, TypeError, FloatingPointError) as error:
        field = 'scaling_allow_extrapolation' if 'extrapolation' in str(error) else 'scaling_model'
        raise PlanningInputError(f'Empirical time scaling could not supply the requested horizon: {error}', field) from error
    warnings = _normalization_warnings(preprocessing)
    warnings.append('Source-fit uncertainty and empirical time-scale uncertainty are assumed independent. Supplied empirical weights are preserved; they do not establish transferability to this target material.')
    if np.any(reference.metadata['extrapolated_points_by_ratio']):
        warnings.append('The selected empirical ratios require fitted in vitro source extrapolation. This was explicitly enabled and its uncertainty remains conditional on the selected source model.')
    if np.linalg.matrix_rank(fit.covariance) < fit.n_parameters:
        warnings.append('The source parameter covariance is rank deficient; reference draws may underrepresent uncertainty. Review the source and model in the IVIVC app.')
    details = {
        'kind': 'scaling', 'label': 'Empirical time scaling',
        'rows': [('In vitro source model', model), ('Time-scale ratio', 'in vivo / in vitro'),
                 ('Empirical ratio records', len(distribution.ratios)),
                 ('Positive-weight ratio records', active_count),
                 ('Ratio 2.5th / median / 97.5th percentiles', ' / '.join(f'{q:.5g}' for q in distribution.quantile([.025, .5, .975]))),
                 ('Source parameter draws per ratio', settings['reference_draws']),
                 ('Fitted source extrapolation allowed', 'Yes' if allow_extrapolation else 'No'), *_fit_rows({'In vitro source': fit})],
        'source_curves': [_curve('In vitro source', analyzed, fit, environment='in_vitro')],
        'fit_rows': _fit_parameters({'In vitro source': fit}),
        'ratios': distribution.ratios.copy(), 'weights': distribution.weights.copy(),
        'source_ids': distribution.source_ids,
    }
    return ReferenceInputs(reference, None, preprocessing, fit, warnings, details,
                           source_fits={'In vitro source': fit})
