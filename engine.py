import os
import traceback
import warnings
from html import escape
from uuid import uuid4

import numpy as np
from ivivc_core.intervals import curve_parameter_intervals, profile_parameter_intervals
from ivivc_core.extrapolation import annotate_prediction_domain
from utilities.prediction_validity import tau_estimate_is_available, tau_uncertainty_is_available
import pandas as pd
import scipy as sp
import plotly.graph_objects as go
import plotly.io as pio
import uncertainties as unc

from metrics import metrics
from models import approaches, models
from ivivc_core.fitting import fit_profile
from ivivc_core.pair_fitting import make_pair_fitter
from ivivc_core.api import _validate_calibration_uncertainty_transport
from ivivc_core.selections import Approach2ModelPair, parse_selection
from ivivc_core.predictions import (
    inverse_response_prediction_intervals as core_inverse_response_prediction_intervals,
    inverse_response_times as core_inverse_response_times,
    predict_direct_time_scaling,
    predict_direct_value_scaling,
    predict_inverse_response,
    predict_tau_ratio,
    predict_time_mapping,
    predict_value_ratio_with_uncertainty,
    safe_ratio as core_safe_ratio,
)
from ivivc_core.preprocessing import prepare_data
from ivivc_core.types import TimeCourse, PreparedIVIVCData
from utilities.misc import hex_to_rgba
from utilities.model_display import describe_model_selection
from utilities.parameter_diagnostics import (
    _diagnostic_unavailable as _parameter_diagnostics_unavailable,
    build_parameter_diagnostics_html,
    extract_parameter_diagnostic_badges_html,
)

# Determine environment
IS_PRODUCTION = 'PYTHONANYWHERE_DOMAIN' in os.environ
if IS_PRODUCTION:
    num_cores_for_grid_search = 1
    num_points_for_grid_search = 10
else:
    num_cores_for_grid_search = None
    num_points_for_grid_search = 200


colors = {
    'in_vitro': '#2E5F8A',      # Darker blue
    'in_vivo': '#8B3A6B',       # Darker purple-red
    'prediction_input': '#4F91B9',   # Lighter blue for prediction input
    'prediction_output': '#C8799F'   # Lighter mauve for predicted in vivo output
}


def _apply_accessible_plot_styles(fig):
    """Add non-color distinctions and visible outlines to Plotly series."""
    for trace in fig.data:
        name = str(getattr(trace, 'name', '') or '')
        name_lower = name.lower()
        mode = str(getattr(trace, 'mode', '') or '')

        if 'markers' in mode:
            if 'in vivo' in name_lower and 'predicted' in name_lower:
                symbol = 'triangle-up'
            elif 'in vitro' in name_lower and ('input' in name_lower or 'prediction' in name_lower):
                symbol = 'square'
            elif 'in vivo' in name_lower and 'interpolated' in name_lower:
                symbol = 'diamond-open'
            elif 'in vitro' in name_lower and 'interpolated' in name_lower:
                symbol = 'circle-open'
            elif 'in vivo' in name_lower:
                symbol = 'diamond'
            elif 'in vitro' in name_lower:
                symbol = 'circle'
            else:
                symbol = getattr(getattr(trace, 'marker', None), 'symbol', None) or 'circle'

            trace.update(
                marker_symbol=symbol,
                marker_line_color='#1f1f1f',
                marker_line_width=2.5 if 'interpolated' in name_lower else 1.5,
            )

        if 'lines' in mode:
            line = getattr(trace, 'line', None)
            line_width = getattr(line, 'width', None) if line is not None else None
            if line_width == 0:
                continue
            if 'in vitro' in name_lower and ('fit' in name_lower or 'fitted model' in name_lower):
                trace.update(line_dash='solid')
            elif 'in vivo' in name_lower and ('fit' in name_lower or 'fitted model' in name_lower):
                trace.update(line_dash='dash')


CV_COMPARISON_EXCLUDED_METRICS = {'adjusted_r_squared', 'aic', 'aicc', 'bic', 'nrmse', 'mnrmse'}


UNCERTAINTY_RANGE_MATERIAL_MARGIN_SPANS = 1.0
UNCERTAINTY_RANGE_FAR_MARGIN_SPANS = 5.0
UNCERTAINTY_RANGE_FRACTION_THRESHOLD = 0.20


def _uncertainty_unavailable_warning(series_label=None, reason='calculation_failed'):
    """Return user-facing metadata when a requested uncertainty band is unavailable."""
    prefix = f'{series_label}: ' if series_label else ''
    if reason == 'covariance_unavailable':
        detail = f'{prefix}the fitted parameter covariance matrix was unavailable.'
    else:
        detail = f'{prefix}the uncertainty-band calculation did not produce displayable bounds.'
    return {
        'code': 'invalid',
        'level': 'warning',
        'badge_label': 'Some uncertainty bands unavailable',
        'message': (
            'One or more uncertainty bands could not be calculated or displayed. '
            'Review the fitted parameter diagnostics.'
        ),
        'detail': detail,
        'reason': reason,
    }


def _assess_uncertainty_band_visibility(lower, upper, axis_range, series_label=None):
    """Identify nonfinite or materially off-scale uncertainty intervals.

    The initial fitting-plot range is intentionally based on the observed data and
    fitted curve rather than the uncertainty band. This helper flags intervals that
    may therefore be invisible at the initial scale without changing that scale.
    """
    lower_values = np.asarray(lower, dtype=float).reshape(-1)
    upper_values = np.asarray(upper, dtype=float).reshape(-1)
    n_total = min(lower_values.size, upper_values.size)
    if n_total == 0:
        return [_uncertainty_unavailable_warning(series_label)]

    lower_values = lower_values[:n_total]
    upper_values = upper_values[:n_total]
    finite_mask = np.isfinite(lower_values) & np.isfinite(upper_values)
    n_invalid = int(np.count_nonzero(~finite_mask))
    warnings_out = []
    prefix = f'{series_label}: ' if series_label else ''

    if n_invalid:
        warnings_out.append({
            'code': 'invalid',
            'level': 'warning',
            'badge_label': 'Some uncertainty bands unavailable',
            'message': (
                'One or more calculated uncertainty bounds were nonfinite and could not be displayed. '
                'Review the fitted parameter diagnostics.'
            ),
            'detail': f'{prefix}{n_invalid} of {n_total} intervals had nonfinite bounds.',
            'reason': 'nonfinite_bounds',
            'n_total': n_total,
            'n_invalid': n_invalid,
        })

    n_finite = int(np.count_nonzero(finite_mask))
    if n_finite == 0:
        return warnings_out

    try:
        axis_min, axis_max = (float(axis_range[0]), float(axis_range[1]))
    except (TypeError, ValueError, IndexError):
        return warnings_out

    axis_span = axis_max - axis_min
    if not np.isfinite(axis_span) or axis_span <= 0:
        return warnings_out

    finite_lower = lower_values[finite_mask]
    finite_upper = upper_values[finite_mask]
    material_margin = UNCERTAINTY_RANGE_MATERIAL_MARGIN_SPANS * axis_span
    far_margin = UNCERTAINTY_RANGE_FAR_MARGIN_SPANS * axis_span

    materially_outside = (
        (finite_lower < axis_min - material_margin)
        | (finite_upper > axis_max + material_margin)
    )
    far_outside = (
        (finite_lower < axis_min - far_margin)
        | (finite_upper > axis_max + far_margin)
    )
    n_outside = int(np.count_nonzero(materially_outside))
    outside_fraction = n_outside / n_finite

    if np.any(far_outside) or outside_fraction >= UNCERTAINTY_RANGE_FRACTION_THRESHOLD:
        warnings_out.append({
            'code': 'outside_initial_range',
            'level': 'info',
            'badge_label': 'Large uncertainty outside plot range',
            'message': (
                'Some uncertainty bands extend beyond the initial plot range and may not be visible. '
                'Zoom out or autoscale to view them. Review the fitted parameter diagnostics.'
            ),
            'detail': (
                f'{prefix}{n_outside} of {n_finite} finite intervals extend materially '
                'beyond the initial y-axis range.'
            ),
            'reason': 'outside_initial_range',
            'n_total': n_total,
            'n_finite': n_finite,
            'n_outside': n_outside,
        })

    return warnings_out


def _merge_uncertainty_warnings(warnings_in):
    """Combine repeated warning types while retaining dataset-specific details."""
    merged = []
    by_code = {}
    for warning in warnings_in:
        code = warning.get('code', 'unknown')
        if code not in by_code:
            item = dict(warning)
            item['_details'] = [warning.get('detail')] if warning.get('detail') else []
            by_code[code] = item
            merged.append(item)
            continue

        item = by_code[code]
        if warning.get('detail'):
            item['_details'].append(warning['detail'])
        for key in ('n_total', 'n_finite', 'n_invalid', 'n_outside'):
            if key in warning:
                item[key] = int(item.get(key, 0)) + int(warning[key])

    for item in merged:
        details = item.pop('_details', [])
        item['detail'] = ' '.join(details)
    return merged


def _not_meaningful_badge():
    return '<span class="evidence-badge evidence-badge-neutral">Not meaningful</span>'


def _goodness_cv_comparison_table(gof, cvs_mean):
    """Build the final-model vs CV table while preserving final fitted metrics.

    Adjusted R² and information criteria are shown for the final model, but their
    CV values and ratios are intentionally not shown because the final model and
    CV models are fitted to different data subsets.
    """
    displayed_metrics = [metric for metric in gof if metric in metrics]

    if not displayed_metrics:
        return '<p class="evidence-note">Goodness-of-fit results are not available for the selected metrics.</p>'

    final_row = {}
    cv_row = {}
    ratio_row = {}
    comparison_row = {}
    for metric in displayed_metrics:
        display_name = metrics[metric]['display_name']
        fit_value = gof[metric]
        final_row[display_name] = fit_value

        if metric in CV_COMPARISON_EXCLUDED_METRICS:
            cv_row[display_name] = 'Not shown'
            ratio_row[display_name] = 'Not shown'
            comparison_row[display_name] = _not_meaningful_badge()
            continue

        cv_value = cvs_mean.get(metric, np.nan)
        cv_row[display_name] = _finite_float(cv_value)
        ratio_row[display_name] = _fit_cv_ratio(fit_value, cv_value)
        comparison_row[display_name] = _cv_status_badge(metric, fit_value, cv_value)[0]

    stats_table = pd.DataFrame(
        [final_row, cv_row, ratio_row, comparison_row],
        index=['Final model', 'Cross-validation', 'Final/CV ratio', 'CV comparison']
    )

    return stats_table.to_html(
        classes='table table-striped',
        index=True,
        float_format=lambda x: f'{x:.4f}',
        na_rep='N/A',
        escape=False
    )



def _ci_multiplier_95(n_obs, n_params):
    """Return a two-sided 95% t multiplier for approximate parameter intervals."""
    try:
        dof = int(n_obs) - int(n_params)
    except (TypeError, ValueError):
        dof = 0
    if dof > 0:
        multiplier = sp.stats.t.ppf(1 - 0.05 / 2, dof)
        if np.isfinite(multiplier):
            return float(multiplier)
    return 1.96


def _format_interval_number(value):
    value = _finite_float(value)
    return f'{value:.4f}' if np.isfinite(value) else 'N/A'


def _interval_rows_from_uparams(uparams, multiplier, confidence_label='95% CI'):
    """Format uncertainty-aware values as estimate plus/minus CI value."""
    rows = []
    for name, value in uparams.items():
        estimate = _finite_float(getattr(value, 'n', np.nan))
        std_uncertainty = _finite_float(getattr(value, 's', np.nan))
        row = {
            'name': name,
            'estimate': _format_interval_number(estimate),
            'confidence_label': confidence_label,
            'is_available': bool(np.isfinite(estimate) and np.isfinite(std_uncertainty) and std_uncertainty >= 0),
        }
        if row['is_available']:
            half_width = multiplier * std_uncertainty
            row['half_width'] = _format_interval_number(half_width)
        else:
            row['half_width'] = 'N/A'
        rows.append(row)
    return rows


def _tau_interval_row(tau_value, multiplier, label='Tau', diagnostics=None):
    """Keep the central tau and its interval availability separate."""
    diagnostics = diagnostics or {}
    is_available = tau_estimate_is_available(tau_value)
    half_width = np.nan
    if tau_uncertainty_is_available(tau_value) and np.isfinite(multiplier) and multiplier > 0:
        half_width = multiplier * float(tau_value.s)
    interval_available = bool(np.isfinite(half_width))
    note = None
    if not is_available:
        note = diagnostics.get('reason') or 'A finite positive time constant is unavailable.'
    elif not interval_available:
        note = diagnostics.get('uncertainty_reason') or 'Time-constant uncertainty is unavailable.'
    return {
        'label': label,
        'estimate': _format_interval_number(tau_value.n) if is_available else 'N/A',
        'confidence_label': '95% CI',
        'is_available': is_available,
        'interval_available': interval_available,
        'half_width': _format_interval_number(half_width) if interval_available else 'N/A',
        'note': note,
    }


def data_for_display(data):
    """Return presentation arrays while retaining uncertainty on structured data."""
    if not isinstance(data, PreparedIVIVCData):
        return data
    if data.in_vivo is None:
        return [data.in_vitro.time.copy(), data.in_vitro.value.copy()]
    return tuple(None if values is None else np.asarray(values).copy() for values in (
        data.in_vitro.time, data.in_vitro.value, data.in_vivo.time, data.in_vivo.value,
        data.response_grid, data.time_grid, data.in_vitro_time_at_response,
        data.in_vivo_time_at_response, data.in_vitro_response_on_time_grid,
        data.in_vivo_response_on_time_grid,
    ))


def preprocess_data(t1, m1, t2, m2, selected_interpolation=None, selected_scalings=None, selected_normalizations=None,
                    fallback_invalid_log_scaling=False, return_metadata=False, *,
                    in_vitro_uncertainty=None, in_vivo_uncertainty=None, return_prepared=False):
    """Backward-compatible adapter over structured core preprocessing."""
    supplied = {}
    if in_vitro_uncertainty is not None:
        supplied['in_vitro_uncertainty'] = in_vitro_uncertainty
    if in_vivo_uncertainty is not None:
        supplied['in_vivo_uncertainty'] = in_vivo_uncertainty
    prepared = prepare_data(
        t1,
        m1,
        t2,
        m2,
        selected_interpolation=selected_interpolation,
        selected_scalings=selected_scalings,
        selected_normalizations=selected_normalizations,
        fallback_invalid_log_scaling=fallback_invalid_log_scaling,
        **supplied,
    )
    data = prepared if return_prepared else prepared.to_legacy_data()

    if return_metadata:
        metadata = {
            'applied_scalings': list(prepared.preprocessing.applied_scalings),
            'warnings': [warning.to_legacy_dict() for warning in prepared.preprocessing.warnings],
        }
        metadata['requested_scalings'] = list(
            prepared.preprocessing.selected_scalings
        )

        normalization_records = []
        for normalization in prepared.preprocessing.normalizations:
            datasets = [
                (
                    'in_vitro' if prepared.has_in_vivo else 'prediction',
                    normalization.in_vitro_parameters,
                )
            ]
            if normalization.in_vivo_parameters is not None:
                datasets.append(('in_vivo', normalization.in_vivo_parameters))

            for dataset, parameters in datasets:
                record = {
                    'dataset': dataset,
                    'operation': normalization.name,
                    'reference': None,
                    'minimum': None,
                    'maximum': None,
                    'applied': bool(parameters.get('applied', True)),
                    'note': '',
                }
                if parameters.get('constants_treated_as_fixed', False):
                    record['constants_treated_as_fixed'] = True

                if normalization.name == 'initial_value':
                    reference = parameters.get('initial_value')
                    if reference is not None and np.isfinite(reference):
                        record['reference'] = float(reference)
                    if not record['applied']:
                        record['note'] = (
                            'Initial response was zero; the existing normalization '
                            'retained the original values.'
                        )

                elif normalization.name == 'min_max':
                    minimum = parameters.get('minimum')
                    maximum = parameters.get('maximum')
                    if minimum is not None and np.isfinite(minimum):
                        record['minimum'] = float(minimum)
                    if maximum is not None and np.isfinite(maximum):
                        record['maximum'] = float(maximum)
                    if minimum == maximum:
                        record['note'] = (
                            'Observed minimum and maximum were equal; the '
                            'normalized response is undefined.'
                        )

                elif normalization.name == 'one_minus':
                    record['reference'] = parameters['reference']
                    record['note'] = (
                        'Applied 1 - response after selected normalizations and '
                        'before scaling or interpolation.'
                    )

                normalization_records.append(record)

        metadata['normalization_records'] = normalization_records
        if prepared.has_observation_uncertainty:
            sources = [('in_vitro' if prepared.has_in_vivo else 'prediction', prepared.in_vitro)]
            if prepared.has_in_vivo:
                sources.append(('in_vivo', prepared.in_vivo))
            metadata['observation_uncertainty'] = {
                name: (course.observation_uncertainty.to_metadata()
                       if course.observation_uncertainty is not None else None)
                for name, course in sources
            }
        return data, metadata

    return data

def _profile_fit_to_legacy_components(profile_fit, *, include_tau=False):
    """Convert a numerical ``ProfileFit`` into current app-facing components."""
    parameter_values = profile_fit.parameter_vector
    parameter_summary = profile_parameter_intervals(profile_fit)
    weighted_invalid_covariance = (
        profile_fit.observation_uncertainty is not None
        and parameter_summary['covariance_status'] != 'available'
    )
    if weighted_invalid_covariance:
        uncertain_parameters = {
            name: unc.ufloat(value, np.nan)
            for name, value in zip(profile_fit.parameter_names, parameter_values)
        }
    else:
        uncertain_parameters = unc.correlated_values(parameter_values, profile_fit.covariance)
        uncertain_parameters = dict(zip(profile_fit.parameter_names, uncertain_parameters))
    parameter_ci_multiplier = parameter_summary['multiplier']
    parameter_intervals = _interval_rows_from_uparams(
        uncertain_parameters,
        parameter_ci_multiplier,
    )

    stats = pd.concat(
        [
            pd.DataFrame(profile_fit.fit_metrics, index=[0]),
            pd.DataFrame(
                {
                    f'CV {metric}': value
                    for metric, value in profile_fit.cv_means.items()
                },
                index=[0],
            ),
        ],
        axis=1,
    )
    stats_table = _goodness_cv_comparison_table(
        profile_fit.fit_metrics,
        profile_fit.cv_means,
    )

    components = {
        'params': profile_fit.parameters,
        'uparams': uncertain_parameters,
        'parameter_intervals': parameter_intervals,
        'pcov': profile_fit.covariance,
        'residuals': profile_fit.residuals,
        'residual_x': profile_fit.time,
        'residual_y': profile_fit.response,
        'cv_fit_params': profile_fit.cv_parameter_sets,
        'stats': stats,
        'predictions': profile_fit.fitted_values,
        'residual_dof': profile_fit.residual_dof,
        'evidence_data': {
            'n': int(len(profile_fit.response)),
            'rss': float(np.sum(profile_fit.residuals ** 2)),
            'n_params': int(profile_fit.n_parameters),
        },
        'stats_table': stats_table,
        'parameter_diagnostics_html': (
            _parameter_diagnostics_unavailable(
                'Parameter-uncertainty diagnostics are unavailable because the fitted '
                'covariance is not a valid joint uncertainty matrix.'
            ) if weighted_invalid_covariance else build_parameter_diagnostics_html(
                profile_fit.parameters, profile_fit.covariance,
            )
        ),
        'cv_diagnostics': dict(profile_fit.cv_diagnostics),
        'cv_comparison': {
            metric: _cv_status(
                metric,
                value,
                profile_fit.cv_means.get(metric, np.nan),
            )[0]
            for metric, value in profile_fit.fit_metrics.items()
            if metric not in CV_COMPARISON_EXCLUDED_METRICS
        },
        'fit_cv_ratios': {
            metric: _fit_cv_ratio(
                value,
                profile_fit.cv_means.get(metric, np.nan),
            )
            for metric, value in profile_fit.fit_metrics.items()
            if metric not in CV_COMPARISON_EXCLUDED_METRICS
        },
        'fit_metadata': {
            'n_observations': int(len(profile_fit.response)),
            'n_parameters': int(profile_fit.n_parameters),
            'residual_df': int(profile_fit.residual_dof),
            'ci_multiplier_95': float(parameter_ci_multiplier),
        },
    }

    if profile_fit.observation_uncertainty is not None:
        # RSS-based evidence does not describe the supplied-variance likelihood.
        # Pass explicit criteria while preventing RSS-based reconstruction.
        components['evidence_data']['rss'] = np.nan
        information_criteria = dict(profile_fit.fit_diagnostics.get('information_criteria') or {})
        components['evidence_data']['information_criteria'] = information_criteria
        components['observation_uncertainty'] = profile_fit.observation_uncertainty.to_metadata()
        components['fit_diagnostics'] = dict(profile_fit.fit_diagnostics)
        components['fit_metadata'].update({
            'parameter_interval_method': parameter_summary['method'],
            'parameter_interval_distribution': parameter_summary['distribution'],
            'parameter_interval_degrees_of_freedom': parameter_summary['degrees_of_freedom'],
            'covariance_scaling': parameter_summary['covariance_scaling'],
            'uncertainty_scale_source': parameter_summary['scale_source'],
            'parameter_interval_covariance_status': parameter_summary['covariance_status'],
            'information_criteria_available': bool(
                np.isfinite(information_criteria.get('aic', np.nan))
                and np.isfinite(information_criteria.get('bic', np.nan))
            ),
            'information_criteria_note': profile_fit.fit_diagnostics.get(
                'information_criteria_note',
                'Information criteria use the supplied-error normal likelihood and the conventional AICc correction.',
            ),
        })

    if include_tau:
        tau = unc.ufloat(
            np.nan if profile_fit.tau_estimate is None else profile_fit.tau_estimate,
            np.nan if profile_fit.tau_sd is None else profile_fit.tau_sd,
        )
        components['tau'] = tau
        components['tau_diagnostics'] = dict(profile_fit.tau_diagnostics)
        components['tau_interval'] = _tau_interval_row(
            tau, parameter_ci_multiplier, diagnostics=profile_fit.tau_diagnostics,
        )

    return components


def _approach2_plot_model_info(model_pair):
    """Keep each reference curve's function and label with its environment."""
    display = describe_model_selection(model_pair.key, models)
    info = {
        'model_name': display['label'],
        'is_mixed': not model_pair.is_same_model,
        'model_name1': display['in_vitro']['label'],
        'model_name2': display['in_vivo']['label'],
        'model_function1': models[model_pair.in_vitro_model]['model_function'],
        'model_function2': models[model_pair.in_vivo_model]['model_function'],
    }
    if model_pair.is_same_model:
        info['model_function'] = info['model_function1']
    return info


def process_data(data, selected_models, selected_approaches, selected_metrics, analysis_config=None):
    prepared = data if isinstance(data, PreparedIVIVCData) else None
    if prepared is not None:
        if prepared.in_vivo is None:
            raise ValueError('Paired calibration data are required for IVIVC fitting.')
        _validate_calibration_uncertainty_transport(prepared)
    in_vitro_uncertainty = prepared.in_vitro.observation_uncertainty if prepared is not None else None
    in_vivo_uncertainty = prepared.in_vivo.observation_uncertainty if prepared is not None else None
    analysis_config = analysis_config or {}
    grid_search_num_points = int(analysis_config.get('grid_search_num_points', num_points_for_grid_search))
    grid_search_num_cores = analysis_config.get('grid_search_num_cores', num_cores_for_grid_search)
    grid_search_param_min = float(analysis_config.get('grid_search_param_min', -1e6))
    grid_search_param_max = float(analysis_config.get('grid_search_param_max', 1e6))
    grid_search_random_state = analysis_config.get('grid_search_random_state', 12345)
    fit_analysis_config = dict(analysis_config)
    fit_analysis_config.update({
        'grid_search_num_points': grid_search_num_points,
        'grid_search_num_cores': grid_search_num_cores,
        'grid_search_param_min': grid_search_param_min,
        'grid_search_param_max': grid_search_param_max,
        'grid_search_random_state': grid_search_random_state,
    })
    fit_config_defaults = {
        'grid_search_num_points': num_points_for_grid_search,
        'grid_search_num_cores': num_cores_for_grid_search,
        'grid_search_param_min': -1e6,
        'grid_search_param_max': 1e6,
        'grid_search_random_state': 12345,
    }
    t1,m1,t2,m2,mm,tt,ti1,ti2,mi1,mi2 = data_for_display(data)

    results = {}
    seen_selections = set()
    fit_pair = None

    for selection in selected_models:
        model_key = selection
        try:
            approach_id, model = parse_selection(selection)
            if isinstance(model, Approach2ModelPair):
                model_key = model.key
            if model_key in seen_selections:
                continue
            seen_selections.add(model_key)
            if isinstance(model, Approach2ModelPair):
                model_name = model.in_vitro_model if model.is_same_model else None
            else:
                model_name = model
            if (in_vitro_uncertainty is not None or in_vivo_uncertainty is not None) and approach_id != 'approach2':
                raise ValueError('Supplied calibration uncertainty is supported only for Approach 2.')
            if approach_id == 'approach1':
                profile_fit = fit_profile(
                    ti1,
                    ti2,
                    model_name=model_name,
                    selected_metrics=selected_metrics,
                    analysis_config=fit_analysis_config,
                    approach_id=approach_id,
                    calculate_tau=False,
                    config_defaults=fit_config_defaults,
                )
                legacy = _profile_fit_to_legacy_components(profile_fit)
                plot_image = create_plotly_a1(
                    profile_fit.time,
                    profile_fit.response,
                    {
                        'model_name': models[model_name]['display_name'],
                        'model_function': models[model_name]['model_function'],
                        'params': profile_fit.parameters,
                        'pcov': profile_fit.covariance,
                        'residuals': profile_fit.residuals,
                        'approach': approaches[approach_id]['display_name'],
                    },
                )
                results[model_key] = {
                    'params': legacy['params'],
                    'uparams': legacy['uparams'],
                    'parameter_intervals': legacy['parameter_intervals'],
                    'pcov': legacy['pcov'],
                    'residuals': legacy['residuals'],
                    'residual_x': legacy['residual_x'],
                    'residual_y': legacy['residual_y'],
                    'cv_fit_params': legacy['cv_fit_params'],
                    'stats': legacy['stats'],
                    'predictions': legacy['predictions'],
                    'evidence_data': {'fit': legacy['evidence_data']},
                    'stats_table': legacy['stats_table'],
                    'parameter_diagnostics_html': legacy['parameter_diagnostics_html'],
                    'plot': plot_image,
                    'cv_diagnostics': legacy['cv_diagnostics'],
                    'cv_comparison': legacy['cv_comparison'],
                    'fit_cv_ratios': legacy['fit_cv_ratios'],
                    'fit_metadata': legacy['fit_metadata'],
                }
            elif approach_id == 'approach2':
                if fit_pair is None:
                    fit_pair = make_pair_fitter(
                        TimeCourse(t1, m1, observation_uncertainty=in_vitro_uncertainty),
                        TimeCourse(t2, m2, observation_uncertainty=in_vivo_uncertainty),
                        selected_metrics=selected_metrics,
                        analysis_config=fit_analysis_config,
                        config_defaults=fit_config_defaults,
                        profile_fitter=fit_profile,
                    )
                pair_result = fit_pair(model)
                profile_fit1 = pair_result.in_vitro_fit
                profile_fit2 = pair_result.in_vivo_fit
                legacy1 = _profile_fit_to_legacy_components(profile_fit1, include_tau=True)
                legacy2 = _profile_fit_to_legacy_components(profile_fit2, include_tau=True)

                plot_image = create_plotly_a2(
                    profile_fit1.time,
                    profile_fit1.response,
                    profile_fit2.time,
                    profile_fit2.response,
                    {
                        **_approach2_plot_model_info(model),
                        'params1': profile_fit1.parameters,
                        'params2': profile_fit2.parameters,
                        'pcov1': profile_fit1.covariance,
                        'pcov2': profile_fit2.covariance,
                        'residuals1': profile_fit1.residuals,
                        'residuals2': profile_fit2.residuals,
                        'approach': approaches[approach_id]['display_name'],
                        **({'observation_uncertainty1': legacy1['observation_uncertainty']}
                           if 'observation_uncertainty' in legacy1 else {}),
                        **({'observation_uncertainty2': legacy2['observation_uncertainty']}
                           if 'observation_uncertainty' in legacy2 else {}),
                    },
                )
                results[model_key] = {
                    'params': [legacy1['params'], legacy2['params']],
                    'uparams': [legacy1['uparams'], legacy2['uparams']],
                    'parameter_intervals': [
                        legacy1['parameter_intervals'],
                        legacy2['parameter_intervals'],
                    ],
                    'tau': [legacy1['tau'], legacy2['tau']],
                    'tau_diagnostics': [legacy1['tau_diagnostics'], legacy2['tau_diagnostics']],
                    'tau_intervals': [
                        legacy1['tau_interval'],
                        legacy2['tau_interval'],
                    ],
                    'stats': [legacy1['stats'], legacy2['stats']],
                    'predictions': [legacy1['predictions'], legacy2['predictions']],
                    'pcov': [legacy1['pcov'], legacy2['pcov']],
                    'residuals': [legacy1['residuals'], legacy2['residuals']],
                    'residual_x': [legacy1['residual_x'], legacy2['residual_x']],
                    'residual_y': [legacy1['residual_y'], legacy2['residual_y']],
                    'cv_fit_params': [
                        legacy1['cv_fit_params'],
                        legacy2['cv_fit_params'],
                    ],
                    'residual_dof': [
                        legacy1['residual_dof'],
                        legacy2['residual_dof'],
                    ],
                    'evidence_data': {
                        'in_vitro': legacy1['evidence_data'],
                        'in_vivo': legacy2['evidence_data'],
                    },
                    'stats_table': [legacy1['stats_table'], legacy2['stats_table']],
                    'parameter_diagnostics_html': [
                        legacy1['parameter_diagnostics_html'],
                        legacy2['parameter_diagnostics_html'],
                    ],
                    'plot': plot_image,
                    'cv_diagnostics': [
                        legacy1['cv_diagnostics'],
                        legacy2['cv_diagnostics'],
                    ],
                    'cv_comparison': [
                        legacy1['cv_comparison'],
                        legacy2['cv_comparison'],
                    ],
                    'fit_cv_ratios': [
                        legacy1['fit_cv_ratios'],
                        legacy2['fit_cv_ratios'],
                    ],
                    'fit_metadata': [
                        legacy1['fit_metadata'],
                        legacy2['fit_metadata'],
                    ],
                }
                if in_vitro_uncertainty is not None or in_vivo_uncertainty is not None:
                    results[model_key]['observation_uncertainty'] = [
                        legacy1.get('observation_uncertainty'), legacy2.get('observation_uncertainty'),
                    ]
                    results[model_key]['fit_diagnostics'] = [
                        dict(profile_fit1.fit_diagnostics), dict(profile_fit2.fit_diagnostics),
                    ]
            elif approach_id == 'approach3':
                plot_image_v = create_plotly_a3(tt,mi1,mi2,ptype='v')
                plot_image_t = create_plotly_a3(mm,ti1,ti2,ptype='t')
                results[model_key] = {'plot_v': plot_image_v, 'plot_t': plot_image_t}
        except Exception as e:
            # If an error occurs, store the error message
            results[model_key] = {'error': str(e)}
            traceback.print_exc()

    _attach_cv_fit_variability_plots(results, analysis_config=analysis_config)
    _attach_residual_plots(results, analysis_config=analysis_config)
    return results


def _inverse_response_times(*args, **kwargs):
    """Compatibility wrapper for the reusable inverse-response mapper."""
    return core_inverse_response_times(*args, **kwargs)


def _inverse_response_prediction_intervals(*args, **kwargs):
    """Compatibility wrapper for reusable inverse-prediction intervals."""
    return core_inverse_response_prediction_intervals(*args, **kwargs)


def _safe_ratio(numerator, denominator):
    """Compatibility wrapper for elementwise ratios used by Approach 3."""
    return core_safe_ratio(numerator, denominator)


def process_predictions(data, prediction_data, results, selected_approaches, interpolated_data=None, *, selected_scalings=None,
                        future_observation_uncertainty=None):
    """Process predictions using fitted models on a new dataset."""
    prepared = data if isinstance(data, PreparedIVIVCData) else None
    if isinstance(prediction_data, PreparedIVIVCData):
        if prediction_data.in_vivo is not None:
            raise ValueError('Prediction input must contain one time course.')
        prediction_data = prediction_data.in_vitro
    if isinstance(prediction_data, TimeCourse):
        prediction_course = prediction_data
        t_pred, m_pred = prediction_course.time, prediction_course.value
    else:
        t_pred, m_pred = prediction_data
        prediction_course = TimeCourse(t_pred, m_pred, label='prediction_input')
    if prepared is not None and prediction_course.observation_uncertainty is not None:
        if prediction_course is prepared.in_vitro or prediction_course is prepared.in_vivo:
            raise ValueError('Prediction measurements with supplied uncertainty must be independent of calibration measurements.')
    data = data_for_display(data)
    interpolated_data = data_for_display(interpolated_data)
    t1, m1, t2, m2, mm, tt, ti1, ti2, mi1, mi2 = data
    future_options = {}
    if future_observation_uncertainty is not None:
        if set(selected_approaches) != {'approach2'}:
            raise ValueError('Future measurement variability requires Approach 2 alone.')
        future_options = dict(future_observation_uncertainty=future_observation_uncertainty,
                              calibration_in_vivo=prepared.in_vivo if prepared is not None else TimeCourse(t2, m2))
    prediction_results = {}
    minimum_inverse_time = (None if 'log_x' in (selected_scalings or ())
                            else min(0.0, float(np.nanmin(t2))))

    def annotate(trajectory, model_results):
        source_uncertainty = model_results.get('observation_uncertainty') or [None, None]
        if trajectory.source_approach == 'approach2' and (
            prediction_course.observation_uncertainty is not None or any(item is not None for item in source_uncertainty)
            or future_observation_uncertainty is not None
        ):
            trajectory.auxiliary['calibration_uncertainty'] = {
                name: {
                    'observation_uncertainty': source_uncertainty[index],
                    'covariance_scaling': 'absolute' if source_uncertainty[index] is not None else 'residual_scaled',
                }
                for index, name in enumerate(('in_vitro', 'in_vivo'))
            }
            trajectory.auxiliary['prediction_inputs_fixed'] = prediction_course.observation_uncertainty is None
            trajectory.auxiliary.setdefault('future_observation_variability_included', False)
            if prepared is not None:
                fixed = [{
                    'name': record.name,
                    'in_vitro_parameters': dict(record.in_vitro_parameters),
                    'in_vivo_parameters': (dict(record.in_vivo_parameters)
                                           if record.in_vivo_parameters is not None else None),
                } for record in prepared.preprocessing.normalizations
                    if future_observation_uncertainty is not None
                    or record.in_vitro_parameters.get('constants_treated_as_fixed', False)
                    or (record.in_vivo_parameters or {}).get('constants_treated_as_fixed', False)]
                if fixed:
                    trajectory.auxiliary['fixed_normalization_constants'] = fixed
        indices = trajectory.auxiliary.get('future_observation_calibration_indices')
        if indices is not None:
            calibration_times = future_options['calibration_in_vivo'].time
            trajectory.auxiliary['future_observation_calibration_times'] = [
                None if index is None else float(calibration_times[index]) for index in indices]
        if trajectory.source_method == 'time_mapping':
            pairs_x = np.asarray(model_results.get('residual_x', ti1), dtype=float)
            pairs_y = np.asarray(model_results.get('residual_y', ti2), dtype=float)
            paired = np.isfinite(pairs_x) & np.isfinite(pairs_y)
            pairs_x, pairs_y = pairs_x[paired], pairs_y[paired]
        else:
            pairs_x = pairs_y = None
        return annotate_prediction_domain(
            trajectory, in_vitro_time=t1, in_vivo_time=t2, in_vivo_response=m2,
            paired_in_vitro_time=pairs_x, paired_in_vivo_time=pairs_y,
        )

    for approach in selected_approaches:
        approach_predictions = {}

        for model_key, model_results in results.items():
            approach_id, separator, model_name = model_key.partition(':')
            model_name = model_name if separator else None

            if approach_id == approach and 'error' not in model_results:
                try:
                    if approach == 'approach1':
                        trajectory = predict_time_mapping(
                            prediction_course,
                            model_name=model_name,
                            parameters=model_results['params'],
                            covariance=model_results['pcov'],
                            include_uncertainty=True,
                        )

                        annotate(trajectory, model_results)
                        plot_image = create_prediction_plot_a1(
                            data,
                            trajectory.in_vitro_time,
                            trajectory.in_vitro_value,
                            trajectory.in_vivo_time,
                            {
                                'model_name': models[model_name]['display_name'],
                                'approach': approaches[approach_id]['display_name'],
                                'model_function': models[model_name]['model_function'],
                                'params': model_results['params'],
                                'pcov': model_results['pcov'],
                                'residuals': model_results['residuals'],
                            },
                            trajectory=trajectory,
                        )

                        approach_predictions[model_name] = {
                            'predictions': {
                                'in_vitro_time': trajectory.in_vitro_time,
                                'in_vitro_value': trajectory.in_vitro_value,
                                'predicted_in_vivo_time': trajectory.in_vivo_time,
                            },
                            'prediction_tables': {
                                    'direct_time_correlation': _parameter_prediction_records(trajectory, 'time')
                            },
                            'plot': plot_image,
                            'plot_note': trajectory.note,
                            'extrapolation_warnings': trajectory.auxiliary.get('extrapolation_warnings', []),
                        }

                    elif approach == 'approach2':
                        _, model_pair = parse_selection(model_key)
                        assert isinstance(model_pair, Approach2ModelPair)
                        model_name = model_pair.key.split(':', 1)[1]
                        plot_model_info = {
                            **_approach2_plot_model_info(model_pair),
                            'approach': approaches[approach_id]['display_name'],
                        }
                        params1, params2 = model_results['params']

                        value_prediction = predict_value_ratio_with_uncertainty(
                            prediction_course,
                            model_pair=model_pair,
                            in_vitro_parameters=params1,
                            in_vitro_covariance=model_results['pcov'][0],
                            in_vivo_parameters=params2,
                            in_vivo_covariance=model_results['pcov'][1],
                            confidence_level=0.95,
                            n_samples=1000,
                            random_state=12345,
                            **future_options,
                        )
                        annotate(value_prediction, model_results)
                        plot_time = value_prediction.auxiliary['plot_time']
                        model1_plot = value_prediction.auxiliary['in_vitro_model_plot']
                        model2_plot = value_prediction.auxiliary['in_vivo_model_plot']

                        plot_image = create_prediction_plot_a2(
                            data,
                            value_prediction.in_vitro_time,
                            value_prediction.in_vitro_value,
                            value_prediction.in_vivo_value,
                            plot_time,
                            model1_plot,
                            model2_plot,
                            {
                                **plot_model_info,
                                'params': model_results['params'],
                                'pcov': model_results['pcov'],
                                'residuals': model_results['residuals'],
                            },
                            prediction_mode='value_ratio',
                            value_prediction=value_prediction,
                        )

                        # The legacy fit result retains this mutation because the
                        # report reads the reason from the fitted-model dictionary.
                        tau_prediction = None
                        try:
                            tau_prediction = predict_tau_ratio(
                                prediction_course,
                                model_pair=model_pair,
                                tau_values=model_results.get('tau'),
                                tau_diagnostics=model_results.get('tau_diagnostics', []),
                                in_vitro_parameters=params1,
                                in_vitro_covariance=model_results['pcov'][0],
                                in_vivo_parameters=params2,
                                in_vivo_covariance=model_results['pcov'][1],
                                residual_dof=model_results.get('residual_dof', []),
                                confidence_level=0.95,
                                **future_options,
                            )
                            annotate(tau_prediction, model_results)
                            model_results.setdefault('prediction_skip_reasons', {})[
                                'tau_ratio'
                            ] = tau_prediction.skip_reason
                            if tau_prediction.available:
                                plot_image_tau = create_prediction_plot_a2(
                                    data,
                                    tau_prediction.in_vitro_time,
                                    tau_prediction.in_vitro_value,
                                    tau_prediction.in_vivo_time,
                                    plot_time,
                                    model1_plot,
                                    model2_plot,
                                    plot_model_info,
                                    tau_prediction.time_error_upper,
                                    prediction_mode='tau_ratio',
                                    time_prediction=tau_prediction,
                                )
                            else:
                                plot_image_tau = None
                        except Exception as e:
                            tau_skip_reason = (
                                'Time-constant rescaling could not be completed because the '
                                'calculation failed.'
                            )
                            model_results.setdefault('prediction_skip_reasons', {})[
                                'tau_ratio'
                            ] = tau_skip_reason
                            print(e)
                            plot_image_tau = None

                        inverse_prediction = predict_inverse_response(
                            prediction_course,
                            model_pair=model_pair,
                            parameters=params2,
                            covariance=model_results['pcov'][1],
                            residuals=model_results['residuals'][1],
                            calibration_time_range=(np.nanmin(t2), np.nanmax(t2)),
                            minimum_time=minimum_inverse_time,
                            observed_responses=m2,
                            confidence_level=0.95,
                            n_samples=100,
                            inverse_mapper=_inverse_response_times,
                            interval_estimator=_inverse_response_prediction_intervals,
                            **future_options,
                        )

                        annotate(inverse_prediction, model_results)
                        plot_image_inverse = None
                        if inverse_prediction.available:
                            plot_image_inverse = create_prediction_plot_a2(
                                data,
                                inverse_prediction.in_vitro_time,
                                inverse_prediction.in_vitro_value,
                                inverse_prediction.in_vivo_time,
                                plot_time,
                                model1_plot,
                                model2_plot,
                                {
                                    **plot_model_info,
                                    'params': model_results['params'],
                                },
                                time_prediction=inverse_prediction,
                                prediction_mode='observed_response_inverse',
                            )

                        # Copy authoritative numerical bounds, not reconstructed bar lengths.
                        inverse_records = _parameter_prediction_records(inverse_prediction, 'time')
                        for row in inverse_records:
                            row['calculated_lower_95'] = row['lower_95']
                            row['calculated_upper_95'] = row['upper_95']

                        tau_records = (
                            _parameter_prediction_records(tau_prediction, 'time')
                            if tau_prediction is not None else
                            _prediction_records_for_report(None, t_pred, m_pred, 'time')
                        )
                        if plot_image_tau is None:
                            for row in tau_records:
                                row['status'] = (
                                    model_results.get('prediction_skip_reasons', {}).get('tau_ratio')
                                    or 'not performed'
                                )
                                row['interval_status'] = 'not calculated'

                        approach_predictions[model_name] = {
                            'plot': plot_image,
                            'plot_tau': plot_image_tau,
                            'plot_tau_note': tau_prediction.note if tau_prediction is not None else None,
                            'plot_value_ratio_note': value_prediction.note,
                            'prediction_cautions': {
                                'value_ratio': value_prediction.auxiliary.get('extrapolation_warnings', []),
                                'tau_ratio': tau_prediction.auxiliary.get('extrapolation_warnings', []) if tau_prediction is not None else [],
                                'observed_response_inverse': inverse_prediction.auxiliary.get('extrapolation_warnings', []),
                            },
                            'plot_tau_skip_reason': model_results.get(
                                'prediction_skip_reasons', {}
                            ).get('tau_ratio'),
                            'plot_inverse_response': plot_image_inverse,
                            'plot_inverse_response_skip_reason': inverse_prediction.skip_reason,
                            'plot_inverse_response_note': inverse_prediction.note,
                            'inverse_response_table_html': (pd.DataFrame(inverse_records).to_html(
                                classes='table table-striped', index=False, na_rep='')
                                if plot_image_inverse is None else None),
                            'prediction_tables': {
                                'value_ratio': _value_ratio_prediction_records(value_prediction),
                                'tau_ratio': tau_records,
                                'observed_response_inverse': inverse_records,
                            },
                            'inverse_response_predictions': {
                                'in_vitro_time': inverse_prediction.in_vitro_time,
                                'in_vitro_value': inverse_prediction.in_vitro_value,
                                'predicted_in_vivo_time': inverse_prediction.in_vivo_time,
                                'lower_95': inverse_prediction.time_lower,
                                'upper_95': inverse_prediction.time_upper,
                                'interval_valid_samples': inverse_prediction.auxiliary[
                                    'interval_valid_samples'
                                ],
                                'interval_total_samples': inverse_prediction.auxiliary[
                                    'interval_total_samples'
                                ],
                                'assumed_response_sd': inverse_prediction.auxiliary[
                                    'assumed_response_sd'
                                ],
                                'status': inverse_prediction.status,
                            },
                        }
                        if future_observation_uncertainty is not None or prediction_course.observation_uncertainty is not None or any(
                            item is not None for item in (model_results.get('observation_uncertainty') or [])
                        ):
                            metadata_keys = {
                                'calibration_uncertainty', 'fixed_normalization_constants',
                                'prediction_input_uncertainty', 'prediction_inputs_fixed',
                                'prediction_times_fixed', 'prediction_input_distribution',
                                'prediction_input_errors_independent', 'prediction_calibration_independence_assumed',
                                'prediction_input_uncertainty_propagated', 'future_observation_variability_included',
                                'interval_kind', 'time_interval_kind', 'value_interval_kind',
                                'interval_method', 'value_interval_method', 'interval_confidence_level',
                            }
                            approach_predictions[model_name]['uncertainty_metadata'] = {
                                method: {key: value for key, value in trajectory.auxiliary.items()
                                         if key in metadata_keys or key.startswith('future_')
                                         or (future_observation_uncertainty is not None
                                             and key.startswith(('value_interval_', 'propagated_value_')))}
                                for method, trajectory in (
                                    ('value_ratio', value_prediction), ('tau_ratio', tau_prediction),
                                    ('observed_response_inverse', inverse_prediction),
                                ) if trajectory is not None
                            }

                    elif approach == 'approach3' and interpolated_data is not None:
                        (
                            t1_scale,
                            m1_scale,
                            t2_scale,
                            m2_scale,
                            response_grid,
                            time_grid,
                            in_vitro_time_at_response,
                            in_vivo_time_at_response,
                            in_vitro_response_on_time_grid,
                            in_vivo_response_on_time_grid,
                        ) = interpolated_data

                        value_prediction = predict_direct_value_scaling(
                            prediction_course,
                            time_grid=time_grid,
                            in_vitro_response_on_time_grid=in_vitro_response_on_time_grid,
                            in_vivo_response_on_time_grid=in_vivo_response_on_time_grid,
                        )
                        time_prediction = predict_direct_time_scaling(
                            prediction_course,
                            response_grid=response_grid,
                            in_vitro_time_at_response=in_vitro_time_at_response,
                            in_vivo_time_at_response=in_vivo_time_at_response,
                        )

                        annotate(value_prediction, model_results)
                        annotate(time_prediction, model_results)
                        plot_method1 = create_prediction_plot_a3(
                            data,
                            value_prediction.in_vitro_time,
                            value_prediction.in_vitro_value,
                            value_prediction.in_vivo_value,
                            ptype='v', trajectory=value_prediction,
                        )
                        plot_method2 = create_prediction_plot_a3(
                            data,
                            time_prediction.in_vitro_time,
                            time_prediction.in_vitro_value,
                            time_prediction.in_vivo_time,
                            ptype='t', trajectory=time_prediction,
                        )

                        approach_predictions['method1_value_scaling'] = {
                            'prediction_tables': {
                                'value_scaling': _parameter_prediction_records(value_prediction, 'value')
                            },
                            'predictions': {
                                'in_vitro_time': value_prediction.in_vitro_time,
                                'in_vitro_value': value_prediction.in_vitro_value,
                                'predicted_in_vivo_value': value_prediction.in_vivo_value,
                                'scaling_factor': value_prediction.scaling_factor,
                            },
                            'plot': plot_method1,
                            'extrapolation_warnings': value_prediction.auxiliary.get('extrapolation_warnings', []),
                            'description': 'Scale prediction values by (dataset2_value / dataset1_value)',
                        }

                        approach_predictions['method2_time_scaling'] = {
                            'prediction_tables': {
                                'time_scaling': _parameter_prediction_records(time_prediction, 'time')
                            },
                            'predictions': {
                                'in_vitro_time': time_prediction.in_vitro_time,
                                'in_vitro_value': time_prediction.in_vitro_value,
                                'predicted_in_vivo_time': time_prediction.in_vivo_time,
                                'scaling_factor': time_prediction.scaling_factor,
                            },
                            'plot': plot_method2,
                            'extrapolation_warnings': time_prediction.auxiliary.get('extrapolation_warnings', []),
                            'description': 'Scale prediction times by (dataset2_time / dataset1_time)',
                        }

                except Exception as e:
                    print('ERROR:', str(e))
                    approach_predictions[model_name or approach_id] = {'error': str(e)}

        prediction_results[approach] = approach_predictions

    return prediction_results

def _finite_float(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return np.nan
    return value if np.isfinite(value) else np.nan


def _fit_cv_ratio(fit_value, cv_value):
    fit_value = _finite_float(fit_value)
    cv_value = _finite_float(cv_value)
    if not np.isfinite(fit_value) or not np.isfinite(cv_value) or cv_value == 0:
        return np.nan
    return fit_value / cv_value


CV_RATIO_MODERATE_THRESHOLD = 1.25
CV_RATIO_SUBSTANTIAL_THRESHOLD = 2.0

CV_SUMMARY_EXCLUDED_METRICS = CV_COMPARISON_EXCLUDED_METRICS



def _finite_vector(values):
    """Return finite numeric values as a one-dimensional array."""
    arr = np.asarray(values, dtype=float).ravel()
    return arr[np.isfinite(arr)]




def _concat_finite(arrays):
    """Concatenate finite values from multiple arrays; return empty if none."""
    pieces = []
    for values in arrays:
        finite = _finite_vector(values)
        if finite.size:
            pieces.append(finite)
    if not pieces:
        return np.array([], dtype=float)
    return np.concatenate(pieces)


def _padded_axis_range(*arrays, padding_fraction=0.10):
    """Return a finite min/max range with fit-plot-style proportional padding."""
    values = _concat_finite(arrays)
    if not values.size:
        return None

    lower = float(np.min(values))
    upper = float(np.max(values))
    span = upper - lower
    if not np.isfinite(span) or span < 0:
        return None
    if span == 0:
        span = max(abs(lower), abs(upper), 1.0)

    padding = padding_fraction * span
    return [lower - padding, upper + padding]


def _residual_display_scale(residuals, response_values, minimum_fraction=0.025, padding=1.10):
    """Return an independent symmetric residual-axis limit in response units.

    The limit covers the largest absolute residual but is never smaller than a
    small fraction of the observed response range. This prevents near-zero
    numerical residuals from being expanded to fill the entire plot.
    """
    residuals = _finite_vector(residuals)
    response_values = _finite_vector(response_values)
    max_abs_residual = float(np.max(np.abs(residuals))) if residuals.size else 0.0
    response_range = float(np.ptp(response_values)) if response_values.size else 0.0
    response_scale = float(np.max(np.abs(response_values))) if response_values.size else 0.0
    minimum_half_range = max(
        minimum_fraction * response_range,
        1e-12 * max(1.0, response_scale),
    )
    half_range = max(max_abs_residual, minimum_half_range)
    if not np.isfinite(half_range) or half_range <= 0:
        half_range = 1.0
    return {
        'axis_limit': padding * half_range,
        'max_abs_residual': max_abs_residual,
        'minimum_controls_scale': minimum_half_range > max_abs_residual,
        'response_range': response_range,
    }


def _qq_residual_tolerance(response_values, relative_tolerance=1e-2):
    """Return a practical lower bound for residual variation in a Q-Q plot."""
    response_values = _finite_vector(response_values)
    response_range = float(np.ptp(response_values)) if response_values.size else 0.0
    response_scale = float(np.max(np.abs(response_values))) if response_values.size else 0.0
    return max(
        relative_tolerance * response_range,
        1e-12 * max(1.0, response_scale),
    )



def create_cv_fit_variability_plotly(
    x,
    y,
    model_function,
    final_params,
    cv_fit_params,
    title,
    x_axis_title='Time',
    y_axis_title='Response value',
    marker_color='black',
):
    """Create a descriptive mean +/- SD plot across CV training-set fits."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    finite_data = np.isfinite(x) & np.isfinite(y)
    x = x[finite_data]
    y = y[finite_data]
    total_splits = len(cv_fit_params or [])

    if x.size < 2:
        return {
            'available': False,
            'message': 'CV fit variability plot not available: fewer than two finite observations are available.',
            'plot': None,
            'table_html': '',
            'successful_fits': 0,
            'total_splits': total_splits,
        }

    x_min = float(np.min(x))
    x_max = float(np.max(x))
    if x_min == x_max:
        return {
            'available': False,
            'message': 'CV fit variability plot not available: the fitting x-values do not span a range.',
            'plot': None,
            'table_html': '',
            'successful_fits': 0,
            'total_splits': total_splits,
        }

    x_grid = np.linspace(x_min, x_max, 200)
    cv_curves = []
    for params in cv_fit_params or []:
        if params is None:
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', category=RuntimeWarning)
                curve = np.asarray(model_function(x_grid, *params), dtype=float)
            if curve.shape == x_grid.shape and np.all(np.isfinite(curve)):
                cv_curves.append(curve)
        except Exception:
            continue

    successful_fits = len(cv_curves)
    if successful_fits < 2:
        if total_splits == 0:
            message = 'CV fit variability plot not available because cross-validation was not run.'
        else:
            message = (
                'CV fit variability plot not available: fewer than two cross-validation fits '
                'produced finite curves over the displayed range.'
            )
        return {
            'available': False,
            'message': message,
            'plot': None,
            'table_html': '',
            'successful_fits': successful_fits,
            'total_splits': total_splits,
        }

    cv_curves = np.vstack(cv_curves)
    cv_mean = np.mean(cv_curves, axis=0)
    cv_sd = np.std(cv_curves, axis=0, ddof=1)
    cv_lower = cv_mean - cv_sd
    cv_upper = cv_mean + cv_sd

    try:
        final_curve = np.asarray(model_function(x_grid, **final_params), dtype=float)
    except TypeError:
        final_curve = np.asarray(model_function(x_grid, *list(final_params.values())), dtype=float)

    if final_curve.shape != x_grid.shape or not np.all(np.isfinite(final_curve)):
        return {
            'available': False,
            'message': 'CV fit variability plot not available because the final fitted curve could not be evaluated over the displayed range.',
            'plot': None,
            'table_html': '',
            'successful_fits': successful_fits,
            'total_splits': total_splits,
        }

    # Match the primary fitting plots' display logic: scale from the observed
    # data and final full-data fit, then add 10% padding. The CV band does not
    # drive the limits, so an extreme training-split fit cannot expand the
    # entire diagnostic and make it difficult to compare with the fit plot.
    x_range = _padded_axis_range(x, x_grid)
    y_range = _padded_axis_range(y, final_curve)

    band_fill = hex_to_rgba(marker_color, 0.18) if str(marker_color).startswith('#') else 'rgba(128,128,128,0.18)'
    mean_color = marker_color if str(marker_color).startswith('#') else '#555555'

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=x_grid,
        y=cv_upper,
        mode='lines',
        line=dict(width=0),
        name='CV mean + 1 SD',
        showlegend=False,
        hoverinfo='skip',
    ))
    fig.add_trace(go.Scatter(
        x=x_grid,
        y=cv_lower,
        mode='lines',
        line=dict(width=0),
        fill='tonexty',
        fillcolor=band_fill,
        name='CV mean +/- 1 SD',
        meta='CV mean - 1 SD',
        hoverinfo='skip',
    ))
    fig.add_trace(go.Scatter(
        x=x_grid,
        y=cv_mean,
        mode='lines',
        name='Mean CV fit',
        line=dict(color=mean_color, width=3, dash='dash'),
    ))
    fig.add_trace(go.Scatter(
        x=x_grid,
        y=final_curve,
        mode='lines',
        name='Final full-data fit',
        line=dict(color='black', width=3),
    ))
    fig.add_trace(go.Scatter(
        x=x,
        y=y,
        mode='markers',
        name='Observed data',
        marker=dict(color=marker_color, size=13, line=dict(color='white', width=2)),
    ))

    split_note = f'Band based on {successful_fits} successful CV fits'
    if total_splits and successful_fits != total_splits:
        split_note += f' of {total_splits} attempted splits'
    split_note += '. Mean +/- SD describes variation among CV training-set fits; it is not an uncertainty interval.'
    fig.add_annotation(
        text=split_note,
        xref='paper',
        yref='paper',
        x=0,
        y=1.02,
        showarrow=False,
        xanchor='left',
        yanchor='bottom',
        align='left',
        font=dict(size=12, color='rgba(80, 80, 80, 0.95)'),
    )

    fig.update_layout(
        template='plotly_white',
        autosize=True,
        title=title,
        xaxis_title=x_axis_title,
        yaxis_title=y_axis_title,
        legend=dict(font=dict(size=16)),
        margin=dict(l=30, r=30, t=80, b=30),
        font=dict(family='Arial, sans-serif', size=14, color='black'),
        xaxis=dict(showline=True, linewidth=2, linecolor='#767676', mirror=True, range=x_range),
        yaxis=dict(showline=True, linewidth=2, linecolor='#767676', mirror=True, range=y_range),
    )
    fig.update_xaxes(title_font=dict(size=20), tickfont=dict(size=18))
    fig.update_yaxes(title_font=dict(size=20), tickfont=dict(size=18))

    table_html = extract_plotly_data_for_table(fig)
    config = {'responsive': True, 'displaylogo': False}
    plot_html = pio.to_html(fig, full_html=False, include_plotlyjs=False, config=config)
    return {
        'available': True,
        'message': '',
        'plot': plot_html,
        'table_html': table_html,
        'successful_fits': successful_fits,
        'total_splits': total_splits,
    }


def _attach_cv_fit_variability_plots(results, analysis_config=None):
    """Attach optional CV training-fit variability plots to completed fits."""
    analysis_config = analysis_config or {}
    if not bool(analysis_config.get('include_cv_fit_variability_plot', False)):
        return

    for model_key, model_results in results.items():
        if not isinstance(model_results, dict) or 'error' in model_results or ':' not in model_key:
            continue
        approach_id, model_name = model_key.split(':', 1)
        if approach_id not in ('approach1', 'approach2'):
            continue
        display = describe_model_selection(model_key, models)

        if approach_id == 'approach1':
            model_results['cv_fit_variability_plot'] = create_cv_fit_variability_plotly(
                model_results.get('residual_x'),
                model_results.get('residual_y'),
                models[model_name]['model_function'],
                model_results.get('params', {}),
                model_results.get('cv_fit_params', []),
                f"Cross-Validation Fit Variability: {display['label']}",
                x_axis_title='Time (In Vitro Data)',
                y_axis_title='Time (In Vivo Data)',
                marker_color='black',
            )
        else:
            residual_x = model_results.get('residual_x', [None, None])
            residual_y = model_results.get('residual_y', [None, None])
            final_params = model_results.get('params', [{}, {}])
            cv_fit_params = model_results.get('cv_fit_params', [[], []])
            model_results['cv_fit_variability_plot'] = [
                create_cv_fit_variability_plotly(
                    residual_x[index], residual_y[index],
                    models[display[source]['model_name']]['model_function'],
                    final_params[index], cv_fit_params[index],
                    f"{label} Cross-Validation Fit Variability: {display[source]['label']}",
                    x_axis_title='Time', y_axis_title='Response value', marker_color=colors[source],
                )
                for index, (source, label) in enumerate((('in_vitro', 'In Vitro'), ('in_vivo', 'In Vivo')))
            ]


def create_residual_plotly(
    x,
    residuals,
    response_values,
    title,
    x_axis_title='Fitting x-axis',
    marker_color='black',
):
    """Create an independently scaled raw residual-vs-time Plotly figure."""
    x = np.asarray(x, dtype=float)
    residuals = np.asarray(residuals, dtype=float)
    response_values = np.asarray(response_values, dtype=float)
    mask = np.isfinite(x) & np.isfinite(residuals)
    x = x[mask]
    residuals = residuals[mask]

    scale_info = _residual_display_scale(residuals, response_values)
    axis_limit = scale_info['axis_limit']
    max_abs_residual = scale_info['max_abs_residual']

    fig = go.Figure()
    if x.size > 0:
        order = np.argsort(x)
        x_plot = x[order]
        residual_plot = residuals[order]
        x_min, x_max = float(np.min(x_plot)), float(np.max(x_plot))
        if x_min == x_max:
            x_min -= 0.5
            x_max += 0.5

        fig.add_shape(
            type='line',
            xref='x',
            yref='y',
            x0=x_min,
            x1=x_max,
            y0=0,
            y1=0,
            line=dict(color='black', dash='dash', width=2),
            layer='above',
        )
        fig.add_trace(go.Scatter(
            x=x_plot,
            y=residual_plot,
            mode='markers',
            name='Residuals',
            marker=dict(color=marker_color, size=15, line=dict(color='white', width=2)),
        ))

    #note = f"Maximum absolute residual: {max_abs_residual:.4g}"
    note = ''
    if scale_info['minimum_controls_scale']:
        note += 'Residuals are very small relative to the observed response range; the y-axis has not been expanded to fill the plot.'
    fig.add_annotation(
        text=note,
        xref='paper',
        yref='paper',
        x=0,
        y=1.02,
        showarrow=False,
        xanchor='left',
        yanchor='bottom',
        align='left',
        font=dict(size=12, color='rgba(80, 80, 80, 0.95)'),
    )

    fig.update_layout(
        template='plotly_white',
        autosize=True,
        title=title,
        xaxis_title=x_axis_title,
        yaxis_title='Residual (observed - predicted)',
        showlegend=False,
        margin=dict(l=30, r=30, t=60, b=30),
        font=dict(family='Arial, sans-serif', size=14, color='black'),
        xaxis=dict(showline=True, linewidth=2, linecolor='#767676', mirror=True),
        yaxis=dict(
            showline=True,
            linewidth=2,
            linecolor='#767676',
            mirror=True,
            zeroline=False,
            range=[-float(axis_limit), float(axis_limit)],
        ),
    )
    fig.update_xaxes(title_font=dict(size=20), tickfont=dict(size=18))
    fig.update_yaxes(title_font=dict(size=20), tickfont=dict(size=18))

    table_html = extract_plotly_data_for_table(fig)
    config = {'responsive': True, 'displaylogo': False}
    plot_html = pio.to_html(fig, full_html=False, include_plotlyjs=False, config=config)
    return {'plot': plot_html, 'table_html': table_html, 'scale_info': scale_info}


def create_residual_qq_plotly(
    residuals,
    response_values,
    title,
    marker_color='black',
):
    """Create a normal Q-Q plot unless residual variation is negligible."""
    residuals = _finite_vector(residuals)
    n = residuals.size

    if n < 2:
        return {
            'available': False,
            'message': 'Q-Q plot not informative: fewer than two finite residuals are available.',
            'plot': None,
            'table_html': '',
        }

    residual_sd = float(np.std(residuals, ddof=1))
    tolerance = _qq_residual_tolerance(response_values)
    if not np.isfinite(residual_sd) or residual_sd <= tolerance:
        return {
            'available': False,
            'message': 'Q-Q plot not informative: residual variation is too small relative to the response scale to assess the distribution reliably.',
            'plot': None,
            'table_html': '',
        }

    standardized = (residuals - float(np.mean(residuals))) / residual_sd
    ordered_residuals = np.sort(standardized)
    probabilities = (np.arange(1, n + 1, dtype=float) - 0.5) / n
    theoretical_quantiles = sp.stats.norm.ppf(probabilities)
    finite_mask = np.isfinite(theoretical_quantiles) & np.isfinite(ordered_residuals)
    theoretical_quantiles = theoretical_quantiles[finite_mask]
    ordered_residuals = ordered_residuals[finite_mask]

    if theoretical_quantiles.size < 2:
        return {
            'available': False,
            'message': 'Q-Q plot not informative: too few finite quantiles are available.',
            'plot': None,
            'table_html': '',
        }

    combined = np.concatenate([theoretical_quantiles, ordered_residuals])
    axis_min = float(np.min(combined))
    axis_max = float(np.max(combined))
    if axis_min == axis_max:
        axis_min -= 0.5
        axis_max += 0.5
    padding = 0.08 * (axis_max - axis_min)
    axis_min -= padding
    axis_max += padding

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=[axis_min, axis_max],
        y=[axis_min, axis_max],
        mode='lines',
        name='Normal reference line',
        line=dict(color='rgba(80, 80, 80, 0.85)', dash='dash', width=2),
    ))
    fig.add_trace(go.Scatter(
        x=theoretical_quantiles,
        y=ordered_residuals,
        mode='markers',
        name='Standardized residuals',
        marker=dict(color=marker_color, size=15, line=dict(color='white', width=2)),
    ))
    fig.update_layout(
        template='plotly_white',
        autosize=True,
        title=title,
        xaxis_title='Theoretical normal quantile',
        yaxis_title='Ordered standardized residual',
        showlegend=True,
        margin=dict(l=30, r=30, t=30, b=30),
        font=dict(family='Arial, sans-serif', size=14, color='black'),
        xaxis=dict(showline=True, linewidth=2, linecolor='#767676', mirror=True, zeroline=False, range=[axis_min, axis_max]),
        yaxis=dict(showline=True, linewidth=2, linecolor='#767676', mirror=True, zeroline=False, scaleanchor='x', scaleratio=1, range=[axis_min, axis_max]),
    )
    fig.update_xaxes(title_font=dict(size=20), tickfont=dict(size=18))
    fig.update_yaxes(title_font=dict(size=20), tickfont=dict(size=18))

    table_html = extract_plotly_data_for_table(fig)
    config = {'responsive': True, 'displaylogo': False}
    plot_html = pio.to_html(fig, full_html=False, include_plotlyjs=False, config=config)
    return {'available': True, 'message': '', 'plot': plot_html, 'table_html': table_html}


def _collect_residual_contexts(results):
    """Group residual data by approach and dataset."""
    contexts = {
        ('approach1', 'fit'): [],
        ('approach2', 'in_vitro'): [],
        ('approach2', 'in_vivo'): [],
    }
    for model_key, model_results in results.items():
        if not isinstance(model_results, dict) or 'error' in model_results or ':' not in model_key:
            continue
        approach_id, model_name = model_key.split(':', 1)
        if approach_id == 'approach1' and 'residuals' in model_results:
            contexts[('approach1', 'fit')].append({
                'model_key': model_key,
                'model_name': model_name,
                'x': model_results.get('residual_x'),
                'y': model_results.get('residual_y'),
                'residuals': model_results.get('residuals'),
                'marker_color': 'black',
                'title_prefix': 'Residuals',
                'x_axis_title': 'Time (In Vitro Data)',
            })
        elif approach_id == 'approach2' and isinstance(model_results.get('residuals'), list):
            display = describe_model_selection(model_key, models)
            residual_x = model_results.get('residual_x', [None, None])
            residual_y = model_results.get('residual_y', [None, None])
            contexts[('approach2', 'in_vitro')].append({
                'model_key': model_key,
                'model_name': display['in_vitro']['model_name'],
                'x': residual_x[0],
                'y': residual_y[0],
                'residuals': model_results['residuals'][0],
                'marker_color': colors['in_vitro'],
                'title_prefix': 'In Vitro Residuals',
                'x_axis_title': 'Time',
            })
            contexts[('approach2', 'in_vivo')].append({
                'model_key': model_key,
                'model_name': display['in_vivo']['model_name'],
                'x': residual_x[1],
                'y': residual_y[1],
                'residuals': model_results['residuals'][1],
                'marker_color': colors['in_vivo'],
                'title_prefix': 'In Vivo Residuals',
                'x_axis_title': 'Time',
            })
    return contexts


def _attach_residual_plots(results, analysis_config=None):
    """Attach the selected residual diagnostics to completed model results."""
    analysis_config = analysis_config or {}
    include_raw = bool(analysis_config.get('include_raw_residual_plots', True))
    include_qq = bool(analysis_config.get('include_residual_qq_plots', True))
    if not include_raw and not include_qq:
        return

    for (approach_id, dataset_id), items in _collect_residual_contexts(results).items():
        for item in items:
            model_results = results[item['model_key']]
            display_name = models[item['model_name']]['display_name']
            raw_plot = None
            qq_plot = None
            if include_raw:
                raw_plot = create_residual_plotly(
                    item['x'],
                    item['residuals'],
                    item['y'],
                    f"{item['title_prefix']} for {display_name} Fit",
                    x_axis_title=item['x_axis_title'],
                    marker_color=item['marker_color'],
                )
            if include_qq:
                qq_plot = create_residual_qq_plotly(
                    item['residuals'],
                    item['y'],
                    f"{item['title_prefix']} Normal Q-Q Plot for {display_name} Fit",
                    marker_color=item['marker_color'],
                )

            if approach_id == 'approach1':
                if raw_plot is not None:
                    model_results['residual_plot'] = raw_plot
                if qq_plot is not None:
                    model_results['residual_qq_plot'] = qq_plot
            else:
                idx = 0 if dataset_id == 'in_vitro' else 1
                if raw_plot is not None:
                    model_results.setdefault('residual_plot', [None, None])[idx] = raw_plot
                if qq_plot is not None:
                    model_results.setdefault('residual_qq_plot', [None, None])[idx] = qq_plot


_CV_BADGE_CLASS_BY_LEVEL = {
    'ok': 'evidence-badge-comparable',
    'caution': 'evidence-badge-lower',
    'warning': 'evidence-badge-minimal',
    'unavailable': 'evidence-badge-lower',
}

_CV_STATUS_RANK = {
    'ok': 0,
    'unavailable': 1,
    'caution': 2,
    'warning': 3,
}


def _cv_badge(label, level):
    badge_class = _CV_BADGE_CLASS_BY_LEVEL.get(level, 'evidence-badge-lower')
    return (
        f'<span class="evidence-badge {badge_class}">'
        f'{escape(label)}'
        '</span>'
    )


def _cv_worse_factor(metric, fit_value, cv_value):
    """Return how much worse CV performance is than final-model performance.

    A value near 1 indicates similar or better CV performance. Values above 1
    indicate worse CV performance, with direction interpreted using the metric's
    better_direction metadata.
    """
    fit_value = _finite_float(fit_value)
    cv_value = _finite_float(cv_value)
    if not np.isfinite(fit_value) or not np.isfinite(cv_value):
        return np.nan

    direction = metrics.get(metric, {}).get('better_direction', 'lower')

    if direction == 'higher':
        if cv_value >= fit_value:
            return 1.0
        if fit_value > 0 and cv_value <= 0:
            return np.inf
        if fit_value > 0 and cv_value > 0:
            return fit_value / cv_value
        return np.nan

    # Default: lower values are better.
    if cv_value <= fit_value:
        return 1.0
    if fit_value == 0:
        return np.inf if cv_value > 0 else 1.0
    if fit_value > 0 and cv_value > 0:
        return cv_value / fit_value
    return np.nan


def _cv_status(metric, fit_value, cv_value):
    factor = _cv_worse_factor(metric, fit_value, cv_value)
    if not np.isfinite(factor):
        return 'Unavailable', 'unavailable'
    if factor <= CV_RATIO_MODERATE_THRESHOLD:
        return 'CV similar to final', 'ok'
    if factor <= CV_RATIO_SUBSTANTIAL_THRESHOLD:
        return 'CV moderately worse', 'caution'
    return 'CV substantially worse', 'warning'


def _cv_status_badge(metric, fit_value, cv_value):
    label, level = _cv_status(metric, fit_value, cv_value)
    return _cv_badge(label, level), level


def _overall_cv_status_badge(levels):
    if not levels:
        return _cv_badge('Unavailable', 'unavailable')

    worst_level = max(levels, key=lambda level: _CV_STATUS_RANK.get(level, 0))
    if worst_level == 'warning':
        return _cv_badge('One or more CV metrics substantially worse', 'warning')
    if worst_level == 'caution':
        return _cv_badge('One or more CV metrics moderately worse', 'caution')
    if worst_level == 'unavailable':
        return _cv_badge('Review raw CV values', 'unavailable')
    return _cv_badge('No substantial CV degradation identified', 'ok')


def _cross_validation_row(model_display_name, stats_row, selected_metrics, dataset_label=None):
    row = {'Model': model_display_name}
    if dataset_label is not None:
        row['Dataset'] = dataset_label

    has_cv_value = False
    cv_status_levels = []
    for metric in selected_metrics:
        if metric in CV_SUMMARY_EXCLUDED_METRICS or metric not in metrics:
            continue
        display_name = metrics[metric]['display_name']
        fit_value = stats_row.get(metric, np.nan)
        cv_value = stats_row.get(f'CV {metric}', np.nan)
        ratio = _fit_cv_ratio(fit_value, cv_value)
        cv_value = _finite_float(cv_value)
        if np.isfinite(cv_value):
            has_cv_value = True
            _, level = _cv_status_badge(metric, fit_value, cv_value)
            cv_status_levels.append(level)
        row[f'CV {display_name}'] = cv_value
        row[f'Ratio {display_name}'] = ratio

    if has_cv_value:
        row['CV comparison'] = _overall_cv_status_badge(cv_status_levels)
        return row
    return None


def _cross_validation_table(rows):
    if not rows:
        return '<p class="evidence-note">Cross-validation summary is not available because cross-validation was not run or did not produce finite values for the selected eligible metrics. Adjusted R² and information criteria (AIC, AICc, BIC) are excluded from this table.</p>'
    df = pd.DataFrame(rows)
    return df.to_html(classes='table table-striped cv-summary-table', index=False, float_format=lambda x: f'{x:.4f}', na_rep='N/A', escape=False)


def _parameter_diagnostic_table(rows):
    if not rows:
        return '<p class="evidence-note">Fitted parameter diagnostics are not available for this approach.</p>'
    # Badge markup is intentional, but an error result may carry an unknown
    # submitted model identifier. Escape that label before rendering HTML.
    df = pd.DataFrame([{**row, 'Model': escape(str(row.get('Model', '')))} for row in rows])
    return df.to_html(classes='table table-striped parameter-diagnostics-summary-table', index=False, escape=False)


def _comparison_components(results, approach, *, include_errors=False):
    """Return each environment/model once, preferring an available fit.

    A pair may fail because of its other component. Such a pair must not mask
    diagnostics from a successful reuse of the same environment/model fit.
    """
    components = {}
    for model_key, model_results in results.items():
        if model_key.partition(':')[0] != approach:
            continue
        if model_results.get('error') and not include_errors:
            continue
        display = describe_model_selection(model_key, models)
        if approach == 'approach1':
            candidates = [(None, None, display)]
        else:
            candidates = [
                (index, label, display[source])
                for index, (source, label) in enumerate((('in_vitro', 'In Vitro'), ('in_vivo', 'In Vivo')))
            ]
        for index, dataset_label, component in candidates:
            if component is None:
                continue
            identity = (dataset_label, component['model_name'])
            previous = components.get(identity)
            if previous is None or (previous[3].get('error') and not model_results.get('error')):
                components[identity] = (component['label'], dataset_label, index, model_results)
    return components.values()


def create_parameter_diagnostics_summary(results, approach):
    """Create a compact model-comparison table of parameter diagnostic badges."""
    if approach not in ('approach1', 'approach2'):
        return '<p class="evidence-note">Fitted parameter diagnostics are not applicable because no parametric model is used.</p>'

    rows = []
    for model_display_name, dataset_label, index, model_results in _comparison_components(
        results, approach, include_errors=True,
    ):
        if model_results.get('error'):
            diagnostic = '<span class="evidence-badge evidence-badge-minimal">Parameter uncertainty unavailable</span>'
        elif approach == 'approach1':
            diagnostic = extract_parameter_diagnostic_badges_html(model_results.get('parameter_diagnostics_html'))
        else:
            diagnostics = model_results.get('parameter_diagnostics_html') or []
            diagnostics_html = diagnostics[index] if index < len(diagnostics) else ''
            diagnostic = extract_parameter_diagnostic_badges_html(diagnostics_html)
        row = {'Model': model_display_name}
        if dataset_label is not None:
            row['Dataset'] = dataset_label
        row['Fitted parameter diagnostics'] = diagnostic
        rows.append(row)

    return _parameter_diagnostic_table(rows)


def create_cross_validation_summary(results, approach, selected_metrics):
    """Create compact model-comparison tables for CV scores.

    The table reports mean cross-validation scores that were already calculated
    during fitting, plus a neutral fit/CV ratio for each selected metric.
    """
    if approach not in ('approach1', 'approach2'):
        return '<p class="evidence-note">Cross-validation summary is not applicable because no parametric model is used.</p>'

    rows = []
    for model_display_name, dataset_label, index, model_results in _comparison_components(results, approach):
        stats = model_results['stats'] if index is None else model_results['stats'][index]
        row = _cross_validation_row(
            model_display_name, stats.iloc[0], selected_metrics, dataset_label=dataset_label,
        )
        if row:
            rows.append(row)

    table = _cross_validation_table(rows)
    if approach == 'approach2' and rows:
        table += ('<p class="evidence-note">Each model is shown once per environment. '
                  'Cross-validation uses held-out observations within that calibration environment; '
                  'it does not establish IVIVC transferability or performance on a separate in vivo prediction dataset.</p>')
    return table

def create_comparison(results, approach):
    comparison_data = []
    seen_components = set()
    seen_pairs = set()
    for model_key, model_results in results.items():
        parts = model_key.split(':', 1)
        approach_id = parts[0]
        model_name = parts[1] if len(parts) > 1 else None

        if approach_id != approach:
            continue

        # Approach 3 has no fitted model and therefore no model-comparison row.
        if model_name is None:
            continue

        display = describe_model_selection(model_key, models)
        if display['key'] in seen_pairs:
            continue
        seen_pairs.add(display['key'])
        if 'error' in model_results and model_results['error'] is not None:
            comparison_data.append({
                'Model': display['label'],
                'error': model_results['error']
            })
        else:
            if approach == 'approach1':
                tmp_comparison_data = {'Model': display['label']}
                for k,v in model_results['stats'].iloc[0].items():
                    if k.startswith('CV '):
                        continue
                        #metric = k[3:]
                    else:
                        metric = k
                    tmp_comparison_data.update({f'{metrics[metric]["display_name"]}':v})
                comparison_data.append(tmp_comparison_data)
            if approach == 'approach2':
                for i, (source, dataset_label) in enumerate((('in_vitro', 'In Vitro'), ('in_vivo', 'In Vivo'))):
                    component = display[source]
                    identity = (source, component['model_name'])
                    if identity in seen_components:
                        continue
                    seen_components.add(identity)
                    tmp_comparison_data = {'Model': component['label'], 'Dataset': dataset_label}
                    for k,v in model_results['stats'][i].iloc[0].items():
                        if k.startswith('CV '):
                            continue
                            #metric = k[3:]
                        else:
                            metric = k
                        tmp_comparison_data.update({f'{metrics[metric]["display_name"]}':v})
                    comparison_data.append(tmp_comparison_data)

    df = pd.DataFrame(comparison_data)
    metrics_table = df.to_html(classes='table table-striped', index=False, float_format=lambda x: f'{x:.4f}')

    # Create pairwise comparison table using KS test
#    n_models = len(model_keys)
#    if approach == 'approach1':
#        ks_matrix = np.zeros((n_models, n_models))
#        np.fill_diagonal(ks_matrix, 1)
#        for i in range(n_models):
#            for j in range(i+1, n_models):
#                try:
#                    _, p_value = sp.stats.ks_2samp(results[model_keys[i]]['predictions'], results[model_keys[j]]['predictions'])
#                except Exception as e:
#                    print(f"Error processing prediction: {e}")
#                    p_value = np.nan
#                ks_matrix[i, j] = ks_matrix[j, i] = p_value
#        df_ks = pd.DataFrame(ks_matrix, index=model_display_names, columns=model_display_names)
#        ks_table = df_ks.to_html(classes='table table-striped', float_format=lambda x: f'{x:.4f}')
#        ks_tables = [ks_table]
#    elif approach == 'approach2':
#        ks_tables = []
#        for r in [1,2]:
#            ks_matrix = np.zeros((n_models, n_models))
#            np.fill_diagonal(ks_matrix, 1)
#            for i in range(n_models):
#                for j in range(i+1, n_models):
#                    try:
#                        _, p_value = sp.stats.ks_2samp(results[model_keys[i]]['predictions'][r-1], results[model_keys[j]]['predictions'][r-1])
#                    except Exception as e:
#                        print(f"Error processing prediction: {e}")
#                        p_value = np.nan
#                    ks_matrix[i, j] = ks_matrix[j, i] = p_value
#            df_ks = pd.DataFrame(ks_matrix, index=model_display_names, columns=model_display_names)
#            ks_table = df_ks.to_html(classes='table table-striped', float_format=lambda x: f'{x:.4f}')
#            ks_tables.append(ks_table)
#    elif approach == 'approach3':
#        ks_tables = [None]
    ks_tables = [None]

    return metrics_table, ks_tables

    
def create_initial_plotly(t1, m1, t2, m2):
    fig = go.Figure()
    # In Vitro Data (actual)
    fig.add_trace(go.Scatter(
        x=t1, y=m1,
        mode='markers',
        name='In Vitro Data (raw input)',
        marker=dict(color=colors['in_vitro'], size=24, line=dict(color='white', width=2))
    ))
    # In Vivo Data (actual)
    fig.add_trace(go.Scatter(
        x=t2, y=m2,
        mode='markers',
        name='In Vivo Data (raw input)',
        marker=dict(color=colors['in_vivo'], size=24, line=dict(color='white', width=2))
    ))
    fig.update_layout(
        template='plotly_white',
        autosize=True, 
        xaxis_title='Time',
        yaxis_title='Value',
        legend=dict(font=dict(size=18)),  # Slightly smaller than base font
        margin=dict(l=30, r=30, t=30, b=30),
        font=dict(
            family="Arial, sans-serif",
            size=14,  # Base font size
            color="black"
        ),
        xaxis=dict(
            showline=True,
            linewidth=2,
            linecolor='#767676',
            mirror=True
        ),
        yaxis=dict(
            showline=True,
            linewidth=2,
            linecolor='#767676',
            mirror=True
        )
    )
    # Update axes with relative font sizes
    fig.update_xaxes(
        title_font=dict(size=20),  # Slightly larger than base font
        tickfont=dict(size=18)
    )
    fig.update_yaxes(
        title_font=dict(size=20),  # Slightly larger than base font
        tickfont=dict(size=18)
    )
    # Extract data as HTML table
    table_html = extract_plotly_data_for_table(fig)
    # Configure the plot for download options
    config = {'responsive': True,'displaylogo': False}
    # Convert the figure to HTML
    plot_html = pio.to_html(fig, full_html=False, include_plotlyjs=False, config=config)
    return {'plot':plot_html, 'table_html': table_html}

def _create_interpolation_plotly(
    t1, m1, t2, m2, interp_x1, interp_y1, interp_x2, interp_y2, point_count_note=None
):
    fig = go.Figure()
    # Draw the measured/scaled points first so the larger open interpolation
    # markers remain visible when both series share a coordinate.
    fig.add_trace(go.Scatter(
        x=t1, y=m1,
        mode='markers',
        name='In Vitro Data (preprocessed)',
        marker=dict(color=colors['in_vitro'], size=14, symbol='circle', line=dict(color='white', width=2))
    ))
    fig.add_trace(go.Scatter(
        x=t2, y=m2,
        mode='markers',
        name='In Vivo Data (preprocessed)',
        marker=dict(color=colors['in_vivo'], size=14, symbol='diamond', line=dict(color='white', width=2))
    ))
    # Filled/open variants retain a consistent shape for each dataset while
    # making interpolated points visible outside overlapping measured points.
    fig.add_trace(go.Scatter(
        x=interp_x1, y=interp_y1,
        mode='markers',
        name='In Vitro Data (interpolated)',
        marker=dict(color=colors['in_vitro'], size=22, symbol='circle-open', line=dict(color='#1f1f1f', width=2.5))
    ))
    fig.add_trace(go.Scatter(
        x=interp_x2, y=interp_y2,
        mode='markers',
        name='In Vivo Data (interpolated)',
        marker=dict(color=colors['in_vivo'], size=22, symbol='diamond-open', line=dict(color='#1f1f1f', width=2.5))
    ))
    if point_count_note:
        fig.add_annotation(
            text=point_count_note,
            xref='paper',
            yref='paper',
            x=0,
            y=1.02,
            showarrow=False,
            xanchor='left',
            yanchor='bottom',
            align='left',
            font=dict(size=12, color='rgba(80, 80, 80, 0.95)'),
        )
    fig.update_layout(
        template='plotly_white',
        autosize=True, 
        xaxis_title='Time',
        yaxis_title='Value',
        legend=dict(font=dict(size=13)),
        margin=dict(l=30, r=30, t=60 if point_count_note else 30, b=30),
        font=dict(
            family="Arial, sans-serif",
            size=12,
            color="black"
        ),
        xaxis=dict(
            showline=True,
            linewidth=2,
            linecolor='#767676',
            mirror=True
        ),
        yaxis=dict(
            showline=True,
            linewidth=2,
            linecolor='#767676',
            mirror=True
        )
    )
    fig.update_xaxes(
        title_font=dict(size=16),
        tickfont=dict(size=13)
    )
    fig.update_yaxes(
        title_font=dict(size=16),
        tickfont=dict(size=13)
    )
    table_html = extract_plotly_data_for_table(fig)
    config = {'responsive': True, 'displaylogo': False}
    plot_html = pio.to_html(fig, full_html=False, include_plotlyjs=False, config=config)
    return {'plot': plot_html, 'table_html': table_html}

def create_interpolation_plotly(t1, m1, t2, m2, tt, mi1, mi2):
    """Plot response values estimated at a shared time grid."""
    raw_mask1 = np.isfinite(np.asarray(t1, dtype=float)) & np.isfinite(np.asarray(m1, dtype=float))
    raw_mask2 = np.isfinite(np.asarray(t2, dtype=float)) & np.isfinite(np.asarray(m2, dtype=float))
    interp_time = np.isfinite(np.asarray(tt, dtype=float))
    raw_n1 = int(np.count_nonzero(raw_mask1))
    raw_n2 = int(np.count_nonzero(raw_mask2))
    interp_n1 = int(np.count_nonzero(interp_time & np.isfinite(np.asarray(mi1, dtype=float))))
    interp_n2 = int(np.count_nonzero(interp_time & np.isfinite(np.asarray(mi2, dtype=float))))
    point_count_note = (
        f'Points in by-time datasets: in vitro {interp_n1} (raw {raw_n1}); '
        f'in vivo {interp_n2} (raw {raw_n2}).'
    )
    return _create_interpolation_plotly(
        t1, m1, t2, m2, tt, mi1, tt, mi2, point_count_note=point_count_note
    )


def create_value_interpolation_plotly(t1, m1, t2, m2, mm, ti1, ti2):
    """Plot times estimated at a shared response-value grid."""
    raw_mask1 = np.isfinite(np.asarray(t1, dtype=float)) & np.isfinite(np.asarray(m1, dtype=float))
    raw_mask2 = np.isfinite(np.asarray(t2, dtype=float)) & np.isfinite(np.asarray(m2, dtype=float))
    shared_values = np.isfinite(np.asarray(mm, dtype=float))
    raw_n1 = int(np.count_nonzero(raw_mask1))
    raw_n2 = int(np.count_nonzero(raw_mask2))
    interp_n1 = int(np.count_nonzero(shared_values & np.isfinite(np.asarray(ti1, dtype=float))))
    interp_n2 = int(np.count_nonzero(shared_values & np.isfinite(np.asarray(ti2, dtype=float))))
    point_count_note = (
        f'Points in by-response-value datasets: in vitro {interp_n1} (raw {raw_n1}); '
        f'in vivo {interp_n2} (raw {raw_n2}).'
    )
    return _create_interpolation_plotly(
        t1, m1, t2, m2, ti1, mm, ti2, mm, point_count_note=point_count_note
    )

def create_prediction_interpolation_plotly(t1, m1):
    fig = go.Figure()
    # In Vitro Data (actual)
    fig.add_trace(go.Scatter(
        x=t1, y=m1,
        mode='markers',
        name='In Vitro Data (scaled/normed)',
        marker=dict(color=colors['prediction_input'], size=15, line=dict(color='white', width=2))
    ))
    fig.update_layout(
        template='plotly_white',
        autosize=True, 
        xaxis_title='Time',
        yaxis_title='Value',
        legend=dict(font=dict(size=18)),  # Slightly smaller than base font
        showlegend=True,  # Force legend to show even with one trace
        margin=dict(l=30, r=30, t=30, b=30),
        font=dict(
            family="Arial, sans-serif",
            size=14,  # Base font size
            color="black"
        ),
        xaxis=dict(
            showline=True,
            linewidth=2,
            linecolor='#767676',
            mirror=True
        ),
        yaxis=dict(
            showline=True,
            linewidth=2,
            linecolor='#767676',
            mirror=True
        )
    )
    # Update axes with relative font sizes
    fig.update_xaxes(
        title_font=dict(size=20),  # Slightly larger than base font
        tickfont=dict(size=18)
    )
    fig.update_yaxes(
        title_font=dict(size=20),  # Slightly larger than base font
        tickfont=dict(size=18)
    )
    # Extract data as HTML table
    table_html = extract_plotly_data_for_table(fig)

    # Configure the plot for download options
    config = {
        'responsive': True,
        'displaylogo': False,
    }
    # Convert the figure to HTML
    plot_html = pio.to_html(fig, full_html=False, include_plotlyjs=False, config=config)
    return {'plot':plot_html, 'table_html': table_html}

def write_plotly_data_to_excel(fig, filename, directory):
    full_path = os.path.join(directory, filename)
    # Extract axis titles
    x_title = fig.layout.xaxis.title.text if fig.layout.xaxis.title else 'x'
    y_title = fig.layout.yaxis.title.text if fig.layout.yaxis.title else 'y'
    with pd.ExcelWriter(full_path, engine='openpyxl') as writer:
        for trace in fig.data:
            df = pd.DataFrame({
                x_title: trace.x,
                y_title: trace.y
            })
            df.to_excel(writer, sheet_name=trace.name[:31], index=False)
    return full_path

def _plot_table_axis_label(axis_title):
    """Return a concise, readable axis label for downloaded plot data."""
    label = str(axis_title or '').strip() or 'Value'
    exact_labels = {
        'Time (In Vitro Data)': 'In vitro time',
        'Time (In Vivo Data)': 'In vivo time',
        'Value': 'Response value',
    }
    if label in exact_labels:
        return exact_labels[label]
    if label.endswith(' (In Vitro Data)'):
        base = label[:-len(' (In Vitro Data)')].strip().lower()
        return f'In vitro {base}'
    if label.endswith(' (In Vivo Data)'):
        base = label[:-len(' (In Vivo Data)')].strip().lower()
        return f'In vivo {base}'
    return label


def _plot_table_series_label(trace_name):
    """Return a concise series label without changing the visible plot legend."""
    label = str(trace_name or '').strip()
    replacements = {
        'Data': 'observed data',
        '95% Parameter-Uncertainty Band Upper Bound': '95% band upper',
        '95% Parameter-Uncertainty Band Lower Bound': '95% band lower',
        '95% Parameter-Uncertainty Band Upper Bound (In Vitro)': '95% band upper, in vitro',
        '95% Parameter-Uncertainty Band Lower Bound (In Vitro)': '95% band lower, in vitro',
        '95% Parameter-Uncertainty Band Upper Bound (In Vivo)': '95% band upper, in vivo',
        '95% Parameter-Uncertainty Band Lower Bound (In Vivo)': '95% band lower, in vivo',
    }
    if label in replacements:
        return replacements[label]
    if not label:
        return 'series'
    if label.endswith(' (In Vitro Data)'):
        base = label[:-len(' (In Vitro Data)')].replace(' Fit', ' fit')
        return f'{base}, in vitro'
    if label.endswith(' (In Vivo Data)'):
        base = label[:-len(' (In Vivo Data)')].replace(' Fit', ' fit')
        return f'{base}, in vivo'
    return (
        label
        .replace('In Vitro', 'in vitro')
        .replace('In Vivo', 'in vivo')
        .replace(' Data', ' data')
        .replace(' Fit', ' fit')
    )


def _plot_table_column_label(axis_title, trace_name, bound=None):
    axis_label = _plot_table_axis_label(axis_title)
    series_label = _plot_table_series_label(trace_name)
    if bound:
        series_label = f'{series_label} {bound} bound'
    return f'{axis_label} ({series_label})'


def extract_plotly_data_for_table(fig):
    """Return an HTML table containing plotted series and uncertainty bounds."""
    _apply_accessible_plot_styles(fig)

    x_title = fig.layout.xaxis.title.text if fig.layout.xaxis.title else 'X'
    y_title = fig.layout.yaxis.title.text if fig.layout.yaxis.title else 'Y'

    max_length = 0
    trace_data = []
    name_counts = {}
    has_numerical_prediction_records = False

    for trace in fig.data:
        trace_metadata = getattr(trace, 'meta', None)
        if isinstance(trace_metadata, dict) and trace_metadata.get('exclude_from_data_table'):
            continue
        if not (hasattr(trace, 'x') and hasattr(trace, 'y')):
            continue
        if trace.x is None or trace.y is None:
            continue

        base_name = str(getattr(trace, 'name', '') or '').strip()
        if 'Parameter-Uncertainty Band' in base_name:
            has_numerical_prediction_records = True  # Keep small fitted-band bounds as well.
        if not base_name:
            continue
        table_name = getattr(trace, 'meta', None)
        if not isinstance(table_name, str) or not table_name.strip():
            table_name = base_name
        else:
            table_name = table_name.strip()
        name_counts[table_name] = name_counts.get(table_name, 0) + 1
        trace_name = table_name if name_counts[table_name] == 1 else f'{table_name} ({name_counts[table_name]})'

        x_values = list(trace.x)
        y_values = list(trace.y)
        max_length = max(max_length, len(x_values), len(y_values))
        columns = {
            _plot_table_column_label(x_title, trace_name): x_values,
            _plot_table_column_label(y_title, trace_name): y_values,
        }

        for axis_name, values, axis_title in (
            ('error_x', x_values, x_title),
            ('error_y', y_values, y_title),
        ):
            error = getattr(trace, axis_name, None)
            if error is None or getattr(error, 'visible', True) is False:
                continue
            error_plus = getattr(error, 'array', None)
            if error_plus is None:
                continue
            error_plus = list(error_plus)
            error_minus_raw = getattr(error, 'arrayminus', None)
            error_minus = list(error_minus_raw) if error_minus_raw is not None else list(error_plus)
            n = min(len(values), len(error_plus), len(error_minus))
            if n == 0:
                continue
            try:
                center = np.asarray(values[:n], dtype=float)
                plus = np.asarray(error_plus[:n], dtype=float)
                minus = np.asarray(error_minus[:n], dtype=float)
                columns[_plot_table_column_label(axis_title, trace_name, 'lower')] = list(center - minus)
                columns[_plot_table_column_label(axis_title, trace_name, 'upper')] = list(center + plus)
            except (TypeError, ValueError):
                continue

        if isinstance(trace_metadata, dict) and 'prediction_records' in trace_metadata:
            has_numerical_prediction_records = True
            records = trace_metadata['prediction_records']
            bound_axis_title = (x_title if trace_metadata.get('prediction_output_kind') == 'time' else y_title)
            # Percentile intervals need not contain the fitted-parameter point.
            # Export their actual endpoints, not re-centered bar lengths.
            for bound in ('lower', 'upper'):
                columns[_plot_table_column_label(bound_axis_title, trace_name, bound)] = [
                    row.get(f'{bound}_95') for row in records
                ]
            for key, label in (
                ('status', 'Prediction status'),
                ('interval_status', 'Interval status'),
                ('extrapolation_status', 'Calibration domain status'),
                ('extrapolation_reason', 'Extrapolation reason'),
                ('interval_extrapolation_status', 'Interval domain status'),
                ('calibration_ranges', 'Calibration ranges (analyzed scales)'),
                ('inverse_extrapolated_samples', 'Inverse draws outside calibration times'),
                ('inverse_failed_draw_reasons', 'Failed inverse draws by reason'),
                ('inverse_minimum_time', 'Inverse minimum time'),
                ('inverse_max_expansions', 'Inverse maximum search expansions'),
                ('interval_valid_samples', 'Usable draws'),
                ('interval_requested_samples', 'Requested draws'),
            ):
                columns[f'{label} ({trace_name})'] = [row.get(key) for row in records]
            if any('interval_policy' in row for row in records):
                for key, label in (
                    ('interval_policy', 'Inverse interval policy'),
                    ('interval_min_valid_fraction', 'Minimum usable fraction'),
                    ('interval_conditional', 'Conditional inverse interval'),
                ):
                    columns[f'{label} ({trace_name})'] = [row.get(key) for row in records]
            if any(row.get('future_observation_variability_included') for row in records):
                dynamic_cv = any('future_cv' in row for row in records)
                for key, label in (
                    ('future_observation_uncertainty_source', 'Future error source'),
                    ('future_standard_uncertainty', 'Future SD/SEM at central prediction (analyzed scale)' if dynamic_cv else 'Future SD/SEM on analyzed scale'),
                    ('future_uncertainty_kind', 'Future error type'),
                    ('future_response_kind', 'Future measurement type'),
                    ('future_replicate_count', 'Future independent count (used for SEM)' if dynamic_cv else 'Source replicate count (metadata)'),
                    ('future_calibration_time', 'Matched calibration time'),
                    ('future_lookup_rule', 'Future error lookup rule'),
                    ('future_lookup_extrapolated', 'Future error profile extended'),
                    ('value_interval_kind', 'Response interval interpretation'),
                    ('value_interval_status', 'Response interval status'),
                    ('value_interval_valid_samples', 'Response usable draws'),
                    ('value_interval_requested_samples', 'Response requested draws'),
                    ('value_interval_conditional', 'Conditional response interval'),
                    ('propagated_response_lower_95', 'Propagated response lower 95% before future variability'),
                    ('propagated_response_upper_95', 'Propagated response upper 95% before future variability'),
                    ('propagated_response_interval_kind', 'Propagated response interpretation'),
                    ('propagated_response_interval_status', 'Propagated response status'),
                ):
                    columns[f'{label} ({trace_name})'] = [row.get(key) for row in records]
                if dynamic_cv:
                    for key, label in (
                        ('future_cv', 'Future CV (fraction)'),
                        ('future_minimum_sd_original', 'Future minimum individual SD (original in vivo units)'),
                        ('future_response_scale', 'Original response scale factor'),
                        ('future_response_offset', 'Original response offset'),
                        ('future_standard_uncertainty_reference', 'Displayed future SD/SEM evaluated at'),
                        ('future_error_profile_fixed', 'Future absolute error held fixed across draws'),
                    ):
                        columns[f'{label} ({trace_name})'] = [row.get(key) for row in records]
                if trace_metadata.get('prediction_output_kind') == 'time':
                    for bound in ('lower', 'upper'):
                        columns[_plot_table_column_label(y_title, trace_name, bound)] = [
                            row.get(f'response_{bound}_95') for row in records]
            if any('input_standard_uncertainty' in row for row in records):
                for key, label in (
                    ('interval_kind', 'Primary interval interpretation'),
                    ('input_standard_uncertainty', 'Input standard uncertainty'),
                    ('input_uncertainty_kind', 'Input error type'),
                    ('input_response_kind', 'Input response type'),
                    ('input_replicate_count', 'Input replicate count'),
                    ('value_interval_kind', 'Response interval interpretation'),
                    ('value_interval_status', 'Response interval status'),
                ):
                    if any(key in row for row in records):
                        columns[f'{label} ({trace_name})'] = [row.get(key) for row in records]
                if trace_metadata.get('prediction_output_kind') == 'time':
                    for bound in ('lower', 'upper'):
                        columns[_plot_table_column_label(y_title, trace_name, bound)] = [
                            row.get(f'response_{bound}_95') for row in records
                        ]

        trace_data.append(columns)

    if not trace_data:
        return '<p>No data available</p>'

    table_dfs = []
    for columns in trace_data:
        padded = {}
        for column_name, values in columns.items():
            padded[column_name] = list(values) + [''] * (max_length - len(values))
        table_dfs.append(pd.DataFrame(padded))

    combined_df = pd.concat(table_dfs, axis=1)
    return combined_df.to_html(
        classes='table table-striped',
        table_id=f'plot-data-{uuid4().hex}',
        index=False,
        float_format=lambda x: (repr(float(x)) if has_numerical_prediction_records else f'{x:.4f}') if pd.notnull(x) else '',
        escape=False,
        na_rep='',
    )

def create_plotly_a1(x, y, model_info, include_bands=True):
    # Create the scatter plot for the data
    trace_data = go.Scatter(x=x, y=y, mode='markers', name='Data', marker=dict(color='black', size=15, line=dict(color='white', width=2)), zorder=10)

    # Create the smooth line for the model fit
    x_smooth = np.linspace(min(x), max(x), max(len(x),10))
    y_smooth = model_info['model_function'](x_smooth, **model_info['params'])
    trace_fit = go.Scatter(x=x_smooth, y=y_smooth, mode='lines', name=f"{model_info['model_name']} Fit", line=dict(color='black', dash='dash', width=3), zorder=9)

    traces = [trace_data, trace_fit]
    uncertainty_warnings = []

    # Manual axis ranges: observed data + final fit, with 10% padding.
    x_range = _padded_axis_range(x, x_smooth)
    y_range = _padded_axis_range(y, y_smooth)
    
    # Add parameter-uncertainty bands if requested and covariance matrix is available
    if include_bands:
        if 'pcov' not in model_info or model_info['pcov'] is None:
            uncertainty_warnings.append(
                _uncertainty_unavailable_warning(reason='covariance_unavailable')
            )
        else:
            try:
                bands = curve_parameter_intervals(
                    model_info['model_function'],
                    x_smooth,
                    model_info['params'],
                    model_info['pcov'],
                )
                uncertainty_warnings.extend(
                    _assess_uncertainty_band_visibility(
                        bands['lower'], bands['upper'], y_range
                    )
                )

                finite_band_mask = np.isfinite(bands['lower']) & np.isfinite(bands['upper'])
                if np.any(finite_band_mask):
                    # Add confidence band. Nonfinite points remain gaps in the Plotly trace.
                    trace_upper = go.Scatter(
                        x=x_smooth, y=bands['upper'],
                        mode='lines',
                        line=dict(width=0),
                        name='95% Parameter-Uncertainty Band Upper Bound',
                        showlegend=False,
                        hoverinfo='skip',
                        zorder=0
                    )

                    trace_lower = go.Scatter(
                        x=x_smooth, y=bands['lower'],
                        mode='lines',
                        fill='tonexty',
                        fillcolor='rgba(128,128,128,0.3)',
                        line=dict(width=0),
                        name='95% Parameter-Uncertainty Band',
                        meta='95% Parameter-Uncertainty Band Lower Bound',
                        hoverinfo='skip',
                        zorder=0
                    )

                    # Insert bands before the fit line for proper layering
                    traces = [trace_data, trace_upper, trace_lower, trace_fit]

            except Exception as e:
                print(f"Warning: Could not generate parameter-uncertainty bands: {e}")
                uncertainty_warnings.append(_uncertainty_unavailable_warning())

    # Create the figure and add the traces
    fig = go.Figure(data=traces)

    # Create the layout
    fig.update_layout(
        template='plotly_white',
        autosize=True, 
        title=f"Time Series Data with {model_info['model_name']} Fit",
        xaxis_title='Time (In Vitro Data)',
        yaxis_title='Time (In Vivo Data)',
        legend=dict(font=dict(size=18)),  # Slightly smaller than base font
        margin=dict(l=30, r=30, t=30, b=30),
        font=dict(
            family="Arial, sans-serif",
            size=14,  # Base font size
            color="black"
        ),
        xaxis=dict(
            range=x_range,  # Manual range
            showline=True,
            linewidth=2,
            linecolor='black',
            mirror=True,
            layer='above traces'
        ),
        yaxis=dict(
            range=y_range,  # Manual range
            showline=True,
            linewidth=2,
            linecolor='black',
            mirror=True,
            layer='above traces'
        )
    )
    # Update axes with relative font sizes
    fig.update_xaxes(
        title_font=dict(size=20),  # Slightly larger than base font
        tickfont=dict(size=18)
    )
    fig.update_yaxes(
        title_font=dict(size=20),  # Slightly larger than base font
        tickfont=dict(size=18)
    )
    # Draw an explicit border around the plotting area. Mirrored axis lines can
    # be obscured by filled prediction-band traces in some Plotly/browser
    # combinations, whereas a paper-referenced shape remains visible above all
    # traces and matches the boxed appearance of the diagnostic plots.
    fig.add_shape(
        type='rect',
        xref='paper',
        yref='paper',
        x0=0,
        y0=0,
        x1=1,
        y1=1,
        line=dict(color='#767676', width=2),
        fillcolor='rgba(0, 0, 0, 0)',
        layer='above'
    )
    # Extract data as HTML table
    table_html = extract_plotly_data_for_table(fig)
    # Configure the plot for download options
    config = {
        'responsive': True,
        'displaylogo': False,
    }
    # Convert the figure to HTML
    plot_html = pio.to_html(fig, full_html=False, include_plotlyjs=False, config=config)
    return {
        'plot': plot_html,
        'table_html': table_html,
        'uncertainty_warnings': _merge_uncertainty_warnings(uncertainty_warnings),
    }

def create_plotly_a2(x1, y1, x2, y2, model_info, include_bands=True):
    # The singular fields remain supported for existing same-model callers.
    model_function1 = model_info.get('model_function1', model_info.get('model_function'))
    model_function2 = model_info.get('model_function2', model_info.get('model_function'))
    model_name1 = model_info.get('model_name1', model_info['model_name'])
    model_name2 = model_info.get('model_name2', model_info['model_name'])
    # Create traces for the datasets
    trace1 = go.Scatter(
        x=x1, y=y1,
        mode='markers',
        name='In Vitro Data',
        marker=dict(
            color=colors['in_vitro'],
            size=15,
            line=dict(
                color='white',
                width=2
            ),
            symbol='circle'
        ),
        zorder=10
    )

    trace2 = go.Scatter(
        x=x2, y=y2,
        mode='markers',
        name='In Vivo Data',
        marker=dict(
            color=colors['in_vivo'],
            size=15,
            line=dict(
                color='white',
                width=2
            ),
            symbol='circle'
        ),
        zorder=10
    )
    observation_limits = []
    for index, (trace, response) in enumerate(((trace1, y1), (trace2, y2)), start=1):
        uncertainty = model_info.get(f'observation_uncertainty{index}')
        if uncertainty is not None:
            sigma = np.asarray(uncertainty['standard_uncertainty'], dtype=float)
            trace.error_y = dict(type='data', array=sigma, symmetric=True, visible=True,
                                 color=trace.marker.color, thickness=2, width=5)
            trace.meta = {'observation_uncertainty_kind': uncertainty['uncertainty_kind']}
            trace.name += ' (± ' + uncertainty['uncertainty_kind'].upper() + ')'
            observation_limits.extend((np.asarray(response) - sigma, np.asarray(response) + sigma))

    # Create smooth lines for model fits
    x_smooth = np.linspace(min(np.concatenate([x1,x2])), max(np.concatenate([x1,x2])), 200)
    y_smooth1 = model_function1(x_smooth, **model_info['params1'])
    y_smooth2 = model_function2(x_smooth, **model_info['params2'])

    # Manual axis ranges: observed data + final fits, with 10% padding.
    x_range = _padded_axis_range(x1, x2, x_smooth)
    y_range = _padded_axis_range(y1, y2, y_smooth1, y_smooth2, *observation_limits)

    traces = [trace1, trace2]
    uncertainty_warnings = []
    
    # Add parameter-uncertainty bands for dataset 1 (In Vitro) if requested.
    if include_bands:
        if 'pcov1' not in model_info or model_info['pcov1'] is None:
            uncertainty_warnings.append(
                _uncertainty_unavailable_warning('In vitro', 'covariance_unavailable')
            )
        else:
            try:
                bands1 = curve_parameter_intervals(
                    model_function1,
                    x_smooth,
                    model_info['params1'],
                    model_info['pcov1'],
                )
                uncertainty_warnings.extend(
                    _assess_uncertainty_band_visibility(
                        bands1['lower'], bands1['upper'], y_range, 'In vitro'
                    )
                )

                finite_band_mask1 = np.isfinite(bands1['lower']) & np.isfinite(bands1['upper'])
                if np.any(finite_band_mask1):
                    trace1_upper = go.Scatter(
                        x=x_smooth, y=bands1['upper'],
                        mode='lines',
                        line=dict(width=0),
                        name='95% Parameter-Uncertainty Band Upper Bound (In Vitro)',
                        showlegend=False,
                        hoverinfo='skip',
                        zorder=0
                    )

                    trace1_lower = go.Scatter(
                        x=x_smooth, y=bands1['lower'],
                        mode='lines',
                        fill='tonexty',
                        fillcolor=hex_to_rgba(colors['in_vitro'], 0.2),
                        line=dict(width=0),
                        name='95% Parameter-Uncertainty Band (In Vitro)',
                        meta='95% Parameter-Uncertainty Band Lower Bound (In Vitro)',
                        hoverinfo='skip',
                        zorder=0
                    )

                    traces.extend([trace1_upper, trace1_lower])

            except Exception as e:
                print(f"Warning: Could not generate parameter-uncertainty bands for dataset 1: {e}")
                uncertainty_warnings.append(_uncertainty_unavailable_warning('In vitro'))

    # Add parameter-uncertainty bands for dataset 2 (In Vivo) if requested.
    if include_bands:
        if 'pcov2' not in model_info or model_info['pcov2'] is None:
            uncertainty_warnings.append(
                _uncertainty_unavailable_warning('In vivo', 'covariance_unavailable')
            )
        else:
            try:
                bands2 = curve_parameter_intervals(
                    model_function2,
                    x_smooth,
                    model_info['params2'],
                    model_info['pcov2'],
                )
                uncertainty_warnings.extend(
                    _assess_uncertainty_band_visibility(
                        bands2['lower'], bands2['upper'], y_range, 'In vivo'
                    )
                )

                finite_band_mask2 = np.isfinite(bands2['lower']) & np.isfinite(bands2['upper'])
                if np.any(finite_band_mask2):
                    trace2_upper = go.Scatter(
                        x=x_smooth, y=bands2['upper'],
                        mode='lines',
                        line=dict(width=0),
                        name='95% Parameter-Uncertainty Band Upper Bound (In Vivo)',
                        showlegend=False,
                        hoverinfo='skip',
                        zorder=0
                    )

                    trace2_lower = go.Scatter(
                        x=x_smooth, y=bands2['lower'],
                        mode='lines',
                        fill='tonexty',
                        fillcolor=hex_to_rgba(colors['in_vivo'], 0.2),
                        line=dict(width=0),
                        name='95% Parameter-Uncertainty Band (In Vivo)',
                        meta='95% Parameter-Uncertainty Band Lower Bound (In Vivo)',
                        hoverinfo='skip',
                        zorder=0
                    )

                    traces.extend([trace2_upper, trace2_lower])

            except Exception as e:
                print(f"Warning: Could not generate parameter-uncertainty bands for dataset 2: {e}")
                uncertainty_warnings.append(_uncertainty_unavailable_warning('In vivo'))


    trace3 = go.Scatter(
        x=x_smooth, y=y_smooth1,
        mode='lines',
        name=f"{model_name1} Fit (In Vitro Data)",
        line=dict(color=colors['in_vitro'], dash='dash', width=3),
        zorder=9
    )

    trace4 = go.Scatter(
        x=x_smooth, y=y_smooth2,
        mode='lines',
        name=f"{model_name2} Fit (In Vivo Data)",
        line=dict(color=colors['in_vivo'], dash='dash', width=3),
        zorder=9
    )

    traces.extend([trace3, trace4])

    # Create the layout
    layout = dict(
        template='plotly_white',
        autosize=True, 
        title=f"Time Series Data with {model_info['model_name']} Fit",
        xaxis_title='Time',
        yaxis_title='Value',
        legend=dict(font=dict(size=18)),  # Slightly smaller than base font
        #width=600,
        #height=600*0.5,
        margin=dict(l=30, r=30, t=30, b=30),
        font=dict(
            family="Arial, sans-serif",
            size=14,  # Base font size
            color="black"
        ),
        xaxis=dict(
            range=x_range,  # Manual range
            showline=True,
            linewidth=2,
            linecolor='black',
            mirror=True,
            layer='above traces'
        ),
        yaxis=dict(
            range=y_range,  # Manual range
            showline=True,
            linewidth=2,
            linecolor='black',
            mirror=True,
            layer='above traces'
        )
    )

    # Create the figure and add the traces
    fig = go.Figure(data=traces, layout=layout)

    # Update axes with relative font sizes
    fig.update_xaxes(
        title_font=dict(size=20),  # Slightly larger than base font
        tickfont=dict(size=18)
    )
    fig.update_yaxes(
        title_font=dict(size=20),  # Slightly larger than base font
        tickfont=dict(size=18)
    )
    # Draw an explicit border around the plotting area so the filled
    # parameter-uncertainty bands cannot hide the top or right edge of the plot box.
    fig.add_shape(
        type='rect',
        xref='paper',
        yref='paper',
        x0=0,
        y0=0,
        x1=1,
        y1=1,
        line=dict(color='#767676', width=2),
        fillcolor='rgba(0, 0, 0, 0)',
        layer='above'
    )
    # Extract data as HTML table
    table_html = extract_plotly_data_for_table(fig)
    # Configure the plot for download options
    config = {
        'responsive': True,
        'displaylogo': False,
    }
    # Convert the figure to HTML
    plot_html = pio.to_html(fig, full_html=False, include_plotlyjs=False, config=config)
    return {
        'plot': plot_html,
        'table_html': table_html,
        'uncertainty_warnings': _merge_uncertainty_warnings(uncertainty_warnings),
    }

def create_plotly_a3(x, y1, y2, ptype='v'):
    if ptype == 'v':
        y = _safe_ratio(y2, y1)
        x_label = 'Time'
        y_label = 'In Vivo Value / In Vitro Value'
        plot_name = 'Value vs. time'
    elif ptype == 't':
        y = _safe_ratio(y2, y1)
        x_label = 'Value'
        y_label = 'In Vivo Time / In Vitro Time'
        plot_name = 'Time vs. value'
    else:
        raise ValueError("ptype must be 'v' or 't'")

    # Create the scatter plot
    trace = go.Scatter(
        x=x,
        y=y,
        mode='markers',
        name=plot_name,
        marker=dict(
            color='black',
            size=15,
            line=dict(
                color='white',
                width=2
            ),
            symbol='circle'
        )
    )

    # Create the layout
    layout = dict(
        template='plotly_white',
        autosize=True, 
        title=f"Direct mapping {plot_name}",
        xaxis_title=x_label,
        yaxis_title=y_label,
        legend=dict(font=dict(size=18)),  # Slightly smaller than base font
        margin=dict(l=30, r=30, t=30, b=30),
        font=dict(
            family="Arial, sans-serif",
            size=14,  # Base font size
            color="black"
        ),
        xaxis=dict(
            showline=True,
            linewidth=2,
            linecolor='#767676',
            mirror=True
        ),
        yaxis=dict(
            showline=True,
            linewidth=2,
            linecolor='#767676',
            mirror=True
        )
    )

    # Create the figure and add the traces
    fig = go.Figure(data=[trace], layout=layout)

    # Update axes with relative font sizes
    fig.update_xaxes(
        title_font=dict(size=20),  # Slightly larger than base font
        tickfont=dict(size=18)
    )
    fig.update_yaxes(
        title_font=dict(size=20),  # Slightly larger than base font
        tickfont=dict(size=18)
    )
    # Extract data as HTML table
    table_html = extract_plotly_data_for_table(fig)
    # Configure the plot for download options
    config = {
        'responsive': True,
        'displaylogo': False,
    }
    # Convert the figure to HTML
    plot_html = pio.to_html(fig, full_html=False, include_plotlyjs=False, config=config)
    return {'plot':plot_html, 'table_html': table_html}

def _prediction_records_from_plot_or_values(
    plot_result,
    t_pred,
    m_pred,
    output_kind,
    predictions,
    *,
    interval_applicable=True,
):
    records = plot_result.get('prediction_records') if plot_result is not None else None
    if records is not None:
        return records
    return _prediction_records_for_report(
        None,
        t_pred,
        m_pred,
        output_kind,
        predictions=predictions,
        interval_applicable=interval_applicable,
    )

def _prediction_records_for_report(fig, t_pred, m_pred, output_kind,
                                   predictions=None, interval_applicable=True):
    """Capture plotted point estimates/error bars without re-running uncertainty.

    Bounds are reconstructed from the actual plotted center and bar lengths,
    which need not be centered on a Monte Carlo band's sampled mean.
    """
    times = np.asarray(t_pred, dtype=float).reshape(-1)
    responses = np.asarray(m_pred, dtype=float).reshape(-1)
    prediction_trace = next((trace for trace in fig.data
                             if trace.name == 'In Vivo (Predicted)'), None) if fig is not None else None
    error = None
    if prediction_trace is not None:
        predictions = prediction_trace.x if output_kind == 'time' else prediction_trace.y
        error = prediction_trace.error_x if output_kind == 'time' else prediction_trace.error_y
    centers = np.asarray(predictions, dtype=float).reshape(-1) if predictions is not None else np.full(len(times), np.nan)
    plus = getattr(error, 'array', None) if error is not None else None
    minus = getattr(error, 'arrayminus', None) if error is not None else None
    plus = np.asarray(plus, dtype=float).reshape(-1) if plus is not None else None
    minus = np.asarray(minus, dtype=float).reshape(-1) if minus is not None else plus

    def value(values, index):
        return float(values[index]) if index < len(values) and np.isfinite(values[index]) else None

    records = []
    for index in range(len(times)):
        center = value(centers, index)
        row = {
            'in_vitro_time': value(times, index),
            'in_vitro_value': value(responses, index),
            f'predicted_in_vivo_{output_kind}': center,
            'lower_95': None, 'upper_95': None,
            'status': 'predicted' if center is not None else 'unavailable prediction',
            'interval_status': 'unavailable' if interval_applicable else 'not generated for this method',
        }
        if center is not None and plus is not None and minus is not None and index < min(len(plus), len(minus)):
            low, high = center - minus[index], center + plus[index]
            if np.isfinite([low, high]).all() and low <= center <= high:
                row.update(lower_95=float(low), upper_95=float(high), interval_status='available (displayed)')
        records.append(row)
    return records


def _parameter_prediction_records(trajectory, output_kind):
    """Copy calculated bounds and diagnostic metadata without resampling."""
    center = getattr(trajectory, 'in_vivo_' + output_kind)
    rows = _prediction_records_for_report(
        None, trajectory.in_vitro_time, trajectory.in_vitro_value,
        output_kind, predictions=center, interval_applicable=trajectory.source_approach != 'approach3',
    )
    lower = getattr(trajectory, output_kind + '_lower')
    upper = getattr(trajectory, output_kind + '_upper')
    metadata = trajectory.auxiliary

    def finite_value(values, index):
        if values is None or not np.isfinite(values[index]):
            return None
        return float(values[index])

    for index, row in enumerate(rows):
        row['lower_95'] = finite_value(lower, index)
        row['upper_95'] = finite_value(upper, index)
        if trajectory.status is not None:
            row['status'] = str(trajectory.status[index])
        if 'interval_status' in metadata:
            row['interval_status'] = str(metadata['interval_status'][index])
        for key in ('interval_kind', 'interval_confidence_level', 'interval_total_samples',
                    'interval_requested_samples', 'interval_random_seed',
                    'interval_policy', 'interval_min_valid_fraction'):
            if key in metadata:
                row[key] = metadata[key]
        if 'interval_conditional' in metadata:
            row['interval_conditional'] = bool(metadata['interval_conditional'][index])
        if 'interval_valid_samples' in metadata:
            row['interval_valid_samples'] = int(metadata['interval_valid_samples'][index])
        for key in ('extrapolation_status', 'extrapolation_reason', 'interval_extrapolation_status'):
            if key in metadata:
                row[key] = str(metadata[key][index])
        for key in ('extrapolated', 'interval_extrapolated'):
            if key in metadata:
                row[key] = bool(metadata[key][index])
        if 'calibration_ranges' in metadata:
            row['calibration_ranges'] = '; '.join(
                f'{name}: [{bounds[0]!r}, {bounds[1]!r}]' if bounds is not None
                else f'{name}: unavailable'
                for name, bounds in metadata['calibration_ranges'].items()
            )
        if 'inverse_failed_draw_reasons' in metadata:
            row['inverse_failed_draw_reasons'] = '; '.join(
                f'{reason}: {count}' for reason, count in
                sorted(metadata['inverse_failed_draw_reasons'][index].items())
            )
            row['inverse_extrapolated_samples'] = int(metadata['inverse_extrapolated_samples'][index])
        for key in ('inverse_minimum_time', 'inverse_max_expansions', 'inverse_allow_extrapolation'):
            if key in metadata:
                row[key] = metadata[key]
        if 'denominator_lower' in metadata:
            row['denominator_lower_95'] = finite_value(metadata['denominator_lower'], index)
            row['denominator_upper_95'] = finite_value(metadata['denominator_upper'], index)
        input_uncertainty = metadata.get('prediction_input_uncertainty')
        if input_uncertainty is not None:
            row['input_standard_uncertainty'] = input_uncertainty['standard_uncertainty'][index]
            row['input_uncertainty_kind'] = input_uncertainty['uncertainty_kind']
            row['input_response_kind'] = input_uncertainty['response_kind']
            counts = input_uncertainty.get('replicate_counts')
            row['input_replicate_count'] = counts[index] if counts is not None else None
            row['prediction_inputs_fixed'] = False
            row['future_observation_variability_included'] = False
            if output_kind == 'time':
                row['response_lower_95'] = finite_value(trajectory.value_lower, index)
                row['response_upper_95'] = finite_value(trajectory.value_upper, index)
                row['value_interval_kind'] = metadata.get('value_interval_kind')
                row['value_interval_status'] = str(metadata['value_interval_status'][index]) if (
                    'value_interval_status' in metadata) else 'not calculated'
        future = metadata.get('future_observation_uncertainty')
        if future is not None:
            row.update(
                future_observation_variability_included=True,
                future_observation_uncertainty_source=metadata['future_observation_uncertainty_source'],
                future_standard_uncertainty=future['standard_uncertainty'][index],
                future_uncertainty_kind=future['uncertainty_kind'],
                future_response_kind=future['response_kind'],
                future_replicate_count=(future['replicate_counts'][index]
                                        if future.get('replicate_counts') is not None else None),
                future_lookup_rule=metadata.get('future_observation_lookup_rule'),
                propagated_response_lower_95=finite_value(metadata.get('propagated_value_lower'), index),
                propagated_response_upper_95=finite_value(metadata.get('propagated_value_upper'), index),
                propagated_response_interval_kind=metadata.get('propagated_value_interval_kind'),
            )
            model = metadata.get('future_observation_model')
            if model is not None:
                row.update(future_cv=model['cv'], future_minimum_sd_original=model['minimum_sd'],
                           future_response_scale=model['response_scale'],
                           future_response_offset=model['response_offset'],
                           future_error_profile_fixed=False,
                           future_standard_uncertainty_reference='central_prediction')
            previous_status = metadata.get('propagated_value_interval_status')
            row['propagated_response_interval_status'] = (str(previous_status[index])
                                                         if previous_status is not None else 'not generated')
            for key, source in (
                ('future_calibration_index', 'future_observation_calibration_indices'),
                ('future_calibration_time', 'future_observation_calibration_times'),
                ('future_lookup_extrapolated', 'future_observation_lookup_extrapolated'),
            ):
                if source in metadata:
                    row[key] = metadata[source][index]
            for key in ('value_interval_kind', 'value_interval_method', 'value_interval_confidence_level',
                        'value_interval_total_samples', 'value_interval_requested_samples',
                        'value_interval_min_valid_fraction', 'value_interval_sampling_error'):
                if key in metadata:
                    row[key] = metadata[key]
            for key in ('value_interval_status', 'value_interval_valid_samples', 'value_interval_conditional'):
                if key in metadata:
                    value = metadata[key][index]
                    row[key] = value.item() if hasattr(value, 'item') else value
            if output_kind == 'time':
                row['response_lower_95'] = finite_value(trajectory.value_lower, index)
                row['response_upper_95'] = finite_value(trajectory.value_upper, index)
    return rows


def _value_ratio_prediction_records(trajectory):
    """Compatibility wrapper for the shared numerical prediction-table adapter."""
    return _parameter_prediction_records(trajectory, 'value')


def _add_parameter_prediction_trace(fig, t_pred, m_pred, centers, records, output_kind,
                                    include_bands=True):
    """Draw exact bounds on either axis, including non-centered intervals."""
    if not include_bands:
        for row in records:
            row.update(lower_95=None, upper_95=None, interval_status='not displayed (disabled)')
            if 'response_lower_95' in row:
                row.update(response_lower_95=None, response_upper_95=None,
                           value_interval_status='not displayed (disabled)')
    lower = np.asarray([row['lower_95'] for row in records], dtype=float)
    upper = np.asarray([row['upper_95'] for row in records], dtype=float)
    center = np.asarray(centers, dtype=float)
    bounded = np.isfinite(lower) & np.isfinite(upper) & np.isfinite(center)
    contains = bounded & (lower <= center) & (center <= upper)
    error = dict(
        type='data', symmetric=False,
        array=np.where(contains, upper - center, np.nan),
        arrayminus=np.where(contains, center - lower, np.nan),
        visible=bool(np.any(contains)), color=colors['prediction_output'], thickness=2, width=8,
    )
    is_time = output_kind == 'time'
    errors = {'error_x' if is_time else 'error_y': error}
    response_outside = []
    if is_time and any('response_lower_95' in row for row in records):
        response_lower = np.asarray([row.get('response_lower_95') for row in records], dtype=float)
        response_upper = np.asarray([row.get('response_upper_95') for row in records], dtype=float)
        response_center = np.asarray(m_pred, dtype=float)
        response_bounded = (np.isfinite(response_lower) & np.isfinite(response_upper)
                            & np.isfinite(response_center) & np.isfinite(center))
        response_contains = response_bounded & (response_lower <= response_center) & (response_center <= response_upper)
        errors['error_y'] = dict(
            type='data', symmetric=False,
            array=np.where(response_contains, response_upper - response_center, np.nan),
            arrayminus=np.where(response_contains, response_center - response_lower, np.nan),
            visible=bool(np.any(response_contains)), color=colors['prediction_output'], thickness=2, width=8,
        )
        response_outside = np.flatnonzero(response_bounded & ~response_contains)
    fig.add_trace(go.Scatter(
        x=center if is_time else t_pred, y=m_pred if is_time else center,
        mode='markers', name='In Vivo (Predicted)',
        meta={'prediction_records': records, 'prediction_output_kind': output_kind},
        text=['; '.join(str(row.get(key, '')) for key in
              ('status', 'interval_status', 'extrapolation_status', 'extrapolation_reason', 'interval_extrapolation_status')
              if row.get(key)) + (
                  '; Future ' + ('replicate mean' if row.get('future_response_kind') == 'mean' else 'measurement')
                  + ' response interval: ' + str(row.get('value_interval_status', 'unavailable'))
                  if row.get('future_observation_variability_included') else '') for row in records],
        hovertemplate='Time: %{x}<br>Response: %{y}<br>%{text}<extra>%{fullData.name}</extra>',
        marker=dict(color=colors['prediction_output'], size=15, line=dict(color='white', width=2)),
        **errors,
    ))
    outside = np.flatnonzero(bounded & ~contains)
    if len(outside):
        limits = [v for i in outside for v in (lower[i], upper[i], None)]
        fixed = m_pred if is_time else t_pred
        coordinates = [v for i in outside for v in (fixed[i], fixed[i], None)]
        fig.add_trace(go.Scatter(
            x=limits if is_time else coordinates, y=coordinates if is_time else limits,
            mode='lines', name=('95% inverse intervals (conditional where noted)' if any(
                records[i].get('interval_conditional') for i in outside)
                else '95% future-response prediction interval' if any(
                    row.get('interval_kind') == 'future_observation_prediction' for row in records)
                else '95% propagated-uncertainty interval' if any(
                row.get('interval_kind') == 'parameter_and_input_uncertainty' for row in records)
                else '95% parameter-uncertainty interval'),
            meta={'exclude_from_data_table': True},
            line=dict(color=colors['prediction_output'], width=2), connectgaps=False,
        ))
    if len(response_outside):
        limits = [v for i in response_outside for v in (response_lower[i], response_upper[i], None)]
        times = [v for i in response_outside for v in (center[i], center[i], None)]
        fig.add_trace(go.Scatter(
            x=times, y=limits, mode='lines', name=('95% future-response prediction interval' if any(
                row.get('value_interval_kind') == 'future_observation_prediction' for row in records)
                else '95% input-response uncertainty interval'),
            meta={'exclude_from_data_table': True},
            line=dict(color=colors['prediction_output'], width=2), connectgaps=False,
        ))


def _prediction_cautions(trajectory):
    """Keep cautions in page/report text rather than annotating the figure."""
    return trajectory.auxiliary.get('extrapolation_warnings', []) if trajectory is not None else []


def create_prediction_plot_a1(data, t_pred, m_pred, t_pred_vivo, model_info, include_bands=True, *, trajectory=None):
    """Create prediction plot for approach 1 - time scaling"""
    t1,m1,t2,m2,mm,tt,ti1,ti2,mi1,mi2 = data
    fig = go.Figure()

    # Fitting in vitro data
    fig.add_trace(go.Scatter(
        x=t1, y=m1,
        mode='markers',
        name='In Vitro Data (Fitting)',
        marker=dict(color=colors['in_vitro'], size=24, line=dict(color='white', width=2))
    ))

    # Fitting in vivo timeline
    fig.add_trace(go.Scatter(
        x=t2, y=m2,
        mode='markers',
        name='In Vivo Data (Fitting)',
        marker=dict(color=colors['in_vivo'], size=24, line=dict(color='white', width=2))
    ))

    # Original in vitro data
    fig.add_trace(go.Scatter(
        x=t_pred, y=m_pred,
        mode='markers',
        name='In Vitro (Input)',
        marker=dict(color=colors['prediction_input'], size=15, line=dict(color='white', width=2))
    ))

    if trajectory is not None:
        records = _parameter_prediction_records(trajectory, 'time')
    else:
        records = _prediction_records_for_report(None, t_pred, m_pred, 'time', predictions=t_pred_vivo)
        if include_bands:
            interval = curve_parameter_intervals(
                model_info['model_function'], t_pred, model_info['params'], model_info.get('pcov'),
            )
            for index, row in enumerate(records):
                row.update(
                    lower_95=float(interval['lower'][index]) if np.isfinite(interval['lower'][index]) else None,
                    upper_95=float(interval['upper'][index]) if np.isfinite(interval['upper'][index]) else None,
                    interval_status=str(interval['interval_status'][index]),
                )
    _add_parameter_prediction_trace(fig, t_pred, m_pred, t_pred_vivo, records, 'time', include_bands)

    fig.update_layout(
        template='plotly_white',
        autosize=True,
        title=f"In Vitro to In Vivo Time Prediction using {model_info['model_name']} Fit",
        xaxis_title='Time',
        yaxis_title='Value',
        legend=dict(font=dict(size=18)),
        margin=dict(l=30, r=30, t=30, b=30),
        font=dict(family="Arial, sans-serif", size=14, color="black"),
        xaxis=dict(showline=True, linewidth=2, linecolor='#767676', mirror=True),
        yaxis=dict(showline=True, linewidth=2, linecolor='#767676', mirror=True)
    )

    fig.update_xaxes(title_font=dict(size=20), tickfont=dict(size=18))
    fig.update_yaxes(title_font=dict(size=20), tickfont=dict(size=18))

    cautions = _prediction_cautions(trajectory)

    # Extract data as HTML table
    table_html = extract_plotly_data_for_table(fig)

    config = {'responsive': True, 'displaylogo': False}
    plot_html = pio.to_html(fig, full_html=False, include_plotlyjs=False, config=config)

    return {'plot': plot_html, 'table_html': table_html,
            'prediction_records': records, 'extrapolation_warnings': cautions}

def create_prediction_plot_a2(data, t_pred, m_pred, mt_pred_vivo, t_pred_plot, model1_pred_plot, model2_pred_plot, model_info, t_pred_vivo_err=None, include_bands=True, prediction_mode='value_ratio', *, value_prediction=None, time_prediction=None):
    """Render existing Approach 2 predictions without recalculating uncertainty."""
    t1,m1,t2,m2,mm,tt,ti1,ti2,mi1,mi2 = data
    if prediction_mode == 'value_ratio' and value_prediction is not None:
        t_pred = value_prediction.in_vitro_time
        m_pred = value_prediction.in_vitro_value
        mt_pred_vivo = value_prediction.in_vivo_value
    fig = go.Figure()

    # Fitting in vitro data
    fig.add_trace(go.Scatter(
        x=t1, y=m1,
        mode='markers',
        name='In Vitro Data (Fitting)',
        marker=dict(color=colors['in_vitro'], size=24, line=dict(color='white', width=2))
    ))

    # Fitting in vivo timeline
    fig.add_trace(go.Scatter(
        x=t2, y=m2,
        mode='markers',
        name='In Vivo Data (Fitting)',
        marker=dict(color=colors['in_vivo'], size=24, line=dict(color='white', width=2))
    ))

    # Original in vitro data
    fig.add_trace(go.Scatter(
        x=t_pred, y=m_pred,
        mode='markers',
        name='In Vitro (Input)',
        marker=dict(color=colors['prediction_input'], size=15, line=dict(color='white', width=2))
    ))

    if prediction_mode == 'value_ratio':
        title = f"In Vitro to In Vivo Value Prediction using value ratio rescaling with {model_info['model_name']}"
        trajectory, output_kind = value_prediction, 'value'
    else:
        method_label = ('observed-response inverse mapping' if prediction_mode == 'observed_response_inverse'
                        else 'time constant ratio rescaling')
        title = f"In Vitro to In Vivo Time Prediction using {method_label} with {model_info['model_name']}"
        trajectory, output_kind = time_prediction, 'time'
    records = (_parameter_prediction_records(trajectory, output_kind) if trajectory is not None else
               _prediction_records_for_report(None, t_pred, m_pred, output_kind, predictions=mt_pred_vivo))
    # Source compatibility for external callers supplying already-computed bar
    # lengths. The app uses trajectories and never reconstructs numeric bounds.
    if trajectory is None and output_kind == 'time' and t_pred_vivo_err is not None:
        if isinstance(t_pred_vivo_err, dict):
            minus, plus = t_pred_vivo_err['lower'], t_pred_vivo_err['upper']
        else:
            minus = plus = t_pred_vivo_err
        for index, row in enumerate(records):
            low = mt_pred_vivo[index] - np.asarray(minus)[index]
            high = mt_pred_vivo[index] + np.asarray(plus)[index]
            if np.isfinite([low, high]).all():
                row.update(lower_95=float(low), upper_95=float(high), interval_status='available')
    _add_parameter_prediction_trace(fig, t_pred, m_pred, mt_pred_vivo, records, output_kind, include_bands)

    # Extend the reference lines to cover actual inverse outputs/intervals,
    # not just the unrelated supplied in vitro prediction times. No new draws.
    if prediction_mode == 'observed_response_inverse' and trajectory is not None and 'params' in model_info:
        arrays = [np.asarray(t1), np.asarray(t2), trajectory.in_vivo_time]
        arrays.extend(value for value in (trajectory.time_lower, trajectory.time_upper) if value is not None)
        reference_times = np.concatenate(arrays)
        reference_times = reference_times[np.isfinite(reference_times)]
        if reference_times.size > 1 and np.ptp(reference_times) > 0:
            t_pred_plot = np.linspace(np.min(reference_times), np.max(reference_times), 200)
            def reference_curve(model_function, parameters):
                try:
                    with np.errstate(all='ignore'):
                        values = np.asarray(model_function(t_pred_plot, **parameters), dtype=float)
                    return np.where(np.isfinite(values), values, np.nan)
                except (ValueError, TypeError, OverflowError, FloatingPointError):
                    return np.full(t_pred_plot.shape, np.nan)
            model1_pred_plot, model2_pred_plot = [
                reference_curve(model_info.get(f'model_function{index}', model_info.get('model_function')), parameters)
                for index, parameters in enumerate(model_info['params'], start=1)
            ]

    # Model predictions for reference
    model_name1 = model_info.get('model_name1', model_info['model_name'])
    model_name2 = model_info.get('model_name2', model_info['model_name'])
    mixed_models = model_info.get('is_mixed', model_name1 != model_name2)
    fig.add_trace(go.Scatter(
        x=t_pred_plot, y=model1_pred_plot,
        mode='lines',
        name=(f"In Vitro ({model_name1} Fitted Model)" if mixed_models
              else 'In Vitro (Fitted Model)'),
        line=dict(color=colors['in_vitro'], dash='dash', width=2)
    ))

    fig.add_trace(go.Scatter(
        x=t_pred_plot, y=model2_pred_plot,
        mode='lines',
        name=(f"In Vivo ({model_name2} Fitted Model)" if mixed_models
              else 'In Vivo (Fitted Model)'),
        line=dict(color=colors['in_vivo'], dash='dash', width=2)
    ))

    fig.update_layout(
        template='plotly_white',
        autosize=True,
        title=title,
        xaxis_title='Time',
        yaxis_title='Value',
        legend=dict(font=dict(size=18)),
        margin=dict(l=30, r=30, t=30, b=30),
        font=dict(family="Arial, sans-serif", size=14, color="black"),
        xaxis=dict(showline=True, linewidth=2, linecolor='#767676', mirror=True),
        yaxis=dict(showline=True, linewidth=2, linecolor='#767676', mirror=True)
    )

    fig.update_xaxes(title_font=dict(size=20), tickfont=dict(size=18))
    fig.update_yaxes(title_font=dict(size=20), tickfont=dict(size=18))

    cautions = _prediction_cautions(trajectory)

    # Extract data as HTML table
    table_html = extract_plotly_data_for_table(fig)

    config = {'responsive': True, 'displaylogo': False}
    plot_html = pio.to_html(fig, full_html=False, include_plotlyjs=False, config=config)

    return {'plot': plot_html, 'table_html': table_html,
            'prediction_records': records, 'extrapolation_warnings': cautions}

def create_prediction_plot_a3(data, t_pred, m_pred, var_pred_scaled, ptype='v', *, trajectory=None):
    """Create prediction plot for approach 3 - direct mapping"""
    t1,m1,t2,m2,mm,tt,ti1,ti2,mi1,mi2 = data
    if ptype == 'v':
        plot_string = 'predicted value scaled by value ratio'
        fig = go.Figure()

        # Fitting in vitro data
        fig.add_trace(go.Scatter(
            x=t1, y=m1,
            mode='markers',
            name='In Vitro Data (Fitting)',
            marker=dict(color=colors['in_vitro'], size=24, line=dict(color='white', width=2))
        ))

        # Fitting in vivo timeline
        fig.add_trace(go.Scatter(
            x=t2, y=m2,
            mode='markers',
            name='In Vivo Data (Fitting)',
            marker=dict(color=colors['in_vivo'], size=24, line=dict(color='white', width=2))
        ))

        # Prediction data
        fig.add_trace(go.Scatter(
            x=t_pred, y=m_pred,
            mode='markers',
            name='In Vitro (Input)',
            marker=dict(color=colors['prediction_input'], size=15, line=dict(color='white', width=2))
        ))

        fig.add_trace(go.Scatter(
            x=t_pred, y=var_pred_scaled,
            mode='markers',
            name='In Vivo (Predicted)',
            marker=dict(color=colors['prediction_output'], size=15, line=dict(color='white', width=2))
        ))

        # Connection lines to show time scaling
        for i in range(len(t_pred)):
            fig.add_trace(go.Scatter(
                x=[t_pred[i], t_pred[i]],
                y=[m_pred[i], var_pred_scaled[i]],
                mode='lines',
                line=dict(color='gray', width=2, dash='dot'),
                showlegend=False,
                hoverinfo='skip'
            ))

        fig.update_layout(
            template='plotly_white',
            autosize=True,
            title=f"In Vitro Prediction Data ({plot_string})",
            xaxis_title='Time',
            yaxis_title='Value',
            legend=dict(font=dict(size=18)),
            margin=dict(l=30, r=30, t=30, b=30),
            font=dict(family="Arial, sans-serif", size=14, color="black"),
            xaxis=dict(showline=True, linewidth=2, linecolor='#767676', mirror=True),
            yaxis=dict(showline=True, linewidth=2, linecolor='#767676', mirror=True)
        )
    elif ptype == 't':
        plot_string = 'predicted time scaled by time ratio'
        fig = go.Figure()

        # Fitting in vitro data
        fig.add_trace(go.Scatter(
            x=t1, y=m1,
            mode='markers',
            name='In Vitro Data (Fitting)',
            marker=dict(color=colors['in_vitro'], size=24, line=dict(color='white', width=2))
        ))

        # Fitting in vivo timeline
        fig.add_trace(go.Scatter(
            x=t2, y=m2,
            mode='markers',
            name='In Vivo Data (Fitting)',
            marker=dict(color=colors['in_vivo'], size=24, line=dict(color='white', width=2))
        ))

        # Prediction data
        fig.add_trace(go.Scatter(
            x=t_pred, y=m_pred, 
            mode='markers',
            name='In Vitro (Input)',
            marker=dict(color=colors['prediction_input'], size=15, line=dict(color='white', width=2))
        ))

        fig.add_trace(go.Scatter(
            x=var_pred_scaled, y=m_pred, 
            mode='markers',
            name='In Vivo (Predicted)',
            marker=dict(color=colors['prediction_output'], size=15, line=dict(color='white', width=2))
        ))

        # Connection lines to show time scaling
        for i in range(len(t_pred)):
            fig.add_trace(go.Scatter(
                x=[t_pred[i], var_pred_scaled[i]],
                y=[m_pred[i], m_pred[i]],
                mode='lines',
                line=dict(color='gray', width=2, dash='dot'),
                showlegend=False,
                hoverinfo='skip'
            ))

        fig.update_layout(
            template='plotly_white',
            autosize=True,
            title=f"In Vitro Prediction Data ({plot_string})",
            yaxis_title='Value',
            xaxis_title='Time',
            legend=dict(font=dict(size=18)),
            margin=dict(l=30, r=30, t=30, b=30),
            font=dict(family="Arial, sans-serif", size=14, color="black"),
            xaxis=dict(showline=True, linewidth=2, linecolor='#767676', mirror=True),
            yaxis=dict(showline=True, linewidth=2, linecolor='#767676', mirror=True)
        )

    fig.update_xaxes(title_font=dict(size=20), tickfont=dict(size=18))
    fig.update_yaxes(title_font=dict(size=20), tickfont=dict(size=18))

    records = (_parameter_prediction_records(trajectory, 'value' if ptype == 'v' else 'time')
               if trajectory is not None else _prediction_records_for_report(
                   None, t_pred, m_pred, 'value' if ptype == 'v' else 'time',
                   predictions=var_pred_scaled, interval_applicable=False))
    for trace in fig.data:
        if trace.name == 'In Vivo (Predicted)':
            trace.meta = {'prediction_records': records, 'prediction_output_kind': 'value' if ptype == 'v' else 'time'}
            trace.text = ['; '.join(filter(None, (row.get('status'), row.get('extrapolation_status'), row.get('extrapolation_reason')))) for row in records]
            trace.hovertemplate = 'Time: %{x}<br>Response: %{y}<br>%{text}<extra>%{fullData.name}</extra>'
    cautions = _prediction_cautions(trajectory)
    # Extract data as HTML table
    table_html = extract_plotly_data_for_table(fig)

    config = {'responsive': True, 'displaylogo': False}
    plot_html = pio.to_html(fig, full_html=False, include_plotlyjs=False, config=config)

    return {'plot': plot_html, 'table_html': table_html,
            'prediction_records': records, 'extrapolation_warnings': cautions}

