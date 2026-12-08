"""Run-specific report content shared by the browser preview and Word export.

This layer reads completed results. It does not fit, cross-validate, rank, or
sample uncertainty distributions. Tables are plain rows rather than browser DOM
snapshots, so pagination cannot change the numerical record.
"""

from html import unescape
from html.parser import HTMLParser
import math

import numpy as np

from metrics import metrics
from utilities.descriptions import CV_SCHEME_LABELS, PREPROCESSING_DESCRIPTIONS
from utilities.model_display import describe_model_selection
from utilities.prediction_validity import (
    describe_tau_prediction_skip_reason, tau_estimate_is_available,
    tau_uncertainty_is_available,
)


REPORT_DETAIL_FIELDS = (
    ('analysis_title', 'Analysis title'),
    ('analysis_purpose', 'Analysis purpose and intended use'),
    ('material_device', 'Material or device'),
    ('endpoint', 'Measured response'),
    ('time_units', 'Time units'),
    ('response_units', 'Response units'),
    ('source_study_ids', 'Study and source identifiers'),
    ('selection_rationale', 'Model selection rationale'),
)

_CV_EXCLUDED = {'adjusted_r_squared', 'aic', 'aicc', 'bic', 'nrmse', 'mnrmse'}
_METHODS = {
    'direct_time_correlation': (
        'In vivo time is calculated from in vitro time using the fitted time relationship. '
        'The prediction response is carried into the plot but is not used to calculate the mapped time.',
        't_vivo,pred = f(t_vitro,pred)',
        'Horizontal intervals propagate fitted time-mapping parameters at fixed input times using the common parameter-only percentile calculation. The fitted relationship can be evaluated beyond its calibration range.'),
    'value_ratio': (
        'Both fitted calibration curves are evaluated at each prediction time. Their in vivo/in vitro response ratio scales the supplied prediction response.',
        'y_vivo,pred = y_vitro,pred × f_vivo(t) / f_vitro(t)',
        'Vertical intervals show approximate 95% parameter uncertainty conditional on fixed prediction times and responses. '
        'Independent multivariate normal draws from the two fitted parameter covariance matrices preserve covariance within each fit. '
        'The input response multiplies each sampled ratio; bounds are pointwise 2.5th and 97.5th percentiles, while the point estimate uses the fitted parameters. '
        'No additional observation noise, residual scatter, model-selection uncertainty, or model inadequacy is included; these are not prediction intervals for future measurements. '
        'A bounded interval is withheld when any requested draw is unusable at that time, sampling fails, or the sampled denominator interval includes zero. '
        'The zero-crossing check is a conservative display safeguard, not a formal ratio-confidence method. '
        'The ratio can become unstable near a zero fitted in vitro response. Prediction times may extend beyond either observed calibration time range.'),
    'tau_ratio': (
        'The prediction time is scaled by the ratio of the fitted in vivo and in vitro time constants. The prediction response is not used to calculate that time.',
        't_vivo,pred = t_vitro,pred × tau_vivo / tau_vitro',
        'Horizontal parameter-uncertainty intervals propagate independent draws of both fitted parameter vectors through checked tau integration and time scaling. Failed integrations make the interval unavailable; the central point uses fitted-parameter taus. '
        'A time constant summarizes the whole fitted curve; this scaling may miss differences in curve shape. Input and output times are not restricted to observed ranges.'),
    'observed_response_inverse': (
        'Each preprocessed observed prediction response is mapped to the time at which the fitted in vivo calibration curve reaches that response. '
        'The supplied prediction time and fitted in vitro curve are not used to calculate the mapped time.',
        't_vivo,pred = inverse(f_vivo)(y_vitro,pred)',
        'Horizontal parameter-uncertainty intervals invert sampled in vivo curves at the fixed supplied response. No response perturbations or residual noise are added. '
        'The same numerical search is used for central predictions and sampled curves. It starts within calibration and can extend while the fitted response continues in the same direction. '
        'Extrapolated results are flagged. Responses without a unique mapped time, numerically flat responses, '
        'nonmonotonic continuations, nonfinite model domains, and unresolved roots remain unavailable. '
        'The search uses the configured number of doubling extensions of the calibration span; failure to find a root is not proof that no root exists. '
        'Unscaled time is searched no earlier than zero (or the observed minimum if negative); log10 time has no zero-coordinate floor. '
        'Monotonicity/uniqueness are numerical checks on the examined branch, not global proofs for arbitrary functions.'),
    'value_scaling': (
        'The calibration data supply an in vivo/in vitro response ratio at each supported prediction time. The interpolated ratio scales the supplied prediction response.',
        'y_vivo,pred = y_vitro,pred × response_ratio(t_vitro,pred)',
        'No uncertainty interval is calculated for this interpolation-based mapping. Missing error bars do not mean the prediction is exact. '
        'Inputs outside the calibration lookup range are unavailable; the resulting scaled in vivo response is not itself restricted to the observed in vivo response range.'),
    'time_scaling': (
        'The calibration data supply an in vivo/in vitro time ratio at each supported prediction response. The interpolated ratio scales the supplied prediction time.',
        't_vivo,pred = t_vitro,pred × time_ratio(y_vitro,pred)',
        'No uncertainty interval is calculated for this interpolation-based mapping. Missing error bars do not mean the prediction is exact. '
        'Inputs outside the calibration lookup range are unavailable; the resulting scaled in vivo time is not itself restricted to the observed in vivo time range.'),
}


def _fmt(value):
    if value is None:
        return 'N/A'
    if isinstance(value, (str, bool)):
        return str(value)
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return str(value)
    return f'{number:.6g}' if math.isfinite(number) else 'N/A'


def _precise_fmt(value):
    if isinstance(value, (float, np.floating)):
        return repr(float(value)) if math.isfinite(float(value)) else 'N/A'
    if isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
        return str(int(value))
    return _fmt(value)


def _vector(values):
    try:
        return np.asarray([] if values is None else values, dtype=float).reshape(-1)
    except (TypeError, ValueError):
        # An uploaded prediction file can be readable but contain invalid cells.
        # Preserve those original cells in the appendix while summarizing only
        # numerical values in coverage calculations.
        result = []
        for value in np.asarray(values, dtype=object).reshape(-1):
            try:
                result.append(float(value))
            except (TypeError, ValueError, OverflowError):
                result.append(np.nan)
        return np.asarray(result, dtype=float)


def _at(value, index):
    if isinstance(value, (tuple, list)):
        return value[index] if index < len(value) else None
    return value if index == 0 else None


def _finite_pairs(time, response):
    x, y = _vector(time), _vector(response)
    n = min(len(x), len(y))
    finite = np.isfinite(x[:n]) & np.isfinite(y[:n])
    return x[:n][finite], y[:n][finite]


def _range(values):
    values = _vector(values)
    values = values[np.isfinite(values)]
    return f'{_fmt(np.min(values))} to {_fmt(np.max(values))}' if len(values) else 'N/A'


def _table(title, headers, rows, description=None, *, precise_columns=()):
    return {'type': 'table', 'title': title,
            'description': description or title + '. All rows are included.',
            'header_rows': 1, 'rows': [[str(x) for x in headers]] +
            [[_precise_fmt(x) if index in precise_columns else _fmt(x) for index, x in enumerate(row)] for row in rows]}


def _paragraph(text, **metadata):
    return dict(type='paragraph', text=str(text), **metadata)


def _heading(text, level=1):
    return {'type': 'heading', 'text': text, 'level': level}


def _image(source_id, title, description):
    return {'type': 'image', 'source_id': source_id, 'title': title, 'description': description}


class _ReadableHTML(HTMLParser):
    def __init__(self):
        super().__init__()
        self.fragments = []

    def handle_starttag(self, tag, attrs):
        if tag in ('p', 'div', 'li', 'br'):
            self.fragments.append('\n')
        elif tag == 'span':
            self.fragments.append(' ')

    def handle_endtag(self, tag):
        if tag in ('p', 'div', 'li'):
            self.fragments.append('\n')

    def handle_data(self, data):
        self.fragments.append(data)


def _html_paragraphs(value):
    parser = _ReadableHTML()
    parser.feed(str(value or ''))
    return [' '.join(unescape(line).split()) for line in ''.join(parser.fragments).splitlines() if line.strip()]


def _preprocessing_label(category, options):
    return '; '.join(PREPROCESSING_DESCRIPTIONS.get(category, {}).get(key, {}).get('display_name', key)
                     for key in (options or [])) or 'None'


def _source_rows(label, source):
    if not source:
        return [[label, 'Not supplied']]
    filename = source.get('filename') or 'Not provided'
    worksheet = source.get('worksheet')
    rows = [[label + ' file', filename],
            [label + ' worksheet', worksheet if worksheet is not None else ('Not applicable (CSV)' if str(filename).lower().endswith('.csv') else 'Not provided')]]
    roles = (('In vitro time', 'In vitro response', 'In vivo time', 'In vivo response')
             if label == 'Calibration' else ('In vitro prediction time', 'In vitro prediction response'))
    columns = source.get('columns') or []
    column_roles = source.get('column_roles') or {}
    rows.extend([label + f' column {index + 1}', str(column) + ' — ' + column_roles.get(str(column), column_roles.get(str(column).strip(), roles[index] if index < len(roles) else 'Not used'))]
                for index, column in enumerate(columns))
    if not columns:
        rows.append([label + ' columns', 'Not recorded'])
    if source.get('sha256'):
        rows.append([label + ' file SHA256', source['sha256']])
    return rows


def _observation_rows(raw, uncertainty=None):
    x = np.asarray([] if raw.get('time') is None else raw['time'], dtype=object).reshape(-1)
    y = np.asarray([] if raw.get('response') is None else raw['response'], dtype=object).reshape(-1)
    rows = [[i + 1, x[i] if i < len(x) else None, y[i] if i < len(y) else None]
            for i in range(max(len(x), len(y)))]
    if uncertainty:
        for index, row in enumerate(rows):
            row.append(_uncertainty_at(uncertainty.get('entered_uncertainty', uncertainty.get('standard_uncertainty')), index))
            if uncertainty.get('replicate_counts') is not None:
                row.append(_uncertainty_at(uncertainty['replicate_counts'], index))
    return rows


def _uncertainty_at(values, index):
    if values is None:
        return None
    values = np.asarray(values, dtype=object)
    if values.ndim == 0:
        return values.item()
    return values[index] if index < len(values) else None


def _uncertainty_records(context):
    return {key: record for key, record in (context.get('observation_uncertainty') or {}).items()
            if record and record.get('mode') in ('constant', 'column')}


def _uncertainty_label(record):
    return str(record.get('uncertainty_kind') or ('sem' if record.get('response_kind') == 'mean' else 'sd')).upper()


def _entered_uncertainty_label(record):
    kind = record.get('entered_uncertainty_kind')
    return 'CV (fraction)' if kind == 'cv' else str(kind).upper() if kind else _uncertainty_label(record)


def _count_label(record):
    return 'Independent count (used for SEM)' if record.get('input_interpretation') in ('mean_sd', 'mean_cv') else 'Replicate count (metadata)'


def build_uncertainty_sections(context):
    """Use the same interpretation and row-aligned error tables in page/export/report."""
    records = _uncertainty_records(context)
    future = context.get('future_observation_input') or {}
    future_active = future.get('mode', 'none') != 'none'
    if not records and not future_active:
        return []
    labels = {'in_vitro': 'In vitro calibration', 'in_vivo': 'In vivo calibration',
              'prediction': 'In vitro prediction input'}
    sections = [_heading('Experimental uncertainty', 2)]
    settings = []
    for key, label in labels.items():
        record = records.get(key)
        raw = ((context.get('raw_prediction_data') or {}) if key == 'prediction' else
               (context.get('raw_fitting_data') or {}).get(key, {}))
        if not record:
            if raw:
                settings.append([label, 'Not supplied', 'Fixed prediction responses' if key == 'prediction'
                                 else 'Existing residual-based covariance', 'Not supplied'])
            continue
        kind = _uncertainty_label(record)
        source = ('Constant ' + _precise_fmt(record.get('constant', record.get('standard_uncertainty')))
                  if record['mode'] == 'constant' else 'Column ' + str(record.get('column') or 'Not recorded'))
        interpretation = kind + (' of the reported mean' if record.get('response_kind') == 'mean'
                                 else ' of individual measurements')
        if record.get('converted_before_preprocessing'):
            entered = _entered_uncertainty_label(record)
            interpretation = ('SD = CV × |original response|' if entered.startswith('CV') else 'Supplied replicate SD')
            if record.get('response_kind') == 'mean':
                interpretation += '; SEM = SD/√n'
            interpretation += '; converted once before preprocessing'
        count_source = ('Constant ' + str(record['replicate_value']) if record.get('replicate_source') == 'constant'
                        else record.get('replicate_column') or 'Not supplied')
        settings.append([label, source, interpretation, count_source])
    sections.append(_table('Supplied uncertainty interpretation',
                           ['Dataset', 'Uncertainty input', 'Interpretation', 'Independent count'], settings))
    confirmation = ('Confirmed by the user.' if context.get('uncertainty_independence_confirmed')
                    else 'User confirmation was not recorded.')
    sections.append(_paragraph('Measurement errors at the entered rows are assumed independent within and across times; '
                               'prediction measurements are assumed independent of calibration measurements. ' + confirmation))
    if future_active:
        source = {'constant': 'User-specified constant', 'cv': 'Response-dependent replicate CV', 'prediction': 'Prediction-input uncertainty',
                  'calibration': 'Nearest-time in vivo calibration uncertainty'}.get(future['mode'], future['mode'])
        settings = [['Source', source]]
        if future['mode'] == 'constant':
            kind = 'SEM for a future mean' if future.get('response_kind') == 'mean' else 'SD for one future individual measurement'
            settings.extend([['Interpretation', kind],
                             ['Entered uncertainty (original in vivo response units)', future.get('entered_standard_uncertainty')],
                             ['Analyzed uncertainty', future.get('analyzed_standard_uncertainty')]])
        if future['mode'] == 'cv':
            settings.extend([['Replicate CV (fraction)', future['cv']],
                             ['Minimum individual SD (original in vivo units)', future['minimum_sd']],
                             ['Future response type', future['response_kind']],
                             ['Independent count used for future SEM', future.get('replicate_count')],
                             ['Original response = scale × analyzed + offset',
                              f"{future['response_scale']} × analyzed + {future['response_offset']}"]])
        sections.append(_table('Future measurement variability', ['Setting', 'Value'], settings,
                               precise_columns=(1,)))
        sections.append(_paragraph('Future in vivo measurement errors are assumed independent of the calibration and prediction-input errors. '
                                   'They are added to propagated response uncertainty for combined prediction intervals. '
                                   'Fitted-curve and parameter intervals retain their existing meaning.'))
    sections.append(_paragraph('Individual measurements use absolute SD and reported means use SEM after any input conversion. Counts are required to convert replicate SD/CV to SEM; otherwise they are optional metadata. '
                               'SEM is not divided by counts again. Supplied errors use the entered response scale and are transformed '
                               'with the responses. Time coordinates and normalization constants are held fixed; uncertainty in those constants is excluded.'))
    sections.append(_paragraph('Observed-data error bars, where displayed, show one supplied SD or SEM. They are separate from the '
                               'approximate 95% fitted-curve bands and propagated uncertainty bounds for predictions.'))
    if any(key in records for key in ('in_vitro', 'in_vivo')):
        sections.append(_paragraph('Approach 2 uses each calibration source\'s supplied errors for absolute-variance weighted fitting, '
                                   'cross-validation training fits and fitted covariance. A source without entered errors retains residual-scaled covariance. '
                                   'Coefficient intervals for supplied-error fits use a normal multiplier conditional on those errors. '
                                   'AIC/BIC use the supplied-error normal likelihood where applicable; AICc retains the existing conventional correction.'))
    if 'prediction' in records:
        sections.append(_paragraph('Approach 2 propagates input-response uncertainty using independent normal errors at the entered rows. '
                                   'Response-ratio intervals combine input and calibration uncertainty; inverse mapping retains the dependence '
                                   'between sampled response and mapped time. Time-constant scaling carries input uncertainty on the response axis '
                                   'without changing its calibration-based time intervals. Axis bounds are marginal intervals, not a joint 95% '
                                   'region or simultaneous band.' + ('' if future_active else ' Future in vivo measurement variability is not included.')))
    for key, label in labels.items():
        record = records.get(key)
        if not record:
            continue
        raw = ((context.get('raw_prediction_data') or {}) if key == 'prediction' else
               (context.get('raw_fitting_data') or {}).get(key, {}))
        retained = record.get('retained_rows') or []
        raw_values = np.asarray(record.get('standard_uncertainty'), dtype=object)
        count = max(len(_vector(raw.get('time'))), len(_vector(raw.get('response'))),
                    int(record.get('source_row_count') or 0), len(raw_values) if raw_values.ndim else 0,
                    max(retained, default=-1) + 1)
        retained_lookup = {source_row: analyzed_row for analyzed_row, source_row in enumerate(retained)}
        analyzed = record.get('analyzed') or {}
        kind = _uncertainty_label(record)
        converted = record.get('converted_before_preprocessing', False)
        headers = ['Source row', 'Entered ' + _entered_uncertainty_label(record), 'Analyzed ' + kind, 'Retained observation']
        has_counts = record.get('replicate_counts') is not None
        if has_counts:
            headers.insert(3, _count_label(record))
        rows = []
        for source_row in range(count):
            analyzed_row = retained_lookup.get(source_row)
            row = [source_row + 1, _uncertainty_at(record.get('entered_uncertainty', record.get('standard_uncertainty')), source_row),
                   _uncertainty_at(analyzed.get('standard_uncertainty'), analyzed_row) if analyzed_row is not None else None]
            if has_counts:
                row.append(_uncertainty_at(record.get('replicate_counts'), source_row))
            row.append('Yes' if analyzed_row is not None else 'No')
            if converted:
                row.insert(2, _uncertainty_at(record.get('standard_uncertainty'), source_row))
            rows.append(row)
        if converted:
            headers.insert(2, 'Resolved ' + kind + ' (original units)')
        sections.append(_table(label + ' uncertainty values', headers, rows,
                               'Entered and analyzed uncertainty values aligned by original source row. Removed rows have no analyzed uncertainty.'
                               + (' Analyzed error units: ' + str(analyzed['response_units']) + '.' if analyzed.get('response_units') else ''),
                               precise_columns=range(1, len(headers))))
    return sections


def _method_uncertainty_text(method, prediction_uncertainty, future_observation=False):
    text = _METHODS[method][2]
    if future_observation:
        time_text = ('Horizontal intervals continue to show calibration uncertainty in mapped time; input-response errors and future measurement noise affect only response bounds. '
                     if method == 'tau_ratio' else
                     'Horizontal intervals propagate in vivo calibration uncertainty and any supplied input-response uncertainty; future measurement noise changes only response bounds. '
                     if method == 'observed_response_inverse' else '')
        return (time_text + 'Vertical bounds combine propagated response uncertainty with independent future in vivo measurement variability. '
                'Centers use the nominal inputs and fitted parameters. The entered error model defines whether a future individual measurement or a future mean is predicted. '
                'Axis bounds are marginal, not a joint 95% region or a simultaneous band; model inadequacy and uncertainty about model choice are excluded.')
    if not prediction_uncertainty:
        return text
    if method == 'value_ratio':
        return ('Vertical intervals combine supplied input-response uncertainty and fitted calibration-parameter uncertainty. '
                'Each sampled input response multiplies its sampled in vivo/in vitro fitted-curve ratio once. '
                'The nominal-input, fitted-parameter result remains the center. Bounds are pointwise Monte Carlo percentiles; '
                'any unusable requested draw or a denominator interval including zero makes that interval unavailable. '
                'No future in vivo measurement variability, residual noise, model-selection uncertainty or model inadequacy is added.')
    if method == 'tau_ratio':
        return text + (' Response-axis bounds separately show the supplied input SD/SEM as normal marginal intervals. '
                       'Input-response errors do not widen the calibration-based time intervals. Future in vivo measurement variability is excluded.')
    if method == 'observed_response_inverse':
        return text.replace(
            'Horizontal parameter-uncertainty intervals invert sampled in vivo curves at the fixed supplied response. No response perturbations or residual noise are added.',
            'Horizontal intervals jointly propagate supplied input-response errors and fitted in vivo parameters. The same sampled response determines its mapped time and response value. '
            'Response-axis bounds show the input-only normal marginal interval; no future in vivo measurement variability or residual noise is added.',
        )
    return text


def _future_prediction_sections(method, records):
    """Present calculated future-response bounds without re-running propagation."""
    rows = [row for row in records if row.get('future_observation_variability_included')]
    if not rows:
        return []
    target = 'a future replicate mean' if rows[0].get('future_response_kind') == 'mean' else 'one future individual measurement'
    sections = [_paragraph('Response bounds are approximate pointwise 95% prediction intervals for ' + target
                           + ', conditional on the fitted relationship and specified variability assumptions. '
                           'For time-scaling and inverse methods, the future response accompanies the mapped prediction; '
                           'the curve is not reevaluated at a fixed nominal time.')]
    cv = any('future_cv' in row for row in rows)
    error_header = 'SD/SEM at central prediction (analyzed scale)' if cv else 'Future uncertainty (analyzed scale)'
    headers = ['Row', 'Source', error_header, 'SD or SEM', 'Future response type']
    counts = any(row.get('future_replicate_count') is not None for row in rows)
    if counts:
        headers.append('Independent count (used for future SEM)' if cv else 'Source replicate count (metadata)')
    if cv:
        headers.extend(['CV (fraction)', 'Minimum individual SD (original units)'])
    calibration = any(row.get('future_observation_uncertainty_source') == 'calibration' for row in rows)
    if calibration:
        headers.extend(['Matched calibration time', 'Endpoint error reused'])
    assumptions, intervals, propagated = [], [], []
    for index, row in enumerate(records):
        if not row.get('future_observation_variability_included'):
            continue
        source = row.get('future_observation_uncertainty_source')
        values = [index + 1, {'supplied': 'User-specified', 'prediction': 'Prediction input',
                             'calibration': 'In vivo calibration', 'response_dependent_cv': 'Response-dependent CV'}.get(source, source), row.get('future_standard_uncertainty'),
                  str(row.get('future_uncertainty_kind', '')).upper(), row.get('future_response_kind')]
        if counts:
            values.append(row.get('future_replicate_count'))
        if cv:
            values.extend([row.get('future_cv'), row.get('future_minimum_sd_original')])
        if calibration:
            values.extend([row.get('future_calibration_time'), bool(row.get('future_lookup_extrapolated'))])
        assumptions.append(values)
        intervals.append([index + 1,
                          row.get('lower_95') if method == 'value_ratio' else row.get('response_lower_95'),
                          row.get('upper_95') if method == 'value_ratio' else row.get('response_upper_95'),
                          row.get('value_interval_status', row.get('interval_status')),
                          row.get('value_interval_valid_samples', row.get('interval_valid_samples')),
                          row.get('value_interval_requested_samples', row.get('interval_requested_samples'))])
        interpretation = row.get('propagated_response_interval_kind')
        propagated.append([index + 1, row.get('propagated_response_lower_95'), row.get('propagated_response_upper_95'),
                           str(interpretation).replace('_', ' ') if interpretation is not None else None,
                           row.get('propagated_response_interval_status')])
    precise_columns = (2,)
    if cv:
        precise_columns += (5 + int(counts), 6 + int(counts))
    elif calibration:
        precise_columns += (len(headers) - 2,)
    sections.append(_table('Future measurement assumptions', headers, assumptions,
                           precise_columns=precise_columns))
    sections.append(_table('Future response prediction intervals',
                           ['Row', 'Response lower 95%', 'Response upper 95%', 'Status', 'Usable draws', 'Requested draws'],
                           intervals, precise_columns=(1, 2)))
    sections.append(_table('Propagated response bounds before future variability',
                           ['Row', 'Response lower 95%', 'Response upper 95%', 'Interpretation', 'Status'], propagated,
                           'Calculated response bounds before adding independent future measurement error. Fixed responses may have no separately calculated bounds.',
                           precise_columns=(1, 2)))
    if cv:
        sections.append(_paragraph('Future replicate SD is max(CV × |predicted response|, minimum SD), evaluated for each propagated response draw in original in vivo units and transported to analyzed units with fixed normalization references. '
                                   'For a future mean it is divided by √n once, using the specified future independent count. The floor is not added in quadrature. '
                                   'The displayed SD/SEM is evaluated at the central prediction only; propagation uses a different error for each draw. CV and floor estimation uncertainty is excluded. '
                                   'Independent normal future errors are not clipped at zero and do not imply a lognormal model.'))
    if calibration:
        sections.append(_paragraph('The nearest calibration in vivo error is selected on the analyzed time scale at each nominal predicted time and held fixed during propagation. '
                                   'Equal-distance ties use the earlier time. Outside calibration, the nearest endpoint error is reused as an explicit assumption.'))
    if any(row.get('value_interval_conditional') for row in rows):
        sections.append(_paragraph('Conditional future-response intervals describe successful inverse mappings only; they do not describe unresolved outcomes. '
                                   'They use the same mapping-success rule as the inverse time intervals.'))
    return sections


def _stats_rows(stats, selected_metrics, finite_scores=None, fit_cv_ratios=None, cv_comparison=None):
    if stats is None:
        return []
    stats = stats.iloc[0] if hasattr(stats, 'iloc') else stats
    rows = []
    for key in selected_metrics:
        full = stats.get(key)
        cv = 'Not applicable' if key in _CV_EXCLUDED else stats.get('CV ' + key)
        count = 'Not applicable' if key in _CV_EXCLUDED else (finite_scores or {}).get(key, 'Not recorded')
        ratio = 'Not meaningful' if key in _CV_EXCLUDED else (fit_cv_ratios or {}).get(key)
        comparison = 'Not meaningful' if key in _CV_EXCLUDED else (cv_comparison or {}).get(key, 'Not recorded')
        rows.append([metrics.get(key, {}).get('display_name', key), full, cv, count, ratio, comparison])
    return rows


def _model_label(key, registry):
    display = describe_model_selection(key, registry)
    return display['approach_id'], display['label'] if ':' in key else 'Direct mapping'


def _prediction_token(option):
    """Use the ordered pair token, retaining legacy single-model options."""
    return option.get('model_token') or option.get('model_name') or option['model_key'].partition(':')[2]


def _model_definition_sections(model, parameters, latex, variables, label=None):
    """Describe one environment's fitted model without evaluating it."""
    sections = [_heading(label, 2)] if label else []
    sections.append({'type': 'equation', 'latex': latex, 'text': latex})
    if model.get('description'):
        sections.append(_paragraph(model['description']))
    sections.append(_paragraph(variables))
    if (model.get('fit_kwargs') or {}).get('bounds') is not None:
        bounds = model['fit_kwargs']['bounds']
        names = list(parameters)
        lower = np.broadcast_to(np.asarray(bounds[0], dtype=float), (len(names),))
        upper = np.broadcast_to(np.asarray(bounds[1], dtype=float), (len(names),))
        title = label + ' parameter fitting constraints' if label else 'Parameter fitting constraints'
        sections.append(_table(title, ['Parameter', 'Lower bound', 'Upper bound'],
                               [[name, lo if np.isfinite(lo) else 'Unbounded', hi if np.isfinite(hi) else 'Unbounded']
                                for name, lo, hi in zip(names, lower, upper)]))
    return sections


def _parameter_table(result, index, metadata, label):
    params = _at(result.get('params'), index) or {}
    uncertain = _at(result.get('uparams'), index) or {}
    multiplier = metadata.get('ci_multiplier_95')
    if multiplier is None:
        # Backwards-compatible read of older completed results; no sampling.
        from scipy.stats import t
        df = metadata.get('residual_df', 0)
        multiplier = float(t.ppf(.975, df)) if df and df > 0 else 1.96
    rows = []
    for name, estimate in params.items():
        uncertainty = uncertain.get(name)
        sd = getattr(uncertainty, 's', np.nan)
        margin = float(multiplier) * float(sd)
        if not (np.isfinite(float(estimate)) and np.isfinite(margin) and margin >= 0):
            margin, lower, upper = np.nan, np.nan, np.nan
        else:
            lower, upper = float(estimate) - margin, float(estimate) + margin
        rows.append([name, estimate, margin, lower, upper])
    return _table(label + ' parameter estimates', ['Parameter', 'Estimate', '95% CI half-width', 'Lower 95%', 'Upper 95%'], rows)


def _fit_metadata(result, index):
    metadata = dict(_at(result.get('fit_metadata'), index) or {})
    x = _at(result.get('residual_x'), index)
    params = _at(result.get('params'), index) or {}
    metadata.setdefault('n_observations', len(_vector(x)))
    metadata.setdefault('n_parameters', len(params))
    metadata.setdefault('residual_df', metadata['n_observations'] - metadata['n_parameters'])
    return metadata


def _prediction_records(context, option):
    approach, model, method = option['approach_id'], _prediction_token(option), option.get('method_id')
    predictions = context.get('prediction_results') or {}
    if predictions.get('error'):
        return [], str(predictions['error'])
    if approach == 'approach3':
        key = 'method1_value_scaling' if method == 'value_scaling' else 'method2_time_scaling'
        selected = predictions.get(approach, {}).get(key, {})
    else:
        selected = predictions.get(approach, {}).get(model, {})
    if selected.get('error'):
        return [], str(selected['error'])
    records = selected.get('prediction_tables', {}).get(method)
    if records is not None:
        return records, None
    values = selected.get('predictions') or {}
    times, responses = _vector(values.get('in_vitro_time')), _vector(values.get('in_vitro_value'))
    output_key = 'predicted_in_vivo_value' if method in ('value_ratio', 'value_scaling') else 'predicted_in_vivo_time'
    output = _vector(values.get(output_key))
    records = []
    for i in range(max(len(times), len(responses), len(output))):
        point = output[i] if i < len(output) else np.nan
        records.append({'in_vitro_time': times[i] if i < len(times) else np.nan,
                        'in_vitro_value': responses[i] if i < len(responses) else np.nan,
                        output_key: point, 'lower_95': np.nan, 'upper_95': np.nan,
                        'status': 'Predicted' if np.isfinite(point) else 'Unavailable',
                        'interval_status': 'Not applicable' if approach == 'approach3' else 'Not recorded'})
    if not records:
        reason_key = {'tau_ratio': 'plot_tau_skip_reason', 'observed_response_inverse': 'plot_inverse_response_skip_reason'}.get(method)
        return [], selected.get(reason_key, 'Prediction output was not available for this selection.')
    return records, None


def _diagnostic_sections(result, context, option, index, label):
    sections = []
    diagnostics = _at(result.get('parameter_diagnostics_html'), index)
    sections.extend(_paragraph(text) for text in _html_paragraphs(diagnostics))
    config, approach = context.get('analysis_config') or {}, option['approach_id']
    suffix = '' if approach == 'approach1' else ('-in-vitro' if index == 0 else '-in-vivo')
    dom_id = option.get('model_dom_id') or option['model_key'].replace(':', '-')
    choices = (
        ('include_cv_fit_variability_plot', 'cv_fit_variability_plot', 'CV fit variability', 'plot-cv-fit-', 'The full-data fit and mean plus/minus one SD across successful CV-training fits. This describes sensitivity to omissions, not a confidence or prediction interval.'),
        ('include_raw_residual_plots', 'residual_plot', 'Residuals', 'plot-residual-', 'Observed minus fitted values in the units of the fitted output on the analyzed scale, shown against the fitting x-variable.'),
        ('include_residual_qq_plots', 'residual_qq_plot', 'Normal Q-Q plot', 'plot-residual-qq-', 'Ordered standardized residuals compared with a normal reference; intended for qualitative review.'),
    )
    statuses = []
    for flag, key, title, prefix, description in choices:
        if not config.get(flag, False):
            statuses.append([title, 'Not requested'])
            continue
        plot = _at(result.get(key), index) or {}
        if plot.get('available', True) and plot.get('plot'):
            statuses.append([title, 'Included'])
            sections.append(_image(prefix + dom_id + suffix, label + ' ' + title, description))
        else:
            message = plot.get('message') or 'Requested but unavailable'
            statuses.append([title, message])
    sections.insert(0, _table(label + ' diagnostic availability', ['Diagnostic', 'Status'], statuses))
    return sections


def _candidate_sections(context, option):
    registry, selected = context.get('models_registry') or {}, context.get('selected_models') or []
    results = context.get('results') or {}
    sections = [_heading('Candidate model context', 2)]
    outcomes = []
    seen_candidates = set()
    for selection in selected:
        key = describe_model_selection(selection, registry)['key']
        if key in seen_candidates:
            continue
        seen_candidates.add(key)
        approach, model = _model_label(key, registry)
        result = results.get(selection, results.get(key))
        status = ('Not completed' if result is None else str(result['error']) if result.get('error') else
                  'Mapping completed' if approach == 'approach3' else 'Fit completed')
        reported_key = describe_model_selection(option['model_key'], registry)['key']
        outcomes.append([approach, model, status, 'Reported selection' if key == reported_key else ''])
    sections.append(_table('Candidates evaluated in this run', ['Approach', 'Model', 'Outcome', 'Selection'], outcomes))
    panels = (context.get('evidence_tables') or {}).get(option['approach_id'], {})
    # Prefer the existing summed component criteria for Approach 2.
    panel = panels.get('combined' if option['approach_id'] == 'approach2' else 'fit') or {}
    criteria = panel.get('criteria') or []
    evidence = panel.get('rows') or []
    if evidence and criteria:
        rows = []
        for row in evidence:
            for criterion in criteria:
                rows.append([row.get('model'), criterion.upper(), row.get(criterion), row.get('delta_' + criterion),
                             row.get(criterion + '_weight'), row.get(criterion + '_evidence_ratio')])
        sections.append(_table('Relative evidence within the selected approach', ['Model', 'Criterion', 'Value', 'Delta', 'Weight', 'Evidence ratio'], rows))
        joint = ('Each row identifies one ordered in vitro/in vivo model pair. Combined AIC, AICc, and BIC are sums '
                 'of the corresponding component-fit criteria; AICc requires both components to be defined. '
                 'They are not recalculated from pooled observations or a shared parameter count. '
                 if option['approach_id'] == 'approach2' else '')
        sections.append(_paragraph('These information criteria compare successfully fitted candidates for the same approach and data preparation. '
                                   + joint + 'Lower criterion values indicate stronger relative support within this candidate set; they are not quality grades.'))
        if option['approach_id'] == 'approach2':
            sections.append(_paragraph('Pair weights depend on the candidate pairs shown. Calibration-fit evidence and within-environment cross-validation do not establish IVIVC transferability or performance on separate in vivo prediction data.'))
    elif option['approach_id'] != 'approach3':
        # Selected full-fit metrics provide context when no IC comparison exists.
        rows = []
        seen_components = set()
        for selection in selected:
            display = describe_model_selection(selection, registry)
            key = display['key']
            approach, label = _model_label(key, registry)
            result = results.get(selection, results.get(key)) or {}
            if approach != option['approach_id'] or result.get('error') or 'stats' not in result:
                continue
            for index, dataset in enumerate(('In vitro', 'In vivo') if approach == 'approach2' else ('Correlation',)):
                component = display['in_vitro' if index == 0 else 'in_vivo'] if approach == 'approach2' else display
                identity = (dataset, component['model_name'])
                if identity in seen_components:
                    continue
                seen_components.add(identity)
                stats = _at(result['stats'], index)
                if stats is None:
                    continue
                stats = stats.iloc[0] if hasattr(stats, 'iloc') else stats
                for metric in context.get('selected_metrics') or []:
                    rows.append([component['label'], dataset, metrics.get(metric, {}).get('display_name', metric), stats.get(metric)])
        sections.append(_table('Candidate full-fit metrics within the selected approach', ['Model', 'Dataset', 'Metric', 'Full-fit value'], rows))
        sections.append(_paragraph('Relative information-criterion evidence was not available for this selection. Full-fit metrics are shown without an automatic model recommendation.'))
    return sections


def build_report_sections(context, option):
    """Build all report content from a completed analysis and selected option."""
    results, config = context.get('results') or {}, context.get('analysis_config') or {}
    result = results.get(option['model_key']) or {}
    if result.get('error'):
        raise ValueError('A report cannot describe a failed fit as a completed model.')
    approach, method = option['approach_id'], option.get('method_id')
    registry = context.get('models_registry') or {}
    display = describe_model_selection(option['model_key'], registry)
    mixed_pair = approach == 'approach2' and display['is_mixed']
    uncertainty_records = _uncertainty_records(context)
    prediction_uncertainty = approach == 'approach2' and 'prediction' in uncertainty_records
    prediction_records, prediction_error = _prediction_records(context, option) if method else ([], None)
    future_prediction = approach == 'approach2' and any(
        row.get('future_observation_variability_included') for row in prediction_records)
    sections = [_heading('Analysis summary')]
    for key, label in REPORT_DETAIL_FIELDS:
        sections.append(_paragraph(label + ': Not provided', detail_key=key, detail_label=label))
    sections.append(_paragraph('Reported selection: ' + option.get('label', option['model_key']) + '. This identifies the exported configuration; it is not an app recommendation.'))
    info = context.get('app_info') or {}
    sections.append(_table('Analysis identification', ['Item', 'Value'], [
        ['Analysis completed', context.get('analysis_timestamp', 'Not recorded')],
        ['App version', info.get('version', 'Not recorded')],
        ['Source revision', info.get('revision', 'Not recorded')],
    ] + _source_rows('Calibration', context.get('fitting_source')) + _source_rows('Prediction', context.get('prediction_source'))))
    if mixed_pair:
        sections.append(_table('Selected model pair and prediction method', ['Item', 'Value'], [
            ['Selection key', option['model_key']],
            ['In vitro model', display['in_vitro']['label']],
            ['In vitro model key', display['in_vitro']['model_name']],
            ['In vivo model', display['in_vivo']['label']],
            ['In vivo model key', display['in_vivo']['model_name']],
            ['Prediction method', method or 'None (calibration fitting only)'],
        ]))

    sections.append(_heading('Data preparation'))
    raw = context.get('raw_fitting_data') or {}
    summary = []
    for key, label in (('in_vitro', 'In vitro calibration'), ('in_vivo', 'In vivo calibration')):
        series = raw.get(key) or {}
        x, y = _finite_pairs(series.get('time'), series.get('response'))
        source_rows = max(len(_vector(series.get('time'))), len(_vector(series.get('response'))))
        summary.append([label, source_rows, len(x), len(np.unique(x)), _range(x), _range(y)])
    pred_raw = context.get('raw_prediction_data')
    if pred_raw is not None:
        x, y = _finite_pairs(pred_raw.get('time'), pred_raw.get('response'))
        source_rows = max(len(_vector(pred_raw.get('time'))), len(_vector(pred_raw.get('response'))))
        summary.append(['Prediction input', source_rows, len(x), len(np.unique(x)), _range(x), _range(y)])
    sections.append(_table('Source data coverage', ['Dataset', 'Source rows', 'Finite time-response pairs', 'Distinct times', 'Time range', 'Response range'], summary))
    sections.append(_paragraph('Counts describe supplied numerical observations, not biological replicate counts. Source rows include missing cells or padding for unequal profile lengths; those rows are not counted as finite time-response pairs. The source-data appendix preserves them. The in vitro and in vivo series need not have matching times or equal lengths.'))
    analyzed = context.get('processed_data')
    if analyzed is not None and len(analyzed) >= 4:
        coverage = []
        for index, label in ((0, 'In vitro calibration'), (2, 'In vivo calibration')):
            x, y = _finite_pairs(analyzed[index], analyzed[index + 1])
            coverage.append([label, len(x), _range(x), _range(y)])
        processed_prediction = context.get('processed_prediction_data')
        if processed_prediction is not None and len(processed_prediction) >= 2:
            x, y = _finite_pairs(processed_prediction[0], processed_prediction[1])
            coverage.append(['Prediction input', len(x), _range(x), _range(y)])
        sections.append(_table('Analyzed data coverage after preprocessing', ['Dataset', 'Finite time-response pairs', 'Analyzed time range', 'Analyzed response range'], coverage))
    preprocessing = context.get('preprocessing_metadata') or {}
    requested_scalings = preprocessing.get('requested_scalings', context.get('selected_scalings') or [])
    prep_rows = [
        ['Normalization', _preprocessing_label('normalization', context.get('selected_normalizations'))],
        ['Scaling requested', _preprocessing_label('scaling', requested_scalings)],
        ['Scaling applied', _preprocessing_label('scaling', context.get('selected_scalings'))],
        ['Interpolation selected', _preprocessing_label('interpolation', context.get('selected_interpolation'))],
    ]
    sections.append(_table('Applied preprocessing', ['Setting', 'Value'], prep_rows))
    for warning in preprocessing.get('warnings') or []:
        sections.append(_paragraph('Preprocessing warning: ' + str(warning.get('message', warning))))
    prediction_preprocessing = context.get('prediction_preprocessing_metadata') or {}
    references = [*(preprocessing.get('normalization_records') or []), *(prediction_preprocessing.get('normalization_records') or [])]
    if references:
        rows = [[r.get('dataset'), r.get('operation'), r.get('reference'), r.get('minimum'), r.get('maximum'),
                 'Applied' if r.get('applied') else 'Not applied', r.get('note', '')] for r in references]
        sections.append(_table('Normalization reference values in application order', ['Dataset', 'Operation', 'Reference value', 'Minimum', 'Maximum', 'Status', 'Note'], rows))
    if any(record.get('operation') == 'one_minus' for record in references):
        sections.append(_paragraph('Response reversal applied 1 - response after the selected normalizations and before scaling or interpolation. For fractional inputs, this can convert fraction lost to fraction remaining. Values were not clipped to 0-1.'))
    sections.append(_paragraph('Calculations use the preprocessed time and response scales. Normalization and any response reversal precede log10 scaling. Predictions are reported on those analyzed scales; these response transformations and logarithmic transformations are not automatically reversed.'))
    sections.extend(build_uncertainty_sections(context))
    if approach == 'approach2':
        sections.append(_paragraph('The in vitro and in vivo models use preprocessed observed points independently. Interpolation does not add fitting observations for this approach.'))
    else:
        sections.append(_paragraph('Alignment uses the selected preprocessing to derive matching time or response positions. Interpolated values are deterministic estimates from the observations, not additional independent experiments.'))
        interpolation_sources = ([('plot-processing-interpolation-value', 'Response-aligned calibration data')] if approach == 'approach1' else
                                 [('plot-processing-interpolation-time', 'Time-aligned calibration data')] if method == 'value_scaling' else
                                 [('plot-processing-interpolation-value', 'Response-aligned calibration data')] if method == 'time_scaling' else
                                 [('plot-processing-interpolation-time', 'Time-aligned calibration data'), ('plot-processing-interpolation-value', 'Response-aligned calibration data')])
        for source_id, title in interpolation_sources:
            sections.append(_image(source_id, title, 'Observed and aligned calibration values on the analyzed scales.'))
    sections.insert(sections.index(_heading('Data preparation')) + 1, _image('plot-processing-raw-data', 'Source calibration data', 'The supplied in vitro and in vivo time courses before preprocessing.'))

    sections.append(_heading('Methods'))
    if approach == 'approach3':
        sections.append(_paragraph('Direct interpolation-based mapping was used. No parametric model, fitted-parameter confidence interval, cross-validation, or grid-search initialization applies.'))
    else:
        if mixed_pair:
            for index, (source, environment) in enumerate((('in_vitro', 'In vitro'), ('in_vivo', 'In vivo'))):
                component = display[source]
                sections.extend(_model_definition_sections(
                    registry.get(component['model_name'], {}), _at(result.get('params'), index) or {},
                    component['equation'],
                    f'Equation variables: x is analyzed time and y is analyzed response for the {environment.lower()} calibration series.',
                    environment + ': ' + component['label'],
                ))
        else:
            model = registry.get(option.get('model_name'), {})
            sections.extend(_model_definition_sections(
                model, _at(result.get('params'), 0) or {}, result.get('function') or model.get('latex_equation') or '',
                'Equation variables: x is analyzed in vitro time and y is the corresponding analyzed in vivo time.' if approach == 'approach1' else
                'Equation variables: x is analyzed time and y is analyzed response. The same model family is fitted separately to the in vitro and in vivo calibration series.',
            ))
        scheme = config.get('cv_scheme', 'shuffle_split')
        settings = [['Cross-validation scheme', CV_SCHEME_LABELS.get(scheme, scheme)]]
        if scheme == 'shuffle_split':
            settings.extend([['CV splits requested', config.get('cv_n_splits')], ['CV test fraction', config.get('cv_test_size')], ['CV random seed', config.get('cv_random_state')]])
        elif scheme == 'leave_contiguous_block_out':
            settings.append(['Contiguous block size requested (observations)', config.get('cv_n_splits')])
        settings.extend([['Initialization random starts', config.get('grid_search_num_points')],
                         ['Initialization lower starting-value bound', config.get('grid_search_param_min')],
                         ['Initialization upper starting-value bound', config.get('grid_search_param_max')],
                         ['Initialization random seed', config.get('grid_search_random_state')]])
        sections.append(_table('Settings used', ['Setting', 'Value'], settings))
        sections.append(_paragraph('Nonlinear least squares fits were initialized by searching candidate starting values, including model-specific starts when available. The starting-value search bounds are not parameter constraints for the final fit.'))
        if scheme == 'none':
            sections.append(_paragraph('Cross-validation was disabled. Prediction error on data set aside from fitting was not assessed in this run.'))
        else:
            scope = ('the derived paired-time observations' if approach == 'approach1' else 'the preprocessed observed rows for each calibration series')
            text = 'Cross-validation refits the parametric model using subsets of ' + scope + '. Preprocessing and alignment are established before the splits, rather than recomputed within each training fold.'
            if scheme in ('leave_one_timepoint_out', 'leave_one_out'):
                text += ' In this version, the option labelled leave-one-timepoint-out omits one row at a time; replicates sharing a time are not set aside together.'
            elif scheme == 'leave_contiguous_block_out':
                text += ' Blocks contain adjacent observations in fitting-x order, not necessarily all observations sharing the same time.'
            sections.append(_paragraph(text))

    if method in _METHODS:
        explanation, formula, uncertainty = _METHODS[method]
        if mixed_pair and method == 'observed_response_inverse':
            explanation += (' For this pair, the mapped time uses the fitted in vivo '
                            + display['in_vivo']['label'] + ' model; the in vitro '
                            + display['in_vitro']['label'] + ' fit is retained as calibration context.')
        sections.extend([_heading(option.get('method_display') or 'Selected prediction method', 2), _paragraph(explanation), _paragraph(formula)])

    sections.extend(_candidate_sections(context, option))
    sections.append(_heading('Fit and diagnostic results' if approach != 'approach3' else 'Mapping results'))
    fit_caption = ('Response-aligned analyzed in vitro and in vivo calibration times and their fitted relationship; shading shows the available approximate 95% parameter-uncertainty band.' if approach == 'approach1' else
                   'Independent in vitro and in vivo fits to preprocessed observed time-response points; shading shows available approximate 95% parameter-uncertainty bands.' if approach == 'approach2' else
                   'Deterministic ratios derived from the calibration observations and selected alignment; no statistical uncertainty band is calculated.')
    if mixed_pair:
        fit_caption += ' ' + display['label'] + '.'
    for source in option.get('fit_plot_sources') or []:
        sections.append(_image(source['source_id'], source['title'], fit_caption))
    for warning in (result.get('plot') or {}).get('uncertainty_warnings', []):
        sections.append(_paragraph('Fitting-plot warning: ' + str(warning.get('message', '')) + (' ' + str(warning['detail']) if warning.get('detail') else '')))
    if approach != 'approach3':
        if future_prediction:
            sections.append(_paragraph('Fitted-curve shading and coefficient tables retain their approximate parameter-uncertainty interpretation. '
                                       'Future in vivo measurement variability is included only in the combined prediction-response intervals identified below. '
                                       'Time coordinates, the selected model and normalization constants are held fixed; uncertainty about model choice and model inadequacy are excluded. '
                                       'Prediction counts, calculation status and the original propagated response bounds are retained.'))
        elif prediction_uncertainty:
            sections.append(_paragraph('Fitted-curve shading shows approximate pointwise 95% parameter uncertainty. Prediction uncertainty additionally includes supplied input-response uncertainty according to the selected method; time coordinates, the model and preprocessing are held fixed. Future in vivo measurement variability, uncertainty about model choice and model inadequacy are excluded. These are not future-observation prediction intervals or a simultaneous envelope for the whole curve. Parameter tables separately report approximate local 95% coefficient intervals; the half-width is added to or subtracted from the estimate.'))
            sections.append(_paragraph('Fitted curves use complete parameter sets sampled from each fit\'s multivariate normal covariance approximation, retaining estimated parameter correlations. Each set defines one curve across all plotted times. Separate calibration fits and prediction-input errors are sampled independently. Prediction draw counts and seeds are recorded below; centers use the analyzed inputs and fitted parameters. For tau and inverse methods, vertical bounds describe input-response uncertainty under a normal error model. Tau time bounds use both calibration fits; inverse time bounds use in vivo calibration and input-response uncertainty. Failed requested calculations make the affected interval unavailable, except under the recorded conditional inverse policy. Missing bounds do not mean zero uncertainty.'))
        elif uncertainty_records:
            sections.append(_paragraph('Fitted-curve shading and prediction bounds show approximate pointwise 95% parameter uncertainty, with the selected model, preprocessing and prediction inputs held fixed. Observed-data error bars separately show one supplied SD/SEM. Future-observation variability, model-selection uncertainty and model inadequacy are excluded. These are not future-observation prediction intervals or a simultaneous envelope for the whole curve. Parameter tables report approximate local 95% coefficient intervals.'))
            sections.append(_paragraph('Fitted curves and parametric predictions use complete parameter sets sampled from each fit\'s multivariate normal covariance approximation, retaining estimated parameter correlations. Separate fits are sampled independently. Centers use fitted parameters. Bounds are pointwise Monte Carlo percentiles; prediction draw counts and seeds are recorded below. Failed requested calculations make the affected interval unavailable, except under the recorded conditional inverse policy. Missing bounds do not mean zero uncertainty.'))
        else:
            sections.append(_paragraph('Shading and error bars show uncertainty in fitted or calculated values because the model parameters were estimated from data. They are approximate pointwise 95% parameter-uncertainty intervals, with the selected model, preprocessing, and prediction inputs held fixed. They exclude the additional scatter of future observations, uncertainty about model choice, and errors from an unsuitable model. These are not prediction intervals for future observations or a 95% envelope for the whole curve. Calibration variability still affects fitted covariance. Parameter tables separately report approximate local 95% confidence intervals for individual coefficients; the half-width is the amount added to or subtracted from the estimate.'))
            sections.append(_paragraph('Fitted-curve intervals use 1,000 parameter draws and uncertainty seed 12345, independently of the CV/initialization seeds. Prediction draw counts and seeds are method-specific and recorded with their calculated results. Parameter sets are sampled from the fitted multivariate normal covariance approximation, preserving correlations within each fit; separate fits are sampled independently. Bounds are the pointwise 2.5th and 97.5th percentiles. Central values use fitted parameters. An invalid sampled calculation makes the interval unavailable at that point, except for inverse intervals under the recorded conditional policy; a missing interval does not mean zero uncertainty. Plots, downloads, and reports use the same calculated bounds.'))
        for index, label in enumerate(('In vitro', 'In vivo') if approach == 'approach2' else ('Time correlation',)):
            if mixed_pair:
                label += ': ' + display['in_vitro' if index == 0 else 'in_vivo']['label']
            metadata = _fit_metadata(result, index)
            sections.append(_heading(label, 2))
            sections.append(_table(label + ' fitting data and degrees of freedom', ['Quantity', 'Value'], [[key.replace('_', ' '), metadata[key]] for key in ('n_observations', 'n_parameters', 'residual_df')]))
            if metadata['residual_df'] <= 0:
                sections.append(_paragraph('Residual degrees of freedom are not positive. Supplied absolute-error covariance uses a normal multiplier, but limited observations relative to parameters warrant particular caution.'
                                           if metadata.get('covariance_scaling') == 'absolute' else
                                           'Residual degrees of freedom are not positive. Where the app still reports a local interval, it uses its normal-multiplier fallback; that interval warrants particular caution.'))
            sections.append(_parameter_table(result, index, metadata, label))
            cv = _at(result.get('cv_diagnostics'), index) or {}
            if cv:
                cv_rows = [['Splits attempted', cv.get('total_splits')], ['Successful fits and finite test predictions', cv.get('successful_fits')], ['Failed fits or test predictions', cv.get('fitting_failure_count')]]
                for key, title in (('min_training_observations', 'Smallest training subset'), ('max_training_observations', 'Largest training subset'),
                                   ('min_test_observations', 'Smallest test subset'), ('max_test_observations', 'Largest test subset')):
                    if cv.get(key) is not None:
                        cv_rows.append([title, cv[key]])
                sections.append(_table(label + ' cross-validation outcomes', ['Outcome', 'Count'], cv_rows))
                error_summary = cv.get('observation_error')
                if error_summary:
                    sections.append(_table(label + ' supplied-error cross-validation summary', ['Quantity', 'Value'], [
                        ['All requested splits usable', error_summary.get('complete')],
                        ['Test observation occurrences', error_summary.get('n_test')],
                        ['Successful supplied-error scores', error_summary.get('successful_splits')],
                        ['Pooled standardized RMSE', error_summary.get('standardized_rmse')],
                        ['Observation negative log likelihood', error_summary.get('negative_log_likelihood')],
                        ['Mean observation negative log likelihood', error_summary.get('mean_negative_log_likelihood')],
                    ]))
            stats_rows = _stats_rows(_at(result.get('stats'), index), context.get('selected_metrics') or [], cv.get('finite_scores'),
                                     _at(result.get('fit_cv_ratios'), index), _at(result.get('cv_comparison'), index))
            sections.append(_table(label + ' performance metrics', ['Metric', 'Full-data fit', 'Mean finite CV score', 'Finite CV splits', 'Final/CV ratio', 'CV comparison'], stats_rows))
            sections.extend(_diagnostic_sections(result, context, option, index, label))
        sections.append(_paragraph('CV means summarize finite split scores only; counts reveal partial failures or undefined metrics. Final/CV ratios and comparison labels reproduce the app\'s diagnostic summaries, not model-acceptability decisions. Adjusted R², information criteria, and the app\'s normalized-error metrics are not given CV comparisons. Metrics describe the analyzed scale.'))
        if method == 'tau_ratio':
            rows = []
            for index, label in enumerate(('In vitro', 'In vivo')):
                if mixed_pair:
                    label += ': ' + display['in_vitro' if index == 0 else 'in_vivo']['label']
                value = _at(result.get('tau'), index)
                metadata = _fit_metadata(result, index)
                diagnostics = _at(result.get('tau_diagnostics'), index) or {}
                estimate = value.n if tau_estimate_is_available(value) else np.nan
                multiplier = metadata.get('ci_multiplier_95', 1.96)
                half_width = (value.s * multiplier if tau_uncertainty_is_available(value)
                              and np.isfinite(multiplier) and multiplier > 0 else np.nan)
                status = ('Available' if np.isfinite(estimate) and np.isfinite(half_width)
                          else diagnostics.get('reason') or diagnostics.get('uncertainty_reason')
                          or ('Uncertainty unavailable' if np.isfinite(estimate) else 'Time constant unavailable'))
                rows.append([label, estimate, half_width, status])
            sections.append(_table('Time constants used for time scaling', ['Calibration series', 'Tau', '95% CI half-width', 'Status'], rows))
            sections.append(_paragraph('Central tau is the integral of the fitted curve from zero to infinity divided by its fitted initial response, evaluated at the fitted parameters. Integration warnings or invalid results make tau unavailable without discarding the fitted curve. The app estimates tau standard uncertainty using 50 parameter draws (seed 12345); if sampling fails or any sampled tau is invalid, uncertainty is unavailable rather than calculated after dropping those draws. Plotted tau-ratio intervals separately propagate 1,000 pairs of fitted parameter draws using percentile bounds, rather than multiplying the table SDs by a t multiplier. A valid central time scaling can still be shown without error bars. Tau may depend strongly on the extrapolated tail; these numerical checks do not prove convergence.'))
    else:
        sections.append(_paragraph('The plotted ratios and mappings are determined by the supplied data and interpolation choices. Formal propagated uncertainty is not available.'))

    if context.get('prediction_source') or context.get('raw_prediction_data') is not None:
        sections.append(_heading('Prediction results'))
        if not method:
            prediction_results = context.get('prediction_results') or {}
            selected_prediction = prediction_results.get(approach, {}).get(_prediction_token(option), {})
            error = prediction_results.get('error') or selected_prediction.get('error')
            sections.append(_paragraph('A prediction dataset was supplied, but prediction processing failed: ' + str(error) if error else
                                       'A prediction dataset was supplied, but no prediction method is active for this report.'))
            if mixed_pair and selected_prediction and not error:
                availability = []
                for label, plot_key, reason_key in (
                    ('Response-value ratio rescaling', 'plot', 'plot_value_ratio_note'),
                    ('Time-constant-ratio rescaling', 'plot_tau', 'plot_tau_skip_reason'),
                    ('Observed-response inverse mapping', 'plot_inverse_response', 'plot_inverse_response_skip_reason'),
                ):
                    tau_reason = (describe_tau_prediction_skip_reason(result.get('tau', []))
                                  if plot_key == 'plot_tau' else None)
                    status = ('Available; not selected for this fit-only report'
                              if selected_prediction.get(plot_key) is not None and tau_reason is None else
                              selected_prediction.get(reason_key) or tau_reason or 'No prediction output was recorded')
                    availability.append([label, status])
                sections.append(_table('Prediction method availability', ['Method', 'Status'], availability))
                inverse_records = selected_prediction.get('prediction_tables', {}).get('observed_response_inverse') or []
                if inverse_records and selected_prediction.get('plot_inverse_response') is None:
                    sections.append(_paragraph('The recorded inverse mapping statuses use the fitted in vivo '
                                               + display['in_vivo']['label'] + ' model only.'))
                    sections.append(_table('Observed-response inverse mapping statuses',
                        ['Row', 'Input time', 'Input response', 'Predicted in vivo time', 'Mapping status', 'Interval status'],
                        [[index + 1, row.get('in_vitro_time'), row.get('in_vitro_value'), row.get('predicted_in_vivo_time'),
                          row.get('status'), row.get('interval_status')] for index, row in enumerate(inverse_records)]))
        else:
            if method in _METHODS:
                sections.append(_paragraph(_method_uncertainty_text(method, prediction_uncertainty, future_prediction)))
            records, error = prediction_records, prediction_error
            if error:
                sections.append(_paragraph('Prediction status: ' + error))
            if records:
                output_key = 'predicted_in_vivo_value' if method in ('value_ratio', 'value_scaling') else 'predicted_in_vivo_time'
                rows = []
                for index, row in enumerate(records):
                    rows.append([index + 1, row.get('in_vitro_time', row.get('input_time')), row.get('in_vitro_value', row.get('input_response')),
                                 row.get(output_key), row.get('lower_95'), row.get('upper_95'), row.get('status', ''), row.get('interval_status', '')])
                sections.append(_table('Predictions and displayed uncertainty bounds', ['Row', 'Input time', 'Input response', 'Predicted in vivo response' if output_key.endswith('value') else 'Predicted in vivo time', 'Lower 95%', 'Upper 95%', 'Mapping status', 'Interval status'], rows))
                sections.append(_paragraph('Inputs and predictions in this table are preprocessed quantities. N/A denotes an unavailable value or interval, not a zero. Bounds match the displayed intervals; a numerical point can be available when its interval is unavailable.'))
                if prediction_uncertainty:
                    headers = ['Row', 'Input standard uncertainty', 'SD or SEM', 'Replicate count (metadata)']
                    uncertainty_rows = [[i + 1, row.get('input_standard_uncertainty'), str(row.get('input_uncertainty_kind', '')).upper(),
                                         row.get('input_replicate_count')] for i, row in enumerate(records)]
                    if method in ('tau_ratio', 'observed_response_inverse'):
                        headers.extend(['Response lower 95%', 'Response upper 95%', 'Response interval status'])
                        for values, row in zip(uncertainty_rows, records):
                            values.extend([row.get('response_lower_95'), row.get('response_upper_95'),
                                           row.get('value_interval_status', row.get('response_interval_status'))])
                    sections.append(_table('Prediction input and response uncertainty', headers, uncertainty_rows, precise_columns=range(1, len(headers))))
                    interval_kind = next((row.get('interval_kind') for row in records if row.get('interval_kind')), 'Not recorded')
                    response_interpretation = ('Response-axis bounds include the specified future measurement variability. ' if future_prediction else
                                               'Response-axis bounds for tau/inverse methods describe entered-input uncertainty; they do not include future in vivo measurement variability. ')
                    sections.append(_paragraph('Primary interval interpretation: ' + str(interval_kind).replace('_', ' ') + '. '
                                               + response_interpretation
                                               + 'Axis bounds are marginal intervals and do not form a joint 95% region or simultaneous band.'))
                if future_prediction:
                    sections.extend(_future_prediction_sections(method, records))
                domain_rows = [
                    [i + 1, row.get('extrapolation_status'), row.get('extrapolation_reason'),
                     row.get('interval_extrapolation_status')]
                    for i, row in enumerate(records) if 'extrapolation_status' in row
                ]
                if domain_rows:
                    sections.append(_table('Calibration-domain cautions',
                        ['Row', 'Point domain status', 'Reason', 'Interval domain status'], domain_rows))
                    ranges = next((row['calibration_ranges'] for row in records if row.get('calibration_ranges')), '')
                    if ranges:
                        sections.append(_paragraph('Calibration ranges on analyzed scales: ' + ranges))
                    if any(row.get('extrapolated') or row.get('interval_extrapolated') for row in records):
                        sections.append(_paragraph('Extrapolation caution: one or more calculated points or interval bounds are outside relevant calibration ranges. Narrow '
                                                   + ('propagated-uncertainty' if prediction_uncertainty else 'parameter-uncertainty')
                                                   + ' intervals do not establish reliability outside calibration.'))
                    sections.append(_paragraph('Range checks use the quantities used by the selected method, not unused prediction inputs. Within-range status does not establish scientific transferability or independent validation.'))
                if method == 'observed_response_inverse':
                    policy = next((row for row in records if 'interval_policy' in row), None)
                    if policy is not None:
                        sections.append(_paragraph('Inverse interval policy: ' + str(policy['interval_policy'])
                            + '; minimum usable fraction = ' + _fmt(policy.get('interval_min_valid_fraction'))
                            + ' of requested draws.'))
                    if any(row.get('interval_conditional') for row in records):
                        sections.append(_paragraph('Conditional inverse intervals enclose the middle 95% of successful mappings only; they do not describe all requested outcomes. Usable counts and failed-draw reasons are recorded below.'))
                    inverse_rows = [[i + 1, row.get('inverse_extrapolated_samples'),
                                     row.get('inverse_failed_draw_reasons', '')]
                                    for i, row in enumerate(records) if 'inverse_failed_draw_reasons' in row]
                    if inverse_rows:
                        sections.append(_table('Inverse search diagnostics',
                            ['Row', 'Draws with times outside calibration', 'Failed draws by reason'], inverse_rows))
                    first = records[0]
                    if 'inverse_max_expansions' in first:
                        minimum = first.get('inverse_minimum_time')
                        sections.append(_paragraph('Inverse search settings (analyzed time scale): minimum time = '
                            + ('no finite lower bound' if minimum is None else _fmt(minimum))
                            + '; maximum doubling extensions = ' + _fmt(first['inverse_max_expansions'])
                            + '; extrapolation enabled = ' + str(first.get('inverse_allow_extrapolation', True)) + '.'))
                if method == 'value_ratio':
                    extra = [[i + 1, row.get('interval_valid_samples'), row.get('interval_total_samples'),
                              row.get('interval_requested_samples'), row.get('denominator_lower_95'),
                              row.get('denominator_upper_95'), row.get('interval_random_seed')]
                             for i, row in enumerate(records) if 'interval_requested_samples' in row]
                    if extra:
                        sections.append(_table('Response-ratio uncertainty diagnostics',
                            ['Row', 'Usable draws', 'Generated draws', 'Requested draws',
                             'Denominator lower 95%', 'Denominator upper 95%', 'Random seed'], extra))
                        sections.append(_paragraph('Usable draws are counted separately at each prediction time. No residual noise is added. Intervals that exclude the point estimate are drawn as separate vertical segments at the calculated bounds, not re-centered.'))
                if method in ('direct_time_correlation', 'tau_ratio', 'observed_response_inverse'):
                    draw_rows = [[i + 1, row.get('interval_valid_samples'), row.get('interval_total_samples'),
                                  row.get('interval_requested_samples'), row.get('interval_random_seed')]
                                 for i, row in enumerate(records) if 'interval_requested_samples' in row]
                    if draw_rows:
                        sections.append(_table('Propagated-uncertainty diagnostics' if prediction_uncertainty and method == 'observed_response_inverse' else 'Parameter-uncertainty diagnostics',
                            ['Row', 'Usable draws', 'Generated draws', 'Requested draws', 'Random seed'], draw_rows))
                if method == 'observed_response_inverse':
                    extra = [[i + 1, row.get('calculated_lower_95'), row.get('calculated_upper_95'), row.get('interval_valid_samples'), row.get('interval_total_samples', row.get('total_samples'))]
                             for i, row in enumerate(records) if row.get('calculated_lower_95') is not None or row.get('calculated_upper_95') is not None]
                    if extra:
                        sections.append(_table('Calculated inverse interval diagnostics', ['Row', 'Calculated lower 95%', 'Calculated upper 95%', 'Valid Monte Carlo draws', 'Requested draws'], extra))
                        sections.append(_paragraph('Finite calculated bounds are retained even when they do not contain the point estimate; such intervals are drawn as separate horizontal segments. Unavailable intervals and failed-draw counts are reported explicitly.'))
            selected_predictions = (context.get('prediction_results') or {}).get(approach, {}).get(_prediction_token(option), {})
            if method == 'direct_time_correlation' and selected_predictions.get('plot_note'):
                sections.append(_paragraph(selected_predictions['plot_note']))
            if method == 'value_ratio' and selected_predictions.get('plot_value_ratio_note'):
                sections.append(_paragraph(selected_predictions['plot_value_ratio_note']))
            if method == 'tau_ratio' and selected_predictions.get('plot_tau_note'):
                sections.append(_paragraph(selected_predictions['plot_tau_note']))
            if method == 'observed_response_inverse' and selected_predictions.get('plot_inverse_response_note'):
                sections.append(_paragraph(selected_predictions['plot_inverse_response_note']))
            for source in option.get('prediction_plot_sources') or []:
                caption = ('Predicted in vivo responses at the supplied analyzed times; vertical intervals show available approximate 95% parameter uncertainty conditional on fixed prediction inputs, without additional observation noise.' if method == 'value_ratio' else
                           'Predicted in vivo times from the supplied analyzed in vitro responses; horizontal intervals show available approximate 95% parameter uncertainty conditional on the fixed response.' if method == 'observed_response_inverse' else
                           'Predicted in vivo times from the supplied analyzed in vitro times; horizontal intervals show available approximate 95% parameter uncertainty conditional on fixed inputs.' if method in ('direct_time_correlation', 'tau_ratio') else
                           'Predictions from the selected deterministic mapping on the analyzed scales; no formal uncertainty bars are available.')
                if prediction_uncertainty:
                    caption = ('Predicted in vivo responses with pointwise intervals combining calibration and supplied input uncertainty.' if method == 'value_ratio' else
                               'Predicted in vivo times with time intervals combining calibration and input-response uncertainty, and separate normal input-response bounds.' if method == 'observed_response_inverse' else
                               'Predicted in vivo times with calibration-based horizontal intervals and input-only response-axis bounds.')
                if future_prediction:
                    caption = ('Predicted in vivo responses with combined approximate 95% future-response prediction intervals.' if method == 'value_ratio' else
                               'Predicted in vivo times with their existing horizontal uncertainty intervals and combined approximate 95% future-response intervals vertically.')
                if mixed_pair:
                    caption += ' ' + display['label'] + '.'
                sections.append(_image(source['source_id'], source['title'], caption))
    else:
        sections.append(_paragraph('No prediction dataset was supplied. This report describes calibration fitting or mapping only.'))
    assessment = ('The direct mapping uses the supplied calibration data.' if approach == 'approach3' else
                  'The fitting and internal cross-validation results assess the supplied calibration data.' if config.get('cv_scheme', 'shuffle_split') != 'none' else
                  'The fitting results assess the supplied calibration data.')
    sections.append(_paragraph(assessment + ' An in vitro prediction dataset alone does not provide independent validation against additional paired in vitro and in vivo measurements.'))

    sections.append(_heading('Numerical data appendix'))
    for key, label in (('in_vitro', 'In vitro calibration source observations'), ('in_vivo', 'In vivo calibration source observations')):
        record = uncertainty_records.get(key)
        headers = ['Source row', 'Time', 'Response']
        if record:
            headers.append('Entered ' + _entered_uncertainty_label(record))
            if record.get('replicate_counts') is not None:
                headers.append(_count_label(record))
        sections.append(_table(label, headers, _observation_rows(raw.get(key) or {}, record), precise_columns=range(3, len(headers))))
    if pred_raw is not None:
        record = uncertainty_records.get('prediction')
        headers = ['Source row', 'Time', 'Response']
        if record:
            headers.append('Entered ' + _entered_uncertainty_label(record))
            if record.get('replicate_counts') is not None:
                headers.append(_count_label(record))
        sections.append(_table('Prediction source observations', headers, _observation_rows(pred_raw, record), precise_columns=range(3, len(headers))))
    if approach != 'approach3':
        for index, label in enumerate(('In vitro', 'In vivo') if approach == 'approach2' else ('Derived paired-time',)):
            x, y = _vector(_at(result.get('residual_x'), index)), _vector(_at(result.get('residual_y'), index))
            headers = ['Fitting row', 'Analyzed in vitro time', 'Analyzed in vivo time'] if approach == 'approach1' else ['Fitting row', 'Analyzed time', 'Analyzed response']
            rows = [[i + 1, x[i], y[i]] for i in range(min(len(x), len(y)))]
            record = uncertainty_records.get('in_vitro' if index == 0 else 'in_vivo') if approach == 'approach2' else None
            if record:
                analyzed_uncertainty = record.get('analyzed') or {}
                headers.extend(['Source row', 'Analyzed ' + _uncertainty_label(record)])
                retained = record.get('retained_rows') or []
                for i, row in enumerate(rows):
                    row.extend([retained[i] + 1 if i < len(retained) else None,
                                _uncertainty_at(analyzed_uncertainty.get('standard_uncertainty'), i)])
                if analyzed_uncertainty.get('replicate_counts') is not None:
                    headers.append(_count_label(record))
                    for i, row in enumerate(rows):
                        row.append(_uncertainty_at(analyzed_uncertainty['replicate_counts'], i))
            sections.append(_table(label + ' data actually fitted', headers, rows, precise_columns=range(3, len(headers))))
        if prediction_uncertainty:
            processed_prediction = context.get('processed_prediction_data')
            if processed_prediction is not None:
                if hasattr(processed_prediction, 'time'):
                    pred_time, pred_value = processed_prediction.time, processed_prediction.value
                else:
                    pred_time, pred_value = processed_prediction[:2]
                record = uncertainty_records['prediction']
                analyzed_uncertainty = record.get('analyzed') or {}
                retained = record.get('retained_rows') or []
                headers = ['Source row', 'Analyzed time', 'Analyzed response', 'Analyzed ' + _uncertainty_label(record)]
                rows = [[retained[i] + 1 if i < len(retained) else None, time, value,
                         _uncertainty_at(analyzed_uncertainty.get('standard_uncertainty'), i)]
                        for i, (time, value) in enumerate(zip(pred_time, pred_value))]
                if analyzed_uncertainty.get('replicate_counts') is not None:
                    headers.append(_count_label(record))
                    for i, row in enumerate(rows):
                        row.append(_uncertainty_at(analyzed_uncertainty['replicate_counts'], i))
                sections.append(_table('Prediction data used for calculations', headers, rows, precise_columns=range(3, len(headers))))
    else:
        data = context.get('processed_data')
        if data is not None and len(data) >= 10:
            _, _, _, _, values, times, vitro_times, vivo_times, vitro_values, vivo_values = data
            if method in (None, 'value_scaling'):
                rows = [[i + 1, x, y1, y2] for i, (x, y1, y2) in enumerate(zip(times, vitro_values, vivo_values))]
                sections.append(_table('Response-mapping lookup data', ['Row', 'Analyzed time', 'In vitro response', 'In vivo response'], rows))
            if method in (None, 'time_scaling'):
                rows = [[i + 1, x, y1, y2] for i, (x, y1, y2) in enumerate(zip(values, vitro_times, vivo_times))]
                sections.append(_table('Time-mapping lookup data', ['Row', 'Analyzed response', 'In vitro time', 'In vivo time'], rows))
    return sections
