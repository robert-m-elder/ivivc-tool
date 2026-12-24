"""Present independent combined outcomes without refitting or resimulating."""

from collections import Counter
from html import escape

import numpy as np

from ivivc_core import get_model_spec
from study_design_core import time_scaling_weight_summary

from .design_calibration import SIDES
from .design_calibration_results import (
    SIDE_LABELS, _existing_rows, _observation_description, _output_result, _source_previews,
)
from .design_candidate_results import _times_text
from .design_combined_comparison import build_combined_comparison
from .design_combined_endpoints import build_combined_endpoint_inspection
from .design_combined_initialization import initialization_description
from .design_combined_timeline import build_combined_timelines
from .design_endpoints import endpoint_definitions
from .design_ivivc_reference import central_generating_relation
from .design_planning_results import (
    _endpoint_time, _number, _plot, _recovery_endpoint_presentation,
    _timing_flag, _timing_presentation,
)
from .design_plotly import make_figure
from .design_recovery_inspection import _pointwise_summary
from .design_result_details import build_result_details
from .design_result_context import build_result_context


_COLORS = ('#296a83', '#a75328', '#557a46', '#8458a4', '#a32f48', '#487f77')
_DASHES = ('', '5 3', '2 3', '8 3 2 3')
_METRICS = (
    ('integrated_rmse', 'Integrated RMSE'),
    ('normalized_integrated_rmse', 'Normalized integrated RMSE'),
    ('maximum_absolute_error', 'Maximum absolute error'),
    ('mean_curve_interval_width', 'Mean-curve interval width'),
)


def _failures(error_rows):
    stages, examples, seen = Counter(), [], set()
    for errors in error_rows:
        stages.update(errors.keys())
        for stage, error in errors.items():
            key = (stage, error.exception_type, error.message)
            if key not in seen and len(examples) < 4:
                examples.append(dict(stage=stage, type=error.exception_type, message=error.message))
                seen.add(key)
    return dict(stages=[dict(stage=key, count=count) for key, count in stages.items()],
                examples=examples)


def _availability_notices(counts, total, denominator):
    """Keep exceptions beside plots; full denominators stay in appendix tables."""
    return [f'{label}: {count} / {total} {denominator}'
            for label, count in counts if count < total]


def _chart(series, title, x_label, y_label, identifier):
    return dict(figure=make_figure(series, title=title, x_label=x_label,
                                  y_label=y_label, identifier=identifier),
                plot=_plot(series), title=title, x_label=x_label,
                y_label=y_label, identifier=identifier)


def _candidate_style(index):
    """Keep every expanded candidate renderable and distinguish palette cycles."""
    return dict(color=_COLORS[index % len(_COLORS)],
                dash=_DASHES[(index // len(_COLORS)) % len(_DASHES)])


def _candidate_ids(result):
    """Use the comparison manifest's identities, including excluded designs."""
    variants = result.settings.get('candidate_manifest', {}).get('variants')
    if variants:
        return {name: str(variant['variant_id']) for name, variant in variants.items()}
    return {name: 'candidate-' + str(index) for index, name in enumerate(result.designs)}


def _endpoint_sections(inspection):
    """Format the shared endpoint summaries with each environment's own units."""
    sections = {}
    for side, data in inspection.items():
        reference_rows = []
        for endpoint in data['reference']:
            summary = endpoint['summary']
            lower, median, upper = summary['quantiles']
            reference_rows.append(dict(
                name=endpoint['definition']['label'], median=_endpoint_time(median),
                range_95=(f'{_endpoint_time(lower)} to {_endpoint_time(upper)}'
                          if summary['range_available'] else '—'),
                reached=('—' if summary['reached_weight'] is None else
                         f"{100 * summary['reached_weight']:.1f}%"),
                invalid=('—' if summary['invalid_weight'] is None else
                         f"{100 * summary['invalid_weight']:.1f}%")))
        sections[side] = dict(
            label=SIDE_LABELS[side], baseline_time=_number(data['baseline_time']),
            horizon=_number(data['horizon']), reference_rows=reference_rows,
            support_start=_number(data['support_start']),
            baseline_available=(data['support_start'] is not None and
                                data['support_start'] <= data['baseline_time'] <= data['horizon']),
            has_reference=data['has_reference'],
            candidates=_recovery_endpoint_presentation({'schedules': data['candidates']}))
    return sections


def _recovery_band(recovery, name, candidate_id, color):
    """Summarize the median's complete-curve population, without retaining draws."""
    complete = recovery.curve_available
    count = int(np.count_nonzero(complete))
    if count < 2:
        return []
    summary = _pointwise_summary(recovery.fitted_curves, complete)
    figure = make_figure([], band=zip(recovery.evaluation_times, summary['lower'], summary['upper']),
                         title='', x_label='', y_label='Analyzed response', identifier='',
                         band_label=name + ' — across-study central 95% range')
    if figure is None:
        return []
    rgb = ','.join(str(int(color[index:index + 2], 16)) for index in (1, 3, 5))
    for index, trace in enumerate(figure['data']):
        trace.update(showlegend=False, fillcolor='rgba(' + rgb + ',0.13)',
                     meta=dict(role='candidate', candidate_id=candidate_id,
                               component='range_lower' if index % 2 == 0 else 'range_upper',
                               n_curves=count, n_trials=recovery.n_trials))
        if index % 2:
            trace['hovertemplate'] = ('Time: %{x:.6g}<br>Across-study 2.5th–97.5th percentiles: '
                                     '%{customdata[0]:.6g} to %{customdata[1]:.6g}<br>'
                                     f'Complete recovered curves: {count}/{recovery.n_trials}'
                                     '<extra>%{fullData.name}</extra>')
    return figure['data']


def _recovery_sections(result):
    sections = []
    if result.comparison is None:
        return sections
    candidate_ids = _candidate_ids(result)
    for side, model in result.settings['recovery_models'].items():
        rows, series, bands = [], [], []
        reference = result.references.get(side)
        if reference is not None:
            series.append(dict(label='Central generating reference', color='#20313d',
                               dash='6 4', join=True, meta=dict(role='reference'),
                               values=list(zip(reference.time_grid, reference.central_curve))))
        for index, (name, candidate) in enumerate(result.comparison.results.items()):
            recovery = candidate.recovery[side]
            summary = result.comparison.summaries[name]['recovery'][side]
            metrics = {}
            for key, label in _METRICS:
                metric = summary['metrics'][key]
                metrics[key] = dict(label=label, count=metric['n_available'],
                                    **{stat: _number(metric[stat]) for stat in ('mean', 'median', 'p90', 'p95')})
            rows.append(dict(name=name, candidate_id=candidate_ids[name], total=summary['n_trials'],
                             fits=summary['n_fit_available'], curves=summary['n_curve_available'],
                             intervals=summary['n_interval_available'], truth=summary['n_truth_available'],
                             metrics=metrics, failures=_failures(recovery.errors),
                             notices=_availability_notices([
                                 ('Available fits', summary['n_fit_available']),
                                 ('Complete recovered curves', summary['n_curve_available']),
                                 ('Fitted intervals', summary['n_interval_available']),
                                 ('Assumed truth', summary['n_truth_available']),
                             ], summary['n_trials'], 'studies')))
            if recovery.curve_available.any():
                median = np.median(recovery.fitted_curves[recovery.curve_available], axis=0)
                style = _candidate_style(index)
                bands.extend(_recovery_band(recovery, name, candidate_ids[name], style['color']))
                series.append(dict(label=name, **style,
                                   meta=dict(candidate_id=candidate_ids[name], role='candidate',
                                             component='median', n_curves=summary['n_curve_available'],
                                             n_trials=recovery.n_trials),
                                   join=len(recovery.evaluation_times) > 1,
                                   values=list(zip(recovery.evaluation_times, median))))
        model_label = get_model_spec(model).display_name
        section = dict(side=side, label=SIDE_LABELS[side], model=model, model_label=model_label, rows=rows,
                       confidence_level=_number(100 * next(iter(result.comparison.results.values())).recovery[side].confidence_level))
        section.update(_chart(series, SIDE_LABELS[side] + ' recovery · ' + model_label,
                              SIDE_LABELS[side] + ' time', 'Analyzed response', 'combined-recovery-' + side))
        if section['figure'] is not None:
            data = section['figure']['data']
            # Draw every filled range behind the median lines and reference.
            data[:0] = bands
            for index, trace in enumerate(data):
                # Semantic candidate IDs may contain CSS punctuation. Plotly UIDs may not.
                trace['uid'] = 'combined-recovery-' + side + '-' + str(index)
                trace['legendgroup'] = trace['meta'].get('candidate_id', 'reference')
                trace['showlegend'] = trace['meta'].get('component') not in ('range_lower', 'range_upper')
                if trace['meta'].get('component') == 'median':
                    trace['hovertemplate'] = ('Time: %{x:.6g}<br>Median recovered response: %{y:.6g}<br>'
                                             f"Complete recovered curves: {trace['meta']['n_curves']}/{trace['meta']['n_trials']}"
                                             '<extra>%{fullData.name}</extra>')
        sections.append(section)
    return sections


def _ivivc_ranges(coordinate, summary, name, candidate_id, color, total, connected, x_label):
    """Draw empirical ranges without joining gaps or isolated coordinates."""
    usable = [np.isfinite(x) and lower is not None and upper is not None
              for x, lower, upper in zip(coordinate, summary['lower'], summary['upper'])]
    segments, segment = [], []
    for position, available in enumerate(usable):
        if available:
            segment.append(position)
        elif segment:
            segments.append(segment)
            segment = []
    if segment:
        segments.append(segment)
    bands, isolated = [], []
    rgb = ','.join(str(int(color[position:position + 2], 16)) for position in (1, 3, 5))
    for positions in segments:
        if not connected or len(positions) < 2:
            isolated.extend(positions)
            continue
        figure = make_figure([], band=[(coordinate[position], summary['lower'][position], summary['upper'][position])
                                       for position in positions],
                             title='', x_label=x_label, y_label='Estimate', identifier='',
                             band_label=name + ' — across-study central 95% range')
        for bound_index, trace in enumerate(figure['data']):
            trace.update(showlegend=False, fillcolor='rgba(' + rgb + ',0.13)',
                         meta=dict(role='candidate', candidate_id=candidate_id,
                                   component='range_lower' if bound_index % 2 == 0 else 'range_upper',
                                   n_trials=total))
            if bound_index % 2:
                trace['customdata'] = [[summary['lower'][position], summary['upper'][position],
                                        summary['available_counts'][position], total] for position in positions]
                trace['hovertemplate'] = (escape(x_label) + ': %{x:.6g}<br>'
                                         'Across-study 2.5th–97.5th percentiles: '
                                         '%{customdata[0]:.6g} to %{customdata[1]:.6g}<br>'
                                         'Usable estimates: %{customdata[2]}/%{customdata[3]}'
                                         '<extra>%{fullData.name}</extra>')
            bands.append(trace)
    error_y = None
    if isolated:
        plus, minus = [None] * len(coordinate), [None] * len(coordinate)
        for position in isolated:
            plus[position] = summary['upper'][position] - summary['median'][position]
            minus[position] = summary['median'][position] - summary['lower'][position]
        error_y = dict(type='data', symmetric=False, array=plus, arrayminus=minus,
                       visible=True, color=color, thickness=1.5)
    return bands, error_y


def _ivivc_sections(result):
    if not result.settings['assess_ivivc'] or result.comparison is None:
        return [], []
    candidate_ids = _candidate_ids(result)
    fit_rows, outputs = [], []
    for name, candidate in result.comparison.results.items():
        simulated = candidate.ivivc
        fit_rows.append(dict(name=name, candidate_id=candidate_ids[name], total=simulated.n_simulations,
                             fits=int(np.count_nonzero(simulated.fit_success)),
                             notices=_availability_notices([
                                 ('Available IVIVC fits', int(np.count_nonzero(simulated.fit_success))),
                             ], simulated.n_simulations, 'studies'),
                             failures=_failures([item.errors for item in simulated.assessments])))
    for key, requested, title in (
        ('relationship', result.settings['relationship'], 'IVIVC relationship'),
        ('prediction', result.settings['assess_target'], 'Independent target predictions'),
    ):
        if not requested:
            continue
        rows, series, bands, errors = [], [], [], {}
        relationship_coordinate = None
        for index, (name, candidate) in enumerate(result.comparison.results.items()):
            summary = result.comparison.summaries[name]['ivivc'].get(key)
            if summary is None:
                continue
            if relationship_coordinate is None:
                relationship_coordinate = np.asarray(summary['coordinate'], dtype=float)
            rows.append(dict(_output_result(name, key, summary, candidate.ivivc, result.settings['method']),
                             candidate_id=candidate_ids[name]))
            row = rows[-1]
            row.update(median_width=_number(summary.get('median_interval_width')),
                       p90_width=_number(summary.get('p90_interval_width')),
                       p95_width=_number(summary.get('p95_interval_width')),
                       width_study_count=summary.get('width_study_count'),
                       complete_width_study_count=summary.get('complete_width_study_count'),
                       width_point_total=row['n_simulations'] * len(row['points']))
            row['notices'] = _availability_notices([
                ('Available estimates', row['point_count']),
                ('Available intervals', row['interval_count']),
                ('Assumed truth', row['truth_count']),
            ], row['n_simulations'] * len(row['points']), 'point calculations')
            if row['diagnostics']['conditional_count']:
                row['notices'].append('Some intervals are conditional on successful propagation draws')
            points = np.full((candidate.n_simulations, len(summary['coordinate'])), np.nan)
            for trial, assessment in enumerate(candidate.ivivc.assessments):
                output = getattr(assessment, key)
                if (output is not None and output.quantity == summary['quantity'] and
                        np.array_equal(output.coordinate, summary['coordinate'], equal_nan=True)):
                    points[trial] = np.where(output.point_available, output.estimate, np.nan)
            empirical = _pointwise_summary(points, np.ones(candidate.n_simulations, dtype=bool))
            for position, point in enumerate(row['points']):
                point.update(estimate_median=_number(empirical['median'][position]),
                             estimate_lower=_number(empirical['lower'][position]),
                             estimate_upper=_number(empirical['upper'][position]),
                             estimate_range=('—' if empirical['lower'][position] is None else
                                             _number(empirical['lower'][position]) + '–' +
                                             _number(empirical['upper'][position])),
                             estimate_count=empirical['available_counts'][position])
            if np.isfinite(points).any():
                coordinate = np.asarray(summary['coordinate'], dtype=float)
                differences = np.diff(coordinate)
                connected = bool(len(coordinate) > 1 and np.isfinite(coordinate).all() and
                                 (np.all(differences > 0) or np.all(differences < 0)))
                style = _candidate_style(index)
                candidate_bands, error_y = _ivivc_ranges(
                    coordinate, empirical, name, candidate_ids[name], style['color'],
                    candidate.n_simulations, connected, row['coordinate_label'])
                bands.extend(candidate_bands)
                errors[candidate_ids[name]] = error_y
                series.append(dict(label=name, **style,
                                   meta=dict(candidate_id=candidate_ids[name], role='candidate',
                                             component='median', n_trials=candidate.n_simulations,
                                             available_counts=empirical['available_counts']),
                                   join=connected,
                                   values=list(zip(coordinate, np.asarray(empirical['median'], dtype=float)))))
        if rows:
            item = dict(key=key, title=title, candidates=rows,
                        quantity_label=rows[0]['quantity_label'], coordinate_label=rows[0]['coordinate_label'],
                        quantity_axis_label=rows[0]['quantity_axis_label'],
                        coordinate_axis_label=rows[0]['coordinate_axis_label'],
                        range_interpretation=('Pointwise central 95% ranges across available simulated-study estimates; '
                                              'not fitted intervals or simultaneous whole-curve coverage. '
                                              'At least two finite estimates are required at each coordinate.'))
            if key == 'relationship':
                central = central_generating_relation(
                    result.references, result.settings['method'], relationship_coordinate)
                item['central_reference'] = central
                if central['available']:
                    coordinate = np.asarray(central['x'], dtype=float)
                    differences = np.diff(coordinate)
                    connected = bool(len(coordinate) > 1 and np.isfinite(coordinate).all() and
                                     (np.all(differences > 0) or np.all(differences < 0)))
                    series.append(dict(
                        label='Central generating relation', color='#20313d', dash='6 4', width=4,
                        join=connected, meta=dict(role='reference', component='central_relation'),
                        values=list(zip(coordinate, np.asarray(central['y'], dtype=float)))))
            item.update(_chart(series, title + ': median estimates', item['coordinate_axis_label'],
                               item['quantity_axis_label'], 'combined-' + key))
            if item['figure'] is not None:
                data = item['figure']['data']
                data[:0] = bands
                for trace_index, trace in enumerate(data):
                    trace['uid'] = 'combined-' + key + '-' + str(trace_index)
                    trace['legendgroup'] = trace['meta'].get('candidate_id', 'reference')
                    trace['showlegend'] = trace['meta'].get('component') not in ('range_lower', 'range_upper')
                    if trace['meta'].get('component') == 'central_relation':
                        trace['legendrank'] = 0
                        trace['hovertemplate'] = (escape(item['coordinate_label']) + ': %{x:.6g}<br>' +
                                                 escape(item['quantity_label']) + ': %{y:.6g}'
                                                 '<extra>%{fullData.name}</extra>')
                    if trace['meta'].get('component') == 'median':
                        trace['mode'] = 'lines+markers' if trace['mode'] == 'lines' else 'markers'
                        trace['customdata'] = [[count, trace['meta']['n_trials']]
                                               for count in trace['meta']['available_counts']]
                        trace['hovertemplate'] = (escape(item['coordinate_label']) + ': %{x:.6g}<br>' +
                                                 escape(item['quantity_label']) + ' (median): %{y:.6g}<br>Usable estimates: '
                                                 '%{customdata[0]}/%{customdata[1]}'
                                                 '<extra>%{fullData.name}</extra>')
                        error_y = errors.get(trace['meta']['candidate_id'])
                        if error_y is not None:
                            trace['error_y'] = error_y
            outputs.append(item)
    return fit_rows, outputs


def _source_diagnostic(label, times, fit=None, *, count_label='observations',
                       time_label='Observed time range'):
    """Read dataset size and recorded fit metrics without evaluating a new fit."""
    times = np.asarray(times)
    return dict(label=label, rows=int(len(times)), count_label=count_label,
                time_range='–'.join(_number(value) for value in (times.min(), times.max())),
                time_label=time_label,
                model_label=None if fit is None else get_model_spec(fit.model_name).display_name,
                rmse=None if fit is None else _number(fit.fit_metrics.get('rmse')))


def _source_provenance(summaries, roles, *, label=None):
    """Only associate filenames with their explicit uploaded dataset roles."""
    provenance = []
    for imported in summaries or ():
        if imported.get('role') not in roles or (label is not None and imported.get('label') != label):
            continue
        summary = imported.get('summary', imported)
        filename = imported.get('filename', summary.get('filename'))
        if filename:
            provenance.append(dict(label=imported.get('label', 'Input data'), filename=filename,
                                   worksheet=imported.get('worksheet', summary.get('worksheet'))))
    return provenance


def _combined_sources(result, *, source_summaries=None):
    """Show the generating sources and any update on their actual response scales."""
    prediction_series = {}
    for side in result.settings['active_sides']:
        inputs = result.source_details[side].get('reference_source', {})
        prediction = inputs.get('ivivc_prediction_reference')
        if prediction is not None:
            prediction_series[side] = [dict(
                label='Original IVIVC prediction', color='#8b641c', dash='6 4', join=True,
                meta=dict(role='ivivc_prediction'),
                values=list(zip(prediction.time_grid, prediction.central_curve)))]
            points = prediction.metadata.get('ivivc_prediction_points')
            if points is not None:
                prediction_series[side].append(dict(
                    label='Predicted in vivo points',
                    color='#7550a2', dash='', join=False,
                    meta=dict(role='ivivc_prediction_points'),
                    values=list(zip(points['time'], points['value']))))
    previews = _source_previews(result, identifier_prefix='combined-source-',
        retained_label='Retained observations',
        retained_marker=dict(symbol='diamond-open', size=14, line=dict(width=2)),
        title_suffix='generating reference and retained observations',
        include_prior=True, band_label='Pointwise 95% reference range',
        additional_series=prediction_series)
    by_label = {label: side for side, label in SIDE_LABELS.items()}
    selected = []
    for preview in previews:
        side = by_label[preview['side']]
        if side not in result.settings['active_sides']:
            continue
        details = result.source_details[side]
        inputs = details.get('reference_source', {})
        update = details.get('adaptive_update')
        derived = details['source_kind'] in ('ivivc', 'scaling')
        preview.update(source_rows=[], update_rows=[], ratios=[], source_charts=[],
                       diagnostics=[], provenance=[], model_reference=None,
                       derived=derived, updated=update is not None,
                       fitted_retained=details['source_kind'] == 'existing')
        preview['source_kind'] = {
            'file': 'Separate measured source', 'existing': 'Retained observations',
            'none': 'None', 'ivivc': 'IVIVC prediction', 'scaling': 'Empirical time scaling',
        }[details['source_kind']]
        fit = result.source_fits.get(side)
        preview['model_label'] = (get_model_spec(fit.model_name).display_name
                                  if fit is not None else '—')
        role_side = side.replace('_', '-')
        retained_role = 'combined-existing-' + role_side + '-file'
        roles = {retained_role}
        course = details.get('analyzed_source')
        if details['source_kind'] == 'file' and course is not None:
            roles.add('combined-' + role_side + '-source-file')
            preview['diagnostics'].append(_source_diagnostic('Measured source', course.time, fit))
        old = result.analyzed_existing.get(side)
        if old is not None:
            preview['diagnostics'].append(_source_diagnostic('Retained observations', old.time,
                fit if details['source_kind'] == 'existing' else None))
        if derived:
            preview['model'] = (inputs['selection'] if details['source_kind'] == 'ivivc'
                                else details['source_fits']['In vitro source'].model_name)
            preview['model_label'] = ('IVIVC prediction' if details['source_kind'] == 'ivivc' else
                get_model_spec(details['source_fits']['In vitro source'].model_name).display_name)
            roles.update({'combined-reference-calibration-file', 'combined-reference-target-file'}
                if details['source_kind'] == 'ivivc' else
                {'combined-scaling-source-file', 'combined-time-scale-file'})
            preview['source_rows'] = [
                (label, _number(value) if isinstance(value, (int, float, np.number)) else str(value))
                for label, value in inputs.get('rows', ()) if not label.endswith(': parameters')]
            preview['parameters'] = [dict(name=row['label'] + ': ' + row['parameter'],
                                          value=_number(row['value']), se=_number(row['se']))
                                     for row in inputs.get('fit_rows', ())]
            if inputs.get('reference_model_name') is not None:
                model = inputs['reference_model_ensemble']
                summary = inputs['reference_model_fit_summary']
                preview['model'] = inputs['reference_model_name']
                preview['model_label'] = get_model_spec(preview['model']).display_name
                preview['model_reference'] = dict(
                    label=preview['model_label'],
                    fit_range='–'.join(_number(value) for value in inputs['reference_model_fit_range']),
                    allow_extrapolation=bool(inputs['reference_allow_extrapolation']),
                    extrapolated=bool(inputs['reference_extrapolation_used']),
                    requested=summary['requested_draws'], successful=summary['successful_draws'],
                    failed=summary['failed_draws'], lost_weight=f"{100 * summary['lost_weight']:.3g}%",
                    failed_fits=summary.get('failed_fits'),
                    nonfinite_evaluations=summary.get('nonfinite_evaluations'),
                    fit_messages=list(dict.fromkeys(message for message in model.fit_messages if message))[:4],
                    parameters=[dict(name=name, value=_number(value))
                                for name, value in model.central_parameter_mapping.items()])
            for index, curve in enumerate(inputs.get('source_curves', ())):
                series = [dict(label=curve['label'] + ' observations', color='#a75328',
                               dash='', join=False, values=list(zip(curve['time'], curve['value'])))]
                if 'fitted_time' in curve:
                    series.append(dict(label='Fitted source curve', color='#24535c', dash='', join=True,
                                       values=list(zip(curve['fitted_time'], curve['fitted_value']))))
                chart = _chart(series, curve['label'],
                    SIDE_LABELS[curve['environment']] + ' time', 'Analyzed response',
                    'combined-source-input-' + side + '-' + str(index))
                source_fit = details['source_fits'].get(curve['label'])
                chart['diagnostics'] = [_source_diagnostic(curve['label'], curve['time'], source_fit)]
                role, label = {
                    'In vitro calibration': ('combined-reference-calibration-file', 'In vitro reference calibration'),
                    'In vivo calibration': ('combined-reference-calibration-file', 'In vivo reference calibration'),
                    'Target in vitro': ('combined-reference-target-file', None),
                    'In vitro source': ('combined-scaling-source-file', None),
                }[curve['label']]
                chart['provenance'] = _source_provenance(source_summaries, {role}, label=label)
                preview['source_charts'].append(chart)
            mapping = details['source_fits'].get('Time mapping')
            if mapping is not None:
                order = np.argsort(mapping.time, kind='stable')
                series = [dict(label='Calibrated time pairs', color='#a75328', dash='', join=False,
                               values=list(zip(mapping.time, mapping.response))),
                          dict(label='Fitted time mapping', color='#24535c', dash='', join=True,
                               values=list(zip(mapping.time[order], mapping.fitted_values[order])))]
                chart = _chart(series, 'Generating-reference time mapping', 'In vitro time',
                               'In vivo time', 'combined-source-mapping-' + side)
                chart['diagnostics'] = [_source_diagnostic('Time mapping', mapping.time, mapping,
                    count_label='fitted time pairs', time_label='In vitro input time range')]
                chart['provenance'] = _source_provenance(source_summaries,
                    {'combined-reference-calibration-file'})
                preview['source_charts'].append(chart)
            for label, metadata in (
                ('Source', details.get('source_preprocessing')),
                ('Reference target', inputs.get('prediction_preprocessing')),
            ):
                if metadata is None:
                    continue
                for record in metadata.normalizations:
                    for environment, constants in (('in vitro', record.in_vitro_parameters),
                                                   ('in vivo', record.in_vivo_parameters)):
                        if constants is not None:
                            text = ', '.join(f'{key}={_number(value) if isinstance(value, (int, float, np.number)) else value}'
                                             for key, value in constants.items())
                            preview['source_rows'].append((label + ' ' + environment + ': ' + record.name, text))
        if update is not None:
            preview['update_rows'] = [
                ('Prior positive-weight trajectories', str(np.count_nonzero(update.prior_weights))),
                ('Effective trajectories after updating', _number(update.effective_sample_size)),
                ('Largest updated trajectory weight', _number(float(np.max(update.posterior_weights)))),
                ('Closest reference agreement: residual RMS / retained-observation SD or SEM',
                 _number(update.metadata.get('best_standardized_residual_rms'))),
            ]
        if details['source_kind'] == 'scaling':
            weights = time_scaling_weight_summary(result.references[side])
            preview['ratios'] = [dict(record=index + 1,
                source=weights['source_ids'][index] if weights['source_ids'] is not None else '—',
                ratio=_number(ratio), prior=_number(weights['prior_weights'][index]),
                current=_number(weights['current_weights'][index]))
                for index, ratio in enumerate(weights['ratios'])]
        preview['provenance'] = _source_provenance(source_summaries, roles)
        selected.append(preview)
    return selected


def _schedule_sections(result):
    """Keep generation availability and timing inspection separate from simulation."""
    sections = []
    candidate_ids = _candidate_ids(result)
    for outcome in result.generation_outcomes:
        side = outcome['side']
        spec = result.settings.get('sampling', {}).get(side)
        if spec is None or (outcome['kind'] != 'generated' and not spec['manual_constraints_enabled']):
            continue
        details = dict(outcome.get('timing_details', {}))
        evaluation = outcome.get('requirement_evaluation')
        if evaluation is not None:
            details['evaluations'] = {outcome['candidate']: evaluation}
        timing = _timing_presentation(details)
        anchors = [{**point, **{key: _number(point.get(key))
                    for key in ('selected_time', 'deadline', 'deadline_slack')}}
                   for point in outcome.get('anchors', ())]
        available = outcome['status'] == 'available'
        sections.append(dict(
            name=outcome['candidate'], candidate_id=candidate_ids.get(
                outcome['candidate'], outcome.get('variant_id')),
            side=SIDE_LABELS[side], kind=outcome['kind'],
            status=outcome['status'], message=outcome.get('message', ''),
            zero_time_default=outcome.get('zero_time_default'),
            complete=outcome['candidate'] in result.designs,
            times=_times_text(outcome['times']) if available else '—',
            requested=_number(outcome.get('requested_additional_times')),
            existing=_number(outcome.get('existing_time_count')),
            additional=_number(outcome.get('additional_times')),
            total=_number(outcome.get('total_times')),
            fixed_times=_times_text(outcome.get('existing_times', ())),
            required_times=_times_text(outcome.get('required_times', ())),
            criterion=_number(outcome.get('information_criterion')),
            model=result.settings.get('generation_models', {}).get(side, '—'),
            optimization_status=outcome.get('optimization_status', 'not_run'),
            first=_number(spec['first_time']), last=_number(spec['last_time']),
            step=_number(spec['time_step']), baseline=_number(spec['baseline_time']),
            excluded=_times_text(spec['excluded_times']), policy=spec['future_policy'],
            timing=timing, anchors=anchors,
            timing_flag=_timing_flag(timing['evaluations'].get(outcome['candidate']),
                                     has_requirements=bool(timing['requirements'])),
        ))
    return sections


def _candidate_specifications(result):
    """Record the entered counts and explicit expansion policy beside outcomes."""
    policies = {
        'all': 'All replicate combinations within this named specification',
        'corresponding': 'Corresponding entries; a single value is reused',
        'matched': 'Same additional-time and replicate counts in both selected environments',
        'in_vitro': 'Sweep in vitro; hold any future in vivo allocation constant',
        'in_vivo': 'Sweep in vivo; hold any future in vitro allocation constant',
        'independent': 'All combinations of the environment allocations',
    }
    rows = []
    for spec in result.settings.get('candidate_manifest', {}).get('specifications', ()):
        row = dict(name=spec['name'], variant_count=spec['variant_count'],
                   combination=policies[spec['combination_mode']])
        for side in SIDES:
            replicates = ', '.join(str(value) for value in spec['replicate_options'].get(side, ()))
            times = ', '.join(str(value) for value in spec.get('time_options', {}).get(side, ()))
            row[side] = f'N = {times}; n = {replicates}' if times else f'n = {replicates}' if replicates else '—'
        rows.append(row)
    return rows


def present_combined_generation_result(result, *, source_summaries=None, profile_summaries=None):
    """Present complete and unavailable schedule requests without any assessment."""
    candidates = {}
    existing = {row['side']: row for row in _existing_rows(result.analyzed_existing)}
    for outcome in result.generation_outcomes:
        if outcome['kind'] != 'generated':
            continue
        name, side = outcome['candidate'], outcome['side']
        candidate = candidates.setdefault(name, dict(
            name=name, index=int(outcome['candidate_index']), rows=[], total_new_units=0,
            complete=name in result.designs,
            copyable=name in result.designs, origin=outcome.get('origin', 'named'),
            generation_diagnostics=[],
            variant_id=outcome.get('variant_id', str(outcome['candidate_index'])),
            is_sweep=outcome.get('is_sweep', False)))
        available = outcome['status'] == 'available'
        fixed = existing[SIDE_LABELS[side]]
        observation = outcome.get('observation_model')
        if observation is None and name in result.designs:
            observation = getattr(result.designs[name], side + '_observation_model')
        reference_range = outcome.get('reference_time_range')
        candidate['rows'].append(dict(
            side=SIDE_LABELS[side], status=outcome['status'], message=outcome.get('message', ''),
            zero_time_default=outcome.get('zero_time_default'),
            times=_times_text(outcome['times']) if available else '—',
            time_count=len(outcome['times']) if available else '—',
            requested=_number(outcome.get('requested_additional_times')),
            existing=_number(outcome.get('existing_time_count')),
            additional=_number(outcome.get('additional_times')),
            total=_number(outcome.get('total_times')),
            replicates=int(outcome['replicates']), new_units=int(outcome['new_units']) if available else '—',
            criterion=_number(outcome.get('information_criterion')),
            fixed_times=_times_text(outcome.get('existing_times', ())),
            existing_rows=fixed['rows'], existing_units=fixed['units'],
            existing_precision=fixed['precision'], observation=_observation_description(observation),
            range=('—' if reference_range is None else '–'.join(_number(value) for value in reference_range)),
        ))
        if available:
            candidate['total_new_units'] += int(outcome['new_units'])
        else:
            candidate['generation_diagnostics'].append(dict(
                side=SIDE_LABELS[side], label='Schedule generation',
                status=outcome['status'], message=outcome.get('message', '')))
    for candidate in candidates.values():
        if not candidate['complete']:
            # A partial schedule is not a complete candidate with zero additions.
            candidate['total_new_units'] = '—'
    sources = []
    for side in result.settings['generated_sides']:
        spec = result.settings['sampling'][side]
        detail, reference = result.source_details[side], result.references.get(side)
        constants = detail.get('normalization') or {}
        observed = detail.get('observed_time_range')
        derived = detail['source_kind'] in ('ivivc', 'scaling')
        source_model = detail.get('model')
        if derived:
            inputs = detail['reference_source']
            source_model = (inputs.get('selection') if detail['source_kind'] == 'ivivc'
                            else detail['source_fits']['In vitro source'].model_name)
        grid = spec['grid']
        sources.append(dict(
            side=SIDE_LABELS[side], mode=detail['mode'], source_kind=detail['source_kind'],
            model=source_model or '—', first_time=_number(spec['first_time']),
            last_time_bound=_number(spec['last_time']), time_step=_number(spec['time_step']),
            last_opportunity=_number(grid[-1]), opportunity_count=len(grid),
            observed_range=('—' if observed is None else '–'.join(_number(value) for value in observed)),
            reference_range=('—' if reference is None else
                             '–'.join(_number(value) for value in reference.supported_time_range)),
            slope=_number(constants.get('slope', 1.)), intercept=_number(constants.get('intercept', 0.)),
            draws='—' if reference is None else f'{reference.n_valid_draws} / {reference.n_draws}',
            normalization_description=('Derived references and retained observations use the analyzed response scale; '
                                       'source preprocessing is applied once.' if derived else ''),
        ))
    return dict(
        generation_task='combined', generation_candidates=list(candidates.values()),
        generation_sources=sources, generation_warnings=list(result.warnings),
        generation_settings=dict(random_seed=result.settings['random_seed'],
                                 reference_draws=result.settings['reference_draws']),
        schedule_sections=_schedule_sections(result), candidate_specifications=_candidate_specifications(result),
        source_summaries=list(source_summaries or []), profile_summaries=list(profile_summaries or []),
    )


def present_combined_result(result, *, source_summaries=None, profile_summaries=None):
    """Retain candidate identities, per-environment counts, and availability."""
    settings = result.settings
    candidate_ids = _candidate_ids(result)
    schedules = []
    compared = {} if result.comparison is None else result.comparison.results
    for name, candidate in compared.items():
        design = result.designs[name]
        for side in settings['active_sides']:
            counts = candidate.sampling_counts[side]
            model = getattr(design, side + '_observation_model')
            schedules.append(dict(
                name=name, candidate_id=candidate_ids[name], side=SIDE_LABELS[side],
                times=', '.join(_number(value) for value in getattr(design, side + '_times')) or 'None',
                replicates='—' if model is None else str(int(model.replicates_per_time)),
                existing=counts.existing_distinct_times, proposed=counts.proposed_measurement_times,
                additional=counts.additional_distinct_times, repeated=counts.repeated_existing_times,
                total=counts.total_distinct_times, measurements=counts.new_measurements,
                variability=_observation_description(model),
                failures=_failures(candidate.observation_errors[side]),
            ))
    normalizations = {'none': 'None', 'initial_value': 'Fixed initial-value scaling',
                      'min_max': 'Fixed min–max scaling'}
    normalization = normalizations[settings['normalization']]
    if settings['one_minus']:
        normalization += '; then one minus response'
    selected = [SIDE_LABELS[side] + ' curve recovery' for side in settings['recovery_models']]
    if settings['assess_ivivc']:
        selected.append('IVIVC assessment')
    manifest = settings.get('candidate_manifest', {})
    setting_rows = [('Selected outcomes', '; '.join(selected)),
                    ('Named schedule specifications', str(manifest.get('named_specification_count',
                        settings.get('requested_specification_count', len(result.designs))))),
                    ('Expanded candidates requested', str(settings.get('requested_candidate_count', len(result.designs)))),
                    ('Candidates assessed', str(len(compared))),
                    ('Simulated studies per assessed candidate',
                     str(0 if result.comparison is None else result.comparison.metadata['n_simulations'])),
                    ('Response preprocessing', normalization),
                    ('Requested source parameter draws (per ratio for time scaling)', str(settings['reference_draws'])),
                    ('Random seed', str(settings['random_seed']))]
    if settings['recovery_models']:
        setting_rows.append(('Recovery endpoints', '; '.join(
            item['label'] for item in endpoint_definitions(settings)) or 'None selected'))
    if manifest.get('systematic_candidate_count'):
        setting_rows.insert(2, ('Systematic sweep candidates', str(manifest['systematic_candidate_count'])))
    workload = settings.get('workload')
    if workload:
        setting_rows.append(('Candidate-study simulations requested', str(workload['candidate_simulations'])))
    if settings['assess_ivivc']:
        pair = settings.get('model_pair')
        model_rows = ([('In vitro IVIVC model', pair['in_vitro_model'] if pair else settings['model_name']),
                       ('In vivo IVIVC model', pair['in_vivo_model'] if pair else settings['model_name'])]
                      if settings['approach_id'] == 'approach2' else [('Time-mapping model', settings['model_name'])])
        setting_rows.extend([('IVIVC approach', settings['approach_id']), *model_rows,
                             ('Prediction method', settings['method']),
                             ('IVIVC interpolation', settings['interpolation']),
                             ('IVIVC initialization', initialization_description(settings)),
                             ('Additional random starts per fitted IVIVC model',
                              str(settings.get('ivivc_random_starts', 25))),
                             ('Propagation draws per fitted IVIVC', str(settings['interval_draws']))])
        if settings.get('target_normalization') is not None:
            transform = settings['target_normalization']
            setting_rows.append(('Fixed target response transformation',
                                 'Analyzed response = ' + _number(transform['slope']) +
                                 ' × supplied response + ' + _number(transform['intercept'])))
    fit_rows, outputs = _ivivc_sections(result)
    labels = {SIDE_LABELS[side] for side in settings['active_sides']}
    result_details = build_result_details(result, 'combined')
    endpoint_inspection = build_combined_endpoint_inspection(result)
    for side, data in endpoint_inspection.items():
        setting_rows.extend([
            (SIDE_LABELS[side] + ' endpoint baseline time', _number(data['baseline_time'])),
            (SIDE_LABELS[side] + ' endpoint assessment horizon', _number(data['horizon'])),
        ])
    return dict(**result_details,
                result_context=build_result_context(result, 'combined', result_details['model_descriptions']),
                settings_rows=setting_rows, schedules=schedules,
                has_comparison=bool(compared), schedule_sections=_schedule_sections(result),
                schedule_timelines=build_combined_timelines(result, candidate_ids),
                comparison_overview=build_combined_comparison(result, endpoint_inspection=endpoint_inspection),
                candidate_specifications=_candidate_specifications(result),
                recovery_sections=_recovery_sections(result),
                endpoint_sections=_endpoint_sections(endpoint_inspection),
                assess_ivivc=settings['assess_ivivc'], ivivc_fit_rows=fit_rows, output_sections=outputs,
                source_previews=_combined_sources(result, source_summaries=source_summaries),
                existing_rows=[row for row in _existing_rows(result.analyzed_existing) if row['side'] in labels],
                warnings=list(result.warnings),
                is_approach1=settings.get('approach_id') == 'approach1',
                source_summaries=source_summaries or [], profile_summaries=profile_summaries or [])
