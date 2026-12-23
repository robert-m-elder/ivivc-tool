"""Join Combined sampling effort and separate outcomes without refitting."""

from __future__ import annotations

import math

from .design_calibration_results import SIDE_LABELS, _quantity_labels
from .design_combined_endpoints import build_combined_endpoint_inspection
from .design_endpoints import endpoint_definitions
from .design_planning_results import _number


_RECOVERY_METRICS = (
    ('integrated_rmse', 'Median integrated RMSE'),
    ('normalized_integrated_rmse', 'Median normalized integrated RMSE'),
    ('maximum_absolute_error', 'Median maximum absolute error'),
    ('mean_curve_interval_width', 'Median curve-interval width'),
)
_RECOVERY_AXIS_LABELS = {
    'integrated_rmse': 'Median IRMSE',
    'normalized_integrated_rmse': 'Median normalized IRMSE',
    'maximum_absolute_error': 'Median max. absolute error',
    'mean_curve_interval_width': 'Median interval width',
}
_IVIVC_METRICS = (
    ('median_interval_width', 'Median interval width', 'width_study_count', 'studies'),
    ('rmse', 'RMSE', 'error_counts', 'estimate/truth pairs'),
)
_WIDTH_DESCRIPTION = ('Mean of usable interval widths within each study, then median across studies. '
                      'Studies without usable widths are unavailable; read study and evaluation-point counts together.')


def _metric(value, count, total):
    """Keep unavailable values null in JSON and retain the actual denominator."""
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        value = None
    if value is not None and not math.isfinite(value):
        value = None
    return dict(value=value, display=_number(value), count=int(count), total=int(total))


def _output_quantity(output, method, summaries):
    for summary in summaries.values():
        item = summary.get('ivivc', {}).get(output)
        if item is not None:
            return item['quantity']
    # All schedules can be unavailable. Labels still describe the requested
    # output; this fallback does not create an estimate or assumed truth.
    if method == 'value_ratio':
        return 'value_ratio' if output == 'relationship' else 'in_vivo_response'
    if output == 'relationship' and method == 'tau_ratio':
        return 'time_constant_ratio'
    return 'in_vivo_time'


def _definitions(settings, summaries):
    metrics, groups = [], []
    for side in settings['recovery_models']:
        group = 'recovery.' + side
        group_label = SIDE_LABELS[side] + ' curve recovery'
        keys = []
        for name, label in _RECOVERY_METRICS:
            key = group + '.' + name
            keys.append(key)
            quantity_label = ('Fraction of reference response scale' if name == 'normalized_integrated_rmse'
                              else SIDE_LABELS[side] + ' response (analyzed scale)')
            metrics.append(dict(key=key, label=group_label + ' — ' + label,
                                short_label=label, axis_label=_RECOVERY_AXIS_LABELS[name], group=group,
                                quantity_label=quantity_label,
                                denominator='studies'))
        groups.append(dict(key=group, label=group_label, metric_keys=keys))
        endpoint_keys = []
        endpoint_group = group + '.endpoints'
        for index, definition in enumerate(endpoint_definitions(settings)):
            label = definition['label']
            for name, metric_label, denominator in (
                ('time', 'Median ' + label + ' time', 'studies with valid endpoint outcomes'),
                ('absolute_time_error', 'Median ' + label + ' absolute time error',
                 'finite true–recovered pairs'),
            ):
                key = group + f'.endpoint-{index}.' + name
                endpoint_keys.append(key)
                metrics.append(dict(key=key, label=SIDE_LABELS[side] + ' — ' + metric_label,
                                    short_label=metric_label,
                                    axis_label=('Median ' + label + ' time' if name == 'time' else
                                                'Median |' + label + ' error|'),
                                    group=endpoint_group,
                                    quantity_label=SIDE_LABELS[side] + ' time units',
                                    denominator=denominator))
        if endpoint_keys:
            groups.append(dict(key=endpoint_group, label=SIDE_LABELS[side] + ' recovery endpoints',
                               metric_keys=endpoint_keys))
    if settings['assess_ivivc']:
        for output, selected, label in (
            ('relationship', settings['relationship'], 'IVIVC relationship'),
            ('prediction', settings['assess_target'], 'Independent target predictions'),
        ):
            if not selected:
                continue
            group, keys = 'ivivc.' + output, []
            quantity = _output_quantity(output, settings['method'], summaries)
            quantity_label, _ = _quantity_labels(quantity, output, settings['method'])
            for name, metric_label, _, denominator in _IVIVC_METRICS:
                key = group + '.' + name
                keys.append(key)
                metrics.append(dict(key=key, label=label + ' — ' + metric_label,
                                    short_label=metric_label, axis_label=metric_label, group=group,
                                    quantity_label=quantity_label, denominator=denominator))
                if name == 'median_interval_width':
                    metrics[-1]['summary_description'] = _WIDTH_DESCRIPTION
            groups.append(dict(key=group, label=label, metric_keys=keys))
    return metrics, groups


def _candidate_metrics(candidate, summary, settings, endpoints):
    values = {}
    for side in settings['recovery_models']:
        item = summary.get('recovery', {}).get(side, {})
        total = item.get('n_trials', candidate.n_simulations)
        for name, _ in _RECOVERY_METRICS:
            metric = item.get('metrics', {}).get(name, {})
            values['recovery.' + side + '.' + name] = _metric(
                metric.get('median'), metric.get('n_available', 0), total)
        side_endpoints = endpoints.get(side, {}).get('endpoints', [])
        for index, _ in enumerate(endpoint_definitions(settings)):
            endpoint = side_endpoints[index] if index < len(side_endpoints) else {}
            recovered, paired = endpoint.get('recovered', {}), endpoint.get('paired', {})
            quantiles = recovered.get('quantiles', [])
            median = quantiles[1] if len(quantiles) == 3 else {}
            endpoint_total = endpoint.get('n_simulations', total)
            prefix = 'recovery.' + side + f'.endpoint-{index}.'
            time = _metric(median.get('value'), recovered.get('n_valid', 0), endpoint_total)
            time['status'] = median.get('status', 'unavailable')
            if time['status'] == 'beyond_horizon':
                time['display'] = 'Beyond horizon'
            values[prefix + 'time'] = time
            values[prefix + 'absolute_time_error'] = _metric(
                paired.get('median_absolute_error'), paired.get('n_finite', 0), endpoint_total)
    if settings['assess_ivivc']:
        for output, selected in (('relationship', settings['relationship']),
                                 ('prediction', settings['assess_target'])):
            if not selected:
                continue
            item = summary.get('ivivc', {}).get(output, {})
            total = candidate.n_simulations * len(item.get('coordinate', ()))
            for name, _, count_key, _ in _IVIVC_METRICS:
                if name == 'median_interval_width':
                    metric = _metric(item.get(name), item.get(count_key, 0), candidate.n_simulations)
                    metric['interval_points'] = dict(count=int(sum(item.get('width_counts', ()))), total=total)
                    complete = item.get('complete_width_study_count')
                    metric['complete_studies'] = dict(count=None if complete is None else int(complete),
                                                      total=candidate.n_simulations)
                else:
                    metric = _metric(item.get(name), sum(item.get(count_key, ())), total)
                values['ivivc.' + output + '.' + name] = metric
    return values


def _default_metric_key(metrics, candidates):
    """Use one initial outcome for the rendered table and interactive views."""
    usable = [metric for metric in metrics if any(
        candidate['simulated'] and candidate['metrics'][metric['key']]['value'] is not None
        and candidate['metrics'][metric['key']]['count'] > 0 for candidate in candidates
    )]
    for metric in usable:
        if metric['key'].endswith(('.integrated_rmse', '.rmse')):
            return metric['key']
    return (usable or metrics)[0]['key'] if metrics else None


def _assessments(settings, metrics):
    """Describe which counts matter to each stored output, without recomputing it."""
    rows = {}
    for metric in metrics:
        key = metric['group']
        if key.startswith('recovery.'):
            side = key.split('.')[1]
            key = 'recovery.' + side
            label = SIDE_LABELS[side] + ' curve recovery'
            environments = [side]
            description = (f'{SIDE_LABELS[side]} curve recovery uses this environment\'s observations. '
                           'The other environment can affect whether a joint candidate is available, '
                           'but does not enter this recovery calculation.')
        else:
            prediction = key == 'ivivc.prediction'
            inverse = settings['method'] == 'observed_response_inverse'
            label = 'Independent target predictions' if prediction else 'IVIVC relationship'
            environments = ['in_vivo'] if inverse else ['in_vitro', 'in_vivo']
            if inverse:
                if prediction:
                    description = ('Maps the independent target\'s supplied responses through the fitted in vivo curve. '
                                   'Target response uncertainty and the in vivo fit determine the predicted times and intervals. ')
                else:
                    label = 'IVIVC: in vivo time at response levels'
                    description = ('Observed-response inverse mapping assesses in vivo times at the specified response levels. '
                                   'The fitted in vivo curve determines these times and intervals. ')
                description += ('The in vitro calibration fit does not enter this inverse calculation, '
                                'but in vitro sampling can still affect IVIVC fit availability.')
            elif prediction:
                description = ('Assesses predictions for the independent target using both calibration datasets. '
                               'The target inputs remain fixed across candidate designs.')
            else:
                quantity = {'value_ratio': 'in vivo / in vitro response ratio',
                            'tau_ratio': 'in vivo / in vitro time-constant ratio',
                            'time_mapping': 'mapping from in vitro time to in vivo time'}[settings['method']]
                description = f'Assesses the {quantity}. Both calibration datasets enter this output.'
        row = rows.setdefault(key, dict(key=key, label=label, environments=environments,
                                       description=description, metric_keys=[]))
        row['metric_keys'].append(metric['key'])
        metric['assessment_key'] = key
        if key == 'ivivc.relationship' and settings['method'] == 'observed_response_inverse':
            metric['label'] = label + ' — ' + metric['short_label']
            metric['comparison_label'] = label
    return list(rows.values())


def build_combined_comparison(result, *, endpoint_inspection=None):
    """Return JSON-safe candidate data in requested order, including exclusions.

    Recovery and IVIVC width medians count available studies. IVIVC RMSE pools
    point calculations. Widths also retain evaluation-point completeness. No
    metric is normalized, ranked, or combined with another assessment here.
    """
    settings = result.settings
    compared = {} if result.comparison is None else result.comparison.results
    summaries = {} if result.comparison is None else result.comparison.summaries
    if endpoint_inspection is None:
        endpoint_inspection = build_combined_endpoint_inspection(result)
    endpoint_candidates = {side: {candidate['name']: candidate
                                 for candidate in data['candidates']}
                           for side, data in endpoint_inspection.items()}
    environments = [dict(key=side, label=SIDE_LABELS[side]) for side in settings['active_sides']]
    metrics, groups = _definitions(settings, summaries)
    assessments = _assessments(settings, metrics)
    variants = settings.get('candidate_manifest', {}).get('variants') or {
        name: dict(variant_id='candidate-' + str(index))
        for index, name in enumerate(result.designs)
    }
    candidates = []
    for name, variant in variants.items():
        candidate = compared.get(name)
        simulated = candidate is not None
        effort, schedules = {}, {}
        design = result.designs.get(name)
        for environment in environments:
            side = environment['key']
            actual_model = None if design is None else getattr(design, side + '_observation_model')
            schedules[side] = (None if design is None else dict(
                times=[float(time) for time in getattr(design, side + '_times')],
                observation_model=None if actual_model is None else actual_model.to_metadata()))
            counts = None if candidate is None else candidate.sampling_counts[side]
            model = (None if counts is None or not counts.new_measurements else
                     getattr(result.designs[name], side + '_observation_model'))
            effort[side] = (None if counts is None else dict(
                measurements=int(counts.new_measurements),
                additional=int(counts.additional_distinct_times),
                repeated=int(counts.repeated_existing_times), total=int(counts.total_distinct_times),
                replicates=None if model is None else int(model.replicates_per_time)))
        problems = [dict(side=SIDE_LABELS[outcome['side']], status=outcome['status'],
                         message=outcome.get('message', ''))
                    for outcome in result.generation_outcomes
                    if outcome['candidate'] == name and outcome['status'] != 'available']
        endpoints = {side: candidates.get(name, {})
                     for side, candidates in endpoint_candidates.items()}
        values = (_candidate_metrics(candidate, summaries[name], settings, endpoints) if simulated else
                  {metric['key']: _metric(None, 0, 0) for metric in metrics})
        fits = None
        if simulated and settings['assess_ivivc']:
            fits = dict(count=int(candidate.ivivc.fit_success.sum()), total=int(candidate.n_simulations))
        candidates.append(dict(
            id=str(variant['variant_id']), display_id=f'D{len(candidates) + 1:02d}', name=name, simulated=simulated,
            origin=variant.get('origin', 'named'), sweep_mode=variant.get('sweep_mode'),
            sweep_id=variant.get('sweep_id'), allocation=variant.get('allocation'),
            shared_coordinates=variant.get('shared_coordinates'),
            specification_index=variant.get('specification_index'),
            specification_name=variant.get('specification_name', name),
            replicate_counts=variant.get('replicate_counts', {}),
            status='Simulated' if simulated else 'Not simulated', problems=problems,
            effort=effort, schedules=schedules, metrics=values, ivivc_fits=fits))
    return dict(environments=environments, metrics=metrics, groups=groups, assessments=assessments, candidates=candidates,
                default_metric_key=_default_metric_key(metrics, candidates),
                studies_per_candidate=(int(result.comparison.metadata['n_simulations'])
                                       if compared else None),
                specifications=settings.get('candidate_manifest', {}).get('specifications', []),
                workload=settings.get('workload'))
