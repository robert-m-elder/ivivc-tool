"""Join Combined sampling effort and separate outcomes without recalculation."""

from __future__ import annotations

import math

from .design_calibration_results import SIDE_LABELS, _quantity_labels
from .design_planning_results import _number


_RECOVERY_METRICS = (
    ('integrated_rmse', 'Mean integrated RMSE'),
    ('normalized_integrated_rmse', 'Mean normalized integrated RMSE'),
    ('maximum_absolute_error', 'Mean maximum absolute error'),
    ('mean_curve_interval_width', 'Mean curve-interval width'),
)
_RECOVERY_AXIS_LABELS = {
    'integrated_rmse': 'Mean IRMSE',
    'normalized_integrated_rmse': 'Mean normalized IRMSE',
    'maximum_absolute_error': 'Mean max. absolute error',
    'mean_curve_interval_width': 'Mean interval width',
}
_IVIVC_METRICS = (
    ('mean_interval_width', 'Mean interval width', 'width_counts', 'interval points'),
    ('rmse', 'RMSE', 'error_counts', 'estimate/truth pairs'),
)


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
            groups.append(dict(key=group, label=label, metric_keys=keys))
    return metrics, groups


def _candidate_metrics(candidate, summary, settings):
    values = {}
    for side in settings['recovery_models']:
        item = summary.get('recovery', {}).get(side, {})
        total = item.get('n_trials', candidate.n_simulations)
        for name, _ in _RECOVERY_METRICS:
            metric = item.get('metrics', {}).get(name, {})
            values['recovery.' + side + '.' + name] = _metric(
                metric.get('mean'), metric.get('n_available', 0), total)
    if settings['assess_ivivc']:
        for output, selected in (('relationship', settings['relationship']),
                                 ('prediction', settings['assess_target'])):
            if not selected:
                continue
            item = summary.get('ivivc', {}).get(output, {})
            total = candidate.n_simulations * len(item.get('coordinate', ()))
            for name, _, count_key, _ in _IVIVC_METRICS:
                values['ivivc.' + output + '.' + name] = _metric(
                    item.get(name), sum(item.get(count_key, ())), total)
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


def build_combined_comparison(result):
    """Return JSON-safe candidate data in requested order, including exclusions.

    Recovery summaries count studies. IVIVC widths and errors pool the existing
    point calculations and retain their respective availability counts. No
    metric is normalized, ranked, or combined with another assessment here.
    """
    settings = result.settings
    compared = {} if result.comparison is None else result.comparison.results
    summaries = {} if result.comparison is None else result.comparison.summaries
    environments = [dict(key=side, label=SIDE_LABELS[side]) for side in settings['active_sides']]
    metrics, groups = _definitions(settings, summaries)
    variants = settings.get('candidate_manifest', {}).get('variants') or {
        name: dict(variant_id='candidate-' + str(index))
        for index, name in enumerate(result.designs)
    }
    candidates = []
    for name, variant in variants.items():
        candidate = compared.get(name)
        simulated = candidate is not None
        effort = {}
        for environment in environments:
            side = environment['key']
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
        values = (_candidate_metrics(candidate, summaries[name], settings) if simulated else
                  {metric['key']: _metric(None, 0, 0) for metric in metrics})
        fits = None
        if simulated and settings['assess_ivivc']:
            fits = dict(count=int(candidate.ivivc.fit_success.sum()), total=int(candidate.n_simulations))
        candidates.append(dict(
            id=str(variant['variant_id']), name=name, simulated=simulated,
            origin=variant.get('origin', 'named'), sweep_mode=variant.get('sweep_mode'),
            sweep_id=variant.get('sweep_id'), allocation=variant.get('allocation'),
            shared_coordinates=variant.get('shared_coordinates'),
            specification_index=variant.get('specification_index'),
            specification_name=variant.get('specification_name', name),
            replicate_counts=variant.get('replicate_counts', {}),
            status='Simulated' if simulated else 'Not simulated', problems=problems,
            effort=effort, metrics=values, ivivc_fits=fits))
    return dict(environments=environments, metrics=metrics, groups=groups, candidates=candidates,
                default_metric_key=_default_metric_key(metrics, candidates),
                studies_per_candidate=(int(result.comparison.metadata['n_simulations'])
                                       if compared else None),
                specifications=settings.get('candidate_manifest', {}).get('specifications', []),
                workload=settings.get('workload'))
