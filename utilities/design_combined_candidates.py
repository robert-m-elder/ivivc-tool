"""Expand explicit Combined replicate choices before preparing any sources.

Each named row keeps its in vitro/in vivo schedules together. Only the
replicate counts within that row are paired or crossed; different named rows
are never combined automatically. Expanded requests retain the original input
coordinates and carry a separate identity for preview and copy operations.
"""
from __future__ import annotations

from itertools import product
import math
import re

from .design_calibration import MAX_CANDIDATES, SIDES, _candidate_requests
from .design_planning import PlanningInputError


MAX_REPLICATE_CHOICES = 6
MAX_EXPANDED_CANDIDATES = 24


def _replicate_options(form, field):
    tokens = re.split(r'[\s,]+', str(form.get(field, '3')).strip())
    if not tokens or tokens == [''] or len(tokens) > MAX_REPLICATE_CHOICES:
        raise PlanningInputError('Enter one to six replicate counts separated by commas or spaces.', field)
    counts = []
    try:
        for token in tokens:
            if not re.fullmatch(r'[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?', token):
                raise ValueError
            value = float(token)
            if not math.isfinite(value) or not value.is_integer() or not 1 <= value <= 100:
                raise ValueError
            counts.append(int(value))
    except (ValueError, TypeError, OverflowError) as error:
        raise PlanningInputError('Use whole replicate counts from 1 to 100.', field) from error
    if len(counts) != len(set(counts)):
        raise PlanningInputError('Enter each replicate count once.', field)
    return counts


def _allocations(options, mode, field):
    axes = list(options.values())
    if mode == 'all':
        return list(product(*axes))
    length = max(map(len, axes), default=1)
    if any(len(axis) not in (1, length) for axis in axes):
        raise PlanningInputError('Corresponding replicate lists must have equal lengths, '
                                 'or one environment must use a single count.', field)
    return [tuple(axis[0] if len(axis) == 1 else axis[index] for axis in axes)
            for index in range(length)]


def expand_combined_candidates(form, canonical, settings):
    """Return explicit requests and a manifest shared by preview and comparison.

    ``candidate_sides`` lists all selected environments receiving new
    measurements, including a manual-only companion omitted from generation
    preview preparation. Its replicate axes still define candidate identity;
    its source inputs and schedule text are not validated by that preview.
    """
    sides = tuple(side for side in SIDES if side in settings['candidate_sides'])
    scalar_form = dict(canonical)
    row_options = {}
    for index in range(MAX_CANDIDATES):
        prefix = f'combined_candidate_{index}_'
        if prefix + 'name' not in form:
            continue
        options = {}
        for side in sides:
            field = prefix + side + '_replicates'
            counts = _replicate_options(form, field)
            if (len(counts) > 1 and form.get(f'combined_{side}_mode', 'prospective') == 'additions'
                    and form.get(prefix + side + '_kind', 'manual') == 'manual'
                    and not str(form.get(prefix + side + '_times', '')).strip()):
                raise PlanningInputError('Replicate sweeps require proposed measurements. '
                                         'Use one count for a candidate with no additions.', field)
            options[side] = counts
            scalar_form['cal_' + field[len('combined_'):]] = counts[0]
        row_options[index] = options

    # Preserve the shared limits and validation for row names and the schedule
    # sides actually being prepared. Neither incoming form is modified.
    rows = _candidate_requests(scalar_form, settings, generation_only=True)
    expanded, specifications, variants = [], [], {}
    for row in rows:
        options = row_options[row['index']]
        field = f'combined_candidate_{row["index"]}_replicate_combinations'
        mode = form.get(field, 'corresponding') if sum(len(axis) > 1 for axis in options.values()) > 1 else 'corresponding'
        if mode not in ('corresponding', 'all'):
            raise PlanningInputError('Choose corresponding replicate counts or all combinations.', field)
        allocations = _allocations(options, mode, field)
        if len(expanded) + len(allocations) > MAX_EXPANDED_CANDIDATES:
            raise PlanningInputError('Use at most 24 expanded candidates. Reduce the replicate choices '
                                     'or use corresponding counts.', 'combined-candidates')
        sweep = len(allocations) > 1
        specifications.append(dict(index=row['index'], name=row['name'], combination_mode=mode,
                                   replicate_options={side: list(axis) for side, axis in options.items()},
                                   variant_count=len(allocations)))
        for allocation in allocations:
            counts = dict(zip(options, allocation))
            suffix = ', '.join(f'{side.replace("_", " ")} n={count}' for side, count in counts.items())
            name = f'{row["name"]} [{suffix}]' if sweep else row['name']
            if name in variants:
                raise PlanningInputError('An expanded candidate name duplicates another candidate. '
                                         'Use a different specification name.',
                                         f'combined_candidate_{row["index"]}_name')
            variant_id = f'c{row["index"]}' + ''.join(
                f'_{side.removeprefix("in_")}{count}' for side, count in counts.items())
            if not counts:
                variant_id += '_fixed'
            requests = {}
            for side, request in row['sides'].items():
                requests[side] = dict(request, replicates=counts[side])
                if 'times' in request:
                    requests[side]['times'] = request['times'].copy()
            expanded.append(dict(row, name=name, variant_id=variant_id, sides=requests))
            variants[name] = dict(variant_id=variant_id, specification_index=row['index'],
                specification_name=row['name'], combination_mode=mode,
                replicate_counts=counts, is_sweep=sweep)
    return expanded, dict(specification_count=len(rows), candidate_count=len(expanded),
                          specifications=specifications, variants=variants)
