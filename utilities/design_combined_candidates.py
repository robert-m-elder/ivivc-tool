"""Expand systematic and named Combined designs before preparing sources.

Systematic sweeps vary additional-time and replicate counts. Named rows keep
their own paired schedules and existing replicate-combination behavior. Both
paths retain explicit identities and provenance for previews and comparisons.
"""
from __future__ import annotations

from itertools import product
import math
import re

from .design_calibration import MAX_CANDIDATES, SIDES, _candidate_requests
from .design_combined_workload import MAX_EXPANDED_CANDIDATES
from .design_planning import PlanningInputError, _checked, _number


MAX_REPLICATE_CHOICES = 6
MAX_NEW_TIMES = 30
MAX_REPLICATES = 20
_SWEEP_MODES = ('matched', 'in_vitro', 'in_vivo', 'independent')


def _count_options(form, field, *, maximum, max_choices, label):
    tokens = re.split(r'[\s,]+', str(form.get(field, '3')).strip())
    if tokens == [''] or len(tokens) > max_choices:
        raise PlanningInputError(f'Enter one to {max_choices} {label} counts separated by commas or spaces.', field)
    counts = []
    try:
        for token in tokens:
            if not re.fullmatch(r'[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?', token):
                raise ValueError
            value = float(token)
            if not math.isfinite(value) or not value.is_integer() or not 1 <= value <= maximum:
                raise ValueError
            counts.append(int(value))
    except (ValueError, TypeError, OverflowError) as error:
        raise PlanningInputError(f'Use whole {label} counts from 1 to {maximum}.', field) from error
    if len(counts) != len(set(counts)):
        raise PlanningInputError(f'Enter each {label} count once.', field)
    return counts


def _replicate_options(form, field):
    return _count_options(form, field, maximum=MAX_REPLICATES,
                          max_choices=MAX_REPLICATE_CHOICES, label='replicate')


def _sweep_mode(form, sides):
    if not _checked(form, 'combined_sweep_enabled'):
        return None
    mode = form.get('combined_sweep_mode', 'matched')
    if mode not in _SWEEP_MODES:
        raise PlanningInputError('Choose matched counts, one varied environment, or independent sweeps.',
                                 'combined_sweep_mode')
    if not sides or (mode in SIDES and mode not in sides):
        raise PlanningInputError('The selected sweep needs new measurements in its varied environment.',
                                 'combined_sweep_mode')
    return mode


def discover_generated_sides(form, candidate_sides):
    """Find generation inputs without reading source or assessment controls."""
    sides = tuple(side for side in SIDES if side in candidate_sides)
    if _sweep_mode(form, sides) is not None:
        # The held companion allocation is generated too; it is not retained
        # data merely because its N and n stay constant across candidates.
        return sides
    return tuple(side for side in sides if any(
        f'combined_candidate_{index}_name' in form and
        form.get(f'combined_candidate_{index}_{side}_kind', 'manual') == 'generated'
        for index in range(MAX_CANDIDATES)))


def _check_count(count):
    if count > MAX_EXPANDED_CANDIDATES:
        raise PlanningInputError(
            f'Use at most {MAX_EXPANDED_CANDIDATES} expanded candidates. Reduce the sweep or named replicate choices.',
            'combined-candidates')


def _systematic_candidates(form, settings):
    sides = tuple(side for side in SIDES if side in settings['candidate_sides'])
    mode = _sweep_mode(form, sides)
    if mode is None:
        return [], [], {}
    options, prefixes = {}, {}
    shared = None
    for side in sides:
        prefix = ('combined_sweep_' if mode == 'matched' or mode == side
                  else f'combined_sweep_{side}_')
        if prefix == 'combined_sweep_' and shared is not None:
            times, replicates = shared
        else:
            times = _count_options(form, prefix + 'number_of_times', maximum=MAX_NEW_TIMES,
                                   max_choices=MAX_NEW_TIMES, label='additional-time')
            replicates = _count_options(form, prefix + 'replicates', maximum=MAX_REPLICATES,
                                        max_choices=MAX_REPLICATES, label='replicate')
            if prefix == 'combined_sweep_':
                shared = times, replicates
        if mode in SIDES and side != mode:
            for suffix, values in (('number_of_times', times), ('replicates', replicates)):
                if len(values) != 1:
                    raise PlanningInputError('Use one count for the held environment, or choose independent sweeps.',
                                             prefix + suffix)
        options[side] = times, replicates
        prefixes[side] = prefix
    count = (len(shared[0]) * len(shared[1]) if mode == 'matched' else
             math.prod(len(times) * len(reps) for times, reps in options.values()))
    _check_count(count)
    if mode == 'matched':
        combinations = (dict.fromkeys(sides, pair) for pair in product(*shared))
    else:
        combinations = (dict(zip(sides, values)) for values in product(
            *(product(*options[side]) for side in sides)))
    prepared = tuple(side for side in sides
                     if settings['varied_environment'] in (side, 'both'))
    expanded, variants = [], {}
    for combination in combinations:
        allocation = {side: dict(number_of_times=value[0], replicates=value[1])
                      for side, value in combination.items()}
        name = 'Systematic [' + '; '.join(
            f'{side.replace("_", " ")} N={n_times}, n={n_reps}'
            for side, (n_times, n_reps) in combination.items()) + ']'
        identity = 's_' + mode + ''.join(
            f'_{side.removeprefix("in_")}{n_times}x{n_reps}'
            for side, (n_times, n_reps) in combination.items())
        requests = {side: dict(kind='generated', **allocation[side], field=prefixes[side])
                    for side in prepared}
        expanded.append(dict(index=-1, name=name, variant_id=identity, sides=requests))
        variants[name] = dict(
            variant_id=identity, specification_index=-1, specification_name='Systematic sweep',
            combination_mode=mode, replicate_counts={side: pair[1] for side, pair in combination.items()},
            is_sweep=count > 1, origin='systematic', sweep_id='systematic', sweep_mode=mode,
            allocation=allocation,
            shared_coordinates=(dict(number_of_times=combination[sides[0]][0],
                                     replicates=combination[sides[0]][1]) if mode == 'matched' else None))
    specification = dict(index=-1, name='Systematic sweep', origin='systematic',
        combination_mode=mode, sweep_mode=mode, sweep_id='systematic', variant_count=count,
        time_options={side: list(values[0]) for side, values in options.items()},
        replicate_options={side: list(values[1]) for side, values in options.items()})
    return expanded, [specification], variants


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


def _named_candidates(form, canonical, settings):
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
    rows = _candidate_requests(scalar_form, settings, generation_only=True,
                               max_times=MAX_NEW_TIMES, max_replicates=MAX_REPLICATES)
    expanded, specifications, variants = [], [], {}
    for row in rows:
        options = row_options[row['index']]
        field = f'combined_candidate_{row["index"]}_replicate_combinations'
        mode = form.get(field, 'corresponding') if sum(len(axis) > 1 for axis in options.values()) > 1 else 'corresponding'
        if mode not in ('corresponding', 'all'):
            raise PlanningInputError('Choose corresponding replicate counts or all combinations.', field)
        allocations = _allocations(options, mode, field)
        _check_count(len(expanded) + len(allocations))
        sweep = len(allocations) > 1
        specifications.append(dict(index=row['index'], name=row['name'], origin='named', combination_mode=mode,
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
            allocation = {}
            for side, replicate_count in counts.items():
                prefix = f'combined_candidate_{row["index"]}_{side}_'
                generated = form.get(prefix + 'kind', 'manual') == 'generated'
                allocation[side] = dict(replicates=replicate_count, number_of_times=(
                    _number(form, prefix + 'number_of_times', 3, integer=True, minimum=1, maximum=MAX_NEW_TIMES)
                    if generated else None))
            variants[name] = dict(variant_id=variant_id, specification_index=row['index'],
                specification_name=row['name'], combination_mode=mode,
                replicate_counts=counts, is_sweep=sweep, origin='named',
                sweep_mode=None, sweep_id=None, allocation=allocation, shared_coordinates=None)
    return expanded, specifications, variants


def expand_combined_candidates(form, canonical, settings):
    """Return explicit requests and provenance shared by preview and comparison.

    ``candidate_sides`` includes all selected environments with new measurements,
    even a manual-only companion omitted from generation preview preparation.
    Its counts still define identity, but its manual times remain unparsed.
    """
    expanded, specifications, variants = _systematic_candidates(form, settings)
    systematic_count = len(expanded)
    named = any(re.fullmatch(r'combined_candidate_\d+_name', key) for key in form)
    rows, named_specs, named_variants = _named_candidates(form, canonical, settings) if named else ([], [], {})
    _check_count(systematic_count + len(rows))
    for name, variant in named_variants.items():
        if name in variants:
            raise PlanningInputError('A named candidate duplicates a generated sweep name. Use a different name.',
                                     f'combined_candidate_{variant["specification_index"]}_name')
    if not expanded and not rows:
        raise PlanningInputError('Enable a systematic sweep or add a named candidate.', 'combined-candidates')
    expanded.extend(rows)
    specifications.extend(named_specs)
    variants.update(named_variants)
    return expanded, dict(
        specification_count=len(specifications), named_specification_count=len(named_specs),
        candidate_count=len(expanded), systematic_candidate_count=systematic_count,
        named_candidate_count=len(rows), specifications=specifications, variants=variants)
