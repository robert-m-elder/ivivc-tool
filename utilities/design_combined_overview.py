"""Describe a completed Combined calculation from its retained records only.

These presentation records do not generate schedules, refit models, or infer
measurement counts from reference curves. Selected models remain identifiable
even when no complete candidate could be assessed.
"""
from __future__ import annotations

from .design_combined_map import completed_calculation_map
from .design_combined_initialization import initialization_description


_SIDES = ('in_vitro', 'in_vivo')
_LABELS = {'in_vitro': 'In vitro', 'in_vivo': 'In vivo'}
_MODES = {'prospective': 'New study', 'additions': 'Add to retained observations',
          'fixed': 'Retained observations only'}
_SWEEPS = {'matched': 'Matched counts', 'independent': 'Independent counts',
           'in_vitro': 'Vary in vitro counts only', 'in_vivo': 'Vary in vivo counts only'}


def _counts(values):
    return ', '.join(str(value) for value in sorted(set(values)))


def _model_rows(descriptions, purpose):
    rows = []
    for model in descriptions:
        role = model['role']
        if purpose == 'reference':
            selected = ('source model' in role.lower() or role.startswith('Generating-reference')
                        or 'fitted generating-reference' in role.lower())
        elif purpose == 'generation':
            selected = 'schedule-generation' in role.lower()
            role = role.replace('schedule-generation and recovery', 'schedule-generation')
        else:
            selected = 'recovery' in role.lower() or role.startswith('Assessed IVIVC')
            role = role.replace('schedule-generation and recovery', 'recovery')
        if selected:
            rows.append(dict(role=role, label=model['label'], model_name=model['model_name']))
    return rows


def _retained_lines(result, sides):
    lines = []
    for side in sides:
        course = result.analyzed_existing.get(side)
        if course is None:
            lines.append(_LABELS[side] + ': no retained measurements.')
            continue
        count = len(course.time)
        noun = 'row' if count == 1 else 'rows'
        text = (f'{_LABELS[side]}: {count} retained data {noun}; responses and recorded '
                'precision stayed fixed on the analyzed scale.')
        precision = course.observation_uncertainty
        if precision is None or precision.replicate_counts is None:
            text += ' Independent replicate counts were not reported.'
        lines.append(text)
    return lines


def _design_lines(result, sides):
    settings = result.settings
    manifest = settings.get('candidate_manifest', {})
    lines = []
    if manifest:
        lines.append(f"Requested allocations: {manifest['systematic_candidate_count']} systematic; "
                     f"{manifest['named_candidate_count']} from named designs.")
        sweep = next((spec for spec in manifest['specifications']
                      if spec['origin'] == 'systematic'), None)
        if sweep is not None:
            lines.append('Systematic sweep: ' + _SWEEPS[sweep['sweep_mode']] + '.')
    variants = manifest.get('variants', {}).values()
    for side in sides:
        mode = result.source_details[side]['mode']
        parts = [_MODES[mode]]
        if mode != 'fixed':
            allocations = [variant['allocation'][side] for variant in variants
                           if side in variant['allocation']]
            numbers = [item['number_of_times'] for item in allocations
                       if item['number_of_times'] is not None]
            manual = any(row['side'] == side and row['kind'] == 'manual' and len(row.get('times', ()))
                         for row in result.generation_outcomes)
            if numbers:
                parts.append('requested generated schedules with N = ' + _counts(numbers))
            if manual:
                parts.append('entered schedules')
            if numbers or manual:
                replicates = [item['replicates'] for item in allocations if item['replicates'] is not None]
                if replicates:
                    parts.append('n = ' + _counts(replicates) + ' independent replicates per proposed time')
            else:
                parts.append('no proposed measurements')
            requirements = settings.get('sampling', {}).get(side, {}).get('requirements', ())
            if requirements:
                noun = 'requirement' if len(requirements) == 1 else 'requirements'
                parts.append(f'{len(requirements)} timing {noun}')
        lines.append(_LABELS[side] + ': ' + '; '.join(parts) + '.')
    if settings.get('generated_sides'):
        lines.append('Generated N counts new distinct times, including a proposed zero when present; '
                     'retained times are separate. Generation uses a local curve-recovery criterion.')
    return lines


def completed_combined_overview(result, descriptions, context):
    """Return the six labeled parts of the calculation used for these results."""
    settings = result.settings
    sides = tuple(side for side in _SIDES if side in settings['active_sides'])
    assessed = result.comparison is not None and bool(result.comparison.results)
    purpose = [context['narrative'][1]]
    if not assessed:
        purpose.append('Selected assessments: ' + dict(context['choices'])['Assessments'] + '.')
    reference = [context['narrative'][0]]
    for side in sides:
        if result.source_details[side].get('reference_update') == 'reweight_prior':
            reference.append(_LABELS[side] + ': retained observations updated the separate prior '
                             'reference weights once.')
    analysis = [('Selected models for fitting within each assessed study.' if assessed else
                 'No study analyses ran; the selected models are listed below.')]
    if settings['assess_ivivc']:
        analysis.append('IVIVC initialization: ' + initialization_description(settings) + '.')
    if settings.get('assess_target') and settings['assess_ivivc']:
        target = 'Independent target predictions use the same assessment target across designs.'
        if any(result.source_details[side]['source_kind'] == 'ivivc' for side in sides):
            target += ' Reference-building target data have a separate role.'
        analysis.append(target)
    calculated = [context['calculation']]
    if settings['recovery_models']:
        endpoints = ', '.join(item['label'] for item in settings.get('recovery_endpoints', ()))
        calculated.append('Selected recovery endpoints: ' + (endpoints or 'none') + '.')
    if assessed:
        calculated.append('Outcome availability and fit failures are reported with each assessment.')
    overview = dict(heading='Calculation used for these results', sections=[
        dict(key='purpose', label='Purpose', lines=purpose, models=[]),
        dict(key='expected_behavior', label='Expected behavior', lines=reference,
             models=_model_rows(descriptions, 'reference')),
        dict(key='retained_measurements', label='Retained measurements',
             lines=_retained_lines(result, sides), models=[]),
        dict(key='compared_designs', label='Compared designs', lines=_design_lines(result, sides),
             models=_model_rows(descriptions, 'generation')),
        dict(key='study_analysis', label='Analysis within each simulated study', lines=analysis,
             models=_model_rows(descriptions, 'analysis')),
        dict(key='calculated_results', label='Results calculated', lines=calculated, models=[]),
    ])
    overview['map'] = completed_calculation_map(result, overview)
    return overview
