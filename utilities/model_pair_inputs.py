"""Validate explicit browser model selections and preserve their editable state."""

from itertools import zip_longest

from ivivc_core.selections import Approach2ModelPair, parse_selection
from models import approaches, models
from utilities.model_display import describe_model_selection


def parse_model_selections(form):
    """Combine checkboxes and ordered rows without generating other pairs.

    ``form`` only needs the usual ``getlist`` interface. Duplicate selections
    are informational and are evaluated once; incomplete or invalid active
    rows block submission. Inactive controls retain their submitted values but
    contribute neither selections nor validation errors.
    """
    errors, selected_approaches, selected_models = [], [], []
    for approach in form.getlist('approaches'):
        if approach not in approaches:
            errors.append({'message': 'Select a valid analysis approach.', 'field_id': 'approaches-group'})
        elif approach not in selected_approaches:
            selected_approaches.append(approach)
    if not selected_approaches and not errors:
        errors.append({'message': 'Select at least one analysis approach.', 'field_id': 'approaches-group'})

    rows = [dict(index=index, in_vitro_model=vitro, in_vivo_model=vivo, duplicate_message='')
            for index, (vitro, vivo) in enumerate(zip_longest(
                form.getlist('approach2_in_vitro_model'),
                form.getlist('approach2_in_vivo_model'), fillvalue=''), start=1)]
    checkbox_values = []
    for value in form.getlist('models'):
        # Older callers can submit an explicit pair through the models field.
        # Restore mixed tokens as editable rows and identical aliases as their
        # existing checkbox, so an unrelated form error cannot drop them.
        approach, _, token = value.partition(':')
        names = token.split('|')
        if approach == 'approach2' and len(names) == 2:
            if names[0] != names[1] or not names[0]:
                if not any([row['in_vitro_model'], row['in_vivo_model']] == names for row in rows):
                    rows.append(dict(index=len(rows) + 1, in_vitro_model=names[0],
                                     in_vivo_model=names[1], duplicate_message=''))
                continue
            value = 'approach2:' + names[0]
        checkbox_values.append(value)

    seen = set()
    for value in checkbox_values:
        approach = value.partition(':')[0]
        if approach in approaches and approach not in selected_approaches:
            continue
        try:
            approach, selection = parse_selection(value)
        except (KeyError, TypeError, ValueError):
            errors.append({
                'message': 'Choose an available model for ' + approaches.get(approach, {}).get('display_name', 'the selected approach') + '.',
                'field_id': approach + '-models' if approach in approaches else 'approaches-group',
            })
            continue
        if approach == 'approach3':
            continue  # Its mapping placeholder is added by the existing route.
        key = selection.key if isinstance(selection, Approach2ModelPair) else value
        if key not in seen:
            selected_models.append(key)
            seen.add(key)

    if 'approach2' in selected_approaches:
        for row in rows:
            invalid = False
            for source, role in (('in_vitro', 'in vitro'), ('in_vivo', 'in vivo')):
                value = row[source + '_model']
                field_id = f"approach2-pair-{row['index']}-" + source.replace('_', '-')
                if not value:
                    message = f"Choose an {role} model for pair {row['index']}, or remove this row."
                else:
                    try:
                        # Validate each field independently for precise error
                        # targets; separator characters cannot smuggle a pair
                        # into a single component selector.
                        component = Approach2ModelPair(value, value)
                        parse_selection(component.key)
                        continue
                    except (KeyError, TypeError, ValueError):
                        message = f"Choose an available {role} model for pair {row['index']}."
                errors.append({'message': message, 'field_id': field_id})
                invalid = True
            if invalid:
                continue
            pair = Approach2ModelPair(row['in_vitro_model'], row['in_vivo_model'])
            if pair.key in seen:
                row['duplicate_message'] = 'This pair is already selected and will be evaluated once.'
            else:
                selected_models.append(pair.key)
                seen.add(pair.key)

    for approach in selected_approaches:
        if approach == 'approach3' or any(key.startswith(approach + ':') for key in selected_models):
            continue
        if any(error['field_id'].startswith(approach + '-') for error in errors):
            continue
        errors.append({
            'message': ('Select a same-model checkbox or add a complete model pair for Approach 2.'
                        if approach == 'approach2' else 'Select at least one model for Approach 1.'),
            'field_id': approach + '-models',
        })

    preview = []
    for key in selected_models:
        if not key.startswith('approach2:'):
            continue
        display = describe_model_selection(key, models)
        preview.append(dict(key=key,
                            in_vitro_model=display['in_vitro']['model_name'],
                            in_vivo_model=display['in_vivo']['model_name'],
                            in_vitro_label=display['in_vitro']['label'],
                            in_vivo_label=display['in_vivo']['label']))
    return dict(selected_approaches=selected_approaches, selected_models=selected_models,
                checkbox_selected_models=checkbox_values, approach2_pair_rows=rows,
                approach2_pair_preview=preview, errors=errors)
