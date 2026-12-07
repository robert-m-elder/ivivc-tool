"""Read one design-app IVIVC selection, preserving legacy single-model forms."""
from __future__ import annotations

from ivivc_core import Approach2ModelPair, parse_selection

from .design_planning import PlanningInputError


def design_model_selection(form, prefix, approach, *, default, pair_prefix=None):
    """Return a canonical selection and its registered model identity.

    Approach 2 accepts ``<prefix>_in_vitro_model`` and
    ``<prefix>_in_vivo_model`` together. They supersede the legacy common-model
    field, which can be stale after an interface change. With neither field,
    ``<prefix>_model`` retains its existing meaning. Inactive component fields
    are ignored for other approaches. A partially specified pair is an error.
    ``pair_prefix`` distinguishes calibration IVIVC controls from the existing
    per-environment source-model fields.
    """
    if approach == 'approach3':
        return approach, None
    field = f'{prefix}_model'
    pair_prefix = pair_prefix or prefix
    fields = [f'{pair_prefix}_{side}_model' for side in ('in_vitro', 'in_vivo')]
    if approach == 'approach2' and any(key in form for key in fields):
        names = []
        for side, key in zip(('in vitro', 'in vivo'), fields):
            name = form.get(key, '')
            try:
                # Validate each field separately for accurate UI error targets.
                parse_selection(Approach2ModelPair(name, name).key)
            except (KeyError, ValueError, TypeError) as error:
                raise PlanningInputError(f'Select a registered {side} calibration model.', key) from error
            names.append(name)
        pair = Approach2ModelPair(*names)
        return pair.key, pair
    name = form.get(field, default)
    try:
        # Reject embedded pair tokens in the historical single-model field.
        if not isinstance(name, str) or '|' in name or ':' in name:
            raise ValueError('Use one model key.')
        selection = f'{approach}:{name}'
        _, identity = parse_selection(selection)
    except (KeyError, ValueError, TypeError) as error:
        raise PlanningInputError('Select a model registered for this IVIVC approach.', field) from error
    return identity.key if isinstance(identity, Approach2ModelPair) else selection, identity
