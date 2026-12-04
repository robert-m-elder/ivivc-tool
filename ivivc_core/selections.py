"""Selection identities shared by the numerical API and its callers.

Approach 2 keys name an ordered in vitro/in vivo pair. The historical
``approach2:model`` spelling remains canonical when both models are identical;
mixed pairs use ``approach2:in_vitro_model|in_vivo_model``. A pair is not a
model-registry entry. Registry eligibility is checked when parsing a selection,
separately from the identity of an already constructed fit result.
"""

from __future__ import annotations

from dataclasses import dataclass

from .registry import get_approach_spec, get_model_spec


@dataclass(frozen=True)
class Approach2ModelPair:
    """Ordered model identifiers, without fitted values or registry lookups."""

    in_vitro_model: str
    in_vivo_model: str

    def __post_init__(self) -> None:
        for environment, name in (
            ('in vitro', self.in_vitro_model), ('in vivo', self.in_vivo_model),
        ):
            if not isinstance(name, str):
                raise TypeError(f'The {environment} model identifier must be a string.')
            if not name or name != name.strip() or ':' in name or '|' in name:
                raise ValueError(
                    f'Invalid {environment} model identifier: {name!r}; use a '
                    'nonempty model key without surrounding whitespace, ":", or "|".'
                )

    @property
    def is_same_model(self) -> bool:
        return self.in_vitro_model == self.in_vivo_model

    @property
    def key(self) -> str:
        """Canonical selection key, preserving historical same-model keys."""
        models = self.in_vitro_model
        if not self.is_same_model:
            models += f'|{self.in_vivo_model}'
        return f'approach2:{models}'


def _resolve_model_pair(
    *, model_name: str | None = None,
    model_pair: Approach2ModelPair | None = None,
) -> Approach2ModelPair:
    """Resolve numerical prediction arguments without selection eligibility checks.

    A legacy model name applies to both environments. If both forms are supplied,
    they must describe the same identical-model pair.
    """
    if model_pair is None:
        if model_name is None:
            raise ValueError('Supply model_name or model_pair for an Approach 2 prediction.')
        return Approach2ModelPair(model_name, model_name)
    if not isinstance(model_pair, Approach2ModelPair):
        raise TypeError('model_pair must be an Approach2ModelPair.')
    if model_name is not None and (
        not model_pair.is_same_model or model_name != model_pair.in_vitro_model
    ):
        raise ValueError('model_name conflicts with the supplied model_pair.')
    return model_pair


def validate_model_selection(approach_id: str, model_name: str | None) -> None:
    """Validate a single registered model for an approach."""
    get_approach_spec(approach_id)
    if approach_id == 'approach3':
        if model_name is not None:
            raise ValueError('Approach 3 does not accept a parametric model.')
        return
    if model_name is None:
        raise ValueError(f'{approach_id} requires a model name.')
    model_spec = get_model_spec(model_name)
    if approach_id not in model_spec.approaches:
        raise ValueError(
            f'Model {model_name!r} is not registered for {approach_id!r}.'
        )


def parse_selection(
    selection: str,
) -> tuple[str, str | Approach2ModelPair | None]:
    """Parse and validate a selection without fitting any models.

    The second item is a model name for Approach 1, a model pair for Approach 2,
    and ``None`` for Approach 3. Approach 2 accepts both the legacy single name
    and two names separated by ``|``, always in in vitro/in vivo order. Parsing
    a mixed pair does not imply that every prediction/presentation path supports
    it; those callers enforce their own availability rules.
    """
    if not isinstance(selection, str):
        raise TypeError('An IVIVC selection must be a string.')
    approach_id, separator, model_name = selection.partition(':')
    if separator and (not approach_id or not model_name):
        raise ValueError(f'Invalid IVIVC selection: {selection!r}')
    get_approach_spec(approach_id)
    if approach_id != 'approach2':
        model = model_name if separator else None
        validate_model_selection(approach_id, model)
        return approach_id, model

    if not separator:
        raise ValueError('approach2 requires a model name.')
    names = model_name.split('|')
    if len(names) == 1:
        pair = Approach2ModelPair(names[0], names[0])
    elif len(names) == 2:
        pair = Approach2ModelPair(*names)
    else:
        raise ValueError(
            f'Invalid Approach 2 model pair: {selection!r}; '
            'supply one model or two models separated by "|".'
        )
    for environment, name in (
        ('in vitro', pair.in_vitro_model), ('in vivo', pair.in_vivo_model),
    ):
        try:
            validate_model_selection(approach_id, name)
        except (KeyError, ValueError) as exception:
            raise type(exception)(
                f'Invalid {environment} model in Approach 2 selection: {exception}'
            ) from exception
    return approach_id, pair
