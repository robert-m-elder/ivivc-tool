"""Analysis-local composition of independent Approach 2 profile fits."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

from .fitting import fit_profile
from .component_fit_cache import fit_component
from .selections import Approach2ModelPair
from .types import IVIVCModelFit, ProfileFit, TimeCourse


def make_pair_fitter(
    in_vitro: TimeCourse,
    in_vivo: TimeCourse,
    *,
    selected_metrics: Sequence[str],
    analysis_config: Mapping[str, object] | None = None,
    config_defaults: Mapping[str, object] | None = None,
    profile_fitter: Callable[..., ProfileFit] = fit_profile,
    calculate_tau: bool = True,
) -> Callable[[Approach2ModelPair], IVIVCModelFit]:
    """Bind two profiles/settings and return a fitter for validated model pairs.

    Construct this helper once per analysis. Inputs must remain unchanged while
    it is used. Both successful fits and failed attempts are reused by
    environment/model. Results that share a
    component reference the same ``ProfileFit`` instance.
    A surrounding ``reuse_component_fits`` scope can additionally reuse exact
    deterministic component fits across analyses, returning independent copies.
    Ordinary callers have no cross-analysis reuse.

    ``calculate_tau=False`` omits only derived time constants and their sampled
    uncertainty. The default retains them for callers that may use tau rescaling.

    Registry eligibility is checked by the caller's selection parser. Passing
    the caller's profile fitter preserves the API and legacy adapter test seams
    without duplicating the composition logic.
    """
    profiles = {'in_vitro': in_vitro, 'in_vivo': in_vivo}
    options = {
        'selected_metrics': tuple(selected_metrics),
        'analysis_config': None if analysis_config is None else dict(analysis_config),
        'config_defaults': None if config_defaults is None else dict(config_defaults),
        'approach_id': 'approach2',
        'calculate_tau': calculate_tau,
    }
    outcomes: dict[tuple[str, str], ProfileFit | Exception] = {}

    def component(environment: str, model_name: str) -> ProfileFit:
        key = (environment, model_name)
        if key not in outcomes:
            profile = profiles[environment]
            uncertainty_options = (
                {} if profile.observation_uncertainty is None else
                {'observation_uncertainty': profile.observation_uncertainty}
            )
            try:
                fit = fit_component(
                    profile_fitter, environment, profile, model_name=model_name,
                    **options, **uncertainty_options,
                )
                if fit.model_name != model_name:
                    raise ValueError(
                        f'The profile fitter returned model {fit.model_name!r}, '
                        f'but {model_name!r} was requested.'
                    )
                outcomes[key] = fit
            except Exception as exception:
                outcomes[key] = exception
        outcome = outcomes[key]
        if isinstance(outcome, Exception):
            raise RuntimeError(
                f'Approach 2 {environment.replace("_", " ")} model '
                f'{model_name!r} could not be fitted: {outcome}'
            ) from outcome
        return outcome

    def fit_pair(pair: Approach2ModelPair) -> IVIVCModelFit:
        return IVIVCModelFit(
            approach_id='approach2',
            in_vitro_fit=component('in_vitro', pair.in_vitro_model),
            in_vivo_fit=component('in_vivo', pair.in_vivo_model),
        )

    return fit_pair
