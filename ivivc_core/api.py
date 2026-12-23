"""High-level numerical API shared by the IVIVC and study-design modules.

The functions in this module compose the lower-level preprocessing, fitting,
prediction, and uncertainty primitives.  They do not create Plotly figures,
HTML, reports, or Flask-specific objects.  Inputs are assumed to have already
been preprocessed onto the scale on which the analysis should be performed.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from .future_observations import FutureCVUncertainty
from .extrapolation import annotate_prediction_domain
from .fitting import fit_profile
from .observations import ObservationUncertainty, ResolvedObservationUncertainty
from .pair_fitting import make_pair_fitter
from .prediction_inputs import prediction_uncertainty
from .predictions import (
    predict_direct_time_scaling,
    predict_direct_value_scaling,
    predict_inverse_response,
    predict_tau_ratio,
    predict_time_mapping,
    predict_value_ratio_with_uncertainty,
)
from .registry import get_approach_spec
from .selections import Approach2ModelPair, parse_selection, validate_model_selection
from .types import (
    AnalysisError,
    IVIVCAnalysis,
    IVIVCModelFit,
    PredictedTrajectory,
    PreparedIVIVCData,
    ProfileFit,
    ResultBatch,
    TimeCourse,
    TrajectoryEnsemble,
)
from .uncertainty import (
    deterministic_trajectory_ensemble,
    sample_inverse_response_trajectories,
    sample_tau_ratio_trajectories,
    sample_time_mapping_trajectories,
    sample_value_ratio_trajectories,
)


DEFAULT_PREDICTION_METHODS: Mapping[str, tuple[str, ...]] = MappingProxyType({
    'approach1': ('time_mapping',),
    'approach2': (
        'value_ratio',
        'tau_ratio',
        'observed_response_inverse',
    ),
    'approach3': (
        'value_scaling',
        'time_scaling',
    ),
})


def _as_string_tuple(values: Sequence[str] | str) -> tuple[str, ...]:
    if isinstance(values, str):
        return (values,)
    return tuple(values)


def _analysis_error(exception: BaseException) -> AnalysisError:
    return AnalysisError.from_exception(exception)


def _record_failure(
    errors: dict[str, AnalysisError],
    key: str,
    exception: BaseException,
    *,
    fail_fast: bool,
) -> None:
    if fail_fast:
        raise exception
    errors[key] = _analysis_error(exception)


def _resolved_prediction_methods(
    methods: Mapping[str, Sequence[str] | str] | None,
) -> dict[str, tuple[str, ...]]:
    if methods is None:
        return dict(DEFAULT_PREDICTION_METHODS)

    resolved: dict[str, tuple[str, ...]] = {}
    for approach_id, selected_methods in methods.items():
        get_approach_spec(approach_id)
        method_names = _as_string_tuple(selected_methods)
        allowed = DEFAULT_PREDICTION_METHODS[approach_id]
        unknown = [name for name in method_names if name not in allowed]
        if unknown:
            raise ValueError(
                f'Unsupported prediction method(s) for {approach_id}: '
                + ', '.join(repr(name) for name in unknown)
            )
        resolved[approach_id] = method_names
    return resolved


def _prediction_key(model_fit: IVIVCModelFit, method: str) -> str:
    return f'{model_fit.key}:{method}'


def _split_random_state(random_state: Any, count: int) -> list[Any]:
    if count < 1:
        return []
    if isinstance(random_state, (int, np.integer)):
        seed_sequence = np.random.SeedSequence(int(random_state))
        return [np.random.default_rng(seed) for seed in seed_sequence.spawn(count)]
    return [random_state] * count


def fit_time_course(
    time: ArrayLike,
    response: ArrayLike,
    *,
    model_names: Sequence[str] | str,
    selected_metrics: Sequence[str],
    analysis_config: Mapping[str, object] | None = None,
    approach_id: str | None = None,
    calculate_tau: bool = False,
    config_defaults: Mapping[str, object] | None = None,
    fail_fast: bool = False,
    observation_uncertainty: ObservationUncertainty | ResolvedObservationUncertainty | None = None,
) -> ResultBatch[ProfileFit]:
    """Fit one measured time course with one or more registered models.

    This is the primary entry point for an in vivo-only design-assessment
    workflow.  Models are fitted independently; by default one failed model is
    returned in ``errors`` without discarding the successful fits.
    Optional absolute SD/SEM must be on the same analyzed response scale.
    """
    fits: dict[str, ProfileFit] = {}
    errors: dict[str, AnalysisError] = {}
    uncertainty_options = (
        {} if observation_uncertainty is None
        else {'observation_uncertainty': observation_uncertainty}
    )

    for model_name in _as_string_tuple(model_names):
        try:
            if approach_id is not None:
                validate_model_selection(approach_id, model_name)
            fits[model_name] = fit_profile(
                time,
                response,
                model_name=model_name,
                selected_metrics=selected_metrics,
                analysis_config=analysis_config,
                approach_id=approach_id,
                calculate_tau=calculate_tau,
                config_defaults=config_defaults,
                **uncertainty_options,
            )
        except Exception as exception:
            _record_failure(
                errors,
                model_name,
                exception,
                fail_fast=fail_fast,
            )

    return ResultBatch(results=fits, errors=errors)


def _validate_calibration_uncertainty_transport(prepared_data: PreparedIVIVCData) -> None:
    """Do not silently fit without uncertainty retained only in provenance."""
    for name, source in prepared_data.preprocessing.sources.items():
        if source.observation_uncertainty is None:
            continue
        course = getattr(prepared_data, name, None) if name in ('in_vitro', 'in_vivo') else None
        if course is None or course.observation_uncertainty is None:
            raise ValueError(
                f'Calibration uncertainty recorded for {name!r} is missing from '
                'the corresponding processed source profile. Re-run preprocessing '
                'with its supplied uncertainty instead of discarding it.'
            )


def fit_ivivc(
    prepared_data: PreparedIVIVCData,
    *,
    selections: Sequence[str] | str,
    selected_metrics: Sequence[str],
    analysis_config: Mapping[str, object] | None = None,
    config_defaults: Mapping[str, object] | None = None,
    fail_fast: bool = False,
    calculate_tau: bool = True,
) -> IVIVCAnalysis:
    """Fit selected IVIVC approaches without creating presentation output.

    ``selections`` uses the existing stable selection keys, for example
    ``"approach1:linear"``, ``"approach2:exponential"``, and ``"approach3"``.
    An explicit identical pair, such as
    ``"approach2:exponential|exponential"``, resolves to the legacy key and is
    fitted only once. Mixed pairs, such as
    ``"approach2:exponential|stretched_exponential"``, fit each environment with
    its selected model. Each environment/model component is fitted at most
    once per analysis, including failed attempts. Successful reused components
    share their ``ProfileFit`` instance across results.
    Approach 1 fits the interpolated time-to-time relationship. Approach 2
    independently fits the observed in vitro and in vivo profiles. Approach 3
    records that the prepared interpolation mapping is available but performs
    no parametric fit.

    Supplied calibration uncertainty is used by Approach 2 only. With mixed
    selections, unsupported approaches are returned as selection errors while
    successful Approach 2 fits are retained, unless ``fail_fast`` is requested.
    Component fitting failures identify the environment and model. Mixed pairs
    support all three Approach 2 prediction methods and their ensembles,
    subject to each method's existing numerical availability checks.

    ``calculate_tau`` defaults to True for Approach 2. Callers restricted to
    response-ratio or inverse-response outputs can set it to False to omit
    derived time constants and their uncertainty; profile fitting is unchanged.
    Such analyses do not provide the time constants required by tau rescaling.
    Approach 1 continues to fit its time mapping without calculating tau.
    """
    if not isinstance(calculate_tau, (bool, np.bool_)):
        raise TypeError('calculate_tau must be a boolean.')
    if not prepared_data.has_in_vivo:
        raise ValueError('Paired in vitro and in vivo data are required for IVIVC fitting.')
    _validate_calibration_uncertainty_transport(prepared_data)
    has_calibration_uncertainty = prepared_data.has_observation_uncertainty

    results: dict[str, IVIVCModelFit] = {}
    errors: dict[str, AnalysisError] = {}
    seen_selections: set[str] = set()
    fit_pair = make_pair_fitter(
        prepared_data.in_vitro, prepared_data.in_vivo,
        selected_metrics=selected_metrics,
        analysis_config=analysis_config,
        config_defaults=config_defaults,
        profile_fitter=fit_profile,
        calculate_tau=bool(calculate_tau),
    )

    for selection in dict.fromkeys(_as_string_tuple(selections)):
        try:
            approach_id, model = parse_selection(selection)
            key = model.key if isinstance(model, Approach2ModelPair) else selection
            if key in seen_selections:
                continue
            seen_selections.add(key)
            if has_calibration_uncertainty and approach_id != 'approach2':
                raise ValueError(
                    'Supplied calibration uncertainty is supported only for Approach 2; '
                    f'{approach_id} cannot consume it.'
                )

            if approach_id == 'approach1':
                assert isinstance(model, str)
                if (
                    prepared_data.in_vitro_time_at_response is None
                    or prepared_data.in_vivo_time_at_response is None
                ):
                    raise ValueError(
                        'Approach 1 requires response-aligned interpolation arrays.'
                    )
                mapping_fit = fit_profile(
                    prepared_data.in_vitro_time_at_response,
                    prepared_data.in_vivo_time_at_response,
                    model_name=model,
                    selected_metrics=selected_metrics,
                    analysis_config=analysis_config,
                    approach_id=approach_id,
                    calculate_tau=False,
                    config_defaults=config_defaults,
                )
                result = IVIVCModelFit(
                    approach_id=approach_id,
                    model_name=model,
                    time_mapping_fit=mapping_fit,
                )
            elif approach_id == 'approach2':
                assert isinstance(model, Approach2ModelPair)
                result = fit_pair(model)
            else:
                result = IVIVCModelFit(approach_id='approach3')

            results[result.key] = result
        except Exception as exception:
            _record_failure(
                errors,
                selection,
                exception,
                fail_fast=fail_fast,
            )

    return IVIVCAnalysis(
        prepared_data=prepared_data,
        model_results=results,
        errors=errors,
        selected_metrics=tuple(selected_metrics),
        analysis_config={} if analysis_config is None else analysis_config,
    )


def _tau_uncertain_value(fit: ProfileFit):
    from uncertainties import ufloat

    estimate = np.nan if fit.tau_estimate is None else fit.tau_estimate
    sd = np.nan if fit.tau_sd is None else fit.tau_sd
    return ufloat(estimate, sd)


def _calibration_uncertainty_metadata(
    analysis: IVIVCAnalysis, model_fit: IVIVCModelFit, prediction: TimeCourse | None = None,
) -> dict[str, Any]:
    """Describe supplied calibration precision without adding another noise layer.

    Older fit-like objects may omit the optional uncertainty/diagnostic fields.
    """
    if model_fit.approach_id != 'approach2':
        return {}
    fits = {'in_vitro': model_fit.in_vitro_fit, 'in_vivo': model_fit.in_vivo_fit}
    if not any(getattr(fit, 'observation_uncertainty', None) is not None for fit in fits.values()):
        return {}
    sources = {}
    for name, fit in fits.items():
        assert fit is not None
        uncertainty = getattr(fit, 'observation_uncertainty', None)
        sources[name] = {
            'observation_uncertainty': None if uncertainty is None else uncertainty.to_metadata(),
            'covariance_scaling': getattr(fit, 'fit_diagnostics', {}).get(
                'covariance_scaling', 'residual_scaled' if uncertainty is None else 'absolute',
            ),
        }
    metadata = {
        'calibration_uncertainty': sources,
        'prediction_inputs_fixed': prediction_uncertainty(prediction) is None,
        'future_observation_variability_included': False,
    }
    normalizations = []
    for record in analysis.prepared_data.preprocessing.normalizations:
        if record.in_vitro_parameters.get('constants_treated_as_fixed', False) or (
            record.in_vivo_parameters is not None
            and record.in_vivo_parameters.get('constants_treated_as_fixed', False)
        ):
            normalizations.append({
                'name': record.name,
                'in_vitro_parameters': dict(record.in_vitro_parameters),
                'in_vivo_parameters': None if record.in_vivo_parameters is None
                else dict(record.in_vivo_parameters),
            })
    if normalizations:
        metadata['fixed_normalization_constants'] = normalizations
    return metadata


def _validate_prediction_measurements(analysis: IVIVCAnalysis, prediction: TimeCourse) -> None:
    """Validate input errors and reject known reuse of calibration measurements."""
    if prediction_uncertainty(prediction) is None:
        return
    prepared = analysis.prepared_data
    if prediction is prepared.in_vitro or prediction is prepared.in_vivo:
        raise ValueError(
            'Prediction measurements with supplied uncertainty must be independent '
            'of calibration measurements. Reusing the same calibration time course '
            'requires joint error propagation, which is not supported.'
        )


def predict_in_vivo(
    analysis: IVIVCAnalysis,
    prediction: TimeCourse,
    *,
    methods: Mapping[str, Sequence[str] | str] | None = None,
    confidence_level: float = 0.95,
    n_samples: int = 1000,
    fail_fast: bool = False,
    random_state=12345,
    inverse_interval_policy: str | None = None,
    inverse_min_valid_fraction: float | None = None,
    future_observation_uncertainty: ObservationUncertainty | ResolvedObservationUncertainty | FutureCVUncertainty | str | None = None,
) -> ResultBatch[PredictedTrajectory]:
    """Generate central in vivo trajectories from a structured IVIVC analysis.

    The prediction time course must already be on the same preprocessed scale as
    ``analysis.prepared_data``.  Use ``methods`` to restrict the default method
    set; for example ``{'approach2': ('value_ratio', 'tau_ratio')}``.
    Approach 2 also propagates supplied prediction-response SD/SEM, assuming
    independent prediction and calibration measurements. Input times remain
    fixed. Optional future observation SD/SEM on the analyzed response scale
    adds independent measurement variability for Approach 2. Use ``'prediction'``
    to reuse input precision or ``'calibration'`` for nearest-time in vivo
    calibration precision. ``FutureCVUncertainty`` instead evaluates an original-scale
    replicate CV and SD floor at each propagated response draw, with optional
    mean-count conversion and a fixed affine original/analyzed response map.
    Optional inverse settings override the backend
    conditional/strict policy and success threshold.

    Mixed Approach 2 pairs support all three methods. Their outputs carry both
    model identities in auxiliary metadata. Inverse mapping uses the in vivo
    component only; tau rescaling requires valid time constants for both.
    """
    _validate_prediction_measurements(analysis, prediction)
    selected_methods = _resolved_prediction_methods(methods)
    trajectories: dict[str, PredictedTrajectory] = {}
    errors: dict[str, AnalysisError] = {}
    prepared = analysis.prepared_data
    if prepared.in_vivo is None:
        raise ValueError('Paired in vitro and in vivo data are required for prediction.')
    future_options = {}
    if future_observation_uncertainty is not None:
        if any(fit.approach_id != 'approach2' and selected_methods.get(fit.approach_id)
               for fit in analysis.model_results.values()):
            raise ValueError('Future observation uncertainty is supported only for Approach 2 predictions.')
        future_options = dict(future_observation_uncertainty=future_observation_uncertainty,
                              calibration_in_vivo=prepared.in_vivo)

    for model_fit in analysis.model_results.values():
        for method in selected_methods.get(model_fit.approach_id, ()):
            key = _prediction_key(model_fit, method)
            try:
                if model_fit.approach_id == 'approach1':
                    assert model_fit.model_name is not None
                    assert model_fit.time_mapping_fit is not None
                    trajectory = predict_time_mapping(
                        prediction,
                        model_name=model_fit.model_name,
                        parameters=model_fit.time_mapping_fit.parameters,
                        covariance=model_fit.time_mapping_fit.covariance,
                        include_uncertainty=True, confidence_level=confidence_level,
                        n_samples=n_samples, random_state=random_state,
                    )
                elif model_fit.approach_id == 'approach2':
                    pair = model_fit.model_pair
                    assert pair is not None
                    model_options = ({'model_name': pair.in_vitro_model}
                                     if pair.is_same_model else {'model_pair': pair})
                    assert model_fit.in_vitro_fit is not None
                    assert model_fit.in_vivo_fit is not None
                    in_vitro_fit = model_fit.in_vitro_fit
                    in_vivo_fit = model_fit.in_vivo_fit
                    if method == 'value_ratio':
                        trajectory = predict_value_ratio_with_uncertainty(
                            prediction,
                            **model_options,
                            in_vitro_parameters=in_vitro_fit.parameters,
                            in_vitro_covariance=in_vitro_fit.covariance,
                            in_vivo_parameters=in_vivo_fit.parameters,
                            in_vivo_covariance=in_vivo_fit.covariance,
                            confidence_level=confidence_level,
                            n_samples=n_samples, random_state=random_state,
                            **future_options,
                        )
                    elif method == 'tau_ratio':
                        trajectory = predict_tau_ratio(
                            prediction,
                            **model_options,
                            tau_values=(
                                _tau_uncertain_value(in_vitro_fit),
                                _tau_uncertain_value(in_vivo_fit),
                            ),
                            tau_diagnostics=(in_vitro_fit.tau_diagnostics, in_vivo_fit.tau_diagnostics),
                            in_vitro_parameters=in_vitro_fit.parameters,
                            in_vitro_covariance=in_vitro_fit.covariance,
                            in_vivo_parameters=in_vivo_fit.parameters,
                            in_vivo_covariance=in_vivo_fit.covariance,
                            n_samples=n_samples, random_state=random_state,
                            residual_dof=(
                                in_vitro_fit.residual_dof,
                                in_vivo_fit.residual_dof,
                            ),
                            confidence_level=confidence_level,
                            **future_options,
                        )
                    else:
                        inverse_options = {}
                        if inverse_interval_policy is not None:
                            inverse_options['interval_policy'] = inverse_interval_policy
                        if inverse_min_valid_fraction is not None:
                            inverse_options['min_valid_fraction'] = inverse_min_valid_fraction
                        trajectory = predict_inverse_response(
                            prediction,
                            **model_options,
                            parameters=in_vivo_fit.parameters,
                            covariance=in_vivo_fit.covariance,
                            residuals=in_vivo_fit.residuals,
                            calibration_time_range=(
                                float(np.min(prepared.in_vivo.time)),
                                float(np.max(prepared.in_vivo.time)),
                            ),
                            observed_responses=prepared.in_vivo.value,
                            minimum_time=(None if 'log_x' in prepared.preprocessing.applied_scalings
                                          else min(0.0, float(np.min(prepared.in_vivo.time)))),
                            confidence_level=confidence_level,
                            n_samples=n_samples, random_state=random_state,
                            **inverse_options,
                            **future_options,
                        )
                else:
                    if method == 'value_scaling':
                        trajectory = predict_direct_value_scaling(
                            prediction,
                            time_grid=prepared.time_grid,
                            in_vitro_response_on_time_grid=(
                                prepared.in_vitro_response_on_time_grid
                            ),
                            in_vivo_response_on_time_grid=(
                                prepared.in_vivo_response_on_time_grid
                            ),
                        )
                    else:
                        trajectory = predict_direct_time_scaling(
                            prediction,
                            response_grid=prepared.response_grid,
                            in_vitro_time_at_response=(
                                prepared.in_vitro_time_at_response
                            ),
                            in_vivo_time_at_response=(
                                prepared.in_vivo_time_at_response
                            ),
                        )
                mapping = model_fit.time_mapping_fit
                annotate_prediction_domain(
                    trajectory, in_vitro_time=prepared.in_vitro.time,
                    in_vivo_time=prepared.in_vivo.time, in_vivo_response=prepared.in_vivo.value,
                    paired_in_vitro_time=mapping.time if mapping is not None else None,
                    paired_in_vivo_time=mapping.response if mapping is not None else None,
                )
                calibration_metadata = _calibration_uncertainty_metadata(analysis, model_fit, prediction)
                if 'future_observation_variability_included' in calibration_metadata:
                    calibration_metadata['future_observation_variability_included'] = trajectory.auxiliary.get(
                        'future_observation_variability_included', False)
                trajectory.auxiliary.update(calibration_metadata)
                trajectories[key] = trajectory
            except Exception as exception:
                _record_failure(
                    errors,
                    key,
                    exception,
                    fail_fast=fail_fast,
                )

    return ResultBatch(results=trajectories, errors=errors)


def generate_trajectory_ensembles(
    analysis: IVIVCAnalysis,
    prediction: TimeCourse,
    *,
    methods: Mapping[str, Sequence[str] | str] | None = None,
    n_samples: int = 1000,
    random_state: Any = None,
    fail_fast: bool = False,
) -> ResultBatch[TrajectoryEnsemble]:
    """Propagate fitted uncertainty into complete predicted trajectory draws.

    Parametric approaches retain joint parameter draws across the full
    prediction grid. Approach 3 has no fitted covariance and is therefore
    returned as a deterministic one-draw ensemble when requested. Mixed
    Approach 2 pairs support all three methods. Inverse ensembles depend on
    the in vivo fit only; tau ensembles sample both components independently.
    """
    _validate_prediction_measurements(analysis, prediction)
    n_samples = int(n_samples)
    if n_samples < 1:
        raise ValueError('n_samples must be at least one.')

    selected_methods = _resolved_prediction_methods(methods)
    tasks: list[tuple[IVIVCModelFit, str]] = []
    for model_fit in analysis.model_results.values():
        tasks.extend(
            (model_fit, method)
            for method in selected_methods.get(model_fit.approach_id, ())
        )
    random_states = _split_random_state(random_state, len(tasks))

    ensembles: dict[str, TrajectoryEnsemble] = {}
    errors: dict[str, AnalysisError] = {}
    prepared = analysis.prepared_data
    if prepared.in_vivo is None:
        raise ValueError('Paired in vitro and in vivo data are required for prediction.')

    for (model_fit, method), method_random_state in zip(tasks, random_states):
        key = _prediction_key(model_fit, method)
        try:
            if model_fit.approach_id == 'approach1':
                assert model_fit.model_name is not None
                assert model_fit.time_mapping_fit is not None
                fit = model_fit.time_mapping_fit
                ensemble = sample_time_mapping_trajectories(
                    prediction,
                    model_name=model_fit.model_name,
                    parameters=fit.parameters,
                    covariance=fit.covariance,
                    n_samples=n_samples,
                    random_state=method_random_state,
                )
            elif model_fit.approach_id == 'approach2':
                pair = model_fit.model_pair
                assert pair is not None
                model_options = ({'model_name': pair.in_vitro_model}
                                 if pair.is_same_model else {'model_pair': pair})
                assert model_fit.in_vitro_fit is not None
                assert model_fit.in_vivo_fit is not None
                in_vitro_fit = model_fit.in_vitro_fit
                in_vivo_fit = model_fit.in_vivo_fit
                if method == 'value_ratio':
                    ensemble = sample_value_ratio_trajectories(
                        prediction,
                        **model_options,
                        in_vitro_parameters=in_vitro_fit.parameters,
                        in_vitro_covariance=in_vitro_fit.covariance,
                        in_vivo_parameters=in_vivo_fit.parameters,
                        in_vivo_covariance=in_vivo_fit.covariance,
                        n_samples=n_samples,
                        random_state=method_random_state,
                    )
                elif method == 'tau_ratio':
                    ensemble = sample_tau_ratio_trajectories(
                        prediction,
                        **model_options,
                        in_vitro_parameters=in_vitro_fit.parameters,
                        in_vitro_covariance=in_vitro_fit.covariance,
                        in_vivo_parameters=in_vivo_fit.parameters,
                        in_vivo_covariance=in_vivo_fit.covariance,
                        n_samples=n_samples,
                        random_state=method_random_state,
                    )
                else:
                    ensemble = sample_inverse_response_trajectories(
                        prediction,
                        **model_options,
                        parameters=in_vivo_fit.parameters,
                        covariance=in_vivo_fit.covariance,
                        calibration_time_range=(
                            float(np.min(prepared.in_vivo.time)),
                            float(np.max(prepared.in_vivo.time)),
                        ),
                        observed_responses=prepared.in_vivo.value,
                        minimum_time=(None if 'log_x' in prepared.preprocessing.applied_scalings
                                      else min(0.0, float(np.min(prepared.in_vivo.time)))),
                        n_samples=n_samples,
                        random_state=method_random_state,
                    )
            else:
                if method == 'value_scaling':
                    central = predict_direct_value_scaling(
                        prediction,
                        time_grid=prepared.time_grid,
                        in_vitro_response_on_time_grid=(
                            prepared.in_vitro_response_on_time_grid
                        ),
                        in_vivo_response_on_time_grid=(
                            prepared.in_vivo_response_on_time_grid
                        ),
                    )
                else:
                    central = predict_direct_time_scaling(
                        prediction,
                        response_grid=prepared.response_grid,
                        in_vitro_time_at_response=(
                            prepared.in_vitro_time_at_response
                        ),
                        in_vivo_time_at_response=(
                            prepared.in_vivo_time_at_response
                        ),
                    )
                ensemble = deterministic_trajectory_ensemble(
                    central,
                    metadata={
                        'uncertainty_source': 'none',
                        'requested_samples': 1,
                    },
                )
            mapping = model_fit.time_mapping_fit
            annotate_prediction_domain(
                ensemble.central, in_vitro_time=prepared.in_vitro.time,
                in_vivo_time=prepared.in_vivo.time, in_vivo_response=prepared.in_vivo.value,
                paired_in_vitro_time=mapping.time if mapping is not None else None,
                paired_in_vivo_time=mapping.response if mapping is not None else None,
            )
            ensemble.metadata.update(_calibration_uncertainty_metadata(analysis, model_fit, prediction))
            ensemble.central.auxiliary.update(_calibration_uncertainty_metadata(analysis, model_fit, prediction))
            ensembles[key] = ensemble
        except Exception as exception:
            _record_failure(
                errors,
                key,
                exception,
                fail_fast=fail_fast,
            )

    return ResultBatch(results=ensembles, errors=errors)
