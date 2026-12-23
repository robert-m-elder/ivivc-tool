"""Independent curve fits and recovery metrics for already assembled studies.

This module neither generates observations nor fits an IVIVC. Each supplied
dataset is fitted once using its own resolved SD or SEM, without pooling rows
or applying another replicate-count conversion.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass

import numpy as np

from ivivc_core import AnalysisError, TimeCourse, get_model_spec

from .fitting import fit_model_once
from .information import trapezoidal_integration_weights
from .metrics import (
    approximate_mean_curve_interval_width,
    integrated_root_mean_square_error,
    maximum_absolute_error,
    reference_response_scale,
)
from .types import ModelFitResult


@dataclass
class CurveRecoveryResult:
    """Every requested trial, retaining independent calculation outcomes.

    Datasets and fits retain the actual observations and supplied precision.
    Errors are recorded by stage; an interval failure does not discard a valid
    fit or curve. Truth can be absent, including for a fixed historical dataset.
    ``evaluation_weights`` contains the final normalized integration weights.
    """

    model_name: str
    datasets: tuple[TimeCourse | None, ...]
    evaluation_times: np.ndarray
    evaluation_weights: np.ndarray
    fits: tuple[ModelFitResult | None, ...]
    errors: tuple[dict[str, AnalysisError], ...]
    fitted_curves: np.ndarray
    true_curves: np.ndarray | None
    integrated_rmse: np.ndarray
    normalized_integrated_rmse: np.ndarray
    maximum_absolute_error: np.ndarray
    mean_curve_interval_width: np.ndarray
    response_scale: float | None
    confidence_level: float

    @property
    def n_trials(self) -> int:
        return len(self.datasets)

    @property
    def fit_available(self) -> np.ndarray:
        return np.asarray([fit is not None and fit.success for fit in self.fits], dtype=bool)

    @property
    def curve_available(self) -> np.ndarray:
        return self.fit_available & np.isfinite(self.fitted_curves).all(axis=1)

    @property
    def interval_available(self) -> np.ndarray:
        return (self.fit_available & np.isfinite(self.mean_curve_interval_width)
                & (self.mean_curve_interval_width >= 0))

    @property
    def truth_available(self) -> np.ndarray:
        if self.true_curves is None:
            return np.zeros(self.n_trials, dtype=bool)
        return np.isfinite(self.true_curves).all(axis=1)


def _prepare_recovery_options(
    *, evaluation_times, evaluation_weights=None, confidence_level=0.95,
    fallback_grid_search=True, grid_search_config=None,
) -> dict:
    """Validate settings without fitting or advancing a random stream.

    Returned weights remain user point-emphasis multipliers. Integration
    spacing is applied only when the assessment calculates its metrics.
    """
    times = np.asarray(evaluation_times, dtype=float)
    if (times.ndim != 1 or not len(times) or not np.isfinite(times).all()
            or np.any(np.diff(times) <= 0)):
        raise ValueError('evaluation_times must be a nonempty finite, strictly increasing vector.')
    weights = None
    if evaluation_weights is not None:
        weights = np.asarray(evaluation_weights, dtype=float)
        if (weights.shape != times.shape or not np.isfinite(weights).all()
                or np.any(weights < 0) or not np.any(weights > 0)):
            raise ValueError('evaluation_weights must match the grid and be finite, nonnegative, '
                             'and positive at one or more points.')
        weights = weights.copy()
    confidence_level = float(confidence_level)
    if not np.isfinite(confidence_level) or not 0 < confidence_level < 1:
        raise ValueError('confidence_level must lie strictly between zero and one.')
    if not isinstance(fallback_grid_search, (bool, np.bool_)):
        raise TypeError('fallback_grid_search must be a boolean.')
    if grid_search_config is not None:
        if not isinstance(grid_search_config, Mapping):
            raise TypeError('grid_search_config must be a mapping or None.')
        grid_search_config = deepcopy(dict(grid_search_config))
        state = grid_search_config.get('random_state')
        if (state is not None and (isinstance(state, (bool, np.bool_))
                                  or not isinstance(state, (int, np.integer)))):
            raise TypeError('Grid-search random_state must be an integer or None.')
    return dict(
        evaluation_times=times.copy(), evaluation_weights=weights,
        confidence_level=confidence_level,
        fallback_grid_search=bool(fallback_grid_search),
        grid_search_config=grid_search_config,
    )


def assess_curve_recovery(
    datasets: Sequence[TimeCourse | None],
    *,
    model_name: str,
    evaluation_times,
    true_curves=None,
    evaluation_weights=None,
    input_errors: Sequence[Mapping[str, AnalysisError]] | None = None,
    confidence_level: float = 0.95,
    fallback_grid_search: bool = True,
    grid_search_config: Mapping[str, object] | None = None,
    progress_callback=None,
) -> CurveRecoveryResult:
    """Fit prepared datasets independently and compare to optional known curves.

    The caller selects the evaluation domain and any reference trajectories.
    ``true_curves`` has one row per requested trial, including failed trials.
    Incomplete truth rows leave that trial's truth-based metrics unavailable.
    A fixed dataset needs no reference to obtain a fit and mean-curve interval.

    A supplied ``input_errors`` row marks that trial unavailable and preserves
    its original stage errors. Missing, nonfinite, or empty datasets are also
    retained as unsuccessful input rows. Sparse finite data reach the fitter.
    Fitting, prediction, and interval failures are captured separately.

    Optional evaluation weights emphasize points before trapezoidal weighting.
    A one-point domain uses unit weight; RMSE and maximum error both reduce to
    absolute error at that point. No domain or reference is invented.

    An optional ``progress_callback(completed, total)`` observes each attempted
    trial, including unavailable inputs and failed fits. Observer exceptions
    propagate to the caller rather than becoming numerical fit errors.
    """
    if progress_callback is not None and not callable(progress_callback):
        raise TypeError('progress_callback must be callable or None.')
    get_model_spec(model_name)
    options = _prepare_recovery_options(
        evaluation_times=evaluation_times, evaluation_weights=evaluation_weights,
        confidence_level=confidence_level, fallback_grid_search=fallback_grid_search,
        grid_search_config=grid_search_config,
    )
    times = options['evaluation_times']
    weights = (np.ones(1) if len(times) == 1 else trapezoidal_integration_weights(
        times, point_weights=options['evaluation_weights']))
    datasets = tuple(datasets)
    count = len(datasets)
    if not count:
        raise ValueError('Supply at least one requested trial.')
    if input_errors is None:
        errors = [{} for _ in datasets]
    else:
        if len(input_errors) != count:
            raise ValueError('input_errors must contain one row per requested trial.')
        if any(not isinstance(row, Mapping)
               or any(not isinstance(key, str) or not isinstance(value, AnalysisError)
                      for key, value in row.items()) for row in input_errors):
            raise TypeError('Each input-error row must map stage names to AnalysisError records.')
        errors = [dict(row) for row in input_errors]
    if true_curves is not None:
        true_curves = np.asarray(true_curves, dtype=float).copy()
        if true_curves.shape != (count, len(times)):
            raise ValueError('true_curves must contain one evaluation-grid row per requested trial.')

    fits = [None] * count
    fitted_curves = np.full((count, len(times)), np.nan)
    interval_widths = np.full(count, np.nan)
    for index, dataset in enumerate(datasets):
        try:
            if errors[index]:
                continue
            try:
                if not isinstance(dataset, TimeCourse):
                    raise TypeError('A prepared TimeCourse is required for this trial.')
                if (not len(dataset.time) or not np.isfinite(dataset.time).all()
                        or not np.isfinite(dataset.value).all()):
                    raise ValueError('Curve recovery requires nonempty, finite time-response rows.')
            except Exception as exception:
                errors[index]['input'] = AnalysisError.from_exception(exception)
                continue
            try:
                fit = fit_model_once(
                    dataset.time, dataset.value, model_name=model_name,
                    observation_uncertainty=dataset.observation_uncertainty,
                    fallback_grid_search=options['fallback_grid_search'],
                    grid_search_config=deepcopy(options['grid_search_config']),
                )
            except Exception as exception:
                errors[index]['fit'] = AnalysisError.from_exception(exception)
                continue
            fits[index] = fit
            if not fit.success:
                errors[index]['fit'] = AnalysisError(
                    fit.message or 'The model fit was unsuccessful.',
                    fit.exception_type or 'FitError',
                )
                continue
            try:
                prediction = fit.predict(times)
                if prediction.shape != times.shape or not np.isfinite(prediction).all():
                    raise ValueError('The fitted model returned invalid evaluation-grid values.')
                fitted_curves[index] = prediction
            except Exception as exception:
                errors[index]['prediction'] = AnalysisError.from_exception(exception)
            try:
                width = approximate_mean_curve_interval_width(
                    model_name, fit.parameter_vector, fit.covariance, times,
                    confidence_level=options['confidence_level'],
                )
                if not np.isfinite(width) or width < 0:
                    raise ValueError('A mean-curve interval is unavailable from the fitted covariance '
                                     'and model sensitivities.')
                interval_widths[index] = width
            except Exception as exception:
                errors[index]['interval'] = AnalysisError.from_exception(exception)
        finally:
            if progress_callback is not None:
                progress_callback(index + 1, count)

    irmse = np.full(count, np.nan)
    normalized_irmse = np.full(count, np.nan)
    max_error = np.full(count, np.nan)
    response_scale = None
    if true_curves is not None:
        complete_truth = np.isfinite(true_curves).all(axis=1)
        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            if len(times) == 1:
                available = complete_truth & np.isfinite(fitted_curves).all(axis=1)
                irmse[available] = np.abs(fitted_curves[available, 0] - true_curves[available, 0])
                max_error = irmse.copy()
            else:
                irmse = integrated_root_mean_square_error(true_curves, fitted_curves, weights=weights)
                max_error = maximum_absolute_error(true_curves, fitted_curves)
            if np.any(complete_truth):
                scale = reference_response_scale(true_curves[complete_truth])
                if np.isfinite(scale) and scale > 0:
                    response_scale = scale
                    normalized_irmse = irmse / scale

    return CurveRecoveryResult(
        model_name=model_name, datasets=datasets, evaluation_times=times,
        evaluation_weights=weights, fits=tuple(fits), errors=tuple(errors),
        fitted_curves=fitted_curves, true_curves=true_curves,
        integrated_rmse=irmse, normalized_integrated_rmse=normalized_irmse,
        maximum_absolute_error=max_error, mean_curve_interval_width=interval_widths,
        response_scale=response_scale, confidence_level=options['confidence_level'],
    )


def summarize_curve_recovery(result: CurveRecoveryResult) -> dict:
    """Summarize finite outcomes with their own availability denominators.

    Metric summaries are conditional on numerical availability. Counts include
    every requested trial, so absent truth and failed calculations stay visible.
    Interval width describes a fitted mean curve, without future-observation
    variability or an across-study error interval.
    """
    metrics = {}
    for name in ('integrated_rmse', 'normalized_integrated_rmse',
                 'maximum_absolute_error', 'mean_curve_interval_width'):
        values = getattr(result, name)
        finite = values[np.isfinite(values)]
        metrics[name] = dict(
            n_available=len(finite),
            mean=float(np.mean(finite)) if len(finite) else np.nan,
            median=float(np.median(finite)) if len(finite) else np.nan,
            p90=float(np.percentile(finite, 90)) if len(finite) else np.nan,
            p95=float(np.percentile(finite, 95)) if len(finite) else np.nan,
        )
    return dict(
        n_trials=result.n_trials,
        n_fit_available=int(np.count_nonzero(result.fit_available)),
        n_curve_available=int(np.count_nonzero(result.curve_available)),
        n_interval_available=int(np.count_nonzero(result.interval_available)),
        n_truth_available=int(np.count_nonzero(result.truth_available)),
        response_scale=result.response_scale, confidence_level=result.confidence_level,
        metrics=metrics,
    )
