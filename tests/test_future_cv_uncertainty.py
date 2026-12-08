"""Response-dependent future errors, fixed-scale transport, and count semantics."""
from copy import deepcopy
import json

import numpy as np
import pytest

from ivivc_core import FutureCVUncertainty, ObservationUncertainty, predict_in_vivo
from ivivc_core.future_observations import future_response_interval
from utilities.uncertainty_inputs import future_uncertainty_from_options, validate_uncertainty_options
from test_future_observation_uncertainty import _analysis, _course, _predict


def options(**changes):
    result = dict(future_uncertainty_mode='cv', future_uncertainty_value='.1',
                  future_minimum_sd='1', future_response_kind='individual',
                  uncertainty_independence_confirmed=True)
    result.update(changes)
    return result


def test_original_scale_floor_and_future_mean_count_are_applied_once():
    spec, record = future_uncertainty_from_options(options(
        future_response_kind='mean', future_replicate_count='9.0'))
    np.testing.assert_allclose(spec.standard_deviation([100., 10., 0., -100.]), [10/3, 1/3, 1/3, 10/3])
    assert record['cv'] == .1 and record['minimum_sd'] == 1.
    assert record['replicate_count'] == 9 and record['evaluation'] == 'each_propagated_response_draw'
    json.dumps(record, allow_nan=False)


@pytest.mark.parametrize('records,analyzed,expected,scale,offset', [
    ([{'operation': 'initial_value', 'reference': 100.}], [1., .1], [.1, .01], 100., 0.),
    ([{'operation': 'min_max', 'minimum': 10., 'maximum': 100.}], [0., 1.], [1/90, 10/90], 90., 10.),
    ([{'operation': 'one_minus'}], [.9, 1.], [.01, .001], -1., 1.),
    ([{'operation': 'initial_value', 'reference': 100.},
      {'operation': 'min_max', 'minimum': .1, 'maximum': 1.},
      {'operation': 'one_minus'}], [1., 0.], [1/90, 10/90], -90., 100.),
    ([{'operation': 'initial_value', 'reference': -100.}, {'operation': 'one_minus'}],
     [0., 1.], [.1, .00001], 100., -100.),
])
def test_cv_uses_inverse_affine_in_vivo_map_including_shifted_zero(records, analyzed, expected, scale, offset):
    metadata = {'normalization_records': [
        {'dataset': 'in_vitro', 'operation': 'min_max', 'minimum': 0., 'maximum': 999.},
        {'dataset': 'in_vivo', 'operation': 'initial_value', 'reference': 0., 'applied': False},
        *[dict(dataset='in_vivo', **item) for item in records]]}
    spec, _ = future_uncertainty_from_options(options(future_minimum_sd='.001'), metadata)
    np.testing.assert_allclose(spec.standard_deviation(analyzed), expected)
    assert spec.response_scale == scale and spec.response_offset == offset


@pytest.mark.parametrize('method', ['ratio', 'tau', 'inverse'])
def test_fixed_prediction_cv_equals_explicit_sd_and_future_mean_sem(method):
    prediction = _course(sigma=None)
    baseline = _predict(method, prediction)
    for kind, count in [('individual', None), ('mean', 9)]:
        spec = FutureCVUncertainty(.1, minimum_sd=.001, response_kind=kind, replicate_count=count)
        cv = _predict(method, prediction, future_observation_uncertainty=spec)
        absolute = _predict(method, prediction, future_observation_uncertainty=ObservationUncertainty(
            spec.standard_deviation(baseline.in_vivo_value), response_kind=kind))
        for name in ('in_vivo_value', 'in_vivo_time', 'time_lower', 'time_upper', 'value_lower', 'value_upper'):
            np.testing.assert_array_equal(getattr(cv, name), getattr(absolute, name))
        np.testing.assert_array_equal(baseline.in_vivo_value, cv.in_vivo_value)
        np.testing.assert_array_equal(baseline.time_lower, cv.time_lower)
        assert cv.auxiliary['future_observation_profile_fixed'] is False
        assert cv.auxiliary['future_observation_standard_uncertainty_reference'] == 'central_prediction'


@pytest.mark.parametrize('kind,count', [('individual', None), ('mean', 4)])
def test_future_cv_varies_with_response_draws_instead_of_freezing_at_center(kind, count):
    # A two-point latent response distribution has variance 1 and E[Y^2] = 2.
    # The floor contributes at zero; CV contributes at two. Future noise is new,
    # independent normal scatter conditional on each response, not noisy SD fits.
    n = 30000
    draws = np.repeat([0., 2.], n//2).reshape(-1, 1)
    spec = FutureCVUncertainty(.8, minimum_sd=.05, response_kind=kind, replicate_count=count)
    summary = future_response_interval(draws, _course(values=(1.,), sigma=None), [1.], [1.],
        future_observation_uncertainty=spec, n_samples=n, random_state=12)
    expected_variance = 1. + (.05**2 + 1.6**2) / (2 * (count or 1))
    assert summary['std'][0] ** 2 == pytest.approx(expected_variance, abs=.045)
    assert summary['valid_counts'][0] == n
    assert summary['future_observation_uncertainty']['standard_uncertainty'] == [.8 / np.sqrt(count or 1)]


def test_future_mean_count_does_not_shrink_existing_input_or_parameter_uncertainty():
    baseline = _predict('ratio', _course())
    cv = _predict('ratio', _course(), future_observation_uncertainty=FutureCVUncertainty(
        .1, minimum_sd=.01, response_kind='mean', replicate_count=9))
    np.testing.assert_array_equal(baseline.value_lower, cv.auxiliary['propagated_value_lower'])
    np.testing.assert_array_equal(baseline.value_upper, cv.auxiliary['propagated_value_upper'])


def test_cv_retains_inverse_failure_denominator_and_cannot_rescue_missing_covariance():
    course = _course(values=(.9, .2), sigma=.05, kind='mean')
    spec = FutureCVUncertainty(.1)
    old = _predict('inverse', course, calibration_time_range=(0., 5.), allow_extrapolation=False,
                   min_valid_fraction=.25, interval_policy="conditional")
    new = _predict('inverse', course, calibration_time_range=(0., 5.), allow_extrapolation=False,
                   min_valid_fraction=.25, interval_policy="conditional", future_observation_uncertainty=spec)
    np.testing.assert_array_equal(old.time_lower, new.time_lower)
    np.testing.assert_array_equal(old.auxiliary['interval_valid_samples'], new.auxiliary['value_interval_valid_samples'])
    assert np.isnan(new.value_lower[1])
    missing = _predict('ratio', _course(), in_vivo_covariance=np.full((2, 2), np.nan),
                       future_observation_uncertainty=spec)
    assert np.isnan(missing.value_lower).all()


def test_cv_overflow_is_unavailable_not_conditional_success():
    result = _predict('inverse', _course(values=(.8,), sigma=None), n_samples=64,
                      future_observation_uncertainty=FutureCVUncertainty(1e308, minimum_sd=0.))
    assert np.isfinite(result.time_lower).all()
    assert np.isnan(result.value_lower).all()


def test_public_api_passes_cv_through_mixed_pair_predictions_with_traceable_metadata():
    analysis = _analysis()
    fit = next(iter(analysis.model_results.values()))
    fit.in_vivo_fit = deepcopy(fit.in_vivo_fit)
    fit.in_vivo_fit.model_name = 'exponential_normalized'
    fit.in_vivo_fit.parameters = {'b': -.1}
    fit.in_vivo_fit.covariance = np.zeros((1, 1))
    analysis.model_results = {fit.key: fit}
    result = predict_in_vivo(analysis, _course(), methods={'approach2': ['value_ratio', 'observed_response_inverse']},
        n_samples=64, future_observation_uncertainty=FutureCVUncertainty(.1))
    assert not result.errors and len(result.results) == 2
    for trajectory in result.results.values():
        assert np.isfinite(trajectory.value_lower).all()
        assert trajectory.auxiliary['future_observation_model']['cv'] == .1
        assert trajectory.auxiliary['future_observation_profile_fixed'] is False
        json.dumps(trajectory.auxiliary['future_observation_uncertainty'], allow_nan=False)


@pytest.mark.parametrize('changes', [
    {'cv': -1}, {'cv': True}, {'cv': np.inf}, {'cv': 0, 'minimum_sd': 0},
    {'minimum_sd': -1}, {'minimum_sd': np.nan}, {'response_scale': 0}, {'response_scale': np.inf},
    {'response_offset': np.nan}, {'response_kind': 'other'}, {'replicate_count': 4},
    {'response_kind': 'mean'}, {'response_kind': 'mean', 'replicate_count': True},
    {'response_kind': 'mean', 'replicate_count': 0}, {'response_kind': 'mean', 'replicate_count': 2.5},
])
def test_invalid_cv_specs_are_rejected(changes):
    fields = dict(cv=.1)
    fields.update(changes)
    with pytest.raises(ValueError):
        FutureCVUncertainty(**fields)


@pytest.mark.parametrize('changes,metadata', [
    ({'future_uncertainty_value': ''}, {}),
    ({'future_minimum_sd': ''}, {}),
    ({'future_response_kind': 'mean', 'future_replicate_count': '1.2'}, {}),
    ({}, {'applied_scalings': ['log_y']}),
    ({}, {'normalization_records': [{'dataset': 'in_vivo', 'operation': 'initial_value', 'reference': 0}]}),
    ({}, {'normalization_records': [{'dataset': 'in_vivo', 'operation': 'min_max', 'minimum': 2, 'maximum': 1}]}),
])
def test_cv_parser_rejects_invalid_inputs_or_scale(changes, metadata):
    with pytest.raises(ValueError):
        future_uncertainty_from_options(options(**changes), metadata)


@pytest.mark.parametrize('approaches,scalings,prediction', [(['approach1'], [], True),
    (['approach2'], ['log_y'], True), (['approach2'], [], False)])
def test_cv_obeys_existing_approach_scale_and_prediction_restrictions(approaches, scalings, prediction):
    with pytest.raises(ValueError):
        validate_uncertainty_options(options(), approaches, scalings, has_prediction=prediction)


def test_cv_allows_explicit_zero_floor_or_zero_cv_and_ignores_inactive_mean_count():
    spec, _ = future_uncertainty_from_options(options(future_minimum_sd=0., future_replicate_count='stale'))
    np.testing.assert_array_equal(spec.standard_deviation([0., 10.]), [0., 1.])
    spec, _ = future_uncertainty_from_options(options(future_uncertainty_value=0., future_minimum_sd=2.))
    np.testing.assert_array_equal(spec.standard_deviation([0., 10.]), [2., 2.])
