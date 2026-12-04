"""Mixed response-ratio predictions preserve model and uncertainty provenance."""

import unittest
from unittest.mock import patch
import warnings

import numpy as np
from scipy.stats import norm

from ivivc_core import (
    Approach2ModelPair, ObservationUncertainty, TimeCourse, fit_ivivc,
    generate_trajectory_ensembles, predict_in_vivo, prepare_data,
    resolve_observation_uncertainty,
)
from ivivc_core.predictions import predict_value_ratio, predict_value_ratio_with_uncertainty
from ivivc_core.uncertainty import sample_value_ratio_trajectories
from models import models


PAIR = Approach2ModelPair('exponential', 'stretched_exponential')
CONFIG = dict(cv_scheme='none', grid_search_num_points=3, grid_search_num_cores=1,
              grid_search_param_min=-2., grid_search_param_max=2.,
              grid_search_random_state=12345)


def options(**changes):
    values = dict(model_pair=PAIR,
                  in_vitro_parameters={'a': 1., 'b': -.2},
                  in_vitro_covariance=np.diag([1e-5, 1e-6]),
                  in_vivo_parameters={'a': 1.2, 'b': -.08, 'c': 1.3},
                  in_vivo_covariance=np.diag([1e-5, 1e-6, 1e-5]),
                  n_samples=257, random_state=123)
    values.update(changes)
    return values


def nominal_options(values):
    return {key: value for key, value in values.items()
            if key in ('model_name', 'model_pair', 'in_vitro_parameters', 'in_vivo_parameters')}


def pair_metadata(pair=PAIR):
    return dict(in_vitro_model=pair.in_vitro_model, in_vivo_model=pair.in_vivo_model)


class ModelPairValueRatioTests(unittest.TestCase):
    def setUp(self):
        self.prediction = TimeCourse([0., 1., 3.], [.9, .7, .4])

    def test_nominal_and_plot_curves_use_the_respective_component_models(self):
        result = predict_value_ratio(self.prediction, **nominal_options(options()))
        time = self.prediction.time
        denominator, numerator = np.exp(-.2*time), 1.2*np.exp(-.08*time**1.3)
        np.testing.assert_allclose(result.scaling_factor, numerator / denominator)
        np.testing.assert_allclose(result.in_vivo_value, self.prediction.value * numerator / denominator)
        np.testing.assert_array_equal(result.in_vivo_time, time)
        plot_time = result.auxiliary['plot_time']
        np.testing.assert_allclose(result.auxiliary['in_vitro_model_plot'], np.exp(-.2*plot_time))
        np.testing.assert_allclose(result.auxiliary['in_vivo_model_plot'], 1.2*np.exp(-.08*plot_time**1.3))
        self.assertIsNone(result.model_name)
        self.assertEqual(result.auxiliary['model_pair'], pair_metadata())

    def test_each_component_uses_its_own_parameter_order_dimensions_and_bounds(self):
        exponential = ({'a': 1., 'b': -.1}, np.diag([1e-5, 1e-6]))
        logistic = ({'y0': 1.2, 'A': .6, 't50': 5., 's': .1}, np.diag([1e-4, 1e-4, .01, 1.]))
        for logistic_side in ('in_vitro', 'in_vivo'):
            with self.subTest(logistic_side=logistic_side):
                pair = Approach2ModelPair(*(
                    ('mass_loss_one_phase', 'exponential') if logistic_side == 'in_vitro'
                    else ('exponential', 'mass_loss_one_phase')))
                values = options(model_pair=pair, n_samples=128)
                for side in ('in_vitro', 'in_vivo'):
                    parameters, covariance = logistic if side == logistic_side else exponential
                    values[side + '_parameters'], values[side + '_covariance'] = parameters, covariance
                ensemble = sample_value_ratio_trajectories(self.prediction, **values)
                repeated = sample_value_ratio_trajectories(self.prediction, **values)
                curves = {}
                for side, model in (('in_vitro', pair.in_vitro_model), ('in_vivo', pair.in_vivo_model)):
                    names = ensemble.metadata[side + '_parameter_names']
                    draws = ensemble.metadata[side + '_parameter_samples']
                    self.assertEqual(names, tuple(values[side + '_parameters']))
                    self.assertEqual(draws.shape, (128, len(names)))
                    curves[side] = np.array([
                        models[model]['model_function'](self.prediction.time, **dict(zip(names, row)))
                        for row in draws
                    ])
                    if side == logistic_side:
                        self.assertTrue(np.all(draws[:, names.index('s')] > 0.))
                        self.assertGreater(ensemble.metadata[side + '_attempted_samples'], 128)
                        self.assertGreater(ensemble.metadata[side + '_rejected_parameter_draws']['outside_registered_bounds'], 0)
                    else:
                        self.assertEqual(ensemble.metadata[side + '_attempted_samples'], 128)
                ratio = curves['in_vivo'] / curves['in_vitro']
                np.testing.assert_allclose(ensemble.metadata['ratio_draws'], ratio)
                np.testing.assert_allclose(ensemble.value_draws, self.prediction.value * ratio)
                np.testing.assert_array_equal(ensemble.value_draws, repeated.value_draws)
                self.assertEqual(ensemble.metadata['model_pair'], pair_metadata(pair))

    def test_explicit_same_pair_preserves_legacy_predictions_intervals_and_draws(self):
        legacy = options(in_vivo_parameters={'a': 1.2, 'b': -.08},
                         in_vivo_covariance=np.diag([1e-5, 1e-6]))
        legacy.pop('model_pair')
        legacy['model_name'] = 'exponential'
        pair = Approach2ModelPair('exponential', 'exponential')
        for operation in (predict_value_ratio, predict_value_ratio_with_uncertainty, sample_value_ratio_trajectories):
            arguments = nominal_options(legacy) if operation is predict_value_ratio else legacy
            expected = operation(self.prediction, **arguments)
            for keep_legacy_name in (False, True):
                with self.subTest(operation=operation.__name__, keep_legacy_name=keep_legacy_name):
                    explicit = dict(arguments, model_pair=pair)
                    if not keep_legacy_name:
                        explicit.pop('model_name')
                    actual = operation(self.prediction, **explicit)
                    if operation is sample_value_ratio_trajectories:
                        np.testing.assert_array_equal(actual.value_draws, expected.value_draws)
                        np.testing.assert_array_equal(actual.time_draws, expected.time_draws)
                        self.assertEqual(set(actual.metadata), set(expected.metadata))
                        self.assertNotIn('model_pair', actual.metadata)
                        actual, reference = actual.central, expected.central
                    else:
                        reference = expected
                    for field in ('in_vivo_value', 'scaling_factor', 'value_lower', 'value_upper'):
                        np.testing.assert_array_equal(getattr(actual, field), getattr(reference, field))
                    self.assertEqual(actual.model_name, 'exponential')
                    self.assertNotIn('model_pair', actual.auxiliary)

    def test_invalid_model_arguments_fail_before_sampling_fallback(self):
        for operation in (predict_value_ratio, predict_value_ratio_with_uncertainty, sample_value_ratio_trajectories):
            arguments = nominal_options(options()) if operation is predict_value_ratio else options()
            arguments.pop('model_pair')
            for identity in ({}, {'model_pair': PAIR.key}, {'model_pair': PAIR, 'model_name': 'exponential'}):
                with self.subTest(operation=operation.__name__, identity=identity):
                    with self.assertRaises((TypeError, ValueError)):
                        operation(self.prediction, **dict(arguments, **identity))

    def test_zero_and_nonfinite_denominators_remain_unavailable_without_a_floor(self):
        prediction = TimeCourse([0.], [.2])
        for denominator in (0., np.inf, np.nan):
            with self.subTest(denominator=denominator), np.errstate(all='ignore'):
                result = predict_value_ratio_with_uncertainty(prediction, **options(
                    in_vitro_parameters={'a': denominator, 'b': 0.},
                    in_vitro_covariance=np.zeros((2, 2))))
                self.assertFalse(result.available)
                self.assertTrue(np.isnan(result.in_vivo_value[0]))
                self.assertTrue(np.isnan(result.value_lower[0]))
                self.assertIn('zero or nonfinite fitted in vitro', result.status[0])
        tiny = predict_value_ratio_with_uncertainty(prediction, **options(
            in_vitro_parameters={'a': 1e-12, 'b': 0.}, in_vitro_covariance=np.zeros((2, 2)),
            in_vivo_parameters={'a': 1e-12, 'b': 0., 'c': 1.}, in_vivo_covariance=np.zeros((3, 3))))
        np.testing.assert_array_equal(tiny.in_vivo_value, prediction.value)
        np.testing.assert_array_equal(tiny.value_lower, prediction.value)

    def test_denominator_interval_crossing_zero_withholds_bounds_but_keeps_center(self):
        result = predict_value_ratio_with_uncertainty(TimeCourse([0.], [.2]), **options(
            in_vitro_parameters={'a': .05, 'b': 0.}, in_vitro_covariance=np.diag([.04, 0.])))
        self.assertTrue(np.isfinite(result.in_vivo_value[0]))
        self.assertTrue(np.isnan(result.value_lower[0]) and np.isnan(result.value_upper[0]))
        self.assertLess(result.auxiliary['denominator_lower'][0], 0.)
        self.assertGreater(result.auxiliary['denominator_upper'][0], 0.)
        self.assertEqual(result.auxiliary['interval_valid_samples'][0], 257)
        self.assertIn('denominator interval includes zero', result.auxiliary['interval_status'][0])

    def test_bad_component_covariance_or_order_keeps_the_nominal_prediction(self):
        expected = predict_value_ratio(self.prediction, **nominal_options(options()))
        changes = ({'in_vivo_covariance': np.zeros((2, 2))},
                   {'in_vivo_covariance': np.full((3, 3), np.nan)},
                   {'in_vivo_parameters': {'c': 1.3, 'a': 1.2, 'b': -.08}})
        for change in changes:
            with self.subTest(change=change):
                result = predict_value_ratio_with_uncertainty(self.prediction, **options(**change))
                np.testing.assert_array_equal(result.in_vivo_value, expected.in_vivo_value)
                self.assertTrue(np.isnan(result.value_lower).all())
                self.assertEqual(result.auxiliary['interval_total_samples'], 0)
                self.assertTrue(result.auxiliary['interval_sampling_error'])
                self.assertEqual(result.auxiliary['model_pair'], pair_metadata())

    def test_input_uncertainty_is_scaled_once_and_future_noise_is_added_separately(self):
        pair = Approach2ModelPair('exponential', 'exponential_normalized')
        uncertainty = resolve_observation_uncertainty(
            ObservationUncertainty(.03, response_kind='mean', replicate_counts=[4, 9]), 2)
        prediction = TimeCourse([1., 2.], [-.2, 0.], observation_uncertainty=uncertainty)
        arguments = options(model_pair=pair, in_vitro_parameters={'a': .5, 'b': 0.},
                            in_vitro_covariance=np.zeros((2, 2)), in_vivo_parameters={'b': 0.},
                            in_vivo_covariance=np.zeros((1, 1)), n_samples=20000, random_state=19)
        ensemble = sample_value_ratio_trajectories(prediction, **arguments)
        baseline = predict_value_ratio_with_uncertainty(prediction, **arguments)
        future = predict_value_ratio_with_uncertainty(prediction, **arguments,
            future_observation_uncertainty=ObservationUncertainty(.04, response_kind='individual'))
        np.testing.assert_array_equal(ensemble.value_draws, 2.*ensemble.metadata['prediction_response_draws'])
        np.testing.assert_array_equal(baseline.in_vivo_value, 2.*prediction.value)
        bounds = np.percentile(ensemble.value_draws, [2.5, 97.5], axis=0)
        np.testing.assert_array_equal(baseline.value_lower, bounds[0])
        np.testing.assert_array_equal(baseline.value_upper, bounds[1])
        np.testing.assert_array_equal(future.auxiliary['propagated_value_lower'], baseline.value_lower)
        np.testing.assert_array_equal(future.auxiliary['propagated_value_upper'], baseline.value_upper)
        expected = 2.*prediction.value + norm.ppf([.025, .975])[:, None]*np.sqrt((2*.03)**2 + .04**2)
        np.testing.assert_allclose([future.value_lower, future.value_upper], expected, atol=.004)
        self.assertEqual(baseline.auxiliary['prediction_input_uncertainty']['replicate_counts'], [4, 9])
        self.assertFalse(baseline.auxiliary['future_observation_variability_included'])
        self.assertTrue(future.auxiliary['future_observation_variability_included'])
        self.assertEqual(future.auxiliary['model_pair'], pair_metadata(pair))

    def test_fitted_api_predictions_and_ensembles_preserve_each_uncertainty_source(self):
        time = np.linspace(0., 6., 8)
        disturbance = np.array([0., .002, -.003, .004, -.002, .001, -.001, .002])
        prediction_error = resolve_observation_uncertainty(ObservationUncertainty(.025, response_kind='mean'), 3)
        prediction = TimeCourse([1., 2., 3.], [.8, .6, .4], observation_uncertainty=prediction_error)
        for weighted_side in ('in_vitro', 'in_vivo'):
            with self.subTest(weighted_side=weighted_side), warnings.catch_warnings():
                warnings.filterwarnings('ignore', message='Mean of empty slice', category=RuntimeWarning)
                prepared = prepare_data(time, np.exp(-.2*time) + disturbance,
                    2.*time, 1.2*np.exp(-.08*(2.*time)**1.3) + disturbance,
                    selected_interpolation=['none'], **{weighted_side + '_uncertainty':
                        ObservationUncertainty(.02, response_kind='mean', replicate_counts=4)})
                with (patch.dict(models['exponential'], {'initial_guess': lambda t, y: [1., -.2]}),
                      patch.dict(models['stretched_exponential'], {'initial_guess': lambda t, y: [1.2, -.08, 1.3]})):
                    analysis = fit_ivivc(prepared, selections=PAIR.key, selected_metrics=['rmse'], analysis_config=CONFIG)
                self.assertFalse(analysis.errors)
                arguments = dict(methods={'approach2': 'value_ratio'}, n_samples=64, random_state=19)
                for operation in (predict_in_vivo, generate_trajectory_ensembles):
                    batch = operation(analysis, prediction, **arguments)
                    repeated = operation(analysis, prediction, **arguments)
                    self.assertFalse(batch.errors)
                    self.assertEqual(batch.successful_keys, (PAIR.key + ':value_ratio',))
                    result, reference = batch[batch.successful_keys[0]], repeated[batch.successful_keys[0]]
                    if operation is generate_trajectory_ensembles:
                        np.testing.assert_array_equal(result.value_draws, reference.value_draws)
                        self.assertEqual(result.metadata['model_pair'], pair_metadata())
                        self.assertEqual(result.metadata['calibration_uncertainty'], result.central.auxiliary['calibration_uncertainty'])
                        result, reference = result.central, reference.central
                    else:
                        interval_result = result
                    np.testing.assert_array_equal(result.in_vivo_value, reference.in_vivo_value)
                    self.assertIsNone(result.model_name)
                    self.assertEqual(result.auxiliary['model_pair'], pair_metadata())
                    self.assertTrue(result.auxiliary['prediction_input_uncertainty_propagated'])
                    self.assertFalse(result.auxiliary['future_observation_variability_included'])
                    for side, metadata in result.auxiliary['calibration_uncertainty'].items():
                        self.assertEqual(metadata['covariance_scaling'], 'absolute' if side == weighted_side else 'residual_scaled')
                        if side == weighted_side:
                            self.assertEqual(metadata['observation_uncertainty']['uncertainty_kind'], 'sem')
                            self.assertEqual(metadata['observation_uncertainty']['replicate_counts'], [4]*len(time))
                        else:
                            self.assertIsNone(metadata['observation_uncertainty'])
                future_source = ('calibration' if weighted_side == 'in_vivo' else
                                 ObservationUncertainty(.03, response_kind='individual'))
                future = predict_in_vivo(analysis, prediction, **arguments,
                    future_observation_uncertainty=future_source)[PAIR.key + ':value_ratio']
                np.testing.assert_array_equal(future.in_vivo_value, interval_result.in_vivo_value)
                np.testing.assert_array_equal(future.auxiliary['propagated_value_lower'], interval_result.value_lower)
                self.assertTrue(future.auxiliary['future_observation_variability_included'])
                self.assertEqual(future.auxiliary['calibration_uncertainty'], interval_result.auxiliary['calibration_uncertainty'])


if __name__ == '__main__':
    unittest.main()
