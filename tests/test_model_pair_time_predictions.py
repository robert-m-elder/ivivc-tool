"""Mixed time predictions use independent tau models and the in vivo inverse."""

from dataclasses import asdict
from importlib.util import find_spec
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.special import gamma

import ivivc_core.uncertainty as uncertainty_core
from ivivc_core import (
    Approach2ModelPair, IVIVCAnalysis, IVIVCModelFit, ObservationUncertainty,
    ParameterSamples, PreparedIVIVCData, ProfileFit, TimeCourse,
    generate_trajectory_ensembles, get_model_spec, predict_in_vivo,
    resolve_observation_uncertainty,
)
from ivivc_core.predictions import predict_inverse_response, predict_tau_ratio
from ivivc_core.uncertainty import (
    sample_inverse_response_trajectories, sample_tau_ratio_trajectories,
)
from utilities.time_constants import evaluate_tau


PAIR = Approach2ModelPair('exponential', 'stretched_exponential')
PARAMETERS = {
    'exponential': {'a': 1., 'b': -.2},
    'exponential_normalized': {'b': -.2},
    'stretched_exponential': {'a': 1.2, 'b': -.04, 'c': 2.},
    'mass_loss_one_phase': {'y0': 1., 'A': 1., 't50': 5., 's': 1.},
    'double_exponential': dict(zip(get_model_spec('double_exponential').parameter_names,
                                  [1., -.1, .2, 0.])),
}


def pair_metadata(pair=PAIR):
    return dict(in_vitro_model=pair.in_vitro_model, in_vivo_model=pair.in_vivo_model)


def tau_options(pair=PAIR, count=12):
    result = dict(model_pair=pair, n_samples=count, random_state=123)
    for side, model in (('in_vitro', pair.in_vitro_model), ('in_vivo', pair.in_vivo_model)):
        parameters = PARAMETERS[model].copy()
        result[side + '_parameters'] = parameters
        result[side + '_covariance'] = np.eye(len(parameters))*1e-7
    return result


def point_tau_options(arguments):
    pair = arguments['model_pair']
    values, diagnostics = [], []
    for side, model in (('in_vitro', pair.in_vitro_model), ('in_vivo', pair.in_vivo_model)):
        tau, reason = evaluate_tau(get_model_spec(model).model_function,
                                   list(arguments[side + '_parameters'].values()))
        # The primitive's existing tau input contract reads nominal .n values;
        # this record performs no uncertainty arithmetic.
        values.append(SimpleNamespace(n=tau, s=0.))
        diagnostics.append({'reason': reason})
    return dict(arguments, tau_values=values, tau_diagnostics=diagnostics)


def inverse_options(pair=PAIR, count=16):
    parameters = PARAMETERS[pair.in_vivo_model].copy()
    return dict(model_pair=pair, parameters=parameters,
                covariance=np.eye(len(parameters))*1e-7,
                calibration_time_range=(0., 10.), n_samples=count, random_state=123)


def analysis(pair=PAIR, weighted_side=None):
    """Explicit fitted-component fixtures; propagation uses real numerical code."""
    profiles, courses = {}, {}
    for side, model in (('in_vitro', pair.in_vitro_model), ('in_vivo', pair.in_vivo_model)):
        spec, parameters = get_model_spec(model), PARAMETERS[model].copy()
        time = np.linspace(0., 10., 8)
        response = spec.model_function(time, **parameters)
        supplied = (resolve_observation_uncertainty(
            ObservationUncertainty(.02, response_kind='mean', replicate_counts=4), len(time))
            if side == weighted_side else None)
        tau, reason = evaluate_tau(spec.model_function, list(parameters.values()))
        courses[side] = TimeCourse(time, response, observation_uncertainty=supplied)
        profiles[side] = ProfileFit(
            model_name=model, time=time, response=response, parameter_names=spec.parameter_names,
            parameters=parameters, covariance=np.eye(len(parameters))*1e-7,
            initial_parameters=np.array(list(parameters.values())), fitted_values=response,
            residuals=np.zeros(len(time)), residual_dof=len(time)-len(parameters),
            fit_metrics={}, cv_scores={}, cv_means={}, tau_estimate=tau, tau_sd=0.,
            tau_diagnostics={'reason': reason}, observation_uncertainty=supplied,
            fit_diagnostics={'covariance_scaling': 'absolute' if supplied is not None else 'residual_scaled'},
        )
    fit = IVIVCModelFit('approach2', in_vitro_fit=profiles['in_vitro'], in_vivo_fit=profiles['in_vivo'])
    return IVIVCAnalysis(PreparedIVIVCData(courses['in_vitro'], courses['in_vivo']), {pair.key: fit})


class ModelPairTimePredictionTests(unittest.TestCase):
    def setUp(self):
        self.prediction = TimeCourse([1., 2., 3.], [.8, .6, .4])

    def test_tau_ratio_matches_distinct_analytic_integrals_and_component_draws(self):
        for pair in (PAIR, Approach2ModelPair(PAIR.in_vivo_model, PAIR.in_vitro_model)):
            with self.subTest(pair=pair):
                arguments = tau_options(pair)
                ensemble = sample_tau_ratio_trajectories(self.prediction, **arguments)
                point = predict_tau_ratio(self.prediction, **point_tau_options(arguments))
                taus = {}
                for side, model in (('in_vitro', pair.in_vitro_model), ('in_vivo', pair.in_vivo_model)):
                    values = ensemble.metadata[side + '_parameter_samples']
                    parameters = arguments[side + '_parameters']
                    self.assertEqual(values.shape, (12, len(parameters)))
                    if model == 'exponential':
                        expected_draws = -1./values[:, 1]
                        taus[side] = -1./parameters['b']
                    else:
                        expected_draws = gamma(1.+1./values[:, 2])/(-values[:, 1])**(1./values[:, 2])
                        taus[side] = gamma(1.+1./parameters['c'])/(-parameters['b'])**(1./parameters['c'])
                    np.testing.assert_allclose(ensemble.metadata[side + '_tau_draws'], expected_draws, rtol=1e-8)
                ratio = taus['in_vivo']/taus['in_vitro']
                np.testing.assert_allclose(point.in_vivo_time, ratio*self.prediction.time)
                np.testing.assert_allclose(ensemble.central.in_vivo_time, point.in_vivo_time)
                expected = ensemble.metadata['in_vivo_tau_draws']/ensemble.metadata['in_vitro_tau_draws']
                np.testing.assert_allclose(ensemble.time_draws, expected[:, None]*self.prediction.time)
                np.testing.assert_array_equal(point.in_vivo_value, self.prediction.value)
                np.testing.assert_allclose(point.time_lower, np.percentile(ensemble.time_draws, 2.5, axis=0))
                self.assertEqual(point.auxiliary['model_pair'], pair_metadata(pair))
                self.assertEqual(ensemble.metadata['model_pair'], pair_metadata(pair))

    def test_tau_sampling_failure_preserves_the_nominal_mixed_prediction(self):
        arguments = tau_options()
        arguments['in_vivo_covariance'] = np.full((3, 3), np.nan)
        result = predict_tau_ratio(self.prediction, **point_tau_options(arguments))
        self.assertTrue(result.available)
        self.assertTrue(np.isfinite(result.in_vivo_time).all())
        self.assertTrue(np.isnan(result.time_lower).all())
        self.assertTrue(result.auxiliary['interval_sampling_error'])
        self.assertEqual(result.auxiliary['model_pair'], pair_metadata())

    def test_unsupported_or_divergent_tau_identifies_its_component(self):
        for model in ('mass_loss_one_phase', 'double_exponential'):
            for side in ('in_vitro', 'in_vivo'):
                with self.subTest(model=model, side=side):
                    names = (model, 'exponential') if side == 'in_vitro' else ('exponential', model)
                    pair = Approach2ModelPair(*names)
                    arguments = tau_options(pair, count=2)
                    for environment in ('in_vitro', 'in_vivo'):
                        arguments[environment + '_covariance'] *= 0.
                    point = predict_tau_ratio(self.prediction, **point_tau_options(arguments))
                    ensemble = sample_tau_ratio_trajectories(self.prediction, **arguments)
                    for result in (point, ensemble.central):
                        self.assertFalse(result.available)
                        self.assertIn(side.replace('_', ' '), result.skip_reason)
                        self.assertIn(model, result.skip_reason)
                        self.assertEqual(result.auxiliary['model_pair'], pair_metadata(pair))
                    self.assertFalse(ensemble.valid_draws.any())
                    self.assertTrue(np.isnan(ensemble.metadata[side + '_tau_draws']).all())

    def test_extreme_finite_component_taus_cannot_produce_a_zero_or_infinite_ratio(self):
        for vitro, vivo in ((1e-300, 1e300), (1e300, 1e-300)):
            with self.subTest(vitro=vitro, vivo=vivo):
                arguments = tau_options(count=2)
                with patch.object(uncertainty_core, '_tau_from_parameter_vector',
                                  side_effect=[vitro, vitro, vivo, vivo, vitro, vivo]):
                    result = sample_tau_ratio_trajectories(self.prediction, **arguments)
                self.assertFalse(result.central.available)
                self.assertFalse(result.valid_draws.any())
                self.assertTrue(np.isnan(result.time_draws).all())
                self.assertEqual(result.central.auxiliary['model_pair'], pair_metadata())

    def test_inverse_uses_the_actual_vivo_model_and_ignores_vitro_choice(self):
        arguments = inverse_options()
        expected = (-np.log(self.prediction.value/1.2)/.04)**.5
        first = predict_inverse_response(self.prediction, **arguments, residuals=[])
        np.testing.assert_allclose(first.in_vivo_time, expected, atol=1e-7)
        other_pair = Approach2ModelPair('exponential_normalized', 'stretched_exponential')
        second = predict_inverse_response(self.prediction, **dict(arguments, model_pair=other_pair), residuals=[])
        np.testing.assert_array_equal(first.in_vivo_time, second.in_vivo_time)
        np.testing.assert_array_equal(first.time_lower, second.time_lower)
        first_analysis, other_analysis = analysis(), analysis(other_pair)
        first_analysis.model_results[other_pair.key] = other_analysis[other_pair.key]
        outputs = predict_in_vivo(first_analysis, self.prediction,
            methods={'approach2': 'observed_response_inverse'}, n_samples=8, random_state=19)
        self.assertFalse(outputs.errors)
        for pair in (PAIR, other_pair):
            result = outputs[pair.key + ':observed_response_inverse']
            np.testing.assert_allclose(result.in_vivo_time, expected, atol=1e-7)
            self.assertEqual(result.auxiliary['model_pair'], pair_metadata(pair))
            self.assertIsNone(result.model_name)

    def test_inverse_conditional_and_strict_intervals_retain_draw_failures(self):
        pair = Approach2ModelPair('stretched_exponential', 'exponential')
        arguments = inverse_options(pair, count=10)
        arguments['parameters'] = {'a': 1., 'b': -.1}
        values = np.column_stack((np.r_[np.linspace(.9, 1.1, 8), .5, .5], np.full(10, -.1)))
        prediction = TimeCourse([1., 2.], [.8, .2])
        with patch.object(uncertainty_core, 'sample_parameter_sets',
                          return_value=ParameterSamples(('a', 'b'), values)):
            conditional = predict_inverse_response(prediction, **arguments, residuals=[],
                interval_policy='conditional', min_valid_fraction=.8)
            strict = predict_inverse_response(prediction, **arguments, residuals=[], interval_policy='strict')
        np.testing.assert_array_equal(conditional.in_vivo_time, strict.in_vivo_time)
        self.assertEqual(conditional.auxiliary['interval_valid_samples'].tolist(), [8, 10])
        self.assertEqual(conditional.auxiliary['interval_conditional'].tolist(), [True, False])
        expected = np.percentile(10.*np.log(values[:8, 0]/.8), [2.5, 97.5])
        np.testing.assert_allclose([conditional.time_lower[0], conditional.time_upper[0]], expected)
        self.assertTrue(np.isnan(strict.time_lower[0]))
        self.assertTrue(np.isfinite(strict.time_lower[1]))
        self.assertEqual(sum(conditional.auxiliary['inverse_failed_draw_reasons'][0].values()), 2)

    def test_inverse_extrapolation_and_nominal_support_masks_are_preserved(self):
        prediction = TimeCourse([1., 2., 3.], [.8, .02, 1.4])
        arguments = inverse_options(count=8)
        arguments['covariance'] *= 0.
        allowed = predict_inverse_response(prediction, **arguments, residuals=[])
        restricted = predict_inverse_response(prediction, **arguments, residuals=[], allow_extrapolation=False)
        self.assertTrue(np.isfinite(allowed.in_vivo_time[:2]).all())
        self.assertTrue(np.isnan(allowed.in_vivo_time[2]))
        self.assertTrue(np.isnan(restricted.in_vivo_time[1:]).all())
        self.assertIn('extrapolated', allowed.status[1])
        prediction.observation_uncertainty = resolve_observation_uncertainty(
            ObservationUncertainty(.2, response_kind='mean'), 3)
        ensemble = sample_inverse_response_trajectories(prediction, **arguments)
        self.assertTrue(np.isnan(ensemble.time_draws[:, 2]).all())
        self.assertEqual(ensemble.metadata['central_supported'].tolist(), [True, True, False])

    def test_legacy_and_explicit_same_calls_match_for_all_time_primitives(self):
        pair = Approach2ModelPair('exponential', 'exponential')
        operations = (
            (predict_tau_ratio, point_tau_options(tau_options(pair, count=4))),
            (sample_tau_ratio_trajectories, tau_options(pair, count=4)),
            (predict_inverse_response, dict(inverse_options(pair, count=4), residuals=[])),
            (sample_inverse_response_trajectories, inverse_options(pair, count=4)),
        )
        for operation, arguments in operations:
            with self.subTest(operation=operation.__name__):
                legacy = dict(arguments, model_name='exponential')
                legacy.pop('model_pair')
                expected = operation(self.prediction, **legacy)
                actual = operation(self.prediction, **arguments)
                np.testing.assert_equal(asdict(actual), asdict(expected))

    def test_time_primitives_reject_missing_or_conflicting_pair_arguments(self):
        operations = (
            (predict_tau_ratio, point_tau_options(tau_options(count=2))),
            (sample_tau_ratio_trajectories, tau_options(count=2)),
            (predict_inverse_response, dict(inverse_options(count=2), residuals=[])),
            (sample_inverse_response_trajectories, inverse_options(count=2)),
        )
        for operation, arguments in operations:
            arguments.pop('model_pair')
            for identity in ({}, {'model_pair': PAIR.key}, {'model_pair': PAIR, 'model_name': 'exponential'}):
                with self.subTest(operation=operation.__name__, identity=identity):
                    with self.assertRaises((TypeError, ValueError)):
                        operation(self.prediction, **dict(arguments, **identity))

    def test_input_and_future_uncertainty_keep_time_and_response_roles_separate(self):
        prediction = TimeCourse([1., 2., 3.], [.8, .6, .4], observation_uncertainty=
            resolve_observation_uncertainty(ObservationUncertainty(.02, response_kind='mean', replicate_counts=4), 3))
        tau_arguments = tau_options(count=12)
        fixed_tau = sample_tau_ratio_trajectories(self.prediction, **tau_arguments)
        noisy_tau = sample_tau_ratio_trajectories(prediction, **tau_arguments)
        np.testing.assert_array_equal(noisy_tau.time_draws, fixed_tau.time_draws)
        self.assertFalse(np.array_equal(noisy_tau.value_draws, fixed_tau.value_draws))
        inverse_arguments = inverse_options(count=12)
        inverse_arguments['covariance'] *= 0.
        inverse = sample_inverse_response_trajectories(prediction, **inverse_arguments)
        np.testing.assert_allclose(inverse.time_draws, (-np.log(inverse.value_draws/1.2)/.04)**.5, atol=1e-7)
        for operation, arguments in (
            (predict_tau_ratio, point_tau_options(tau_arguments)),
            (predict_inverse_response, dict(inverse_arguments, residuals=[])),
        ):
            with self.subTest(operation=operation.__name__):
                baseline = operation(prediction, **arguments)
                future = operation(prediction, **arguments,
                    future_observation_uncertainty=ObservationUncertainty(.04, response_kind='individual'))
                np.testing.assert_array_equal(future.in_vivo_time, baseline.in_vivo_time)
                np.testing.assert_array_equal(future.time_lower, baseline.time_lower)
                np.testing.assert_array_equal(future.in_vivo_value, prediction.value)
                self.assertTrue(future.auxiliary['future_observation_variability_included'])
                self.assertEqual(future.auxiliary['model_pair'], pair_metadata())
                self.assertEqual(future.auxiliary['prediction_input_uncertainty']['replicate_counts'], [4, 4, 4])

    def test_api_ensembles_keep_other_methods_when_one_tau_is_unsupported(self):
        pair = Approach2ModelPair('mass_loss_one_phase', 'exponential')
        fitted = analysis(pair, weighted_side='in_vitro')
        outputs = generate_trajectory_ensembles(fitted, self.prediction, n_samples=4, random_state=19)
        self.assertFalse(outputs.errors)
        self.assertEqual(len(outputs.results), 3)
        self.assertFalse(outputs[pair.key + ':tau_ratio'].central.available)
        for method in ('value_ratio', 'observed_response_inverse'):
            self.assertTrue(outputs[pair.key + ':' + method].central.available)
        for ensemble in outputs.results.values():
            self.assertEqual(ensemble.metadata['model_pair'], pair_metadata(pair))
            sources = ensemble.metadata['calibration_uncertainty']
            self.assertEqual(sources['in_vitro']['covariance_scaling'], 'absolute')
            self.assertEqual(sources['in_vivo']['covariance_scaling'], 'residual_scaled')

    @unittest.skipUnless(find_spec('uncertainties') is not None, 'requires declared uncertainties dependency')
    def test_api_point_predictions_enable_all_mixed_methods_and_isolate_tau_failure(self):
        for pair in (PAIR, Approach2ModelPair('mass_loss_one_phase', 'exponential')):
            with self.subTest(pair=pair):
                fitted = analysis(pair, weighted_side='in_vivo')
                outputs = predict_in_vivo(fitted, self.prediction, n_samples=4, random_state=19)
                self.assertFalse(outputs.errors)
                self.assertEqual(len(outputs.results), 3)
                self.assertEqual(outputs[pair.key + ':tau_ratio'].available, pair == PAIR)
                for method in ('value_ratio', 'observed_response_inverse'):
                    self.assertTrue(outputs[pair.key + ':' + method].available)
                for result in outputs.results.values():
                    self.assertEqual(result.auxiliary['model_pair'], pair_metadata(pair))
                    self.assertIsNone(result.model_name)
                    self.assertEqual(result.auxiliary['calibration_uncertainty']['in_vivo']['covariance_scaling'], 'absolute')


if __name__ == '__main__':
    unittest.main()
