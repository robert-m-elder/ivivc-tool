"""Small numerical regressions for search cleanup and method-specific tau work.

These checks compare seeded fits and selected outputs; no large sweep or
performance benchmark is run here.
"""

from importlib.util import find_spec
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import warnings

import numpy as np
from scipy.optimize import minimize

from ivivc_core import (
    Approach2ModelPair, TimeCourse, fit_ivivc, predict_in_vivo, prepare_ivivc_data,
)
from ivivc_core.fitting import calculate_tau_with_uncertainty
from study_design_core import assess_ivivc_calibration
from utilities.evaluation import auto_grid_search, _sample_log_uniform_real_space
from test_study_design_calibration_assessment import calibration_pair


CONFIG = dict(cv_scheme='none', grid_search_num_points=2,
              grid_search_num_cores=1, grid_search_param_min=-1.,
              grid_search_param_max=1., grid_search_random_state=13)


class SearchCleanupTests(unittest.TestCase):
    def test_original_multistart_objective_selects_the_identical_seeded_solution(self):
        x = np.linspace(.25, 3., 7)
        initial = np.array([[1.1, -.3]])
        for family in ('power', 'exponential'):
            def model(time, amplitude, shape):
                return amplitude * (time**shape if family == 'power' else np.exp(shape*time))
            y = model(x, 1.2, -.4) + np.array([0., .003, -.002, .001, -.003, .002, -.001])
            for sigma in (None, np.linspace(.02, .05, len(x))):
                with self.subTest(family=family, weighted=sigma is not None):
                    # The previous objective is retained here as a numerical
                    # reference, including its per-evaluation warning scope.
                    def original_objective(parameters):
                        with warnings.catch_warnings():
                            warnings.simplefilter('ignore', RuntimeWarning)
                            try:
                                predicted = model(x, *parameters)
                                if np.any(np.isnan(predicted)) or np.any(np.isinf(predicted)):
                                    return np.inf
                                residuals = y - predicted
                                if sigma is not None:
                                    residuals = residuals / sigma
                                return np.sum(residuals**2)
                            except Exception:
                                return np.inf
                    starts = np.vstack([_sample_log_uniform_real_space(
                        -1., 1., (2, 2), np.random.default_rng(13)), initial])
                    expected = min((minimize(original_objective, start, method='Nelder-Mead')
                                    for start in starts), key=lambda result: result.fun).x
                    actual = auto_grid_search(model, x, y, param_min=-1., param_max=1.,
                        num_points=2, num_cores=1, random_state=13,
                        initial_points=initial, sigma=sigma)
                    np.testing.assert_array_equal(actual, expected)

    def test_weighting_invalid_models_and_warning_restoration_are_preserved(self):
        seen = []
        def model(time, marker):
            if marker == 1: return np.full(len(time), np.nan)
            if marker == 2: return np.full(len(time), np.inf)
            if marker == 3: raise ValueError('invalid model parameters')
            if marker == 4: warnings.warn('model runtime warning', RuntimeWarning)
            if marker == 5: return 1.
            return np.arange(len(time), dtype=float)
        def inspect_objective(objective, start, method):
            self.assertEqual(method, 'Nelder-Mead')
            seen.extend(objective(np.array([marker])) for marker in range(6))
            return SimpleNamespace(x=np.array([0.]), fun=seen[0])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always', RuntimeWarning)
            previous_filters = list(warnings.filters)
            with patch('utilities.evaluation.sp.optimize.minimize', side_effect=inspect_objective):
                result = auto_grid_search(model, np.arange(3.), np.array([1., 2., 5.]),
                    sigma=np.array([1., 2., 1.]), num_points=1, num_cores=1)
            self.assertEqual(warnings.filters, previous_filters)
            self.assertFalse(caught)
        np.testing.assert_array_equal(result, [0.])
        np.testing.assert_array_equal(seen, [10.25, np.inf, np.inf, np.inf, 10.25, 16.25])


class MethodSpecificTauTests(unittest.TestCase):
    def setUp(self):
        context = warnings.catch_warnings()
        context.__enter__()
        warnings.filterwarnings('ignore', message='Mean of empty slice', category=RuntimeWarning)
        self.addCleanup(context.__exit__, None, None, None)
        self.vitro, self.vivo = calibration_pair()
        self.prepared = prepare_ivivc_data(self.vitro, self.vivo, selected_interpolation=['none'])

    def analyze(self, **changes):
        options = dict(selections='approach2:exponential', selected_metrics=['rmse'],
                       analysis_config=CONFIG, fail_fast=True)
        options.update(changes)
        return fit_ivivc(self.prepared, **options)

    def test_default_retains_tau_and_explicit_skip_preserves_component_fits_and_outputs(self):
        with patch('ivivc_core.fitting.calculate_tau_with_uncertainty',
                   wraps=calculate_tau_with_uncertainty) as tau:
            baseline = self.analyze()
            self.assertEqual(tau.call_count, 2)
            tau.reset_mock()
            reduced = self.analyze(calculate_tau=False)
            self.assertEqual(tau.call_count, 0)
        for side in ('in_vitro_fit', 'in_vivo_fit'):
            expected = getattr(baseline['approach2:exponential'], side)
            actual = getattr(reduced['approach2:exponential'], side)
            for field in ('parameter_vector', 'covariance', 'fitted_values', 'residuals', 'initial_parameters'):
                np.testing.assert_array_equal(getattr(actual, field), getattr(expected, field))
            np.testing.assert_equal(actual.fit_metrics, expected.fit_metrics)
            self.assertIsNotNone(expected.tau_estimate)
            self.assertIsNone(actual.tau_estimate)
            self.assertIsNone(actual.tau_sd)
        target = TimeCourse(np.array([1., 2.]), np.array([.85, .8]))
        for method in ('value_ratio', 'observed_response_inverse'):
            with self.subTest(method=method):
                predictions = [predict_in_vivo(analysis, target, methods={'approach2': method},
                    n_samples=8, random_state=19, fail_fast=True)['approach2:exponential:' + method]
                    for analysis in (baseline, reduced)]
                for field in ('in_vivo_time', 'in_vivo_value', 'time_lower', 'time_upper',
                              'value_lower', 'value_upper'):
                    np.testing.assert_array_equal(getattr(predictions[0], field), getattr(predictions[1], field))

    def test_assessor_omits_tau_for_ratio_and_inverse_including_independent_targets(self):
        for method in ('value_ratio', 'observed_response_inverse'):
            with self.subTest(method=method), patch(
                    'ivivc_core.fitting.calculate_tau_with_uncertainty',
                    side_effect=AssertionError('Non-tau method requested time constants.')):
                options = dict(evaluation_times=[1., 2.]) if method == 'value_ratio' else dict(response_levels=[.85, .8])
                result = assess_ivivc_calibration(self.vitro, self.vivo, model_name='exponential',
                    method=method, prediction=TimeCourse(np.array([1., 2.]), np.array([.85, .8])),
                    analysis_config=CONFIG, n_samples=8, random_state=19, fail_fast=True, **options)
                self.assertFalse(result.errors)
                self.assertTrue(result.relationship.interval_available.all())
                self.assertTrue(result.prediction.interval_available.all())
                self.assertIsNone(result.analysis['approach2:exponential'].in_vivo_fit.tau_estimate)

    def test_tau_ratio_still_computes_both_time_constants(self):
        with patch('ivivc_core.fitting.calculate_tau_with_uncertainty',
                   wraps=calculate_tau_with_uncertainty) as tau:
            actual = assess_ivivc_calibration(self.vitro, self.vivo, model_name='exponential',
                method='tau_ratio', analysis_config=CONFIG, n_samples=8, random_state=19)
            self.assertEqual(tau.call_count, 2)
        # Even without the optional uncertainties dependency used by prediction,
        # the real fitted time constants and sampled SDs must remain available.
        self.assertNotIn('fit', actual.errors)
        for side in ('in_vitro_fit', 'in_vivo_fit'):
            fit = getattr(actual.analysis['approach2:exponential'], side)
            self.assertTrue(np.isfinite(fit.tau_estimate))
            self.assertTrue(np.isfinite(fit.tau_sd))

    @unittest.skipIf(find_spec('uncertainties') is None, 'Tau-ratio prediction requires uncertainties.')
    def test_tau_ratio_keeps_both_time_constants_and_matches_default_api_prediction(self):
        with patch('ivivc_core.fitting.calculate_tau_with_uncertainty',
                   wraps=calculate_tau_with_uncertainty) as tau:
            actual = assess_ivivc_calibration(self.vitro, self.vivo, model_name='exponential',
                method='tau_ratio', analysis_config=CONFIG, n_samples=8, random_state=19, fail_fast=True)
            self.assertEqual(tau.call_count, 2)
        expected = predict_in_vivo(self.analyze(), TimeCourse(np.array([1.]), np.array([1.])),
            methods={'approach2': 'tau_ratio'}, n_samples=8, random_state=19,
            fail_fast=True)['approach2:exponential:tau_ratio']
        self.assertFalse(actual.errors)
        np.testing.assert_array_equal(actual.relationship.estimate, expected.in_vivo_time)
        np.testing.assert_array_equal(actual.relationship.lower, expected.time_lower)
        np.testing.assert_array_equal(actual.relationship.upper, expected.time_upper)

    def test_mixed_pairs_honor_the_skip_without_dropping_either_fit(self):
        pair = Approach2ModelPair('exponential', 'exponential_normalized')
        with patch('ivivc_core.fitting.calculate_tau_with_uncertainty',
                   side_effect=AssertionError('Unexpected time constants.')):
            result = self.analyze(selections=pair.key, calculate_tau=np.bool_(False))[pair.key]
        self.assertEqual(result.in_vitro_fit.model_name, 'exponential')
        self.assertEqual(result.in_vivo_fit.model_name, 'exponential_normalized')
        self.assertIsNone(result.in_vitro_fit.tau_estimate)
        self.assertIsNone(result.in_vivo_fit.tau_estimate)

    def test_non_boolean_tau_controls_are_rejected_before_fitting(self):
        for value in (None, 0, 'false'):
            with self.subTest(value=value), patch('ivivc_core.api.fit_profile') as fitter:
                with self.assertRaisesRegex(TypeError, 'calculate_tau'):
                    self.analyze(calculate_tau=value)
                fitter.assert_not_called()


if __name__ == '__main__':
    unittest.main()
