"""Small numerical checks for the three new deterministic starting hooks."""

import unittest
from unittest.mock import patch
import warnings

import numpy as np
from scipy.optimize import OptimizeWarning, curve_fit

from ivivc_core import TimeCourse, fit_profile, get_model_spec, iter_model_specs
from study_design_core import assess_ivivc_calibration, fit_model_once
from utilities.evaluation import auto_grid_search


MODELS = ('linear', 'linear_zero_intercept', 'power')
CONFIG = dict(cv_scheme='none', grid_search_num_points=0, grid_search_num_cores=1,
              grid_search_random_state=12345)


class LinearPowerInitializationTests(unittest.TestCase):
    def setUp(self):
        context = warnings.catch_warnings()
        context.__enter__()
        warnings.filterwarnings('ignore', message='Mean of empty slice', category=RuntimeWarning)
        self.addCleanup(context.__exit__, None, None, None)

    def profile(self, model, time, response, *, random_starts=0):
        return fit_profile(time, response, model_name=model, selected_metrics=['rmse'],
                           analysis_config=dict(CONFIG, grid_search_num_points=random_starts))

    def test_all_registered_models_now_offer_starting_hooks(self):
        self.assertTrue(all(spec.initial_guess is not None for spec in iter_model_specs()))

    def test_linear_start_matches_least_squares_with_signed_data_and_time_zero(self):
        time = np.array([-2., -1., 0., 1., 3.])
        response = np.array([5.9, 4.2, 2., -.2, -4.1])
        expected = np.linalg.lstsq(np.column_stack((np.ones(len(time)), time)), response, rcond=None)[0]
        actual = get_model_spec('linear').initial_guess(time, response)
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)

    def test_origin_and_power_starts_use_the_same_full_data_slope(self):
        time = np.array([-2., 0., 1., 2., 3.])
        response = np.array([3., 1., 0., -4., -6.])
        expected = np.dot(time, response) / np.dot(time, time)
        np.testing.assert_allclose(get_model_spec('linear_zero_intercept').initial_guess(time, response), [expected])
        np.testing.assert_allclose(get_model_spec('power').initial_guess(time, response), [expected, 1.])

    def test_finite_starting_estimates_survive_large_and_small_unit_scales(self):
        for time_scale, response_scale in ((1e150, 1e-150), (1e-150, 1e150), (1e-323, 1e-323)):
            time = np.array([0., 1., 2., 4.]) * time_scale
            response = np.array([0., 3., 6., 12.]) * response_scale
            expected = 3. * response_scale / time_scale
            for model in MODELS:
                with self.subTest(model=model, time_scale=time_scale):
                    start = get_model_spec(model).initial_guess(time, response)
                    slope = start[1] if model == 'linear' else start[0]
                    self.assertTrue(np.isfinite(start).all())
                    np.testing.assert_allclose(slope, expected, rtol=1e-12, atol=0.)

    def test_empty_constant_and_nonfinite_inputs_keep_guesses_finite_and_inputs_intact(self):
        pairs = (([], []), ([0.], [2.]), ([0., 0., 0.], [1., 2., 3.]),
                 ([2., 2., 2.], [1., 2., 3.]), ([0., 1., 2.], [0., 0., 0.]),
                 ([np.nan, np.inf], [1., np.nan]),
                 ([0., 1., 2., np.nan, np.inf], [-1., 0., 1., 99., -99.]))
        for model in MODELS:
            spec = get_model_spec(model)
            for raw_time, raw_response in pairs:
                with self.subTest(model=model, times=raw_time):
                    time, response = np.asarray(raw_time), np.asarray(raw_response)
                    before_time, before_response = time.copy(), response.copy()
                    first = spec.initial_guess(time, response)
                    second = spec.initial_guess(time, response)
                    self.assertEqual(first.shape, (len(spec.parameter_names),))
                    self.assertTrue(np.isfinite(first).all())
                    np.testing.assert_array_equal(first, second)
                    np.testing.assert_array_equal(time, before_time)
                    np.testing.assert_array_equal(response, before_response)

    def test_hooks_derive_starts_from_finite_pairs_without_discarding_zero_or_negative_responses(self):
        time = np.array([0., 1., 2., 3., np.nan, np.inf])
        response = np.array([-2., 0., 2., 4., 200., -300.])
        for model in MODELS:
            with self.subTest(model=model):
                hook = get_model_spec(model).initial_guess
                np.testing.assert_array_equal(hook(time, response), hook(time[:4], response[:4]))

    def test_zero_random_search_matches_analytic_linear_fits_and_direct_power_fit(self):
        time = np.array([0., .5, 1., 2., 3., 5., 8.])
        noise = np.array([.01, -.02, .01, .03, -.01, -.02, 0.])
        cases = (('linear', 1.5 - .7*time + noise),
                 ('linear_zero_intercept', -.7*time + noise),
                 ('power', 1.4*time**1.6 + noise))
        for model, response in cases:
            with self.subTest(model=model):
                spec = get_model_spec(model)
                actual = self.profile(model, time, response)
                if model == 'linear':
                    expected = np.linalg.lstsq(np.column_stack((np.ones(len(time)), time)), response, rcond=None)[0]
                elif model == 'linear_zero_intercept':
                    expected = [np.dot(time, response)/np.dot(time, time)]
                else:
                    expected, _ = curve_fit(spec.model_function, time, response, p0=[1., 1.])
                np.testing.assert_allclose(actual.parameter_vector, expected, rtol=1e-5, atol=1e-7)
                self.assertTrue(np.isfinite(actual.covariance).all())
                np.testing.assert_array_equal(actual.time, time)
                np.testing.assert_array_equal(actual.response, response)
                if model == 'power':
                    self.assertGreater(abs(actual.parameters['b'] - 1.), .5)

    def test_zero_random_fits_agree_with_prior_25_random_start_path(self):
        time = np.array([0., .5, 1., 2., 3., 5., 8.])
        noise = np.array([.01, -.02, .01, .03, -.01, -.02, 0.])
        for model, parameters in (('linear', [1.5, -.7]),
                                  ('linear_zero_intercept', [-.7]), ('power', [1.4, 1.6])):
            with self.subTest(model=model):
                spec = get_model_spec(model)
                response = spec.model_function(time, *parameters) + noise
                actual = self.profile(model, time, response)
                # Reproduce the previous path, when these three models had no
                # registered initial guesses, rather than adding the new start
                # to both sides of the regression comparison.
                previous_start = auto_grid_search(spec.model_function, time, response,
                    num_points=25, num_cores=1, random_state=12345)
                previous, covariance = curve_fit(spec.model_function, time, response, p0=previous_start)
                np.testing.assert_allclose(actual.parameter_vector, previous, rtol=1e-5, atol=1e-7)
                np.testing.assert_allclose(actual.covariance, covariance, rtol=2e-3, atol=1e-9)

    def test_shared_recovery_fitter_uses_hooks_without_grid_fallback(self):
        time = np.arange(7., dtype=float)
        for model, parameters in (('linear', [2., -.3]),
                                  ('linear_zero_intercept', [1.2]), ('power', [1.4, 1.6])):
            with self.subTest(model=model):
                spec = get_model_spec(model)
                response = spec.model_function(time, *parameters)
                with patch('study_design_core.fitting.auto_grid_search',
                           side_effect=AssertionError('Deterministic starts should suffice.')) as search:
                    fitted = fit_model_once(time, response, model_name=model,
                                            fallback_grid_search=False)
                search.assert_not_called()
                self.assertTrue(fitted.success, fitted.message)
                np.testing.assert_allclose(fitted.fitted_values, response, rtol=1e-5, atol=1e-7)

    def test_unweighted_guess_does_not_replace_final_weighted_fit(self):
        from ivivc_core import ObservationUncertainty
        time = np.array([0., 1., 2., 3., 4.])
        response = np.array([.2, 1., 2., 3., 20.])
        sigma = np.array([.1, .1, .1, .1, 10.])
        fit = fit_profile(time, response, model_name='linear_zero_intercept', selected_metrics=['rmse'],
            analysis_config=CONFIG, observation_uncertainty=ObservationUncertainty(sigma, response_kind='mean'))
        precision = 1./sigma**2
        denominator = np.dot(precision*time, time)
        expected = np.dot(precision*time, response)/denominator
        np.testing.assert_allclose(fit.parameter_vector, [expected], rtol=1e-6)
        np.testing.assert_allclose(fit.covariance, [[1./denominator]], rtol=1e-5)
        np.testing.assert_array_equal(fit.observation_uncertainty.sigma, sigma)

    def test_finite_neutral_start_does_not_hide_unidentified_zero_predictors(self):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', OptimizeWarning)
            fitted = self.profile('linear_zero_intercept', np.zeros(4), np.arange(4.))
        self.assertFalse(np.isfinite(fitted.covariance).all())
        self.assertFalse(fitted.fit_diagnostics['covariance_finite'])

    def test_approach1_assessment_supports_all_three_models_with_zero_random_starts(self):
        vitro_time = np.array([0., .5, 1., 2., 3., 5., 8.])
        response = np.linspace(1., .1, len(vitro_time))
        vitro = TimeCourse(vitro_time, response)
        for model, parameters in (('linear', [1.5, .7]),
                                  ('linear_zero_intercept', [1.2]), ('power', [1.4, 1.6])):
            with self.subTest(model=model):
                expected_times = get_model_spec(model).model_function(vitro_time, *parameters)
                vivo_time = expected_times + np.array([0., .002, -.001, .001, -.002, .001, 0.])
                assessed = assess_ivivc_calibration(vitro, TimeCourse(vivo_time, response),
                    approach_id='approach1', model_name=model, selected_interpolation=('none',),
                    evaluation_times=[1., 2., 3.], analysis_config=CONFIG, n_samples=4)
                self.assertFalse(assessed.errors)
                self.assertTrue(assessed.fit_available)
                self.assertTrue(assessed.relationship.interval_available.all())
                np.testing.assert_allclose(assessed.relationship.estimate,
                    get_model_spec(model).model_function(np.array([1., 2., 3.]), *parameters),
                    rtol=2e-3, atol=2e-3)


if __name__ == '__main__':
    unittest.main()
