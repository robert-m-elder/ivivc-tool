"""Exponential-family starts prevent degenerate growth in decay recovery fits."""
import unittest
from unittest.mock import patch

import numpy as np
from scipy.optimize import curve_fit

from ivivc_core import ResolvedObservationUncertainty, TimeCourse, get_model_spec
from study_design_core import (
    DesignConstraints, ObservationModel, ReferenceTrajectoryEnsemble,
    fit_model_once, fit_reference_model_ensemble, optimize_local_i_optimal_designs,
)
from study_design_core.curve_recovery import assess_curve_recovery


FAMILIES = ('exponential', 'stretched_exponential')


class ExponentialInitialization(unittest.TestCase):
    def fit(self, time, response, model='exponential', sigma=None):
        with patch('study_design_core.fitting.auto_grid_search',
                   side_effect=AssertionError('These fits must not require grid fallback.')) as grid:
            fitted = fit_model_once(time, response, model_name=model, sigma=sigma)
        grid.assert_not_called()
        self.assertTrue(fitted.success, fitted.message)
        self.assertFalse(fitted.used_grid_search)
        return fitted

    def test_workbook_decay_subset_recovers_without_random_search(self):
        # Exponential (noisy), first series of the supplied toy-data workbook.
        time = np.array([0., 6., 12., 18., 24., 30.])
        response = np.array([1., .634060081118319, .290141641174693,
                             .1876948789548613, .07304845328583418, .01793300630416638])
        course = TimeCourse(time, response, observation_uncertainty=
            ResolvedObservationUncertainty(np.full(len(time), .0001), response_kind='mean'))
        with patch('study_design_core.fitting.auto_grid_search',
                   side_effect=AssertionError('Recovery must use model-specific initialization.')) as grid:
            recovery = assess_curve_recovery([course], model_name='exponential',
                                             evaluation_times=np.linspace(0., 32., 65))
        grid.assert_not_called()
        self.assertTrue(recovery.curve_available[0])
        fitted = recovery.fits[0]
        self.assertLess(np.sum(fitted.residuals ** 2), .01)
        self.assertLess(fitted.parameters['b'], 0)
        self.assertTrue(np.all(np.diff(recovery.fitted_curves[0]) < 0))
        np.testing.assert_array_equal(course.value, response)

    def test_sparse_noisy_families_fit_at_different_time_scales(self):
        for family in FAMILIES:
            for normalized in (False, True):
                model = family + ('_normalized' if normalized else '')
                exponent = 1.4 if family == 'stretched_exponential' else 1.
                for horizon in (32., 52.):
                    for count in (4, 5, 6):
                        with self.subTest(model=model, horizon=horizon, count=count):
                            time = np.linspace(0., horizon, count)
                            truth = np.exp(-4. * (time / horizon) ** exponent)
                            response = truth + np.random.default_rng(100 + count).normal(0., .002, count)
                            fitted = self.fit(time, response, model, np.full(count, .002))
                            self.assertLessEqual(np.sum(fitted.residuals ** 2),
                                                 np.sum((response - truth) ** 2) + 1e-8)
                            self.assertLess(fitted.parameters['b'], 0)
                            prediction = fitted.predict(np.linspace(0., horizon, 65))
                            self.assertTrue(np.all(np.diff(prediction) < 0))

    def test_replicate_weight_scaling_does_not_change_the_fitted_curve(self):
        time = np.linspace(0., 32., 4)
        response = np.exp(-.1 * time) + np.random.default_rng(12345).normal(0., .0001, len(time))
        fits = [self.fit(time, response, sigma=np.full(len(time), .0001 / np.sqrt(n)))
                for n in (1, 2, 3)]
        for fitted in fits:
            self.assertLess(np.sum(fitted.residuals ** 2), 1e-7)
            np.testing.assert_allclose(fitted.fitted_values, fits[0].fitted_values,
                                       rtol=1e-6, atol=1e-8)

    def test_reference_representation_preserves_identifiable_schedule_information(self):
        time = np.linspace(0., 33.591202106, 101)
        response = np.exp(-.07 * time) * (1. + .005 * np.sin(time / 3.))
        reference = ReferenceTrajectoryEnsemble(time, [response], [True])
        with patch('study_design_core.fitting.auto_grid_search',
                   side_effect=AssertionError('The central reference must initialize directly.')) as grid:
            fitted = fit_reference_model_ensemble(reference, model_name='exponential')
        grid.assert_not_called()
        central = get_model_spec('exponential').model_function(time, *fitted.central_parameters)
        self.assertLess(np.sqrt(np.mean((central - response) ** 2)), .005)
        constraints = DesignConstraints(np.arange(33.), fixed_times=[0.], min_time=0., max_time=32.,
            min_number_of_times=1, max_number_of_times=3)
        designs = optimize_local_i_optimal_designs(
            fitted, ObservationModel('constant_sd', .0001), constraints,
            refine=True, max_exchange_iterations=3)
        one = designs.design_for_n(1, refined=True).score
        self.assertEqual(one.min_rank, 1)
        self.assertFalse(np.isfinite(one.criterion))
        for count in (2, 3):
            score = designs.design_for_n(count, refined=True).score
            self.assertEqual(score.min_rank, 2)
            self.assertTrue(score.is_full_rank)
            self.assertTrue(np.isfinite(score.criterion))

    def test_normalized_variants_keep_their_free_parameter_contract(self):
        time = np.linspace(0., 32., 6)
        for model, parameters in (('exponential_normalized', [-.1]),
                                  ('stretched_exponential_normalized', [-.03, 1.4])):
            with self.subTest(model=model):
                spec = get_model_spec(model)
                response = spec.model_function(time, *parameters)
                guesses = np.atleast_2d(spec.initial_guess(time, response))
                self.assertEqual(guesses.shape[1], len(parameters))
                fitted = self.fit(time, response, model)
                self.assertEqual(len(fitted.parameters), len(parameters))
                self.assertNotIn('a', fitted.parameters)
                self.assertEqual(fitted.predict([0.])[0], 1.)
                np.testing.assert_allclose(fitted.fitted_values, response, atol=1e-5)

    def test_growing_profiles_remain_available(self):
        time = np.linspace(0., 12., 8)
        for family in FAMILIES:
            for normalized in (False, True):
                model = family + ('_normalized' if normalized else '')
                exponent = 1.4 if family == 'stretched_exponential' else 1.
                amplitude = 1. if normalized else 1.7
                response = amplitude * np.exp(.6 * (time / time[-1]) ** exponent)
                with self.subTest(model=model):
                    fitted = self.fit(time, response, model)
                    self.assertGreater(fitted.parameters['b'], 0)
                    np.testing.assert_allclose(fitted.fitted_values, response, rtol=1e-5, atol=1e-6)

    def test_nonpositive_observations_remain_in_the_response_scale_fit(self):
        time = np.linspace(0., 30., 6)
        response = np.array([1., .6, .35, .1, 0., -.02])
        fitted = self.fit(time, response)
        expected, _ = curve_fit(get_model_spec('exponential').model_function,
                                time, response, p0=[1., -.1])
        np.testing.assert_array_equal(fitted.time, time)
        np.testing.assert_array_equal(fitted.response, response)
        np.testing.assert_allclose(fitted.parameter_vector, expected, rtol=1e-5, atol=1e-7)
        for model in ('exponential', 'exponential_normalized',
                      'stretched_exponential', 'stretched_exponential_normalized'):
            guesses = np.atleast_2d(get_model_spec(model).initial_guess(time, np.zeros_like(time)))
            self.assertGreater(len(guesses), 0)
            self.assertTrue(np.isfinite(guesses).all())

    def test_one_observation_does_not_create_an_identifiable_free_amplitude_fit(self):
        for model in FAMILIES:
            with self.subTest(model=model):
                fitted = fit_model_once([0.], [1.], model_name=model, fallback_grid_search=False)
                self.assertFalse(fitted.success)


if __name__ == '__main__':
    unittest.main()
