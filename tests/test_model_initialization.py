"""Model-local starts cover audited failures without randomized search."""
import unittest

import numpy as np

from ivivc_core import get_model_spec
from study_design_core import fit_model_once


FAMILIES = ('double_exponential', 'mass_loss_surface_erosion',
            'mass_loss_two_phase', 'mass_loss_gompertz')


class ModelInitialization(unittest.TestCase):
    def fit(self, model, time, response, sigma=None):
        fitted = fit_model_once(time, response, model_name=model, sigma=sigma,
                                fallback_grid_search=False)
        self.assertTrue(fitted.success, fitted.message)
        self.assertFalse(fitted.used_grid_search)
        self.assertTrue(np.isfinite(fitted.fitted_values).all())
        np.testing.assert_array_equal(fitted.time, time)
        np.testing.assert_array_equal(fitted.response, response)
        return fitted

    def exact_profile(self, model, time, parameters):
        response = get_model_spec(model).model_function(time, *parameters)
        fitted = self.fit(model, time, response)
        scale = max(float(np.max(np.abs(response))), .01)
        np.testing.assert_allclose(fitted.fitted_values, response,
                                   rtol=1e-4, atol=1e-5 * scale)
        return fitted

    def test_double_exponential_recovers_the_noisy_workbook_profile(self):
        # Double Exponential (noisy), first series of the supplied workbook.
        time = np.arange(31., dtype=float)
        response = np.array([
            1., .792339575192804, .721689082999089, .5680841915980628,
            .5606138422503112, .4229787583494144, .4020971024300022,
            .3683558463502936, .2935845913338942, .357822069319952,
            .2652058786159037, .2550923185570838, .2622720703999103,
            .2882514574607117, .2296474872519189, .3029510413508033,
            .2326735139314411, .2156115020525988, .2292044509067966,
            .2037819212763577, .1683902654161845, .1764078845414334,
            .1910238840287915, .2267485305598781, .1810355367506906,
            .1813429145723593, .09412903225852358, .1476211536900948,
            .1494217141986185, .1978521926612249, .1878648399348203])
        for model in ('double_exponential', 'double_exponential_normalized'):
            with self.subTest(model=model):
                fitted = self.fit(model, time, response)
                self.assertLess(np.sum(fitted.residuals ** 2), .031)

    def test_double_exponential_decays_at_different_time_scales(self):
        for horizon in (1., 32., 52.):
            time = np.linspace(0., horizon, 17)
            for normalized in (False, True):
                model = 'double_exponential' + ('_normalized' if normalized else '')
                parameters = ([.35, -5. / horizon, -.4 / horizon] if normalized else
                              [.7, -5. / horizon, 1.3, -.4 / horizon])
                with self.subTest(model=model, horizon=horizon):
                    self.exact_profile(model, time, parameters)

    def test_double_exponential_growth_and_normalization_are_preserved(self):
        time = np.linspace(0., 20., 17)
        self.exact_profile('double_exponential', time, [.3, .015, .7, .09])
        fitted = self.exact_profile('double_exponential_normalized', time, [.3, .015, .09])
        self.assertEqual(fitted.predict([0.])[0], 1.)

    def test_late_only_finite_time_profiles_do_not_start_on_the_zero_tail(self):
        time = np.linspace(40., 50., 31)
        for model, parameters in (
                ('mass_loss_surface_erosion', [1., .015, 1.5, .1]),
                ('mass_loss_surface_erosion_normalized', [.015, 1.5])):
            with self.subTest(model=model):
                self.exact_profile(model, time, parameters)

    def test_free_finite_time_rising_profile_retains_nonpositive_observations(self):
        time = np.linspace(0., 50., 31)
        parameters = [-.2, .015, 1.5, .6]
        response = get_model_spec('mass_loss_surface_erosion').model_function(time, *parameters)
        self.assertTrue(np.any(response <= 0))
        self.exact_profile('mass_loss_surface_erosion', time, parameters)

    def test_two_phase_early_and_late_transitions(self):
        time = np.linspace(0., 32., 31)
        for midpoint in (4.8, 24.):
            for model, parameters in (
                    ('mass_loss_two_phase', [3., .5, 1., 1.2, midpoint, 1.]),
                    ('mass_loss_two_phase_normalized', [.25, 1., .6, midpoint, 1.])):
                with self.subTest(model=model, midpoint=midpoint):
                    self.exact_profile(model, time, parameters)

    def test_two_phase_rising_changes_remain_valid(self):
        time = np.linspace(0., 32., 31)
        self.exact_profile('mass_loss_two_phase', time, [2., -.25, 1., -.6, 4.8, 1.])
        self.exact_profile('mass_loss_two_phase_normalized', time, [-.25, 1., -.6, 4.8, 1.])

    def test_normalized_gompertz_supports_both_directions(self):
        time = np.linspace(0., 32., 31)
        for rate in (-.06, .06):
            with self.subTest(rate=rate):
                self.exact_profile('mass_loss_gompertz_normalized', time, [rate, 18.])

    def test_free_gompertz_preserves_offsets_amplitudes_and_rising_profiles(self):
        time = np.linspace(0., 32., 41)
        for parameters in ([2., 1.5, -.09, 18.], [.2, .15, .009, 18.],
                           [.2, -.8, -.06, 10.]):
            with self.subTest(parameters=parameters):
                self.exact_profile('mass_loss_gompertz', time, parameters)

    def test_hooks_are_finite_deterministic_and_leave_inputs_unchanged(self):
        samples = (([0., 1., 2., 3.], [1., .8, .4, .2]),
                   ([0., 1., 2.], [0., 0., 0.]),
                   ([2., 2., 2.], [1., 1., 1.]), ([], []))
        for family in FAMILIES:
            for normalized in (False, True):
                model = family + ('_normalized' if normalized else '')
                spec = get_model_spec(model)
                for times, values in samples:
                    with self.subTest(model=model, times=times, values=values):
                        time, response = np.asarray(times), np.asarray(values)
                        original_time, original_response = time.copy(), response.copy()
                        first = np.atleast_2d(spec.initial_guess(time, response))
                        second = np.atleast_2d(spec.initial_guess(time, response))
                        self.assertGreater(len(first), 0)
                        self.assertEqual(first.shape[1], len(spec.parameter_names))
                        self.assertTrue(np.isfinite(first).all())
                        np.testing.assert_array_equal(first, second)
                        np.testing.assert_array_equal(time, original_time)
                        np.testing.assert_array_equal(response, original_response)


if __name__ == '__main__':
    unittest.main()
