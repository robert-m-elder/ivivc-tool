"""Model-based IVIVC references preserve joint draws and explicit range choices."""
from contextlib import ExitStack
from types import SimpleNamespace
import unittest
import warnings
from unittest.mock import patch

import numpy as np

from ivivc_core import TimeCourse, get_model_spec
from study_design_core import ReferenceTrajectoryEnsemble, fit_reference_model_ensemble
from utilities.design_planning import PlanningInputError
from utilities.design_reference_sources import _model_ivivc_reference, build_ivivc_reference
from test_design_combined import run
from test_design_combined_references import source_form
from test_design_reference_sources import courses, settings


CONTROLS = dict(ivivc_approach='approach2', ivivc_model='exponential_normalized',
                ivivc_method='value_ratio')


def build(*, data=None, grid=None, method='value_ratio', model='exponential', allow=False):
    return build_ivivc_reference(*(courses() if data is None else data),
        dict(CONTROLS, ivivc_method=method), settings(),
        np.linspace(0., 8., 21) if grid is None else grid,
        reference_model_name=model, allow_reference_extrapolation=allow)


def natural_reference():
    times = np.array([0., 1., 2., 3.])
    return ReferenceTrajectoryEnsemble(times, np.array([
        np.exp(-.1 * times), 2 * np.exp(-.2 * times),
        np.full(len(times), np.nan), 3 * np.exp(-.3 * times)]),
        [True, True, False, True], draw_weights=[.2, .3, 0., .5],
        central_curve=np.exp(-.2 * times))


def fitted(parameters, valid=None, central=(1., -.2)):
    parameters = np.asarray(parameters, dtype=float)
    return SimpleNamespace(
        central_parameters=np.asarray(central), parameter_draws=parameters,
        valid_draws=np.ones(len(parameters), dtype=bool) if valid is None else np.asarray(valid),
        metadata={'source_draw_indices': np.array([0, 1, 3])})


class IVIVCModelReferences(unittest.TestCase):
    def setUp(self):
        contexts = ExitStack()
        self.addCleanup(contexts.close)
        contexts.enter_context(warnings.catch_warnings())
        warnings.filterwarnings('ignore', message='Mean of empty slice', category=RuntimeWarning)

    def test_fit_uses_full_original_support_before_selecting_the_planning_range(self):
        subset = build(grid=np.linspace(2., 4., 11), model='linear')
        full = build(grid=np.linspace(0., 8., 21), model='linear')
        natural = subset.details['ivivc_prediction_reference']
        expected = fit_reference_model_ensemble(natural, model_name='linear')
        actual = subset.details['reference_model_ensemble']
        np.testing.assert_array_equal(actual.time_grid, natural.time_grid)
        np.testing.assert_allclose(actual.central_parameters, expected.central_parameters)
        np.testing.assert_allclose(actual.central_parameters,
                                   full.details['reference_model_ensemble'].central_parameters)
        np.testing.assert_allclose(actual.parameter_draws,
                                   full.details['reference_model_ensemble'].parameter_draws)
        self.assertEqual(subset.details['reference_model_fit_range'], natural.supported_time_range)
        self.assertEqual(subset.details['reference_requested_range'], (2., 4.))
        # One fitted representation applies inside the old domain as well as
        # outside it: this deliberately different family changes the interior.
        self.assertGreater(float(np.max(np.abs(subset.reference.central_curve -
                                              natural.evaluate_central(subset.reference.time_grid)))), .001)

    def test_extrapolation_evaluates_the_same_models_on_both_sides_of_inverse_support(self):
        vitro, vivo, _ = courses()
        times = np.linspace(2., 6., 9)
        data = vitro, vivo, TimeCourse(times, np.exp(-.2 * times))
        for method in ('value_ratio', 'observed_response_inverse'):
            with self.subTest(method=method):
                grid = np.linspace(0., 18., 51)
                with self.assertRaises(PlanningInputError) as caught:
                    build(data=data, grid=grid, method=method)
                self.assertEqual(caught.exception.field_id, 'reference_allow_extrapolation')
                result = build(data=data, grid=grid, method=method, allow=True)
                natural = result.details['ivivc_prediction_reference']
                lower, upper = natural.supported_time_range
                self.assertGreater(lower, grid[0])
                self.assertLess(upper, grid[-1])
                parameters = result.details['reference_model_ensemble'].central_parameters
                expected = get_model_spec('exponential').model_function(grid, *parameters)
                np.testing.assert_array_equal(result.reference.time_grid, grid)
                np.testing.assert_allclose(result.reference.central_curve, expected)
                self.assertEqual(result.reference.supported_time_range, (0., 18.))
                self.assertTrue(result.details['reference_allow_extrapolation'])
                self.assertTrue(result.details['reference_extrapolation_used'])
                self.assertTrue(any('mapping itself was not extended' in text for text in result.warnings))
                self.assertFalse(natural.metadata['future_observation_variability_included'])

    def test_surviving_weights_and_original_draw_identities_are_preserved(self):
        natural = natural_reference()
        original_values, original_weights = natural.value_draws.copy(), natural.draw_weights.copy()
        result_fit = fitted([[1., -.1], [2., -.2], [3., -.3]], valid=[True, False, True])
        grid = np.linspace(0., 3., 7)
        with patch('utilities.design_reference_sources.fit_reference_model_ensemble',
                   return_value=result_fit) as fit:
            result, details, warnings = _model_ivivc_reference(
                natural, grid, 'exponential', False, settings())
        self.assertIs(fit.call_args.args[0], natural)
        self.assertEqual(result.n_draws, natural.n_draws)
        np.testing.assert_array_equal(result.valid_draws, [True, False, False, True])
        np.testing.assert_allclose(result.draw_weights, [2 / 7, 0., 0., 5 / 7])
        np.testing.assert_allclose(result.value_draws[3], 3 * np.exp(-.3 * grid))
        self.assertTrue(np.isnan(result.value_draws[1:3]).all())
        summary = details['reference_model_fit_summary']
        self.assertEqual((summary['requested_draws'], summary['successful_draws'], summary['failed_draws']),
                         (3, 2, 1))
        self.assertAlmostEqual(summary['lost_weight'], .3)
        self.assertEqual((summary['failed_fits'], summary['nonfinite_evaluations']), (1, 0))
        self.assertTrue(any('30%' in text and 'no replacement' in text for text in warnings))
        np.testing.assert_array_equal(natural.value_draws, original_values)
        np.testing.assert_array_equal(natural.draw_weights, original_weights)

    def test_nonfinite_extensions_are_excluded_without_rejecting_finite_rising_profiles(self):
        result_fit = fitted([[-1., .1], [1., 1000.], [1., .2]])
        with patch('utilities.design_reference_sources.fit_reference_model_ensemble', return_value=result_fit):
            result, details, warnings = _model_ivivc_reference(
                natural_reference(), np.linspace(0., 4., 9), 'exponential', True, settings())
        np.testing.assert_array_equal(result.valid_draws, [True, False, False, True])
        self.assertTrue(np.all(result.value_draws[0] < 0))
        self.assertGreater(result.value_draws[3, -1], result.value_draws[3, 0])
        self.assertAlmostEqual(details['reference_model_fit_summary']['lost_weight'], .3)
        self.assertEqual((details['reference_model_fit_summary']['failed_fits'],
                          details['reference_model_fit_summary']['nonfinite_evaluations']), (0, 1))
        self.assertTrue(any('finite fitted reference over the requested range' in text for text in warnings))

    def test_central_failure_or_no_usable_trajectory_never_falls_back_to_raw_predictions(self):
        cases = [ValueError('No central fit.'),
                 fitted([[1., -.1]] * 3, central=[1., 1000.]),
                 fitted([[1., 1000.]] * 3)]
        for outcome in cases:
            with self.subTest(outcome=type(outcome).__name__):
                kwargs = {'side_effect': outcome} if isinstance(outcome, Exception) else {'return_value': outcome}
                with patch('utilities.design_reference_sources.fit_reference_model_ensemble', **kwargs):
                    with self.assertRaises(PlanningInputError) as caught:
                        _model_ivivc_reference(natural_reference(), np.linspace(0., 4., 9),
                                              'exponential', True, settings())
                self.assertEqual(caught.exception.field_id, 'reference_model_name')

    def test_ordinary_builder_keeps_original_reference_and_out_of_range_validation(self):
        raw = build_ivivc_reference(*courses(), CONTROLS, settings(), np.linspace(0., 8., 21))
        self.assertNotIn('reference_model_name', raw.details)
        self.assertNotIn('reference_representation', raw.reference.metadata)
        natural = build().details['ivivc_prediction_reference']
        np.testing.assert_allclose(raw.reference.central_curve, natural.evaluate_central(raw.reference.time_grid))
        np.testing.assert_allclose(raw.reference.value_draws, natural.evaluate(raw.reference.time_grid))
        with self.assertRaises(PlanningInputError) as caught:
            build_ivivc_reference(*courses(), CONTROLS, settings(), np.linspace(0., 18., 21))
        self.assertEqual(caught.exception.field_id, 'last_time')

    def test_model_conversion_fits_existing_draws_without_sampling_more_uncertainty(self):
        natural = natural_reference()
        original = natural.value_draws.copy(), natural.draw_weights.copy()
        with patch('ivivc_core.uncertainty.sample_parameter_sets',
                   side_effect=AssertionError('Do not add covariance samples.')), \
             patch('utilities.design_reference_sources.reference_from_ivivc',
                   side_effect=AssertionError('Do not regenerate IVIVC draws.')):
            result, details, _ = _model_ivivc_reference(
                natural, np.linspace(0., 3., 7), 'exponential', False, settings())
        np.testing.assert_array_equal(result.valid_draws, natural.valid_draws)
        np.testing.assert_allclose(result.draw_weights, natural.draw_weights)
        self.assertEqual(result.n_draws, natural.n_draws)
        np.testing.assert_array_equal(natural.value_draws, original[0])
        np.testing.assert_array_equal(natural.draw_weights, original[1])
        self.assertEqual(details['reference_model_fit_summary']['lost_weight'], 0.)

    def test_invalid_reference_model_is_rejected_before_ivivc_fitting(self):
        with patch('utilities.design_reference_sources.fit_ivivc') as fit:
            with self.assertRaises(PlanningInputError) as caught:
                build(model='unregistered')
        fit.assert_not_called()
        self.assertEqual(caught.exception.field_id, 'reference_model_name')
        with self.assertRaises(PlanningInputError) as caught:
            build(allow='off')
        self.assertEqual(caught.exception.field_id, 'reference_allow_extrapolation')

    def test_deterministic_reference_stays_one_draw_without_covariance_resampling(self):
        options = dict(CONTROLS, ivivc_approach='approach3', ivivc_method='value_scaling')
        result = build_ivivc_reference(*courses(), options, settings(), np.linspace(0., 16., 21),
                                      reference_model_name='exponential', allow_reference_extrapolation=True)
        self.assertTrue(result.details['deterministic'])
        self.assertEqual(result.reference.n_draws, 1)
        self.assertEqual(result.details['reference_model_fit_summary']['requested_draws'], 1)
        np.testing.assert_array_equal(result.reference.draw_weights, [1.])
        self.assertFalse(result.reference.metadata['future_observation_variability_included'])

    def test_combined_defaults_to_its_separate_reference_model_and_maps_errors_to_active_controls(self):
        vitro, vivo, target = courses()
        arguments = dict(reference_in_vitro=vitro, reference_in_vivo=vivo, reference_prediction=target)
        result = run(source_form('ivivc', combined_in_vivo_model='linear'), **arguments)
        self.assertEqual(result.references['in_vivo'].metadata['reference_model_name'], 'linear')
        self.assertEqual(result.settings['recovery_models']['in_vivo'], 'exponential_normalized')
        with self.assertRaises(PlanningInputError) as caught:
            run(source_form('ivivc', combined_reference_last_time='18'), **arguments)
        self.assertEqual(caught.exception.field_id, 'combined_in_vivo_allow_extrapolation')
        with self.assertRaises(PlanningInputError) as caught:
            run(source_form('ivivc', combined_in_vivo_model='unregistered'), **arguments)
        self.assertEqual(caught.exception.field_id, 'combined_in_vivo_model')
        with self.assertRaises(PlanningInputError) as caught:
            run(source_form('ivivc', combined_in_vivo_model=None), **arguments)
        self.assertEqual(caught.exception.field_id, 'combined_in_vivo_model')


if __name__ == '__main__':
    unittest.main()
