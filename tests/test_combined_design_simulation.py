"""Combined assessments share measurements but retain independent outcomes."""

from dataclasses import replace
import unittest
import warnings

import numpy as np
from scipy.optimize import OptimizeWarning

from ivivc_core import (
    Approach2ModelPair, ResolvedObservationUncertainty, TimeCourse,
)
from study_design_core import (
    CalibrationDesign, CombinedEnvironment, CombinedStudyRequest,
    ObservationModel, ReferenceTrajectoryEnsemble, SimulationPlan,
    assess_ivivc_calibration, fit_model_once,
)
from study_design_core.combined_simulation import compare_combined_designs
from study_design_core.metrics import (
    approximate_mean_curve_interval_width, integrated_root_mean_square_error,
)


CONFIG = dict(cv_scheme='none', grid_search_num_points=3,
              grid_search_num_cores=1, grid_search_random_state=12345)
OPTIONS = dict(model_name='exponential_normalized', method='value_ratio',
               evaluation_times=[1., 3., 5.], n_samples=16, random_state=19,
               analysis_config=CONFIG)
TIMES = np.array([0., 1., 2., 3., 4., 6., 8.])


def reference(rate=.2, *, power=1., amplitude=1.):
    time = np.linspace(0., 8., 81)
    return ReferenceTrajectoryEnsemble(
        time, (amplitude*np.exp(-rate*time**power))[None, :], [True],
        interpolation='linear')


def measured(rate=.2, *, time=TIMES, sigma=.015):
    time = np.asarray(time, dtype=float)
    uncertainty = None if sigma is None else ResolvedObservationUncertainty(
        np.full(len(time), sigma), response_kind='mean',
        replicate_counts=np.full(len(time), 4))
    return TimeCourse(time, np.exp(-rate*time), observation_uncertainty=uncertainty)


def design(*, vitro=False, vivo=True, times=TIMES, sd=.01, n=3):
    observation = ObservationModel('constant_sd', sd, n)
    return CalibrationDesign(
        in_vitro_times=times if vitro else (),
        in_vitro_observation_model=observation if vitro else None,
        in_vivo_times=times if vivo else (),
        in_vivo_observation_model=observation if vivo else None)


class CombinedDesignSimulationTests(unittest.TestCase):
    def setUp(self):
        context = warnings.catch_warnings()
        context.__enter__()
        warnings.filterwarnings('ignore', message='Mean of empty slice', category=RuntimeWarning)
        self.addCleanup(context.__exit__, None, None, None)

    def test_one_environment_matches_direct_weighted_fit_and_curve_metrics(self):
        source = reference()
        request = CombinedStudyRequest(
            {'prospective': design()},
            in_vivo=CombinedEnvironment(reference=source,
                                        recovery_model_name='exponential_normalized'))
        grid = np.array([0., .5, 2., 5., 8.])
        comparison = compare_combined_designs(request, n_simulations=2, random_state=63,
            recovery_options={'in_vivo': {'evaluation_times': grid}})
        result = comparison.results['prospective']
        recovery = result.recovery['in_vivo']
        self.assertIsNone(result.ivivc)
        self.assertEqual(set(result.recovery), {'in_vivo'})
        self.assertTrue(all(item is None for item in result.observations['in_vitro']))
        self.assertTrue(recovery.curve_available.all())
        for row, observed in enumerate(result.observations['in_vivo']):
            direct = fit_model_once(observed.time, observed.value,
                model_name='exponential_normalized',
                observation_uncertainty=observed.observation_uncertainty)
            np.testing.assert_array_equal(recovery.fits[row].parameter_vector,
                                          direct.parameter_vector)
            np.testing.assert_array_equal(recovery.fits[row].covariance, direct.covariance)
            np.testing.assert_array_equal(recovery.fitted_curves[row], direct.predict(grid))
            np.testing.assert_array_equal(recovery.fits[row].observation_uncertainty.sigma,
                                          observed.observation_uncertainty.sigma)
            expected_error = integrated_root_mean_square_error(
                source.evaluate(grid, draw_indices=[0])[0], direct.predict(grid), times=grid)[0]
            self.assertAlmostEqual(recovery.integrated_rmse[row], expected_error)
            self.assertAlmostEqual(recovery.mean_curve_interval_width[row],
                approximate_mean_curve_interval_width('exponential_normalized',
                    direct.parameter_vector, direct.covariance, grid))
        summary = comparison.summaries['prospective']['recovery']['in_vivo']
        self.assertEqual(summary['n_trials'], 2)
        self.assertEqual(summary['metrics']['integrated_rmse']['n_available'], 2)

    def test_optional_mixed_pair_and_target_reuse_data_without_changing_recovery(self):
        pair = Approach2ModelPair('exponential_normalized', 'stretched_exponential')
        request = CombinedStudyRequest(
            {'both': design(vitro=True)},
            in_vitro=CombinedEnvironment(reference=reference(.2), recovery_model_name='linear'),
            in_vivo=CombinedEnvironment(reference=reference(.1, power=1.3, amplitude=1.15),
                                        recovery_model_name='exponential_normalized'))
        options = dict(OPTIONS, model_pair=pair)
        options.pop('model_name')
        target = measured(.25, time=[1., 3., 5.], sigma=.003)
        before = (target.value.copy(), target.observation_uncertainty.sigma.copy())
        runs = [compare_combined_designs(item, n_simulations=2, random_state=57)
                for item in (request, replace(request, ivivc_options=options),
                             replace(request, ivivc_options=dict(options, prediction=target)))]
        plain, relation, combined = [item.results['both'] for item in runs]
        for side in ('in_vitro', 'in_vivo'):
            for other in runs[1:]:
                np.testing.assert_array_equal(runs[0].simulation_plans[side].standard_normal_errors,
                                              other.simulation_plans[side].standard_normal_errors)
            for other in (relation, combined):
                np.testing.assert_array_equal(plain.recovery[side].fitted_curves,
                                              other.recovery[side].fitted_curves)
                np.testing.assert_array_equal(plain.recovery[side].mean_curve_interval_width,
                                              other.recovery[side].mean_curve_interval_width)
                for original, actual in zip(plain.observations[side], other.observations[side]):
                    np.testing.assert_array_equal(original.value, actual.value)
                    np.testing.assert_array_equal(original.observation_uncertainty.sigma,
                                                  actual.observation_uncertainty.sigma)
        self.assertEqual(combined.recovery['in_vitro'].model_name, 'linear')
        self.assertTrue(combined.ivivc.fit_success.all())
        for row, actual in enumerate(combined.ivivc.assessments):
            direct = assess_ivivc_calibration(combined.observations['in_vitro'][row],
                combined.observations['in_vivo'][row], prediction=target, **options)
            self.assertFalse(actual.errors)
            fitted_pair = actual.analysis[pair.key]
            self.assertEqual(fitted_pair.in_vitro_fit.model_name, pair.in_vitro_model)
            self.assertEqual(fitted_pair.in_vivo_fit.model_name, pair.in_vivo_model)
            for name in ('estimate', 'lower', 'upper'):
                np.testing.assert_array_equal(getattr(actual.relationship, name),
                                              getattr(direct.relationship, name))
                np.testing.assert_array_equal(getattr(actual.prediction, name),
                                              getattr(direct.prediction, name))
                np.testing.assert_array_equal(getattr(relation.ivivc.assessments[row].relationship, name),
                                              getattr(actual.relationship, name))
        np.testing.assert_array_equal(target.value, before[0])
        np.testing.assert_array_equal(target.observation_uncertainty.sigma, before[1])

    def test_failed_generation_retains_other_environment_and_all_trial_rows(self):
        times = np.array([0., 2., 4.])
        candidate = design(vitro=True, times=times, sd=10., n=1)
        request = CombinedStudyRequest(
            {'overflow': candidate},
            in_vitro=CombinedEnvironment(reference=reference(.2),
                                         recovery_model_name='exponential_normalized'),
            in_vivo=CombinedEnvironment(reference=reference(.1),
                                        recovery_model_name='exponential_normalized'),
            ivivc_options=OPTIONS)
        bad_errors = np.zeros((2, 1, 3))
        bad_errors[1] = 1e308
        plans = {'in_vitro': SimulationPlan(times, [0, 0], bad_errors),
                 'in_vivo': SimulationPlan(times, [0, 0], np.zeros((2, 1, 3)))}
        comparison = compare_combined_designs(request, simulation_plans=plans)
        result = comparison.results['overflow']
        self.assertEqual(result.n_simulations, 2)
        self.assertIsNone(result.observations['in_vitro'][1])
        self.assertTrue(result.observation_errors['in_vitro'][1])
        np.testing.assert_array_equal(result.recovery['in_vitro'].fit_available, [True, False])
        np.testing.assert_array_equal(result.recovery['in_vivo'].fit_available, [True, True])
        np.testing.assert_array_equal(result.ivivc.fit_success, [True, False])
        summary = comparison.summaries['overflow']['recovery']['in_vitro']
        self.assertEqual(summary['n_trials'], 2)
        self.assertEqual(summary['n_truth_available'], 2)
        self.assertEqual(summary['n_fit_available'], 1)
        self.assertEqual(summary['metrics']['integrated_rmse']['n_available'], 1)

    def test_approach1_uses_same_batches_without_relaxing_curve_recovery_precision(self):
        old = measured(.1, time=[0., 2., 4.], sigma=None)
        options = dict(OPTIONS, approach_id='approach1', model_name='linear')
        options.pop('method')
        request = CombinedStudyRequest(
            {'added': design(times=[4., 6., 8.], n=2)},
            in_vitro=CombinedEnvironment(existing=measured(.2), recovery_model_name='linear'),
            in_vivo=CombinedEnvironment(existing=old, reference=reference(.1),
                                        recovery_model_name='exponential_normalized'))
        plain = compare_combined_designs(request, n_simulations=2, random_state=43).results['added']
        actual = compare_combined_designs(replace(request, ivivc_options=options),
            n_simulations=2, random_state=43).results['added']
        self.assertFalse(actual.recovery['in_vivo'].fit_available.any())
        self.assertTrue(actual.recovery['in_vitro'].fit_available.all())
        self.assertTrue(actual.ivivc.fit_success.all())
        np.testing.assert_array_equal(plain.recovery['in_vitro'].fitted_curves,
                                      actual.recovery['in_vitro'].fitted_curves)
        for row, assessment in enumerate(actual.ivivc.assessments):
            self.assertIsNone(actual.observations['in_vivo'][row])
            self.assertTrue(actual.observation_errors['in_vivo'][row])
            additions = actual.observation_batches['in_vivo'][row]['additions']
            np.testing.assert_array_equal(additions.value,
                plain.observation_batches['in_vivo'][row]['additions'].value)
            source = assessment.metadata['calibration_batches']['in_vivo']
            np.testing.assert_array_equal(source['additions'].value, additions.value)
            np.testing.assert_array_equal(source['additions'].observation_uncertainty.sigma,
                                          additions.observation_uncertainty.sigma)
            self.assertIsNone(actual.ivivc.in_vivo_data[row].observation_uncertainty)
            direct = assess_ivivc_calibration(actual.ivivc.in_vitro_data[row],
                actual.ivivc.in_vivo_data[row], **options)
            np.testing.assert_array_equal(assessment.relationship.estimate, direct.relationship.estimate)
        np.testing.assert_array_equal(old.time, [0., 2., 4.])
        self.assertIsNone(old.observation_uncertainty)

    def test_underdetermined_recovery_does_not_discard_usable_ivivc(self):
        request = CombinedStudyRequest(
            {'sparse': design(vitro=True, times=[0., 2., 4.])},
            in_vitro=CombinedEnvironment(reference=reference(.2),
                                         recovery_model_name='double_exponential'),
            in_vivo=CombinedEnvironment(reference=reference(.1), recovery_model_name='linear'),
            ivivc_options=OPTIONS)
        actual = compare_combined_designs(request, n_simulations=2, random_state=4,
            recovery_options={'in_vitro': {'fallback_grid_search': False}}).results['sparse']
        self.assertFalse(actual.recovery['in_vitro'].fit_available.any())
        self.assertTrue(all(item is not None for item in actual.observations['in_vitro']))
        self.assertTrue(actual.recovery['in_vivo'].curve_available.all())
        self.assertTrue(actual.ivivc.fit_success.all())

    def test_failed_ivivc_does_not_discard_usable_recovery(self):
        request = CombinedStudyRequest(
            {'sparse': design(vitro=True, times=[0., 2., 4.])},
            in_vitro=CombinedEnvironment(reference=reference(.2), recovery_model_name='linear'),
            in_vivo=CombinedEnvironment(reference=reference(.1), recovery_model_name='linear'),
            ivivc_options=dict(OPTIONS, model_name='double_exponential'))
        actual = compare_combined_designs(request, n_simulations=2, random_state=4).results['sparse']
        self.assertFalse(actual.ivivc.fit_success.any())
        self.assertTrue(all(item.errors for item in actual.ivivc.assessments))
        self.assertTrue(actual.recovery['in_vitro'].curve_available.all())
        self.assertTrue(actual.recovery['in_vivo'].curve_available.all())

    def test_fixed_companion_without_reference_keeps_estimates_and_unknown_truth(self):
        request = CombinedStudyRequest(
            {'vivo': design()},
            in_vitro=CombinedEnvironment(existing=measured(), recovery_model_name='exponential_normalized'),
            in_vivo=CombinedEnvironment(reference=reference(.1), recovery_model_name='exponential_normalized'),
            ivivc_options=OPTIONS)
        plan = SimulationPlan(TIMES, [0, 0], np.zeros((2, 3, len(TIMES))))
        comparison = compare_combined_designs(request, n_simulations=99,
                                              simulation_plans={'in_vivo': plan})
        actual = comparison.results['vivo']
        recovery = actual.recovery['in_vitro']
        self.assertEqual(actual.n_simulations, 2)
        self.assertEqual(actual.ivivc.n_simulations, 2)
        self.assertTrue(recovery.curve_available.all())
        self.assertTrue(recovery.interval_available.all())
        self.assertIsNone(recovery.true_curves)
        self.assertIsNone(recovery.response_scale)
        self.assertTrue(np.isnan(recovery.integrated_rmse).all())
        self.assertTrue(actual.ivivc.fit_success.all())
        self.assertNotIn('relationship', actual.ivivc.truth)
        self.assertTrue(np.isnan(comparison.summaries['vivo']['ivivc']['relationship']['rmse']))

    def test_existing_only_baseline_preserves_curves_when_interval_is_unavailable(self):
        old = TimeCourse([0., 2.], [1., .5])
        request = CombinedStudyRequest({'baseline': CalibrationDesign()},
            in_vivo=CombinedEnvironment(existing=old, recovery_model_name='linear'))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', OptimizeWarning)
            comparison = compare_combined_designs(request, n_simulations=2)
        actual = comparison.results['baseline']
        self.assertEqual(comparison.simulation_plans, {})
        self.assertEqual(actual.sampling_counts['in_vivo'].new_measurements, 0)
        for row, dataset in enumerate(actual.observations['in_vivo']):
            self.assertIsNot(dataset, old)
            np.testing.assert_array_equal(dataset.value, old.value)
            self.assertIsNone(actual.observation_batches['in_vivo'][row]['additions'])
        recovery = actual.recovery['in_vivo']
        self.assertTrue(recovery.fit_available.all())
        self.assertTrue(recovery.curve_available.all())
        self.assertFalse(recovery.interval_available.any())
        self.assertTrue(np.isnan(recovery.integrated_rmse).all())
        summary = comparison.summaries['baseline']['recovery']['in_vivo']
        self.assertEqual(summary['n_curve_available'], 2)
        self.assertEqual(summary['n_interval_available'], 0)
        self.assertEqual(summary['metrics']['integrated_rmse']['n_available'], 0)

    def test_reference_truth_failure_preserves_fits_and_other_environment_truth(self):
        unstable = ReferenceTrajectoryEnsemble(
            [0., 1., 2.], [[1e308, -1e308, 1e308]], [True],
            central_curve=[0., 0., 0.], interpolation='pchip')
        request = CombinedStudyRequest(
            {'baseline': CalibrationDesign()},
            in_vitro=CombinedEnvironment(existing=measured(.2, time=[0., 1., 2.]),
                reference=unstable, recovery_model_name='exponential_normalized'),
            in_vivo=CombinedEnvironment(existing=measured(.1, time=[0., 1., 2.]),
                reference=reference(.1), recovery_model_name='exponential_normalized'),
            ivivc_options=dict(OPTIONS, evaluation_times=[.5, 1., 1.5]))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            comparison = compare_combined_designs(request, n_simulations=2, random_state=8)
        actual = comparison.results['baseline']
        vitro, vivo = actual.recovery['in_vitro'], actual.recovery['in_vivo']
        self.assertTrue(vitro.curve_available.all())
        self.assertTrue(vivo.curve_available.all())
        self.assertIsNone(vitro.true_curves)
        self.assertTrue(np.isnan(vitro.integrated_rmse).all())
        self.assertTrue(vivo.truth_available.all())
        self.assertTrue(np.isfinite(vivo.integrated_rmse).all())
        self.assertTrue(all('reference_truth' in errors for errors in vitro.errors))
        self.assertTrue(actual.ivivc.fit_success.all())
        self.assertNotIn('relationship', actual.ivivc.truth)
        self.assertIn('reference_truth_error', actual.ivivc.metadata)
        for assessment in actual.ivivc.assessments:
            self.assertIn('reference_truth', assessment.errors)
            self.assertTrue(np.isfinite(assessment.relationship.estimate).all())

    def test_single_historical_point_reaches_fit_failure_without_inventing_a_grid(self):
        old = TimeCourse([2.], [.7])
        request = CombinedStudyRequest({'sparse': CalibrationDesign()},
            in_vivo=CombinedEnvironment(existing=old, recovery_model_name='linear'))
        comparison = compare_combined_designs(request, n_simulations=1,
            recovery_options={'in_vivo': {'fallback_grid_search': False}})
        actual = comparison.results['sparse']
        recovery = actual.recovery['in_vivo']
        np.testing.assert_array_equal(recovery.evaluation_times, [2.])
        np.testing.assert_array_equal(recovery.evaluation_weights, [1.])
        np.testing.assert_array_equal(actual.observations['in_vivo'][0].value, old.value)
        self.assertFalse(actual.observation_errors['in_vivo'][0])
        self.assertFalse(recovery.fit_available[0])
        self.assertFalse(recovery.curve_available[0])
        self.assertIn('fit', recovery.errors[0])
        self.assertIsNone(recovery.true_curves)


if __name__ == '__main__':
    unittest.main()
