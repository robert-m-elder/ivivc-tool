"""Mixed calibration fits retain independent models, precision, and failures."""

from collections import Counter
from dataclasses import replace
import unittest
from unittest.mock import patch
import warnings

import numpy as np

import ivivc_core.api as core_api
from ivivc_core import (
    ObservationUncertainty, TimeCourse, fit_ivivc, fit_profile,
    generate_trajectory_ensembles, predict_in_vivo, prepare_data,
)
from models import models


EXP = 'exponential'
NORMALIZED = 'exponential_normalized'
STRETCHED = 'stretched_exponential'
MIXED = f'approach2:{EXP}|{STRETCHED}'
VARIANTS = f'approach2:{EXP}|{NORMALIZED}'
CONFIG = dict(cv_scheme='none', grid_search_num_points=3,
              grid_search_num_cores=1, grid_search_param_min=-2.,
              grid_search_param_max=2., grid_search_random_state=12345)


def prepared(*, vitro_uncertainty=None, vivo_uncertainty=None, vitro_scale=1.):
    vitro_time = np.array([0., .5, 1., 2., 3., 4., 5., 6.])
    vivo_time = np.array([0., 1., 2., 4., 6., 8., 10., 12., 14.])
    vitro = 1.05*np.exp(-.28*vitro_time) + np.array([0., .002, -.003, .004, -.002, .001, -.001, .002])
    vivo = 1.02*np.exp(-.06*vivo_time**1.3) + np.array([0., -.002, .003, -.002, .001, -.001, .002, -.001, .001])
    return prepare_data(
        vitro_time, vitro_scale*vitro, vivo_time, vivo,
        selected_interpolation=['none'], in_vitro_uncertainty=vitro_uncertainty,
        in_vivo_uncertainty=vivo_uncertainty,
    )


def component_key(time, model_name):
    return ('in vitro' if len(time) == 8 else 'in vivo', model_name)


class ModelPairFittingTests(unittest.TestCase):
    def setUp(self):
        # Stable starting candidates; all optimization and covariance calculations
        # still use the registered model's real fitting implementation.
        for model, guess in (
            (EXP, lambda t, y: np.array([y[0], -.2])),
            (NORMALIZED, lambda t, y: np.array([-.2])),
            (STRETCHED, lambda t, y: np.array([y[0], -.06, 1.3])),
        ):
            patcher = patch.dict(models[model], {'initial_guess': guess})
            patcher.start()
            self.addCleanup(patcher.stop)
        context = warnings.catch_warnings()
        context.__enter__()
        self.addCleanup(context.__exit__, None, None, None)
        warnings.filterwarnings('ignore', message='Mean of empty slice', category=RuntimeWarning)

    def analyze(self, data, selections=MIXED, *, config=None, **options):
        return fit_ivivc(data, selections=selections, selected_metrics=['rmse'],
                         analysis_config=CONFIG if config is None else config, **options)

    def assert_matches_standalone(self, actual, course, model_name):
        options = {} if course.observation_uncertainty is None else {
            'observation_uncertainty': course.observation_uncertainty,
        }
        expected = fit_profile(
            course.time, course.value, model_name=model_name, selected_metrics=['rmse'],
            analysis_config=CONFIG, approach_id='approach2', calculate_tau=True, **options,
        )
        self.assertEqual(actual.model_name, model_name)
        self.assertEqual(actual.parameter_names, expected.parameter_names)
        for field in ('parameter_vector', 'covariance', 'residuals', 'fitted_values'):
            np.testing.assert_array_equal(getattr(actual, field), getattr(expected, field))
        self.assertEqual(actual.fit_metrics, expected.fit_metrics)
        np.testing.assert_allclose([actual.tau_estimate, actual.tau_sd],
                                   [expected.tau_estimate, expected.tau_sd], equal_nan=True)

    def test_different_families_and_variants_match_independent_profile_fits(self):
        data = prepared()
        for selection, vivo_model, count in ((MIXED, STRETCHED, 3), (VARIANTS, NORMALIZED, 1)):
            with self.subTest(selection=selection):
                analysis = self.analyze(data, selection)
                self.assertFalse(analysis.errors)
                result = analysis[selection]
                self.assertIsNone(result.model_name)
                self.assertEqual(result.in_vitro_fit.n_parameters, 2)
                self.assertEqual(result.in_vivo_fit.n_parameters, count)
                self.assert_matches_standalone(result.in_vitro_fit, data.in_vitro, EXP)
                self.assert_matches_standalone(result.in_vivo_fit, data.in_vivo, vivo_model)

    def test_each_environment_retains_its_measurement_uncertainty_and_counts(self):
        vitro_sem = ObservationUncertainty(np.linspace(.02, .04, 8), response_kind='mean',
                                           replicate_counts=np.arange(2, 10), source='vitro SEM')
        vivo_sd = ObservationUncertainty(.035, response_kind='individual', source='vivo SD')
        for vitro_error, vivo_error in ((vitro_sem, None), (None, vivo_sd), (vitro_sem, vivo_sd)):
            with self.subTest(vitro=vitro_error is not None, vivo=vivo_error is not None):
                data = prepared(vitro_uncertainty=vitro_error, vivo_uncertainty=vivo_error)
                with patch.object(core_api, 'fit_profile', wraps=fit_profile) as fitter:
                    analysis = self.analyze(data)
                self.assertFalse(analysis.errors)
                result = analysis[MIXED]
                for index, (course, actual, model) in enumerate((
                    (data.in_vitro, result.in_vitro_fit, EXP),
                    (data.in_vivo, result.in_vivo_fit, STRETCHED),
                )):
                    supplied = course.observation_uncertainty
                    arguments = fitter.call_args_list[index].kwargs
                    if supplied is None:
                        self.assertNotIn('observation_uncertainty', arguments)
                        self.assertIsNone(actual.observation_uncertainty)
                        self.assertEqual(actual.fit_diagnostics['covariance_scaling'], 'residual_scaled')
                    else:
                        self.assertIs(arguments['observation_uncertainty'], supplied)
                        np.testing.assert_array_equal(actual.observation_uncertainty.sigma, supplied.sigma)
                        np.testing.assert_array_equal(actual.observation_uncertainty.replicate_counts,
                                                      supplied.replicate_counts)
                        self.assertEqual(actual.observation_uncertainty.uncertainty_kind,
                                         supplied.uncertainty_kind)
                        self.assertEqual(actual.fit_diagnostics['covariance_scaling'], 'absolute')
                    self.assert_matches_standalone(actual, course, model)

    def test_components_are_reused_by_environment_and_model(self):
        third = f'approach2:{NORMALIZED}|{STRETCHED}'
        with patch.object(core_api, 'fit_profile', wraps=fit_profile) as fitter:
            analysis = self.analyze(prepared(), [MIXED, VARIANTS, third])
        self.assertFalse(analysis.errors)
        keys = [component_key(call.args[0], call.kwargs['model_name']) for call in fitter.call_args_list]
        self.assertEqual(Counter(keys), Counter({('in vitro', EXP): 1, ('in vivo', STRETCHED): 1,
                                                ('in vivo', NORMALIZED): 1, ('in vitro', NORMALIZED): 1}))
        self.assertIs(analysis[MIXED].in_vitro_fit, analysis[VARIANTS].in_vitro_fit)
        self.assertIs(analysis[MIXED].in_vivo_fit, analysis[third].in_vivo_fit)
        self.assertIsNot(analysis[VARIANTS].in_vivo_fit, analysis[third].in_vitro_fit)

    def test_reuse_does_not_cross_analysis_data_or_settings(self):
        data, changed = prepared(), prepared(vitro_scale=1.2)
        cv_config = dict(CONFIG, cv_scheme='leave_one_timepoint_out')
        with patch.object(core_api, 'fit_profile', wraps=fit_profile) as fitter:
            first = self.analyze(data, VARIANTS)
            second = self.analyze(changed, VARIANTS)
            third = self.analyze(data, VARIANTS, config=cv_config)
        self.assertEqual(fitter.call_count, 6)
        for analysis in (first, second, third):
            self.assertFalse(analysis.errors)
        self.assertIsNot(first[VARIANTS].in_vivo_fit, second[VARIANTS].in_vivo_fit)
        self.assertIsNot(first[VARIANTS].in_vitro_fit, third[VARIANTS].in_vitro_fit)
        self.assertGreater(second[VARIANTS].in_vitro_fit.parameters['a'],
                           first[VARIANTS].in_vitro_fit.parameters['a'])
        self.assertEqual(len(third[VARIANTS].in_vitro_fit.cv_scores['rmse']), len(data.in_vitro.time))

    def test_failed_component_is_attempted_once_and_other_pairs_survive(self):
        failed_second = f'approach2:{NORMALIZED}|{STRETCHED}'
        failure = ValueError('synthetic fit failure')
        calls, successful = [], {}

        def fit(time, response, *, model_name, **options):
            key = component_key(time, model_name)
            calls.append(key)
            if key == ('in vivo', STRETCHED):
                raise failure
            successful[key] = fit_profile(time, response, model_name=model_name, **options)
            return successful[key]

        with patch.object(core_api, 'fit_profile', side_effect=fit):
            analysis = self.analyze(prepared(), [MIXED, failed_second, VARIANTS, 'approach3'])
        self.assertEqual(analysis.successful_keys, (VARIANTS, 'approach3'))
        self.assertEqual(analysis.failed_keys, (MIXED, failed_second))
        self.assertEqual(Counter(calls), Counter({('in vitro', EXP): 1, ('in vivo', STRETCHED): 1,
                                                ('in vitro', NORMALIZED): 1, ('in vivo', NORMALIZED): 1}))
        self.assertIs(analysis[VARIANTS].in_vitro_fit, successful[('in vitro', EXP)])
        for error in analysis.errors.values():
            self.assertEqual(error.exception_type, 'RuntimeError')
            self.assertIn('in vivo', error.message)
            self.assertIn(STRETCHED, error.message)
            self.assertIn(str(failure), error.message)

    def test_fail_fast_identifies_the_component_and_preserves_the_cause(self):
        failure = ValueError('synthetic first-component failure')
        with patch.object(core_api, 'fit_profile', side_effect=failure) as fitter:
            with self.assertRaises(RuntimeError) as caught:
                self.analyze(prepared(), [MIXED, VARIANTS], fail_fast=True)
        self.assertIs(caught.exception.__cause__, failure)
        self.assertIn('in vitro', str(caught.exception))
        self.assertIn(EXP, str(caught.exception))
        self.assertEqual(fitter.call_count, 1)

    def test_a_fitter_cannot_silently_return_the_wrong_model_identity(self):
        def mislabeled(time, response, *, model_name, **options):
            fit = fit_profile(time, response, model_name=model_name, **options)
            return replace(fit, model_name=NORMALIZED)

        with patch.object(core_api, 'fit_profile', side_effect=mislabeled):
            analysis = self.analyze(prepared())
        self.assertFalse(analysis.model_results)
        self.assertEqual(analysis.failed_keys, (MIXED,))
        self.assertIn('in vitro', analysis.errors[MIXED].message)
        self.assertIn(EXP, analysis.errors[MIXED].message)

    def test_successfully_fitted_mixed_pair_still_defers_predictions(self):
        analysis = self.analyze(prepared())
        self.assertFalse(analysis.errors)
        prediction = TimeCourse([1., 2.], [.8, .6])
        for operation in (predict_in_vivo, generate_trajectory_ensembles):
            with self.subTest(operation=operation.__name__):
                outputs = operation(analysis, prediction, n_samples=2)
                self.assertFalse(outputs.results)
                self.assertEqual(len(outputs.errors), 3)
                for error in outputs.errors.values():
                    self.assertIn('not yet supported', error.message)
                    self.assertIn('different in vitro and in vivo models', error.message)


if __name__ == '__main__':
    unittest.main()
