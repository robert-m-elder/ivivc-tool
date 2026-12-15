"""Fitted IVIVC truth reaches scheduling, simulation, updating, and endpoints."""
import unittest

import numpy as np

from ivivc_core import get_model_spec
from study_design_core import existing_observations_from_time_course, reweight_reference_ensemble
from utilities.design_combined import run_combined_generation
from utilities.design_combined_endpoints import build_combined_endpoint_inspection
from utilities.design_combined_results import present_combined_result
from test_design_combined import CANDIDATE, course, run
from test_design_combined_references import source_form
from test_design_reference_sources import courses


def extended_form(**changes):
    values = source_form('ivivc', combined_in_vivo_model='exponential',
                         combined_in_vivo_recovery_model='linear',
                         combined_in_vivo_allow_extrapolation='on',
                         combined_reference_last_time='20')
    values.update(changes)
    return values


class CombinedModelReferenceIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        vitro, vivo, target = courses()
        cls.inputs = dict(reference_in_vitro=vitro, reference_in_vivo=vivo,
                          reference_prediction=target)
        cls.generated_form = extended_form(
            combined_candidate_0_in_vivo_kind='generated',
            combined_candidate_0_in_vivo_number_of_times='3',
            combined_in_vivo_first_time='0', combined_in_vivo_last_time='20',
            combined_in_vivo_time_step='2', combined_in_vivo_fixed_times='0')
        cls.generated = run(cls.generated_form, **cls.inputs)

    def test_generated_schedules_and_simulated_truth_use_the_fitted_extended_reference(self):
        result = self.generated
        reference = result.references['in_vivo']
        details = result.source_details['in_vivo']['reference_source']
        original = details['ivivc_prediction_reference']
        fitted = details['reference_model_ensemble']
        self.assertEqual(reference.supported_time_range, (0., 20.))
        self.assertLess(original.supported_time_range[1], reference.supported_time_range[1])
        self.assertTrue(details['reference_extrapolation_used'])
        spec = get_model_spec(details['reference_model_name'])
        np.testing.assert_allclose(reference.central_curve,
            spec.model_function(reference.time_grid, **fitted.central_parameter_mapping))
        outcome, = result.generation_outcomes
        self.assertEqual(outcome['status'], 'available')
        self.assertEqual(outcome['generation_model'], 'linear')
        times = result.designs[CANDIDATE].in_vivo_times
        self.assertIn(0., times)
        self.assertTrue(np.any(times > original.supported_time_range[1]))
        candidate = result.comparison.results[CANDIDATE]
        recovery = candidate.recovery['in_vivo']
        plan = result.comparison.simulation_plans['in_vivo']
        np.testing.assert_allclose(recovery.true_curves,
            reference.evaluate(recovery.evaluation_times, draw_indices=plan.trajectory_draw_indices))
        self.assertEqual(candidate.sampling_counts['in_vivo'].existing_distinct_times, 0)
        endpoints = build_combined_endpoint_inspection(result)['in_vivo']
        self.assertEqual((endpoints['baseline_time'], endpoints['horizon']), (0., 20.))
        self.assertEqual(endpoints['candidates'][0]['endpoints'][0]['n_simulations'], 2)
        context = present_combined_result(result)
        self.assertIn('fitted in vivo reference model', context['result_context']['narrative'][0])
        self.assertIn('Exponential', dict(context['result_context']['choices'])[
            'Fitted generating-reference models'])
        self.assertIn('Linear', dict(context['result_context']['choices'])[
            'Generation and recovery models'])

    def test_generation_preview_and_assessment_keep_the_same_reference_and_schedule(self):
        preview = run_combined_generation(self.generated_form, **self.inputs)
        np.testing.assert_array_equal(preview.references['in_vivo'].value_draws,
                                      self.generated.references['in_vivo'].value_draws)
        np.testing.assert_array_equal(preview.references['in_vivo'].draw_weights,
                                      self.generated.references['in_vivo'].draw_weights)
        np.testing.assert_array_equal(preview.designs[CANDIDATE].in_vivo_times,
                                      self.generated.designs[CANDIDATE].in_vivo_times)

    def test_retained_update_reweights_fitted_curves_once_and_keeps_observations_fixed(self):
        history = course(time=(0., 4.), rate=.1)
        result = run(extended_form(combined_in_vivo_mode='additions',
                                  combined_in_vivo_reference_update='reweight_prior',
                                  combined_candidate_0_in_vivo_times='10,20'),
                     existing_in_vivo=history, **self.inputs)
        details = result.source_details['in_vivo']
        prior, reference = details['prior_reference'], result.references['in_vivo']
        expected = reweight_reference_ensemble(
            prior, existing_observations_from_time_course(result.analyzed_existing['in_vivo']))
        np.testing.assert_array_equal(reference.value_draws, prior.value_draws)
        np.testing.assert_allclose(reference.draw_weights, expected.posterior_weights)
        self.assertEqual(reference.n_draws,
                         details['reference_source']['ivivc_prediction_reference'].n_draws)
        for batches in result.comparison.results[CANDIDATE].observation_batches['in_vivo']:
            np.testing.assert_array_equal(batches['existing'].value, history.value)
            np.testing.assert_array_equal(batches['existing'].observation_uncertainty.sigma,
                                          history.observation_uncertainty.sigma)


if __name__ == '__main__':
    unittest.main()
