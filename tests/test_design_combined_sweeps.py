"""Small real comparisons exercise replicate expansion at integration boundaries.

The parser and schedule helper cover their own combinatorics. These cases check
the resulting studies, shared draws, historical precision, and result identity.
"""

from pathlib import Path
import unittest
import warnings
from unittest.mock import patch

import numpy as np

from utilities.design_combined import run_combined_comparison, run_combined_generation
from utilities.design_combined_results import (
    present_combined_generation_result, present_combined_result,
)
from utilities.design_planning import PlanningInputError
from test_design_combined import CANDIDATE, course, form, ivivc_form
from test_design_combined_generation import generated_form, timing_window

try:
    from jinja2 import Environment, FileSystemLoader, StrictUndefined
except ImportError:
    Environment = None


def execute(operation, values, **inputs):
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Mean of empty slice', category=RuntimeWarning)
        return operation(values, **inputs)


def compare(values=None, **inputs):
    values = form() if values is None else values
    inputs.setdefault('in_vivo_source', course())
    return execute(run_combined_comparison, values, **inputs)


def render(template, context):
    environment = Environment(
        loader=FileSystemLoader(Path(__file__).parents[1] / 'templates'),
        autoescape=True, undefined=StrictUndefined)
    return environment.get_template(template).render(**context)


class CombinedReplicateSweeps(unittest.TestCase):
    def assert_same_studies(self, first, second):
        self.assertEqual(set(first.comparison.results), set(second.comparison.results))
        for side, before in first.comparison.simulation_plans.items():
            after = second.comparison.simulation_plans[side]
            np.testing.assert_array_equal(before.trajectory_draw_indices, after.trajectory_draw_indices)
            np.testing.assert_array_equal(before.standard_normal_errors, after.standard_normal_errors)
        for name, before in first.comparison.results.items():
            after = second.comparison.results[name]
            self.assertEqual(before.sampling_counts, after.sampling_counts)
            for side in ('in_vitro', 'in_vivo'):
                for old, new in zip(before.observations[side], after.observations[side]):
                    if old is None:
                        self.assertIsNone(new)
                        continue
                    np.testing.assert_array_equal(old.time, new.time)
                    np.testing.assert_array_equal(old.value, new.value)
                    np.testing.assert_array_equal(old.observation_uncertainty.sigma,
                                                  new.observation_uncertainty.sigma)
                if side in before.recovery:
                    np.testing.assert_array_equal(before.recovery[side].fitted_curves,
                                                  after.recovery[side].fitted_curves)
                    np.testing.assert_array_equal(before.recovery[side].integrated_rmse,
                                                  after.recovery[side].integrated_rmse)

    def test_single_count_preserves_candidate_identity_and_existing_request_results(self):
        values = form(combined_candidate_0_in_vivo_replicates='2')
        legacy = compare(values)
        self.assertEqual(list(legacy.designs), [CANDIDATE])
        self.assertEqual(legacy.settings['requested_candidate_count'], 1)
        self.assertEqual(legacy.settings['candidate_manifest']['candidate_count'], 1)
        variant = legacy.settings['candidate_manifest']['variants'][CANDIDATE]
        self.assertFalse(variant['is_sweep'])
        self.assertEqual(variant['replicate_counts'], {'in_vivo': 2})
        for policy in ('corresponding', 'all'):
            with self.subTest(policy=policy):
                explicit = compare(dict(values, combined_candidate_0_replicate_combinations=policy))
                self.assert_same_studies(legacy, explicit)
        for observed in legacy.comparison.results[CANDIDATE].observations['in_vivo']:
            np.testing.assert_array_equal(observed.time, [0., 4., 8.])
            np.testing.assert_allclose(observed.observation_uncertainty.sigma, .03 / np.sqrt(2))

    def test_sweep_matches_explicit_candidates_and_preserves_historical_sem_and_shared_errors(self):
        old = course(time=(0., 2.))
        original = (old.time.copy(), old.value.copy(), old.observation_uncertainty.sigma.copy(),
                    old.observation_uncertainty.replicate_counts.copy())
        values = form(combined_in_vivo_mode='additions', combined_in_vivo_source='file',
                      combined_candidate_0_in_vivo_times='2,6,8',
                      combined_candidate_0_in_vivo_replicates='1,4')
        swept = compare(values, existing_in_vivo=old)
        manifest = swept.settings['candidate_manifest']
        self.assertEqual((manifest['specification_count'], manifest['candidate_count']), (1, 2))
        self.assertEqual({row['replicate_counts']['in_vivo'] for row in manifest['variants'].values()}, {1, 4})

        explicit = {key: value for key, value in values.items()
                    if not key.startswith('combined_candidate_')}
        for index, (name, variant) in enumerate(manifest['variants'].items()):
            prefix = f'combined_candidate_{index}_'
            explicit.update({prefix + 'name': name, prefix + 'in_vivo_times': '2,6,8',
                             prefix + 'in_vivo_replicates': str(variant['replicate_counts']['in_vivo'])})
        matched = compare(explicit, existing_in_vivo=old)
        self.assert_same_studies(swept, matched)

        plan = swept.comparison.simulation_plans['in_vivo']
        times = np.array([2., 6., 8.])
        columns = plan.indices_for_times(times)
        expected = swept.references['in_vivo'].evaluate(times, draw_indices=plan.trajectory_draw_indices)
        for name, variant in manifest['variants'].items():
            count = variant['replicate_counts']['in_vivo']
            result = swept.comparison.results[name]
            counts = result.sampling_counts['in_vivo']
            self.assertEqual((counts.existing_distinct_times, counts.additional_distinct_times,
                              counts.repeated_existing_times, counts.new_measurements), (2, 2, 1, 3 * count))
            # Every allocation uses the first n replicate errors from this one
            # experiment plan, then converts the new mean SD to SEM once.
            means = expected + .03 * np.mean(plan.standard_normal_errors[:, :count, :][:, :, columns], axis=1)
            for index, batches in enumerate(result.observation_batches['in_vivo']):
                existing, additions = batches['existing'], batches['additions']
                np.testing.assert_array_equal(existing.value, original[1])
                np.testing.assert_array_equal(existing.observation_uncertainty.sigma, original[2])
                np.testing.assert_array_equal(existing.observation_uncertainty.replicate_counts, original[3])
                np.testing.assert_allclose(additions.value, means[index], rtol=1e-14, atol=1e-14)
                np.testing.assert_allclose(additions.observation_uncertainty.sigma, .03 / np.sqrt(count))
        for actual, expected in zip((old.time, old.value, old.observation_uncertainty.sigma,
                                     old.observation_uncertainty.replicate_counts), original):
            np.testing.assert_array_equal(actual, expected)

    def test_more_than_six_expanded_candidates_retain_recovery_and_ivivc_results(self):
        values = ivivc_form(
            combined_candidate_0_in_vivo_replicates='1,2,3,4',
            combined_candidate_1_name='Second specification',
            combined_candidate_1_in_vivo_times='0,2,4,8',
            combined_candidate_1_in_vivo_replicates='1,2,3,4',
            combined_ivivc_in_vivo_model='exponential_normalized', combined_interval_draws='4')
        result = compare(values, existing_in_vitro=course(rate=.2))
        self.assertEqual(len(result.comparison.results), 8)
        self.assertEqual(result.settings['candidate_manifest']['specification_count'], 2)
        context = present_combined_result(result)
        names = set(result.designs)
        self.assertEqual({row['name'] for row in context['recovery_sections'][0]['rows']}, names)
        self.assertEqual({row['name'] for row in context['ivivc_fit_rows']}, names)
        self.assertEqual({row['name'] for row in context['output_sections'][0]['candidates']}, names)
        self.assertEqual({row['name'] for row in context['schedules']}, names)
        if Environment is not None:
            rendered = render('design/_combined_results.html', context)
            self.assertNotIn('<tag-marker>', rendered)
            self.assertIn('Candidate &lt;tag-marker&gt;', rendered)
            for name in names:
                self.assertIn(name.replace('<', '&lt;').replace('>', '&gt;'), rendered)

    def test_expanded_workload_is_rejected_before_source_fitting(self):
        values = ivivc_form(
            n_simulations='200', combined_interval_draws='500',
            combined_evaluation_times=','.join(str(value) for value in range(100)),
            combined_candidate_0_in_vivo_replicates='1,2,3,4,5,6',
            combined_candidate_1_name='Second specification',
            combined_candidate_1_in_vivo_times='0,2,4,8',
            combined_candidate_1_in_vivo_replicates='1,2,3,4,5,6')
        with patch('utilities.design_combined.prepare_combined_environments',
                   side_effect=AssertionError('Expanded workload must be checked before fitting')):
            with self.assertRaises(PlanningInputError) as caught:
                compare(values)
        self.assertEqual(caught.exception.field_id, 'combined_interval_draws')

    def test_preview_and_comparison_keep_manual_companion_combination_identity(self):
        values = generated_form(
            combined_recover_in_vitro='on', combined_in_vitro_mode='prospective',
            combined_in_vitro_source='file', combined_in_vitro_model='exponential_normalized',
            combined_in_vitro_recovery_model='exponential_normalized',
            combined_in_vitro_observation_kind='constant_sd', combined_in_vitro_observation_value='.02',
            combined_candidate_0_in_vitro_kind='manual', combined_candidate_0_in_vitro_times='0,2,4,8',
            combined_candidate_0_in_vitro_replicates='2,5',
            combined_candidate_0_in_vivo_replicates='1,3',
            combined_candidate_0_replicate_combinations='all')
        preview = execute(run_combined_generation, values, in_vivo_source=course(),
                          in_vitro_source=object(), in_vitro_profile=object())
        result = compare(values, in_vitro_source=course(rate=.2))
        self.assertEqual(preview.settings['candidate_manifest'], result.settings['candidate_manifest'])
        manifest = preview.settings['candidate_manifest']
        allocations = {tuple(row['replicate_counts'][side] for side in ('in_vitro', 'in_vivo'))
                       for row in manifest['variants'].values()}
        self.assertEqual(allocations, {(2, 1), (2, 3), (5, 1), (5, 3)})
        self.assertEqual(set(preview.source_details), {'in_vivo'})
        self.assertEqual(set(preview.designs), set(result.designs))
        np.testing.assert_array_equal(preview.references['in_vivo'].value_draws,
                                      result.references['in_vivo'].value_draws)
        for name, candidate in preview.designs.items():
            np.testing.assert_array_equal(candidate.in_vivo_times, result.designs[name].in_vivo_times)
            self.assertEqual(candidate.in_vivo_observation_model.replicates_per_time,
                             manifest['variants'][name]['replicate_counts']['in_vivo'])
            self.assertEqual(len(candidate.in_vitro_times), 0)
            np.testing.assert_array_equal(result.designs[name].in_vitro_times, [0., 2., 4., 8.])
        context = present_combined_generation_result(preview)
        self.assertEqual({item['name'] for item in context['generation_candidates']}, set(result.designs))
        if Environment is not None:
            rendered = render('design/_candidate_generation.html', context)
            self.assertNotIn('<tag-marker>', rendered)
            self.assertIn('Candidate &lt;tag-marker&gt;', rendered)

    def test_generation_failures_preserve_variant_identity_and_exclude_only_failed_specifications(self):
        values = generated_form(
            combined_candidate_0_in_vivo_number_of_times='1',
            combined_candidate_0_in_vivo_replicates='1,3',
            combined_candidate_1_name='Feasible specification',
            combined_candidate_1_in_vivo_kind='generated',
            combined_candidate_1_in_vivo_number_of_times='3',
            combined_candidate_1_in_vivo_replicates='1,3', **timing_window())
        result = compare(values)
        variants = result.settings['candidate_manifest']['variants']
        self.assertEqual(result.settings['requested_candidate_count'], 4)
        self.assertEqual(len(variants), 4)
        feasible = {name for name, row in variants.items() if row['specification_index'] == 1}
        self.assertEqual(set(result.designs), feasible)
        self.assertEqual(set(result.comparison.results), feasible)
        self.assertEqual(len(result.generation_outcomes), 4)
        for outcome in result.generation_outcomes:
            self.assertEqual(outcome['status'], 'available' if outcome['candidate'] in feasible else 'infeasible')
            self.assertEqual(outcome['replicates'], variants[outcome['candidate']]['replicate_counts']['in_vivo'])
        failed_only = {key: value for key, value in values.items() if not key.startswith('combined_candidate_1_')}
        unavailable = compare(failed_only)
        self.assertIsNone(unavailable.comparison)
        self.assertEqual(unavailable.settings['requested_candidate_count'], 2)
        self.assertEqual(len(unavailable.generation_outcomes), 2)
        context = present_combined_result(unavailable)
        self.assertFalse(context['has_comparison'])
        self.assertEqual({row['name'] for row in context['schedule_sections']},
                         set(unavailable.settings['candidate_manifest']['variants']))


if __name__ == '__main__':
    unittest.main()
