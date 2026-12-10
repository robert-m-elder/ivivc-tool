"""Small real studies exercise systematic allocations across request boundaries."""

import unittest
import warnings

import numpy as np

from utilities.design_combined import run_combined_comparison, run_combined_generation
from utilities.design_combined_results import (
    present_combined_generation_result, present_combined_result,
)
from utilities.design_planning import PlanningInputError
from test_design_combined import course, form
from test_design_combined_generation import timing_window


def systematic_form(**changes):
    values = {key: value for key, value in form().items()
              if not key.startswith('combined_candidate_')}
    values.update(
        combined_sweep_enabled='on',
        combined_sweep_number_of_times='3,4', combined_sweep_replicates='1,2',
        combined_recover_in_vitro='on',
        combined_in_vitro_mode='prospective', combined_in_vitro_source='file',
        combined_in_vitro_model='exponential_normalized',
        combined_in_vitro_recovery_model='exponential_normalized',
        combined_in_vitro_observation_kind='constant_sd',
        combined_in_vitro_observation_value='.02',
        combined_in_vitro_first_time='0', combined_in_vitro_last_time='4',
        combined_in_vitro_time_step='1', combined_in_vitro_baseline_time='0',
        combined_in_vitro_fixed_times='0',
        combined_in_vivo_first_time='0', combined_in_vivo_last_time='8',
        combined_in_vivo_time_step='2', combined_in_vivo_baseline_time='0',
        combined_in_vivo_fixed_times='0',
    )
    values.update(changes)
    return values


def execute(operation, values, **inputs):
    for side, times, rate in (('in_vitro', (0., 1., 2., 3., 4.), .2),
                              ('in_vivo', (0., 2., 4., 6., 8.), .1)):
        if values.get('combined_' + side + '_source') == 'file':
            inputs.setdefault(side + '_source', course(time=times, rate=rate))
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Mean of empty slice', category=RuntimeWarning)
        return operation(values, **inputs)


class CombinedSystematicStudies(unittest.TestCase):
    def test_matched_counts_reproduce_explicit_named_studies_on_each_environment_grid(self):
        values = systematic_form()
        swept = execute(run_combined_comparison, values)
        variants = swept.settings['candidate_manifest']['variants']
        self.assertEqual(len(variants), 4)
        explicit = {key: value for key, value in values.items()
                    if not key.startswith('combined_sweep_')}
        for index, (name, variant) in enumerate(variants.items()):
            prefix = f'combined_candidate_{index}_'
            explicit[prefix + 'name'] = name
            for side, allocation in variant['allocation'].items():
                explicit.update({prefix + side + '_kind': 'generated',
                                 prefix + side + '_number_of_times': str(allocation['number_of_times']),
                                 prefix + side + '_replicates': str(allocation['replicates'])})
        named = execute(run_combined_comparison, explicit)
        self.assertEqual(set(swept.comparison.results), set(named.comparison.results))
        for name, variant in variants.items():
            allocation = variant['allocation']
            self.assertEqual(allocation['in_vitro'], allocation['in_vivo'])
            n_times = allocation['in_vitro']['number_of_times']
            replicates = allocation['in_vitro']['replicates']
            for side, step in (('in_vitro', 1.), ('in_vivo', 2.)):
                old, new = swept.comparison.results[name], named.comparison.results[name]
                times = getattr(swept.designs[name], side + '_times')
                self.assertEqual(len(times), n_times)
                np.testing.assert_array_equal(times % step, 0.)
                np.testing.assert_array_equal(times, getattr(named.designs[name], side + '_times'))
                self.assertEqual(old.sampling_counts[side].new_measurements, n_times * replicates)
                for before, after in zip(old.observations[side], new.observations[side]):
                    np.testing.assert_array_equal(before.value, after.value)
                    np.testing.assert_array_equal(before.observation_uncertainty.sigma,
                                                  after.observation_uncertainty.sigma)
                self.assertTrue(np.isfinite(old.recovery[side].fitted_curves).all())
                self.assertTrue(np.isfinite(old.recovery[side].integrated_rmse).all())
                np.testing.assert_array_equal(old.recovery[side].fitted_curves,
                                              new.recovery[side].fitted_curves)
                np.testing.assert_array_equal(old.recovery[side].integrated_rmse,
                                              new.recovery[side].integrated_rmse)
        # Matched allocations do not impose shared time coordinates.
        self.assertTrue(any(not np.array_equal(item.in_vitro_times, item.in_vivo_times)
                            for item in swept.designs.values()))

    def test_additional_counts_exclude_each_environment_history_and_preserve_its_precision(self):
        histories = {'in_vitro': course(time=(0., 1.), rate=.2),
                     'in_vivo': course(time=(0., 2.), rate=.1)}
        values = systematic_form(
            combined_sweep_number_of_times='2,3', combined_sweep_replicates='2',
            combined_in_vitro_mode='additions', combined_in_vivo_mode='additions',
            combined_in_vitro_first_time_mode='latest_completed',
            combined_in_vivo_first_time_mode='latest_completed',
            combined_in_vitro_fixed_times='0,2', combined_in_vivo_fixed_times='0,4')
        result = execute(run_combined_comparison, values,
                         **{'existing_' + side: old for side, old in histories.items()})
        variants = result.settings['candidate_manifest']['variants']
        self.assertEqual(len(result.comparison.results), 2)
        for name, candidate in result.comparison.results.items():
            for side, old in histories.items():
                number = variants[name]['allocation'][side]['number_of_times']
                times = getattr(result.designs[name], side + '_times')
                self.assertEqual(len(times), number)
                self.assertTrue((times > old.time.max()).all())
                self.assertFalse(np.isin(times, old.time).any())
                counts = candidate.sampling_counts[side]
                self.assertEqual((counts.existing_distinct_times, counts.additional_distinct_times,
                                  counts.new_measurements), (2, number, 2 * number))
                for batches in candidate.observation_batches[side]:
                    retained = batches['existing']
                    np.testing.assert_array_equal(retained.value, old.value)
                    np.testing.assert_array_equal(retained.observation_uncertainty.sigma,
                                                  old.observation_uncertainty.sigma)
                    np.testing.assert_array_equal(retained.observation_uncertainty.replicate_counts,
                                                  old.observation_uncertainty.replicate_counts)

    def test_preview_preserves_manifest_and_schedules_without_using_assessment_controls(self):
        values = systematic_form(
            combined_sweep_number_of_times='3', combined_ivivc='on',
            combined_approach='approach2', combined_method='value_ratio',
            combined_ivivc_in_vitro_model='exponential_normalized',
            combined_ivivc_in_vivo_model='exponential_normalized',
            combined_relationship='on', combined_evaluation_times='1,3',
            combined_interval_draws='4')
        preview = execute(run_combined_generation, dict(values,
            combined_ivivc='on', combined_approach='inactive invalid approach',
            combined_method='inactive invalid method', combined_assess_target='on',
            combined_evaluation_times='inactive invalid times',
            combined_interval_draws='inactive invalid count', n_simulations='inactive invalid count'),
            prediction=object())
        compared = execute(run_combined_comparison, values)
        self.assertIsNone(preview.comparison)
        self.assertEqual(preview.settings['candidate_manifest'],
                         compared.settings['candidate_manifest'])
        self.assertEqual(set(preview.designs), set(compared.designs))
        for candidate in compared.comparison.results.values():
            self.assertTrue(candidate.ivivc.fit_success.all())
            self.assertTrue(all(item.relationship.point_available.all()
                                for item in candidate.ivivc.assessments))
        for side in ('in_vitro', 'in_vivo'):
            np.testing.assert_array_equal(preview.references[side].value_draws,
                                          compared.references[side].value_draws)
            for name in preview.designs:
                np.testing.assert_array_equal(getattr(preview.designs[name], side + '_times'),
                                              getattr(compared.designs[name], side + '_times'))
        context = present_combined_generation_result(preview)
        self.assertEqual({row['name'] for row in context['generation_candidates']}, set(preview.designs))

    def test_one_environment_sweep_keeps_future_companion_allocation_and_ignores_retained_only_fields(self):
        values = systematic_form(
            combined_sweep_mode='in_vitro', combined_sweep_number_of_times='3',
            combined_sweep_replicates='1,2',
            combined_sweep_in_vivo_number_of_times='3', combined_sweep_in_vivo_replicates='4')
        result = execute(run_combined_comparison, values)
        variants = result.settings['candidate_manifest']['variants']
        self.assertEqual(len(variants), 2)
        companions = []
        for name, candidate in result.comparison.results.items():
            self.assertEqual(variants[name]['allocation']['in_vivo'],
                             {'number_of_times': 3, 'replicates': 4})
            self.assertEqual(candidate.sampling_counts['in_vivo'].new_measurements, 12)
            companions.append(candidate.observations['in_vivo'])
            for observed in candidate.observations['in_vivo']:
                np.testing.assert_allclose(observed.observation_uncertainty.sigma, .03 / 2)
        for first, second in zip(*companions):
            np.testing.assert_array_equal(first.value, second.value)

        old = course()
        retained = execute(run_combined_comparison, dict(values,
            combined_in_vivo_mode='fixed', combined_in_vivo_source='none',
            combined_sweep_in_vivo_number_of_times='inactive invalid count',
            combined_sweep_in_vivo_replicates='inactive invalid count'), existing_in_vivo=old)
        self.assertEqual(len(retained.comparison.results), 2)
        for variant in retained.settings['candidate_manifest']['variants'].values():
            self.assertEqual(set(variant['allocation']), {'in_vitro'})
        for candidate in retained.comparison.results.values():
            self.assertEqual(candidate.sampling_counts['in_vivo'].new_measurements, 0)
            for observed in candidate.observations['in_vivo']:
                np.testing.assert_array_equal(observed.time, old.time)
                np.testing.assert_array_equal(observed.value, old.value)
                np.testing.assert_array_equal(observed.observation_uncertainty.sigma,
                                              old.observation_uncertainty.sigma)

    def test_infeasible_allocations_remain_identifiable_in_matched_and_independent_results(self):
        for mode, requested, available in (('matched', 2, 1), ('independent', 4, 2)):
            with self.subTest(mode=mode):
                values = systematic_form(
                    combined_sweep_mode=mode, combined_sweep_number_of_times='1,3',
                    combined_sweep_replicates='1',
                    combined_sweep_in_vitro_number_of_times='3,4',
                    combined_sweep_in_vitro_replicates='1',
                    combined_sweep_in_vivo_number_of_times='1,3',
                    combined_sweep_in_vivo_replicates='1', **timing_window())
                result = execute(run_combined_comparison, values)
                variants = result.settings['candidate_manifest']['variants']
                self.assertEqual(len(variants), requested)
                feasible = {name for name, variant in variants.items()
                            if variant['allocation']['in_vivo']['number_of_times'] == 3}
                self.assertEqual(len(feasible), available)
                self.assertEqual(set(result.designs), feasible)
                self.assertEqual(set(result.comparison.results), feasible)
                self.assertEqual({row['candidate'] for row in result.generation_outcomes}, set(variants))
                for outcome in result.generation_outcomes:
                    self.assertEqual(outcome['variant_id'], variants[outcome['candidate']]['variant_id'])
                    if outcome['side'] == 'in_vivo':
                        self.assertEqual(outcome['status'],
                                         'available' if outcome['candidate'] in feasible else 'infeasible')
                context = present_combined_result(result)
                self.assertEqual({row['name'] for row in context['comparison_overview']['candidates']}, set(variants))

    def test_excessive_systematic_work_is_rejected_before_any_source_is_required(self):
        values = systematic_form(
            combined_sweep_mode='independent', n_simulations='200',
            combined_sweep_in_vitro_number_of_times='3,4,5',
            combined_sweep_in_vitro_replicates='1,2,3',
            combined_sweep_in_vivo_number_of_times='3,4,5',
            combined_sweep_in_vivo_replicates='1,2,3')
        # Missing sources would fail preparation. This request must instead be
        # rejected from its expanded simulation workload before fitting begins.
        with self.assertRaises(PlanningInputError) as caught:
            run_combined_comparison(values)
        self.assertEqual(caught.exception.field_id, 'n_simulations')


if __name__ == '__main__':
    unittest.main()
