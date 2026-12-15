"""Time-zero defaults consume N without creating observations or widening support."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from study_design_core import fit_reference_model_ensemble
from utilities.design_combined import run_combined_generation
from utilities.design_combined_schedules import _generate_schedule
from utilities.design_planning import PlanningInputError
from test_design_combined import CANDIDATE, course, form, run
from test_design_combined_generation import generated_form, timing_window


def values(**changes):
    return generated_form(combined_in_vivo_fixed_times='', **changes)


class CombinedZeroBaseline(unittest.TestCase):
    def test_new_generated_studies_include_zero_within_n_in_each_environment(self):
        result = run(values(
            combined_recover_in_vitro='on', combined_in_vitro_source='file',
            combined_in_vitro_model='exponential_normalized',
            combined_in_vitro_recovery_model='exponential_normalized',
            combined_in_vitro_observation_value='.03',
            combined_candidate_0_in_vitro_kind='generated',
            combined_candidate_0_in_vitro_number_of_times='3',
            combined_candidate_0_in_vitro_replicates='2',
            combined_in_vitro_first_time='0', combined_in_vitro_last_time='8',
            combined_in_vitro_time_step='1'),
            in_vitro_source=course(rate=.2), in_vivo_source=course())
        for side in ('in_vitro', 'in_vivo'):
            times = getattr(result.designs[CANDIDATE], side + '_times')
            self.assertEqual(len(times), 3)
            self.assertEqual(times[0], 0.)
            self.assertEqual(np.count_nonzero(times > 0.), 2)
            outcome = next(row for row in result.generation_outcomes if row['side'] == side)
            self.assertEqual(outcome['zero_time_default']['status'], 'included')
            self.assertTrue(outcome['zero_time_default']['included'])
            self.assertEqual(len(outcome['required_times']), 0)
            self.assertEqual(len(result.settings['sampling'][side]['fixed_times']), 0)
            counts = result.comparison.results[CANDIDATE].sampling_counts[side]
            self.assertEqual(counts.additional_distinct_times, 3)
            self.assertEqual(counts.existing_distinct_times, 0)
            self.assertEqual(counts.new_measurements, 3 * outcome['replicates'])
            for observed in result.comparison.results[CANDIDATE].observations[side]:
                np.testing.assert_array_equal(observed.time, times)

    def test_n_one_keeps_the_baseline_even_with_rank_deficient_information(self):
        result = run(values(combined_candidate_0_in_vivo_number_of_times='1'),
                     in_vivo_source=course())
        outcome, = result.generation_outcomes
        self.assertEqual(outcome['status'], 'available')
        np.testing.assert_array_equal(outcome['times'], [0.])
        self.assertEqual(outcome['new_units'], outcome['replicates'])

    def test_off_releases_only_the_default_and_explicit_zero_remains_mandatory(self):
        off = values(combined_in_vivo_include_zero='off')
        result = run(off, in_vivo_source=course())
        outcome, = result.generation_outcomes
        self.assertFalse(result.settings['sampling']['in_vivo']['include_zero'])
        self.assertEqual(outcome['zero_time_default']['status'], 'optional')
        explicit = dict(off, combined_in_vivo_fixed_times='0')
        result = run(explicit, in_vivo_source=course())
        outcome, = result.generation_outcomes
        self.assertEqual(outcome['zero_time_default']['status'], 'explicit')
        np.testing.assert_array_equal(outcome['required_times'], [0.])
        self.assertIn(0., outcome['times'])

    def test_excluded_zero_and_nonzero_opportunities_do_not_gain_a_baseline(self):
        for changes in (dict(combined_in_vivo_excluded_times='0'),
                        dict(combined_in_vivo_first_time='1')):
            with self.subTest(changes=changes):
                result = run(values(**changes), in_vivo_source=course())
                outcome, = result.generation_outcomes
                self.assertEqual(outcome['status'], 'available')
                self.assertEqual(outcome['zero_time_default']['status'], 'unavailable')
                self.assertNotIn(0., outcome['times'])
                self.assertEqual(len(outcome['times']), 3)

    def test_normalized_source_starting_later_does_not_become_a_time_zero_observation(self):
        source = course(time=(2., 4., 6., 8.))
        result = run(values(combined_normalization='initial_value',
                            combined_in_vivo_model='exponential',
                            combined_in_vivo_recovery_model='exponential',
                            combined_in_vivo_first_time='2', combined_in_vivo_baseline_time='2'),
                     in_vivo_source=source)
        self.assertEqual(result.source_details['in_vivo']['analyzed_source'].value[0], 1.)
        self.assertEqual(result.references['in_vivo'].supported_time_range, (2., 8.))
        self.assertNotIn(0., result.designs[CANDIDATE].in_vivo_times)
        self.assertIsNone(result.analyzed_existing['in_vivo'])

    def test_reference_support_is_checked_without_extending_it_for_the_default(self):
        reference = SimpleNamespace(supported_time_range=(1., 8.))
        environment = SimpleNamespace(reference=reference)
        spec = dict(include_zero=True, fixed_times=np.array([]), excluded_times=np.array([]),
                    grid=np.arange(9.))
        available = dict(status='available', times=np.array([1., 4., 8.]))
        with patch('utilities.design_combined_schedules._generate_schedule_once',
                   return_value=available) as generate:
            outcome = _generate_schedule({}, 'in_vivo', {'number_of_times': 3}, environment,
                spec, np.array([]), {'modes': {'in_vivo': 'prospective'}}, {})
        self.assertIs(generate.call_args.args[4], spec)
        self.assertEqual(reference.supported_time_range, (1., 8.))
        self.assertEqual(outcome['zero_time_default']['status'], 'unavailable')
        self.assertFalse(outcome['zero_time_default']['included'])

    def test_retained_baseline_stays_outside_n_and_ignores_inactive_policy(self):
        history = course(time=(0., 2.))
        result = run(values(combined_in_vivo_mode='additions',
                            combined_in_vivo_include_zero='inactive',
                            combined_candidate_0_in_vivo_number_of_times='3'),
                     existing_in_vivo=history, in_vivo_source=course())
        outcome, = result.generation_outcomes
        self.assertEqual(outcome['zero_time_default']['status'], 'not_applicable')
        self.assertNotIn(0., outcome['times'])
        counts = result.comparison.results[CANDIDATE].sampling_counts['in_vivo']
        self.assertEqual((counts.existing_distinct_times, counts.additional_distinct_times,
                          counts.total_distinct_times), (2, 3, 5))
        for batches in result.comparison.results[CANDIDATE].observation_batches['in_vivo']:
            np.testing.assert_array_equal(batches['existing'].value, history.value)
            np.testing.assert_array_equal(batches['existing'].observation_uncertainty.sigma,
                                          history.observation_uncertainty.sigma)

    def test_constrained_manual_schedule_keeps_exact_times_beside_generated_defaults(self):
        result = run(values(combined_in_vivo_constraints='on',
                            combined_candidate_1_name='Manual',
                            combined_candidate_1_in_vivo_kind='manual',
                            combined_candidate_1_in_vivo_times='2,4,6',
                            combined_candidate_1_in_vivo_replicates='2'),
                     in_vivo_source=course())
        np.testing.assert_array_equal(result.designs['Manual'].in_vivo_times, [2., 4., 6.])
        self.assertIn(0., result.designs[CANDIDATE].in_vivo_times)
        manual = next(row for row in result.generation_outcomes if row['candidate'] == 'Manual')
        self.assertNotIn('zero_time_default', manual)

    def test_required_times_and_timing_can_use_n_without_an_automatic_baseline(self):
        mandatory = run(dict(values(), combined_in_vivo_fixed_times='2,4,6'),
                        in_vivo_source=course())
        outcome, = mandatory.generation_outcomes
        np.testing.assert_array_equal(outcome['times'], [2., 4., 6.])
        self.assertEqual(outcome['zero_time_default']['status'], 'relaxed')
        with patch('utilities.design_combined_schedules.fit_reference_model_ensemble',
                   wraps=fit_reference_model_ensemble) as fit:
            timed = run(values(combined_candidate_0_in_vivo_number_of_times='2', **timing_window()),
                        in_vivo_source=course())
        self.assertEqual(fit.call_count, 1)
        outcome, = timed.generation_outcomes
        self.assertEqual(outcome['status'], 'available')
        self.assertEqual(outcome['requirement_evaluation'].status, 'satisfied')
        self.assertEqual(outcome['zero_time_default']['status'], 'relaxed')
        self.assertNotIn(0., outcome['times'])
        self.assertEqual(len(outcome['times']), 2)

    def test_generation_preview_and_calculation_retain_identical_default_times(self):
        inputs = values()
        preview = run_combined_generation(inputs, in_vivo_source=course())
        result = run(inputs, in_vivo_source=course())
        np.testing.assert_array_equal(preview.designs[CANDIDATE].in_vivo_times,
                                      result.designs[CANDIDATE].in_vivo_times)
        self.assertEqual(preview.generation_outcomes[0]['zero_time_default'],
                         result.generation_outcomes[0]['zero_time_default'])

    def test_unsuccessful_default_search_releases_only_automatic_zero(self):
        spec = dict(include_zero=True, fixed_times=np.array([2.]), excluded_times=np.array([]),
                    grid=np.arange(9.))
        environment = SimpleNamespace(reference=SimpleNamespace(supported_time_range=(0., 8.)))
        attempts = [dict(status='search_limit', times=np.array([])),
                    dict(status='available', times=np.array([2., 5.]), required_times=np.array([2.]))]
        with patch('utilities.design_combined_schedules._generate_schedule_once',
                   side_effect=attempts) as generate:
            outcome = _generate_schedule({}, 'in_vivo', {'number_of_times': 2}, environment,
                spec, np.array([]), {'modes': {'in_vivo': 'prospective'}}, {})
        np.testing.assert_array_equal(generate.call_args_list[0].args[4]['fixed_times'], [0., 2.])
        np.testing.assert_array_equal(generate.call_args_list[1].args[4]['fixed_times'], [2.])
        np.testing.assert_array_equal(spec['fixed_times'], [2.])
        np.testing.assert_array_equal(outcome['required_times'], [2.])
        self.assertEqual(outcome['zero_time_default']['status'], 'relaxed')
        self.assertFalse(outcome['zero_time_default']['included'])

    def test_invalid_policy_is_field_linked_only_for_active_generated_new_studies(self):
        with self.assertRaises(PlanningInputError) as caught:
            run(values(combined_in_vivo_include_zero='bad'), in_vivo_source=course())
        self.assertEqual(caught.exception.field_id, 'combined_in_vivo_include_zero')
        manual = run(form(combined_in_vivo_constraints='on',
                          combined_in_vivo_first_time='0', combined_in_vivo_last_time='8',
                          combined_in_vivo_time_step='1', combined_in_vivo_include_zero='bad',
                          combined_candidate_0_in_vivo_times='2,4,6'),
                     in_vivo_source=course())
        np.testing.assert_array_equal(manual.designs[CANDIDATE].in_vivo_times, [2., 4., 6.])


if __name__ == '__main__':
    unittest.main()
