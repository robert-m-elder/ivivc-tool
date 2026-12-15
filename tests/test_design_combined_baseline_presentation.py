"""Time-zero provenance and new/retained counts stay distinct in every output."""
from pathlib import Path
import unittest

import numpy as np

from utilities.design_combined import run_combined_generation
from utilities.design_combined_results import present_combined_generation_result, present_combined_result
from test_design_combined import CANDIDATE, course, form, run
from test_design_combined_generation import generated_form
from test_design_combined_presentation import ResultTree

try:
    from jinja2 import Environment, FileSystemLoader, StrictUndefined
except ImportError:
    Environment = None


class CombinedBaselinePresentation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.new_form = generated_form(combined_in_vivo_fixed_times='')
        cls.new = run(cls.new_form, in_vivo_source=course())
        cls.history = course(time=(0.,))
        cls.additions = run(generated_form(
            combined_in_vivo_mode='additions', combined_in_vivo_fixed_times=''),
            existing_in_vivo=cls.history, in_vivo_source=course())

    def timeline(self, context):
        timeline, = context['schedule_timelines']
        schedule, = timeline['inspection']['schedule_data']['schedules']
        return schedule

    def test_automatic_zero_has_its_own_origin_and_counts_within_the_new_study(self):
        context = present_combined_result(self.new)
        row, = context['schedules']
        self.assertEqual((row['existing'], row['additional'], row['total'], row['proposed'],
                          row['measurements']), (0, 3, 3, 3, 9))
        schedule = self.timeline(context)
        self.assertEqual(len(schedule['points']), 3)
        zero, = [point for point in schedule['points'] if point['time'] == 0.]
        self.assertEqual(zero['origin'], 'default_zero')
        self.assertIn('default_zero', zero['roles'])
        self.assertFalse(zero['user_fixed'])
        self.assertEqual(zero['new_replicates'], 3)
        self.assertFalse(any('heuristic' in text or 'by the user' in text
                             for text in zero['explanations']))
        np.testing.assert_array_equal(self.new.settings['sampling']['in_vivo']['fixed_times'], [])
        section, = context['schedule_sections']
        self.assertEqual(section['zero_time_default']['status'], 'included')
        self.assertEqual(section['required_times'], 'None')
        policy = [value for group in context['settings_groups'] for label, value in group['rows']
                  if label == 'Time zero in generated new studies']
        self.assertEqual(len(policy), 1)
        self.assertIn('within N', policy[0])

    def test_retained_zero_stays_separate_from_three_new_times_and_its_precision_is_unchanged(self):
        context = present_combined_result(self.additions)
        row, = context['schedules']
        self.assertEqual((row['existing'], row['additional'], row['total'], row['proposed'],
                          row['measurements']), (1, 3, 4, 3, 9))
        schedule = self.timeline(context)
        self.assertEqual([point['time'] for point in schedule['completed_points']], [0.])
        self.assertTrue(all(point['time'] > 0 for point in schedule['points']))
        self.assertTrue(all(point['origin'] != 'default_zero' for point in schedule['points']))
        self.assertEqual(schedule['completed_points'][0]['completed_units'], 4)
        for batches in self.additions.comparison.results[CANDIDATE].observation_batches['in_vivo']:
            np.testing.assert_array_equal(batches['existing'].value, self.history.value)
            np.testing.assert_array_equal(batches['existing'].observation_uncertainty.sigma,
                                          self.history.observation_uncertainty.sigma)

    def test_user_required_and_manual_repeated_zero_do_not_acquire_automatic_origin(self):
        explicit = run(generated_form(combined_in_vivo_include_zero='off'), in_vivo_source=course())
        required = self.timeline(present_combined_result(explicit))['points'][0]
        self.assertEqual(required['time'], 0.)
        self.assertEqual(required['origin'], 'user_fixed')
        self.assertNotIn('default_zero', required['roles'])
        manual = run(form(combined_in_vivo_mode='additions'),
                     existing_in_vivo=self.history, in_vivo_source=course())
        context = present_combined_result(manual)
        row, = context['schedules']
        self.assertEqual((row['proposed'], row['additional'], row['repeated'], row['total'],
                          row['measurements']), (3, 2, 1, 3, 9))
        repeated, = [point for point in self.timeline(context)['points'] if point['time'] == 0.]
        self.assertEqual(repeated['origin'], 'manual')
        self.assertTrue(repeated['repeated_existing'])
        self.assertNotIn('default_zero', repeated['roles'])

    @unittest.skipIf(Environment is None, 'Template checks require Jinja2.')
    def test_skipped_default_keeps_its_reason_in_the_exact_times_and_local_details(self):
        result = run(generated_form(combined_in_vivo_fixed_times='',
                                    combined_in_vivo_excluded_times='0'), in_vivo_source=course())
        context = present_combined_result(result)
        schedule = self.timeline(context)
        self.assertFalse(any(point['time'] == 0. for point in schedule['points']))
        self.assertEqual(schedule['zero_time_default']['status'], 'unavailable')
        self.assertIn(schedule['zero_time_default']['message'], schedule['message'])
        environment = Environment(loader=FileSystemLoader(Path(__file__).parents[1] / 'templates'),
                                  autoescape=True, undefined=StrictUndefined)
        tree = ResultTree(environment.get_template('design/_combined_results.html').render(**context))
        notes = tree.marked('data-combined-zero-default')
        self.assertEqual(len(notes), 1)
        self.assertEqual(notes[0]['text'], schedule['zero_time_default']['message'])
        exact, = tree.marked('data-design-exact-times')
        self.assertIn(schedule['zero_time_default']['message'], exact['text'])

    @unittest.skipIf(Environment is None, 'Template checks require Jinja2.')
    def test_preview_retains_numeric_new_retained_and_total_counts_and_policy(self):
        result = run_combined_generation(self.new_form, in_vivo_source=course())
        context = present_combined_generation_result(result)
        candidate, = context['generation_candidates']
        row, = candidate['rows']
        self.assertEqual((row['requested'], row['additional'], row['existing'], row['total']),
                         ('3', '3', '0', '3'))
        self.assertEqual((row['time_count'], row['new_units']), (3, 9))
        self.assertEqual(row['zero_time_default']['status'], 'included')
        environment = Environment(loader=FileSystemLoader(Path(__file__).parents[1] / 'templates'),
                                  autoescape=True, undefined=StrictUndefined)
        html = environment.get_template('design/_candidate_generation.html').render(**context)
        tree = ResultTree(html)
        self.assertIn(row['zero_time_default']['message'], tree.nodes[0]['text'])
        self.assertIn(CANDIDATE, tree.nodes[0]['text'])
        self.assertNotIn('<tag-marker>', html)


if __name__ == '__main__':
    unittest.main()
