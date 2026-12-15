"""Exact schedule records remain reachable in real, script-free result markup."""
from pathlib import Path
import json
import pickle
import unittest
from unittest.mock import patch

import numpy as np

from ivivc_core import ResolvedObservationUncertainty, TimeCourse
from utilities.design_calibration_results import present_calibration_result
from utilities.design_combined_results import present_combined_result
from test_design_calibration import run as calibration_run, settings as calibration_settings
from test_design_combined import course, form, ivivc_form, run as combined_run
from test_design_combined_schedules import timing
from test_design_combined_presentation import ResultTree

try:
    from jinja2 import Environment, FileSystemLoader, StrictUndefined
except ImportError:
    Environment = None


def history(*, counts):
    return TimeCourse([0., 2., 2.], [1., .82, .81], observation_uncertainty=
        ResolvedObservationUncertainty([.03, .02, .04], response_kind='mean',
                                       replicate_counts=counts, source='supplied_sem'))


def retained_values(result):
    return pickle.dumps((result.settings, result.designs, result.analyzed_existing,
                         result.generation_outcomes,
                         None if result.comparison is None else result.comparison.summaries))


@unittest.skipIf(Environment is None, 'Exact-time render checks require Jinja2.')
class ExactTimePresentation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = {}
        for approach in ('approach1', 'approach2'):
            calibration = (dict(cal_approach='approach1', cal_model='linear',
                                cal_method='time_mapping') if approach == 'approach1' else {})
            combined = (dict(combined_approach='approach1', combined_model='linear',
                             combined_method='time_mapping') if approach == 'approach1' else {})
            cls.results['calibration', approach] = calibration_run(calibration_settings(**calibration))
            cls.results['combined', approach] = combined_run(ivivc_form(**combined),
                in_vivo_source=course(), existing_in_vitro=course(rate=.2))
        cls.repeated = {
            'calibration': calibration_run(calibration_settings(
                cal_candidate_0_name='Repeated <sampling>', cal_in_vivo_mode='additions',
                cal_candidate_0_in_vivo_times='2,7.123456789'),
                existing_in_vivo=history(counts=[3, 8, 4])),
            'combined': combined_run(form(combined_candidate_0_name='Repeated <sampling>',
                combined_in_vivo_mode='additions',
                combined_candidate_0_in_vivo_times='2,7.123456789'),
                existing_in_vivo=history(counts=None), in_vivo_source=course()),
        }
        cls.timed = combined_run(form(combined_in_vivo_model='linear',
            combined_in_vivo_recovery_model='linear',
            combined_candidate_0_name='Generated <anchor>',
            combined_candidate_0_in_vivo_kind='generated',
            combined_candidate_0_in_vivo_number_of_times='3',
            combined_candidate_1_name='Manual <eligibility>',
            combined_candidate_1_in_vivo_times='0,2,4',
            combined_candidate_1_in_vivo_replicates='2',
            combined_in_vivo_first_time='0', combined_in_vivo_last_time='10',
            combined_in_vivo_time_step='1', combined_in_vivo_fixed_times='4',
            combined_in_vivo_constraints='on',
            **timing(0, kind='latest_before', label='Deadline', upper_time='4'),
            **timing(1, label='Early window', upper_time='4')),
            in_vivo_source=course(time=(0., 2., 4., 6., 8., 10.)))
        cls.partial = combined_run(form(
            combined_recover_in_vitro='on', combined_in_vitro_mode='prospective',
            combined_in_vitro_source='file',
            combined_in_vitro_model='exponential_normalized',
            combined_in_vitro_recovery_model='exponential_normalized',
            combined_in_vivo_mode='additions',
            combined_candidate_0_name='Incomplete <pair>',
            combined_candidate_0_in_vitro_times='0,2,4',
            combined_candidate_0_in_vitro_replicates='2',
            combined_candidate_0_in_vivo_kind='generated',
            combined_candidate_0_in_vivo_number_of_times='4',
            combined_in_vivo_first_time='0', combined_in_vivo_last_time='4',
            combined_in_vivo_time_step='2',
            combined_candidate_1_name='Complete pair',
            combined_candidate_1_in_vitro_times='0,2,4',
            combined_candidate_1_in_vitro_replicates='2',
            combined_candidate_1_in_vivo_times='2,6',
            combined_candidate_1_in_vivo_replicates='2'),
            in_vitro_source=course(rate=.2), in_vivo_source=course(),
            existing_in_vivo=history(counts=[3, 8, 4]))
        cls.environment = Environment(loader=FileSystemLoader(Path(__file__).parents[1] / 'templates'),
                                      autoescape=True, undefined=StrictUndefined)

    def present(self, result, task):
        before = retained_values(result)
        presenter = present_combined_result if task == 'combined' else present_calibration_result
        with patch('numpy.random.default_rng', side_effect=AssertionError('No new simulation draws')), \
             patch('study_design_core.curve_recovery.fit_model_once',
                   side_effect=AssertionError('No response refits')), \
             patch('study_design_core.calibration_assessment.assess_ivivc_calibration',
                   side_effect=AssertionError('No IVIVC refits')):
            context = presenter(result)
        self.assertEqual(retained_values(result), before)
        tree = ResultTree(self.environment.get_template(f'design/_{task}_results.html').render(**context))
        environments = (context['schedule_timelines'] if task == 'combined'
                        else context['schedule_explanations'])
        return context, tree, environments

    @staticmethod
    def schedules(environments):
        for environment in environments:
            data = environment.get('inspection', {}).get('schedule_data', environment)
            for schedule in data['schedules']:
                yield environment, data, schedule

    def section(self, tree, environment, schedule):
        return next(node for node in tree.marked('data-exact-schedule')
                    if node['attrs']['data-exact-schedule'] == schedule['id']
                    and node['attrs']['data-exact-environment'] == environment['side'])

    def test_native_disclosures_and_all_schedule_records_are_available_without_scripts(self):
        for (task, approach), result in self.results.items():
            with self.subTest(task=task, approach=approach):
                context, tree, environments = self.present(result, task)
                details, = tree.marked('data-design-exact-times')
                self.assertEqual(details['attrs']['data-design-exact-times'], task)
                self.assertNotIn('open', details['attrs'])
                self.assertFalse(any('data-design-plot-fallback' in node['attrs']
                                     for node in details['ancestors']))
                summary = tree.by_id(task + '-exact-times-heading')
                self.assertEqual(summary['tag'], 'summary')
                self.assertIn(details, summary['ancestors'])
                for environment, data, schedule in self.schedules(environments):
                    section = self.section(tree, environment, schedule)
                    self.assertIn(details, section['ancestors'])
                    self.assertNotIn('hidden', section['attrs'])
                    hook = ('data-combined-inspection-candidate' if task == 'combined'
                            else 'data-calibration-schedule-detail')
                    self.assertEqual(section['attrs'][hook], schedule['id'])
                    for point in schedule.get('completed_points', data['completed_points']) + schedule['points']:
                        self.assertTrue(any(node['tag'] == 'th' and section in node['ancestors']
                                            and node['text'].strip() == str(point['time']) for node in tree.nodes))
                if task == 'calibration' and approach == 'approach1':
                    self.assertFalse(context['calibration_inspection']['supported'])
                json.dumps(environments, allow_nan=False)

    def test_exact_decimals_separate_new_repeats_from_history_and_preserve_unknown_units(self):
        for task, result in self.repeated.items():
            with self.subTest(task=task):
                _, tree, environments = self.present(result, task)
                environment, data, schedule = next(row for row in self.schedules(environments)
                                                   if row[0]['side'] == 'in_vivo')
                section = self.section(tree, environment, schedule)
                points = schedule.get('completed_points', data['completed_points']) + schedule['points']
                rows = [row for row in tree.marked('data-exact-time-role') if section in row['ancestors']]
                self.assertEqual(len(rows), len(points))
                repeated = [row for row in rows if any(node['tag'] == 'th' and row in node['ancestors']
                                                       and node['text'].strip() == '2.0' for node in tree.nodes)]
                self.assertEqual([row['attrs']['data-exact-time-role'] for row in repeated],
                                 ['retained', 'proposed'])
                self.assertIn('7.123456789', section['text'])
                self.assertIn(schedule['name'], section['text'])
                self.assertFalse(any(node['tag'] in ('sampling', 'pair') for node in tree.nodes))
                retained = next(point for point in points if point['time'] == 2. and point['completed'])
                self.assertEqual(retained['completed_rows'], 2)
                if task == 'calibration':
                    self.assertEqual(retained['completed_units'], 12)
                    self.assertIn('12', repeated[0]['text'])
                else:
                    self.assertIsNone(retained['completed_units'])
                    self.assertRegex(repeated[0]['text'], r'(?i)(not reported|not supplied|unknown|unavailable)')
                self.assertTrue(next(point for point in schedule['points'] if point['time'] == 2.)['repeated_existing'])

    def test_generated_anchor_evidence_and_manual_deadline_eligibility_remain_distinct(self):
        _, tree, environments = self.present(self.timed, 'combined')
        schedules = {schedule['name']: (environment, schedule)
                     for environment, _, schedule in self.schedules(environments)}
        generated_environment, generated = schedules['Generated <anchor>']
        manual_environment, manual = schedules['Manual <eligibility>']
        anchor = next(point for point in generated['points'] if point['time'] == 4.)
        self.assertTrue(anchor['user_fixed'])
        self.assertEqual(anchor['latest_before'], ['Deadline'])
        self.assertEqual(anchor['contributes_to'], ['Early window'])
        eligible = next(point for point in manual['points'] if point['time'] == 4.)
        self.assertEqual(eligible['latest_before'], [])
        self.assertEqual(eligible['deadline_eligibility'], ['Deadline'])
        for environment, schedule in ((generated_environment, generated), (manual_environment, manual)):
            section = self.section(tree, environment, schedule)
            for point in schedule['points']:
                for explanation in point['explanations']:
                    self.assertIn(explanation, section['text'])
        generated_rule = next(row for row in generated['timing_requirements'] if row['kind'] == 'latest_before')
        manual_rule = next(row for row in manual['timing_requirements'] if row['kind'] == 'latest_before')
        self.assertTrue(generated_rule['latest_selected'])
        self.assertFalse(manual_rule['latest_selected'])

    def test_timeline_fallback_keeps_each_schedules_retained_requirement_bounds(self):
        _, tree, environments = self.present(self.timed, 'combined')
        for environment, _, schedule in self.schedules(environments):
            wrapper, = [node for node in tree.marked('data-combined-inspection-timeline')
                        if node['attrs']['data-combined-inspection-timeline'] == environment['side']]
            row, = [node for node in tree.marked('data-combined-inspection-candidate')
                    if node['tag'] == 'tr' and wrapper in node['ancestors']
                    and node['attrs']['data-combined-inspection-candidate'] == schedule['id']]
            for requirement in schedule['timing_requirements']:
                self.assertIn(requirement['label'], row['text'])
                bounds = (('lower', 'upper') if requirement['kind'] == 'window' else ('deadline',))
                for key in bounds:
                    if requirement[key] is not None:
                        self.assertIn(str(requirement[key]), row['text'])

    def test_incomplete_candidate_keeps_known_side_and_history_without_inventing_a_schedule(self):
        _, tree, environments = self.present(self.partial, 'combined')
        partial = [(environment, data, schedule) for environment, data, schedule in self.schedules(environments)
                   if schedule['name'] == 'Incomplete <pair>']
        self.assertEqual(len(partial), 2)
        for environment, data, schedule in partial:
            section = self.section(tree, environment, schedule)
            self.assertFalse(schedule['simulated'])
            rows = [row for row in tree.marked('data-exact-time-role') if section in row['ancestors']]
            if environment['side'] == 'in_vitro':
                self.assertTrue(schedule['available'])
                self.assertEqual([point['time'] for point in schedule['points']], [0., 2., 4.])
                self.assertEqual(len(rows), 3)
            else:
                self.assertFalse(schedule['available'])
                self.assertEqual(schedule['points'], [])
                self.assertEqual([point['time'] for point in schedule['completed_points']], [0., 2.])
                self.assertTrue(rows)
                self.assertTrue(all(row['attrs']['data-exact-time-role'] == 'retained' for row in rows))


if __name__ == '__main__':
    unittest.main()
