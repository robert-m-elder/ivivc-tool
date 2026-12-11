"""Calibration schedule explanations retain their actual measurement roles."""
from types import SimpleNamespace
import json
import pickle
import unittest
from unittest.mock import patch

import numpy as np

from ivivc_core import ResolvedObservationUncertainty, TimeCourse
from study_design_core import CalibrationDesign, ObservationModel
from utilities.design_calibration_schedules import build_calibration_schedules
from utilities.design_calibration_results import present_calibration_result
from test_design_calibration import run, settings


class CalibrationScheduleExplanations(unittest.TestCase):
    def test_inspection_ids_and_native_times_follow_comparison_order_without_using_fit_results(self):
        history = TimeCourse([0., 2., 2.], [1., .8, .82], observation_uncertainty=
            ResolvedObservationUncertainty([.02, .03, .04], response_kind='mean',
                                           replicate_counts=[3, 8, 4]))
        exact_time = 9.1234567890123
        designs = {
            'First': CalibrationDesign(in_vivo_times=[2., exact_time],
                in_vivo_observation_model=ObservationModel('constant_sd', .03, replicates_per_time=7)),
            'Second': CalibrationDesign(in_vivo_times=[4., 8.],
                in_vivo_observation_model=ObservationModel('constant_sd', .03, replicates_per_time=2)),
        }
        result = SimpleNamespace(
            settings={'varied_environment': 'in_vivo'},
            comparison=SimpleNamespace(results={'Second': object(), 'First': object()}),
            designs=designs, analyzed_existing={'in_vitro': None, 'in_vivo': history},
            source_details={'in_vitro': {'mode': 'fixed'}, 'in_vivo': {'mode': 'additions'}},
            generation_outcomes=[
                dict(candidate='First', side='in_vivo', kind='manual', status='available'),
                dict(candidate='Second', side='in_vivo', kind='generated', status='available'),
            ])
        before = pickle.dumps((result.settings, result.designs, result.analyzed_existing,
                               result.generation_outcomes))
        with patch('numpy.random.default_rng', side_effect=AssertionError('No new studies')):
            vitro, vivo = build_calibration_schedules(result)
        self.assertEqual(vitro['completed_points'], [])
        self.assertTrue(all(not row['points'] for row in vitro['schedules']))
        self.assertEqual([(row['id'], row['name']) for row in vivo['schedules']],
                         [('calibration-design-0', 'Second'), ('calibration-design-1', 'First')])
        self.assertEqual([row['kind'] for row in vivo['schedules']], ['generated', 'manual'])
        first = vivo['schedules'][1]
        self.assertEqual([point['time'] for point in first['points']], [2., exact_time])
        self.assertTrue(all(point['new_replicates'] == 7 and not point['completed']
                            for point in first['points']))
        retained_at_two = next(point for point in vivo['completed_points'] if point['time'] == 2.)
        self.assertEqual((retained_at_two['completed_rows'], retained_at_two['completed_units']), (2, 12))
        self.assertTrue(all(point['explanations'] for row in vivo['schedules'] for point in row['points']))
        self.assertTrue(all(not row['timing_requirements'] for row in vivo['schedules']))
        self.assertEqual(pickle.dumps((result.settings, result.designs, result.analyzed_existing,
                                       result.generation_outcomes)), before)
        json.dumps([vitro, vivo], allow_nan=False)

    def test_retained_only_and_source_only_sides_do_not_invent_measurements_or_historical_units(self):
        history = TimeCourse([4., 4.], [.7, .72])
        result = SimpleNamespace(
            settings={'varied_environment': 'in_vivo'},
            comparison=SimpleNamespace(results={'Retained only': object()}),
            designs={'Retained only': CalibrationDesign()},
            analyzed_existing={'in_vitro': history, 'in_vivo': None},
            source_details={'in_vitro': {'mode': 'fixed'}, 'in_vivo': {'mode': 'prospective'}},
            generation_outcomes=[])
        vitro, vivo = build_calibration_schedules(result)
        self.assertEqual(len(vitro['completed_points']), 1)
        self.assertIsNone(vitro['completed_points'][0]['completed_units'])
        self.assertEqual(vitro['completed_points'][0]['completed_rows'], 2)
        self.assertEqual(vitro['schedules'][0]['points'], [])
        self.assertEqual(vivo['completed_points'], [])
        self.assertEqual(vivo['schedules'][0]['points'], [])
        self.assertTrue(vitro['fixed'])
        json.dumps([vitro, vivo], allow_nan=False)

    def test_both_approaches_render_schedules_independently_of_reconstructed_curve_support(self):
        for changes in ({}, {'cal_approach': 'approach1', 'cal_model': 'linear',
                            'cal_method': 'time_mapping'}):
            with self.subTest(approach=changes.get('cal_approach', 'approach2')):
                result = run(settings(**changes))
                before = pickle.dumps((result.settings, result.designs, result.comparison.summaries,
                                       result.analyzed_existing))
                with patch('numpy.random.default_rng', side_effect=AssertionError('No new studies')):
                    context = present_calibration_result(result)
                environments = context['schedule_explanations']
                expected = [(row['id'], row['name']) for row in context['rows']]
                for environment in environments:
                    self.assertEqual([(row['id'], row['name']) for row in environment['schedules']], expected)
                    for schedule in environment['schedules']:
                        times = getattr(result.designs[schedule['name']], environment['side'] + '_times')
                        np.testing.assert_array_equal([point['time'] for point in schedule['points']], times)
                        self.assertTrue(schedule['available'])
                        self.assertTrue(schedule['simulated'])
                self.assertEqual(pickle.dumps((result.settings, result.designs, result.comparison.summaries,
                                               result.analyzed_existing)), before)
                json.dumps(environments, allow_nan=False)


if __name__ == '__main__':
    unittest.main()
