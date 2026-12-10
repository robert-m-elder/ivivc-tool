"""Sampling coordinates and known historical counts remain separate by role."""
import json
from types import SimpleNamespace
import unittest

import numpy as np

from ivivc_core import ResolvedObservationUncertainty, TimeCourse
from study_design_core import CalibrationDesign, ObservationModel
from utilities.design_combined_timeline import build_combined_timelines


class CombinedTimelineData(unittest.TestCase):
    def test_native_coordinates_keep_repeated_new_measurements_separate_from_shared_history(self):
        history = TimeCourse([0., 2., 2.], [1., .85, .88], observation_uncertainty=
            ResolvedObservationUncertainty([.03, .02, .04], response_kind='mean',
                                           replicate_counts=[3, 8, 4], source='supplied_sem'))
        design = CalibrationDesign(
            in_vitro_times=[.125, 1.75], in_vitro_observation_model=ObservationModel('constant_sd', .02, replicates_per_time=3),
            in_vivo_times=[2., 7.123456789], in_vivo_observation_model=ObservationModel('constant_sd', .03, replicates_per_time=7))
        result = SimpleNamespace(
            settings=dict(active_sides=('in_vitro', 'in_vivo'),
                          modes={'in_vitro': 'prospective', 'in_vivo': 'additions'},
                          sampling={'in_vivo': {'future_policy': 'future_only',
                                               'manual_constraints_enabled': False}}),
            analyzed_existing={'in_vitro': None, 'in_vivo': history},
            designs={'Candidate': design}, comparison=SimpleNamespace(results={'Candidate': object()}),
            generation_outcomes=[dict(candidate='Candidate', side='in_vivo', status='available',
                required_times=np.array([7.123456789]),
                anchors=[dict(label='Selected deadline', selected_time=7.123456789, status='selected')])])
        timelines = build_combined_timelines(result, {'Candidate': 'c19'})
        json.dumps(timelines, allow_nan=False)
        vitro, vivo = [item['inspection']['schedule_data'] for item in timelines]
        self.assertEqual(vitro['completed_points'], [])
        self.assertEqual([point['time'] for point in vitro['schedules'][0]['points']], [.125, 1.75])
        self.assertEqual([(point['time'], point['completed_rows'], point['completed_units'])
                          for point in vivo['completed_points']], [(0., 1, 3), (2., 2, 12)])
        row = vivo['schedules'][0]
        self.assertEqual(row['id'], 'c19')
        self.assertTrue(row['available'] and row['simulated'])
        self.assertEqual([point['time'] for point in row['points']], [2., 7.123456789])
        self.assertTrue(all(not point['completed'] and point['new_replicates'] == 7 for point in row['points']))
        self.assertTrue(row['points'][1]['user_fixed'])
        self.assertEqual(row['points'][1]['latest_before'], ['Selected deadline'])
        self.assertEqual(vivo['latest_completed_time'], 2.)
        # An environment's generation policy must not forbid a manual repeat
        # at that coordinate when manual timing constraints are disabled.
        self.assertIsNone(vivo['future_policy'])
        np.testing.assert_array_equal(history.time, [0., 2., 2.])
        np.testing.assert_array_equal(history.observation_uncertainty.replicate_counts, [3, 8, 4])
        np.testing.assert_array_equal(history.observation_uncertainty.sigma, [.03, .02, .04])

    def test_retained_only_schedules_do_not_invent_unreported_independent_units(self):
        for kind, expected in ((None, None), ('mean', None), ('individual', 2)):
            with self.subTest(response_kind=kind):
                precision = (None if kind is None else ResolvedObservationUncertainty(
                    [.02, .03], response_kind=kind, source='supplied_sem' if kind == 'mean' else 'supplied_sd'))
                history = TimeCourse([4., 4.], [.8, .9], observation_uncertainty=precision)
                result = SimpleNamespace(
                    settings=dict(active_sides=('in_vivo',), modes={'in_vivo': 'fixed'}),
                    analyzed_existing={'in_vivo': history}, designs={}, comparison=None, generation_outcomes=[])
                timeline, = build_combined_timelines(result, {'Excluded pair': 'c3', 'Other pair': 'c4'})
                data = timeline['inspection']['schedule_data']
                self.assertEqual(len(data['completed_points']), 1)
                point, = data['completed_points']
                self.assertEqual((point['completed_rows'], point['completed_units']), (2, expected))
                self.assertEqual([row['id'] for row in data['schedules']], ['c3', 'c4'])
                self.assertTrue(all(row['available'] and not row['simulated'] and not row['points']
                                    for row in data['schedules']))
                json.dumps(timeline, allow_nan=False)


if __name__ == '__main__':
    unittest.main()
