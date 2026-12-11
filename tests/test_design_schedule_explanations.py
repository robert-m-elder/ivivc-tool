"""Sampling explanations retain data roles and actual timing evidence."""
from copy import deepcopy
import json
import pickle
import unittest
from unittest.mock import patch

import numpy as np

from ivivc_core import ResolvedObservationUncertainty, TimeCourse
from study_design_core.requirements import RequirementEvaluation, TimingRequirementsEvaluation
from utilities.design_schedule_explanations import build_schedule_points


def evaluation(*rows):
    return TimingRequirementsEvaluation((0., 2., 4., 6.), tuple(rows), 'not_past_deadline', 'Retained evaluation')


def requirement(label, kind, times, status='satisfied'):
    return RequirementEvaluation(label, kind, tuple(times), len(times), 1, status,
                                 'Retained timing evidence')


class SchedulePointExplanations(unittest.TestCase):
    def test_history_and_new_measurements_at_the_same_coordinate_remain_separate(self):
        precision = ResolvedObservationUncertainty([.02, .03, .04], response_kind='mean',
                                                   replicate_counts=[3, 8, 4], source='supplied_sem')
        history = TimeCourse([0., 2., 2.], [1., .8, .85], observation_uncertainty=precision)
        proposed = np.array([2., 7.123456789])
        required = np.array([7.123456789])
        before = pickle.dumps((history, proposed, required))
        with patch('numpy.random.default_rng', side_effect=AssertionError('No new simulation')):
            data = build_schedule_points(history, proposed, 7, kind='manual', required_times=required)
        self.assertEqual(pickle.dumps((history, proposed, required)), before)
        self.assertEqual([(point['time'], point['completed_rows'], point['completed_units'])
                          for point in data['completed_points']], [(0., 1, 3), (2., 2, 12)])
        self.assertTrue(all(point['completed'] and point['new_replicates'] == 0
                            for point in data['completed_points']))
        repeat, mandatory = data['points']
        self.assertEqual([point['time'] for point in data['points']], proposed.tolist())
        self.assertFalse(repeat['completed'])
        self.assertEqual((repeat['completed_rows'], repeat['new_replicates']), (0, 7))
        self.assertTrue(repeat['repeated_existing'])
        self.assertIn('repeated_existing', repeat['roles'])
        self.assertTrue(any('distinct' in text and 'not' in text for text in repeat['explanations']))
        self.assertTrue(mandatory['user_fixed'])
        self.assertEqual(mandatory['origin'], 'user_fixed')
        json.dumps(data, allow_nan=False)

    def test_historical_units_are_only_reported_when_known(self):
        for response_kind, expected in ((None, None), ('mean', None), ('individual', 2)):
            with self.subTest(response_kind=response_kind):
                precision = None if response_kind is None else ResolvedObservationUncertainty(
                    [.02, .03], response_kind=response_kind,
                    source='supplied_sem' if response_kind == 'mean' else 'supplied_sd')
                history = TimeCourse([4., 4.], [.8, .9], observation_uncertainty=precision)
                data = build_schedule_points(history, [], None)
                point, = data['completed_points']
                self.assertEqual((point['completed_rows'], point['completed_units']), (2, expected))
                self.assertEqual(data['points'], [])

    def test_overlapping_point_roles_keep_selected_anchors_and_window_contributions(self):
        assessed = evaluation(requirement('Window A', 'window', [2., 4.]),
                              requirement('Window B', 'window', [4.]),
                              requirement('Selected deadline', 'latest_before', [4.], 'not_past_deadline'),
                              requirement('Eligible deadline', 'latest_before', [2., 4.], 'not_past_deadline'))
        anchors = [dict(label='Selected deadline', selected_time=4., status='selected'),
                   dict(label='Not selected', selected_time=4., status='unavailable'),
                   dict(label='No finite anchor', selected_time=np.nan, status='selected')]
        before = deepcopy(anchors)
        points = build_schedule_points(None, [0., 2., 4., 6.], 3, kind='generated',
            required_times=[4.], anchors=anchors, evaluation=assessed,
            baseline_time=0., timing_baseline_times=[0.])['points']
        self.assertTrue(points[0]['baseline'])
        self.assertTrue(points[0]['timing_baseline'])
        constrained = points[2]
        self.assertTrue(constrained['user_fixed'])
        self.assertEqual(constrained['latest_before'], ['Selected deadline'])
        self.assertEqual(constrained['contributes_to'], ['Window A', 'Window B'])
        self.assertEqual(constrained['deadline_eligibility'], ['Selected deadline', 'Eligible deadline'])
        self.assertIn('latest_before', constrained['roles'])
        self.assertTrue(any('eligibility alone' in text for text in constrained['explanations']))
        self.assertTrue(any('individually mandated' in text for text in constrained['explanations']))
        self.assertEqual(points[3]['origin'], 'generated')
        self.assertTrue(any('heuristic' in text for text in points[3]['explanations']))
        self.assertEqual(anchors[:2], before[:2])
        self.assertTrue(np.isnan(anchors[2]['selected_time']))
        json.dumps(points, allow_nan=False)

    def test_manual_eligibility_does_not_become_a_latest_before_selection(self):
        assessed = evaluation(requirement('Deadline', 'latest_before', [4.], 'not_past_deadline'))
        data = build_schedule_points(None, [4.], 2, kind='manual', evaluation=assessed)
        point, = data['points']
        self.assertEqual(point['origin'], 'manual')
        self.assertEqual(point['latest_before'], [])
        self.assertEqual(point['deadline_eligibility'], ['Deadline'])
        self.assertFalse(point['user_fixed'])
        self.assertFalse(any('heuristic' in text for text in point['explanations']))

    def test_missing_evidence_never_invents_bounds_sampled_baselines_or_origins(self):
        assessed = evaluation(requirement('Unresolved', 'window', [], 'beyond_horizon'))
        data = build_schedule_points(None, [2., np.nan, 0., np.inf, 2.], None,
            kind='unknown', evaluation=assessed, baseline_time=1.5, timing_baseline_times=[8.])
        self.assertEqual([point['time'] for point in data['points']], [2., 0., 2.])
        for point in data['points']:
            self.assertEqual(point['origin'], 'unavailable')
            self.assertIsNone(point['new_replicates'])
            self.assertFalse(point['baseline'])
            self.assertFalse(point['timing_baseline'])
            self.assertFalse(point['user_fixed'])
            self.assertEqual(point['contributes_to'], [])
            self.assertEqual(point['latest_before'], [])
            self.assertEqual(point['deadline_eligibility'], [])
        json.dumps(data, allow_nan=False)

    def test_retained_points_are_not_reclassified_as_mandatory_new_or_selected_anchors(self):
        history = TimeCourse([2., 2.], [.8, .9])
        data = build_schedule_points(history, [], 5, required_times=[2.],
            anchors=[dict(label='Anchor', selected_time=2., status='selected')],
            evaluation=evaluation(requirement('All-time window', 'window', [2.])))
        point, = data['completed_points']
        self.assertEqual(point['origin'], 'completed')
        self.assertFalse(point['user_fixed'])
        self.assertEqual(point['latest_before'], [])
        self.assertEqual(point['contributes_to'], ['All-time window'])

    def test_empty_and_zero_time_schedules_do_not_add_coordinates(self):
        self.assertEqual(build_schedule_points(None, [], 1), dict(completed_points=[], points=[]))
        data = build_schedule_points(None, [0.], 1, kind='unavailable', baseline_time=0.)
        point, = data['points']
        self.assertEqual(point['time'], 0.)
        self.assertTrue(point['baseline'])
        self.assertEqual(point['origin'], 'unavailable')
        json.dumps(data, allow_nan=False)


if __name__ == '__main__':
    unittest.main()
