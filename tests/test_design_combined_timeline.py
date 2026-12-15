"""Sampling coordinates and known historical counts remain separate by role."""
import json
import pickle
from types import SimpleNamespace
import unittest

import numpy as np

from ivivc_core import ResolvedObservationUncertainty, TimeCourse
from study_design_core import CalibrationDesign, ObservationModel
from utilities.design_combined_timeline import build_combined_timelines


class CombinedTimelineData(unittest.TestCase):
    def test_exact_explanations_keep_certified_anchors_distinct_from_manual_eligibility(self):
        history = TimeCourse([0., 2., 2.], [1., .85, .88], observation_uncertainty=
            ResolvedObservationUncertainty([.03, .02, .04], response_kind='mean', source='supplied_sem'))
        requirement = dict(index=0, label='Coverage', kind='window', lower=0., upper=4.,
            effective_lower=0., count_scope='all', minimum_count=2,
            status='resolved', message='', lower_description='0', upper_description='4')
        deadline = dict(requirement, index=1, label='Deadline', kind='latest_before',
                        minimum_count=1)
        coverage = SimpleNamespace(label='Coverage', kind='window', status='satisfied',
            message='', achieved_count=2, minimum_count=2, qualifying_times=(2., 4.), deadline_slack=None)
        eligible = SimpleNamespace(label='Deadline', kind='latest_before', status='not_past_deadline',
            message='', achieved_count=1, minimum_count=1, qualifying_times=(4.,), deadline_slack=0.)
        assessment = SimpleNamespace(status='satisfied', message='', requirements=(coverage, eligible))
        details = dict(requirements=[requirement, deadline], resolved=SimpleNamespace(
            context=SimpleNamespace(baseline_times=(0.,))))
        anchor = dict(label='Deadline', selected_time=4., deadline=4., deadline_slack=0., status='selected')
        result = SimpleNamespace(
            settings=dict(active_sides=('in_vivo',), modes={'in_vivo': 'additions'},
                          sampling={'in_vivo': dict(manual_constraints_enabled=True, baseline_time=0.)}),
            analyzed_existing={'in_vivo': history}, designs={}, comparison=None,
            generation_outcomes=[
                dict(candidate='Generated', side='in_vivo', kind='generated', status='available',
                     times=np.array([4., 7.123456789]), replicates=3, required_times=np.array([4.]),
                     anchors=[anchor], timing_details=details, requirement_evaluation=assessment),
                dict(candidate='Manual', side='in_vivo', kind='manual', status='available',
                     times=np.array([4., 7.123456789]), replicates=5, required_times=np.array([4.]),
                     anchors=[], timing_details=details, requirement_evaluation=assessment)])
        before = pickle.dumps(result)
        timeline, = build_combined_timelines(result, {'Generated': 'stable-g', 'Manual': 'stable-m'})
        data = timeline['inspection']['schedule_data']
        self.assertEqual(data['requirements'], [])
        generated, manual = data['schedules']
        self.assertEqual([row['id'] for row in data['schedules']], ['stable-g', 'stable-m'])
        self.assertFalse(generated['simulated'])
        self.assertTrue(generated['available'])
        self.assertEqual([point['time'] for point in generated['points']], [4., 7.123456789])
        chosen = generated['points'][0]
        self.assertTrue(chosen['user_fixed'])
        self.assertEqual(chosen['latest_before'], ['Deadline'])
        self.assertEqual(chosen['contributes_to'], ['Coverage'])
        self.assertTrue(chosen['explanations'])
        self.assertEqual(manual['points'][0]['latest_before'], [])
        self.assertEqual(manual['points'][0]['deadline_eligibility'], ['Deadline'])
        self.assertTrue(generated['timing_requirements'][1]['latest_selected'])
        self.assertFalse(manual['timing_requirements'][1]['latest_selected'])
        self.assertEqual(generated['completed_points'][1]['contributes_to'], ['Coverage'])
        self.assertEqual(generated['completed_points'][1]['completed_rows'], 2)
        self.assertIsNone(generated['completed_points'][1]['completed_units'])
        self.assertTrue(generated['completed_points'][0]['timing_baseline'])
        self.assertFalse(data['completed_points'][0]['timing_baseline'])
        self.assertEqual(pickle.dumps(result), before)
        json.dumps(timeline, allow_nan=False)

    def test_inactive_manual_controls_and_unavailable_sides_do_not_create_sampling_roles(self):
        history = TimeCourse([0., 2.], [1., .8])
        requirement = dict(index=0, label='Coverage', kind='window', lower=2., upper=8.,
            effective_lower=2., count_scope='new', minimum_count=2,
            status='resolved', message='', lower_description='2', upper_description='8')
        result = SimpleNamespace(
            settings=dict(active_sides=('in_vivo',), modes={'in_vivo': 'additions'},
                          sampling={'in_vivo': dict(manual_constraints_enabled=False, baseline_time=2.,
                              fixed_times=np.array([2., 8.]), requirements=['inactive requirement'])}),
            analyzed_existing={'in_vivo': history}, designs={}, comparison=None,
            generation_outcomes=[
                dict(candidate='Manual', side='in_vivo', kind='manual', status='available',
                     times=np.array([2., 6.]), replicates=4, required_times=[], anchors=[],
                     timing_details=dict(requirements=[requirement])),
                dict(candidate='Unavailable', side='in_vivo', kind='generated', status='infeasible',
                     times=np.array([]), requested_additional_times=5, replicates=8,
                     message='Insufficient opportunities', required_times=[], anchors=[],
                     timing_details=dict(requirements=[requirement]))])
        before = pickle.dumps(result)
        timeline, = build_combined_timelines(result, {'Manual': 'm', 'Unavailable': 'u'})
        manual, unavailable = timeline['inspection']['schedule_data']['schedules']
        self.assertIsNone(manual['baseline_time'])
        self.assertEqual(manual['timing_requirements'], [])
        self.assertTrue(all(not point['user_fixed'] and not point['baseline'] and not point['latest_before']
                            and not point['contributes_to'] for point in manual['points']))
        self.assertEqual([point['time'] for point in manual['points']], [2., 6.])
        self.assertEqual([point['time'] for point in manual['completed_points']], [0., 2.])
        self.assertFalse(unavailable['available'])
        self.assertEqual(unavailable['points'], [])
        self.assertEqual(unavailable['status'], 'infeasible')
        self.assertEqual(len(unavailable['completed_points']), 2)
        rule, = unavailable['timing_requirements']
        self.assertEqual((rule['lower'], rule['upper']), (2., 8.))
        self.assertEqual(rule['resolution_status'], 'resolved')
        self.assertEqual(rule['status'], 'not_evaluated')
        self.assertIsNone(rule['achieved_count'])
        self.assertEqual(rule['qualifying_times'], [])
        self.assertIsNone(rule['selected_time'])
        self.assertFalse(rule['latest_selected'])
        self.assertEqual(pickle.dumps(result), before)
        json.dumps(timeline, allow_nan=False)

    def test_unavailable_rules_keep_unresolved_bounds_without_creating_times_or_counts(self):
        window = dict(index=0, label='Unknown lower', kind='window', lower=None, upper=8.,
            effective_lower=None, count_scope='new', minimum_count=1,
            status='unavailable', message='Milestone not reached',
            lower_description='Milestone', upper_description='8')
        deadline = dict(window, index=1, label='Known deadline', kind='latest_before',
                        lower=0., upper=7.123456789, effective_lower=0., status='resolved', message='')
        result = SimpleNamespace(
            settings=dict(active_sides=('in_vivo',), modes={'in_vivo': 'prospective'},
                          sampling={'in_vivo': dict(baseline_time=0.)}),
            analyzed_existing={'in_vivo': None}, designs={}, comparison=None,
            generation_outcomes=[dict(candidate='Unavailable', side='in_vivo', kind='generated',
                status='infeasible', times=np.array([]), replicates=3, required_times=[], anchors=[],
                timing_details=dict(requirements=[window, deadline]))])
        before = pickle.dumps(result)
        timeline, = build_combined_timelines(result, {'Unavailable': 'u'})
        data = timeline['inspection']['schedule_data']
        row, = data['schedules']
        unknown, known = row['timing_requirements']
        self.assertIsNone(unknown['lower'])
        self.assertIsNone(unknown['effective_lower'])
        self.assertEqual(known['deadline'], 7.123456789)
        self.assertEqual([rule['minimum_count'] for rule in row['timing_requirements']], [1, 1])
        self.assertTrue(all(rule['achieved_count'] is None and not rule['latest_selected']
                            and rule['selected_time'] is None for rule in row['timing_requirements']))
        self.assertFalse(row['available'])
        self.assertEqual(row['points'], [])
        self.assertEqual(data['completed_points'], [])
        self.assertEqual(data['requirements'], [])
        self.assertEqual(pickle.dumps(result), before)
        json.dumps(timeline, allow_nan=False)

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
        self.assertTrue(all(point['origin'] == 'unavailable'
                            for point in vitro['schedules'][0]['points']))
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
