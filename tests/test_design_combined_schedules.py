"""Combined schedule adaptation against the real information/timing algorithms."""
from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from ivivc_core import ResolvedObservationUncertainty, TimeCourse
from study_design_core import ObservationModel, ReferenceTrajectoryEnsemble
from utilities.design_calibration import PreparedCalibrationEnvironment
from utilities.design_combined_schedules import (
    generate_combined_schedules, parse_combined_sampling,
)
from utilities import design_combined_schedules as schedules
from utilities.design_combined_timeline import build_combined_timelines
from utilities.design_planning import PlanningInputError


SIDE = 'in_vivo'


def reference():
    times = np.linspace(0., 10., 41)
    curves = np.asarray([1. - .1 * times, 1. - .05 * times])
    return ReferenceTrajectoryEnsemble(times, curves, [True, True],
        draw_weights=[.25, .75], interpolation='linear')


def history(*, precision=True):
    # A repeated historical time and means with unequal SEM/counts must remain
    # separate rows, unaffected by the future replicate allocation.
    uncertainty = (ResolvedObservationUncertainty([.03, .02, .04], response_kind='mean',
        replicate_counts=[3, 8, 4], source='supplied_sem') if precision else None)
    return TimeCourse([0., 2., 2.], [1., .85, .88], observation_uncertainty=uncertainty)


def environment(old=None):
    # No measured-source fit: this is also the prepared contract for derived
    # IVIVC/scaled trajectories. The selected analysis model is fitted afresh.
    return PreparedCalibrationEnvironment(reference(), None, old,
        ObservationModel('constant_sd', .05), {}, [])


def candidate(name='Generated', *, count=3, replicates=2, times=None, index=0, side=SIDE):
    request = dict(kind='generated' if times is None else 'manual', replicates=replicates,
                   field=f'cal_candidate_{index}_{side}_')
    request.update(number_of_times=count) if times is None else request.update(times=np.asarray(times, dtype=float))
    return dict(name=name, index=index, sides={side: request})


def controls(**changes):
    result = dict(combined_in_vivo_first_time='0', combined_in_vivo_last_time='10',
                  combined_in_vivo_time_step='1', combined_in_vivo_baseline_time='0')
    result.update(changes)
    return result


def timing(index=0, **changes):
    row = dict(kind='window', label=f'Requirement {index + 1}', lower_mode='numeric',
               lower_time='0', upper_mode='numeric', upper_time='4',
               minimum_count='1', count_scope='new')
    row.update(changes)
    return {f'combined_in_vivo_timing_{index}_{key}': value for key, value in row.items()}


def run(candidates, form=None, *, old=None):
    settings = dict(active_sides=(SIDE,), modes={SIDE: 'prospective' if old is None else 'additions'},
                    generation_models={SIDE: 'linear'}, random_seed=19)
    form = controls() if form is None else form
    specs = parse_combined_sampling(form, settings, candidates, existing_in_vivo=old)
    return generate_combined_schedules(form, settings, candidates, {SIDE: environment(old)}, specs), specs


class CombinedScheduleNumerics(unittest.TestCase):
    def test_generated_count_includes_new_mandatory_baseline_and_preserves_request(self):
        requested = candidate(count=3)
        original = deepcopy(requested)
        (resolved, outcomes, warnings), _ = run([requested], controls(combined_in_vivo_fixed_times='0'))
        generated = outcomes[0]
        assert generated['status'] == 'available'
        assert generated['generation_model'] == 'linear'
        assert generated['feasibility_status'] == 'feasible'
        assert len(generated['times']) == generated['additional_times'] == generated['total_times'] == 3
        assert 0. in generated['times']
        assert generated['new_units'] == 6
        np.testing.assert_array_equal(generated['required_times'], [0.])
        assert resolved[0]['sides'][SIDE]['kind'] == 'manual'
        assert requested == original
        assert not warnings


    def test_additions_keep_rows_and_sem_while_fixed_new_time_consumes_a_slot(self):
        old = history()
        old_times, old_values = old.time.copy(), old.value.copy()
        old_sigma = old.observation_uncertainty.sigma.copy()
        old_counts = old.observation_uncertainty.replicate_counts.copy()
        candidates = [candidate('Few replicates', count=2, replicates=1),
                      candidate('More replicates', count=2, replicates=5, index=1)]
        (resolved, outcomes, _), specs = run(candidates, controls(
            combined_in_vivo_first_time_mode='latest_completed', combined_in_vivo_first_time='inactive invalid',
            combined_in_vivo_fixed_times='0,4', combined_in_vivo_excluded_times='0,2'), old=old)
        assert specs[SIDE]['first_time'] == 2.
        assert len(resolved) == 2
        for item in outcomes:
            assert item['status'] == 'available'
            assert item['additional_times'] == 2 and item['total_times'] == 4
            assert 4. in item['times'] and np.all(item['times'] > 2.)
            np.testing.assert_array_equal(item['existing_times'], [0., 2.])
            np.testing.assert_array_equal(item['required_times'], [4.])
            np.testing.assert_array_equal(item['fixed_times'], [0., 2., 4.])
        assert outcomes[1]['information_criterion'] < outcomes[0]['information_criterion']
        np.testing.assert_array_equal(old.time, old_times)
        np.testing.assert_array_equal(old.value, old_values)
        np.testing.assert_array_equal(old.observation_uncertainty.sigma, old_sigma)
        np.testing.assert_array_equal(old.observation_uncertainty.replicate_counts, old_counts)


    def test_joint_windows_and_distinct_latest_points_report_infeasible_candidate_without_replacement(self):
        form = controls(combined_in_vivo_fixed_times='0', **{
            **timing(0, kind='latest_before', lower_time='4', upper_time='6'),
            **timing(1, kind='latest_before', lower_time='6', upper_time='8'),
            **timing(2, upper_time='4'),
        })
        (resolved, outcomes, _), _ = run([candidate('Too few', count=3), candidate('Fits', count=4, index=1)], form)
        assert [row['name'] for row in resolved] == ['Fits']
        assert [row['status'] for row in outcomes] == ['infeasible', 'available']
        assert outcomes[0]['times'].size == 0
        feasible = outcomes[1]
        assert feasible['requirement_evaluation'].status == 'satisfied'
        assert {row['selected_time'] for row in feasible['anchors']} == {6., 8.}
        assert len(feasible['times']) == 4 and 0. in feasible['times']


    def test_weighted_raw_reference_quantile_is_not_the_information_surrogate_crossing(self):
        (resolved, outcomes, _), _ = run([candidate(count=2)], controls(
            combined_in_vivo_fixed_times='0', **timing(kind='latest_before', upper_mode='milestone',
                upper_fraction='.5', upper_quantile='.25', upper_time='inactive invalid')))
        outcome = outcomes[0]
        # Central linear trajectory crosses 0.5 at 8, while the 25th percentile of
        # the complete source-trajectory crossings is 5.
        assert outcome['timing_details']['requirements'][0]['upper'] == 5.
        assert outcome['anchors'][0]['selected_time'] == 5.
        np.testing.assert_array_equal(resolved[0]['sides'][SIDE]['times'], [0., 5.])


    def test_unreached_milestone_and_search_limit_have_no_substitute_schedule(self):
        (resolved, outcomes, _), _ = run([candidate()], controls(
            combined_in_vivo_fixed_times='0', **timing(upper_mode='milestone', upper_fraction='.9', upper_quantile='.75')))
        assert resolved == [] and outcomes[0]['status'] == 'unavailable'
        assert outcomes[0]['timing_details']['requirements'][0]['status'] == 'beyond_horizon'
        assert outcomes[0]['times'].size == 0
        with patch('utilities.design_combined_schedules.MAX_TIMING_SEARCH_STATES', 1):
            (resolved, outcomes, _), _ = run([candidate(count=4)], controls(
                combined_in_vivo_fixed_times='0', **timing()))
        assert resolved == [] and outcomes[0]['status'] == 'search_limit'
        assert outcomes[0]['times'].size == 0


    def test_manual_timing_inspection_preserves_times_and_does_not_certify_latestness(self):
        requested = candidate(times=[0., 3.])
        before = requested['sides'][SIDE]['times'].copy()
        (resolved, outcomes, _), _ = run([requested], controls(combined_in_vivo_constraints='on',
            **timing(kind='latest_before', upper_time='5')))
        assert outcomes[0]['requirement_evaluation'].status == 'not_past_deadline'
        assert outcomes[0]['anchors'] == []
        np.testing.assert_array_equal(resolved[0]['sides'][SIDE]['times'], before)
        np.testing.assert_array_equal(requested['sides'][SIDE]['times'], before)
        (resolved, outcomes, _), _ = run([candidate(times=[0., 2., 8.])], controls(
            combined_in_vivo_constraints='on', **timing(minimum_count='2')))
        assert len(resolved) == 1 and outcomes[0]['status'] == 'available'
        assert outcomes[0]['requirement_evaluation'].status == 'unsatisfied'


    def test_manual_gap_fill_repeats_obey_opportunities_while_retained_rows_stay_unchanged(self):
        requested = candidate(times=[2., 4.])
        old = history()
        saved = (old.time.copy(), old.value.copy(), old.observation_uncertainty.sigma.copy(),
                 old.observation_uncertainty.replicate_counts.copy())
        form = controls(combined_in_vivo_constraints='on', combined_in_vivo_first_time='1',
            combined_in_vivo_future_policy='gap_fill', combined_in_vivo_excluded_times='0',
            combined_in_vivo_fixed_times='4')
        (resolved, outcomes, _), _ = run([requested], form, old=old)
        np.testing.assert_array_equal(resolved[0]['sides'][SIDE]['times'], [2., 4.])
        np.testing.assert_array_equal(outcomes[0]['existing_times'], [0., 2.])
        assert outcomes[0]['additional_times'] == 1 and outcomes[0]['total_times'] == 3
        assert outcomes[0]['new_units'] == 4
        for changes in (
            {'combined_in_vivo_excluded_times': '0,2'},
            {'combined_in_vivo_first_time': '3'},
            {'combined_in_vivo_first_time': '0', 'combined_in_vivo_time_step': '3'},
        ):
            with self.subTest(changes=changes), self.assertRaises(PlanningInputError) as caught:
                run([requested], dict(form, **changes), old=old)
            assert caught.exception.field_id == 'combined_candidate_0_in_vivo_times'
        # With the checkbox off, the pre-existing manual contract still allows
        # repeated observations without imposing inactive opportunity controls.
        (resolved, outcomes, _), specs = run([requested], dict(form,
            combined_in_vivo_constraints='', combined_in_vivo_first_time='3',
            combined_in_vivo_excluded_times='0,2'), old=old)
        np.testing.assert_array_equal(resolved[0]['sides'][SIDE]['times'], [2., 4.])
        assert not specs
        np.testing.assert_array_equal(outcomes[0]['times'], [2., 4.])
        assert outcomes[0]['requirement_evaluation'] is None
        for actual, before in zip((old.time, old.value, old.observation_uncertainty.sigma,
                                   old.observation_uncertainty.replicate_counts), saved):
            np.testing.assert_array_equal(actual, before)
        np.testing.assert_array_equal(requested['sides'][SIDE]['times'], [2., 4.])
        with self.assertRaises(PlanningInputError) as caught:
            run([requested], controls(combined_in_vivo_constraints='on',
                combined_in_vivo_future_policy='gap_fill', **timing()), old=history())
        assert caught.exception.field_id == 'combined_in_vivo_future_policy'


    def test_missing_history_precision_is_explicit_for_generation_only(self):
        def no_information_fit(*args, **kwargs):
            self.fail('Missing historical precision must be resolved before information fitting.')
        with patch('utilities.design_combined_schedules.fit_reference_model_ensemble', no_information_fit):
            with self.assertRaises(PlanningInputError) as caught:
                run([candidate(count=2)], old=history(precision=False))
            assert caught.exception.field_id == 'combined_in_vivo_historical_error'
            # Inspection of a manual completed-inclusive window does not invent SD/SEM
            # and remains independent of whether curve recovery can use those rows.
            (resolved, outcomes, _), _ = run([candidate(times=[4., 6.])], controls(
                combined_in_vivo_constraints='on', **timing(upper_time='2', count_scope='all')),
                old=history(precision=False))
        assert len(resolved) == 1
        evaluation = outcomes[0]['requirement_evaluation']
        assert evaluation.status == 'satisfied'
        assert evaluation.requirements[0].qualifying_times == (2.,)


    def test_failing_selected_information_model_does_not_block_manual_or_try_another_model(self):
        called = []
        def fail_model(reference, *, model_name, **kwargs):
            called.append(model_name)
            raise ValueError('Synthetic numerical fit failure for the chosen model.')
        with patch('utilities.design_combined_schedules.fit_reference_model_ensemble', fail_model):
            (resolved, outcomes, _), _ = run([
                candidate('Generated 1'), candidate('Generated 2', index=1),
                candidate('Manual', times=[0., 4., 8.], index=2),
            ], controls(combined_in_vivo_constraints='on'))
        assert [row['name'] for row in resolved] == ['Manual']
        assert [row['status'] for row in outcomes] == ['failed', 'failed', 'available']
        assert called == ['linear']


    def test_opportunity_controls_preserve_full_support_and_reject_only_active_bad_inputs(self):
        (resolved, outcomes, _), specs = run([candidate(count=2)], controls(
            combined_in_vivo_first_time='2', combined_in_vivo_last_time='8', combined_in_vivo_time_step='2',
            combined_in_vivo_excluded_times='2,8', combined_in_vivo_fixed_times='3'))
        np.testing.assert_array_equal(specs[SIDE]['grid'], [2., 4., 6., 8.])
        np.testing.assert_array_equal(specs[SIDE]['required_reference_times'], [0., 2., 3., 8.])
        assert 3. in outcomes[0]['times'] and set(outcomes[0]['times']).issubset({3., 4., 6.})
        assert len(resolved) == 1
        settings = dict(active_sides=(SIDE,), modes={SIDE: 'prospective'})
        assert parse_combined_sampling({'combined_in_vivo_time_step': 'inactive invalid'}, settings,
                                      [candidate(times=[0., 4.])]) == {}
        with self.assertRaises(PlanningInputError) as caught:
            parse_combined_sampling(controls(**timing(upper_quantile='1', upper_mode='milestone')),
                                    settings, [candidate()])
        assert caught.exception.field_id == 'combined_in_vivo_timing_0_upper_quantile'


    def test_one_unavailable_environment_excludes_the_whole_explicit_candidate_combination(self):
        settings = dict(active_sides=('in_vitro', 'in_vivo'),
            modes={'in_vitro': 'prospective', 'in_vivo': 'prospective'},
            generation_models={'in_vitro': 'linear', 'in_vivo': 'linear'}, random_seed=19)
        row = candidate('Explicit pair', count=2)
        row['sides']['in_vitro'] = candidate(count=3, side='in_vitro')['sides']['in_vitro']
        form = controls(combined_in_vitro_first_time='0', combined_in_vitro_last_time='2',
                        combined_in_vitro_time_step='2')
        specs = parse_combined_sampling(form, settings, [row])
        resolved, outcomes, _ = generate_combined_schedules(form, settings, [row],
            {'in_vitro': environment(), 'in_vivo': environment()}, specs)
        assert resolved == []
        assert {item['side']: item['status'] for item in outcomes} == {
            'in_vivo': 'available', 'in_vitro': 'infeasible'}
        assert row['sides']['in_vivo']['kind'] == row['sides']['in_vitro']['kind'] == 'generated'

    def test_failed_generated_side_preserves_unconstrained_manual_companion_coordinates(self):
        settings = dict(active_sides=('in_vitro', 'in_vivo'),
            modes={'in_vitro': 'prospective', 'in_vivo': 'prospective'},
            generation_models={'in_vivo': 'linear'}, random_seed=19)
        row = candidate('Excluded pair', count=20)
        row['sides']['in_vitro'] = candidate(times=[.125, 2.75], replicates=7,
                                             side='in_vitro')['sides']['in_vitro']
        form = controls()
        specs = parse_combined_sampling(form, settings, [row])
        self.assertNotIn('in_vitro', specs)
        resolved, outcomes, _ = generate_combined_schedules(form, settings, [row],
            {'in_vitro': environment(), 'in_vivo': environment()}, specs)
        self.assertEqual(resolved, [])
        by_side = {item['side']: item for item in outcomes}
        self.assertEqual(by_side['in_vivo']['status'], 'infeasible')
        self.assertEqual(by_side['in_vivo']['times'].size, 0)
        manual = by_side['in_vitro']
        self.assertEqual(manual['status'], 'available')
        np.testing.assert_array_equal(manual['times'], [.125, 2.75])
        self.assertEqual((manual['replicates'], manual['new_units']), (7, 14))
        result = SimpleNamespace(settings=settings, designs={}, comparison=None,
                                 analyzed_existing={}, generation_outcomes=outcomes)
        timelines = {item['side']: item['inspection']['schedule_data']['schedules'][0]
                     for item in build_combined_timelines(result, {'Excluded pair': 'c17'})}
        self.assertFalse(timelines['in_vivo']['available'])
        self.assertEqual(timelines['in_vivo']['points'], [])
        self.assertTrue(timelines['in_vitro']['available'])
        self.assertFalse(timelines['in_vitro']['simulated'])
        self.assertEqual([point['time'] for point in timelines['in_vitro']['points']], [.125, 2.75])
        manual['times'][0] = 99.
        np.testing.assert_array_equal(row['sides']['in_vitro']['times'], [.125, 2.75])

    def test_generated_search_reuses_side_allocations_across_combinations_without_mixing_replicates(self):
        settings = dict(active_sides=('in_vitro', 'in_vivo'),
            modes={'in_vitro': 'prospective', 'in_vivo': 'prospective'},
            generation_models={'in_vitro': 'linear', 'in_vivo': 'linear'}, random_seed=19)
        rows = []
        for vitro, vivo in ((2, 3), (2, 5), (4, 3), (4, 5)):
            row = candidate(f'Allocation {vitro}/{vivo}', replicates=vivo, index=len(rows))
            row['sides']['in_vitro'] = candidate(replicates=vitro, side='in_vitro')['sides']['in_vitro']
            rows.append(row)
        form = controls(combined_in_vitro_first_time='0', combined_in_vitro_last_time='10',
                        combined_in_vitro_time_step='1')
        specs = parse_combined_sampling(form, settings, rows)
        with patch('utilities.design_combined_schedules.optimize_local_i_optimal_designs',
                   wraps=schedules.optimize_local_i_optimal_designs) as optimize:
            resolved, outcomes, _ = generate_combined_schedules(form, settings, rows,
                {'in_vitro': environment(), 'in_vivo': environment()}, specs)
        self.assertEqual(optimize.call_count, 4)
        self.assertEqual(len(resolved), 4)
        self.assertEqual(len(outcomes), 8)
        by_name = {(outcome['candidate'], outcome['side']): outcome for outcome in outcomes}
        first = by_name[('Allocation 2/3', 'in_vivo')]
        reused = by_name[('Allocation 4/3', 'in_vivo')]
        changed = by_name[('Allocation 2/5', 'in_vivo')]
        np.testing.assert_array_equal(first['times'], reused['times'])
        self.assertEqual(first['information_criterion'], reused['information_criterion'])
        self.assertLess(changed['information_criterion'], first['information_criterion'])
        self.assertEqual(changed['new_units'], 3 * 5)
        first['times'][0] = 99.
        self.assertNotEqual(reused['times'][0], 99.)

    def test_timing_cache_keeps_counts_and_diagnostic_containers_independent(self):
        rows = [candidate('First'), candidate('Same allocation', index=1),
                candidate('More replicates', replicates=5, index=2),
                candidate('More times', count=4, index=3)]
        with patch('utilities.design_combined_schedules.optimize_timing_constrained_designs',
                   wraps=schedules.optimize_timing_constrained_designs) as optimize:
            (resolved, outcomes, _), _ = run(rows, controls(combined_in_vivo_fixed_times='0',
                **timing(kind='latest_before', upper_time='5')))
        self.assertEqual(optimize.call_count, 3)
        self.assertEqual([row['name'] for row in resolved], [row['name'] for row in rows])
        self.assertEqual([row['additional_times'] for row in outcomes], [3, 3, 3, 4])
        self.assertTrue(all(row['status'] == 'available' for row in outcomes))
        self.assertTrue(all(row['requirement_evaluation'].status == 'satisfied' for row in outcomes))
        np.testing.assert_array_equal(outcomes[0]['times'], outcomes[1]['times'])
        outcomes[0]['timing_details']['requirements'][0]['message'] = 'Changed by caller'
        outcomes[0]['anchors'][0]['selected_time'] = 99.
        self.assertNotEqual(outcomes[1]['timing_details']['requirements'][0]['message'], 'Changed by caller')
        self.assertNotEqual(outcomes[1]['anchors'][0]['selected_time'], 99.)
        np.testing.assert_array_equal(outcomes[1]['times'], resolved[1]['sides'][SIDE]['times'])

    def test_cached_search_failure_remains_a_separate_unavailable_candidate_outcome(self):
        rows = [candidate('First'), candidate('Same allocation', index=1),
                candidate('Different replicate count', replicates=5, index=2)]
        with patch('utilities.design_combined_schedules.optimize_local_i_optimal_designs',
                   side_effect=ValueError('Numerical search failed.')) as optimize:
            (resolved, outcomes, _), _ = run(rows, controls(combined_in_vivo_include_zero='off'))
        self.assertEqual(optimize.call_count, 2)
        self.assertEqual(resolved, [])
        self.assertEqual([row['candidate'] for row in outcomes], [row['name'] for row in rows])
        self.assertTrue(all(row['status'] == 'failed' and row['times'].size == 0 for row in outcomes))
