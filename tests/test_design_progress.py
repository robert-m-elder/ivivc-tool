"""Request-owned progress lifecycle and real Combined simulation counters."""

from threading import Event
import unittest
import warnings
from unittest.mock import patch

import numpy as np

from ivivc_core import AnalysisError
from study_design_core import CombinedEnvironment, CombinedStudyRequest
from study_design_core.combined_simulation import compare_combined_designs
from study_design_core.curve_recovery import assess_curve_recovery
from utilities.design_combined import run_combined_comparison
from utilities.design_progress import CalculationCancelled, CalculationProgress
from test_combined_design_simulation import OPTIONS, design, measured, reference
from test_design_combined import course, form
from test_design_combined_generation import partly_feasible_form


class ProgressTransportTests(unittest.TestCase):
    def test_streams_before_completion_and_coalesces_snapshots(self):
        reported, finish = Event(), Event()

        def calculate(report):
            for completed in range(1000):
                report(dict(stage='simulating', completed=completed, total=1000))
            reported.set()
            self.assertTrue(finish.wait(5))
            return 'final result'

        channel = CalculationProgress(calculate, interval=0)
        events = channel.events()
        try:
            self.assertEqual(next(events)[1]['stage'], 'preparing')
            self.assertTrue(reported.wait(5))
            self.assertEqual(next(events), ('progress', dict(stage='simulating', completed=999, total=1000)))
            finish.set()
            self.assertEqual(list(events), [('result', 'final result')])
        finally:
            finish.set()
            events.close()
            channel.thread.join(5)
        self.assertFalse(channel.thread.is_alive())
        self.assertIsNone(channel.result)
        self.assertIsNone(channel.latest)

    def test_disconnect_stops_at_next_callback_and_releases_result(self):
        started, resume, stopped = Event(), Event(), Event()

        def calculate(report):
            started.set()
            try:
                self.assertTrue(resume.wait(5))
                report(dict(stage='preparing', completed=0, total=None))
                self.fail('Disconnected calculation continued.')
            finally:
                stopped.set()

        channel = CalculationProgress(calculate)
        events = channel.events()
        next(events)
        self.assertTrue(started.wait(5))
        events.close()
        resume.set()
        self.assertTrue(stopped.wait(5))
        channel.thread.join(5)
        self.assertTrue(channel.cancelled)
        self.assertIsNone(channel.result)
        self.assertIsNone(channel.error)

    def test_worker_failure_is_delivered_without_leaking_an_exception_thread(self):
        def calculate(report):
            raise ValueError('calculation failure')
        channel = CalculationProgress(calculate)
        events = list(channel.events())
        self.assertEqual(events[-1][0], 'error')
        self.assertIsInstance(events[-1][1], ValueError)
        self.assertIsNone(channel.error)

    def test_heartbeat_and_separate_requests(self):
        finish = Event()
        first = CalculationProgress(lambda report: finish.wait(5), heartbeat=.01)
        events = first.events()
        try:
            self.assertEqual(next(events)[0], 'progress')
            self.assertEqual(next(events), ('heartbeat', None))
            second = CalculationProgress(lambda report: 'other request')
            self.assertEqual(list(second.events())[-1], ('result', 'other request'))
            self.assertFalse(first.done)
        finally:
            finish.set()
            events.close()
            first.thread.join(5)


class CombinedProgressTests(unittest.TestCase):
    def setUp(self):
        context = warnings.catch_warnings()
        context.__enter__()
        warnings.filterwarnings('ignore', message='Mean of empty slice', category=RuntimeWarning)
        self.addCleanup(context.__exit__, None, None, None)

    def request(self, *, ivivc=True, recovery=True):
        return CombinedStudyRequest(
            {'first': design(vitro=True), 'second': design(vitro=True, n=4)},
            in_vitro=CombinedEnvironment(reference=reference(.2),
                recovery_model_name='exponential_normalized' if recovery else None),
            in_vivo=CombinedEnvironment(reference=reference(.1),
                recovery_model_name='exponential_normalized' if recovery else None),
            ivivc_options=OPTIONS if ivivc else None)

    def test_all_assessments_count_each_study_once_and_preserve_seeded_results(self):
        events = []
        baseline = compare_combined_designs(self.request(), n_simulations=2, random_state=63)
        observed = compare_combined_designs(self.request(), n_simulations=2, random_state=63,
                                             progress_callback=events.append)
        np.testing.assert_equal(baseline.summaries, observed.summaries)
        for name in baseline.results:
            for side in ('in_vitro', 'in_vivo'):
                before, after = baseline.results[name], observed.results[name]
                for left, right in zip(before.observations[side], after.observations[side]):
                    np.testing.assert_array_equal(left.value, right.value)
                np.testing.assert_array_equal(before.recovery[side].fitted_curves,
                                              after.recovery[side].fitted_curves)
        self.assertEqual(events[-1], dict(stage='summarizing', completed=4, total=4))
        self.assertEqual(sorted(set(row['completed'] for row in events)), [0, 1, 2, 3, 4])
        self.assertEqual([row['completed'] for row in events], sorted(row['completed'] for row in events))
        for row in events:
            if row.get('assessment') in ('in_vitro', 'in_vivo'):
                self.assertEqual(row['completed'], (row['candidate_index'] - 1) * 2)

    def test_recovery_only_and_ivivc_only_finish_their_own_study_counts(self):
        for ivivc, recovery, last in ((False, True, 'in_vivo'), (True, False, 'ivivc')):
            with self.subTest(last=last):
                events = []
                compare_combined_designs(self.request(ivivc=ivivc, recovery=recovery),
                    n_simulations=2, random_state=63, progress_callback=events.append)
                self.assertEqual(events[-1]['completed'], 4)
                self.assertEqual(events[-2]['assessment'], last)
                self.assertEqual(events[-2]['assessment_completed'], 2)

    def test_failed_ivivc_assessments_still_finish_and_can_be_cancelled_between_studies(self):
        request = CombinedStudyRequest(
            {'sparse': design(vitro=True, times=[0., 2., 4.])},
            in_vitro=CombinedEnvironment(reference=reference(.2), recovery_model_name='linear'),
            in_vivo=CombinedEnvironment(reference=reference(.1), recovery_model_name='linear'),
            ivivc_options=dict(OPTIONS, model_name='double_exponential'))
        events = []
        result = compare_combined_designs(request, n_simulations=2, random_state=4,
                                           progress_callback=events.append)
        self.assertFalse(result.results['sparse'].ivivc.fit_success.any())
        self.assertEqual(events[-1]['completed'], 2)

        def stop_after_first(event):
            if event.get('assessment') == 'ivivc' and event['assessment_completed'] == 1:
                raise CalculationCancelled()
        with self.assertRaises(CalculationCancelled):
            compare_combined_designs(request, n_simulations=2, random_state=4,
                                     progress_callback=stop_after_first)

    def test_failed_fits_and_unavailable_inputs_are_processed(self):
        events = []
        with patch('study_design_core.curve_recovery.fit_model_once', side_effect=ValueError('failed fit')):
            result = assess_curve_recovery([None, measured(), measured()],
                model_name='exponential_normalized', evaluation_times=[0., 4., 8.],
                input_errors=[{'generation': AnalysisError('missing study', 'ValueError')}, {}, {}],
                progress_callback=lambda done, total: events.append((done, total)))
        self.assertEqual(events, [(1, 3), (2, 3), (3, 3)])
        self.assertFalse(result.curve_available.any())

    def test_observer_cancellation_is_not_swallowed_as_a_fit_error(self):
        def stop(*args):
            raise CalculationCancelled()
        with self.assertRaises(CalculationCancelled):
            assess_curve_recovery([None, measured()], model_name='exponential_normalized',
                                  evaluation_times=[0., 8.], progress_callback=stop)
        with self.assertRaises(CalculationCancelled):
            compare_combined_designs(self.request(), n_simulations=2, progress_callback=stop)
        with self.assertRaises(CalculationCancelled):
            run_combined_comparison(form(), in_vivo_source=course(), progress_callback=stop)

    def test_fixed_observations_are_assessed_with_a_real_counter(self):
        request = CombinedStudyRequest({'fixed': design(vivo=False)},
            in_vivo=CombinedEnvironment(existing=measured(), recovery_model_name='exponential_normalized'))
        events = []
        compare_combined_designs(request, n_simulations=2, progress_callback=events.append)
        self.assertEqual(events[-1]['completed'], 2)

    def test_invalid_observer_is_rejected_before_source_preparation_or_rng(self):
        with self.assertRaises(TypeError):
            compare_combined_designs(self.request(), progress_callback='invalid')
        with patch('utilities.design_combined._prepare_combined_candidates') as prepare:
            with self.assertRaises(TypeError):
                run_combined_comparison(form(), progress_callback='invalid')
            prepare.assert_not_called()

    def test_unavailable_schedules_reduce_total_and_report_skipped_studies(self):
        events = []
        result = run_combined_comparison(partly_feasible_form(), in_vitro_source=course(rate=.2),
                                         in_vivo_source=course(), progress_callback=events.append)
        total = len(result.designs) * 2
        requested = result.settings['requested_candidate_count'] * 2
        self.assertLess(total, requested)
        self.assertEqual(events[0], dict(stage='preparing', completed=0, total=None))
        self.assertEqual(events[-1], dict(stage='summarizing', completed=total, total=total,
                                         requested_total=requested, skipped=requested-total))

    def test_all_schedules_unavailable_finish_with_zero_processed_and_explicit_skips(self):
        values = {key: value for key, value in partly_feasible_form().items()
                  if not key.startswith('combined_candidate_1_')}
        events = []
        result = run_combined_comparison(values, in_vitro_source=course(rate=.2),
                                         in_vivo_source=course(), progress_callback=events.append)
        self.assertFalse(result.designs)
        self.assertIsNone(result.comparison)
        self.assertEqual(events[-1], dict(stage='summarizing', completed=0, total=0,
                                         requested_total=2, skipped=2))


if __name__ == '__main__':
    unittest.main()
