"""Combined budgets remain separate from calibration and apply before fitting."""

from copy import deepcopy
import unittest

import numpy as np

from ivivc_core import TimeCourse
from utilities.design_calibration import _candidate_budget, _validate_prediction_and_workload
from utilities.design_combined_workload import combined_workload_limits, validate_combined_workload
from utilities.design_planning import PlanningInputError


def settings(**changes):
    values = dict(generation_only=False, assess_ivivc=False, n_simulations=100)
    values.update(changes)
    return values


def ivivc_settings(**changes):
    values = settings(assess_ivivc=True, interval_draws=100, method='value_ratio',
                      approach_id='approach2', assess_target=False,
                      evaluation_times=np.arange(100))
    values.update(changes)
    return values


class CombinedWorkloadLimits(unittest.TestCase):
    def test_limits_exposed_to_the_browser_match_the_combined_budgets(self):
        self.assertEqual(combined_workload_limits(), dict(candidates=100,
            recovery_candidate_simulations=20000, ivivc_candidate_simulations=20000,
            ivivc_propagation_draws=10000000, ivivc_point_draws=100000000))

    def test_large_recovery_and_ivivc_sweeps_are_allowed_without_changing_the_inputs(self):
        for choices in (settings(), ivivc_settings()):
            with self.subTest(ivivc=choices['assess_ivivc']):
                before = deepcopy(choices)
                workload = validate_combined_workload(choices, range(81))
                self.assertEqual(workload['candidate_simulations'], 8100)
                self.assertEqual(workload['ivivc_propagation_draws'], 810000 if choices['assess_ivivc'] else 0)
                self.assertEqual(workload['ivivc_point_draws'], 81000000 if choices['assess_ivivc'] else 0)
                np.testing.assert_equal(choices, before)
        self.assertEqual(validate_combined_workload(settings(n_simulations=200), range(100))['candidate_simulations'], 20000)

    def test_ivivc_study_draw_and_point_limits_are_inclusive_and_checked_independently(self):
        choices = ivivc_settings(n_simulations=200, interval_draws=500, evaluation_times=np.arange(10))
        workload = validate_combined_workload(choices, range(100))
        self.assertEqual(workload['candidate_simulations'], 20000)
        self.assertEqual(workload['ivivc_propagation_draws'], 10000000)
        self.assertEqual(workload['ivivc_point_draws'], 100000000)
        for change, field in ((dict(n_simulations=201), 'n_simulations'),
                              (dict(interval_draws=501), 'cal_interval_draws'),
                              (dict(evaluation_times=np.arange(11)), 'cal_interval_draws')):
            with self.subTest(change=change), self.assertRaises(PlanningInputError) as caught:
                validate_combined_workload(dict(choices, **change), range(100))
            self.assertEqual(caught.exception.field_id, field)
        target = TimeCourse(np.array([0.]), np.array([1.]))
        with self.assertRaises(PlanningInputError) as caught:
            validate_combined_workload(dict(choices, assess_target=True), range(100), prediction=target)
        self.assertIn('100000000 point draws', str(caught.exception))

    def test_calibration_helpers_keep_their_previous_default_limits(self):
        choices = ivivc_settings(n_simulations=10)
        _candidate_budget(choices, range(100))
        self.assertEqual(_validate_prediction_and_workload(choices, range(100)), 100)
        for change, field in ((dict(n_simulations=13), 'n_simulations'),
                              (dict(interval_draws=101), 'cal_interval_draws')):
            with self.subTest(change=change), self.assertRaises(PlanningInputError) as caught:
                _candidate_budget(dict(choices, **change), range(100))
            self.assertEqual(caught.exception.field_id, field)
        target = TimeCourse(np.array([0.]), np.array([1.]))
        with self.assertRaises(PlanningInputError) as caught:
            _validate_prediction_and_workload(dict(choices, assess_target=True), range(100), prediction=target)
        self.assertIn('10000000 point draws', str(caught.exception))

    def test_preview_reports_zero_simulations_without_applying_simulation_or_target_budgets(self):
        choices = ivivc_settings(generation_only=True, n_simulations=200, interval_draws=500, assess_target=True)
        workload = validate_combined_workload(choices, range(100))
        self.assertEqual(workload['candidate_count'], 100)
        for key in ('candidate_simulations', 'ivivc_propagation_draws', 'ivivc_point_draws'):
            self.assertEqual(workload[key], 0)


if __name__ == '__main__':
    unittest.main()
