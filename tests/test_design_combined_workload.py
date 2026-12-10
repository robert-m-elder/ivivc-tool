"""Work limits bound expanded requests before any source fitting or simulation."""

import unittest

import numpy as np

from ivivc_core import TimeCourse
from utilities.design_calibration import _candidate_budget
from utilities.design_combined_workload import validate_combined_workload
from utilities.design_planning import PlanningInputError


def settings(**changes):
    values = dict(generation_only=False, assess_ivivc=False, n_simulations=100)
    values.update(changes)
    return values


def ivivc_settings(**changes):
    return settings(assess_ivivc=True, interval_draws=100, method='value_ratio',
                    approach_id='approach2', assess_target=False,
                    evaluation_times=np.arange(100), **changes)


class CombinedWorkloadLimits(unittest.TestCase):
    def test_large_curve_sweeps_are_allowed_without_relaxing_ivivc_or_calibration_limits(self):
        choices = settings()
        workload = validate_combined_workload(choices, range(81))
        self.assertEqual(workload['candidate_simulations'], 8100)
        self.assertEqual(workload['ivivc_propagation_draws'], 0)
        self.assertEqual(choices, settings())
        for operation, values in ((validate_combined_workload, ivivc_settings()),
                                  (_candidate_budget, choices)):
            with self.subTest(operation=operation.__name__), self.assertRaises(PlanningInputError) as caught:
                operation(values, range(81))
            self.assertEqual(caught.exception.field_id, 'n_simulations')
        self.assertEqual(validate_combined_workload(choices, range(100))['candidate_simulations'], 10000)
        with self.assertRaises(PlanningInputError) as caught:
            validate_combined_workload(settings(n_simulations=101), range(100))
        self.assertEqual(caught.exception.field_id, 'n_simulations')

    def test_ivivc_study_draw_and_point_limits_are_checked_independently(self):
        choices = ivivc_settings(n_simulations=12)
        choices['interval_draws'] = 80
        workload = validate_combined_workload(choices, range(100))
        self.assertEqual(workload['candidate_simulations'], 1200)
        with self.assertRaises(PlanningInputError) as caught:
            validate_combined_workload(dict(choices, n_simulations=13), range(100))
        self.assertEqual(caught.exception.field_id, 'n_simulations')

        choices = ivivc_settings(n_simulations=10)
        workload = validate_combined_workload(choices, range(100))
        self.assertEqual(workload['ivivc_propagation_draws'], 100000)
        self.assertEqual(workload['ivivc_point_draws'], 10000000)
        with self.assertRaises(PlanningInputError) as caught:
            validate_combined_workload(dict(choices, interval_draws=101), range(100))
        self.assertEqual(caught.exception.field_id, 'cal_interval_draws')
        target = TimeCourse(np.array([0.]), np.array([1.]))
        with self.assertRaises(PlanningInputError) as caught:
            validate_combined_workload(dict(choices, assess_target=True), range(100), prediction=target)
        self.assertEqual(caught.exception.field_id, 'cal_interval_draws')


if __name__ == '__main__':
    unittest.main()
