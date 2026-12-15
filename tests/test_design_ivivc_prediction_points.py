"""Nominal IVIVC points remain distinct from fitted/interpolated reference grids."""
import unittest
import warnings
from unittest.mock import patch

import numpy as np

from ivivc_core import (
    PredictedTrajectory, ResultBatch, TimeCourse, TrajectoryEnsemble,
    generate_trajectory_ensembles,
)
from study_design_core import (
    ExistingObservations, ObservationModel, reference_from_ivivc,
    reference_from_trajectory_ensemble, reweight_reference_ensemble,
)
from utilities.design_reference_sources import build_ivivc_reference
from test_design_reference_sources import courses, settings


CONTROLS = dict(ivivc_approach='approach2', ivivc_model='exponential_normalized',
                ivivc_method='value_ratio')


def build(controls=None, *, data=None, **options):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return build_ivivc_reference(
            *(courses() if data is None else data),
            dict(CONTROLS, **(controls or {})), settings(), np.linspace(1., 4., 13),
            **options,
        )


class IVIVCPredictionPoints(unittest.TestCase):
    def test_all_prediction_methods_retain_the_actual_nominal_coordinates_once(self):
        choices = [
            dict(ivivc_method=method)
            for method in ('value_ratio', 'tau_ratio', 'observed_response_inverse')
        ]
        choices.append(dict(ivivc_approach='approach1', ivivc_model='linear',
                            ivivc_method='time_mapping'))
        choices.extend(dict(ivivc_approach='approach3', ivivc_method=method)
                       for method in ('value_scaling', 'time_scaling'))
        for controls in choices:
            with self.subTest(controls=controls):
                captured = []

                def record(*args, **kwargs):
                    batch = generate_trajectory_ensembles(*args, **kwargs)
                    captured.append(batch)
                    return batch

                with patch('study_design_core.ivivc_reference.generate_trajectory_ensembles',
                           side_effect=record) as generate:
                    result = build(controls)
                self.assertEqual(generate.call_count, 1)
                key = result.reference.metadata['ivivc_prediction_key']
                expected = captured[0][key].central
                points = result.reference.metadata['ivivc_prediction_points']
                np.testing.assert_array_equal(points['time'], expected.in_vivo_time)
                np.testing.assert_array_equal(points['value'], expected.in_vivo_value)
                self.assertEqual(len(points['time']), 9)
                self.assertEqual(len(result.reference.time_grid), 13)
                self.assertFalse(np.shares_memory(points['time'], expected.in_vivo_time))
                self.assertFalse(np.shares_memory(points['value'], expected.in_vivo_value))

    def test_order_duplicates_and_unsupported_points_are_copied_before_grid_conversion(self):
        analysis = build().analysis
        prediction = TimeCourse(np.arange(6.), np.linspace(1., .4, 6))
        times = np.array([3., 1., 1., np.nan, 2., 0.])
        values = np.array([.4, .8, .9, .7, .6, 1.])
        central = PredictedTrajectory(
            'approach2', 'value_ratio', prediction.time, prediction.value,
            times, values,
        )
        draw_times = np.array([2.8, 1., 1., np.nan, 2., .2])
        ensemble = TrajectoryEnsemble(central, [draw_times], [values], [True])
        key = 'approach2:exponential_normalized:value_ratio'
        grid = np.linspace(.5, 2.5, 17)
        expected = reference_from_trajectory_ensemble(ensemble, time_grid=grid)
        with patch('study_design_core.ivivc_reference.generate_trajectory_ensembles',
                   return_value=ResultBatch({key: ensemble})) as generate:
            reference = reference_from_ivivc(
                analysis, prediction, selection='approach2:exponential_normalized',
                method='value_ratio', time_grid=grid,
            )
        self.assertEqual(generate.call_count, 1)
        points = reference.metadata['ivivc_prediction_points']
        np.testing.assert_array_equal(points['time'], times)
        np.testing.assert_array_equal(points['value'], values)
        np.testing.assert_array_equal(reference.time_grid, expected.time_grid)
        np.testing.assert_array_equal(reference.central_curve, expected.central_curve)
        np.testing.assert_array_equal(reference.value_draws, expected.value_draws)
        np.testing.assert_array_equal(reference.draw_weights, expected.draw_weights)
        np.testing.assert_array_equal(reference.metadata['ivivc_prediction_supported_points'],
                                      [True, True, True, False, True, True])
        central.in_vivo_time[:] = -1.
        central.in_vivo_value[:] = -1.
        np.testing.assert_array_equal(points['time'], times)
        np.testing.assert_array_equal(points['value'], values)

    def test_partial_inverse_points_survive_model_conversion_and_reference_updating(self):
        vitro, vivo, target = courses()
        vivo = TimeCourse(vivo.time, .8 * vivo.value)
        result = build(dict(ivivc_model='exponential', ivivc_method='observed_response_inverse'),
                       data=(vitro, vivo, target), reference_model_name='exponential',
                       allow_reference_extrapolation=True)
        natural = result.details['ivivc_prediction_reference']
        points = natural.metadata['ivivc_prediction_points']
        supported = natural.metadata['ivivc_prediction_supported_points']
        self.assertFalse(supported[0])
        self.assertTrue(supported[-1])
        self.assertGreater(np.count_nonzero(supported), 1)
        self.assertTrue(np.isnan(points['time'][~supported]).all())
        before = {name: value.copy() for name, value in points.items()}
        observed = ExistingObservations([2., 3.], result.reference.evaluate_central([2., 3.]))
        with patch('study_design_core.ivivc_reference.generate_trajectory_ensembles',
                   side_effect=AssertionError('Reference updating must not sample predictions.')):
            updated = reweight_reference_ensemble(
                result.reference, observed, ObservationModel(kind='constant_sd', value=.05),
            ).reference
        for reference in (natural, result.reference, updated):
            retained = reference.metadata['ivivc_prediction_points']
            for name, expected in before.items():
                np.testing.assert_array_equal(retained[name], expected)


if __name__ == '__main__':
    unittest.main()
