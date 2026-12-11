"""Combined IVIVC bands summarize retained point estimates, not fitted bounds."""
from copy import deepcopy
import json
import pickle
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from study_design_core.calibration_performance import (
    CalibrationSimulationResult, summarize_calibration_simulation,
)
from utilities.design_combined_results import _ivivc_sections
from test_design_calibration_outputs import evaluation


NAME = 'Requested candidate <name>'
IDENTIFIER = 'named:requested[3]'


def result(evaluations, *, output='relationship', quantity='value_ratio', coordinate=(1., 3.),
           method='value_ratio', approach='approach2'):
    assessments = [SimpleNamespace(fit_available=item is not None, errors={},
        relationship=item if output == 'relationship' else None,
        prediction=item if output == 'prediction' else None) for item in evaluations]
    count = len(assessments)
    simulated = CalibrationSimulationResult(assessments, [None] * count, [None] * count,
        metadata={'approach_id': approach, 'evaluation_spec': {
            output: {'quantity': quantity, 'coordinate': np.asarray(coordinate, dtype=float)}}})
    return SimpleNamespace(settings={
        'assess_ivivc': True, 'relationship': output == 'relationship',
        'assess_target': output == 'prediction', 'method': method,
        'candidate_manifest': {'variants': {NAME: {'variant_id': IDENTIFIER}}}},
        designs={NAME: None}, references={},
        comparison=SimpleNamespace(results={NAME: SimpleNamespace(ivivc=simulated, n_simulations=count)},
            summaries={NAME: {'ivivc': summarize_calibration_simulation(simulated)}}))


class CombinedIVIVCRanges(unittest.TestCase):
    def section(self, source):
        before = pickle.dumps(source)
        with patch('study_design_core.calibration_assessment.assess_ivivc_calibration',
                   side_effect=AssertionError('Presentation must use retained evaluations.')):
            _, sections = _ivivc_sections(source)
        self.assertEqual(pickle.dumps(source), before)
        section, = sections
        json.dumps(section['figure'], allow_nan=False)
        return section

    def test_both_output_types_and_approaches_use_point_estimates_with_full_denominators(self):
        for output, quantity in [('relationship', 'value_ratio'), ('prediction', 'in_vivo_response')]:
            for approach in ('approach1', 'approach2'):
                with self.subTest(output=output, approach=approach):
                    estimates = np.array([[1., 2.], [3., 5.], [7., 8.]])
                    source = result([evaluation(row, quantity=quantity, lower=[100., 100.],
                                                upper=[200., 200.]) for row in estimates] +
                                    [evaluation([999., 999.], quantity=quantity, available=False)],
                                    output=output, quantity=quantity, approach=approach)
                    section = self.section(source)
                    traces = section['figure']['data']
                    self.assertEqual([trace['meta']['component'] for trace in traces],
                                     ['range_lower', 'range_upper', 'median'])
                    expected = np.quantile(estimates, [.025, .975, .5], axis=0)
                    for trace, values in zip(traces, expected):
                        np.testing.assert_allclose(trace['y'], values)
                        self.assertEqual(trace['meta']['candidate_id'], IDENTIFIER)
                        self.assertEqual(trace['meta']['n_trials'], 4)
                        self.assertRegex(trace['uid'], r'^[A-Za-z0-9-]+$')
                    self.assertEqual([trace['showlegend'] for trace in traces], [False, False, True])
                    self.assertEqual(len({trace['legendgroup'] for trace in traces}), 1)
                    self.assertEqual(section['figure']['layout']['legend']['groupclick'], 'togglegroup')
                    self.assertEqual(traces[1]['fill'], 'tonexty')
                    self.assertEqual(traces[-1]['customdata'], [[3, 4], [3, 4]])
                    for position, point in enumerate(section['candidates'][0]['points']):
                        self.assertEqual(point['estimate_count'], 3)
                        self.assertEqual(point['estimate_median'], f'{expected[2, position]:.5g}')

    def test_gaps_split_ranges_and_isolated_usable_coordinates_use_error_bars(self):
        coordinate = np.arange(7.)
        source = result([
            evaluation([1., 1., np.nan, 1., 1., np.nan, 1.], coordinate=coordinate),
            evaluation([3., 3., np.nan, np.nan, 3., np.nan, np.nan], coordinate=coordinate)],
            coordinate=coordinate)
        section = self.section(source)
        lower, upper, median = section['figure']['data']
        self.assertEqual(lower['x'], [0., 1.])
        self.assertEqual(upper['x'], [0., 1.])
        self.assertEqual(median['x'], [0., 1., None, 3., 4., None, 6.])
        self.assertFalse(median['connectgaps'])
        errors = median['error_y']
        self.assertEqual([index for index, value in enumerate(errors['array']) if value is not None], [4])
        self.assertAlmostEqual(errors['array'][4], .95)
        points = section['candidates'][0]['points']
        self.assertEqual([point['estimate_count'] for point in points], [2, 2, 0, 1, 2, 0, 1])
        self.assertEqual(points[3]['estimate_range'], '—')
        self.assertEqual(points[2]['estimate_median'], '—')

    def test_singleton_and_failed_studies_do_not_invent_empirical_ranges(self):
        for estimates in ([evaluation([2., 4.]), None], [None, None]):
            with self.subTest(available=estimates[0] is not None):
                section = self.section(result(deepcopy(estimates)))
                traces = [] if section['figure'] is None else section['figure']['data']
                self.assertEqual(len(traces), int(estimates[0] is not None))
                if traces:
                    self.assertEqual(traces[0]['meta']['component'], 'median')
                    self.assertNotIn('error_y', traces[0])
                for point in section['candidates'][0]['points']:
                    self.assertEqual(point['estimate_range'], '—')
                    self.assertEqual(point['estimate_count'], int(estimates[0] is not None))

    def test_scalar_time_constant_ratio_is_a_marker_with_a_vertical_range(self):
        source = result([evaluation([2.], quantity='time_constant_ratio', coordinate=[1.]),
                         evaluation([6.], quantity='time_constant_ratio', coordinate=[1.])],
                        quantity='time_constant_ratio', coordinate=[1.], method='tau_ratio')
        section = self.section(source)
        trace, = section['figure']['data']
        self.assertEqual(trace['mode'], 'markers')
        self.assertEqual(trace['x'], [1.])
        self.assertEqual(trace['y'], [4.])
        self.assertAlmostEqual(trace['error_y']['array'][0], 1.9)
        self.assertAlmostEqual(trace['error_y']['arrayminus'][0], 1.9)
        self.assertEqual(trace['customdata'], [[2, 2]])
        self.assertNotIn('fill', trace)

    def test_nonmonotonic_coordinates_keep_original_order_without_a_filled_polygon(self):
        source = result([evaluation([2., 4., 6.], coordinate=[1., 3., 2.]),
                         evaluation([4., 6., 8.], coordinate=[1., 3., 2.])], coordinate=[1., 3., 2.])
        section = self.section(source)
        trace, = section['figure']['data']
        self.assertEqual(trace['x'], [1., 3., 2.])
        self.assertEqual(trace['mode'], 'markers')
        self.assertTrue(all(value is not None for value in trace['error_y']['array']))


if __name__ == '__main__':
    unittest.main()
