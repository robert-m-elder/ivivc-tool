"""Recovery display ranges use the same complete curves as the existing median."""

from copy import deepcopy
import json
import unittest
from unittest.mock import patch

import numpy as np

from ivivc_core import get_model_spec
from study_design_core.curve_recovery import summarize_curve_recovery
from utilities.design_combined_results import _recovery_sections
from test_design_combined import CANDIDATE, course, form, run


class CombinedRecoveryRanges(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.baseline = run(form(n_simulations='5'), in_vivo_source=course())

    def section(self, curves, successful):
        result = deepcopy(self.baseline)
        recovery = result.comparison.results[CANDIDATE].recovery['in_vivo']
        # Retain the real grid and fit objects, but prescribe availability and
        # response values to distinguish whole-curve from pointwise selection.
        recovery.fitted_curves[:] = np.asarray(curves)
        recovery.fits = tuple(fit if success else None
                             for fit, success in zip(recovery.fits, successful))
        result.comparison.summaries[CANDIDATE]['recovery']['in_vivo'] = summarize_curve_recovery(recovery)
        before = recovery.fitted_curves.copy()
        with patch('study_design_core.curve_recovery.fit_model_once',
                   side_effect=AssertionError('Presentation must not fit models.')):
            section, = _recovery_sections(result)
        np.testing.assert_array_equal(recovery.fitted_curves, before)
        json.dumps(section['figure'], allow_nan=False)
        return section

    def test_partial_and_failed_curves_are_excluded_from_median_and_both_bounds(self):
        size = len(self.baseline.comparison.results[CANDIDATE].recovery['in_vivo'].evaluation_times)
        curves = np.vstack([np.zeros(size), np.ones(size), np.full(size, 4.),
                            np.full(size, 100.), np.full(size, -100.)])
        curves[3, size // 2] = np.nan
        section = self.section(curves, [True, True, True, True, False])
        self.assertIn(get_model_spec(section['model']).display_name,
                      section['figure']['layout']['title']['text'])
        traces = section['figure']['data']
        candidate = [trace for trace in traces if trace['meta']['role'] == 'candidate']
        self.assertEqual([trace['meta']['component'] for trace in candidate],
                         ['range_lower', 'range_upper', 'median'])
        expected = np.quantile(curves[:3], [.025, .975, .5], axis=0)
        for trace, values in zip(candidate, expected):
            np.testing.assert_allclose(trace['y'], values)
            self.assertEqual(trace['meta']['n_curves'], 3)
            self.assertEqual(trace['meta']['n_trials'], 5)
        self.assertEqual(candidate[1]['fill'], 'tonexty')
        self.assertEqual([trace['showlegend'] for trace in candidate], [False, False, True])
        self.assertEqual(len({trace['legendgroup'] for trace in candidate}), 1)
        reference, = [trace for trace in traces if trace['meta']['role'] == 'reference']
        self.assertNotEqual(reference['legendgroup'], candidate[0]['legendgroup'])
        self.assertEqual(section['rows'][0]['curves'], 3)

    def test_zero_one_and_multiple_identical_complete_curves(self):
        size = len(self.baseline.comparison.results[CANDIDATE].recovery['in_vivo'].evaluation_times)
        curves = np.zeros((5, size))
        for count in (0, 1, 5):
            with self.subTest(count=count):
                section = self.section(curves, [index < count for index in range(5)])
                traces = [trace for trace in section['figure']['data'] if trace['meta']['role'] == 'candidate']
                self.assertEqual(len(traces), 0 if count == 0 else 1 if count == 1 else 3)
                for trace in traces:
                    np.testing.assert_array_equal(trace['y'], np.zeros(size))
                    self.assertEqual(trace['meta']['n_curves'], count)
                if count == 1:
                    self.assertEqual(traces[0]['meta']['component'], 'median')
                self.assertEqual(section['rows'][0]['curves'], count)


if __name__ == '__main__':
    unittest.main()
