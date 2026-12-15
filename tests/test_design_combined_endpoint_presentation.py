"""Endpoint tables preserve the shared selection and retained numeric results."""
from copy import deepcopy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from utilities.design_combined_endpoints import build_combined_endpoint_inspection
from utilities.design_combined_results import present_combined_result
from utilities.design_planning_results import _endpoint_time, _number
from test_design_combined import CANDIDATE, RenderedResult, course, form, run

try:
    from jinja2 import Environment, FileSystemLoader, StrictUndefined
except ImportError:
    Environment = None


class CombinedEndpointPresentation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = run(form(combined_in_vivo_baseline_time='1.25',
                              combined_recovery_tx_custom='25'), in_vivo_source=course())

    def test_presentation_preserves_curves_and_formats_actual_endpoint_counts(self):
        result = deepcopy(self.result)
        recovery = result.comparison.results[CANDIDATE].recovery['in_vivo']
        curves, truth = recovery.fitted_curves.copy(), recovery.true_curves.copy()
        reference = result.references['in_vivo'].value_draws.copy()
        raw = build_combined_endpoint_inspection(result)['in_vivo']
        with patch('study_design_core.curve_recovery.fit_model_once',
                   side_effect=AssertionError('Reporting must not fit models.')):
            context = present_combined_result(result)
        section = context['endpoint_sections']['in_vivo']
        self.assertEqual(section['baseline_time'], '1.25')
        self.assertEqual(section['horizon'], _number(raw['horizon']))
        candidate, = section['candidates']
        self.assertEqual(candidate['id'], context['comparison_overview']['candidates'][0]['id'])
        for row, expected in zip(candidate['rows'], raw['candidates'][0]['endpoints']):
            self.assertEqual(row['name'], expected['definition']['label'])
            self.assertEqual(row['median'], _endpoint_time(expected['recovered']['quantiles'][1]))
            self.assertEqual(row['median_absolute_error'],
                             _number(expected['paired']['median_absolute_error']))
            self.assertEqual(row['recovered'], expected['recovered'])
            self.assertEqual(row['paired'], expected['paired'])
        self.assertEqual([row['name'] for row in candidate['rows']], ['T50', 'T90', 'T25'])
        np.testing.assert_array_equal(recovery.fitted_curves, curves)
        np.testing.assert_array_equal(recovery.true_curves, truth)
        np.testing.assert_array_equal(result.references['in_vivo'].value_draws, reference)
        json.dumps(context['endpoint_sections'], allow_nan=False)

    @unittest.skipIf(Environment is None, 'Jinja2 unavailable')
    def test_collapsed_tables_render_without_plotting_and_follow_candidate_identity(self):
        context = present_combined_result(self.result)
        environment = Environment(loader=FileSystemLoader(Path(__file__).resolve().parents[1] / 'templates'),
                                  undefined=StrictUndefined, autoescape=True)
        html = environment.get_template('design/_combined_results.html').render(**context)
        page = RenderedResult()
        page.feed(html)
        identifier = context['endpoint_sections']['in_vivo']['candidates'][0]['id']
        groups = [attrs for tag, attrs in page.elements
                  if attrs.get('data-combined-inspection-candidate') == identifier]
        self.assertTrue(groups)
        self.assertIn('In vivo generating-reference endpoint times', html)
        self.assertIn('Beyond the assessment horizon', html)
        self.assertIn('Candidate &lt;tag-marker&gt;', html)
        self.assertNotIn('<tag-marker>', html)

    def test_explicit_empty_selection_omits_endpoint_outputs(self):
        result = deepcopy(self.result)
        result.settings['recovery_endpoints'] = []
        context = present_combined_result(result)
        self.assertEqual(context['endpoint_sections'], {})
        self.assertFalse(any('.endpoint-' in metric['key']
                             for metric in context['comparison_overview']['metrics']))
        self.assertIn(('Recovery endpoints', 'None selected'), context['settings_rows'])

    def test_out_of_range_baseline_retains_domain_and_unavailable_counts(self):
        result = deepcopy(self.result)
        result.settings['recovery_baselines']['in_vivo'] = 10.
        context = present_combined_result(result)
        section = context['endpoint_sections']['in_vivo']
        self.assertFalse(section['baseline_available'])
        self.assertEqual((section['support_start'], section['horizon']), ('0', '8'))
        for row in section['candidates'][0]['rows']:
            self.assertEqual(row['recovered']['n_valid'], 0)
            self.assertEqual(row['paired']['n_finite'], 0)
            self.assertEqual(row['median'], '—')


if __name__ == '__main__':
    unittest.main()
