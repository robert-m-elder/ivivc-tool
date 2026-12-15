"""Endpoint comparison views retain their own units, counts, and noncrossings."""

from copy import deepcopy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from utilities.design_combined_comparison import build_combined_comparison
from utilities.design_combined_endpoints import build_combined_endpoint_inspection
from test_design_combined import CANDIDATE, RenderedResult, course, form, run

try:
    from jinja2 import Environment, FileSystemLoader, StrictUndefined
except ImportError:
    Environment = None


class CombinedEndpointComparison(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = run(form(
            combined_recover_in_vitro='on', combined_in_vitro_mode='prospective',
            combined_in_vitro_source='file', combined_in_vitro_model='exponential_normalized',
            combined_in_vitro_recovery_model='exponential_normalized',
            combined_in_vitro_observation_kind='constant_sd',
            combined_in_vitro_observation_value='.03',
            combined_candidate_0_in_vitro_times='0,10,20',
            combined_candidate_0_in_vitro_replicates='3',
        ), in_vivo_source=course(),
            in_vitro_source=course(time=(0., 5., 10., 15., 20.), rate=.2))

    def test_native_time_values_and_finite_pair_counts_match_each_environment(self):
        endpoints = build_combined_endpoint_inspection(self.result)
        # The presenter can reuse its payload without repeating endpoint work.
        with patch('utilities.design_combined_comparison.build_combined_endpoint_inspection',
                   side_effect=AssertionError('The supplied endpoint summaries must be reused.')):
            overview = build_combined_comparison(self.result, endpoint_inspection=endpoints)
        row, = overview['candidates']
        self.assertEqual(row['id'], self.result.settings['candidate_manifest']['variants'][CANDIDATE]['variant_id'])
        definitions = {metric['key']: metric for metric in overview['metrics']}
        for side, section in endpoints.items():
            candidate, = section['candidates']
            self.assertEqual(candidate['id'], row['id'])
            for index, endpoint in enumerate(candidate['endpoints']):
                key = f'recovery.{side}.endpoint-{index}.'
                recovered, paired = endpoint['recovered'], endpoint['paired']
                time, error = row['metrics'][key + 'time'], row['metrics'][key + 'absolute_time_error']
                self.assertEqual(time['value'], recovered['quantiles'][1]['value'])
                self.assertEqual(time['status'], recovered['quantiles'][1]['status'])
                self.assertEqual(error['value'], paired['median_absolute_error'])
                self.assertEqual((time['count'], error['count']),
                                 (recovered['n_valid'], paired['n_finite']))
                self.assertEqual((time['total'], error['total']), (2, 2))
                self.assertEqual(definitions[key + 'time']['quantity_label'],
                                 ('In vitro' if side == 'in_vitro' else 'In vivo') + ' time units')
        # Same selection; different rates/horizons. T90 is finite only in vitro.
        self.assertGreater(row['metrics']['recovery.in_vitro.endpoint-1.time']['value'], 8.)
        beyond = row['metrics']['recovery.in_vivo.endpoint-1.time']
        self.assertEqual((beyond['value'], beyond['status'], beyond['count'], beyond['total']),
                         (None, 'beyond_horizon', 2, 2))
        error = row['metrics']['recovery.in_vivo.endpoint-1.absolute_time_error']
        self.assertEqual((error['value'], error['count'], error['total']), (None, 0, 2))
        self.assertEqual(overview['default_metric_key'], 'recovery.in_vitro.integrated_rmse')
        json.dumps(overview, allow_nan=False)

    def test_fixed_observations_without_truth_keep_times_but_no_paired_error(self):
        result = run(form(combined_in_vivo_mode='fixed', combined_in_vivo_source='none'),
                     existing_in_vivo=course())
        overview = build_combined_comparison(result)
        row, = overview['candidates']
        time = row['metrics']['recovery.in_vivo.endpoint-0.time']
        error = row['metrics']['recovery.in_vivo.endpoint-0.absolute_time_error']
        self.assertGreater(time['value'], 0.)
        self.assertEqual((time['count'], time['total']), (2, 2))
        self.assertEqual((error['value'], error['count'], error['total']), (None, 0, 2))
        self.assertEqual(row['effort']['in_vivo']['measurements'], 0)

    def test_explicit_no_endpoints_leaves_only_existing_curve_measures(self):
        result = deepcopy(self.result)
        result.settings['recovery_endpoints'] = []
        overview = build_combined_comparison(result)
        expected = {'integrated_rmse', 'normalized_integrated_rmse',
                    'maximum_absolute_error', 'mean_curve_interval_width'}
        self.assertEqual({metric['key'] for metric in overview['metrics']},
                         {f'recovery.{side}.{name}' for side in ('in_vitro', 'in_vivo')
                          for name in expected})
        self.assertEqual(len(overview['groups']), 2)

    @unittest.skipIf(Environment is None, 'Jinja is unavailable')
    def test_server_fallback_preserves_noncrossing_status_and_counts(self):
        overview = build_combined_comparison(self.result)
        overview['default_metric_key'] = 'recovery.in_vivo.endpoint-1.time'
        environment = Environment(loader=FileSystemLoader(Path(__file__).resolve().parents[1] / 'templates'),
                                  autoescape=True, undefined=StrictUndefined)
        page = RenderedResult()
        page.feed(environment.get_template('design/_combined_comparison.html').render(
            comparison_overview=overview, schedule_sections=[]))
        row, = [attrs for tag, attrs in page.elements if 'data-combined-screening-row' in attrs]
        self.assertEqual(row['data-combined-availability-state'], 'beyond_horizon')
        value, = [attrs for tag, attrs in page.elements if 'data-combined-screening-value' in attrs]
        self.assertIn('Beyond horizon', value['aria-label'])
        self.assertIn('2 / 2', value['aria-label'])
        self.assertNotIn('Unavailable', value['aria-label'])


if __name__ == '__main__':
    unittest.main()
