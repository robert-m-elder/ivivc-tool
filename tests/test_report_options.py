"""Only successful method outputs may be offered for report export."""
from types import SimpleNamespace
import unittest

from utilities.model_display import describe_model_selection
from utilities.reporting import build_final_model_options


class ReportOptionTests(unittest.TestCase):
    def setUp(self):
        self.models = {'example': {'display_name': 'Example'}, 'other': {'display_name': 'Other'}}
        self.approaches = {key: {'display_name': key} for key in ('approach1', 'approach2', 'approach3')}

    def options(self, results, predictions=None):
        return build_final_model_options(results, self.models, self.approaches,
                                         include_prediction_methods=True,
                                         prediction_results=predictions)

    def test_failed_predictions_retain_fit_only_report(self):
        results = {'approach1:example': {}, 'approach2:example': {}, 'approach3': {}}
        options = self.options(results, {'error': 'Prediction file could not be read'})
        self.assertEqual(len(options), 3)
        self.assertTrue(all(option['method_id'] is None for option in options))
        self.assertTrue(all(not option['prediction_plot_sources'] for option in options))

    def test_partially_successful_methods_match_their_real_source_plots(self):
        tau = [SimpleNamespace(n=5, s=.2), SimpleNamespace(n=10, s=.4)]
        options = self.options({'approach2:example': {'tau': tau}, 'approach2:other': {}},
                               {'approach2': {'example': {'plot': {}, 'plot_tau': {},
                                                        'plot_inverse_response': {}},
                                              'other': {'error': 'Prediction calculation failed'}}})
        self.assertEqual([option['method_id'] for option in options],
                         ['value_ratio', 'tau_ratio', 'observed_response_inverse', None])
        self.assertEqual(options[2]['prediction_plot_sources'][0]['source_id'],
                         'plot-prediction-approach2-example-inverse')
        self.assertEqual(sum(option['is_default'] for option in options), 1)

    def test_unavailable_tau_and_missing_direct_mapping_method_are_omitted(self):
        options = self.options({'approach2:example': {}, 'approach3': {}}, {
            'approach2': {'example': {'plot': {}, 'plot_tau': {}}},
            'approach3': {'method1_value_scaling': {'plot': {}},
                          'method2_time_scaling': {'error': 'Unavailable'}}})
        self.assertEqual([option['method_id'] for option in options], ['value_ratio', 'value_scaling'])
        self.assertEqual(options[1]['prediction_plot_sources'][0]['source_id'],
                         'plot-prediction-approach3-method1-value-scaling')

    def test_mixed_pairs_and_reverse_keep_method_and_component_provenance(self):
        tau = [SimpleNamespace(n=5, s=.2), SimpleNamespace(n=10, s=.4)]
        pairs = [('example', 'other'), ('other', 'example')]
        results = {f'approach2:{first}|{second}': {'tau': tau} for first, second in pairs}
        predictions = {'approach2': {
            f'{first}|{second}': {'plot': {}, 'plot_tau': {}, 'plot_inverse_response': {}}
            for first, second in pairs
        }}
        options = self.options(results, predictions)
        self.assertEqual(len(options), 6)
        self.assertEqual(sum(option['is_default'] for option in options), 1)
        self.assertEqual(len({option['report_filename'] for option in options}), 6)
        for index, (first, second) in enumerate(pairs):
            key = f'approach2:{first}|{second}'
            display = describe_model_selection(key, self.models)
            dom_id = 'approach2-' + display['dom_id']
            selected = options[index * 3:(index + 1) * 3]
            self.assertEqual([option['method_id'] for option in selected],
                             ['value_ratio', 'tau_ratio', 'observed_response_inverse'])
            for option, suffix in zip(selected, ('value', 'tau', 'inverse')):
                self.assertIsNone(option['model_name'])
                self.assertEqual(option['model_key'], key)
                self.assertEqual(option['model_token'], f'{first}|{second}')
                self.assertEqual(option['model_pair'],
                                 {'in_vitro_model': first, 'in_vivo_model': second})
                self.assertEqual(option['model_dom_id'], dom_id)
                self.assertEqual(option['model_display'], display['label'])
                self.assertIn(display['label'], option['label'])
                self.assertIn(option['method_display'], option['label'])
                self.assertEqual(option['fit_plot_sources'][0]['source_id'], 'plot-fit-' + dom_id)
                self.assertEqual(option['prediction_plot_sources'][0]['source_id'],
                                 f'plot-prediction-{dom_id}-{suffix}')
                self.assertIn(display['label'], option['prediction_plot_sources'][0]['title'])
        self.assertNotEqual(options[0]['model_dom_id'], options[3]['model_dom_id'])

    def test_mixed_fit_only_reports_survive_absent_failed_and_unavailable_predictions(self):
        key, token = 'approach2:example|other', 'example|other'
        cases = (
            None,
            {'error': 'Prediction file could not be read'},
            {'approach2': {token: {'error': 'Prediction calculation failed'}}},
            {'approach2': {token: {'plot_tau': None, 'plot_inverse_response': None,
                                  'plot_tau_skip_reason': 'Unsupported time constant',
                                  'plot_inverse_response_skip_reason': 'No unique inverse'}}},
        )
        for predictions in cases:
            with self.subTest(predictions=predictions):
                options = self.options({key: {}}, predictions)
                self.assertEqual(len(options), 1)
                self.assertEqual(options[0]['model_key'], key)
                self.assertIsNone(options[0]['method_id'])
                self.assertFalse(options[0]['prediction_plot_sources'])
                self.assertTrue(options[0]['fit_plot_sources'])
                self.assertEqual(options[0]['model_token'], token)

    def test_mixed_unavailable_method_is_omitted_without_hiding_other_methods(self):
        key, token = 'approach2:example|other', 'example|other'
        options = self.options({key: {}}, {'approach2': {
            token: {'plot': {}, 'plot_tau': None, 'plot_inverse_response': {}}
        }})
        self.assertEqual([option['method_id'] for option in options],
                         ['value_ratio', 'observed_response_inverse'])

    def test_legacy_options_do_not_acquire_mixed_pair_fields(self):
        option = self.options({'approach2:example': {}})[0]
        self.assertEqual(option['model_name'], 'example')
        self.assertEqual(option['model_display'], 'Example')
        self.assertEqual(option['label'], 'approach2 - Example')
        self.assertEqual(option['model_dom_id'], 'approach2-example')
        self.assertNotIn('model_token', option)
        self.assertNotIn('model_pair', option)
        self.assertNotIn('report_filename', option)


if __name__ == '__main__':
    unittest.main()
