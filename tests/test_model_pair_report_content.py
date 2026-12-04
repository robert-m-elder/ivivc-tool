"""Mixed-pair reports preserve ordered component and method-specific records."""

from copy import deepcopy
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from models import models
from test_report_content import fixture, table, text
from utilities.model_display import describe_model_selection
from utilities.report_content import build_report_sections


FORWARD = 'approach2:exponential_normalized|stretched_exponential'
REVERSE = 'approach2:stretched_exponential|exponential_normalized'
METHODS = {
    'value_ratio': ('Value-ratio rescaling', 'value'),
    'tau_ratio': ('Time-constant-ratio rescaling', 'tau'),
    'observed_response_inverse': ('Observed-response inverse mapping', 'inverse'),
}


def mixed_fixture(method=None, *, reverse=False, prediction=None):
    """Completed records only, usable by report content and Word export tests."""
    context, option = fixture()
    base = context['results'].pop('approach2:example')
    names = ('exponential_normalized', 'stretched_exponential')
    context['models_registry'] = {name: dict(models[name]) for name in names}
    context['models_registry'][names[0]]['fit_kwargs'] = {'bounds': ([-np.inf], [0.])}
    context['models_registry'][names[1]]['fit_kwargs'] = {'bounds': ([0., -np.inf, 0.], [np.inf, 0., 3.])}
    parameters = {
        'in_vitro': {names[0]: {'b': -.2}, names[1]: {'a': .9, 'b': -.05, 'c': 1.5}},
        'in_vivo': {names[0]: {'b': -.1}, names[1]: {'a': .8, 'b': -.015, 'c': 2.}},
    }
    context['selected_models'] = [FORWARD, REVERSE]
    for key in context['selected_models']:
        display = describe_model_selection(key, context['models_registry'])
        result = deepcopy(base)
        result['function'] = 'unused shared equation'
        result['params'] = [parameters[source][display[source]['model_name']]
                            for source in ('in_vitro', 'in_vivo')]
        result['uparams'] = [{name: SimpleNamespace(n=value, s=abs(value) * .1)
                             for name, value in values.items()} for values in result['params']]
        result['fit_metadata'] = [dict(n_observations=4, n_parameters=len(values),
                                       residual_df=4-len(values), ci_multiplier_95=1.96)
                                  for values in result['params']]
        result['tau'] = [SimpleNamespace(n=5., s=.1), SimpleNamespace(n=10., s=.2)]
        result['cv_fit_variability_plot'] = [{'available': True, 'plot': '<plot>'}] * 2
        # Raw residual plots do not carry an explicit availability flag.
        result['residual_plot'] = [{'plot': '<plot>'}] * 2
        result['residual_qq_plot'] = [{'available': True, 'plot': '<plot>'}] * 2
        context['results'][key] = result
    context['analysis_config'].update(include_cv_fit_variability_plot=True,
                                      include_raw_residual_plots=True,
                                      include_residual_qq_plots=True)
    key = REVERSE if reverse else FORWARD
    display = describe_model_selection(key, context['models_registry'])
    dom_id = 'approach2-' + display['dom_id']
    option.update(model_key=key, model_name=None, model_token=display['token'],
                  model_pair={source + '_model': display[source]['model_name']
                              for source in ('in_vitro', 'in_vivo')},
                  model_display=display['label'], model_dom_id=dom_id,
                  label='Approach 2 - ' + display['label'] + (' - ' + METHODS[method][0] if method else ''),
                  method_id=method, method_display=METHODS[method][0] if method else '',
                  fit_plot_sources=[{'source_id': 'plot-fit-' + dom_id, 'title': 'Selected pair fit'}],
                  prediction_plot_sources=[{'source_id': 'plot-prediction-' + dom_id + '-' + METHODS[method][1],
                                            'title': METHODS[method][0]}] if method else [])
    if prediction if prediction is not None else method is not None:
        context['prediction_source'] = {'filename': 'prediction.csv'}
        context['raw_prediction_data'] = {'time': [1.], 'response': [.5]}
        for index, pair_key in enumerate(context['selected_models']):
            token = pair_key.partition(':')[2]
            records = {}
            for method_key, value in (('value_ratio', .25), ('tau_ratio', 2.), ('observed_response_inverse', 3.)):
                output_key = 'predicted_in_vivo_value' if method_key == 'value_ratio' else 'predicted_in_vivo_time'
                value *= index + 1
                records[method_key] = [dict(in_vitro_time=1., in_vitro_value=.5,
                    **{output_key: value}, lower_95=value-.1, upper_95=value+.1,
                    status='predicted', interval_status='available')]
            context['prediction_results'].setdefault('approach2', {})[token] = {
                'prediction_tables': records, 'plot': {}, 'plot_tau': {}, 'plot_inverse_response': {},
                'plot_value_ratio_note': f'Ratio note for {token}',
                'plot_tau_note': f'Tau note for {token}',
                'plot_inverse_response_note': f'Inverse note for {token}',
            }
    return context, option


class ModelPairReportContentTests(unittest.TestCase):
    def test_each_environment_has_its_own_equation_constraints_parameters_and_diagnostics(self):
        for reverse in (False, True):
            with self.subTest(reverse=reverse):
                context, option = mixed_fixture(reverse=reverse)
                sections = build_report_sections(context, option)
                display = describe_model_selection(option['model_key'], context['models_registry'])
                equations = [item['latex'] for item in sections if item['type'] == 'equation']
                self.assertEqual(equations, [display[source]['equation'] for source in ('in_vitro', 'in_vivo')])
                self.assertNotIn('same model family', text(sections))
                self.assertNotIn('unused shared equation', text(sections))
                configuration = dict(table(sections, 'Selected model pair and prediction method')['rows'][1:])
                self.assertEqual(configuration['Selection key'], option['model_key'])
                for index, (source, role) in enumerate((('in_vitro', 'In vitro'), ('in_vivo', 'In vivo'))):
                    component = display[source]
                    label = role + ': ' + component['label']
                    self.assertEqual(configuration[role + ' model key'], component['model_name'])
                    expected = context['results'][option['model_key']]['params'][index]
                    self.assertEqual([row[0] for row in table(sections, label + ' parameter estimates')['rows'][1:]], list(expected))
                    self.assertEqual([row[0] for row in table(sections, label + ' parameter fitting constraints')['rows'][1:]], list(expected))
                    self.assertEqual(len(table(sections, label + ' performance metrics')['rows']), 3)
                    self.assertEqual(table(sections, label + ' cross-validation outcomes')['rows'][2][1], '3')
                    sources = [item['source_id'] for item in sections if item['type'] == 'image']
                    self.assertIn('plot-residual-' + option['model_dom_id'] + '-' + source.replace('_', '-'), sources)
                json.dumps(sections, allow_nan=False)

    def test_selected_pair_and_method_use_their_exact_prediction_records_and_notes(self):
        for reverse in (False, True):
            for method, (method_label, suffix) in METHODS.items():
                with self.subTest(reverse=reverse, method=method):
                    context, option = mixed_fixture(method, reverse=reverse)
                    selected = context['prediction_results']['approach2'][option['model_token']]
                    sections = build_report_sections(context, option)
                    expected = selected['prediction_tables'][method][0]
                    output = 'predicted_in_vivo_value' if method == 'value_ratio' else 'predicted_in_vivo_time'
                    self.assertEqual(table(sections, 'Predictions and displayed uncertainty bounds')['rows'][1][3:6],
                                     [f'{expected[key]:.6g}' for key in (output, 'lower_95', 'upper_95')])
                    self.assertIn(["Prediction method", method], table(sections, 'Selected model pair and prediction method')['rows'])
                    source = 'plot-prediction-' + option['model_dom_id'] + '-' + suffix
                    image = next(item for item in sections if item.get('source_id') == source)
                    self.assertIn(option['model_display'], image['description'])
                    if method == 'observed_response_inverse':
                        self.assertIn('fitted in vitro curve are not used', text(sections))
                        self.assertIn('Inverse note for ' + option['model_token'], text(sections))

    def test_fit_only_reports_keep_selected_pair_failures_and_unavailable_inverse_rows(self):
        context, option = mixed_fixture(prediction=True)
        selected = context['prediction_results']['approach2'][option['model_token']]
        selected.update(plot=None, plot_tau=None, plot_inverse_response=None,
                        plot_tau_skip_reason='In vivo tau is unavailable',
                        plot_inverse_response_skip_reason='No unique inverse time')
        selected['prediction_tables']['observed_response_inverse'] = [dict(
            in_vitro_time=1., in_vitro_value=.5, predicted_in_vivo_time=None,
            status='outside_range', interval_status='unavailable',
        )]
        sections = build_report_sections(context, option)
        self.assertIn(['Time-constant-ratio rescaling', 'In vivo tau is unavailable'],
                      table(sections, 'Prediction method availability')['rows'])
        self.assertEqual(table(sections, 'Observed-response inverse mapping statuses')['rows'][1],
                         ['1', '1', '0.5', 'N/A', 'outside_range', 'unavailable'])
        # An old/stale plot must not override the same tau validity gate used
        # by the report selector.
        selected['plot_tau'] = {}
        selected.pop('plot_tau_skip_reason')
        context['results'][option['model_key']]['tau'][1] = SimpleNamespace(n=-1., s=0.)
        sections = build_report_sections(context, option)
        self.assertIn(['Time-constant-ratio rescaling',
                       'Time-constant rescaling was not performed because the in vivo time constant could not be calculated.'],
                      table(sections, 'Prediction method availability')['rows'])
        for failure in ({'error': 'prediction file failed'},
                        {'approach2': {option['model_token']: {'error': 'selected pair failed'}}}):
            context['prediction_results'] = failure
            sections = build_report_sections(context, option)
            self.assertIn('prediction processing failed', text(sections))
            self.assertNotIn('No prediction dataset was supplied', text(sections))
            self.assertTrue(any(item.get('title', '').endswith('parameter estimates') for item in sections))

    def test_candidate_context_retains_ordered_pairs_but_shared_component_metrics_once(self):
        context, option = mixed_fixture()
        same = 'approach2:exponential_normalized'
        extra = deepcopy(context['results'][FORWARD])
        extra['stats'][1] = context['results'][REVERSE]['stats'][1]
        context['results'][same] = extra
        context['selected_models'].extend([same, same + '|exponential_normalized'])
        sections = build_report_sections(context, option)
        candidates = table(sections, 'Candidates evaluated in this run')['rows'][1:]
        self.assertEqual(len(candidates), 3)
        self.assertEqual(candidates[0][1], option['model_display'])
        self.assertNotEqual(candidates[0][1], candidates[1][1])
        rows = table(sections, 'Candidate full-fit metrics within the selected approach')['rows'][1:]
        self.assertEqual(len(rows), 4 * len(context['selected_metrics']))
        self.assertEqual(len({tuple(row[:3]) for row in rows}), len(rows))

    def test_reports_reuse_completed_records_without_fitting_or_sampling(self):
        context, option = mixed_fixture('value_ratio')
        original = deepcopy(context['results'][option['model_key']])
        prediction_before = deepcopy(context['prediction_results'])
        with patch('ivivc_core.api.fit_ivivc', side_effect=AssertionError('No refitting')), \
             patch('ivivc_core.api.predict_in_vivo', side_effect=AssertionError('No new prediction')), \
             patch('ivivc_core.api.generate_trajectory_ensembles', side_effect=AssertionError('No sampling')):
            build_report_sections(context, option)
        result = context['results'][option['model_key']]
        self.assertEqual(result['params'], original['params'])
        for actual, before in zip(result['stats'], original['stats']):
            pd.testing.assert_frame_equal(actual, before)
        self.assertEqual(context['prediction_results'], prediction_before)

    def test_pair_lookup_preserves_input_uncertainty_and_future_variability_records(self):
        from test_future_observation_reporting import future_report
        for method in ('value_ratio', 'observed_response_inverse'):
            context, option = mixed_fixture(method)
            uncertain, _, records = future_report(method)
            for key in ('observation_uncertainty', 'future_observation_input', 'raw_fitting_data',
                        'raw_prediction_data', 'processed_data', 'processed_prediction_data'):
                context[key] = uncertain[key]
            context['prediction_results']['approach2'][option['model_token']]['prediction_tables'][method] = records
            sections = build_report_sections(context, option)
            self.assertIn('Future in vivo measurement errors are assumed independent', text(sections))
            self.assertIn('SEM is not divided by counts again', text(sections))
            table(sections, 'Prediction input and response uncertainty')
            self.assertEqual(table(sections, 'Predictions and displayed uncertainty bounds')['rows'][1][4:6],
                             [f'{records[0][key]:.6g}' for key in ('lower_95', 'upper_95')])
            self.assertIn('one future individual measurement', text(sections))
            json.dumps(sections, allow_nan=False)


if __name__ == '__main__':
    unittest.main()
