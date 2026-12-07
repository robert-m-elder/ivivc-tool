"""Pair-aware result rendering, report selection, and export source identities."""

from collections import Counter
from html.parser import HTMLParser
from importlib.util import find_spec
import io
import json
from pathlib import Path
import re
import unittest
from unittest.mock import patch

from models import approaches, models
from utilities.model_display import describe_model_selection, model_pair_export_filename
from utilities.report_content import build_report_sections
from utilities.reporting import build_final_model_options


JINJA_AVAILABLE = find_spec('jinja2') is not None
APP_AVAILABLE = all(find_spec(name) is not None
                    for name in ('flask', 'jinja2', 'plotly', 'uncertainties', 'docx', 'openpyxl'))
ROOT = Path(__file__).resolve().parents[1]
FORWARD = 'approach2:exponential|stretched_exponential'
REVERSE = 'approach2:stretched_exponential|exponential'
SAME = 'approach2:exponential_normalized'


class ResultTargets(HTMLParser):
    def __init__(self, html):
        super().__init__()
        self.ids, self.options, self.downloads = [], [], []
        self.report_sources, self.report_filenames, self.download_filenames = [], {}, {}
        self.summary_exports, self.caution_roles = [], []
        self.feed(html)

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if 'prediction-domain-caution' in attrs.get('class', '').split():
            self.caution_roles.append(attrs.get('role'))
        if attrs.get('id'):
            self.ids.append(attrs['id'])
        if tag == 'option' and attrs.get('value'):
            self.options.append(attrs['value'])
        if attrs.get('data-table-target'):
            self.downloads.append((attrs['data-table-target'], attrs['data-plot-title']))
            if attrs.get('data-export-filename'):
                self.download_filenames[attrs['data-table-target']] = attrs['data-export-filename']
        if attrs.get('data-plot-source'):
            self.report_sources.append(attrs['data-plot-source'])
        if attrs.get('data-report-filename'):
            self.report_filenames[attrs['data-report-id']] = attrs['data-report-filename']
        if attrs.get('data-table-context') and attrs.get('data-export-filename'):
            self.summary_exports.append((attrs['data-table-context'], attrs['data-export-filename']))


def plot_record(text='plot'):
    return {'available': True, 'plot': '<p>' + text + '</p>',
            'table_html': '<table><tr><td>1</td></tr></table>'}


def fit_record():
    return {
        'plot': plot_record('completed fitting plot'),
        'parameter_intervals': [
            [{'name': 'vitro_parameter', 'estimate': '1', 'is_available': False}],
            [{'name': 'vivo_parameter', 'estimate': '2', 'is_available': False}],
        ],
        'parameter_diagnostics_html': ['', ''],
        'tau_intervals': [{'is_available': False}, {'is_available': False}],
        'stats_table': [
            '<table class="dataframe"><tr><th>RMSE</th><td>0.01</td></tr></table>',
            '<table class="dataframe"><tr><th>RMSE</th><td>0.02</td></tr></table>',
        ],
        'cv_fit_variability_plot': [plot_record(), plot_record()],
        'residual_plot': [plot_record(), plot_record()],
        'residual_qq_plot': [plot_record(), plot_record()],
    }


@unittest.skipUnless(JINJA_AVAILABLE, 'requires the declared Jinja2 dependency')
class ModelPairResultsTests(unittest.TestCase):
    def render_results(self, results, predictions=None, **changes):
        from jinja2 import Environment, FileSystemLoader
        context = {
            'models': models, 'approaches': approaches, 'selected_approaches': ['approach2'],
            'results': results,
            'model_displays': {key: describe_model_selection(key, models) for key in results},
            'model_pair_export_filename': model_pair_export_filename,
            'prediction_results': predictions or {}, 'prediction_interpolation_info': {},
            'raw_data_info': plot_record(), 'time_interpolation_info': plot_record(),
            'value_interpolation_info': plot_record(), 'comparisons': {'approach2': ''},
            'ks_tables': {'approach2': ['', '']}, 'cv_summary_tables': {},
            'parameter_diagnostic_tables': {}, 'evidence_tables': {},
            'analysis_config': {'include_cv_fit_variability_plot': True,
                                'include_raw_residual_plots': True,
                                'include_residual_qq_plots': True},
            'preprocessing_rows': [], 'analysis_config_rows': [], 'metric_description_rows': [],
            'modal_help': {'results': {'model_comparison_html': ''}},
            'approach_descriptions': {key: {} for key in approaches},
            'app_info': {},
            'include_prediction_methods': bool(predictions),
            'url_for': lambda endpoint, **kwargs: '/' + endpoint,
        }
        context.update(changes)
        options = build_final_model_options(
            results, models, approaches, include_prediction_methods=bool(predictions),
            prediction_results=predictions,
        )
        report_context = dict(context, models_registry=models, selected_models=list(results),
                              raw_prediction_data={'time': [1.], 'response': [.5]} if predictions else None)
        context['final_model_options'] = options
        context['final_report_sections'] = {
            option['id']: build_report_sections(report_context, option) for option in options
        }
        environment = Environment(loader=FileSystemLoader(ROOT / 'templates'), autoescape=True)
        return environment.get_template('results.html').render(**context)

    def test_mixed_pairs_and_reverse_have_correct_components_and_unique_targets(self):
        results = {FORWARD: fit_record(), REVERSE: fit_record()}
        for index, result in enumerate(results.values()):
            # Missing uncertainty must not hide an available point estimate.
            # Use distinctive values/notes instead of checking the Tau sentence.
            result['tau_intervals'][index] = {
                'is_available': True, 'interval_available': False,
                'estimate': f'{index + 5}.123456789', 'note': f'tau covariance marker {index}',
            }
        predictions = {'approach2': {
            key.split(':', 1)[1]: {'plot': plot_record(), 'plot_tau': plot_record(),
                                  'plot_inverse_response': plot_record()}
            for key in results
        }}
        html = self.render_results(results, predictions)
        targets = ResultTargets(html)
        self.assertTrue(all(count == 1 for count in Counter(targets.ids).values()))
        for target in targets.options:
            self.assertIn(target, targets.ids)
        for target, caption in targets.downloads:
            self.assertIn(target + '-container', targets.ids)
            self.assertNotIn('|', target)
        for key in results:
            display = describe_model_selection(key, models)
            self.assertIn(display['label'], html)
            self.assertIn('fit-approach2-' + display['dom_id'], targets.ids)
            self.assertIn('prediction-approach2-result-' + display['dom_id'], targets.ids)
        sections = re.findall(
            r'<section class="approach2-dataset-section approach2-dataset-(in-vitro|in-vivo)">(.*?)</section>',
            html, flags=re.DOTALL,
        )
        self.assertEqual(len(sections), 4)
        for (key, environment), (section_environment, content) in zip(
            [(key, environment) for key in results for environment in ('in_vitro', 'in_vivo')], sections,
        ):
            component = describe_model_selection(key, models)[environment]
            self.assertEqual(section_environment, environment.replace('_', '-'))
            self.assertIn(component['label'], content)
            self.assertIn(component['equation'], content)
            self.assertIn('vitro_parameter' if environment == 'in_vitro' else 'vivo_parameter', content)
            tau = results[key]['tau_intervals'][0 if environment == 'in_vitro' else 1]
            if tau['is_available']:
                self.assertIn(tau['estimate'], content)
                self.assertIn(tau['note'], content)
            environment_label = environment.replace('_', ' ').capitalize()
            self.assertEqual(ResultTargets(content).summary_exports, [(
                describe_model_selection(key, models)['label'] + ' — ' + environment_label + ' goodness of fit',
                model_pair_export_filename(key, 'goodness-of-fit-' + section_environment),
            )])
            self.assertRegex(content, r'data-export-filename="[^"]+">\s*<table class="dataframe">')
        captions = [caption for _, caption in targets.downloads]
        forward_label = describe_model_selection(FORWARD, models)['label']
        self.assertIn('Exponential Approach 2 in vitro residual plot (' + forward_label + ')', captions)
        self.assertIn('Stretched Exponential Approach 2 in vivo residual plot (' + forward_label + ')', captions)
        self.assertTrue(targets.report_sources)
        self.assertTrue(all(source in targets.ids for source in targets.report_sources))
        self.assertEqual(len(targets.report_filenames), 4)  # Value and inverse for each pair; tau absent from fit.
        self.assertEqual(len(set(targets.report_filenames.values())), 4)
        self.assertEqual(len(targets.download_filenames), 20)  # Seven fit/diagnostic and three prediction tables per pair.
        self.assertEqual(len(set(targets.download_filenames.values())), 20)
        self.assertEqual(len(targets.summary_exports), 4)
        self.assertEqual(len({filename for _, filename in targets.summary_exports}), 4)
        selector = html.split('<fieldset class="final-report-selector">', 1)[1].split('</fieldset>', 1)[0]
        self.assertEqual(selector.count(' checked>'), 1)
        for key in results:
            self.assertIn(describe_model_selection(key, models)['label'], selector)

    def test_failed_or_unavailable_predictions_keep_completed_fits_and_error_labels(self):
        failed_key = 'approach2:unknown|exponential'
        html = self.render_results(
            {FORWARD: fit_record(), REVERSE: fit_record(), failed_key: {'error': 'Unknown model'}},
            {'approach2': {
                FORWARD.split(':', 1)[1]: {
                    'plot_tau_skip_reason': 'Time constant unavailable',
                    'plot_inverse_response_skip_reason': 'No unique inverse time',
                    'inverse_response_table_html': '<table><tr><td>outside_range</td></tr></table>',
                },
                REVERSE.split(':', 1)[1]: {'error': 'Prediction calculation failed'},
            }},
        )
        self.assertEqual(html.count('completed fitting plot'), 2)
        self.assertIn('Time constant unavailable', html)
        self.assertIn('No unique inverse time', html)
        self.assertIn('outside_range', html)
        self.assertIn('Prediction calculation failed', html)
        self.assertIn('Unknown model', html)
        self.assertIn('In vitro: unknown · In vivo: Exponential', html)
        self.assertNotIn('Word reports for pairs with different in vitro and in vivo models are not yet available.', html)
        self.assertNotIn('No successful model results are available', html)
        targets = ResultTargets(html)
        self.assertEqual(len(targets.report_filenames), 2)
        self.assertTrue(all(source in targets.ids for source in targets.report_sources))
        self.assertFalse(any(source.startswith('plot-prediction-') for source in targets.report_sources))

    def test_inverse_cautions_and_failure_messages_survive_with_or_without_a_plot(self):
        # Render the actual page with pair metadata and the real download macro;
        # slicing template source omits required context and breaks on refactors.
        for has_plot in (False, True):
            with self.subTest(has_plot=has_plot):
                prediction = {
                    'prediction_cautions': {'observed_response_inverse': [
                        {'label': 'Extrapolation', 'message': 'Outside calibration: <outside>.'},
                        {'label': 'Interval extends beyond calibration', 'message': 'Interval caution.'},
                    ]},
                    'plot_inverse_response_note': 'Some predictions could not be calculated.',
                    'plot_inverse_response_skip_reason': None if has_plot else 'Some predictions could not be calculated.',
                    'plot_inverse_response': plot_record('PLOT_MARKER') if has_plot else None,
                    'inverse_response_table_html': 'STATUS_TABLE_MARKER',
                }
                html = self.render_results({}, {'approach2': {'exponential_normalized': prediction}},
                    model_displays={SAME: describe_model_selection(SAME, models)})
                description = html.index('Estimates when the fitted in vivo curve')
                message = html.index('Some predictions could not be calculated.')
                self.assertLess(description, html.index('Outside calibration:'))
                self.assertLess(description, html.index('Interval caution.'))
                self.assertLess(html.index('Outside calibration:'), message)
                self.assertLess(html.index('Interval caution.'), message)
                self.assertEqual(html.count('Some predictions could not be calculated.'), 1)
                self.assertLess(message, html.index('PLOT_MARKER' if has_plot else 'STATUS_TABLE_MARKER'))
                self.assertEqual(ResultTargets(html).caution_roles, ['note', 'note'])
                self.assertIn('Extrapolation', html)
                self.assertIn('&lt;outside&gt;', html)
                self.assertNotIn('<outside>', html)

    def test_same_model_keeps_legacy_plot_ids_navigation_and_shared_equation(self):
        html = self.render_results({SAME: fit_record()}, {'approach2': {
            'exponential_normalized': {'plot': plot_record(), 'plot_inverse_response': plot_record()},
        }})
        ids = ResultTargets(html).ids
        self.assertIn('fit-approach2-exponential-normalized', ids)
        self.assertIn('plot-fit-approach2-exponential_normalized', ids)
        self.assertIn('plot-prediction-approach2-exponential_normalized-value', ids)
        self.assertIn('approach2-exponential_normalized-table-container', ids)
        fitting_html = html.split('<div id="approach2">', 1)[1].split('<div id="prediction-approach2">', 1)[0]
        self.assertEqual(fitting_html.count(models['exponential_normalized']['latex_equation']), 1)
        self.assertIn('Model: Exponential (Normalized)', html)
        self.assertNotIn('Word reports for pairs with different', html)
        self.assertFalse(ResultTargets(html).report_filenames)
        self.assertFalse(ResultTargets(html).download_filenames)
        self.assertFalse(ResultTargets(html).summary_exports)
        self.assertEqual(ResultTargets(html).caution_roles, [])


@unittest.skipUnless(APP_AVAILABLE, 'requires the declared application dependencies')
class ModelPairResultRouteTests(unittest.TestCase):
    def test_mixed_post_renders_reports_with_matching_pair_plot_sources(self):
        from app import app
        app.config.update(TESTING=True)
        mixed = 'approach2:exponential_normalized|stretched_exponential_normalized'
        data = {
            'file': (io.BytesIO(b't1,y1,t2,y2\n0,1,0,1\n1,.82,2,.82\n2,.67,4,.67\n3,.55,6,.55\n4,.45,8,.45\n5,.37,10,.37\n'), 'calibration.csv'),
            'prediction_file': (io.BytesIO(b't,y\n1,.8\n2,.6\n'), 'prediction.csv'),
            'models': [SAME, mixed], 'approaches': ['approach2'], 'metrics': ['rmse'],
            'interpolation': ['default'], 'cv_scheme': 'none',
            'grid_search_num_points': '1', 'grid_search_num_cores': '1',
        }
        with (
            patch.dict(models['exponential_normalized'], {'initial_guess': lambda t, y: [-.2]}),
            patch.dict(models['stretched_exponential_normalized'],
                       {'initial_guess': lambda t, y: [-.1, 1.2]}),
        ):
            response = app.test_client().post('/', data=data, content_type='multipart/form-data')
        self.assertEqual(response.status_code, 200)
        html = response.get_data(as_text=True)
        display = describe_model_selection(mixed, models)
        ids = ResultTargets(html).ids
        self.assertIn('fit-approach2-' + display['dom_id'], ids)
        self.assertIn('plot-fit-approach2-' + display['dom_id'], ids)
        self.assertIn('plot-prediction-approach2-' + display['dom_id'] + '-value', ids)
        selector = html.split('<fieldset class="final-report-selector">', 1)[1].split('</fieldset>', 1)[0]
        self.assertIn('Exponential (Normalized)', selector)
        self.assertIn(display['label'], selector)
        self.assertIn('Stretched Exponential', selector)
        self.assertNotIn('Word reports for pairs with different', html)
        targets = ResultTargets(html)
        self.assertTrue(all(source in targets.ids for source in targets.report_sources))
        self.assertEqual(len(targets.report_filenames), 3)
        self.assertEqual(len(set(targets.report_filenames.values())), 3)
        payload = re.search(r'<script type="application/json" id="structured-report-sections">(.*?)</script>',
                            html, flags=re.DOTALL)
        reports = json.loads(payload.group(1))
        self.assertEqual(len(reports), 6)
        for report_id in targets.report_filenames:
            sections = reports[report_id]
            self.assertTrue(any(section.get('title') == 'Selected model pair and prediction method'
                                for section in sections))
            self.assertEqual([section['latex'] for section in sections if section['type'] == 'equation'],
                             [models['exponential_normalized']['latex_equation'],
                              models['stretched_exponential_normalized']['latex_equation']])


if __name__ == '__main__':
    unittest.main()
