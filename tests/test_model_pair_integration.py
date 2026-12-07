"""Actual mixed-pair workflow, plus a dependency-guarded HTTP/export check.

No numerical fits or predictions are replaced with fixtures. The HTTP test
submits the same-model checkbox and explicit pair controls, renders the real
results, and exports every available selection. It does not run JavaScript or
capture browser plot images; existing Node tests cover the client controls.
"""

from copy import deepcopy
from importlib.util import find_spec
from io import BytesIO, StringIO
import json
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from examples.approach2_model_pairs import (
    CONFIG, METHODS, MIXED, N_SAMPLES, SAME, example_inputs, run_example,
)
from ivivc_core import summarize_draws


class ModelPairExampleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.output = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.output.cleanup)
        cls.directory = Path(cls.output.name)
        cls.analysis, cls.ensembles = run_example(cls.directory)

    def test_real_fits_and_all_methods_recover_the_worked_example(self):
        self.assertEqual(list(self.analysis.model_results), [SAME, MIXED])
        self.assertFalse(self.analysis.errors)
        self.assertFalse(self.ensembles.errors)
        same, mixed = self.analysis[SAME], self.analysis[MIXED]
        self.assertIs(same.in_vitro_fit, mixed.in_vitro_fit)
        self.assertEqual((mixed.in_vitro_fit.n_parameters, mixed.in_vivo_fit.n_parameters), (1, 3))
        np.testing.assert_allclose(mixed.in_vitro_fit.parameter_vector, [-.1], rtol=1e-5)
        np.testing.assert_allclose(mixed.in_vivo_fit.parameter_vector, [.9, -.0025, 2.], rtol=1e-5)
        self.assertLess(mixed.in_vivo_fit.fit_metrics['rmse'], same.in_vivo_fit.fit_metrics['rmse'])
        self.assertEqual(set(self.ensembles.results), {
            key + ':' + method for key in (SAME, MIXED) for method in METHODS
        })
        _, prediction = example_inputs()
        time, response = prediction['time'].to_numpy(), prediction['response'].to_numpy()
        expected = {
            'value_ratio': (time, response * .9 * np.exp(-(time / 20.) ** 2 + .1 * time)),
            'tau_ratio': (time * np.sqrt(np.pi), response),
            'observed_response_inverse': (20. * np.sqrt(np.log(.9 / response)), response),
        }
        for method, (expected_time, expected_response) in expected.items():
            with self.subTest(method=method):
                ensemble = self.ensembles[MIXED + ':' + method]
                self.assertTrue(ensemble.central.available)
                self.assertEqual(ensemble.n_draws, N_SAMPLES)
                self.assertGreater(ensemble.n_valid_draws, 0)
                np.testing.assert_allclose(ensemble.central.in_vivo_time, expected_time, rtol=1e-5)
                np.testing.assert_allclose(ensemble.central.in_vivo_value, expected_response, rtol=1e-5)

    def test_uploads_csv_outputs_and_json_preserve_identity_values_and_assumptions(self):
        calibration, prediction = example_inputs()
        pd.testing.assert_frame_equal(pd.read_csv(self.directory / 'calibration.csv'), calibration)
        pd.testing.assert_frame_equal(pd.read_csv(self.directory / 'prediction.csv'), prediction)
        self.assertFalse(np.array_equal(calibration.iloc[:, 0], calibration.iloc[:, 2]))
        parameters = pd.read_csv(self.directory / 'fit_parameters.csv')
        self.assertEqual(len(parameters), 6)
        self.assertEqual(set(parameters['model_key']), {SAME, MIXED})
        rows = pd.read_csv(self.directory / 'predictions.csv')
        self.assertEqual(len(rows), 18)
        for key, ensemble in self.ensembles.results.items():
            model_key, method = key.rsplit(':', 1)
            pair = self.analysis[model_key].model_pair
            selected = rows[(rows['model_key'] == model_key) & (rows['method'] == method)]
            self.assertEqual(selected['in_vitro_model'].tolist(), [pair.in_vitro_model] * 3)
            self.assertEqual(selected['in_vivo_model'].tolist(), [pair.in_vivo_model] * 3)
            self.assertTrue(selected['available'].all())
            np.testing.assert_allclose(selected['predicted_in_vivo_time'], ensemble.central.in_vivo_time)
            np.testing.assert_allclose(selected['predicted_in_vivo_response'], ensemble.central.in_vivo_value)
            for axis, draws in (('time', ensemble.time_draws), ('response', ensemble.value_draws)):
                bounds = summarize_draws(draws[ensemble.valid_draws])
                np.testing.assert_allclose(selected[axis + '_lower_95'], bounds.lower)
                np.testing.assert_allclose(selected[axis + '_upper_95'], bounds.upper)
                np.testing.assert_array_equal(selected['valid_' + axis + '_draws'], bounds.valid_counts)
        summary = json.loads((self.directory / 'summary.json').read_text())
        self.assertEqual(summary['analysis_config'], CONFIG)
        self.assertEqual(summary['prediction_api'], 'generate_trajectory_ensembles')
        self.assertEqual(summary['prediction_methods'], list(METHODS))
        self.assertFalse(summary['calibration']['noise_added'])
        for name in ('supplied_measurement_uncertainty', 'future_observation_variability',
                     'model_choice_uncertainty'):
            self.assertFalse(summary['intervals'][name])
        self.assertIn('nearly zero', summary['intervals']['note'])


APP_AVAILABLE = all(find_spec(name) is not None for name in
                    ('flask', 'jinja2', 'plotly', 'uncertainties', 'docx', 'openpyxl'))


@unittest.skipUnless(APP_AVAILABLE, 'requires the declared application dependencies')
class ModelPairFullWorkflowTests(unittest.TestCase):
    def test_pair_controls_to_comparisons_csv_excel_and_selected_word_reports(self):
        import app as app_module
        import cli
        from docx import Document
        from openpyxl import load_workbook
        from models import models
        from utilities.model_display import model_pair_export_filename

        calibration, prediction = example_inputs()
        data = {
            'file': (BytesIO(calibration.to_csv(index=False).encode()), 'calibration.csv'),
            'prediction_file': (BytesIO(prediction.to_csv(index=False).encode()), 'prediction.csv'),
            'models': [SAME], 'approaches': ['approach2'], 'metrics': ['rmse', 'aicc'],
            'approach2_in_vitro_model': ['exponential_normalized'],
            'approach2_in_vivo_model': ['stretched_exponential'],
            'interpolation': ['none'],
            **{key: str(value) for key, value in CONFIG.items()},
        }
        with patch.dict(app_module.app.config, TESTING=True):
            client = app_module.app.test_client()
            # Observe the actual render context while still rendering the template.
            with patch.object(app_module, 'render_template', wraps=app_module.render_template) as rendered:
                response = client.post('/', data=data, content_type='multipart/form-data')
            self.assertEqual(response.status_code, 200)
            self.assertEqual(rendered.call_args.args[0], 'results.html')
            context = rendered.call_args.kwargs
            results = context['results']
            self.assertEqual(list(results), [SAME, MIXED])
            for result in results.values():
                self.assertNotIn('error', result)
            self.assertEqual([len(parameters) for parameters in results[MIXED]['params']], [1, 3])

            # One shared in vitro component and two in vivo components.
            comparison = pd.read_html(StringIO(context['comparisons']['approach2']))[0]
            self.assertEqual(len(comparison), 3)
            evidence = context['evidence_tables']['approach2']
            self.assertEqual(len(evidence['combined']['rows']), 2)
            self.assertEqual(len(evidence['in_vivo']['rows']), 2)
            self.assertEqual(evidence['in_vitro']['rows'], [])
            combined, vitro, vivo = context['evidence_lookup'][MIXED]['rows']
            self.assertEqual((combined['k'], vitro['k'], vivo['k']), (4, 1, 3))
            self.assertAlmostEqual(combined['aicc'], vitro['aicc'] + vivo['aicc'])

            csv_rows = [row for key, result in results.items() for row in
                        cli.rows_from_result('calibration.csv', None, None, key, result)]
            csv = pd.read_csv(StringIO(pd.DataFrame(csv_rows).to_csv(index=False)))
            mixed_csv = csv[csv['model_key'] == MIXED]
            self.assertEqual(mixed_csv['component_model'].tolist(),
                             ['exponential_normalized', 'stretched_exponential'])
            np.testing.assert_allclose(mixed_csv['tau_nominal'], [10., 10. * np.sqrt(np.pi)], rtol=1e-5)

            html = response.get_data(as_text=True)
            ids = set(re.findall(r'\bid="([^"]+)"', html))
            payload = re.search(r'<script type="application/json" id="structured-report-sections">(.*?)</script>',
                                html, flags=re.DOTALL)
            self.assertIsNotNone(payload)
            reports = json.loads(payload.group(1))
            options = context['final_model_options']
            self.assertEqual({(option['model_key'], option['method_id']) for option in options},
                             {(key, method) for key in (SAME, MIXED) for method in METHODS})
            self.assertEqual(len(options), 6)
            download_names = set()
            export_cases = {(SAME, 'value_ratio'), (MIXED, 'tau_ratio'),
                            (MIXED, 'observed_response_inverse')}
            for option in options:
                with self.subTest(model=option['model_key'], method=option['method_id']):
                    sections = deepcopy(reports[option['id']])
                    images = [section for section in sections if section['type'] == 'image']
                    self.assertTrue(images)
                    self.assertTrue(all(image['source_id'] in ids for image in images))
                    if option['model_key'] == MIXED:
                        self.assertEqual([section['latex'] for section in sections if section['type'] == 'equation'],
                                         [models['exponential_normalized']['latex_equation'],
                                          models['stretched_exponential']['latex_equation']])
                        identity = next(section for section in sections
                                        if section.get('title') == 'Selected model pair and prediction method')
                        self.assertEqual(dict(identity['rows'][1:])['Selection key'], MIXED)
                        self.assertEqual(dict(identity['rows'][1:])['Prediction method'], option['method_id'])

                    table = next(section for section in sections
                                 if section.get('title') == 'Predictions and displayed uncertainty bounds')
                    token = option['model_key'].partition(':')[2]
                    records = context['prediction_results']['approach2'][token]['prediction_tables'][option['method_id']]
                    column = ('predicted_in_vivo_value' if option['method_id'] == 'value_ratio'
                              else 'predicted_in_vivo_time')
                    self.assertEqual(len(table['rows']), len(prediction) + 1)
                    np.testing.assert_allclose([float(row[3]) for row in table['rows'][1:]],
                                               [row[column] for row in records], rtol=5e-6)
                    self.assertEqual(reports[option['id']], context['final_report_sections'][option['id']])
                    # Routing/content are checked for all selections above;
                    # format serialization is not a model-by-method cross-product.
                    if (option['model_key'], option['method_id']) not in export_cases:
                        continue
                    basename = model_pair_export_filename(option['model_key'], 'prediction-' + option['method_id'])
                    basename = basename or 'same-model-' + option['method_id']
                    excel = client.post('/download_table_excel', json={
                        'title': option['label'], 'filename': basename + '.xlsx',
                        'headers': table['rows'][0], 'rows': table['rows'][1:],
                    })
                    self.assertEqual(excel.status_code, 200)
                    workbook = load_workbook(BytesIO(excel.data))
                    self.assertEqual(workbook.properties.title, option['label'])
                    cells = list(workbook.active.values)
                    self.assertEqual(list(cells[0]), table['rows'][0])
                    np.testing.assert_allclose([row[3] for row in cells[1:]],
                                               [float(row[3]) for row in table['rows'][1:]])

                    rationale = 'Model selection rationale: Worked example, ' + option['label']
                    next(section for section in sections
                         if section.get('detail_key') == 'selection_rationale')['text'] = rationale
                    word = client.post('/download_word_report', json={
                        'report_label': option['label'],
                        'report_filename': option.get('report_filename') or basename,
                        'analysis_timestamp': context['report_analysis_timestamp'],
                        'sections': sections,
                        # This HTTP check does not capture browser plot images.
                        'image_export_summary': {'total': len(images), 'exported': 0},
                    })
                    self.assertEqual(word.status_code, 200)
                    self.assertNotIn(word.headers['Content-Disposition'], download_names)
                    download_names.add(word.headers['Content-Disposition'])
                    document = Document(BytesIO(word.data))
                    text = '\n'.join(paragraph.text for paragraph in document.paragraphs)
                    self.assertIn(rationale, text)
                    self.assertIn('Report export incomplete.', text)
                    exported_table = next(item for item in document.tables
                                          if [cell.text for cell in item.rows[0].cells] == table['rows'][0])
                    self.assertEqual([[cell.text for cell in row.cells] for row in exported_table.rows],
                                     table['rows'])
            self.assertEqual(len(download_names), len(export_cases))


if __name__ == '__main__':
    unittest.main()
