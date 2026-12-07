"""Verify that selected mixed-pair analysis records survive actual Word export."""

from copy import deepcopy
import json
import unittest

from docx import Document
from docx.oxml.ns import nsmap

from models import approaches
from test_model_pair_report_content import METHODS, mixed_fixture
from utilities.reporting import build_final_model_options
from utilities.report_content import build_report_sections
from utilities.word_report import build_word_report


# Stand-in for captured plot pixels: this tests embedding and captions, not Plotly capture.
PNG = ('data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0l'
       'EQVR42mP8/x8AAwMCAO+aK1cAAAAASUVORK5CYII=')


def export_document(context, key, method):
    options = build_final_model_options(
        context['results'], context['models_registry'], approaches,
        include_prediction_methods=method is not None,
        prediction_results=context['prediction_results'],
    )
    option = next(item for item in options
                  if item['model_key'] == key and item['method_id'] == method)
    sections = build_report_sections(context, option)
    # Browser export adds image data to the completed structured report record.
    exported = deepcopy(sections)
    for item in exported:
        if item['type'] == 'image':
            item['data_url'] = PNG
    payload = {'report_label': option['label'], 'sections': exported,
               'analysis_timestamp': context['analysis_timestamp']}
    json.dumps(payload, allow_nan=False)
    document = Document(build_word_report(payload))
    titles = [item['title'] for item in sections if item['type'] == 'table']
    tables = {title: [[cell.text for cell in row.cells] for row in table.rows]
              for title, table in zip(titles, document.tables)}
    return option, sections, document, tables


class ModelPairWordReportTests(unittest.TestCase):
    def test_representative_response_and_time_reports_preserve_ordered_components(self):
        filenames = set()
        # All six pair/method selections are checked before serialization in
        # test_model_pair_report_content; exercise the Word renderer twice here.
        for reverse, method in ((False, 'value_ratio'), (True, 'observed_response_inverse')):
            suffix = METHODS[method][1]
            with self.subTest(reverse=reverse, method=method):
                context, selected = mixed_fixture(method, reverse=reverse)
                option, sections, document, tables = export_document(
                    context, selected['model_key'], method,
                )
                self.assertNotIn(option['report_filename'], filenames)
                filenames.add(option['report_filename'])
                provenance = dict(tables['Selected model pair and prediction method'][1:])
                self.assertEqual(provenance['Selection key'], selected['model_key'])
                self.assertEqual(provenance['Prediction method'], method)
                for role in ('In vitro', 'In vivo'):
                    name = provenance[role + ' model key']
                    label = provenance[role + ' model']
                    rows = tables[role + ': ' + label + ' parameter estimates'][1:]
                    self.assertEqual([row[0] for row in rows],
                                     ['b'] if name == 'exponential_normalized' else ['a', 'b', 'c'])
                # Two editable model equations remain separate in the Word document.
                equations = document.element.body.xpath('.//m:oMath')
                self.assertEqual(len(equations), 2)
                for index, equation in enumerate(equations):
                    contains_shape = 'c' in ''.join(equation.xpath('.//m:t/text()', namespaces=nsmap))
                    self.assertEqual(contains_shape, index == (0 if reverse else 1))
                expected = {'value_ratio': .25, 'tau_ratio': 2.,
                            'observed_response_inverse': 3.}[method] * (2 if reverse else 1)
                self.assertEqual(tables['Predictions and displayed uncertainty bounds'][1][3],
                                 f'{expected:.6g}')
                prediction_source = 'plot-prediction-' + option['model_dom_id'] + '-' + suffix
                images = [item for item in sections if item['type'] == 'image']
                self.assertEqual(len(document.inline_shapes), len(images))
                self.assertEqual([item['source_id'] for item in images
                                  if item['source_id'].startswith('plot-prediction-')],
                                 [prediction_source])
                captions = [item.text for item in document.paragraphs if item.style.name == 'Caption']
                self.assertTrue(any(option['model_display'] in caption for caption in captions))
                prediction_index = next(index for index, item in enumerate(images)
                                        if item['source_id'] == prediction_source)
                description = document.inline_shapes[prediction_index]._inline.docPr.get('descr')
                self.assertIn(option['model_display'], description)

    def test_fit_only_word_report_keeps_both_models_without_prediction_outputs(self):
        context, selected = mixed_fixture()
        _, _, document, tables = export_document(context, selected['model_key'], None)
        provenance = dict(tables['Selected model pair and prediction method'][1:])
        self.assertEqual(provenance['Prediction method'], 'None (calibration fitting only)')
        self.assertEqual(len(document.element.body.xpath('.//m:oMath')), 2)
        self.assertEqual(sum(title.endswith('parameter estimates') for title in tables), 2)
        self.assertNotIn('Predictions and displayed uncertainty bounds', tables)
        paragraphs = '\n'.join(paragraph.text for paragraph in document.paragraphs)
        self.assertIn('No prediction dataset was supplied.', paragraphs)


if __name__ == '__main__':
    unittest.main()
