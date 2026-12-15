"""Fitted references retain prediction provenance, model roles, and plot domains."""
from copy import deepcopy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from ivivc_core import get_model_spec
from utilities.design_combined_results import _combined_sources, present_combined_result
from utilities.design_planning_results import _number
from utilities.design_result_details import build_result_details
from test_design_combined import course, run
from test_design_combined_presentation import ResultTree
from test_design_combined_references import source_form
from test_design_reference_sources import courses

try:
    from jinja2 import Environment, FileSystemLoader, StrictUndefined
except ImportError:
    Environment = None


class CombinedModelReferencePresentation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        vitro, vivo, target = courses()
        cls.inputs = dict(reference_in_vitro=vitro, reference_in_vivo=vivo,
                          reference_prediction=target)
        cls.values = source_form('ivivc', combined_in_vivo_model='exponential',
            combined_reference_ivivc_in_vivo_model='exponential_normalized')
        cls.within = run(cls.values, **cls.inputs)
        cls.extended = run(dict(cls.values, combined_in_vivo_allow_extrapolation='on',
            combined_reference_last_time='24', combined_candidate_0_in_vivo_times='0,8,24'),
            **cls.inputs)

    def test_original_prediction_and_final_reference_keep_separate_native_domains(self):
        for result in (self.within, self.extended):
            with self.subTest(extended=result is self.extended):
                preview, = _combined_sources(result)
                source = result.source_details['in_vivo']['reference_source']
                natural = source['ivivc_prediction_reference']
                fitted = result.references['in_vivo']
                original, = [trace for trace in preview['figure']['data']
                             if trace.get('meta', {}).get('role') == 'ivivc_prediction']
                np.testing.assert_array_equal(original['x'], natural.time_grid)
                np.testing.assert_array_equal(original['y'], natural.central_curve)
                self.assertEqual(original['mode'], 'lines')
                self.assertNotIn('observations', original['name'].lower())
                central, = [trace for trace in preview['figure']['data']
                            if trace['legendgroup'] == 'reference' and trace.get('showlegend')]
                np.testing.assert_array_equal(central['x'], fitted.time_grid)
                np.testing.assert_array_equal(central['y'], fitted.central_curve)
                self.assertTrue(any(line['label'] == original['name']
                                    for line in preview['plot']['series']))
                self.assertEqual(preview['model_reference']['extrapolated'], result is self.extended)
                self.assertEqual(preview['model_reference']['allow_extrapolation'], result is self.extended)
                self.assertEqual(preview['model'], 'exponential')
                self.assertEqual(preview['model_label'], get_model_spec('exponential').display_name)
                json.dumps(preview['figure'], allow_nan=False)

    def test_fitted_reference_role_equation_and_settings_stay_separate_from_other_models(self):
        result = self.extended
        context = build_result_details(result, 'combined')
        models = {row['role']: row for row in context['model_descriptions']}
        reference = models['In vivo fitted generating-reference model']
        self.assertEqual(reference['model_name'], 'exponential')
        self.assertEqual(reference['equation'], get_model_spec('exponential').latex_equation)
        self.assertEqual(models['In vivo independent recovery model']['model_name'], 'exponential_normalized')
        self.assertEqual(models['Generating-reference IVIVC — in vivo model']['model_name'],
                         'exponential_normalized')
        rows = dict(row for group in context['settings_groups'] for row in group['rows'])
        self.assertEqual(rows['Fitted reference assessment time range'], '0, 24')
        self.assertEqual(rows['Fitted reference extrapolation allowed'], 'Yes')
        self.assertEqual(rows['Fitted reference extrapolation used'], 'Yes')
        self.assertEqual(rows['Original IVIVC prediction time range'],
                         ', '.join(f'{value:.8g}' for value in result.source_details['in_vivo'][
                             'reference_source']['reference_model_fit_range']))

    def test_predicted_points_keep_the_original_coordinates_without_extrapolated_markers(self):
        for result in (self.within, self.extended):
            with self.subTest(extended=result is self.extended):
                preview, = _combined_sources(result)
                natural = result.source_details['in_vivo']['reference_source']['ivivc_prediction_reference']
                points = natural.metadata['ivivc_prediction_points']
                trace, = [trace for trace in preview['figure']['data']
                          if trace.get('meta', {}).get('role') == 'ivivc_prediction_points']
                np.testing.assert_array_equal(trace['x'], points['time'])
                np.testing.assert_array_equal(trace['y'], points['value'])
                np.testing.assert_array_equal(trace['x'], self.inputs['reference_prediction'].time)
                self.assertEqual(len(trace['x']), len(self.inputs['reference_prediction'].time))
                self.assertEqual(trace['mode'], 'markers')
                original, = [line for line in preview['figure']['data']
                             if line.get('meta', {}).get('role') == 'ivivc_prediction']
                self.assertNotEqual(trace['legendgroup'], original['legendgroup'])
                self.assertIn('%{x', trace['hovertemplate'])
                self.assertIn('%{y', trace['hovertemplate'])
                self.assertNotIn('error_y', trace)
                static, = [line for line in preview['plot']['series']
                           if line.get('meta', {}).get('role') == 'ivivc_prediction_points']
                self.assertFalse(static['join'])
                self.assertEqual(len(static['circles']), len(points['time']))
                if result is self.extended:
                    self.assertLess(max(trace['x']), result.references['in_vivo'].time_grid[-1])
                json.dumps(preview['figure'], allow_nan=False)

    def test_prediction_markers_preserve_repeats_and_skip_nonfinite_pairs_without_refitting(self):
        result = deepcopy(self.extended)
        source = result.source_details['in_vivo']['reference_source']
        points = dict(time=np.array([0., 0., 2.375, np.nan, 6.1, 99.]),
                      value=np.array([.9, .8, .4, .3, np.inf, 0.]))
        source['ivivc_prediction_reference'].metadata['ivivc_prediction_points'] = points
        before = {key: value.copy() for key, value in points.items()}
        with patch('study_design_core.information.fit_model_once',
                   side_effect=AssertionError('Presentation must not fit.')), \
             patch('study_design_core.ivivc_reference.generate_trajectory_ensembles',
                   side_effect=AssertionError('Presentation must not draw trajectories.')):
            preview, = _combined_sources(result)
        trace, = [trace for trace in preview['figure']['data']
                  if trace.get('meta', {}).get('role') == 'ivivc_prediction_points']
        self.assertEqual(trace['x'], [0., 0., 2.375, None, None, 99.])
        self.assertEqual(trace['y'], [.9, .8, .4, None, None, 0.])
        static, = [line for line in preview['plot']['series']
                   if line.get('meta', {}).get('role') == 'ivivc_prediction_points']
        self.assertEqual(len(static['circles']), 4)
        for name, value in points.items():
            np.testing.assert_array_equal(value, before[name])
        json.dumps(preview['figure'], allow_nan=False)

    def test_missing_original_points_do_not_turn_reference_grid_knots_into_markers(self):
        result = deepcopy(self.within)
        prediction = result.source_details['in_vivo']['reference_source']['ivivc_prediction_reference']
        del prediction.metadata['ivivc_prediction_points']
        preview, = _combined_sources(result)
        self.assertFalse(any(trace.get('meta', {}).get('role') == 'ivivc_prediction_points'
                             for trace in preview['figure']['data']))
        original, = [trace for trace in preview['figure']['data']
                     if trace.get('meta', {}).get('role') == 'ivivc_prediction']
        np.testing.assert_array_equal(original['x'], prediction.time_grid)

    def test_report_reads_fit_counts_weights_and_central_parameters_without_refitting(self):
        result = deepcopy(self.extended)
        source = result.source_details['in_vivo']['reference_source']
        # Distinct retained counts verify formatting does not infer fit success
        # or weight from the final curve or number of source parameters.
        source['reference_model_fit_summary'] = dict(requested_draws=4, successful_draws=3,
                                                     failed_draws=1, lost_weight=.25)
        arrays = [result.references['in_vivo'].value_draws,
                  result.references['in_vivo'].draw_weights,
                  source['ivivc_prediction_reference'].value_draws]
        before = [array.copy() for array in arrays]
        with patch('study_design_core.information.fit_model_once',
                   side_effect=AssertionError('Presentation must not fit.')):
            preview, = _combined_sources(result)
        model = preview['model_reference']
        self.assertEqual((model['requested'], model['successful'], model['failed'], model['lost_weight']),
                         (4, 3, 1, '25%'))
        expected = source['reference_model_ensemble'].central_parameter_mapping
        self.assertEqual(model['parameters'],
                         [dict(name=name, value=_number(value)) for name, value in expected.items()])
        self.assertEqual(preview['diagnostics'], [])
        for chart in preview['source_charts']:
            if chart['diagnostics'][0]['label'] == 'Target in vitro':
                self.assertIsNone(chart['diagnostics'][0]['rmse'])
        for actual, expected_array in zip(arrays, before):
            np.testing.assert_array_equal(actual, expected_array)

    def test_reweighted_reference_keeps_updated_band_and_original_prediction(self):
        result = run(dict(self.values, combined_in_vivo_mode='additions',
                         combined_in_vivo_reference_update='reweight_prior'),
                     existing_in_vivo=course(time=(0., 4.)), **self.inputs)
        before = result.references['in_vivo'].draw_weights.copy()
        preview, = _combined_sources(result)
        names = {trace['name'] for trace in preview['figure']['data']}
        self.assertIn('Updated generating reference', names)
        self.assertIn('Original prior reference', names)
        self.assertIn('Original IVIVC prediction', names)
        points = result.source_details['in_vivo']['reference_source']['ivivc_prediction_reference'].metadata[
            'ivivc_prediction_points']
        predicted, = [trace for trace in preview['figure']['data']
                      if trace.get('meta', {}).get('role') == 'ivivc_prediction_points']
        retained, = [trace for trace in preview['figure']['data'] if trace['name'] == 'Retained observations']
        np.testing.assert_array_equal(predicted['x'], points['time'])
        np.testing.assert_array_equal(predicted['y'], points['value'])
        np.testing.assert_array_equal(retained['x'], result.analyzed_existing['in_vivo'].time)
        self.assertNotEqual(predicted['marker']['color'], retained['marker']['color'])
        self.assertTrue(preview['updated'])
        np.testing.assert_array_equal(before, result.references['in_vivo'].draw_weights)

    @unittest.skipIf(Environment is None, 'Jinja2 unavailable')
    def test_expanded_comparison_and_collapsed_fit_details_have_static_fallbacks(self):
        context = present_combined_result(self.extended)
        template = Environment(loader=FileSystemLoader(Path(__file__).parents[1] / 'templates'),
                               autoescape=True, undefined=StrictUndefined).get_template('design/_combined_results.html')
        tree = ResultTree(template.render(**context))
        notes, = tree.marked('data-combined-model-reference')
        self.assertFalse(any(node['tag'] == 'details' for node in notes['ancestors']))
        table, = tree.marked('data-combined-reference-model-parameters')
        details, = tree.marked('data-combined-source-details')
        self.assertIn(details, table['ancestors'])
        self.assertNotIn('open', details['attrs'])
        header = next(node for node in tree.nodes if node['tag'] == 'thead' and table in node['ancestors'])
        self.assertNotIn('Standard error', header['text'])
        fallback, = [node for node in tree.marked('data-design-plot-fallback')
                      if any('data-combined-reference-plots' in parent['attrs']
                             for parent in node['ancestors'])
                      and 'Original IVIVC prediction' in node['text']]
        self.assertTrue(any(node['tag'] == 'svg' and fallback in node['ancestors'] for node in tree.nodes))
        source, = context['source_previews']
        predicted, = [trace for trace in source['figure']['data']
                      if trace.get('meta', {}).get('role') == 'ivivc_prediction_points']
        self.assertIn(predicted['name'], fallback['text'])


if __name__ == '__main__':
    unittest.main()
