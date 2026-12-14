"""Central-relation and across-study values survive the real result renderers."""
from pathlib import Path
import json
import pickle
import unittest
from unittest.mock import patch

import numpy as np

from utilities.design_calibration_results import present_calibration_result
from utilities.design_combined_results import present_combined_result
from test_design_calibration import run as calibration_run, settings as calibration_settings
from test_design_combined import course, ivivc_form, run as combined_run
from test_design_combined_presentation import ResultTree

try:
    from jinja2 import Environment, FileSystemLoader, StrictUndefined
except ImportError:
    Environment = None


def retained_values(result, task):
    """Snapshot scientific values independently of unpicklable fit internals."""
    values = [pickle.dumps(result.settings), pickle.dumps(result.comparison.summaries)]
    for reference in result.references.values():
        if reference is not None:
            values.extend(np.asarray(getattr(reference, attribute)).tobytes()
                          for attribute in ('time_grid', 'value_draws', 'central_curve',
                                            'draw_weights', 'valid_draws'))
    for candidate in result.comparison.results.values():
        simulated = candidate.ivivc if task == 'combined' else candidate
        for truth in simulated.truth.values():
            values.append(np.asarray(truth).tobytes())
        for assessment in simulated.assessments:
            values.append(bool(assessment.fit_available))
            for output in ('relationship', 'prediction'):
                evaluation = getattr(assessment, output)
                if evaluation is not None:
                    values.extend(np.asarray(getattr(evaluation, attribute)).tobytes()
                                  for attribute in ('coordinate', 'estimate', 'lower', 'upper',
                                                    'point_available', 'interval_available'))
    return values


@unittest.skipIf(Environment is None, 'Production-template checks require Jinja2.')
class IVIVCPresentation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = {}
        for approach in ('approach1', 'approach2'):
            calibration = {} if approach == 'approach2' else dict(
                cal_approach='approach1', cal_model='linear', cal_method='time_mapping')
            combined = dict(combined_in_vitro_source='existing')
            if approach == 'approach1':
                combined.update(combined_approach='approach1', combined_model='linear',
                                combined_method='time_mapping')
            cls.results['calibration', approach] = calibration_run(calibration_settings(**calibration))
            cls.results['combined', approach] = combined_run(ivivc_form(**combined),
                in_vivo_source=course(), existing_in_vitro=course(rate=.2))
        cls.unavailable = {
            'calibration': calibration_run(calibration_settings(cal_in_vitro_source='none')),
            'combined': combined_run(ivivc_form(), in_vivo_source=course(),
                                     existing_in_vitro=course(rate=.2)),
        }
        cls.environment = Environment(
            loader=FileSystemLoader(Path(__file__).parents[1] / 'templates'),
            autoescape=True, undefined=StrictUndefined)

    def present(self, result, task):
        before = retained_values(result, task)
        presenter = present_combined_result if task == 'combined' else present_calibration_result
        with patch('study_design_core.calibration_assessment.assess_ivivc_calibration',
                   side_effect=AssertionError('Presentation must not refit the IVIVC.')), \
             patch('study_design_core.curve_recovery.fit_model_once',
                   side_effect=AssertionError('Presentation must not fit response curves.')), \
             patch('numpy.random.default_rng',
                   side_effect=AssertionError('Presentation must not sample new studies.')):
            context = presenter(result)
        self.assertEqual(retained_values(result, task), before)
        tree = ResultTree(self.environment.get_template(f'design/_{task}_results.html').render(**context))
        return context, tree

    @staticmethod
    def relationship(context, task):
        if task == 'calibration':
            return context['calibration_inspection']['outputs']['relationship']['views']['native']['central_reference']
        return next(output for output in context['output_sections']
                    if output['key'] == 'relationship')['central_reference']

    def test_actual_prepared_references_supply_the_native_relation_without_new_fits_or_draws(self):
        for (task, approach), result in self.results.items():
            with self.subTest(task=task, approach=approach):
                context, _ = self.present(result, task)
                reference = self.relationship(context, task)
                self.assertTrue(reference['available'])
                self.assertEqual(reference['source'], 'central_generating_reference')
                json.dumps(reference, allow_nan=False)
                pairs = np.asarray([(x, y) for x, y in zip(reference['x'], reference['y'])
                                    if x is not None and y is not None])
                self.assertGreater(len(pairs), 0)
                vitro = result.references['in_vitro'].evaluate_central(pairs[:, 0])
                if approach == 'approach2':
                    vivo = result.references['in_vivo'].evaluate_central(pairs[:, 0])
                    np.testing.assert_allclose(pairs[:, 1], vivo / vitro)
                else:
                    vivo = result.references['in_vivo'].evaluate_central(pairs[:, 1])
                    np.testing.assert_allclose(vivo, vitro, rtol=1e-8, atol=1e-8)
                if task == 'combined':
                    output = next(item for item in context['output_sections'] if item['key'] == 'relationship')
                    traces = output['figure']['data']
                    central, = [trace for trace in traces
                                if trace['meta'].get('component') == 'central_relation']
                    self.assertEqual(central['meta']['role'], 'reference')
                    self.assertFalse(central['connectgaps'])
                    self.assertEqual(central['line']['dash'], 'dash')
                    self.assertIs(traces[-1], central)
                    self.assertGreater(central['line']['width'], max(
                        trace['line']['width'] for trace in traces
                        if trace['meta'].get('component') == 'median'))
                    fallback, = [line for line in output['plot']['series']
                                 if line['meta'].get('component') == 'central_relation']
                    self.assertEqual(fallback['width'], central['line']['width'])
                    self.assertIn(output['quantity_label'], central['hovertemplate'])
                    self.assertLess(len(output['figure']['layout']['yaxis']['title']['text']),
                                    len(output['quantity_label']))
                    np.testing.assert_allclose([(x, y) for x, y in zip(central['x'], central['y'])
                                                if x is not None and y is not None], pairs)
                    json.dumps(output['figure'], allow_nan=False)

    def test_server_rendered_tables_retain_reference_values_and_candidate_ranges_for_both_approaches(self):
        for (task, approach), result in self.results.items():
            with self.subTest(task=task, approach=approach):
                context, tree = self.present(result, task)
                central, = tree.marked('data-ivivc-central-reference-values')
                reference = self.relationship(context, task)
                for x, y in zip(reference['x'], reference['y']):
                    if x is not None and y is not None:
                        self.assertIn(f'{x:.6g}', central['text'])
                        self.assertIn(f'{y:.6g}', central['text'])
                cells = [node for node in tree.nodes if node['tag'] == 'td']
                for output in context['output_sections']:
                    for candidate in output['candidates']:
                        for point in candidate['points']:
                            self.assertLessEqual(point['estimate_count'], candidate['n_simulations'])
                            self.assertTrue(any(cell['text'].strip() == point['estimate_median']
                                                for cell in cells))
                            value = point['estimate_range'] if point['estimate_count'] >= 2 else '—'
                            count = f"{point['estimate_count']} / {candidate['n_simulations']}"
                            self.assertTrue(any(value in cell['text'] and count in cell['text']
                                                for cell in cells))

    def test_missing_reference_keeps_candidate_estimates_and_explicit_unavailability(self):
        for task, result in self.unavailable.items():
            with self.subTest(task=task):
                context, tree = self.present(result, task)
                reference = self.relationship(context, task)
                self.assertFalse(reference['available'])
                self.assertTrue(reference['message'])
                self.assertTrue(all(value is None for value in reference['y']))
                self.assertFalse(tree.marked('data-ivivc-central-reference-values'))
                self.assertTrue(any(reference['message'] in node['text']
                                    for node in tree.marked('data-ivivc-central-reference-status')))
                if task == 'combined':
                    output = next(item for item in context['output_sections'] if item['key'] == 'relationship')
                    self.assertTrue(any(trace['meta'].get('component') == 'median'
                                        for trace in output['figure']['data']))
                    self.assertFalse(any(trace['meta'].get('component') == 'central_relation'
                                         for trace in output['figure']['data']))
                else:
                    candidates = context['calibration_inspection']['outputs']['relationship']['candidates']
                    self.assertTrue(any(value is not None for candidate in candidates
                                        for value in candidate['views']['native']['y']))


if __name__ == '__main__':
    unittest.main()
