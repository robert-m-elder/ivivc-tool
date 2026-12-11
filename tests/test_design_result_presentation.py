"""All task outputs expose registered equations and the active-setting record."""

from copy import deepcopy
from pathlib import Path
import unittest

from utilities.design_planning import run_measured_planning
from utilities.design_planning_results import present_planning_result
from utilities.design_calibration_results import present_calibration_result
from utilities.design_combined_results import present_combined_result
from test_design_planning import settings as planning_settings, source as planning_source
from test_design_calibration import run as calibration_run, settings as calibration_settings
from test_design_combined import course, form, run as combined_run
from test_design_combined_presentation import ResultTree

try:
    from jinja2 import Environment, FileSystemLoader, StrictUndefined
except ImportError:
    Environment = None


@unittest.skipIf(Environment is None, 'Rendered equation and settings checks require Jinja2.')
class DesignResultPresentation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        planning = run_measured_planning(planning_source(), planning_settings(
            min_times='3', max_times='3', n_simulations='2', reference_draws='4'))
        calibration = calibration_run(calibration_settings(
            cal_ivivc_in_vitro_model='exponential_normalized', cal_ivivc_in_vivo_model='exponential'))
        combined = combined_run(form(combined_recover_in_vitro='on',
            combined_in_vitro_mode='prospective', combined_in_vitro_source='file',
            combined_in_vitro_model='linear', combined_in_vitro_recovery_model='exponential_normalized',
            combined_candidate_0_in_vitro_times='0,4,8', combined_candidate_0_in_vitro_replicates='2'),
            in_vivo_source=course(), in_vitro_source=course(rate=.2))
        cls.contexts = {
            'planning': present_planning_result(planning),
            'calibration': present_calibration_result(calibration),
            'combined': present_combined_result(combined),
        }
        cls.environment = Environment(loader=FileSystemLoader(Path(__file__).parents[1] / 'templates'),
                                      autoescape=True, undefined=StrictUndefined)

    def test_each_task_renders_roles_names_keys_equations_and_complementary_settings(self):
        for task, context in self.contexts.items():
            with self.subTest(task=task):
                html = self.environment.get_template(f'design/_{task}_results.html').render(**context)
                tree = ResultTree(html)
                block, = tree.marked('data-design-model-equations')
                for model in context['model_descriptions']:
                    self.assertIn(model['role'], block['text'])
                    self.assertIn(model['model_name'], block['text'])
                    self.assertIn(model['label'], block['text'])
                equations = tree.marked('data-design-model-equation')
                self.assertEqual([node['text'] for node in equations],
                                 [row['equation'] for row in context['model_descriptions'] if row['equation']])
                self.assertTrue(all('hidden' in node['attrs'] for node in equations))
                self.assertTrue(all('hidden' not in node['attrs'] for node in tree.marked('data-design-model-fallback')))
                for group in context['settings_groups']:
                    for label, value in group['rows']:
                        self.assertIn(label, tree.nodes[0]['text'])
                        self.assertIn(str(value), tree.nodes[0]['text'])

    def test_combined_reports_both_source_models_and_distinct_recovery_models(self):
        context = self.contexts['combined']
        models = {row['role']: row['model_name'] for row in context['model_descriptions']}
        self.assertEqual(models['In vitro source model'], 'linear')
        self.assertEqual(models['In vitro independent recovery model'], 'exponential_normalized')
        self.assertEqual(models['In vivo source model'], 'exponential_normalized')
        self.assertEqual(models['In vivo independent recovery model'], 'exponential_normalized')

    def test_unavailable_equation_and_markup_in_descriptions_remain_safe_text(self):
        context = deepcopy(self.contexts['planning'])
        context['model_descriptions'][0].update(label='Model <unexpected-element>', equation='')
        html = self.environment.get_template('design/_planning_results.html').render(**context)
        tree = ResultTree(html)
        self.assertFalse(any(node['tag'] == 'unexpected-element' for node in tree.nodes))
        self.assertIn('Model <unexpected-element>', tree.nodes[0]['text'])
        self.assertEqual(len(tree.marked('data-design-model-equation')),
                         sum(bool(row['equation']) for row in context['model_descriptions']))


if __name__ == '__main__':
    unittest.main()
