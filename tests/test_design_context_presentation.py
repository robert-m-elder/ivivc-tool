"""Concise context remains visible while complete records can be expanded."""
from copy import deepcopy
from pathlib import Path
import json
import pickle
import unittest

from utilities.design_planning import run_measured_planning
from utilities.design_planning_results import present_planning_result
from utilities.design_calibration_results import present_calibration_result
from utilities.design_combined_results import present_combined_result
from test_design_planning import source, settings
from test_design_calibration import run as calibration_run
from test_design_combined import run as combined_run, course
from test_design_combined_presentation import ResultTree

try:
    from jinja2 import Environment, FileSystemLoader, StrictUndefined
except ImportError:
    Environment = None


def closed_ancestors(node):
    return [ancestor for ancestor in node['ancestors']
            if ancestor['tag'] == 'details' and 'open' not in ancestor['attrs']]


@unittest.skipIf(Environment is None, 'Context rendering checks require Jinja2.')
class ConciseResultContext(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        planning = run_measured_planning(source(), settings(
            min_times='3', max_times='3', n_simulations='2', reference_draws='4'))
        cls.contexts = {
            'planning': present_planning_result(planning),
            'calibration': present_calibration_result(calibration_run()),
            'combined': present_combined_result(combined_run(in_vivo_source=course())),
        }
        cls.environment = Environment(loader=FileSystemLoader(Path(__file__).parents[1] / 'templates'),
                                      autoescape=True, undefined=StrictUndefined)

    def render(self, task, context):
        return ResultTree(self.environment.get_template(f'design/_{task}_results.html').render(**context))

    def test_each_summary_is_visible_and_immediately_followed_by_closed_complete_settings(self):
        for task, original in self.contexts.items():
            with self.subTest(task=task):
                context = deepcopy(original)
                context['warnings'].append('Concerning result <warning>')
                tree = self.render(task, context)
                visible, = tree.marked('data-design-result-context')
                complete, = tree.marked('data-design-complete-settings')
                self.assertFalse(closed_ancestors(visible))
                self.assertNotIn('open', complete['attrs'])
                parent = visible['ancestors'][-1]
                self.assertIs(parent, complete['ancestors'][-1])
                siblings = [node for node in tree.nodes if node['ancestors'] and node['ancestors'][-1] is parent]
                self.assertIs(siblings[siblings.index(visible) + 1], complete)
                for paragraph in context['result_context']['narrative'] + context['result_context']['interpretation']:
                    self.assertIn(paragraph, visible['text'])
                self.assertIn(context['result_context']['calculation'], visible['text'])
                for label, value in context['settings_rows']:
                    self.assertIn(label, complete['text'])
                    self.assertIn(str(value), complete['text'])
                models, = tree.marked('data-design-model-equations')
                self.assertIn(complete, models['ancestors'])
                for model in context['model_descriptions']:
                    self.assertIn(model['role'], models['text'])
                    self.assertIn(model['model_name'], models['text'])
                warning, = [node for node in tree.nodes if node['tag'] == 'li' and node['text'] == 'Concerning result <warning>']
                self.assertEqual(bool(closed_ancestors(warning)), task == 'combined')
                self.assertFalse(any(node['tag'] == 'warning' for node in tree.nodes))
                identifiers = [node['attrs']['id'] for node in tree.nodes if 'id' in node['attrs']]
                self.assertEqual(len(identifiers), len(set(identifiers)))
                # The old settings navigation target remains a native disclosure
                # summary and is reachable by keyboard without scripting.
                key = 'combined-summary-heading' if task == 'combined' else task + '-settings-heading'
                target = tree.by_id(key)
                self.assertEqual(target['tag'], 'summary')
                self.assertIs(target['ancestors'][-1], complete)
                self.assertNotEqual(target['attrs'].get('tabindex'), '-1')

    def test_planning_timing_exceptions_stay_visible_when_technical_details_are_closed(self):
        context = deepcopy(self.contexts['planning'])
        # Timing exceptions need not occur in the generic warnings list.
        context['warnings'] = []
        context['timing']['overview'] = dict(requirements_text='Timing rule', availability_text='Incomplete',
            exceptions=[dict(label='Search limit', message='Feasibility remains undetermined')])
        tree = self.render('planning', context)
        exception, = [node for node in tree.nodes if node['tag'] == 'li' and 'Feasibility remains undetermined' in node['text']]
        self.assertFalse(closed_ancestors(exception))
        details, = tree.marked('data-design-interpretation-details')
        self.assertNotIn('open', details['attrs'])

    def test_result_data_and_selection_payloads_are_unchanged_by_rendering(self):
        for task, context in self.contexts.items():
            with self.subTest(task=task):
                before = pickle.dumps(context)
                tree = self.render(task, context)
                self.assertEqual(pickle.dumps(context), before)
                if task == 'combined':
                    controls = tree.marked('data-combined-inspection-select')
                    self.assertEqual([node['attrs']['data-combined-inspection-select'] for node in controls],
                                     [row['id'] for row in context['comparison_overview']['candidates']])
                    inspection, = tree.marked('data-combined-comparison-data')
                    self.assertEqual(json.loads(inspection['text']), context['comparison_overview'])
                    support, = tree.marked('data-combined-supporting')
                    complete, = tree.marked('data-design-complete-settings')
                    self.assertNotIn(support, complete['ancestors'])


if __name__ == '__main__':
    unittest.main()
