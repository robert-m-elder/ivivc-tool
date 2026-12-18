"""Compact comparison headings retain full scientific context in native HTML."""
from copy import deepcopy
from pathlib import Path
import unittest

from utilities.design_combined_results import present_combined_result
from test_design_combined import course, form, run
from test_design_combined_presentation import ResultTree

try:
    from jinja2 import Environment, FileSystemLoader, StrictUndefined
except ImportError:
    Environment = None


@unittest.skipIf(Environment is None, 'Template checks require Jinja2.')
class CombinedCompactLabels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.context = present_combined_result(run(form(), in_vivo_source=course()))
        cls.template = Environment(
            loader=FileSystemLoader(Path(__file__).parents[1] / 'templates'),
            autoescape=True, undefined=StrictUndefined,
        ).get_template('design/_combined_results.html')

    def render(self, context=None):
        return ResultTree(self.template.render(**(self.context if context is None else context)))

    def test_static_header_is_compact_and_full_context_stays_with_selector_and_values(self):
        tree = self.render()
        overview = self.context['comparison_overview']
        metric = next(item for item in overview['metrics']
                      if item['key'] == overview['default_metric_key'])
        header, = tree.marked('data-combined-screening-heading')
        self.assertEqual(header['text'].strip(), 'Selected outcome')
        for attribute in ('title', 'aria-label'):
            self.assertIn(metric['label'], header['attrs'][attribute])
            self.assertIn(metric['quantity_label'], header['attrs'][attribute])
        description, = tree.marked('data-combined-outcome-context')
        self.assertEqual(description['attrs']['id'], 'combined-outcome-context')
        self.assertIn(metric['quantity_label'], description['text'])
        selector = tree.by_id('combined-effort-metric')
        self.assertIn(description['attrs']['id'], selector['attrs']['aria-describedby'].split())
        options = [node for node in tree.nodes if node['tag'] == 'option' and selector in node['ancestors']]
        assessment = next(item for item in overview['assessments'] if metric['key'] in item['metric_keys'])
        shown_metrics = [item for item in overview['metrics'] if item['key'] in assessment['metric_keys']]
        self.assertEqual([node['attrs']['value'] for node in options],
                         [item['key'] for item in shown_metrics])
        self.assertEqual([node['text'] for node in options], [item['short_label'] for item in shown_metrics])
        values = tree.marked('data-combined-screening-value')
        self.assertEqual([node['text'].strip() for node in values],
                         [candidate['metrics'][metric['key']]['display'] for candidate in overview['candidates']])
        for node in values:
            self.assertIn(metric['label'], node['attrs']['title'])
            self.assertIn(metric['quantity_label'], node['attrs']['aria-label'])
        ids = [node['attrs']['id'] for node in tree.nodes if 'id' in node['attrs']]
        self.assertEqual(len(ids), len(set(ids)))

    def test_full_names_and_units_are_escaped_without_losing_their_text(self):
        context = deepcopy(self.context)
        overview = context['comparison_overview']
        metric = next(item for item in overview['metrics']
                      if item['key'] == overview['default_metric_key'])
        metric['label'] = 'In vivo <metric-label> & recovery'
        metric['quantity_label'] = 'Response <scale> & units'
        tree = self.render(context)
        self.assertFalse(any(node['tag'] in ('metric-label', 'scale') for node in tree.nodes))
        header, = tree.marked('data-combined-screening-heading')
        self.assertEqual(header['text'].strip(), 'Selected outcome')
        for attribute in ('title', 'aria-label'):
            self.assertIn(metric['label'], header['attrs'][attribute])
            self.assertIn(metric['quantity_label'], header['attrs'][attribute])
        description, = tree.marked('data-combined-outcome-context')
        self.assertIn(metric['quantity_label'], description['text'])


if __name__ == '__main__':
    unittest.main()
