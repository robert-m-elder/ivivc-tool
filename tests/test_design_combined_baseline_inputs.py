"""Time-zero defaults have their own accessible controls and preserve user times."""
from pathlib import Path
import unittest

from test_design_navigation_markup import ShellElements

try:
    from jinja2 import Environment, FileSystemLoader, StrictUndefined
except ImportError:
    Environment = None


@unittest.skipIf(Environment is None, 'Template checks require Jinja2.')
class CombinedBaselineInputs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        environment = Environment(loader=FileSystemLoader(Path(__file__).parents[1] / 'templates'),
                                  autoescape=True, undefined=StrictUndefined)
        environment.globals['url_for'] = lambda endpoint, **values: '/' + endpoint
        cls.page = ShellElements()
        cls.page.feed(environment.get_template('design/_combined_inputs.html').module.combined_candidates(100))

    def test_time_zero_policy_is_separate_from_required_and_milestone_times(self):
        elements = self.page.elements
        for side in ('in_vitro', 'in_vivo'):
            prefix = 'combined_' + side + '_'
            fields = {attrs.get('id'): (tag, attrs, ancestors)
                      for tag, attrs, ancestors in elements if attrs.get('id')}
            tag, policy, ancestors = fields[prefix + 'include_zero']
            self.assertEqual(tag, 'select')
            self.assertEqual(policy['name'], prefix + 'include_zero')
            self.assertTrue(any(attrs.get('data-combined-zero-time') == side for _, attrs in ancestors))
            options = [attrs for tag, attrs, parents in elements if tag == 'option' and
                       any(parent.get('id') == prefix + 'include_zero' for _, parent in parents)]
            self.assertEqual([row['value'] for row in options], ['on', 'off'])
            self.assertEqual([row['value'] for row in options if 'selected' in row], ['on'])
            self.assertEqual(fields[prefix + 'fixed_times'][1]['value'], '')
            self.assertEqual(fields[prefix + 'baseline_time'][1]['value'], '0')
            self.assertTrue(any(tag == 'label' and attrs.get('for') == policy['id']
                                for tag, attrs, _ in elements))
            self.assertTrue(any(attrs.get('data-error-for') == policy['id']
                                for _, attrs, _ in elements))
            self.assertIn(policy['aria-describedby'], fields)
        identifiers = [attrs['id'] for _, attrs, _ in elements if 'id' in attrs]
        self.assertEqual(len(identifiers), len(set(identifiers)))

    def test_generated_count_controls_share_the_explicit_count_convention(self):
        elements = self.page.elements
        controls = [(tag, attrs) for tag, attrs, _ in elements
                    if attrs.get('name', '').startswith(('combined_sweep_', 'combined_candidate_'))
                    and attrs.get('name', '').endswith(('_number_of_times', '_replicates'))]
        self.assertTrue(controls)
        for _, attrs in controls:
            self.assertIn('combined-count-convention-help', attrs['aria-describedby'].split())
        self.assertTrue(any(attrs.get('id') == 'combined-count-convention-help'
                            for _, attrs, _ in elements))


if __name__ == '__main__':
    unittest.main()
