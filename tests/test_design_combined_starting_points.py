"""Starting-point controls are optional local actions with accessible owners."""
from pathlib import Path
import unittest

from utilities.design_calibration import calibration_options
from utilities.design_planning import model_options
from utilities.design_reference_sources import reference_options
from utilities.design_uploads import DATASETS
from test_design_navigation_markup import ShellElements

try:
    from jinja2 import Environment, FileSystemLoader, StrictUndefined
except ImportError:
    Environment = None


@unittest.skipIf(Environment is None, 'Starting-point markup checks require Jinja2.')
class CombinedStartingPointMarkup(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pages = []
        for prefix in ('', '/tools/design'):
            environment = Environment(loader=FileSystemLoader(Path(__file__).parents[1] / 'templates'),
                                      autoescape=True, undefined=StrictUndefined)
            environment.globals['url_for'] = lambda endpoint, filename=None, **values: prefix + (
                '/static/' + filename if endpoint == 'static' else '/' + endpoint)
            for task in ('study', 'calibration', 'combined'):
                page = ShellElements()
                page.feed(environment.get_template('design/index.html').render(
                    settings=dict(task=task, reference_source='measured', varied_environment='in_vivo',
                                  n_simulations=2, random_seed=123), datasets=DATASETS,
                    planning_models=model_options(), reference_options=reference_options(),
                    cal_options=calibration_options()))
                cls.pages.append(page)

    def test_starting_points_have_a_native_picker_and_non_submit_apply_action(self):
        for page in self.pages:
            panel, = [entry for entry in page.elements if 'data-combined-starting-points' in entry[1]]
            self.assertIn('hidden', panel[1])
            self.assertTrue(any(attrs.get('data-design-task') == 'combined' for _, attrs in panel[2]))
            children = [entry for entry in page.elements
                        if any('data-combined-starting-points' in attrs for _, attrs in entry[2])]
            picker, = [entry for entry in children if entry[1].get('id') == 'combined-starting-point']
            self.assertEqual(picker[0], 'select')
            self.assertNotIn('name', picker[1])
            self.assertTrue(any(tag == 'label' and attrs.get('for') == 'combined-starting-point'
                                for tag, attrs, _ in children))
            identifiers = [attrs['id'] for _, attrs, _ in page.elements if 'id' in attrs]
            for target in picker[1]['aria-describedby'].split():
                self.assertIn(target, identifiers)
            button, = [entry for entry in children if 'data-apply-combined-starting-point' in entry[1]]
            self.assertEqual((button[0], button[1]['type']), ('button', 'button'))
            self.assertNotIn('name', button[1])
            self.assertIn('disabled', button[1])
            status, = [attrs for _, attrs, _ in children if 'data-combined-starting-point-status' in attrs]
            self.assertEqual((status['role'], status['aria-live']), ('status', 'polite'))
            self.assertEqual(len(identifiers), len(set(identifiers)))

    def test_starting_points_precede_live_overview_and_load_before_the_controller(self):
        for page in self.pages:
            start = next(i for i, (_, attrs, _) in enumerate(page.elements) if 'data-combined-starting-points' in attrs)
            overview = next(i for i, (_, attrs, _) in enumerate(page.elements) if 'data-combined-setup-overview' in attrs)
            self.assertLess(start, overview)
            scripts = [attrs['src'] for tag, attrs, _ in page.elements if tag == 'script' and 'src' in attrs]
            helper, = [name for name in scripts if name.endswith('/js/design-combined-starting-points.js')]
            controller, = [name for name in scripts if name.endswith('/js/design.js')]
            self.assertLess(scripts.index(helper), scripts.index(controller))
            self.assertEqual(helper.split('/static/')[0], controller.split('/static/')[0])


if __name__ == '__main__':
    unittest.main()
