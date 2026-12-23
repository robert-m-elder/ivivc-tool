"""The live explanation has a read-only owner separate from completed results."""
from pathlib import Path
import unittest

from utilities.design_calibration import calibration_options
from utilities.design_planning import model_options
from utilities.design_reference_sources import reference_options
from utilities.design_uploads import DATASETS
from test_design_combined import course, run
from test_design_navigation_markup import ShellElements
from test_design_result_context import context

try:
    from jinja2 import Environment, FileSystemLoader, StrictUndefined
except ImportError:
    Environment = None


@unittest.skipIf(Environment is None, 'Setup overview markup checks require Jinja2.')
class CombinedSetupOverviewMarkup(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        result = run(in_vivo_source=course())
        cls.keys = tuple(section['key'] for section in context(result, 'combined')['overview']['sections'])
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

    def test_setup_shares_completed_section_keys_without_adding_submitted_fields(self):
        for page in self.pages:
            with self.subTest(page=self.pages.index(page)):
                owner, = [(tag, attrs, parents) for tag, attrs, parents in page.elements
                          if 'data-combined-setup-overview' in attrs]
                self.assertEqual(owner[0], 'details')
                self.assertIn('open', owner[1])
                self.assertIn('hidden', owner[1])  # Revealed only by the live renderer.
                self.assertTrue(any(row.get('data-design-task') == 'combined' for _, row in owner[2]))
                self.assertTrue(any(row.get('id') == 'design-setup-form' for _, row in owner[2]))
                children = [(tag, attrs, parents) for tag, attrs, parents in page.elements
                            if any('data-combined-setup-overview' in row for _, row in parents)]
                self.assertEqual(tuple(attrs['data-combined-setup-section'] for _, attrs, _ in children
                                       if 'data-combined-setup-section' in attrs), self.keys)
                self.assertFalse(any(tag in ('input', 'select', 'textarea') for tag, _, _ in children))
                status, = [attrs for _, attrs, _ in children if 'data-combined-setup-status' in attrs]
                self.assertEqual((status['role'], status['aria-live']), ('status', 'polite'))
                identifiers = [attrs['id'] for _, attrs, _ in page.elements if 'id' in attrs]
                self.assertEqual(len(identifiers), len(set(identifiers)))

    def test_workload_summary_is_visible_above_live_disclosures_and_links_to_existing_settings(self):
        for page in self.pages:
            owner, = [row for row in page.elements if 'data-combined-workload-overview' in row[1]]
            self.assertEqual(owner[0], 'section')
            self.assertNotIn('hidden', owner[1])
            self.assertFalse(any(tag == 'details' for tag, _ in owner[2]))
            self.assertTrue(any(attrs.get('data-design-task') == 'combined' for _, attrs in owner[2]))
            self.assertTrue(any(attrs.get('id') == 'design-setup-form' for _, attrs in owner[2]))
            overview, = [row for row in page.elements if 'data-combined-setup-overview' in row[1]]
            mapping, = [row for row in page.elements if 'data-combined-setup-map' in row[1]]
            self.assertLess(page.elements.index(owner), page.elements.index(overview))
            self.assertLess(page.elements.index(owner), page.elements.index(mapping))
            children = [row for row in page.elements if any('data-combined-workload-overview' in attrs for _, attrs in row[2])]
            self.assertFalse(any(tag in ('input', 'select', 'textarea', 'button') for tag, _, _ in children))
            by_id = {attrs['id']: attrs for _, attrs, _ in page.elements if 'id' in attrs}
            links = [attrs for tag, attrs, _ in children if tag == 'a']
            self.assertEqual(len(links), 6)
            for link in links:
                target = link['data-setup-target']
                self.assertEqual(link['href'], '#' + target)
                self.assertIn(target, by_id)
                self.assertIn(link['data-setup-fallback'], by_id)
                self.assertIn(link['data-setup-section'], by_id)
            headline, = [attrs for _, attrs, _ in children if 'data-combined-workload-total' in attrs]
            self.assertEqual((headline['role'], headline['aria-live']), ('status', 'polite'))

    def test_optional_overview_loads_before_the_controller_at_standalone_and_mounted_urls(self):
        for page in self.pages:
            scripts = [attrs['src'] for tag, attrs, _ in page.elements if tag == 'script' and 'src' in attrs]
            overview, = [name for name in scripts if name.endswith('/js/design-combined-overview.js')]
            controller, = [name for name in scripts if name.endswith('/js/design.js')]
            self.assertLess(scripts.index(overview), scripts.index(controller))
            self.assertEqual(overview.split('/static/')[0], controller.split('/static/')[0])

    def test_attention_summary_and_checklist_add_no_fields_or_extra_live_regions(self):
        for page in self.pages:
            children = [(tag, attrs, parents) for tag, attrs, parents in page.elements
                        if any('data-combined-setup-overview' in row for _, row in parents)]
            badge, = [attrs for _, attrs, _ in children if 'data-combined-setup-count' in attrs]
            self.assertIn('hidden', badge)
            checklist, = [(tag, attrs) for tag, attrs, _ in children if 'data-combined-setup-issues' in attrs]
            self.assertEqual(checklist[0], 'details')
            self.assertNotIn('open', checklist[1])
            self.assertIn('hidden', checklist[1])
            self.assertEqual(len([attrs for _, attrs, _ in children if 'aria-live' in attrs]), 1)
            self.assertEqual(len([attrs for _, attrs, _ in children if 'data-combined-setup-issue-list' in attrs]), 1)
            self.assertFalse(any(tag in ('input', 'select', 'textarea', 'button') for tag, _, _ in children))

    def test_live_map_has_an_independent_closed_owner_and_no_submitted_fields(self):
        for page in self.pages:
            owner, = [(tag, attrs, parents) for tag, attrs, parents in page.elements
                      if 'data-combined-setup-map' in attrs]
            self.assertEqual(owner[0], 'details')
            self.assertNotIn('open', owner[1])
            self.assertIn('hidden', owner[1])
            self.assertTrue(any(row.get('data-design-task') == 'combined' for _, row in owner[2]))
            self.assertFalse(any('data-combined-setup-overview' in row for _, row in owner[2]))
            children = [(tag, attrs) for tag, attrs, parents in page.elements
                        if any('data-combined-setup-map' in row for _, row in parents)]
            summary, = [attrs for tag, attrs in children if tag == 'summary']
            self.assertNotEqual(summary.get('tabindex'), '-1')
            count, = [attrs for _, attrs in children if 'data-combined-setup-map-count' in attrs]
            self.assertIn('hidden', count)
            self.assertEqual(len([row for _, row in children if 'data-combined-setup-map-body' in row]), 1)
            self.assertFalse(any(tag in ('input', 'select', 'textarea', 'button') for tag, _ in children))
            self.assertFalse(any('aria-live' in attrs for _, attrs in children))

    def test_map_script_uses_the_same_mount_prefix_and_loads_before_the_controller(self):
        for page in self.pages:
            scripts = [attrs['src'] for tag, attrs, _ in page.elements if tag == 'script' and 'src' in attrs]
            renderer, = [name for name in scripts if name.endswith('/js/design-combined-map.js')]
            overview, = [name for name in scripts if name.endswith('/js/design-combined-overview.js')]
            controller, = [name for name in scripts if name.endswith('/js/design.js')]
            self.assertLess(scripts.index(renderer), scripts.index(controller))
            self.assertLess(scripts.index(overview), scripts.index(renderer))
            self.assertEqual(renderer.split('/static/')[0], controller.split('/static/')[0])


if __name__ == '__main__':
    unittest.main()
