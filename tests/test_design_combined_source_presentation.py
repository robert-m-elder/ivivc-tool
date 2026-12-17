"""Reference plots stay visible while their complete source records stay nearby."""
import json
from pathlib import Path
import unittest

from ivivc_core import TimeCourse
from utilities.design_combined_results import present_combined_result
from test_design_combined import course, form, run
from test_design_combined_presentation import ResultTree
from test_design_combined_references import source_form
from test_design_reference_sources import courses

try:
    from jinja2 import Environment, FileSystemLoader, StrictUndefined
except ImportError:
    Environment = None


@unittest.skipIf(Environment is None, 'Template checks require Jinja2.')
class CombinedReferencePresentation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        vitro, vivo, target = courses()
        cls.derived = run(source_form('ivivc'), reference_in_vitro=vitro,
                          reference_in_vivo=vivo, reference_prediction=target)
        cls.measured = run(form(), in_vivo_source=course())
        cls.fixed = run(form(combined_in_vivo_mode='fixed', combined_in_vivo_source='none'),
                        existing_in_vivo=course())
        cls.template = Environment(
            loader=FileSystemLoader(Path(__file__).parents[1] / 'templates'),
            autoescape=True, undefined=StrictUndefined,
        ).get_template('design/_combined_results.html')

    def render(self, result, **kwargs):
        context = present_combined_result(result, **kwargs)
        html = self.template.render(**context)
        return context, ResultTree(html)

    def test_reference_and_contributing_data_plots_are_expanded_before_comparison(self):
        for result in (self.measured, self.derived, self.fixed):
            with self.subTest(source=result.settings['sources']['in_vivo']):
                context, tree = self.render(result)
                sources, = tree.marked('data-combined-reference-plots')
                self.assertFalse(tree.supporting(sources))
                self.assertLess(tree.nodes.index(tree.by_id('combined-context-heading')),
                                tree.nodes.index(sources))
                self.assertLess(tree.nodes.index(sources),
                                tree.nodes.index(tree.by_id('combined-comparison-heading')))
                charts = [chart for source in context['source_previews']
                          for chart in source['source_charts'] + [source] if chart['figure'] is not None]
                plots = [node for node in tree.marked('data-design-plot') if sources in node['ancestors']]
                self.assertEqual(len(plots), len(charts))
                for chart in charts:
                    target = tree.by_id(chart['identifier'] + '-interactive')
                    self.assertIn(sources, target['ancestors'])
                    self.assertFalse(any(parent['tag'] == 'details' for parent in target['ancestors']))
                    self.assertFalse(any('data-combined-inspection-chart' in parent['attrs'] or
                                         'data-combined-inspection-candidate' in parent['attrs']
                                         for parent in target['ancestors']))
                identifiers = [node['attrs']['id'] for node in tree.nodes if 'id' in node['attrs']]
                self.assertEqual(len(identifiers), len(set(identifiers)))

    def test_source_tables_are_collapsed_nearby_and_figures_keep_their_fallbacks(self):
        context, tree = self.render(self.derived)
        sources, = tree.marked('data-combined-reference-plots')
        details = tree.marked('data-combined-source-details') + tree.marked('data-combined-source-imports')
        self.assertEqual(len(details), len(context['source_previews']) + 1)
        for node in details:
            self.assertIn(sources, node['ancestors'])
            self.assertNotIn('open', node['attrs'])
        tables = [node for node in tree.nodes if node['tag'] == 'table' and sources in node['ancestors']]
        self.assertTrue(tables)
        self.assertTrue(all(any(parent in details for parent in table['ancestors']) for table in tables))
        for source in context['source_previews']:
            for chart in source['source_charts'] + [source]:
                if chart['figure'] is None:
                    continue
                plot = tree.by_id(chart['identifier'] + '-interactive')['ancestors'][-1]
                spec, = [node for node in tree.marked('data-design-plot-spec') if plot in node['ancestors']]
                self.assertEqual(json.loads(spec['text']), chart['figure'])
                fallback, = [node for node in tree.marked('data-design-plot-fallback') if plot in node['ancestors']]
                self.assertTrue(any(node['tag'] == 'svg' and fallback in node['ancestors'] for node in tree.nodes))

    def test_import_identification_is_visible_but_full_mapping_stays_collapsed(self):
        summaries = [dict(role='combined-reference-calibration-file',
                          label=label, filename='calibration <sample>.xlsx', worksheet='Data & fits',
                          summary=dict(mapping={'Time': 't_calibration'}, retained_rows=9))
                     for label in ('In vitro reference calibration', 'In vivo reference calibration')]
        context, tree = self.render(self.derived, source_summaries=summaries)
        visible = [node for node in tree.marked('data-combined-source-provenance')
                   if not any(parent['tag'] == 'details' for parent in node['ancestors'])]
        self.assertEqual(len(visible), 2)
        self.assertTrue(all('calibration <sample>.xlsx' in node['text'] for node in visible))
        self.assertTrue(all('Data & fits' in node['text'] for node in visible))
        self.assertFalse(any(node['tag'] == 'sample' for node in tree.nodes))
        mapping = [node for node in tree.nodes if node['tag'] == 'p' and 't_calibration' in node['text']]
        self.assertEqual(len(mapping), 2)
        imports, = tree.marked('data-combined-source-imports')
        self.assertTrue(all(imports in node['ancestors'] for node in mapping))

    def test_no_reference_keeps_retained_data_without_invented_model_fit_diagnostics(self):
        context, tree = self.render(self.fixed)
        source, = context['source_previews']
        self.assertFalse(source['has_reference'])
        self.assertEqual(source['parameters'], [])
        self.assertTrue(all(row['rmse'] is None for row in source['diagnostics']))
        self.assertTrue(source['figure']['data'])
        sources, = tree.marked('data-combined-reference-plots')
        for node in tree.marked('data-combined-source-diagnostic'):
            self.assertIn(sources, node['ancestors'])
            self.assertFalse(any(parent['tag'] == 'details' for parent in node['ancestors']))

    def test_overlapping_retained_points_are_larger_open_diamonds_above_source_points_in_both_plots(self):
        source = course()
        retained = TimeCourse(source.time[[0, 2, 4]], source.value[[0, 2, 4]])
        result = run(form(combined_in_vivo_mode='fixed', combined_in_vivo_source='file'),
                     in_vivo_source=source, existing_in_vivo=retained)
        context, tree = self.render(result)
        preview, = context['source_previews']
        points = preview['figure']['data']
        old = points[-1]
        measured = next(trace for trace in points if trace['name'] == 'Source observations')
        self.assertEqual(old['name'], 'Retained observations')
        self.assertEqual(old['marker']['symbol'], 'diamond-open')
        self.assertGreater(old['marker']['size'], measured['marker']['size'])
        self.assertEqual(old['x'], list(retained.time))
        self.assertEqual(old['y'], list(retained.value))
        self.assertEqual(measured['x'], list(source.time))
        self.assertEqual(measured['y'], list(source.value))
        plot = tree.by_id(preview['identifier'] + '-interactive')['ancestors'][-1]
        diamonds = [node for node in tree.marked('data-plot-marker') if plot in node['ancestors']]
        circles = [node for node in tree.nodes if plot in node['ancestors'] and
                   node['tag'] == 'circle' and node['attrs'].get('r') == '4']
        self.assertEqual(len(diamonds), len(retained.time))
        self.assertEqual(len(circles), len(source.time))
        self.assertLess(max(tree.nodes.index(node) for node in circles), min(tree.nodes.index(node) for node in diamonds))
        self.assertTrue(all(node['attrs']['fill'] == 'none' for node in diamonds))
        retained_series = next(line for line in preview['plot']['series'] if line.get('foreground'))
        observed = {(round(x, 2), round(y, 2)) for x, y in preview['plot']['observations']}
        self.assertTrue(set(retained_series['circles']).issubset(observed))


if __name__ == '__main__':
    unittest.main()
