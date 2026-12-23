"""Comparison controls describe output dependencies without changing results."""
from copy import deepcopy
from pathlib import Path
import unittest

import numpy as np

from utilities.design_combined_comparison import build_combined_comparison
from utilities.design_combined_results import present_combined_result
from test_design_combined import course, ivivc_form, run
from test_design_combined_presentation import ResultTree

try:
    from jinja2 import Environment, FileSystemLoader, StrictUndefined
except ImportError:
    Environment = None


class CombinedComparisonControls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        values = ivivc_form(combined_recover_in_vitro='on', combined_in_vitro_mode='prospective',
            combined_in_vitro_source='file', combined_in_vitro_model='exponential_normalized',
            combined_in_vitro_recovery_model='exponential_normalized',
            combined_in_vitro_observation_kind='constant_sd', combined_in_vitro_observation_value='.03',
            combined_candidate_0_in_vitro_times='0,2,4,8', combined_candidate_0_in_vitro_replicates='3',
            combined_assess_target='on')
        inputs = dict(in_vitro_source=course(rate=.2), in_vivo_source=course(),
                      prediction=course(time=(1., 3.), rate=.15))
        cls.ratio = run(values, **inputs)
        cls.inverse = run(dict(values, combined_method='observed_response_inverse',
                               combined_response_levels='.8,.6'), **inputs)

    def test_assessments_group_recovery_endpoints_and_partition_every_metric_once(self):
        overview = build_combined_comparison(self.ratio)
        rows = {row['key']: row for row in overview['assessments']}
        self.assertEqual(set(rows), {'recovery.in_vitro', 'recovery.in_vivo', 'ivivc.relationship', 'ivivc.prediction'})
        all_keys = [key for row in rows.values() for key in row['metric_keys']]
        self.assertEqual(len(all_keys), len(set(all_keys)))
        self.assertEqual(set(all_keys), {metric['key'] for metric in overview['metrics']})
        for side in ('in_vitro', 'in_vivo'):
            row = rows['recovery.' + side]
            self.assertEqual(row['environments'], [side])
            self.assertTrue(any('endpoint-' in key for key in row['metric_keys']))
            self.assertIn('joint candidate', row['description'])
        for key in ('ivivc.relationship', 'ivivc.prediction'):
            self.assertEqual(rows[key]['environments'], ['in_vitro', 'in_vivo'])
            self.assertIn('both calibration datasets', rows[key]['description'].lower())

    def test_inverse_response_counts_follow_in_vivo_for_relationship_and_target_outputs(self):
        before = deepcopy(self.inverse.comparison.summaries)
        overview = build_combined_comparison(self.inverse)
        rows = {row['key']: row for row in overview['assessments']}
        for key in ('ivivc.relationship', 'ivivc.prediction'):
            self.assertEqual(rows[key]['environments'], ['in_vivo'])
            self.assertIn('fit availability', rows[key]['description'])
            self.assertIn('does not enter', rows[key]['description'])
        self.assertIn('in vivo time at response levels', rows['ivivc.relationship']['label'])
        self.assertIn('Target response uncertainty', rows['ivivc.prediction']['description'])
        for metric in overview['metrics']:
            self.assertIn(metric['key'], rows[metric['assessment_key']]['metric_keys'])
            if metric['assessment_key'] == 'ivivc.relationship':
                self.assertIn('in vivo time at response levels', metric['label'])
                self.assertEqual(metric['comparison_label'], rows['ivivc.relationship']['label'])
        np.testing.assert_equal(self.inverse.comparison.summaries, before)

    @unittest.skipIf(Environment is None, 'Markup checks require Jinja2.')
    def test_shared_outcome_controls_precede_one_visual_panel_and_local_count_controls(self):
        context = present_combined_result(self.inverse)
        overview = context['comparison_overview']
        overview['default_metric_key'] = 'ivivc.relationship.rmse'
        template = Environment(loader=FileSystemLoader(Path(__file__).parents[1] / 'templates'),
                               autoescape=True, undefined=StrictUndefined).get_template('design/_combined_results.html')
        tree = ResultTree(template.render(**context))
        controls, = tree.marked('data-combined-comparison-controls')
        panel, = tree.marked('data-combined-visualization')
        self.assertEqual(panel['tag'], 'details')
        self.assertIn('open', panel['attrs'])
        for identifier in ('combined-comparison-assessment', 'combined-effort-metric'):
            node = tree.by_id(identifier)
            self.assertIn(controls, node['ancestors'])
            self.assertFalse(any(parent['tag'] == 'details' for parent in node['ancestors']))
            self.assertTrue(any(item['tag'] == 'label' and item['attrs'].get('for') == identifier for item in tree.nodes))
            for target in node['attrs']['aria-describedby'].split():
                tree.by_id(target)
        for identifier in ('combined-effort-environment', 'combined-companion-allocation'):
            node = tree.by_id(identifier)
            self.assertIn(panel, node['ancestors'])
            self.assertNotIn(controls, node['ancestors'])
        for marker in ('data-combined-matrix', 'data-combined-effort-panel'):
            node, = tree.marked(marker)
            self.assertLess(tree.nodes.index(controls), tree.nodes.index(node))
            self.assertIn(panel, node['ancestors'])
            self.assertEqual(node['tag'], 'section')
        table_scope, = tree.marked('data-combined-screening-scope')
        table_controls, = tree.marked('data-combined-screening-controls')
        self.assertIn(table_controls, table_scope['ancestors'])
        self.assertNotIn(panel, table_scope['ancestors'])
        self.assertLess(tree.nodes.index(panel), tree.nodes.index(table_controls))
        self.assertEqual(len(tree.marked('data-combined-effort-environment')), 1)
        self.assertEqual(tree.marked('data-combined-matrix-environment'), [])
        assessment = tree.by_id('combined-comparison-assessment')
        selected, = [node for node in tree.nodes if node['tag'] == 'option' and
                     assessment in node['ancestors'] and 'selected' in node['attrs']]
        self.assertEqual(selected['attrs']['value'], 'ivivc.relationship')
        description, = tree.marked('data-combined-comparison-description')
        self.assertIn('specified response levels', description['text'])
        self.assertNotIn('hidden', description['attrs'])
        identifiers = [node['attrs']['id'] for node in tree.nodes if 'id' in node['attrs']]
        self.assertEqual(len(identifiers), len(set(identifiers)))

    @unittest.skipIf(Environment is None, 'Markup checks require Jinja2.')
    def test_visual_view_selector_scroll_region_and_candidate_targets_are_accessible(self):
        context = present_combined_result(self.inverse)
        template = Environment(loader=FileSystemLoader(Path(__file__).parents[1] / 'templates'),
                               autoescape=True, undefined=StrictUndefined).get_template('design/_combined_results.html')
        tree = ResultTree(template.render(**context))
        matrix, = tree.marked('data-combined-matrix')
        panel, = tree.marked('data-combined-visualization')
        controls, = tree.marked('data-combined-comparison-controls')
        layout, = tree.marked('data-combined-visual-view')
        self.assertIn(panel, layout['ancestors'])
        self.assertNotIn(matrix, layout['ancestors'])
        self.assertNotIn(controls, layout['ancestors'])
        self.assertEqual(layout['attrs']['aria-describedby'], 'combined-counts-context')
        self.assertTrue(any(node['tag'] == 'label' and node['attrs'].get('for') == layout['attrs']['id']
                            for node in tree.nodes))
        options = [node for node in tree.nodes if node['tag'] == 'option' and layout in node['ancestors']]
        self.assertEqual([node['attrs']['value'] for node in options], ['joint', 'slice', 'plot'])
        self.assertFalse(tree.marked('data-combined-matrix-layout'))
        plot, = tree.marked('data-combined-effort-panel')
        plot_scope, = tree.marked('data-combined-view-scope')
        self.assertIn(plot, plot_scope['ancestors'])
        self.assertIn('disabled', layout['attrs'])
        table, = tree.marked('data-combined-matrix-table')
        region = table['ancestors'][-1]
        self.assertEqual(region['attrs']['tabindex'], '0')
        self.assertEqual(region['attrs']['role'], 'region')
        tree.by_id(region['attrs']['aria-labelledby'])
        for identifier in region['attrs']['aria-describedby'].split():
            tree.by_id(identifier)
        self.assertIn('hidden', tree.marked('data-combined-matrix-legend')[0]['attrs'])
        for summary in tree.marked('data-combined-candidate-summary'):
            self.assertEqual(summary['tag'], 'summary')
            self.assertEqual(summary['ancestors'][-1]['tag'], 'details')


if __name__ == '__main__':
    unittest.main()
