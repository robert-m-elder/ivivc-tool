"""Selected numerical records stay beside their plots; full outcomes stay global."""
from pathlib import Path
import unittest

import numpy as np

from utilities.design_combined_results import present_combined_result
from utilities.design_planning_results import _number
from test_design_combined import course, ivivc_form, run
from test_design_combined_generation import generated_form, timing_window
from test_design_combined_presentation import ResultTree

try:
    from jinja2 import Environment, FileSystemLoader, StrictUndefined
except ImportError:
    Environment = None


@unittest.skipIf(Environment is None, 'Template checks require Jinja2.')
class CombinedLocalDetails(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = run(ivivc_form(
            combined_recover_in_vitro='on',
            combined_in_vitro_recovery_model='exponential_normalized',
            combined_candidate_1_name='Second design',
            combined_candidate_1_in_vivo_times='0,2,8',
            combined_candidate_1_in_vivo_replicates='2',
        ), in_vivo_source=course(), existing_in_vitro=course(rate=.2))
        cls.template = Environment(
            loader=FileSystemLoader(Path(__file__).parents[1] / 'templates'),
            autoescape=True, undefined=StrictUndefined,
        ).get_template('design/_combined_results.html')

    def render(self, result=None, **overrides):
        context = present_combined_result(self.result if result is None else result)
        context.update(overrides)
        return context, ResultTree(self.template.render(**context))

    def assert_local_closed(self, node):
        self.assertEqual(node['tag'], 'details')
        self.assertNotIn('open', node['attrs'])
        self.assertFalse(ResultTree.supporting(node))
        self.assertFalse(any(parent['tag'] == 'details' for parent in node['ancestors']))

    def test_selected_details_are_closed_next_to_their_own_plot(self):
        context, tree = self.render()
        sampling, = tree.marked('data-combined-sampling-details')
        self.assert_local_closed(sampling)
        self.assertIn(sampling, tree.by_id('combined-sampling-details-heading')['ancestors'])
        recovery = {node['attrs']['data-combined-recovery-details']: node
                    for node in tree.marked('data-combined-recovery-details')}
        for section in context['recovery_sections']:
            detail = recovery[section['side']]
            self.assert_local_closed(detail)
            plot = tree.by_id(section['identifier'] + '-interactive')
            self.assertLess(tree.nodes.index(plot), tree.nodes.index(detail))
            self.assertIn(detail, tree.by_id(section['identifier'] + '-details-heading')['ancestors'])
        outputs = {node['attrs']['data-combined-output-details']: node
                   for node in tree.marked('data-combined-output-details')}
        for output in context['output_sections']:
            detail = outputs[output['key']]
            self.assert_local_closed(detail)
            self.assertLess(tree.nodes.index(tree.by_id(output['identifier'] + '-interactive')),
                            tree.nodes.index(detail))
            self.assertIn(detail, tree.by_id(output['identifier'] + '-details-heading')['ancestors'])
        fitting, = tree.marked('data-combined-fit-details')
        self.assert_local_closed(fitting)
        self.assertIn(fitting, tree.by_id('combined-ivivc-details-heading')['ancestors'])

    def test_detail_tables_preserve_selected_candidate_ids_values_and_denominators(self):
        context, tree = self.render()
        identifiers = {candidate['id'] for candidate in context['comparison_overview']['candidates']}
        local = (tree.marked('data-combined-sampling-details') +
                 tree.marked('data-combined-recovery-details') +
                 tree.marked('data-combined-output-details') + tree.marked('data-combined-fit-details'))
        for detail in local:
            records = [node for node in tree.marked('data-combined-inspection-candidate')
                       if detail in node['ancestors']]
            self.assertEqual({node['attrs']['data-combined-inspection-candidate'] for node in records},
                             identifiers)
        for section in context['recovery_sections']:
            detail = next(node for node in tree.marked('data-combined-recovery-details')
                          if node['attrs']['data-combined-recovery-details'] == section['side'])
            records = [node for node in tree.marked('data-combined-inspection-candidate')
                       if detail in node['ancestors'] and node['tag'] == 'tr']
            for row in section['rows']:
                record, = [node for node in records
                           if node['attrs']['data-combined-inspection-candidate'] == row['candidate_id']]
                for count in ('fits', 'curves', 'intervals', 'truth'):
                    self.assertIn(f"{row[count]} / {row['total']}", record['text'])
                for metric in row['metrics'].values():
                    self.assertIn(metric['median'], record['text'])
        all_outcomes, = tree.marked('data-combined-all-outcomes')
        self.assertTrue(tree.supporting(all_outcomes))
        self.assertFalse(any('data-combined-inspection-candidate' in node['attrs']
                             for node in tree.nodes if all_outcomes in node['ancestors']))
        for candidate in context['comparison_overview']['candidates']:
            self.assertIn(candidate['name'], all_outcomes['text'])

    def test_recovery_tables_use_medians_and_keep_skewed_distribution_details(self):
        context = present_combined_result(self.result)
        for section in context['recovery_sections']:
            for row in section['rows']:
                row.update(total=4, fits=3, curves=3, intervals=3, truth=3)
                for index, metric in enumerate(row['metrics'].values()):
                    values = np.array([1., 2., 9001.]) + 100 * index
                    metric.update(count=3, median=_number(np.median(values)),
                                  mean=_number(np.mean(values)),
                                  p90=_number(np.percentile(values, 90)),
                                  p95=_number(np.percentile(values, 95)))
                    self.assertNotEqual(metric['median'], metric['mean'])
        tree = ResultTree(self.template.render(**context))
        for section in context['recovery_sections']:
            detail = next(node for node in tree.marked('data-combined-recovery-details')
                          if node['attrs']['data-combined-recovery-details'] == section['side'])
            for row in section['rows']:
                records = [node for node in tree.marked('data-combined-inspection-candidate')
                           if detail in node['ancestors'] and
                           node['attrs']['data-combined-inspection-candidate'] == row['candidate_id']]
                summary, = [node for node in records if node['tag'] == 'tr']
                cells = [node['text'].strip() for node in tree.nodes if node['tag'] == 'td'
                         and node['ancestors'][-1] is summary]
                self.assertEqual(cells[4:], [f"{metric['median']} (n=3)" for metric in row['metrics'].values()])
                distribution, = [node for node in records if node['tag'] == 'div']
                tables = [node for node in tree.nodes if node['tag'] == 'table'
                          and distribution in node['ancestors']]
                self.assertEqual(len(tables), 1)
                rows = [node for node in tree.nodes if node['tag'] == 'tr'
                        and tables[0] in node['ancestors']
                        and any(child['tag'] == 'td' and child['ancestors'][-1] is node
                                for child in tree.nodes)]
                self.assertEqual(len(rows), len(row['metrics']))
                for record, metric in zip(rows, row['metrics'].values()):
                    values = [node['text'].strip() for node in tree.nodes if node['tag'] == 'td'
                              and node['ancestors'][-1] is record]
                    self.assertEqual(values, ['3 / 4', metric['median'], metric['mean'],
                                              metric['p90'], metric['p95']])

    def test_fit_failures_remain_available_even_without_output_plots(self):
        failed = run(ivivc_form(combined_ivivc_in_vivo_model='double_exponential'),
                     in_vivo_source=course(), existing_in_vitro=course(rate=.2))
        context, tree = self.render(failed, output_sections=[])
        fitting, = tree.marked('data-combined-fit-details')
        self.assert_local_closed(fitting)
        self.assertFalse(tree.marked('data-combined-output-details'))
        for row in context['ivivc_fit_rows']:
            self.assertEqual(row['fits'], 0)
            self.assertIn(f"{row['fits']} / {row['total']}", fitting['text'])
            for error in row['failures']['examples']:
                self.assertIn(error['message'], fitting['text'])

    def test_generation_failure_keeps_local_timing_records_without_simulated_rows(self):
        failed = run(generated_form(combined_candidate_0_in_vivo_number_of_times='1', **timing_window()),
                     in_vivo_source=course())
        context, tree = self.render(failed)
        self.assertFalse(context['has_comparison'])
        sampling, = tree.marked('data-combined-sampling-details')
        self.assert_local_closed(sampling)
        self.assertEqual(context['schedules'], [])
        for section in context['schedule_sections']:
            self.assertIn(section['name'], sampling['text'])
            self.assertIn(section['message'], sampling['text'])
        self.assertFalse(tree.marked('data-combined-recovery-details'))


if __name__ == '__main__':
    unittest.main()
