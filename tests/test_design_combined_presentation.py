"""Results keep warnings and selection visible while details remain reachable."""

from html.parser import HTMLParser
from copy import deepcopy
import json
from pathlib import Path
import unittest

from utilities.design_combined_results import present_combined_result
from test_design_combined import course, ivivc_form, run
from test_design_combined_generation import generated_form, timing_window

try:
    from jinja2 import Environment, FileSystemLoader, StrictUndefined
except ImportError:
    Environment = None


class ResultTree(HTMLParser):
    def __init__(self, html):
        super().__init__()
        self.nodes, self.stack = [], []
        self.feed(html)

    def handle_starttag(self, tag, attrs):
        node = dict(tag=tag, attrs=dict(attrs), ancestors=list(self.stack), text='')
        self.nodes.append(node)
        if tag not in ('input', 'br', 'hr', 'img', 'meta', 'link'):
            self.stack.append(node)

    def handle_endtag(self, tag):
        for index in range(len(self.stack) - 1, -1, -1):
            if self.stack[index]['tag'] == tag:
                del self.stack[index:]
                break

    def handle_data(self, data):
        for node in self.stack:
            node['text'] += data

    def marked(self, attribute):
        return [node for node in self.nodes if attribute in node['attrs']]

    def by_id(self, identifier):
        return next(node for node in self.nodes if node['attrs'].get('id') == identifier)

    @staticmethod
    def supporting(node):
        return any('data-combined-supporting' in parent['attrs'] for parent in node['ancestors'])


@unittest.skipIf(Environment is None, 'Template checks require Jinja2.')
class CombinedResultsOrganization(unittest.TestCase):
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

    def render(self, result=None, warnings=()):
        context = present_combined_result(self.result if result is None else result)
        context['warnings'].extend(warnings)
        html = self.template.render(**context)
        return context, ResultTree(html)

    def test_overviews_and_selection_precede_selected_plots_and_collapsed_support(self):
        context, tree = self.render(warnings=['Consequential <warning>'])
        matrix_table, = tree.marked('data-combined-matrix-table')
        matrix_footnote = tree.by_id('combined-matrix-partial-help')
        self.assertIn('Partial availability:', matrix_footnote['text'])
        self.assertLess(tree.nodes.index(matrix_table), tree.nodes.index(matrix_footnote))
        matrix_region = next(node for node in matrix_table['ancestors'] if node['attrs'].get('role') == 'region')
        self.assertIn('combined-matrix-partial-help', matrix_region['attrs']['aria-describedby'].split())
        support, = tree.marked('data-combined-supporting')
        self.assertNotIn('open', support['attrs'])
        self.assertNotEqual(tree.by_id('combined-supporting-heading')['attrs'].get('tabindex'), '-1')
        order = [tree.marked(attribute)[0] for attribute in (
            'data-combined-matrix', 'data-combined-effort-panel', 'data-combined-screening',
            'data-combined-inspection-timeline', 'data-combined-inspection-chart', 'data-combined-supporting')]
        self.assertEqual([tree.nodes.index(node) for node in order], sorted(tree.nodes.index(node) for node in order))
        for attribute in ('data-combined-inspection-select', 'data-combined-inspection-chart',
                          'data-combined-inspection-timeline'):
            self.assertTrue(all(not tree.supporting(node) for node in tree.marked(attribute)))
        complete, = tree.marked('data-design-complete-settings')
        self.assertNotIn('open', complete['attrs'])
        self.assertFalse(tree.supporting(complete))
        self.assertIn(complete, tree.by_id('combined-summary-heading')['ancestors'])
        sources = tree.by_id('combined-sources-heading')
        self.assertFalse(tree.supporting(sources))
        self.assertLess(tree.nodes.index(sources), tree.nodes.index(tree.marked('data-combined-matrix')[0]))
        for identifier in ('combined-assumptions-heading', 'combined-outcomes-heading'):
            self.assertTrue(tree.supporting(tree.by_id(identifier)))
        for identifier in ('combined-sampling-details-heading', 'combined-ivivc-details-heading'):
            self.assertFalse(tree.supporting(tree.by_id(identifier)))
        warning, = [node for node in tree.nodes if node['tag'] == 'li' and node['text'] == 'Consequential <warning>']
        self.assertFalse(tree.supporting(warning))
        self.assertFalse(any(node['tag'] == 'warning' for node in tree.nodes))
        controls = tree.marked('data-combined-inspection-select')
        self.assertEqual(len(controls), len(context['comparison_overview']['candidates']))
        all_outcomes, = tree.marked('data-combined-all-outcomes')
        self.assertTrue(tree.supporting(all_outcomes))
        self.assertFalse(any('data-combined-inspection-candidate' in node['attrs']
                             for node in tree.nodes if all_outcomes in node['ancestors']))
        ids = [node['attrs']['id'] for node in tree.nodes if 'id' in node['attrs']]
        self.assertEqual(len(ids), len(set(ids)))
        for link in tree.marked('data-design-result-link'):
            target = tree.by_id(link['attrs']['href'][1:])
            self.assertTrue(target['tag'] == 'summary' or target['attrs'].get('tabindex') == '-1')

    def test_figures_keep_native_values_and_detail_rows_keep_candidate_identity(self):
        context, tree = self.render()
        expected = {item['identifier']: item['figure'] for item in
                    context['source_previews'] + context['recovery_sections'] + context['output_sections']}
        for identifier, figure in expected.items():
            if figure is None:
                continue
            plot = tree.by_id(identifier + '-interactive')['ancestors'][-1]
            spec, = [node for node in tree.marked('data-design-plot-spec') if plot in node['ancestors']]
            self.assertEqual(json.loads(spec['text']), figure)
        detail_rows = [node for node in tree.marked('data-combined-inspection-candidate')
                       if any('data-combined-sampling-details' in parent['attrs'] or
                              'data-combined-recovery-details' in parent['attrs'] or
                              'data-combined-output-details' in parent['attrs'] or
                              'data-combined-fit-details' in parent['attrs']
                              for parent in node['ancestors'])]
        self.assertEqual(set(node['attrs']['data-combined-inspection-candidate'] for node in detail_rows),
                         {candidate['id'] for candidate in context['comparison_overview']['candidates']})
        # Missing generating truth must remain visible beside the selected
        # recovery plot even though full availability tables moved below.
        row = next(section for section in context['recovery_sections'] if section['side'] == 'in_vitro')['rows'][0]
        self.assertTrue(row['notices'])
        notes = [node for node in tree.marked('data-combined-inspection-candidate')
                 if not tree.supporting(node) and node['tag'] == 'p']
        for notice in row['notices']:
            self.assertTrue(any(notice in node['text'] for node in notes))

    def test_only_recovery_availability_exceptions_have_external_color_keys(self):
        context, tree = self.render()
        keys = tree.marked('data-combined-availability')
        self.assertEqual(len(keys), len(context['recovery_sections']))
        rows = [row for section in context['recovery_sections'] for row in section['rows']]
        self.assertTrue(any(not row['notices'] for row in rows))
        self.assertTrue(any(row['notices'] for row in rows))
        for section, key in zip(context['recovery_sections'], keys):
            self.assertFalse(any(parent['tag'] == 'details' for parent in key['ancestors']))
            records = [node for node in tree.marked('data-combined-inspection-candidate')
                       if key in node['ancestors']]
            expected = [row for row in section['rows'] if row['notices']]
            self.assertEqual(len(records), len(expected))
            self.assertLess(tree.nodes.index(tree.by_id(section['identifier'] + '-interactive')),
                            tree.nodes.index(key))
            for row, record in zip(expected, records):
                self.assertEqual(record['attrs']['data-combined-inspection-candidate'], row['candidate_id'])
                self.assertNotIn('hidden', record['attrs'])
                self.assertIn(row['name'], record['text'])
                for notice in row['notices']:
                    self.assertIn(notice, record['text'])
                swatch, = [node for node in tree.marked('data-combined-inspection-swatch')
                           if record in node['ancestors']]
                self.assertEqual(swatch['attrs']['data-combined-inspection-swatch'], row['candidate_id'])
                self.assertEqual(swatch['attrs'].get('aria-hidden'), 'true')

    def test_availability_notices_escape_names_and_omit_complete_designs(self):
        context = present_combined_result(self.result)
        key = self.template.make_module(context).availability_notices([
            dict(candidate_id='complete', name='Complete design', notices=[]),
            dict(candidate_id='design-"<&', name='<Design> & "one"', notices=['No recovered curve']),
            dict(candidate_id='partial', name='Partial design', notices=['Only <one> usable fit']),
        ])
        tree = ResultTree(str(key))
        first, second = tree.marked('data-combined-inspection-candidate')
        self.assertEqual(first['attrs']['data-combined-inspection-candidate'], 'design-"<&')
        self.assertIn('<Design> & "one"', first['text'])
        self.assertIn('No recovered curve', first['text'])
        self.assertNotIn('Complete design', str(key))
        self.assertIn('Only <one> usable fit', second['text'])
        self.assertFalse(any(node['tag'] in ('design', 'one') for node in tree.nodes))

    def test_calculation_notes_start_closed_with_an_accessible_count_and_no_empty_disclosure(self):
        context, tree = self.render(warnings=['Additional <note>'])
        notes, = tree.marked('data-combined-calculation-notes')
        self.assertEqual(notes['tag'], 'details')
        self.assertNotIn('open', notes['attrs'])
        summary = tree.by_id('combined-cautions-heading')
        self.assertEqual(summary['tag'], 'summary')
        self.assertIs(summary['ancestors'][-1], notes)
        self.assertIn(str(len(context['warnings'])), summary['text'])
        self.assertNotEqual(summary['attrs'].get('tabindex'), '-1')
        self.assertFalse(tree.supporting(notes))
        self.assertIn('Additional <note>', notes['text'])
        self.assertFalse(any(node['tag'] == 'note' for node in tree.nodes))
        context['warnings'] = []
        empty = ResultTree(self.template.render(**context))
        self.assertFalse(empty.marked('data-combined-calculation-notes'))

    def test_all_generation_failures_remain_visible_and_have_reachable_diagnostics(self):
        failed = run(generated_form(combined_candidate_0_in_vivo_number_of_times='1', **timing_window()),
                     in_vivo_source=course())
        context, tree = self.render(failed)
        self.assertFalse(context['has_comparison'])
        rows = tree.marked('data-combined-screening-row')
        self.assertEqual(len(rows), len(context['comparison_overview']['candidates']))
        self.assertTrue(all(row['attrs']['data-combined-availability-state'] == 'not_simulated' for row in rows))
        for candidate, row in zip(context['comparison_overview']['candidates'], rows):
            for problem in candidate['problems']:
                self.assertIn(problem['message'] or problem['status'], row['text'])
        self.assertFalse(tree.supporting(tree.by_id('combined-sampling-details-heading')))

    def test_candidate_controls_share_scope_and_keep_full_records_in_closed_details(self):
        context, tree = self.render()
        plot, = tree.marked('data-combined-effort-panel')
        scope, = tree.marked('data-combined-view-scope')
        self.assertIn(plot, scope['ancestors'])
        choices = [node['attrs'].get('value') for node in tree.nodes
                   if node['tag'] == 'option' and scope in node['ancestors']]
        self.assertEqual(choices, ['slice', 'all', 'selected'])
        table_scope, = tree.marked('data-combined-screening-scope')
        table_choices = [node for node in tree.nodes if node['tag'] == 'option' and table_scope in node['ancestors']]
        self.assertEqual([node['attrs']['value'] for node in table_choices], ['all', 'selected'])
        self.assertIn('selected', table_choices[0]['attrs'])
        sort, = tree.marked('data-combined-screening-sort')
        sorts = [node['attrs'].get('value') for node in tree.nodes
                 if node['tag'] == 'option' and sort in node['ancestors']]
        self.assertEqual(sorts, ['input', 'metric-asc', 'metric-desc',
                                'in_vitro-times', 'in_vitro-replicates', 'in_vitro-measurements-asc', 'in_vitro-measurements-desc',
                                'in_vivo-times', 'in_vivo-replicates', 'in_vivo-measurements-asc', 'in_vivo-measurements-desc'])
        self.assertEqual(tree.marked('data-combined-screening-status')[0]['attrs']['aria-live'], 'polite')
        body, = tree.marked('data-combined-screening-body')
        for candidate, row in zip(context['comparison_overview']['candidates'], tree.marked('data-combined-screening-row')):
            self.assertNotIn('hidden', row['attrs'])  # All records remain available without scripting.
            self.assertIn(body, row['ancestors'])
            details, = [node for node in tree.marked('data-combined-candidate-details') if row in node['ancestors']]
            self.assertNotIn('open', details['attrs'])
            summary, = [node for node in tree.nodes if node['tag'] == 'summary' and details in node['ancestors']]
            self.assertIn(candidate['display_id'], summary['text'])
            self.assertIn(candidate['specification_name'], summary['text'])
            self.assertIn(candidate['name'], details['text'])
            checkbox, = [node for node in tree.marked('data-combined-inspection-select') if row in node['ancestors']]
            self.assertIn(candidate['display_id'], checkbox['attrs']['aria-label'])
            self.assertIn(candidate['name'], checkbox['attrs']['aria-label'])

    def test_compact_pairs_distinguish_actual_retained_and_requested_effort_and_keep_notices_visible(self):
        overview = deepcopy(present_combined_result(self.result)['comparison_overview'])
        first, requested = overview['candidates']
        first.update(origin='systematic', name='Long <generated> & full allocation name',
                     problems=[dict(side='In vivo', message='Recorded <notice>', status='warning')])
        requested.update(simulated=False, effort={'in_vitro': None, 'in_vivo': None},
                         allocation={'in_vitro': {'number_of_times': None, 'replicates': 2},
                                     'in_vivo': {'number_of_times': 7, 'replicates': 4}})
        template = self.template.environment.get_template('design/_combined_comparison.html')
        tree = ResultTree(template.render(comparison_overview=overview, schedule_sections=[dict(
            candidate_id=first['id'], side='In vivo',
            timing_flag=dict(title='Recorded timing <explanation>', label='Timing flag'))]))
        first_row, requested_row = tree.marked('data-combined-screening-row')
        details = tree.marked('data-combined-candidate-details')
        summary = next(node for node in tree.nodes if node['tag'] == 'summary' and details[0] in node['ancestors'])
        self.assertIn('D01', summary['text'])
        self.assertIn('D01 · Systematic', ' '.join(summary['text'].split()))
        self.assertIn('2 notices', summary['text'])
        self.assertNotIn(first['name'], summary['text'])
        self.assertIn(first['name'], details[0]['text'])
        self.assertIn('Recorded <notice>', details[0]['text'])
        self.assertIn('Recorded timing <explanation>', details[0]['text'])
        for row, expected in ((first_row, ['Retained only 0 new', '(3, 3) 9 new']),
                              (requested_row, ['(—, 2)Requested — new', '(7, 4)Requested — new'])):
            cells = [node for node in tree.nodes if node['attrs'].get('class') == 'design-combined-screening-effort'
                     and row in node['ancestors']]
            self.assertEqual([' '.join(cell['text'].split()) for cell in cells], expected)
        for row, values in ((first_row, ['0 new', '9 new']), (requested_row, ['— new', '— new'])):
            counters = [node for node in tree.marked('data-combined-screening-measurements') if row in node['ancestors']]
            self.assertEqual([node['text'] for node in counters], values)
            for counter in counters:
                for attribute in ('title', 'aria-label'):
                    self.assertIn('actual new measurements', counter['attrs'][attribute])
                    if row is requested_row:
                        self.assertIn('unavailable', counter['attrs'][attribute])
        effort = first['effort']['in_vivo']
        self.assertIn(f"{effort['measurements']} new measurements", details[0]['text'])
        self.assertIn(f"{effort['total']} total distinct times", details[0]['text'])
        self.assertIn('Retained observations only · 0 new measurements', details[0]['text'])
        self.assertIn('Actual sampling effort unavailable.', details[1]['text'])
        self.assertFalse(any(node['tag'] in ('generated', 'notice', 'explanation') for node in tree.nodes))

    def test_fit_and_output_exceptions_keep_their_study_and_point_denominators(self):
        failed = run(ivivc_form(combined_ivivc_in_vivo_model='double_exponential'),
                     in_vivo_source=course(), existing_in_vitro=course(rate=.2))
        context, tree = self.render(failed)
        fit, = context['ivivc_fit_rows']
        output, = context['output_sections']
        row, = output['candidates']
        self.assertEqual(fit['fits'], 0)
        self.assertIn(f"0 / {fit['total']} studies", fit['notices'][0])
        total = row['n_simulations'] * len(row['points'])
        self.assertGreater(total, fit['total'])
        self.assertTrue(any(f'0 / {total} point calculations' in notice for notice in row['notices']))
        main_notes = [node for node in tree.marked('data-combined-inspection-candidate')
                      if not tree.supporting(node) and node['tag'] == 'p']
        for notice in fit['notices'] + row['notices']:
            self.assertTrue(any(notice in node['text'] for node in main_notes))
        complete = present_combined_result(self.result)
        vivo = next(section for section in complete['recovery_sections'] if section['side'] == 'in_vivo')
        self.assertTrue(all(not row['notices'] for row in vivo['rows']))


if __name__ == '__main__':
    unittest.main()
