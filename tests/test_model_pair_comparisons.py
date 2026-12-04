"""Pair comparisons count reused component fits once per environment."""

from copy import deepcopy
from html.parser import HTMLParser
from importlib.util import find_spec
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from utilities.model_evidence import build_relative_evidence_tables, ic_from_n_rss_k


REGISTRY = {name: {'display_name': label} for name, label in (
    ('a', 'Alpha'), ('b', 'Beta'), ('c', 'Gamma'),
)}
EVIDENCE = {
    'in_vitro': {'a': {'n': 8, 'rss': .2, 'n_params': 1},
                 'b': {'n': 8, 'rss': .3, 'n_params': 2},
                 'c': {'n': 8, 'rss': .4, 'n_params': 1}},
    'in_vivo': {'a': {'n': 10, 'rss': .8, 'n_params': 1},
                'b': {'n': 10, 'rss': .5, 'n_params': 2}},
}
CRITERIA = ['aic', 'aicc', 'bic']


def pair_results(*pairs):
    return {
        'approach2:' + first + ('|' + second if first != second else ''): {
            'evidence_data': {'in_vitro': EVIDENCE['in_vitro'][first],
                              'in_vivo': EVIDENCE['in_vivo'][second]},
        } for first, second in pairs
    }


def evidence(results):
    tables, lookup = build_relative_evidence_tables(results, REGISTRY, ['approach2'], CRITERIA)
    return tables['approach2'], lookup


class ModelPairEvidenceTests(unittest.TestCase):
    def test_reused_components_preserve_metrics_and_weights_but_pairs_are_distinct(self):
        baseline = pair_results(('a', 'a'), ('b', 'b'))
        extended = pair_results(('a', 'a'), ('b', 'b'), ('a', 'b'), ('b', 'a'))
        before = deepcopy(extended)
        old, _ = evidence(baseline)
        new, lookup = evidence(extended)

        for source in ('in_vitro', 'in_vivo'):
            self.assertEqual(old[source]['rows'], new[source]['rows'])
            self.assertEqual(len(new[source]['rows']), 2)
        self.assertEqual(len(new['combined']['rows']), 4)
        self.assertEqual(len({row['model_key'] for row in new['combined']['rows']}), 4)
        for criterion in CRITERIA:
            self.assertAlmostEqual(sum(row[criterion + '_weight'] for row in new['combined']['rows']), 1.)
            self.assertNotEqual(old['combined']['rows'][0][criterion + '_weight'],
                                new['combined']['rows'][0][criterion + '_weight'])
        self.assertEqual(extended, before)
        for key in extended:
            self.assertEqual(len(lookup[key]['rows']), 3)

    def test_new_component_changes_only_its_environment_candidate_set(self):
        old, _ = evidence(pair_results(('a', 'a'), ('b', 'b')))
        new, _ = evidence(pair_results(('a', 'a'), ('b', 'b'), ('c', 'a')))
        self.assertEqual(old['in_vivo']['rows'], new['in_vivo']['rows'])
        self.assertEqual(len(new['in_vitro']['rows']), 3)
        for criterion in CRITERIA:
            self.assertEqual(old['in_vitro']['rows'][0][criterion], new['in_vitro']['rows'][0][criterion])
            self.assertNotEqual(old['in_vitro']['rows'][0][criterion + '_weight'],
                                new['in_vitro']['rows'][0][criterion + '_weight'])

    def test_reversed_pairs_keep_correct_components_and_summed_criteria(self):
        tables, lookup = evidence(pair_results(('a', 'b'), ('b', 'a')))
        for key, first, second in (('approach2:a|b', 'a', 'b'), ('approach2:b|a', 'b', 'a')):
            combined, vitro, vivo = lookup[key]['rows']
            self.assertEqual(combined['model'], 'In vitro: ' + REGISTRY[first]['display_name']
                             + ' · In vivo: ' + REGISTRY[second]['display_name'])
            self.assertEqual(vitro['model'], REGISTRY[first]['display_name'])
            self.assertEqual(vivo['model'], REGISTRY[second]['display_name'])
            for criterion in CRITERIA:
                self.assertAlmostEqual(combined[criterion], vitro[criterion] + vivo[criterion])
            self.assertEqual(combined['n'], 18)
            self.assertEqual(combined['k'], 3)
        note = tables['combined']['html']
        self.assertIn('sums of the corresponding component-fit criteria', note)
        self.assertIn('not criteria recalculated from pooled observations', note)
        self.assertIn('do not establish IVIVC transferability or prediction performance', note)

    def test_one_component_without_competitors_stays_in_each_pair_lookup(self):
        tables, lookup = evidence(pair_results(('a', 'a'), ('a', 'b')))
        self.assertEqual(tables['in_vitro']['rows'], [])
        self.assertIn('at least two', tables['in_vitro']['html'])
        for key in ('approach2:a', 'approach2:a|b'):
            rows = lookup[key]['rows']
            self.assertEqual(len(rows), 3)
            self.assertEqual(rows[1]['model'], 'Alpha')
            self.assertEqual(rows[1]['aic'], ic_from_n_rss_k(8, .2, 1)['aic'])
            self.assertTrue(np.isnan(rows[1]['aic_weight']))
            self.assertIn('In vitro fit', lookup[key]['report_html'])

    def test_explicit_identical_pair_does_not_add_a_candidate(self):
        results = pair_results(('a', 'a'), ('b', 'b'))
        results['approach2:a|a'] = results['approach2:a']
        tables, lookup = evidence(results)
        self.assertTrue(all(len(panel['rows']) == 2 for panel in tables.values()))
        self.assertEqual(lookup['approach2:a']['rows'][0]['aic_weight'],
                         lookup['approach2:a|a']['rows'][0]['aic_weight'])

    def test_failed_pair_does_not_exclude_successful_shared_components(self):
        results = {'approach2:a|c': {'error': 'in vivo fit unavailable'}}
        results.update(pair_results(('a', 'a'), ('b', 'b')))
        tables, lookup = evidence(results)
        self.assertTrue(all(len(panel['rows']) == 2 for panel in tables.values()))
        self.assertNotIn('approach2:a|c', lookup)
        self.assertIn('excluded', tables['combined']['html'])

    def test_combined_aicc_requires_both_components_to_be_defined(self):
        results = deepcopy(pair_results(('a', 'b'), ('b', 'a')))
        results['approach2:a|b']['evidence_data']['in_vivo']['n'] = 3
        tables, lookup = evidence(results)
        combined, vitro, vivo = lookup['approach2:a|b']['rows']
        self.assertTrue(vitro['aicc_defined'])
        self.assertFalse(vivo['aicc_defined'])
        self.assertFalse(combined['aicc_defined'])
        self.assertTrue(np.isnan(combined['aicc']))
        self.assertTrue(np.isfinite(combined['aic']))
        self.assertTrue(np.isfinite(combined['bic']))


ENGINE_AVAILABLE = all(find_spec(name) is not None for name in ('plotly', 'uncertainties'))
if ENGINE_AVAILABLE:
    import engine


class TableRows(HTMLParser):
    def __init__(self, html):
        super().__init__()
        self.rows, self.row, self.cell = [], [], None
        self.feed(html)

    def handle_starttag(self, tag, attrs):
        if tag == 'tr':
            self.row = []
        elif tag == 'td':
            self.cell = ''

    def handle_data(self, data):
        if self.cell is not None:
            self.cell += data

    def handle_endtag(self, tag):
        if tag == 'td':
            self.row.append(self.cell.strip())
            self.cell = None
        elif tag == 'tr' and self.row:
            self.rows.append(self.row)


@unittest.skipUnless(ENGINE_AVAILABLE, 'requires declared Plotly and uncertainties dependencies')
class ModelPairDiagnosticTests(unittest.TestCase):
    def results(self):
        def result():
            return {'stats': [pd.DataFrame([{'rmse': .1, 'CV rmse': .2}]),
                              pd.DataFrame([{'rmse': .3, 'CV rmse': .4}])],
                    'params': [{'k': .2}, {'k': .1}],
                    'residuals': [np.array([.1, -.1]), np.array([.2, -.2])],
                    'residual_x': [np.array([0., 1.]), np.array([0., 2.])],
                    'residual_y': [np.array([1., .8]), np.array([1., .7])],
                    'cv_fit_params': [[{'k': .2}], [{'k': .1}]],
                    'parameter_diagnostics_html': [
                        '<div class="parameter-diagnostic-badges"><span>vitro diagnostic</span></div>',
                        '<div class="parameter-diagnostic-badges"><span>vivo diagnostic</span></div>',
                    ]}
        return {'approach2:exponential_normalized': result(),
                'approach2:exponential_normalized|stretched_exponential': result()}

    def test_component_summaries_are_unique_and_do_not_change_statistics(self):
        results = self.results()
        original = deepcopy(results)
        performance, ks = engine.create_comparison(results, 'approach2')
        cv = engine.create_cross_validation_summary(results, 'approach2', ['rmse'])
        with patch.object(engine, '_parameter_diagnostic_table', return_value='<table>') as table:
            engine.create_parameter_diagnostics_summary(results, 'approach2')
        for rows in (TableRows(performance).rows, TableRows(cv).rows):
            self.assertEqual(len(rows), 3)
            self.assertEqual(len({tuple(row[:2]) for row in rows}), 3)
        self.assertEqual(len(table.call_args.args[0]), 3)
        self.assertEqual(ks, [None])
        self.assertIn('held-out observations within that calibration environment', cv)
        for key in results:
            for actual, before in zip(results[key]['stats'], original[key]['stats']):
                pd.testing.assert_frame_equal(actual, before)

    def test_failed_partner_does_not_mask_parameter_diagnostics_from_available_fit(self):
        results = {'approach2:exponential_normalized|stretched_exponential': {'error': 'partner failed'}}
        results['approach2:exponential_normalized'] = self.results()['approach2:exponential_normalized']
        with patch.object(engine, '_parameter_diagnostic_table', return_value='<table>') as table:
            engine.create_parameter_diagnostics_summary(results, 'approach2')
        rows = table.call_args.args[0]
        self.assertEqual(len(rows), 3)
        shared = next(row for row in rows if row['Dataset'] == 'In Vitro')
        self.assertNotIn('Parameter uncertainty unavailable', shared['Fitted parameter diagnostics'])

    def test_unknown_model_error_labels_are_escaped_without_escaping_badges(self):
        html = engine.create_parameter_diagnostics_summary(
            {'approach2:<b>unknown</b>': {'error': 'Unknown model'}}, 'approach2',
        )
        self.assertIn('&lt;b&gt;unknown&lt;/b&gt;', html)
        self.assertNotIn('<b>unknown</b>', html)
        self.assertIn('<span class="evidence-badge', html)

    def test_cv_and_residual_plots_use_each_component_and_remain_attached_to_each_pair(self):
        results = self.results()
        with patch.object(engine, 'create_cv_fit_variability_plotly', return_value={'available': True}) as create:
            engine._attach_cv_fit_variability_plots(results, {'include_cv_fit_variability_plot': True})
        self.assertEqual(create.call_count, 4)
        mixed_vitro, mixed_vivo = create.call_args_list[-2:]
        self.assertIs(mixed_vitro.args[2], engine.models['exponential_normalized']['model_function'])
        self.assertIs(mixed_vivo.args[2], engine.models['stretched_exponential']['model_function'])
        contexts = engine._collect_residual_contexts(results)
        self.assertEqual([item['model_name'] for item in contexts[('approach2', 'in_vitro')]],
                         ['exponential_normalized', 'exponential_normalized'])
        self.assertEqual([item['model_name'] for item in contexts[('approach2', 'in_vivo')]],
                         ['exponential_normalized', 'stretched_exponential'])
        with (patch.object(engine, 'create_residual_plotly', return_value={'plot': 'residual'}) as raw,
              patch.object(engine, 'create_residual_qq_plotly', return_value={'plot': 'qq'}) as qq):
            engine._attach_residual_plots(results)
        self.assertEqual(raw.call_count, 4)
        self.assertEqual(qq.call_count, 4)
        self.assertIn(engine.models['stretched_exponential']['display_name'], raw.call_args.args[3])
        for result in results.values():
            for key in ('cv_fit_variability_plot', 'residual_plot', 'residual_qq_plot'):
                self.assertEqual(len(result[key]), 2)
                self.assertTrue(all(result[key]))


if __name__ == '__main__':
    unittest.main()
