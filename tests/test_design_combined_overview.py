"""The completed overview preserves calculation roles, scope, and availability."""
import json
from pathlib import Path
import pickle
import unittest
from unittest.mock import patch

from ivivc_core import ResolvedObservationUncertainty, TimeCourse
from study_design_core import EmpiricalTimeScaleDistribution
from utilities.design_combined import run_combined_comparison
from utilities.design_combined_results import present_combined_result
from test_design_combined import course, form, ivivc_form, run
from test_design_combined_generation import generated_form, partly_feasible_form, timing_window
from test_design_combined_presentation import ResultTree
from test_design_combined_references import source_form
from test_design_combined_systematic import systematic_form, execute
from test_design_reference_sources import courses
from test_design_result_context import context

try:
    from jinja2 import Environment, FileSystemLoader, StrictUndefined
except ImportError:
    Environment = None


SECTION_KEYS = ('purpose', 'expected_behavior', 'retained_measurements',
                'compared_designs', 'study_analysis', 'calculated_results')


def sections(result):
    return {item['key']: item for item in context(result, 'combined')['overview']['sections']}


def text(section):
    return ' '.join(section['lines'])


def models(section):
    return {item['role']: item['model_name'] for item in section['models']}


class CompletedCombinedOverview(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.measured = run(in_vivo_source=course())
        cls.fixed = run(form(combined_in_vivo_mode='fixed', combined_in_vivo_source='none'),
                        existing_in_vivo=course(precision=False))

    def test_six_sections_use_retained_records_without_fitting_or_mutating_results(self):
        before = pickle.dumps(self.measured)
        with patch('study_design_core.fitting.fit_model_once', side_effect=AssertionError('No new fit')):
            item = context(self.measured, 'combined')
        self.assertEqual(pickle.dumps(self.measured), before)
        overview = item['overview']
        self.assertEqual(tuple(part['key'] for part in overview['sections']), SECTION_KEYS)
        self.assertEqual(len({part['label'] for part in overview['sections']}), 6)
        rows = {part['key']: part for part in overview['sections']}
        self.assertIn('in vivo curve recovery', text(rows['purpose']))
        self.assertIn('measured in vivo source data', text(rows['expected_behavior']))
        self.assertEqual(models(rows['expected_behavior']), {'In vivo source model': 'exponential_normalized'})
        self.assertEqual(models(rows['study_analysis']),
                         {'In vivo independent recovery model': 'exponential_normalized'})
        self.assertNotIn('IVIVC', text(rows['study_analysis']))
        self.assertIn('no retained measurements', text(rows['retained_measurements']))
        self.assertIn('n = 3', text(rows['compared_designs']))
        self.assertIn('1 assessed', text(rows['calculated_results']))
        self.assertIn('2 simulated studies', text(rows['calculated_results']))
        self.assertIn('T50, T90', text(rows['calculated_results']))
        json.dumps(overview, allow_nan=False)

    def test_additions_preserve_rows_and_do_not_treat_them_as_independent_units(self):
        # Three means include a repeated retained time and omit historical n.
        old = course(time=(0., 0., 4.))
        old = TimeCourse(old.time, old.value, observation_uncertainty=ResolvedObservationUncertainty(
            old.observation_uncertainty.sigma, response_kind='mean', source='supplied_sem'))
        result = run(form(combined_in_vivo_mode='additions',
                          combined_candidate_0_in_vivo_times='4,8',
                          combined_in_vitro_source='inactive invalid source'),
                     in_vivo_source=course(), existing_in_vivo=old)
        rows = sections(result)
        self.assertIn('3 retained data rows', text(rows['retained_measurements']))
        self.assertIn('counts were not reported', text(rows['retained_measurements']))
        self.assertIn('only proposed measurements were simulated', text(rows['purpose']))
        self.assertNotIn('In vitro', json.dumps(rows))
        self.assertIn('Add to retained observations', text(rows['compared_designs']))
        self.assertEqual(len(result.analyzed_existing['in_vivo'].time), 3)

    def test_retained_only_and_empty_additions_do_not_claim_simulated_new_measurements(self):
        empty = run(form(combined_in_vivo_mode='additions', combined_in_vivo_source='existing',
                         combined_candidate_0_in_vivo_times=''), existing_in_vivo=course())
        for result in (self.fixed, empty):
            with self.subTest(mode=result.source_details['in_vivo']['mode']):
                rows = sections(result)
                self.assertIn('no new measurements were simulated', text(rows['purpose']))
                self.assertNotIn('n =', text(rows['compared_designs']))
                self.assertIn('1 assessed', text(rows['calculated_results']))
        fixed = context(self.fixed, 'combined')
        self.assertIn('without an assumed generating reference', text(sections(self.fixed)['expected_behavior']))
        self.assertFalse(sections(self.fixed)['expected_behavior']['models'])
        self.assertTrue(any('missing generating truth' in line for line in fixed['interpretation']))

    def test_requested_counts_include_failed_generated_candidates(self):
        result = run(partly_feasible_form(), in_vitro_source=course(rate=.2), in_vivo_source=course())
        rows = sections(result)
        self.assertEqual(len(result.designs), 1)
        self.assertIn('2 from named designs', text(rows['compared_designs']))
        self.assertIn('N = 1, 3', text(rows['compared_designs']))
        self.assertIn('2 designs requested; 1 assessed', text(rows['calculated_results']))
        for side in ('In vitro', 'In vivo'):
            self.assertIn(side + ' schedule-generation model', models(rows['compared_designs']))
            self.assertIn(side + ' recovery model', models(rows['study_analysis']))

    def test_all_failed_generation_names_requested_assessments_without_claiming_study_analysis(self):
        result = run(generated_form(combined_candidate_0_in_vivo_number_of_times='1', **timing_window()),
                     in_vivo_source=course())
        self.assertIsNone(result.comparison)
        rows = sections(result)
        self.assertIn('in vivo curve recovery', text(rows['purpose']))
        self.assertIn('requested assessments were not simulated', text(rows['purpose']))
        self.assertIn('No study analyses ran', text(rows['study_analysis']))
        self.assertIn('none assessed', text(rows['calculated_results']))
        self.assertIn('N = 1', text(rows['compared_designs']))
        self.assertIn('1 timing requirement', text(rows['compared_designs']))
        self.assertTrue(rows['expected_behavior']['models'])
        self.assertTrue(rows['study_analysis']['models'])

    def test_independent_sweep_describes_each_environment_and_generation_count_meaning(self):
        result = execute(run_combined_comparison, systematic_form(
            combined_sweep_mode='independent', combined_sweep_in_vitro_number_of_times='3',
            combined_sweep_in_vitro_replicates='1,2', combined_sweep_in_vivo_number_of_times='4',
            combined_sweep_in_vivo_replicates='2,3'))
        rows = sections(result)
        self.assertIn('4 systematic; 0 from named designs', text(rows['compared_designs']))
        self.assertIn('Independent counts', text(rows['compared_designs']))
        vitro, = [line for line in rows['compared_designs']['lines'] if line.startswith('In vitro:')]
        vivo, = [line for line in rows['compared_designs']['lines'] if line.startswith('In vivo:')]
        self.assertIn('N = 3', vitro)
        self.assertIn('n = 1, 2', vitro)
        self.assertIn('N = 4', vivo)
        self.assertIn('n = 2, 3', vivo)
        self.assertIn('including a proposed zero', text(rows['compared_designs']))
        self.assertIn('retained times are separate', text(rows['compared_designs']))

    def test_ivivc_reference_recovery_and_assessment_keep_their_roles_and_target_inputs(self):
        vitro, vivo, target = courses()
        result = run(ivivc_form(**{key: value for key, value in source_form('ivivc').items()
                                  if key.startswith('combined_reference_') or key == 'combined_in_vivo_source'},
            combined_in_vivo_model='exponential', combined_in_vivo_recovery_model='linear',
            combined_assess_target='on', combined_ivivc_in_vivo_model='exponential_normalized'),
            existing_in_vitro=course(rate=.2), prediction=course(time=(1., 3.), rate=.2, precision=False),
            reference_in_vitro=vitro, reference_in_vivo=vivo, reference_prediction=target)
        rows = sections(result)
        expected, analysis = models(rows['expected_behavior']), models(rows['study_analysis'])
        self.assertEqual(expected['Generating-reference IVIVC — in vivo model'], 'exponential')
        self.assertEqual(expected['In vivo fitted generating-reference model'], 'exponential')
        self.assertEqual(analysis['In vivo independent recovery model'], 'linear')
        self.assertEqual(analysis['Assessed IVIVC — in vivo model'], 'exponential_normalized')
        self.assertIn('reference-building IVIVC', text(rows['expected_behavior']))
        self.assertIn('Reference-building target data have a separate role', text(rows['study_analysis']))
        self.assertIn('independent target predictions', text(rows['purpose']))
        self.assertIn('Retained observations only', text(rows['compared_designs']))

    def test_empirical_update_and_retained_source_fit_have_distinct_reference_roles(self):
        ratios = EmpiricalTimeScaleDistribution([2., 3.], weights=[1., 2.])
        updated = run(source_form(combined_in_vivo_mode='additions',
            combined_in_vivo_reference_update='reweight_prior', combined_candidate_0_in_vivo_times='4,8'),
            existing_in_vivo=course(time=(0., 4.)), scaling_source=course(rate=.2), distribution=ratios)
        fitted = run(form(combined_in_vivo_mode='fixed', combined_in_vivo_source='existing',
                          combined_in_vivo_reference_update='reweight_prior'), existing_in_vivo=course())
        rows = sections(updated)
        self.assertIn('time-scale ratios', text(rows['expected_behavior']))
        self.assertIn('weights once', text(rows['expected_behavior']))
        self.assertIn('In vitro time-scaling source model', models(rows['expected_behavior']))
        fitted_rows = sections(fitted)
        self.assertIn('fitted to the retained in vivo observations', text(fitted_rows['expected_behavior']))
        self.assertNotIn('weights once', text(fitted_rows['expected_behavior']))

    def test_ivivc_only_generation_and_approach1_do_not_acquire_recovery_models_or_endpoints(self):
        result = run(ivivc_form(**generated_form(combined_recover_in_vivo='',
            combined_in_vivo_recovery_model='linear'), combined_approach='approach1',
            combined_model='linear', combined_method='time_mapping', combined_interpolation='default'),
            in_vivo_source=course(), existing_in_vitro=course(rate=.2))
        rows = sections(result)
        self.assertEqual(models(rows['compared_designs']), {'In vivo schedule-generation model': 'linear'})
        self.assertEqual(models(rows['study_analysis']), {'Assessed IVIVC — time-mapping model': 'linear'})
        self.assertNotIn('curve recovery', text(rows['purpose']))
        self.assertNotIn('endpoints', text(rows['calculated_results']))

    @unittest.skipIf(Environment is None, 'Overview rendering checks require Jinja2.')
    def test_completed_overview_is_visible_escaped_and_does_not_change_result_payloads(self):
        payload = present_combined_result(self.measured)
        overview = payload['result_context']['overview']
        overview['sections'][1]['lines'].append('Source <untrusted>& text')
        overview['sections'][1]['models'][0]['label'] = '<model-label>'
        before = pickle.dumps(payload)
        environment = Environment(loader=FileSystemLoader(Path(__file__).parents[1] / 'templates'),
                                  autoescape=True, undefined=StrictUndefined)
        tree = ResultTree(environment.get_template('design/_combined_results.html').render(**payload))
        self.assertEqual(pickle.dumps(payload), before)
        visible, = tree.marked('data-combined-calculation-overview')
        self.assertFalse(any(node['tag'] == 'details' for node in visible['ancestors']))
        self.assertEqual(tuple(node['attrs']['data-combined-overview-section']
                               for node in tree.marked('data-combined-overview-section')), SECTION_KEYS)
        self.assertIn('Source <untrusted>& text', visible['text'])
        self.assertIn('<model-label>', visible['text'])
        self.assertFalse(any(node['tag'] in ('untrusted', 'model-label') for node in tree.nodes))
        for section in overview['sections']:
            for model in section['models']:
                self.assertIn(model['role'] + ': ' + model['label'], visible['text'])
        complete, = tree.marked('data-design-complete-settings')
        self.assertNotIn('open', complete['attrs'])
        # Shared context must not acquire the markers used to filter selected
        # candidate details and plots.
        self.assertFalse(any('data-combined-inspection-candidate' in node['attrs']
                             for node in tree.nodes if visible in node['ancestors']))


if __name__ == '__main__':
    unittest.main()
