"""Completed maps preserve actual data paths, model roles, and execution state."""
import json
from pathlib import Path
import pickle
import unittest
from unittest.mock import patch

from study_design_core import EmpiricalTimeScaleDistribution
from utilities.design_combined_results import present_combined_result
from test_design_combined import course, form, ivivc_form, run
from test_design_combined_generation import generated_form, partly_feasible_form, timing_window
from test_design_combined_presentation import ResultTree
from test_design_combined_references import source_form
from test_design_reference_sources import courses
from test_design_result_context import context

try:
    from jinja2 import Environment, FileSystemLoader, StrictUndefined
except ImportError:
    Environment = None


def calculation_map(result):
    return context(result, 'combined')['overview']['map']


def nodes(value):
    """Find stages without imposing a particular grouping or visual layout."""
    if isinstance(value, dict):
        if 'state' in value and 'key' in value:
            yield value
        for child in value.values():
            yield from nodes(child)
    elif isinstance(value, list):
        for child in value:
            yield from nodes(child)


def by_key(value):
    return {item['key']: item for item in nodes(value)}


def model_roles(value):
    if isinstance(value, dict):
        if 'role' in value and 'model_name' in value:
            yield value['role'], value['model_name']
        for child in value.values():
            yield from model_roles(child)
    elif isinstance(value, list):
        for child in value:
            yield from model_roles(child)


class CompletedCalculationMap(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.measured = run(in_vivo_source=course())
        cls.fixed = run(form(combined_in_vivo_mode='fixed', combined_in_vivo_source='none'),
                        existing_in_vivo=course(precision=False))

    def test_measured_new_study_separates_assumed_curves_from_study_observations(self):
        item = calculation_map(self.measured)
        stages = by_key(item)
        self.assertTrue(item['assessed'])
        self.assertTrue(item['proposed'])
        self.assertTrue(item['simulated'])
        self.assertFalse(item['retained'])
        self.assertEqual([row['key'] for row in item['references']], ['reference-in_vivo'])
        self.assertEqual(stages['reference-in_vivo']['state'], 'prepared')
        self.assertEqual(stages['simulation']['state'], 'run')
        self.assertEqual(stages['recovery-in_vivo']['state'], 'assessed')
        self.assertIn('0.03', ' '.join(stages['simulation']['lines']))
        self.assertEqual(dict(model_roles(stages['reference-in_vivo'])),
                         {'In vivo source model': 'exponential_normalized'})
        self.assertNotIn('assessed-ivivc', stages)
        self.assertNotIn('in_vitro', json.dumps(item))

    def test_additions_have_a_fixed_retained_path_bypassing_future_simulation(self):
        result = run(form(combined_in_vivo_mode='additions',
                          combined_candidate_0_in_vivo_times='4,8'),
                     in_vivo_source=course(), existing_in_vivo=course(time=(0., 4.)))
        item = calculation_map(result)
        retained, = item['retained']
        self.assertEqual(retained['state'], 'fixed')
        self.assertIn('2 retained data rows', ' '.join(retained['lines']))
        self.assertIn('plus simulated additions', item['observations']['summary'])
        self.assertFalse(list(model_roles(retained)))
        self.assertIn('not resimulated', ' '.join(item['simulation']['lines']))

    def test_retained_only_and_empty_additions_omit_simulation_without_inventing_truth(self):
        empty = run(form(combined_in_vivo_mode='additions', combined_in_vivo_source='existing',
                         combined_candidate_0_in_vivo_times=''), existing_in_vivo=course())
        for result in (self.fixed, empty):
            with self.subTest(mode=result.source_details['in_vivo']['mode']):
                item = calculation_map(result)
                self.assertTrue(item['assessed'])
                self.assertFalse(item['proposed'])
                self.assertIsNone(item['simulation'])
                self.assertFalse(item['references'])
                self.assertIn('no new measurements', item['observations']['summary'])
        item = calculation_map(self.fixed)
        self.assertEqual(item['truth']['state'], 'unavailable')
        self.assertIn('Curve errors are unavailable', ' '.join(by_key(item)['recovery-output-in_vivo']['lines']))
        self.assertEqual(calculation_map(empty)['truth']['references'][0]['state'], 'prepared')

    def test_partial_and_all_failed_generation_keep_request_and_execution_distinct(self):
        partial = run(partly_feasible_form(), in_vitro_source=course(rate=.2), in_vivo_source=course())
        item = calculation_map(partial)
        self.assertIn('2 designs requested; 1 assessed', item['results']['summary'])
        self.assertEqual(len(item['analyses']), 2)
        self.assertEqual(item['simulation']['state'], 'run')
        failed = run(generated_form(combined_candidate_0_in_vivo_number_of_times='1', **timing_window()),
                     in_vivo_source=course())
        item = calculation_map(failed)
        self.assertFalse(item['assessed'])
        self.assertTrue(item['proposed'])
        self.assertFalse(item['simulated'])
        self.assertEqual(item['references'][0]['state'], 'prepared')
        for key in ('simulation', 'observations', 'recovery-in_vivo', 'recovery-output-in_vivo', 'results'):
            self.assertEqual(by_key(item)[key]['state'], 'not_run')
        self.assertIn('none assessed', item['results']['summary'])

    def test_retained_baseline_can_be_assessed_when_all_proposed_generation_failed(self):
        result = run(generated_form(combined_in_vivo_mode='additions',
            combined_candidate_0_in_vivo_kind='manual', combined_candidate_0_in_vivo_times='',
            combined_candidate_1_name='Unavailable proposal',
            combined_candidate_1_in_vivo_kind='generated',
            combined_candidate_1_in_vivo_number_of_times='1',
            combined_candidate_1_in_vivo_replicates='3', **timing_window()),
            existing_in_vivo=course(), in_vivo_source=course())
        item = calculation_map(result)
        self.assertTrue(item['assessed'])
        self.assertTrue(item['proposed'])
        self.assertFalse(item['simulated'])
        self.assertEqual(item['simulation']['state'], 'not_run')
        self.assertEqual(by_key(item)['recovery-in_vivo']['state'], 'assessed')
        self.assertIn('Retained observations only', item['observations']['summary'])

    def test_ivivc_references_and_assessments_keep_models_and_target_roles_separate(self):
        vitro, vivo, target = courses()
        result = run(ivivc_form(**{key: value for key, value in source_form('ivivc').items()
                                  if key.startswith('combined_reference_') or key == 'combined_in_vivo_source'},
            combined_in_vivo_model='exponential', combined_in_vivo_recovery_model='linear',
            combined_assess_target='on', combined_ivivc_in_vivo_model='exponential_normalized'),
            existing_in_vitro=course(rate=.2), prediction=course(time=(1., 3.), rate=.2, precision=False),
            reference_in_vitro=vitro, reference_in_vivo=vivo, reference_prediction=target)
        item = calculation_map(result)
        stages = by_key(item)
        expected = dict(model_roles(stages['reference-in_vivo']))
        self.assertEqual(expected['Generating-reference IVIVC — in vivo model'], 'exponential')
        self.assertEqual(expected['In vivo fitted generating-reference model'], 'exponential')
        self.assertEqual(dict(model_roles(stages['recovery-in_vivo'])),
                         {'In vivo independent recovery model': 'linear'})
        self.assertEqual(dict(model_roles(stages['assessed-ivivc']))['Assessed IVIVC — in vivo model'],
                         'exponential_normalized')
        self.assertIn('Response ratio', stages['assessed-ivivc']['summary'])
        self.assertIn('target in vitro data', stages['reference-in_vivo']['steps'][0]['title'])
        self.assertIn('Independent assessment target', stages['target-output']['steps'][0]['title'])
        self.assertEqual(stages['truth']['state'], 'prepared')
        self.assertTrue(any('In vitro: no generating reference' in line for line in stages['truth']['lines']))
        self.assertEqual(len(list(nodes(item))), len(stages))

    def test_empirical_weight_update_and_retained_source_fit_show_actual_reference_work(self):
        updated = run(source_form(combined_in_vivo_mode='additions',
            combined_in_vivo_reference_update='reweight_prior', combined_candidate_0_in_vivo_times='4,8'),
            existing_in_vivo=course(time=(0., 4.)), scaling_source=course(rate=.2),
            distribution=EmpiricalTimeScaleDistribution([2., 3.], weights=[1., 2.]))
        fitted = run(form(combined_in_vivo_mode='fixed', combined_in_vivo_source='existing',
                          combined_in_vivo_reference_update='reweight_prior'), existing_in_vivo=course())
        reference = by_key(calculation_map(updated))['reference-in_vivo']
        self.assertIn('In vitro time-scaling source model', dict(model_roles(reference)))
        updates = [step for step in reference['steps'] if 'weights once' in step['title']]
        self.assertEqual(len(updates), 1)
        reference = by_key(calculation_map(fitted))['reference-in_vivo']
        self.assertFalse(any('weights once' in step['title'] for step in reference['steps']))
        self.assertEqual(reference['steps'][0]['title'], 'Retained observations')

    def test_generation_only_models_are_not_recovery_and_only_selected_outputs_appear(self):
        for target_only in (False, True):
            result = run(ivivc_form(**generated_form(combined_recover_in_vivo='',
                combined_in_vivo_recovery_model='linear'), combined_approach='approach1',
                combined_model='linear', combined_method='time_mapping', combined_interpolation='default',
                combined_relationship='' if target_only else 'on',
                combined_assess_target='on' if target_only else ''),
                in_vivo_source=course(), existing_in_vitro=course(rate=.2),
                prediction=course(rate=.2, precision=False) if target_only else None)
            stages = by_key(calculation_map(result))
            self.assertEqual(dict(model_roles(stages['allocations'])), {'In vivo schedule-generation model': 'linear'})
            self.assertEqual(dict(model_roles(stages['assessed-ivivc'])), {'Assessed IVIVC — time-mapping model': 'linear'})
            self.assertFalse(any(key.startswith('recovery-') for key in stages))
            self.assertEqual('target-output' in stages, target_only)
            self.assertEqual('relationship-output' in stages, not target_only)

    def test_deterministic_reference_does_not_claim_calibration_model_fits(self):
        vitro, vivo, target = courses()
        result = run(source_form('ivivc', combined_reference_ivivc_approach='approach3',
            combined_reference_ivivc_method='value_scaling'), reference_in_vitro=vitro,
            reference_in_vivo=vivo, reference_prediction=target)
        reference = by_key(calculation_map(result))['reference-in_vivo']
        self.assertEqual(dict(model_roles(reference)),
                         {'In vivo fitted generating-reference model': 'exponential_normalized'})
        self.assertIn('Response scaling', ' '.join(reference['lines']))
        self.assertIn('deterministic', ' '.join(reference['lines']))

    def test_assessed_stage_does_not_claim_that_individual_fits_succeeded(self):
        with patch('study_design_core.curve_recovery.fit_model_once', side_effect=ValueError('Fit unavailable')):
            result = run(in_vivo_source=course())
        candidate, = result.comparison.results.values()
        self.assertFalse(candidate.recovery['in_vivo'].curve_available.any())
        stages = by_key(calculation_map(result))
        self.assertEqual(stages['recovery-in_vivo']['state'], 'assessed')
        self.assertEqual(stages['recovery-output-in_vivo']['state'], 'summaries')

    def test_map_reads_retained_records_without_new_calculations_or_mutation(self):
        before = pickle.dumps(self.measured)
        with patch('study_design_core.fitting.fit_model_once', side_effect=AssertionError('No new fits')), \
                patch('utilities.design_combined.compare_combined_designs', side_effect=AssertionError('No simulation')):
            item = calculation_map(self.measured)
        self.assertEqual(pickle.dumps(self.measured), before)
        json.dumps(item, allow_nan=False)

    @unittest.skipIf(Environment is None, 'Map rendering checks require Jinja2.')
    def test_native_disclosures_are_closed_escaped_and_independent_of_inspection(self):
        payload = present_combined_result(self.measured)
        item = payload['result_context']['overview']['map']
        item['references'][0]['steps'][1]['models'][0]['label'] = '<model-label>'
        item['allocations']['lines'].append('Source <untrusted>& text')
        before = pickle.dumps(payload)
        environment = Environment(loader=FileSystemLoader(Path(__file__).parents[1] / 'templates'),
                                  autoescape=True, undefined=StrictUndefined)
        tree = ResultTree(environment.get_template('design/_combined_results.html').render(**payload))
        self.assertEqual(pickle.dumps(payload), before)
        panel, = tree.marked('data-combined-calculation-map')
        rendered = tree.marked('data-calculation-map-node')
        self.assertEqual(panel['tag'], 'details')
        for stage in [panel] + rendered:
            self.assertNotIn('open', stage['attrs'])
            summary, = [row for row in tree.nodes if row['tag'] == 'summary' and row['ancestors'][-1] is stage]
            self.assertNotEqual(summary['attrs'].get('tabindex'), '-1')
        self.assertEqual(len(rendered), len(list(nodes(item))))
        self.assertEqual({row['attrs']['data-calculation-map-node'] for row in rendered}, set(by_key(item)))
        self.assertIn('Source <untrusted>& text', panel['text'])
        self.assertIn('<model-label>', panel['text'])
        self.assertFalse(any(row['tag'] in ('untrusted', 'model-label') for row in tree.nodes))
        children = [row for row in tree.nodes if panel in row['ancestors']]
        self.assertFalse(any(row['tag'] in ('input', 'select', 'button', 'script') for row in children))
        self.assertFalse(any('data-combined-inspection-candidate' in row['attrs'] for row in children))
        self.assertEqual(tree.marked('data-calculation-map-phase')[0]['attrs']['data-calculation-map-phase'], 'completed')


if __name__ == '__main__':
    unittest.main()
