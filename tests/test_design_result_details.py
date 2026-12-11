"""Model roles and active settings describe retained inputs without refitting."""
from copy import deepcopy
import json
import unittest
from unittest.mock import patch

import numpy as np

from ivivc_core import get_model_spec
from study_design_core import EmpiricalTimeScaleDistribution
from utilities.design_result_details import build_result_details
from utilities.design_planning import run_measured_planning
from test_design_planning import settings as planning_settings, source as planning_source
from test_design_reference_planning import form as reference_form, inputs, run as reference_run
from test_design_calibration import (
    run as calibration_run, settings as calibration_settings, course as calibration_course,
)
from test_design_combined import course, form, run
from test_design_combined_generation import generated_form, timing_window
from test_design_combined_references import source_form
from test_design_reference_sources import courses


def all_rows(details):
    return {label: value for group in details['settings_groups'] for label, value in group['rows']}


class DesignResultDetails(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.planning = run_measured_planning(planning_source(), planning_settings(
            n_simulations='2', reference_draws='4', min_times='3', max_times='3',
            manual_schedules='Named: 0,2,4'))
        cls.calibration = calibration_run(calibration_settings(
            cal_ivivc_in_vitro_model='exponential_normalized', cal_ivivc_in_vivo_model='exponential'))
        cls.combined = run(generated_form(
            combined_in_vivo_model='exponential_normalized',
            combined_in_vivo_recovery_model='linear',
            combined_in_vivo_observation_kind='constant_cv',
            combined_in_vivo_observation_value='.12', combined_in_vivo_minimum_sd='.02'),
            in_vivo_source=course())
        cls.vitro, cls.vivo, cls.target = inputs()

    def assert_registered_models(self, details):
        for item in details['model_descriptions']:
            spec = get_model_spec(item['model_name'])
            self.assertEqual(item['label'], spec.display_name)
            self.assertEqual(item['equation'], spec.latex_equation or '')
        self.assertEqual(len({(item['role'], item['model_name']) for item in details['model_descriptions']}),
                         len(details['model_descriptions']))
        json.dumps(details, allow_nan=False)

    def test_measured_planning_keeps_source_generation_and_recovery_roles(self):
        result = self.planning
        before = deepcopy(result.settings)
        with patch('study_design_core.fitting.fit_model_once', side_effect=AssertionError('No fitting in presentation')):
            details = build_result_details(result, 'study')
        self.assert_registered_models(details)
        models = {item['role']: item['model_name'] for item in details['model_descriptions']}
        self.assertEqual(models, {'In vivo schedule-generation and recovery model': 'linear',
                                  'In vivo measured-source model': 'linear'})
        self.assertEqual(all_rows(details)['Manual schedules'], 'Named: 0, 2, 4')
        self.assertEqual(all_rows(details)['Minimum / maximum total sampling times'], '3 / 3')
        self.assertEqual(result.settings, before)

    def test_calibration_pair_keeps_both_environment_models_and_source_roles(self):
        details = build_result_details(self.calibration, 'calibration')
        self.assert_registered_models(details)
        models = {item['role']: item['model_name'] for item in details['model_descriptions']}
        self.assertEqual(models['Assessed IVIVC — in vitro model'], 'exponential_normalized')
        self.assertEqual(models['Assessed IVIVC — in vivo model'], 'exponential')
        self.assertEqual(models['In vivo source model'], 'exponential_normalized')
        self.assertEqual(all_rows(details)['Relationship evaluation times'], '0, 2, 4')
        fixed = next(group for group in details['settings_groups'] if group['label'].startswith('In vitro active'))
        self.assertFalse(any('Future' in label or 'future' in label for label, value in fixed['rows']))

    def test_combined_source_and_generation_recovery_models_are_distinct(self):
        before = self.combined.comparison.results[next(iter(self.combined.designs))].recovery['in_vivo'].fitted_curves.copy()
        details = build_result_details(self.combined, 'combined')
        self.assert_registered_models(details)
        models = {item['role']: item['model_name'] for item in details['model_descriptions']}
        self.assertEqual(models, {'In vivo source model': 'exponential_normalized',
                                  'In vivo schedule-generation and recovery model': 'linear'})
        values = all_rows(details)
        self.assertEqual(values['Future individual CV (fraction)'], '0.12')
        self.assertEqual(values['Minimum future individual SD (floor)'], '0.02')
        self.assertEqual(values['Opportunity step'], '1')
        self.assertEqual(values['Mandatory times'], '0')
        self.assertFalse(any('Assessed IVIVC' in item['role'] for item in details['model_descriptions']))
        np.testing.assert_array_equal(before, self.combined.comparison.results[next(iter(self.combined.designs))].recovery['in_vivo'].fitted_curves)

    def test_derived_planning_keeps_reference_models_separate_and_approach3_has_no_equation(self):
        ivivc = reference_run(reference_form('ivivc', n_simulations='2', reference_draws='4',
            min_times='3', max_times='3', ivivc_in_vitro_model='exponential_normalized',
            ivivc_in_vivo_model='exponential'), in_vitro=self.vitro, in_vivo=self.vivo, prediction=self.target)
        details = build_result_details(ivivc, 'study')
        models = {item['role']: item['model_name'] for item in details['model_descriptions']}
        self.assertEqual(models['In vivo schedule-generation and recovery model'], 'linear')
        self.assertEqual(models['Generating-reference IVIVC — in vitro model'], 'exponential_normalized')
        self.assertEqual(models['Generating-reference IVIVC — in vivo model'], 'exponential')
        self.assertIn('Generating-reference prediction method', all_rows(details))
        deterministic = reference_run(reference_form('ivivc', n_simulations='2', reference_draws='4',
            min_times='3', max_times='3', ivivc_approach='approach3', ivivc_method='value_scaling'),
            in_vitro=self.vitro, in_vivo=self.vivo, prediction=self.target)
        details = build_result_details(deterministic, 'study')
        self.assertEqual(len(details['model_descriptions']), 1)
        self.assertEqual(all_rows(details)['Generating-reference IVIVC selection'], 'approach3')
        self.assertEqual(all_rows(details)['Deterministic generating-reference construction'], 'Yes')

    def test_combined_derived_reference_and_assessed_pairs_have_distinct_roles(self):
        vitro, vivo, target = courses()
        result = run(source_form('ivivc', combined_ivivc='on', combined_approach='approach2',
            combined_ivivc_in_vitro_model='exponential', combined_ivivc_in_vivo_model='exponential_normalized',
            combined_method='value_ratio', combined_relationship='on',
            combined_in_vitro_mode='fixed', combined_in_vitro_source='none',
            combined_evaluation_times='1,3', combined_interval_draws='8'),
            existing_in_vitro=course(rate=.2), reference_in_vitro=vitro,
            reference_in_vivo=vivo, reference_prediction=target)
        details = build_result_details(result, 'combined')
        self.assert_registered_models(details)
        models = {item['role']: item['model_name'] for item in details['model_descriptions']}
        self.assertEqual(models['Assessed IVIVC — in vitro model'], 'exponential')
        self.assertEqual(models['Assessed IVIVC — in vivo model'], 'exponential_normalized')
        self.assertEqual(models['Generating-reference IVIVC — in vitro model'], 'exponential_normalized')
        self.assertEqual(models['Generating-reference IVIVC — in vivo model'], 'exponential')
        self.assertEqual(models['In vivo independent recovery model'], 'exponential_normalized')

    def test_scaled_source_model_and_extrapolation_setting_are_retained(self):
        scaled = reference_run(reference_form('scaling', n_simulations='2', reference_draws='4',
            min_times='3', max_times='3'), scaling_source=self.vitro,
            distribution=EmpiricalTimeScaleDistribution([2., 3.], weights=[1., 3.]))
        details = build_result_details(scaled, 'study')
        self.assert_registered_models(details)
        models = {item['role']: item['model_name'] for item in details['model_descriptions']}
        self.assertEqual(models['In vitro time-scaling source model'], 'exponential_normalized')
        self.assertEqual(all_rows(details)['Fitted source extrapolation allowed'], 'No')
        self.assertEqual(all_rows(details)['Positive-weight ratio records'], '2')

    def test_unavailable_reference_omits_inactive_models_and_failed_generation_keeps_variability(self):
        fixed = run(form(combined_in_vivo_mode='fixed', combined_in_vivo_source='none',
            combined_in_vivo_model='inactive junk'), existing_in_vivo=course())
        details = build_result_details(fixed, 'combined')
        self.assertEqual([item['role'] for item in details['model_descriptions']], ['In vivo independent recovery model'])
        self.assertEqual(all_rows(details)['Source of expected behavior'], 'No generating reference')
        failed = run(generated_form(combined_candidate_0_in_vivo_number_of_times='1',
            combined_in_vivo_observation_kind='constant_cv', combined_in_vivo_observation_value='.2',
            combined_in_vivo_minimum_sd='.03', **timing_window()), in_vivo_source=course())
        self.assertEqual(failed.designs, {})
        self.assertEqual(failed.source_details['in_vivo']['future_model'].kind, 'constant_cv')
        details = build_result_details(failed, 'combined')
        self.assertEqual(all_rows(details)['Future individual CV (fraction)'], '0.2')
        self.assertEqual(all_rows(details)['Minimum future individual SD (floor)'], '0.03')
        self.assertTrue(any(group['label'] == 'In vivo timing definitions' for group in details['settings_groups']))

    def test_independent_target_precision_and_transform_are_retained(self):
        target = calibration_course(scale=10.)
        result = calibration_run(calibration_settings(cal_assess_target='on',
            cal_normalization='min_max'), prediction=target)
        details = build_result_details(result, 'calibration')
        group = next(item for item in details['settings_groups'] if item['label'] == 'Independent target inputs')
        rows = dict(group['rows'])
        self.assertEqual(rows['Target input rows'], '5')
        self.assertEqual(rows['Target input precision'], 'SEM')
        self.assertEqual(rows['Reported target independent-count range'], '4, 4')
        source = result.settings['target_input']
        np.testing.assert_allclose(source['supplied_sigma_range'], [.25, .25])
        self.assertLess(source['analyzed_sigma_range'][0], source['supplied_sigma_range'][0])
        self.assertEqual(rows['Supplied target uncertainty range'], '0.25, 0.25')
        self.assertNotEqual(rows['Supplied target uncertainty range'], rows['Analyzed target uncertainty range'])
        self.assertEqual(all_rows(details)['Fitted source extrapolation allowed'], 'No')
        self.assertEqual(all_rows(details)['Fitted source extrapolation used'], 'No')
        json.dumps(details, allow_nan=False)


if __name__ == '__main__':
    unittest.main()
