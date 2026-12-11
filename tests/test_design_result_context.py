"""Concise result context distinguishes assumed references and actual studies."""
from copy import deepcopy
import json
import unittest
from unittest.mock import patch

import numpy as np

from study_design_core import EmpiricalTimeScaleDistribution
from utilities.design_result_context import build_result_context
from utilities.design_result_details import build_result_details
from utilities.design_planning import run_measured_planning
from test_design_planning import settings as planning_settings, source as planning_source
from test_design_reference_planning import form as reference_form, inputs, run as reference_run
from test_design_adaptive_planning import options as adaptive_options, completed, quiet
from test_design_calibration import run as calibration_run, settings as calibration_settings, course as calibration_course
from test_design_combined import course, form, ivivc_form, run
from test_design_combined_generation import generated_form, timing_window
from test_design_combined_references import source_form
from test_design_reference_sources import courses


def context(result, task):
    models = build_result_details(result, task)['model_descriptions']
    return build_result_context(result, task, models)


class DesignResultContext(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.planning = run_measured_planning(planning_source(), planning_settings(
            n_simulations='2', reference_draws='4', min_times='3', max_times='3'))
        cls.calibration = calibration_run()
        cls.vitro, cls.vivo, cls.target = inputs()

    def assert_context(self, item):
        self.assertTrue(item['narrative'])
        self.assertTrue(item['choices'])
        self.assertTrue(item['interpretation'])
        json.dumps(item, allow_nan=False)

    def test_measured_planning_uses_registered_names_without_claiming_observed_target_data(self):
        before = deepcopy(self.planning.settings)
        with patch('study_design_core.fitting.fit_model_once', side_effect=AssertionError('Presentation cannot fit')):
            item = context(self.planning, 'study')
        self.assert_context(item)
        text = ' '.join(item['narrative'])
        self.assertIn('measured in vivo source data', text)
        self.assertIn('assumed in vivo reference', text)
        self.assertIn('simulating new measurements', text)
        self.assertIn('recovery model', text)
        self.assertNotIn('IVIVC', text)
        self.assertIn('Linear', dict(item['choices'])['Generation and recovery model'])
        self.assertNotIn('linear', dict(item['choices'])['Generation and recovery model'])
        self.assertIn('2 simulated studies per assessed design', item['calculation'])
        self.assertEqual(before, self.planning.settings)

    def test_planning_derived_references_distinguish_prediction_and_time_scaling(self):
        arguments = dict(n_simulations='2', reference_draws='4', min_times='3', max_times='3')
        ivivc = reference_run(reference_form('ivivc', **arguments),
                              in_vitro=self.vitro, in_vivo=self.vivo, prediction=self.target)
        scaled = reference_run(reference_form('scaling', **arguments), scaling_source=self.vitro,
                               distribution=EmpiricalTimeScaleDistribution([2., 3.], weights=[1., 3.]))
        for result in (ivivc, scaled):
            item = context(result, 'study')
            self.assert_context(item)
            self.assertNotIn('measured in vivo source data', ' '.join(item['narrative']))
            self.assertIn('Linear', dict(item['choices'])['Generation and recovery model'])
            self.assertIn('Exponential', dict(item['choices'])['Reference-building models'])
        self.assertIn('reference-building IVIVC', context(ivivc, 'study')['narrative'][0])
        self.assertIn('target in vitro data', context(ivivc, 'study')['narrative'][0])
        self.assertIn('time-scale ratios', context(scaled, 'study')['narrative'][0])

    def test_retained_only_planning_does_not_claim_new_measurements(self):
        result = quiet(run_measured_planning, None,
                       adaptive_options(last_time='2', min_times='3', max_times='3',
                                        n_simulations='2', reference_draws='4'), completed=completed())
        item = context(result, 'study')
        self.assert_context(item)
        text = ' '.join(item['narrative'])
        self.assertIn('retained in vivo observations', text)
        self.assertIn('no new measurements were simulated', text)
        self.assertNotIn('simulating new measurements', text)
        self.assertEqual(dict(item['choices'])['Reference source'], 'Retained in vivo observations')

    def test_calibration_retained_and_new_measurements_are_distinct(self):
        item = context(self.calibration, 'calibration')
        self.assert_context(item)
        text = ' '.join(item['narrative'])
        self.assertIn('retained in vitro observations', text)
        self.assertIn('measured in vivo source data', text)
        self.assertIn('Retained observations stayed fixed', text)
        self.assertIn('only proposed measurements were simulated', text)
        self.assertIn('the IVIVC relationship', text)
        self.assertNotIn('independent target predictions', text)
        self.assertIn('Assessed IVIVC models', dict(item['choices']))
        self.assertIn('2 simulated studies per assessed design', item['calculation'])

    def test_calibration_zero_additions_and_fixed_combined_have_no_new_measurement_claim(self):
        calibration = calibration_run(calibration_settings(
            cal_in_vivo_mode='additions', cal_in_vivo_source='existing', cal_in_vitro_source='none',
            cal_candidate_0_in_vivo_times=''), existing_in_vivo=calibration_course(in_vivo=True))
        fixed = run(ivivc_form(combined_in_vivo_mode='fixed', combined_in_vivo_source='none'),
                    existing_in_vitro=course(rate=.2), existing_in_vivo=course())
        for result, task in ((calibration, 'calibration'), (fixed, 'combined')):
            item = context(result, task)
            self.assert_context(item)
            text = ' '.join(item['narrative'])
            self.assertIn('no new measurements were simulated', text)
            self.assertNotIn('only proposed measurements were simulated', text)
            self.assertIn('without an assumed generating reference', text)
            self.assertTrue(any('missing generating truth' in value for value in item['interpretation']))
            self.assertNotIn('none assessed', item['calculation'])

    def test_combined_source_ivivc_is_distinct_from_assessed_ivivc(self):
        vitro, vivo, target = courses()
        result = run(source_form('ivivc', combined_ivivc='on', combined_approach='approach2',
            combined_ivivc_in_vitro_model='exponential', combined_ivivc_in_vivo_model='exponential_normalized',
            combined_method='value_ratio', combined_relationship='on',
            combined_in_vitro_mode='fixed', combined_in_vitro_source='none',
            combined_evaluation_times='1,3', combined_interval_draws='8'),
            existing_in_vitro=course(rate=.2), reference_in_vitro=vitro,
            reference_in_vivo=vivo, reference_prediction=target)
        item = context(result, 'combined')
        self.assert_context(item)
        choices = dict(item['choices'])
        self.assertIn('reference-building IVIVC', item['narrative'][0])
        self.assertIn('Assessed IVIVC models', choices)
        self.assertIn('Reference-building models', choices)
        self.assertIn('in vivo curve recovery', choices['Assessments'])
        self.assertIn('the IVIVC relationship', choices['Assessments'])
        self.assertNotEqual(choices['Reference-building models'], choices['Assessed IVIVC models'])

    def test_all_failed_generation_describes_requested_work_without_claiming_execution(self):
        result = run(generated_form(combined_candidate_0_in_vivo_number_of_times='1', **timing_window()),
                     in_vivo_source=course())
        self.assertIsNone(result.comparison)
        item = context(result, 'combined')
        self.assert_context(item)
        text = ' '.join(item['narrative'])
        self.assertIn('requested assessments were not simulated', text)
        self.assertNotIn('Simulated studies compared', text)
        self.assertIn('none assessed', item['calculation'])
        self.assertIn('1 design requested', item['calculation'])
        self.assertTrue(any('assumptions' in value for value in item['interpretation']))
        self.assertTrue(any('overall ranking' in value for value in item['interpretation']))

    def test_infeasible_planning_sizes_stay_in_requested_count(self):
        result = quiet(run_measured_planning, None,
            adaptive_options(include_even='off', min_times='3', max_times='5',
                n_simulations='2', reference_draws='4', timing_0_kind='latest_before',
                timing_0_upper_mode='milestone', timing_0_upper_fraction='.99',
                timing_0_upper_quantile='.99'), completed=completed())
        self.assertEqual(result.schedules, {})
        self.assertIsNone(result.comparison)
        item = context(result, 'study')
        self.assertIn('3 designs requested', item['calculation'])
        self.assertIn('none assessed', item['calculation'])
        self.assertIn('No candidate schedules were assessed', ' '.join(item['narrative']))

    def test_ivivc_only_generated_combined_keeps_schedule_model_choice(self):
        result = run(ivivc_form(**generated_form(combined_recover_in_vivo='',
            combined_in_vivo_recovery_model='linear')),
            in_vivo_source=course(), existing_in_vitro=course(rate=.2))
        self.assertFalse(result.settings['recovery_models'])
        item = context(result, 'combined')
        self.assert_context(item)
        choices = dict(item['choices'])
        self.assertIn('Linear', choices['Schedule-generation models'])
        self.assertNotIn('Generation and recovery models', choices)
        self.assertNotIn('curve recovery', choices['Assessments'])


if __name__ == '__main__':
    unittest.main()
