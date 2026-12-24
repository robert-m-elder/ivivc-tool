"""Small real requests for optional random starts; no performance benchmark."""

from copy import deepcopy
import tempfile
import unittest
from unittest.mock import Mock, patch
import warnings

import numpy as np

import ivivc_core.fitting as fitting
from ivivc_core import AnalysisError
from ivivc_core.component_fit_cache import fit_component, reuse_component_fits
from study_design_core import IVIVCCalibrationAssessment
from utilities.design_calibration import _assessment_options, _settings as calibration_settings
from utilities.design_combined import (
    _canonical_form, _settings, combined_input_settings, run_combined_generation,
)
from utilities.design_combined_initialization import (
    DEFAULT_RANDOM_STARTS, MAX_RANDOM_STARTS, initialization_description,
)
from utilities.design_combined_results import present_combined_result
from utilities.design_planning import PlanningInputError
from tools.initialization_cases import capture_result, load_capture
from test_component_fit_reuse import FIT_OPTIONS, fake_fit, profile
from test_design_calibration import settings as calibration_form
from test_design_combined import course, form, ivivc_form, run
from test_design_combined_generation import generated_form
from test_design_combined_map import by_key
import test_design_combined_setup_overview as setup_markup


def settings(values, *, generation_only=False):
    choices = combined_input_settings(values, generation_only=generation_only)
    return _settings(values, _canonical_form(values, choices), choices)


class CombinedInitialization(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inputs = dict(in_vivo_source=course(), existing_in_vitro=course(rate=.2))
        cls.model_only = run(ivivc_form(), **cls.inputs)
        cls.random = run(ivivc_form(combined_random_initialization='on'), **cls.inputs)

    def setUp(self):
        context = warnings.catch_warnings()
        context.__enter__()
        warnings.filterwarnings('ignore', message='Mean of empty slice', category=RuntimeWarning)
        self.addCleanup(context.__exit__, None, None, None)

    def test_absent_and_unchecked_options_select_zero_and_ignore_inactive_counts(self):
        for checkbox in (None, '', 'off', 'false', '0'):
            for count in ('invalid inactive count', '', '-1', '201'):
                values = ivivc_form(combined_random_starts=count)
                if checkbox is not None:
                    values['combined_random_initialization'] = checkbox
                before = deepcopy(values)
                chosen = settings(values)
                self.assertFalse(chosen['ivivc_random_initialization'])
                self.assertEqual(chosen['ivivc_random_starts'], 0)
                self.assertEqual(values, before)

    def test_enabled_count_defaults_to_25_and_has_inclusive_boundaries(self):
        for count in (None, '1', '25', str(MAX_RANDOM_STARTS)):
            values = ivivc_form(combined_random_initialization='on')
            if count is not None:
                values['combined_random_starts'] = count
            chosen = settings(values)
            self.assertTrue(chosen['ivivc_random_initialization'])
            self.assertEqual(chosen['ivivc_random_starts'], DEFAULT_RANDOM_STARTS if count is None else int(count))

    def test_invalid_active_count_is_rejected_before_source_fitting(self):
        for count in ('', '0', '-1', '1.5', '1e2', 'NaN', 'Infinity', True, '201'):
            values = ivivc_form(combined_random_initialization='on', combined_random_starts=count)
            with self.subTest(count=count), patch('utilities.design_combined.prepare_combined_environments') as prepare:
                with self.assertRaises(PlanningInputError) as caught:
                    run(values, **self.inputs)
                self.assertEqual(caught.exception.field_id, 'combined_random_starts')
                prepare.assert_not_called()

    def test_recovery_and_generation_ignore_inactive_initialization_controls(self):
        inactive = dict(combined_random_initialization='on', combined_random_starts='invalid inactive count')
        self.assertNotIn('ivivc_random_starts', settings(form(**inactive)))
        generated = run_combined_generation(generated_form(combined_ivivc='on', **inactive),
                                            in_vivo_source=course())
        self.assertFalse(generated.settings['assess_ivivc'])
        self.assertNotIn('ivivc_random_starts', generated.settings)

    def test_legacy_calibration_and_plain_profile_defaults_keep_their_search(self):
        chosen = calibration_settings(calibration_form())
        options = _assessment_options(chosen, warnings=[])
        self.assertEqual(options['analysis_config']['grid_search_num_points'], 25)
        self.assertEqual(fitting._resolved_config(None, None)['grid_search_num_points'], 200)

    def test_default_request_uses_zero_and_enabled_25_matches_the_previous_options(self):
        self.assertEqual(self.model_only.request.ivivc_options['analysis_config']['grid_search_num_points'], 0)
        expected = _assessment_options(self.random.settings, warnings=[])
        np.testing.assert_equal(self.random.request.ivivc_options, expected)
        self.assertEqual(expected['analysis_config']['grid_search_num_points'], 25)
        self.assertEqual(self.model_only.settings['interval_draws'], 8)
        self.assertEqual(self.model_only.settings['n_simulations'], 2)

    def test_real_search_calls_keep_model_starts_and_leave_source_fitting_unchanged(self):
        original = fitting.auto_grid_search
        with patch.object(fitting, 'auto_grid_search', wraps=original) as search:
            result = run(ivivc_form(), **self.inputs)
        self.assertTrue(result.comparison)
        counts = [call.kwargs['num_points'] for call in search.call_args_list]
        self.assertIn(25, counts)  # Source fitting keeps its original policy.
        self.assertIn(0, counts)
        for call in search.call_args_list:
            if call.kwargs['num_points'] == 0:
                starts = np.atleast_2d(call.kwargs['initial_points'])
                self.assertGreater(len(starts), 0)
                self.assertTrue(np.isfinite(starts).all())

    def test_approach1_power_uses_its_hook_without_random_starts(self):
        result = run(ivivc_form(combined_approach='approach1', combined_model='power',
            combined_method='time_mapping', combined_interpolation='default'), **self.inputs)
        self.assertEqual(result.request.ivivc_options['analysis_config']['grid_search_num_points'], 0)
        self.assertTrue(next(iter(result.comparison.results.values())).ivivc.fit_success.all())

    def test_no_automatic_random_retry_after_an_assessment_failure(self):
        observed = []
        def failed(*args, **kwargs):
            observed.append(kwargs['analysis_config']['grid_search_num_points'])
            return IVIVCCalibrationAssessment(errors={
                'fit': AnalysisError.from_exception(RuntimeError('Deterministic fit unavailable.'))})
        with patch('study_design_core.combined_simulation.assess_ivivc_calibration', side_effect=failed):
            result = run(ivivc_form(), **self.inputs)
        self.assertEqual(observed, [0, 0])
        candidate = next(iter(result.comparison.results.values()))
        self.assertFalse(candidate.ivivc.fit_success.any())
        self.assertEqual(result.settings['ivivc_random_starts'], 0)

    def test_initialization_policies_have_distinct_component_cache_entries(self):
        data = profile()
        fitter = Mock(side_effect=fake_fit)
        options = dict(FIT_OPTIONS, observation_uncertainty=data.observation_uncertainty)
        with reuse_component_fits() as cache:
            for count in (0, 0, 25, 25):
                selected = dict(options, analysis_config=dict(options['analysis_config'], grid_search_num_points=count))
                fit_component(fitter, 'in_vitro', data, **selected)
            self.assertEqual(fitter.call_count, 2)
            self.assertEqual(cache.hits, 2)

    def test_completed_settings_overview_and_map_use_submitted_policy(self):
        for result, count in ((self.model_only, 0), (self.random, 25)):
            with self.subTest(count=count):
                presented = present_combined_result(result)
                rows = dict(presented['settings_rows'])
                label = initialization_description(result.settings)
                self.assertEqual(rows['IVIVC initialization'], label)
                self.assertEqual(rows['Additional random starts per fitted IVIVC model'], str(count))
                overview = presented['result_context']['overview']
                analysis = next(part for part in overview['sections'] if part['key'] == 'study_analysis')
                self.assertIn('IVIVC initialization: ' + label + '.', analysis['lines'])
                self.assertIn('IVIVC initialization: ' + label + '.', by_key(overview['map'])['assessed-ivivc']['lines'])

    def test_local_capture_retains_actual_count_for_replay(self):
        for result, count in ((self.model_only, 0), (self.random, 25)):
            with tempfile.TemporaryDirectory() as directory:
                path = capture_result(result, directory, limit=1)
                _, options, cases = load_capture(path)
                self.assertEqual(options['analysis_config']['grid_search_num_points'], count)
                self.assertEqual(len(cases), 1)

    def test_older_retained_settings_are_described_as_the_prior_policy(self):
        self.assertEqual(initialization_description({}),
            'Model-derived starts plus 25 additional random starts per fitted model')


@unittest.skipIf(getattr(setup_markup.CombinedSetupOverviewMarkup, '__unittest_skip__', False),
                     'Template checks require Jinja2.')
class CombinedInitializationMarkup(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        setup_markup.CombinedSetupOverviewMarkup.setUpClass()
        cls.pages = setup_markup.CombinedSetupOverviewMarkup.pages

    def test_advanced_checkbox_starts_off_with_an_inactive_bounded_count(self):
        for page in self.pages:
            controls = {attrs['id']: (tag, attrs, parents) for tag, attrs, parents in page.elements if 'id' in attrs}
            _, checkbox, parents = controls['combined_random_initialization']
            self.assertEqual(checkbox['type'], 'checkbox')
            self.assertNotIn('checked', checkbox)
            self.assertTrue(any(attrs.get('id') == 'calculation-advanced' for _, attrs in parents))
            self.assertTrue(any(attrs.get('data-design-task') == 'combined' for _, attrs in parents))
            _, count, parents = controls['combined_random_starts']
            self.assertEqual((count['value'], count['min'], count['max'], count['step']),
                             (str(DEFAULT_RANDOM_STARTS), '1', str(MAX_RANDOM_STARTS), '1'))
            self.assertIn('disabled', count)
            self.assertIn('required', count)
            self.assertTrue(any('data-combined-random-starts' in attrs and 'hidden' in attrs for _, attrs in parents))
            self.assertIn('combined_random_starts-error', controls)


if __name__ == '__main__':
    unittest.main()
