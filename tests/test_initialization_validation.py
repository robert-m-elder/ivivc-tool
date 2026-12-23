"""Tiny script checks only: no full UI workload or large initialization sweep."""

from copy import deepcopy
from dataclasses import replace
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import warnings

import numpy as np

import ivivc_core.fitting as fitting
from ivivc_core import Approach2ModelPair, ResolvedObservationUncertainty, TimeCourse
from tools.initialization_cases import capture_result, decode, encode, load_capture
from tools.validate_initialization import (
    compare, initialization_policy, install_capture, main, run_one, save_report, validate,
)
from utilities.evaluation import _sample_log_uniform_real_space
from utilities.design_combined import run_combined_comparison
from test_design_combined import course, ivivc_form
from test_study_design_calibration_assessment import calibration_pair


CONFIG = dict(cv_scheme='none', grid_search_num_points=2, grid_search_num_cores=1,
              grid_search_param_min=-1., grid_search_param_max=1., grid_search_random_state=13)


def case():
    vitro, vivo = calibration_pair()
    return dict(case_id='C001-S001', candidate=1, study=1,
                in_vitro=vitro, in_vivo=vivo, truth={'relationship': np.array([1., 1.])})


def options():
    return dict(model_name='exponential', method='value_ratio', evaluation_times=np.array([1., 2.]),
                selected_normalizations=(), selected_interpolation=('none',),
                analysis_config=CONFIG, n_samples=4, random_state=19)


class InitializationValidationTests(unittest.TestCase):
    def setUp(self):
        context = warnings.catch_warnings()
        context.__enter__()
        warnings.filterwarnings('ignore', message='Mean of empty slice', category=RuntimeWarning)
        self.addCleanup(context.__exit__, None, None, None)

    def test_capture_codec_preserves_dtype_nonfinite_values_precision_and_rng_states(self):
        data = case()['in_vitro']
        payload = dict(data=data, pair=Approach2ModelPair('exponential', 'exponential_normalized'),
            values=np.array([np.nan, np.inf, -np.inf, -0.]), seed=np.int64(19),
            generator=np.random.default_rng(19), legacy=np.random.RandomState(19), sequence=('a', None))
        copied = decode(json.loads(json.dumps(encode(payload), allow_nan=False)))
        np.testing.assert_array_equal(copied['data'].time, data.time)
        np.testing.assert_array_equal(copied['data'].value, data.value)
        self.assertEqual(copied['data'].value.dtype, data.value.dtype)
        np.testing.assert_array_equal(copied['values'].view(np.uint64), payload['values'].view(np.uint64))
        np.testing.assert_array_equal(copied['data'].observation_uncertainty.sigma,
                                      data.observation_uncertainty.sigma)
        self.assertFalse(copied['data'].observation_uncertainty.sigma.flags.writeable)
        self.assertIs(type(copied['seed']), np.int64)
        self.assertEqual(copied['pair'], payload['pair'])
        self.assertEqual(copied['sequence'], payload['sequence'])
        np.testing.assert_array_equal(copied['generator'].normal(size=4), payload['generator'].normal(size=4))
        np.testing.assert_array_equal(copied['legacy'].normal(size=4), payload['legacy'].normal(size=4))

    def test_codec_rejects_objects_and_malformed_array_data(self):
        for value in (object(), np.array([object()], dtype=object)):
            with self.assertRaises(ValueError): encode(value)
        for value in ({'kind': 'object', 'class': 'arbitrary'},
                      {'kind': 'array', 'dtype': 'O', 'shape': [1], 'data': ''},
                      {'kind': 'array', 'dtype': '<f8', 'shape': [2], 'data': ''}):
            with self.assertRaises(ValueError): decode(value)

    def test_smaller_search_uses_exact_prefix_and_all_model_starts_with_same_weights(self):
        calls = []
        def original(func, x, y, **kwargs):
            calls.append(kwargs)
            return np.array([1., -.2])
        def curve(x, a, b): return a*np.exp(b*x)
        guesses = np.array([[1., -.2], [np.nan, 0.]])
        sigma = np.array([.1, .2])
        with patch.object(fitting, 'auto_grid_search', original):
            with initialization_policy(1) as stats:
                fitting.auto_grid_search(curve, np.array([0., 1.]), np.array([1., .8]),
                    param_min=-1., param_max=1., num_points=3, num_cores=1,
                    random_state=19, initial_points=guesses, sigma=sigma)
            self.assertIs(fitting.auto_grid_search, original)
        expected = _sample_log_uniform_real_space(-1., 1., (3, 2), np.random.default_rng(19))[:1]
        np.testing.assert_array_equal(calls[0]['initial_points'], np.vstack([guesses[:1], expected]))
        self.assertEqual(calls[0]['num_points'], 0)
        self.assertIs(calls[0]['sigma'], sigma)
        self.assertEqual(stats['total_starts'], 2)
        self.assertEqual(stats['baseline_random_starts'], 3)

    def test_baseline_delegates_unchanged_and_binding_is_restored_after_failure(self):
        original = fitting.auto_grid_search
        with patch.object(fitting, 'auto_grid_search', side_effect=ValueError('search failed')) as search:
            with self.assertRaises(ValueError), initialization_policy(None):
                fitting.auto_grid_search(lambda x, a: a*x, np.array([1., 2.]), np.array([1., 2.]),
                                         num_points=2, num_cores=1, random_state=19)
            self.assertIs(fitting.auto_grid_search, search)
            self.assertEqual(search.call_args.kwargs['num_points'], 2)
        self.assertIs(fitting.auto_grid_search, original)

    def test_identical_start_count_has_identical_real_fits_covariances_and_intervals(self):
        report = validate([case()], options(), random_starts=2, repeats=1, announce=False)
        row, = report['cases']
        self.assertEqual(row['flags'], [])
        self.assertEqual(row['timing']['baseline']['search_calls'], 2)
        self.assertEqual(row['timing']['candidate']['search_calls'], 2)
        self.assertEqual(row['timing']['baseline']['total_starts'], row['timing']['candidate']['total_starts'])
        self.assertEqual(report['summary']['comparable_pairs'], 1)
        self.assertFalse(report['cache_reuse'])
        for fit in row['fits']:
            self.assertFalse(fit['objective_worse'])
            self.assertFalse(fit['parameters']['changed'])
            self.assertFalse(fit['covariance']['changed'])
        self.assertTrue(all(not item['intervals_changed'] for item in row['outputs']))

    def test_comparison_flags_worse_objective_covariance_and_output_availability(self):
        baseline, _ = run_one(case(), options(), None)
        key, model = next(iter(baseline.analysis.model_results.items()))
        altered = replace(baseline,
            analysis=replace(baseline.analysis, model_results={key: replace(model,
                in_vivo_fit=deepcopy(model.in_vivo_fit))}),
            relationship=replace(baseline.relationship))
        fit = next(iter(altered.analysis.model_results.values())).in_vivo_fit
        fit.residuals = fit.residuals + 1.
        fit.covariance = fit.covariance * 2.
        altered.relationship.lower[0] = np.nan
        row = compare(case(), options(), baseline, altered,
            objective_rtol=1e-6, objective_atol=1e-10, rtol=1e-4, atol=1e-8)
        self.assertIn('objective_worse', row['flags'])
        self.assertIn('covariance_changed', row['flags'])
        self.assertIn('lost_intervals', row['flags'])
        empty = compare(case(), options(), None, None,
            objective_rtol=1e-6, objective_atol=1e-10, rtol=1e-4, atol=1e-8)
        self.assertIn('baseline_fit_unavailable', empty['flags'])
        self.assertIn('baseline_relationship_unavailable', empty['flags'])

    def test_approach1_mapping_and_zero_start_failure_are_reported(self):
        arguments = options()
        arguments.update(approach_id='approach1', method='time_mapping', model_name='linear',
                         selected_interpolation=('default',))
        report = validate([case()], arguments, random_starts=2, announce=False)
        row, = report['cases']
        self.assertEqual(row['flags'], [])
        self.assertEqual(row['fits'][0]['role'], 'time_mapping')
        deterministic = validate([case()], arguments, random_starts=0, announce=False)
        self.assertTrue(deterministic['cases'][0]['candidate_fit_available'])
        self.assertEqual(deterministic['cases'][0]['flags'], [])
        # A custom/missing initializer must still be reported as unavailable,
        # even though every built-in model now provides its own starting hook.
        spec = fitting.get_model_spec('linear')
        with patch.object(fitting, 'get_model_spec', return_value=replace(spec, initial_guess=None)):
            failed = validate([case()], arguments, random_starts=0, announce=False)
        self.assertFalse(failed['cases'][0]['candidate_fit_available'])
        self.assertIn('candidate_fit_unavailable', failed['cases'][0]['flags'])

    def test_paired_runs_clone_inputs_fix_unseeded_options_and_alternate_order(self):
        first, second = case(), case()
        second['case_id'] = 'C002-S001'
        before = first['in_vitro'].value.copy()
        config = options()
        config['random_state'] = None
        config['analysis_config'] = dict(CONFIG, grid_search_random_state=None)
        report = validate([first, second], config, random_starts=1, announce=False)
        self.assertEqual(report['cases'][0]['order'], ['baseline', 'candidate'])
        self.assertEqual(report['cases'][1]['order'], ['candidate', 'baseline'])
        self.assertEqual(report['fixed_unseeded_options'], ['grid_search_random_state', 'random_state'])
        self.assertIsNone(config['random_state'])
        np.testing.assert_array_equal(first['in_vitro'].value, before)

    def test_real_two_study_capture_replays_from_cli_and_preserves_calculation_result(self):
        values = ivivc_form(combined_interval_draws='4', reference_draws='2')
        with tempfile.TemporaryDirectory() as directory, patch('sys.stdout', new=io.StringIO()):
            restore = install_capture(directory, limit=1, label='tiny validation')
            try:
                from utilities import design_combined
                result = design_combined.run_combined_comparison(values,
                    in_vivo_source=course(), existing_in_vitro=course(rate=.2))
            finally:
                restore()
            self.assertIsNotNone(result.comparison)
            capture = next(Path(directory).glob('capture-*.json'))
            payload, loaded_options, cases = load_capture(capture)
            self.assertEqual(payload['selected_cases'], 1)
            self.assertEqual(len(cases), 1)
            main([str(capture), '--random-starts', '1', '--max-cases', '1', '--output', directory])
            report = json.loads(next(Path(directory).glob('*.summary.json')).read_text())
            self.assertEqual(report['summary']['completed_pairs'], 1)
            self.assertEqual(report['capture_sampling']['selected_cases'], 1)
            self.assertTrue(list(Path(directory).glob('*.summary.txt')))
            self.assertTrue(list(Path(directory).glob('*.cases.csv')))

    def test_capture_failure_does_not_replace_a_successful_result(self):
        from utilities import design_combined
        result = object()
        with patch.object(design_combined, 'run_combined_comparison', return_value=result), \
                patch('tools.validate_initialization.capture_result', side_effect=OSError('disk full')), \
                patch('sys.stderr', new=io.StringIO()):
            restore = install_capture('.')
            try:
                self.assertIs(design_combined.run_combined_comparison({}), result)
            finally:
                restore()

    def test_interruption_restores_binding_and_saves_completed_pairs_only(self):
        original = fitting.auto_grid_search
        with patch('tools.validate_initialization.assess_ivivc_calibration', side_effect=KeyboardInterrupt):
            report = validate([case()], options(), announce=False)
        self.assertTrue(report['summary']['interrupted'])
        self.assertEqual(report['summary']['completed_pairs'], 0)
        self.assertIs(fitting.auto_grid_search, original)
        with tempfile.TemporaryDirectory() as directory, patch('sys.stdout', new=io.StringIO()):
            prefix = save_report(report, directory)
            self.assertTrue(prefix.with_suffix('.summary.json').exists())


if __name__ == '__main__':
    unittest.main()
