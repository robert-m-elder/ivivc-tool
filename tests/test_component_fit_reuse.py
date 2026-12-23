"""Exact component-fit reuse, bounded lifetime, and tiny real crossed sweeps."""

from collections.abc import Mapping
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import fields, is_dataclass, replace
from itertools import product
from threading import Thread
import unittest
from unittest.mock import Mock, patch
import warnings

import numpy as np

import ivivc_core.api as api
import study_design_core.combined_simulation as combined
from ivivc_core import (
    Approach2ModelPair, ProfileFit, ResolvedObservationUncertainty, TimeCourse, prepare_ivivc_data,
)
from ivivc_core.component_fit_cache import _ACTIVE, fit_component, reuse_component_fits
from ivivc_core.fitting import fit_profile
from ivivc_core.registry import get_model_spec
from models import models
from study_design_core import CalibrationDesign, CombinedEnvironment, CombinedStudyRequest, ObservationModel
from utilities.design_progress import CalculationCancelled
from test_combined_design_simulation import CONFIG, OPTIONS, measured, reference


def profile(*, uncertainty=True):
    error = ResolvedObservationUncertainty([.03, .04, .05], response_kind='mean',
        replicate_counts=[2, 3, 4], source='test') if uncertainty else None
    return TimeCourse(np.array([0., 2., 4.]), np.array([1., .7, .5]), observation_uncertainty=error)


def fake_fit(time, response, *, model_name, observation_uncertainty=None, **options):
    names = get_model_spec(model_name).parameter_names
    return ProfileFit(model_name, time, response, names,
        dict.fromkeys(names, -.2), np.eye(len(names)), np.full(len(names), -.1),
        response, np.zeros(len(response)), len(response)-len(names),
        {'rmse': 0.}, {}, {}, observation_uncertainty=observation_uncertainty,
        fit_diagnostics={'nested': {'values': [1., 2.]}})


FIT_OPTIONS = dict(model_name='exponential_normalized', selected_metrics=('rmse',),
                   approach_id='approach2', calculate_tau=False, analysis_config=CONFIG)


class CacheContractTests(unittest.TestCase):
    def call(self, fitter, data=None, side='in_vitro', **changes):
        data = profile() if data is None else data
        options = dict(FIT_OPTIONS, observation_uncertainty=data.observation_uncertainty)
        options.update(changes)
        return fit_component(fitter, side, data, **options)

    def test_exact_hit_returns_independent_results_and_read_only_uncertainty(self):
        fitter = Mock(side_effect=fake_fit)
        with reuse_component_fits() as cache:
            first = self.call(fitter)
            first.parameters['b'] = -999.
            first.covariance[0, 0] = 999.
            first.fit_diagnostics['nested']['values'][0] = 999.
            second = self.call(fitter)
            self.assertEqual(fitter.call_count, 1)
            self.assertEqual(cache.hits, 1)
            self.assertEqual(second.parameters['b'], -.2)
            self.assertEqual(second.covariance[0, 0], 1.)
            self.assertEqual(second.fit_diagnostics['nested']['values'], [1., 2.])
            self.assertFalse(second.observation_uncertainty.sigma.flags.writeable)
            self.assertFalse(second.observation_uncertainty.replicate_counts.flags.writeable)
            self.assertFalse(np.shares_memory(first.response, second.response))
        self.assertFalse(cache.entries)
        self.assertEqual(cache.bytes_used, 0)

    def test_data_uncertainty_and_fitting_setting_changes_miss(self):
        base = profile()
        changed_time, changed_value = deepcopy(base), deepcopy(base)
        changed_time.time[0] = 1e-12
        changed_value.value[0] += 1e-12
        reversed_rows = TimeCourse(base.time[::-1], base.value[::-1],
            observation_uncertainty=base.observation_uncertainty.subset(np.ones(3, dtype=bool)))
        cases = [(changed_time, {}), (changed_value, {}), (reversed_rows, {}),
                 (TimeCourse(base.time.astype(np.int64), base.value,
                             observation_uncertainty=base.observation_uncertainty), {}),
                 (profile(uncertainty=False), {}),
                 (base, {'model_name': 'exponential'}),
                 (base, {'selected_metrics': ('rmse', 'mae')}),
                 (base, {'calculate_tau': True}),
                 (base, {'analysis_config': dict(CONFIG, grid_search_random_state=2)}),
                 (base, {'analysis_config': dict(CONFIG, grid_search_num_points=2)}),
                 (base, {'config_defaults': {'grid_search_param_max': 2.}})]
        for field, value in (('sigma', [.03, .04, .06]), ('replicate_counts', [2, 3, 5]),
                             ('input_form', 'constant'), ('source', 'other'),
                             ('response_units', 'percent')):
            cases.append((replace(base, observation_uncertainty=replace(base.observation_uncertainty,
                                                                       **{field: value})), {}))
        cases.append((replace(base, observation_uncertainty=ResolvedObservationUncertainty(
            base.observation_uncertainty.sigma, response_kind='individual', source='test')), {}))
        for index, (data, options) in enumerate(cases):
            with self.subTest(case=index), reuse_component_fits() as cache:
                fitter = Mock(side_effect=fake_fit)
                self.call(fitter, base)
                self.call(fitter, data, **options)
                self.assertEqual(fitter.call_count, 2)
                self.assertEqual(cache.hits, 0)

    def test_environment_callable_and_registry_changes_miss(self):
        with reuse_component_fits():
            fitter = Mock(side_effect=fake_fit)
            self.call(fitter)
            self.call(fitter, side='in_vivo')
            self.assertEqual(fitter.call_count, 2)
            self.call(Mock(side_effect=fake_fit))
            with patch.dict(models['exponential_normalized']['fit_kwargs'], {'maxfev': 1234}):
                self.call(fitter)
            self.assertEqual(fitter.call_count, 3)
            with patch.dict(models['exponential_normalized'], {'initial_guess': lambda t, y: [-.2]}):
                self.call(fitter)
            self.assertEqual(fitter.call_count, 4)
            with patch.dict('ivivc_core.fitting._DEFAULT_ANALYSIS_CONFIG', {'grid_search_param_min': -17.}):
                self.call(fitter)
            self.assertEqual(fitter.call_count, 5)

    def test_uncontrolled_randomness_and_unknown_configuration_bypass_reuse(self):
        configs = [dict(CONFIG, grid_search_random_state=None),
                   dict(CONFIG, grid_search_random_state=''),
                   dict(CONFIG, cv_scheme='shuffle_split', cv_random_state=None),
                   dict(CONFIG, extra=np.random.default_rng(123)),
                   dict(CONFIG, extra=object())]
        for config in configs:
            with self.subTest(config=config), reuse_component_fits() as cache:
                fitter = Mock(side_effect=fake_fit)
                self.call(fitter, analysis_config=config)
                self.call(fitter, analysis_config=config)
                self.assertEqual(fitter.call_count, 2)
                self.assertEqual(cache.bypasses, 2)
                self.assertFalse(cache.entries)

    def test_failures_are_retried_and_limits_bound_retention(self):
        with reuse_component_fits() as cache:
            failed = Mock(side_effect=ValueError('fit failed'))
            for _ in range(2):
                with self.assertRaisesRegex(ValueError, 'fit failed'):
                    self.call(failed)
            self.assertEqual(failed.call_count, 2)
            self.assertFalse(cache.entries)
        for limits in ({'max_entries': 0}, {'max_bytes': 1}):
            with self.subTest(limits=limits), reuse_component_fits(**limits) as cache:
                fitter = Mock(side_effect=fake_fit)
                self.call(fitter); self.call(fitter)
                self.assertEqual(fitter.call_count, 2)
                self.assertFalse(cache.entries)
        with reuse_component_fits(max_entries=1) as cache:
            fitter = Mock(side_effect=fake_fit)
            self.call(fitter)
            self.call(fitter, side='in_vivo')
            self.call(fitter)
            self.assertEqual(fitter.call_count, 3)
            self.assertEqual(cache.evictions, 2)
            self.assertEqual(len(cache.entries), 1)
            self.assertLessEqual(cache.bytes_used, cache.max_bytes)

    def test_reused_tau_fields_match_real_fits(self):
        data = measured()
        prepared = prepare_ivivc_data(data, data, selected_interpolation=['none'])
        with reuse_component_fits(), patch.object(api, 'fit_profile', wraps=fit_profile) as fitter:
            baseline = api.fit_ivivc(prepared, selections='approach2:exponential_normalized',
                selected_metrics=['rmse'], analysis_config=CONFIG, fail_fast=True)
            observed = api.fit_ivivc(prepared, selections='approach2:exponential_normalized',
                selected_metrics=['rmse'], analysis_config=CONFIG, fail_fast=True)
            self.assertEqual(fitter.call_count, 2)
        for side in ('in_vitro_fit', 'in_vivo_fit'):
            first = getattr(baseline['approach2:exponential_normalized'], side)
            second = getattr(observed['approach2:exponential_normalized'], side)
            self.assertTrue(np.isfinite(first.tau_estimate))
            self.assertEqual(first.tau_estimate, second.tau_estimate)
            self.assertEqual(first.tau_sd, second.tau_sd)

    def test_nested_calculations_threads_and_exceptions_do_not_share_entries(self):
        fitter = Mock(side_effect=fake_fit)
        with reuse_component_fits() as outer:
            self.call(fitter)
            with reuse_component_fits():
                self.call(fitter)
            self.call(fitter)
            self.assertEqual(outer.hits, 1)
            thread = Thread(target=lambda: self.call(fitter))
            thread.start(); thread.join(5)
            self.assertFalse(thread.is_alive())
            self.assertEqual(fitter.call_count, 3)
        with self.assertRaisesRegex(RuntimeError, 'stop'):
            with reuse_component_fits() as failed_scope:
                self.call(fitter)
                raise RuntimeError('stop')
        self.assertFalse(failed_scope.entries)
        self.assertIsNone(_ACTIVE.get())


def crossed_request(*, method='value_ratio', mixed=False, approach1=False, recover=True):
    times = np.array([0., 1., 2., 4., 6., 8.])
    candidates = {}
    for vitro, vivo in product((1, 2), repeat=2):
        candidates[f'{vitro}/{vivo}'] = CalibrationDesign(
            in_vitro_times=times, in_vivo_times=times,
            in_vitro_observation_model=ObservationModel('constant_sd', .015, vitro),
            in_vivo_observation_model=ObservationModel('constant_sd', .015, vivo))
    options = dict(OPTIONS, method=method, n_samples=8)
    if method == 'observed_response_inverse':
        options.pop('evaluation_times')
        options['response_levels'] = [.8, .6]
    if mixed:
        options.pop('model_name')
        options['model_pair'] = Approach2ModelPair('exponential_normalized', 'exponential')
    if approach1:
        options.update(approach_id='approach1', method='time_mapping', model_name='linear',
                       selected_interpolation=['default'])
    return CombinedStudyRequest(candidates, ivivc_options=options,
        in_vitro=CombinedEnvironment(reference=reference(.2),
            recovery_model_name='exponential_normalized' if recover else None),
        in_vivo=CombinedEnvironment(reference=reference(.1),
            recovery_model_name='exponential_normalized' if recover else None))


class CombinedReuseTests(unittest.TestCase):
    def setUp(self):
        context = warnings.catch_warnings()
        context.__enter__()
        warnings.filterwarnings('ignore', message='Mean of empty slice', category=RuntimeWarning)
        self.addCleanup(context.__exit__, None, None, None)

    def assert_tree_equal(self, left, right):
        if is_dataclass(left):
            self.assertIs(type(left), type(right))
            for field in fields(left):
                self.assert_tree_equal(getattr(left, field.name), getattr(right, field.name))
        elif isinstance(left, np.ndarray):
            self.assertEqual(left.dtype, right.dtype)
            np.testing.assert_array_equal(left, right)
        elif isinstance(left, Mapping):
            self.assertEqual(list(left), list(right))
            for key in left: self.assert_tree_equal(left[key], right[key])
        elif isinstance(left, (tuple, list)):
            self.assertIs(type(left), type(right))
            self.assertEqual(len(left), len(right))
            for a, b in zip(left, right): self.assert_tree_equal(a, b)
        else:
            np.testing.assert_equal(left, right)

    def execute(self, request, *, reuse=True, **kwargs):
        return combined.compare_combined_designs(request, n_simulations=2, random_state=63,
                                                 reuse_ivivc_fits=reuse, **kwargs)

    def test_crossed_grid_halves_component_fits_and_keeps_every_result_and_progress_event(self):
        request = crossed_request()
        before, after = [], []
        with patch.object(api, 'fit_profile', wraps=fit_profile) as fitter:
            baseline = self.execute(request, reuse=False, progress_callback=before.append)
            self.assertEqual(fitter.call_count, 16)
            fitter.reset_mock()
            observed = self.execute(request, progress_callback=after.append)
            self.assertEqual(fitter.call_count, 8)
        self.assert_tree_equal(baseline, observed)
        self.assertEqual(before, after)
        self.assertEqual(after[-1]['completed'], 8)
        first = observed.results['1/1'].ivivc.assessments[0].analysis['approach2:exponential_normalized'].in_vitro_fit
        second = observed.results['1/2'].ivivc.assessments[0].analysis['approach2:exponential_normalized'].in_vitro_fit
        self.assertIsNot(first, second)
        self.assertFalse(np.shares_memory(first.covariance, second.covariance))

    def test_inverse_mixed_pairs_and_approach1_keep_identical_results(self):
        for options in ({'method': 'observed_response_inverse'}, {'mixed': True}, {'approach1': True}):
            with self.subTest(options=options):
                request = crossed_request(**options)
                baseline = self.execute(request, reuse=False)
                with patch.object(api, 'fit_profile', wraps=fit_profile) as fitter:
                    observed = self.execute(request)
                self.assertEqual(fitter.call_count, 8)
                self.assert_tree_equal(baseline, observed)

    def test_independent_targets_still_evaluate_per_study_and_keep_seeded_intervals(self):
        request = crossed_request(method='observed_response_inverse')
        request.ivivc_options['prediction'] = measured(rate=.2, time=[1., 3.])
        self.assert_tree_equal(self.execute(request, reuse=False), self.execute(request))

    def test_failed_component_is_retried_with_identical_per_study_failures(self):
        request = crossed_request(mixed=True)
        def fit(time, response, **kwargs):
            if kwargs['model_name'] == 'exponential':
                raise ValueError('deterministic failed component')
            return fit_profile(time, response, **kwargs)
        with patch.object(api, 'fit_profile', side_effect=fit) as fitter:
            baseline = self.execute(request, reuse=False)
            self.assertEqual(fitter.call_count, 16)
            fitter.reset_mock()
            observed = self.execute(request)
            self.assertEqual(fitter.call_count, 12)
        self.assert_tree_equal(baseline, observed)

    def test_consecutive_comparisons_do_not_retain_cache_entries(self):
        request = crossed_request(recover=False)
        with patch.object(api, 'fit_profile', wraps=fit_profile) as fitter:
            first = self.execute(request)
            self.assertEqual(fitter.call_count, 8)
            second = self.execute(request)
            self.assertEqual(fitter.call_count, 16)
        self.assert_tree_equal(first, second)
        self.assertIsNone(_ACTIVE.get())

    def test_fixed_companion_fit_is_reused_across_studies_and_candidates(self):
        times = np.array([0., 1., 2., 4., 6., 8.])
        request = CombinedStudyRequest({str(n): CalibrationDesign(
            in_vivo_times=times, in_vivo_observation_model=ObservationModel('constant_sd', .015, n))
            for n in (1, 2)}, ivivc_options=OPTIONS,
            in_vitro=CombinedEnvironment(existing=measured(), recovery_model_name='exponential_normalized'),
            in_vivo=CombinedEnvironment(reference=reference(.1), recovery_model_name='exponential_normalized'))
        with patch.object(api, 'fit_profile', wraps=fit_profile) as fitter:
            baseline = self.execute(request, reuse=False)
            self.assertEqual(fitter.call_count, 8)
            fitter.reset_mock()
            observed = self.execute(request)
            self.assertEqual(fitter.call_count, 5)
        self.assert_tree_equal(baseline, observed)

    def test_cancelled_comparison_clears_retained_fits(self):
        scopes = []
        @contextmanager
        def capture(**kwargs):
            with reuse_component_fits(**kwargs) as cache:
                scopes.append(cache)
                yield cache
        def cancel(event):
            if event.get('assessment') == 'ivivc' and event['assessment_completed'] == 1:
                raise CalculationCancelled()
        with patch.object(combined, 'reuse_component_fits', capture):
            with self.assertRaises(CalculationCancelled):
                self.execute(crossed_request(), progress_callback=cancel)
        self.assertFalse(scopes[0].entries)
        self.assertEqual(scopes[0].bytes_used, 0)
        self.assertIsNone(_ACTIVE.get())


if __name__ == '__main__':
    unittest.main()
