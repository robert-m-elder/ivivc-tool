"""Reusable observation generation preserves plan draws and measurement precision."""

import unittest

import numpy as np

from ivivc_core import ResolvedObservationUncertainty, TimeCourse
from study_design_core.observation_simulation import (
    assemble_observation_batches, generate_observation_replicates,
)
from study_design_core.types import ObservationModel, ReferenceTrajectoryEnsemble, SimulationPlan


def reference():
    return ReferenceTrajectoryEnsemble(
        [0., 1., 2.], [[10., 8., 4.], [20., 12., 2.]], [True, True],
        central_curve=[15., 10., 3.], interpolation='linear')


def plan():
    return SimulationPlan(
        [0., 1., 2.], [1, 0],
        [[[1., 2., 3.], [4., 5., 6.], [7., 8., 9.]],
         [[-1., -2., -3.], [-4., -5., -6.], [-7., -8., -9.]]])


def measured(time=(0., 2.), *, kind='mean'):
    uncertainty = None if kind is None else ResolvedObservationUncertainty(
        [.08, .05], response_kind=kind,
        replicate_counts=[4, 9] if kind == 'mean' else None)
    return TimeCourse(time, [10., 4.], observation_uncertainty=uncertainty)


class ObservationSimulationTests(unittest.TestCase):
    def test_known_plan_selects_requested_time_columns_and_sd_profile(self):
        cases = [
            (ObservationModel('constant_sd', .5, 2), [.5, .5],
             [[[3.5, 20.5], [5., 22.]], [[2.5, 9.5], [1., 8.]]]),
            (ObservationModel('time_profile_sd', replicates_per_time=2,
                              profile_times=[0., 2.], profile_sd=[.5, .25]), [.25, .5],
             [[[2.75, 20.5], [3.5, 22.]], [[3.25, 9.5], [2.5, 8.]]]),
        ]
        for model, sigma, expected in cases:
            with self.subTest(kind=model.kind):
                actual = generate_observation_replicates(reference(), [2., 0.], model, plan())
                np.testing.assert_array_equal(actual.times, [2., 0.])
                np.testing.assert_array_equal(actual.values, expected)
                np.testing.assert_array_equal(actual.fitting_sd, sigma)

    def test_cv_noise_uses_selected_trajectory_and_fitting_sd_uses_central_curve(self):
        source = ReferenceTrajectoryEnsemble(
            [0., 1., 2.], [[10., 1., 0.], [20., 3., -1.]], [True, True],
            central_curve=[15., 2., -.5], interpolation='linear')
        actual = generate_observation_replicates(
            source, [0., 1., 2.], ObservationModel('constant_cv', .1, 1, minimum_sd=.2), plan())
        np.testing.assert_allclose(actual.values, [[[22., 3.6, -.4]], [[9., .6, -.6]]])
        np.testing.assert_array_equal(actual.fitting_sd, [1.5, .2, .2])

    def test_replicate_allocations_share_prefix_draws_without_changing_inputs(self):
        source, shared = reference(), plan()
        before = (source.value_draws.copy(), shared.master_times.copy(),
                  shared.trajectory_draw_indices.copy(), shared.standard_normal_errors.copy())
        few = generate_observation_replicates(
            source, [0., 2.], ObservationModel('constant_sd', .1, 1), shared)
        more = generate_observation_replicates(
            source, [0., 2.], ObservationModel('constant_sd', .1, 3), shared)
        np.testing.assert_array_equal(few.values, more.values[:, :1])
        np.testing.assert_array_equal(few.fitting_sd, more.fitting_sd)
        for actual, expected in zip((source.value_draws, shared.master_times,
                                     shared.trajectory_draw_indices, shared.standard_normal_errors), before):
            np.testing.assert_array_equal(actual, expected)

    def test_additions_preserve_response_kind_and_convert_sd_to_sem_once(self):
        generated = generate_observation_replicates(
            reference(), [0., 2.], ObservationModel('constant_sd', .6, 3), plan())
        for existing in (None, measured(), measured(kind='individual'), measured(kind=None)):
            with self.subTest(kind=None if existing is None else
                              None if existing.observation_uncertainty is None else
                              existing.observation_uncertainty.response_kind):
                batch = generated.additions(0, existing=existing)
                mean = existing is None or (existing.observation_uncertainty is not None
                                             and existing.observation_uncertainty.response_kind == 'mean')
                precision = batch.observation_uncertainty
                if mean:
                    np.testing.assert_array_equal(batch.time, [0., 2.])
                    np.testing.assert_array_equal(batch.value, generated.values[0].mean(axis=0))
                    np.testing.assert_allclose(precision.sigma, [.6 / np.sqrt(3)] * 2)
                    np.testing.assert_array_equal(precision.replicate_counts, [3, 3])
                    self.assertEqual(precision.response_kind, 'mean')
                else:
                    np.testing.assert_array_equal(batch.time, [0., 2., 0., 2., 0., 2.])
                    np.testing.assert_array_equal(batch.value, generated.values[0].reshape(-1))
                    np.testing.assert_array_equal(precision.sigma, [.6] * 6)
                    self.assertIsNone(precision.replicate_counts)
                    self.assertEqual(precision.response_kind, 'individual')
                if existing is not None and existing.observation_uncertainty is not None:
                    np.testing.assert_array_equal(existing.observation_uncertainty.sigma, [.08, .05])
                    if mean:
                        np.testing.assert_array_equal(existing.observation_uncertainty.replicate_counts, [4, 9])

    def test_overflow_remains_an_individual_experiment_failure(self):
        source = ReferenceTrajectoryEnsemble([0., 1.], [[1., 1.]], [True], interpolation='linear')
        shared = SimulationPlan([0., 1.], [0, 0], [[[0., 0.]], [[2., 2.]]])
        generated = generate_observation_replicates(
            source, [0., 1.], ObservationModel('constant_sd', 1e308), shared)
        np.testing.assert_array_equal(generated.additions(0).value, [1., 1.])
        self.assertTrue(np.isinf(generated.values[1]).all())
        with self.assertRaises(ValueError):
            generated.additions(1)
        np.testing.assert_array_equal(generated.additions(0).value, [1., 1.])
        for invalid in (-1, 2, True, .5):
            with self.subTest(experiment=invalid), self.assertRaises(IndexError):
                generated.additions(invalid)

    def test_incomplete_precision_requires_explicit_policy_and_preserves_sources(self):
        known, unknown = measured(), measured(kind=None)
        for existing, additions in ((known, unknown), (unknown, known)):
            with self.subTest(known_history=existing is known):
                with self.assertRaises(ValueError):
                    assemble_observation_batches(existing, additions)
                assembled = assemble_observation_batches(
                    existing, additions, allow_incomplete_precision=True)
                np.testing.assert_array_equal(assembled.time, [0., 0., 2., 2.])
                np.testing.assert_array_equal(assembled.value, [10., 10., 4., 4.])
                self.assertIsNone(assembled.observation_uncertainty)
                np.testing.assert_array_equal(known.observation_uncertainty.sigma, [.08, .05])
                np.testing.assert_array_equal(known.observation_uncertainty.replicate_counts, [4, 9])
                self.assertIsNone(unknown.observation_uncertainty)
        retained = assemble_observation_batches(known, measured(), allow_incomplete_precision=True)
        np.testing.assert_array_equal(retained.observation_uncertainty.sigma, [.08, .08, .05, .05])
        with self.assertRaises(ValueError):
            assemble_observation_batches(known, measured(kind='individual'), allow_incomplete_precision=True)

    def test_fixed_observations_are_copied_with_aligned_precision(self):
        old = measured([2., 0.])
        result = assemble_observation_batches(old, None)
        np.testing.assert_array_equal(result.time, [0., 2.])
        np.testing.assert_array_equal(result.value, [4., 10.])
        np.testing.assert_array_equal(result.observation_uncertainty.sigma, [.05, .08])
        np.testing.assert_array_equal(result.observation_uncertainty.replicate_counts, [9, 4])
        self.assertFalse(np.shares_memory(result.observation_uncertainty.sigma,
                                         old.observation_uncertainty.sigma))
        result.value[0] = 99.
        np.testing.assert_array_equal(old.time, [2., 0.])
        np.testing.assert_array_equal(old.value, [10., 4.])
        np.testing.assert_array_equal(old.observation_uncertainty.sigma, [.08, .05])

    def test_incompatible_plan_selection_is_rejected(self):
        source, shared = reference(), plan()
        model = ObservationModel('constant_sd', .1, 2)
        zero_weight = ReferenceTrajectoryEnsemble(
            source.time_grid, source.value_draws, [True, True], draw_weights=[1., 0.])
        cases = [
            (source, [0., 0.], model, shared),
            (source, [0., 1.5], model, shared),
            (source, [0., np.nan], model, shared),
            (source, [0., 2.], ObservationModel('constant_sd', .1, 4), shared),
            (source, [0., 2.], model, SimulationPlan([0., 2.], [9], np.zeros((1, 2, 2)))),
            (zero_weight, [0., 2.], model, shared),
            (source, [0., 3.], model, SimulationPlan([0., 3.], [0], np.zeros((1, 2, 2)))),
        ]
        for ref, times, observation_model, simulation_plan in cases:
            with self.subTest(times=times, count=observation_model.replicates_per_time), self.assertRaises(ValueError):
                generate_observation_replicates(ref, times, observation_model, simulation_plan)


if __name__ == '__main__':
    unittest.main()
