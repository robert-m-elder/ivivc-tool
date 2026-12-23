"""Numerical and data-role checks for the Combined reference-source adapters."""

from pathlib import Path
import unittest

import numpy as np

from ivivc_core import ResolvedObservationUncertainty, TimeCourse
from study_design_core import (
    EmpiricalTimeScaleDistribution, ObservationModel,
    existing_observations_from_time_course, reweight_reference_ensemble,
    reweight_time_scaled_reference, time_scaling_weight_summary,
)
from utilities.design_combined_results import present_combined_result
from utilities.design_planning import PlanningInputError
from test_design_combined import CANDIDATE, course, form, ivivc_form, run
from test_design_reference_sources import courses


def source_form(source='scaling', **changes):
    values = dict(
        combined_in_vivo_source=source, combined_normalization='initial_value',
        combined_reference_first_time='0', combined_reference_last_time='8',
        combined_reference_scaling_model='exponential_normalized',
        combined_reference_ivivc_approach='approach2',
        combined_reference_ivivc_in_vitro_model='exponential_normalized',
        combined_reference_ivivc_in_vivo_model='exponential',
        combined_reference_ivivc_method='value_ratio',
        combined_reference_ivivc_interpolation='default',
    )
    values.update(changes)
    return form(**values)


class CombinedReferenceSources(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.vitro, cls.vivo, cls.target = courses(amplitude=10., sigma=.2, counts=np.full(9, 9))
        cls.ratios = EmpiricalTimeScaleDistribution(
            [2., 2., 3., 999.], weights=[1., 1., 2., 0.], source_ids=['A', 'A2', 'B', 'Unused'])
        cls.history = TimeCourse([0., 4.], [1., np.exp(-.4)], observation_uncertainty=
            ResolvedObservationUncertainty([.03, .04], response_kind='mean',
                                           replicate_counts=[4, 16]))
        cls.scaled = run(source_form(), scaling_source=cls.vitro, distribution=cls.ratios)
        cls.updated = run(source_form(
            combined_in_vivo_mode='additions', combined_in_vivo_reference_update='reweight_prior',
            combined_candidate_0_in_vivo_times='4,8'),
            existing_in_vivo=cls.history, scaling_source=cls.vitro, distribution=cls.ratios)

    def test_scaling_keeps_ratio_mass_and_source_rows_out_of_study_counts(self):
        reference = self.scaled.references['in_vivo']
        self.assertEqual(reference.n_draws, 12)
        summary = time_scaling_weight_summary(reference)
        np.testing.assert_allclose(summary['current_weights'], [.25, .25, .5, 0.])
        np.testing.assert_array_equal(summary['ratios'], [2., 2., 3., 999.])
        expected = .5 * np.exp(-.1 * reference.time_grid) + .5 * np.exp(-.2 / 3. * reference.time_grid)
        np.testing.assert_allclose(reference.central_curve, expected, atol=.003)
        self.assertFalse(reference.metadata['future_observation_variability_included'])
        counts = self.scaled.comparison.results[CANDIDATE].sampling_counts['in_vivo']
        self.assertEqual((counts.existing_distinct_times, counts.additional_distinct_times,
                          counts.new_measurements), (0, 3, 9))
        np.testing.assert_array_equal(self.vitro.value[0], 10.)
        fit = self.scaled.source_details['in_vivo']['source_fits']['In vitro source']
        np.testing.assert_allclose(fit.observation_uncertainty.sigma, .02)

    def test_completed_sem_gives_the_gaussian_update_without_second_normalization(self):
        details = self.updated.source_details['in_vivo']
        prior, update = details['prior_reference'], details['adaptive_update']
        expected = prior.evaluate(self.history.time)
        log_mass = (np.log(prior.draw_weights) - .5 * np.sum(
            ((self.history.value - expected) / self.history.observation_uncertainty.sigma) ** 2, axis=1))
        mass = np.exp(log_mass - log_mass.max())
        np.testing.assert_allclose(update.posterior_weights, mass / mass.sum())
        np.testing.assert_array_equal(update.reference.value_draws, prior.value_draws)
        np.testing.assert_allclose(update.reference.central_curve,
                                   update.posterior_weights @ prior.value_draws)
        old = self.updated.analyzed_existing['in_vivo']
        np.testing.assert_array_equal(old.value, self.history.value)
        np.testing.assert_array_equal(old.observation_uncertainty.sigma, [.03, .04])
        np.testing.assert_array_equal(old.observation_uncertainty.replicate_counts, [4, 16])
        trial = self.updated.comparison.results[CANDIDATE]
        for batches in trial.observation_batches['in_vivo']:
            np.testing.assert_array_equal(batches['existing'].value, self.history.value)
            np.testing.assert_array_equal(batches['existing'].observation_uncertainty.sigma, [.03, .04])
        counts = trial.sampling_counts['in_vivo']
        self.assertEqual((counts.additional_distinct_times, counts.repeated_existing_times), (1, 1))

    def test_fixed_update_needs_no_future_model_and_replicates_do_not_change_weights(self):
        for mode, count in (('fixed', 'inactive'), ('additions', '9')):
            with self.subTest(mode=mode):
                values = source_form(combined_in_vivo_mode=mode,
                    combined_in_vivo_reference_update='reweight_prior',
                    combined_candidate_0_in_vivo_times='4,8',
                    combined_candidate_0_in_vivo_replicates=count)
                if mode == 'fixed':
                    values['combined_in_vivo_observation_kind'] = 'inactive invalid value'
                result = run(values, existing_in_vivo=self.history,
                             scaling_source=self.vitro, distribution=self.ratios)
                np.testing.assert_allclose(result.references['in_vivo'].draw_weights,
                                           self.updated.references['in_vivo'].draw_weights)
                if mode == 'fixed':
                    self.assertIsNone(result.designs[CANDIDATE].in_vivo_observation_model)
                    self.assertFalse(any(key.startswith('observation_model_')
                                         for key in result.references['in_vivo'].metadata))
                    self.assertEqual(result.comparison.results[CANDIDATE].sampling_counts['in_vivo'].new_measurements, 0)

    def test_cv_fallback_uses_completed_responses_once_and_requires_explicit_selection(self):
        old = TimeCourse(self.history.time, self.history.value)
        values = source_form(combined_in_vivo_mode='fixed',
            combined_in_vivo_reference_update='reweight_prior',
            combined_in_vivo_historical_error='future_model',
            combined_in_vivo_observation_kind='constant_cv',
            combined_in_vivo_observation_value='.1', combined_in_vivo_minimum_sd='.02')
        assumed = run(values, existing_in_vivo=old, scaling_source=self.vitro, distribution=self.ratios)
        sigma = np.maximum(.1 * np.abs(old.value), .02)
        np.testing.assert_allclose(assumed.analyzed_existing['in_vivo'].observation_uncertainty.sigma, sigma)
        supplied = TimeCourse(old.time, old.value, observation_uncertainty=
                             ResolvedObservationUncertainty(sigma, response_kind='individual'))
        values['combined_in_vivo_historical_error'] = 'supplied'
        explicit = run(values, existing_in_vivo=supplied, scaling_source=self.vitro, distribution=self.ratios)
        np.testing.assert_allclose(assumed.references['in_vivo'].draw_weights,
                                   explicit.references['in_vivo'].draw_weights)
        with self.assertRaises(PlanningInputError) as error:
            run(values, existing_in_vivo=old, scaling_source=self.vitro, distribution=self.ratios)
        self.assertEqual(error.exception.field_id, 'combined_in_vivo_historical_error')

    def test_generating_ivivc_pair_and_assessed_ivivc_keep_separate_models_and_targets(self):
        values = ivivc_form(**{key: value for key, value in source_form('ivivc').items()
                              if key.startswith('combined_reference_') or key == 'combined_in_vivo_source'},
                            combined_normalization='initial_value', combined_assess_target='on',
                            combined_ivivc_in_vivo_model='exponential_normalized')
        assessed_target = course(time=(1., 3.), rate=.2, precision=False)
        result = run(values, existing_in_vitro=course(rate=.2), prediction=assessed_target,
                     reference_in_vitro=self.vitro, reference_in_vivo=self.vivo,
                     reference_prediction=self.target)
        source = result.source_details['in_vivo']['reference_source']
        self.assertEqual(source['selection'], 'approach2:exponential_normalized|exponential')
        self.assertEqual(result.request.ivivc_options['model_name'], 'exponential_normalized')
        np.testing.assert_allclose(result.references['in_vivo'].central_curve,
                                   np.exp(-.1 * result.references['in_vivo'].time_grid), atol=.003)
        simulation = result.comparison.results[CANDIDATE]
        self.assertTrue(simulation.ivivc.fit_success.all())
        self.assertTrue(simulation.recovery['in_vivo'].curve_available.all())
        np.testing.assert_array_equal(result.request.ivivc_options['prediction'].time, assessed_target.time)
        self.assertEqual(len(source['source_curves'][-1]['time']), len(self.target.time))

    def test_measured_update_uses_fixed_scale_and_fitting_completed_data_does_not_reweight(self):
        history = TimeCourse(self.history.time, 10 * self.history.value, observation_uncertainty=
            ResolvedObservationUncertainty([.3, .4], response_kind='mean', replicate_counts=[4, 16]))
        updated = run(form(combined_in_vivo_mode='additions', combined_normalization='initial_value',
            combined_in_vivo_reference_update='reweight_prior', combined_candidate_0_in_vivo_times='4,8'),
            existing_in_vivo=history, in_vivo_source=self.vivo)
        np.testing.assert_allclose(updated.analyzed_existing['in_vivo'].value, self.history.value)
        np.testing.assert_allclose(updated.analyzed_existing['in_vivo'].observation_uncertainty.sigma, [.03, .04])
        self.assertIn('adaptive_update', updated.source_details['in_vivo'])
        fitted = run(form(combined_in_vivo_mode='fixed', combined_in_vivo_source='existing',
            combined_in_vivo_reference_update='reweight_prior'), existing_in_vivo=course())
        self.assertNotIn('adaptive_update', fitted.source_details['in_vivo'])
        self.assertNotIn('adaptive_reweighting', fitted.references['in_vivo'].metadata)
        self.assertEqual(fitted.settings['reference_updates']['in_vivo'], 'none')
        with self.assertRaises(PlanningInputError) as error:
            run(form(combined_in_vivo_mode='fixed', combined_in_vivo_reference_update='reweight_prior'),
                existing_in_vivo=self.vivo, in_vivo_source=self.vivo)
        self.assertEqual(error.exception.field_id, 'combined_in_vivo_reference_update')

    def test_blank_reference_models_return_visible_combined_field_errors(self):
        cases = [
            (source_form(combined_reference_scaling_model=''), 'combined_reference_scaling_model'),
            (source_form('ivivc', combined_reference_ivivc_in_vitro_model=''),
             'combined_reference_ivivc_in_vitro_model'),
            (source_form('ivivc', combined_reference_ivivc_in_vivo_model=''),
             'combined_reference_ivivc_in_vivo_model'),
            (source_form('ivivc', combined_reference_ivivc_approach='approach1',
                         combined_reference_ivivc_method='time_mapping',
                         combined_reference_ivivc_model=''), 'combined_reference_ivivc_model'),
            (source_form('ivivc', combined_in_vivo_model=''), 'combined_in_vivo_model'),
        ]
        for values, field in cases:
            with self.subTest(field=field), self.assertRaises(PlanningInputError) as caught:
                run(values, scaling_source=self.vitro, distribution=self.ratios,
                    reference_in_vitro=self.vitro, reference_in_vivo=self.vivo,
                    reference_prediction=self.target)
            self.assertEqual(caught.exception.field_id, field)

    def test_domain_and_extrapolation_errors_preserve_requested_times_and_ratio_mass(self):
        cases = [
            (source_form(combined_reference_last_time='3'), 'combined_candidate_0_in_vivo_times'),
            (source_form('ivivc', combined_reference_last_time='20'), 'combined_in_vivo_allow_extrapolation'),
        ]
        for values, field in cases:
            with self.subTest(field=field), self.assertRaises(PlanningInputError) as error:
                run(values, scaling_source=self.vitro, distribution=self.ratios,
                    reference_in_vitro=self.vitro, reference_in_vivo=self.vivo,
                    reference_prediction=self.target)
            self.assertEqual(error.exception.field_id, field)
        ratios = EmpiricalTimeScaleDistribution([.5, 2.], weights=[1., 3.])
        with self.assertRaises(PlanningInputError) as error:
            run(source_form(), scaling_source=self.vitro, distribution=ratios)
        self.assertEqual(error.exception.field_id, 'combined_reference_scaling_allow_extrapolation')
        allowed = run(source_form(combined_reference_scaling_allow_extrapolation='on'),
                      scaling_source=self.vitro, distribution=ratios)
        np.testing.assert_allclose(time_scaling_weight_summary(allowed.references['in_vivo'])['current_weights'], [.25, .75])
        constant = TimeCourse(self.vitro.time, np.full(9, 10.),
                              observation_uncertainty=self.vitro.observation_uncertainty)
        with self.assertRaises(PlanningInputError) as error:
            run(source_form('ivivc', combined_normalization='min_max'),
                reference_in_vitro=constant, reference_in_vivo=self.vivo,
                reference_prediction=self.target)
        self.assertEqual(error.exception.field_id, 'combined_normalization')

    def test_optional_update_model_uses_supplied_precision_and_rejects_missing_precision(self):
        prior = self.updated.source_details['in_vivo']['prior_reference']
        observed = existing_observations_from_time_course(self.history)
        no_precision = existing_observations_from_time_course(TimeCourse(self.history.time, self.history.value))
        for operation in (reweight_reference_ensemble, reweight_time_scaled_reference):
            with self.subTest(operation=operation.__name__):
                supplied = operation(prior, observed)
                with_future = operation(prior, observed, ObservationModel('constant_sd', 100., 99))
                np.testing.assert_allclose(supplied.posterior_weights, with_future.posterior_weights)
                with self.assertRaises(ValueError):
                    operation(prior, no_precision)

    def test_results_retain_updated_curves_ratio_records_and_source_coordinates(self):
        context = present_combined_result(self.updated)
        preview, = context['source_previews']
        self.assertTrue(preview['derived'])
        self.assertTrue(preview['updated'])
        self.assertEqual([row['source'] for row in preview['ratios']], ['A', 'A2', 'B', 'Unused'])
        weights = time_scaling_weight_summary(self.updated.references['in_vivo'])
        np.testing.assert_allclose([float(row['current']) for row in preview['ratios']],
                                   weights['current_weights'], rtol=5e-5, atol=1e-8)
        self.assertEqual(preview['ratios'][-1]['current'], '0')
        traces = preview['figure']['data']
        np.testing.assert_allclose(next(row['y'] for row in traces if row.get('name') == 'Updated generating reference'),
                                   self.updated.references['in_vivo'].central_curve)
        source_plot, = preview['source_charts']
        np.testing.assert_array_equal(source_plot['figure']['data'][0]['x'], self.vitro.time)
        try:
            from jinja2 import Environment, FileSystemLoader, StrictUndefined
        except ImportError:
            return  # Numerical presentation checks above still ran.
        template = Environment(loader=FileSystemLoader(Path(__file__).parents[1] / 'templates'),
                               autoescape=True, undefined=StrictUndefined)
        template.get_template('design/_combined_results.html').render(**context)


if __name__ == '__main__':
    unittest.main()
