"""Small real Combined04 requests preserve data roles and independent outcomes.

The numerical simulator has its own regression tests. These tests exercise the
form adapter, its resource limits, and presentation of its actual results.
"""

from html.parser import HTMLParser
import json
from pathlib import Path
import unittest
import warnings
from unittest.mock import patch

import numpy as np

from ivivc_core import ResolvedObservationUncertainty, TimeCourse
from utilities.design_combined import run_combined_comparison
from utilities.design_combined_results import present_combined_result
from utilities.design_planning import PlanningInputError

try:
    from jinja2 import Environment, FileSystemLoader, StrictUndefined
except ImportError:
    Environment = None


CANDIDATE = 'Candidate <tag-marker>'


def form(**changes):
    values = dict(
        task='combined', combined_recover_in_vivo='on',
        combined_in_vivo_mode='prospective', combined_in_vivo_source='file',
        combined_in_vivo_model='exponential_normalized',
        combined_in_vivo_recovery_model='exponential_normalized',
        combined_in_vivo_observation_kind='constant_sd',
        combined_in_vivo_observation_value='.03',
        combined_candidate_0_name=CANDIDATE,
        combined_candidate_0_in_vivo_times='0,4,8',
        combined_candidate_0_in_vivo_replicates='3',
        combined_normalization='none', reference_draws='4',
        n_simulations='2', random_seed='19',
    )
    values.update(changes)
    return values


def ivivc_form(**changes):
    values = dict(
        combined_ivivc='on', combined_approach='approach2',
        combined_ivivc_in_vitro_model='exponential_normalized',
        combined_ivivc_in_vivo_model='exponential',
        combined_method='value_ratio', combined_relationship='on',
        combined_interpolation='default',
        combined_evaluation_times='1,3', combined_interval_draws='8',
        combined_in_vitro_mode='fixed', combined_in_vitro_source='none',
    )
    values.update(changes)
    return form(**values)


def course(*, time=(0., 2., 4., 6., 8.), rate=.1, precision=True):
    time = np.asarray(time, dtype=float)
    values = np.exp(-rate * time) * np.resize([1., 1.001, .999, 1.002, .999], len(time))
    errors = None if not precision else ResolvedObservationUncertainty(
        np.linspace(.01, .03, len(time)), response_kind='mean',
        replicate_counts=np.full(len(time), 4), source='supplied_sem')
    return TimeCourse(time, values, observation_uncertainty=errors)


def run(values=None, **arguments):
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Mean of empty slice', category=RuntimeWarning)
        return run_combined_comparison(form() if values is None else values, **arguments)


class RenderedResult(HTMLParser):
    def __init__(self):
        super().__init__()
        self.elements, self.figures = [], []
        self._figure = None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        self.elements.append((tag, attrs))
        if tag == 'script' and 'data-design-plot-spec' in attrs:
            self._figure = []

    def handle_data(self, text):
        if self._figure is not None:
            self._figure.append(text)

    def handle_endtag(self, tag):
        if tag == 'script' and self._figure is not None:
            self.figures.append(json.loads(''.join(self._figure)))
            self._figure = None


class CombinedFrontendAdapter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = course()
        cls.prospective = run(form(
            combined_in_vitro_mode='inactive invalid value',
            combined_in_vitro_source='inactive invalid value',
            combined_in_vitro_recovery_model='inactive invalid value',
            combined_in_vitro_observation_value='inactive invalid value',
            combined_candidate_0_in_vitro_times='inactive invalid value',
            combined_candidate_0_in_vitro_replicates='inactive invalid value',
            combined_approach='inactive invalid value',
            combined_interval_draws='inactive invalid value',
            cal_approach='inactive invalid value', cal_candidate_6_name='inactive old task',
        ), in_vivo_source=cls.source)
        cls.history = course()
        cls.fixed = run(form(
            combined_in_vivo_mode='fixed', combined_in_vivo_source='none',
            combined_candidate_0_in_vivo_times='inactive invalid value',
            combined_candidate_0_in_vivo_replicates='inactive invalid value',
            combined_in_vivo_observation_value='inactive invalid value',
        ), existing_in_vivo=cls.history)

    def test_one_environment_needs_no_companion_and_does_not_retain_source_rows(self):
        result = self.prospective
        simulated = result.comparison.results[CANDIDATE]
        self.assertEqual(result.settings['active_sides'], ('in_vivo',))
        self.assertIsNone(result.request.in_vitro)
        self.assertIsNone(result.request.ivivc_options)
        self.assertEqual(set(result.source_fits), {'in_vivo'})
        self.assertEqual(set(simulated.recovery), {'in_vivo'})
        self.assertIsNone(simulated.ivivc)
        self.assertTrue(simulated.recovery['in_vivo'].curve_available.all())
        self.assertTrue(all(item is None for item in simulated.observations['in_vitro']))
        self.assertIsNone(result.analyzed_existing['in_vivo'])
        counts = simulated.sampling_counts['in_vivo']
        self.assertEqual((counts.existing_distinct_times, counts.additional_distinct_times,
                          counts.repeated_existing_times, counts.new_measurements), (0, 3, 0, 9))
        for observed in simulated.observations['in_vivo']:
            np.testing.assert_array_equal(observed.time, [0., 4., 8.])
            np.testing.assert_allclose(observed.observation_uncertainty.sigma, .03 / np.sqrt(3))
        # The source has five rows; its unused times do not become observations.
        self.assertEqual(len(self.source.time), 5)

    def test_fixed_only_baseline_preserves_data_and_precision_without_inventing_truth(self):
        result = self.fixed
        simulated = result.comparison.results[CANDIDATE]
        recovered = simulated.recovery['in_vivo']
        self.assertEqual(result.settings['varied_environment'], 'none')
        self.assertEqual(result.comparison.simulation_plans, {})
        self.assertIsNone(result.references['in_vivo'])
        self.assertIsNone(recovered.true_curves)
        self.assertTrue(recovered.curve_available.all())
        self.assertTrue(np.isnan(recovered.integrated_rmse).all())
        counts = simulated.sampling_counts['in_vivo']
        self.assertEqual((counts.existing_distinct_times, counts.additional_distinct_times,
                          counts.new_measurements), (5, 0, 0))
        for observed in simulated.observations['in_vivo']:
            np.testing.assert_array_equal(observed.value, self.history.value)
            np.testing.assert_array_equal(observed.observation_uncertainty.sigma,
                                          self.history.observation_uncertainty.sigma)
            np.testing.assert_array_equal(observed.observation_uncertainty.replicate_counts,
                                          self.history.observation_uncertainty.replicate_counts)
        summary = result.comparison.summaries[CANDIDATE]['recovery']['in_vivo']
        self.assertEqual(summary['n_truth_available'], 0)
        self.assertEqual(summary['metrics']['integrated_rmse']['n_available'], 0)

    def test_additions_count_repeated_times_separately_and_keep_historical_sem(self):
        old = course(time=(0., 4.))
        before = (old.value.copy(), old.observation_uncertainty.sigma.copy())
        result = run(form(combined_in_vivo_mode='additions',
                          combined_candidate_0_in_vivo_times='4,8'),
                     existing_in_vivo=old, in_vivo_source=self.source)
        simulated = result.comparison.results[CANDIDATE]
        counts = simulated.sampling_counts['in_vivo']
        self.assertEqual((counts.existing_distinct_times, counts.proposed_measurement_times,
                          counts.additional_distinct_times, counts.repeated_existing_times,
                          counts.new_measurements, counts.total_distinct_times), (2, 2, 1, 1, 6, 3))
        for batches, observed in zip(simulated.observation_batches['in_vivo'],
                                     simulated.observations['in_vivo']):
            np.testing.assert_array_equal(batches['existing'].time, old.time)
            np.testing.assert_array_equal(batches['existing'].value, before[0])
            np.testing.assert_array_equal(batches['existing'].observation_uncertainty.sigma, before[1])
            np.testing.assert_array_equal(batches['existing'].observation_uncertainty.replicate_counts, [4, 4])
            np.testing.assert_allclose(batches['additions'].observation_uncertainty.sigma, .03 / np.sqrt(3))
            self.assertEqual(len(observed.time), 4)
            self.assertEqual(np.count_nonzero(observed.time == 4.), 2)
        np.testing.assert_array_equal(old.value, before[0])
        np.testing.assert_array_equal(old.observation_uncertainty.sigma, before[1])

    def test_source_row_order_fixes_preprocessing_constants_and_sem_is_transformed_once(self):
        source = TimeCourse([4., 0., 2., 6., 8.], [80., 100., 90., 70., 60.])
        old = TimeCourse([0., 4.], [100., 80.], observation_uncertainty=
            ResolvedObservationUncertainty([4., 2.], response_kind='mean', replicate_counts=[9, 4]))
        result = run(form(
            combined_in_vivo_mode='additions', combined_in_vivo_model='linear',
            combined_in_vivo_recovery_model='linear', combined_normalization='initial_value',
            combined_one_minus='on', combined_candidate_0_in_vivo_times='4,8',
            combined_in_vivo_observation_value='.02',
        ), existing_in_vivo=old, in_vivo_source=source)
        transformed = result.analyzed_existing['in_vivo']
        np.testing.assert_allclose(transformed.value, 1. - old.value / 80.)
        np.testing.assert_allclose(transformed.observation_uncertainty.sigma, [4. / 80., 2. / 80.])
        np.testing.assert_array_equal(transformed.observation_uncertainty.replicate_counts, [9, 4])
        transform = result.source_details['in_vivo']['normalization']
        self.assertEqual([item['name'] for item in transform['records']], ['initial_value', 'one_minus'])
        self.assertAlmostEqual(transform['slope'], -1. / 80.)
        self.assertEqual(transform['intercept'], 1.)
        self.assertEqual(result.designs[CANDIDATE].in_vivo_observation_model.value, .02)
        np.testing.assert_array_equal(source.value, [80., 100., 90., 70., 60.])
        np.testing.assert_array_equal(old.value, [100., 80.])
        np.testing.assert_array_equal(old.observation_uncertainty.sigma, [4., 2.])

    def test_optional_mixed_ivivc_pair_uses_independent_recovery_and_generating_models(self):
        result = run(ivivc_form(
            combined_recover_in_vitro='on', combined_in_vitro_mode='prospective',
            combined_in_vitro_source='file', combined_in_vitro_model='exponential_normalized',
            combined_in_vitro_recovery_model='linear',
            combined_candidate_0_in_vitro_times='0,2,4,6,8',
            combined_candidate_0_in_vitro_replicates='3',
            combined_candidate_0_in_vivo_times='0,2,4,6,8',
            combined_assess_target='on',
        ), in_vitro_source=course(rate=.2), in_vivo_source=self.source,
            prediction=course(time=(1., 3.), rate=.2, precision=False))
        simulated = result.comparison.results[CANDIDATE]
        self.assertEqual(simulated.recovery['in_vitro'].model_name, 'linear')
        self.assertEqual(simulated.recovery['in_vivo'].model_name, 'exponential_normalized')
        self.assertEqual(result.source_fits['in_vivo'].model_name, 'exponential_normalized')
        self.assertTrue(simulated.ivivc.fit_success.all())
        key = 'approach2:exponential_normalized|exponential'
        self.assertEqual(result.settings['selection'], key)
        for assessment in simulated.ivivc.assessments:
            self.assertEqual(assessment.analysis[key].in_vitro_fit.model_name, 'exponential_normalized')
            self.assertEqual(assessment.analysis[key].in_vivo_fit.model_name, 'exponential')
            self.assertIsNotNone(assessment.prediction)
            self.assertTrue(assessment.prediction.point_available.all())
        context = present_combined_result(result)
        self.assertEqual({section['key'] for section in context['output_sections']}, {'relationship', 'prediction'})
        self.assertEqual(context['ivivc_fit_rows'][0]['fits'], 2)

    def test_missing_historical_precision_keeps_independent_approach1_outcomes(self):
        result = run(ivivc_form(
            combined_approach='approach1', combined_model='linear',
            combined_method='time_mapping', combined_interpolation='default',
            combined_in_vivo_mode='additions', combined_candidate_0_in_vivo_times='4,8',
        ), existing_in_vitro=course(rate=.2),
            existing_in_vivo=course(time=(0., 4.), precision=False), in_vivo_source=self.source)
        simulated = result.comparison.results[CANDIDATE]
        self.assertFalse(simulated.recovery['in_vivo'].fit_available.any())
        self.assertTrue(simulated.ivivc.fit_success.all())
        self.assertTrue(all(row['existing'].observation_uncertainty is None
                            for row in simulated.observation_batches['in_vivo']))
        self.assertTrue(all('assembly' in errors for errors in simulated.observation_errors['in_vivo']))
        for data, batches in zip(simulated.ivivc.in_vivo_data,
                                 simulated.observation_batches['in_vivo']):
            self.assertEqual(len(data.time), len(batches['existing'].time) + len(batches['additions'].time))
            self.assertIsNone(data.observation_uncertainty)
        context = present_combined_result(result)
        self.assertEqual(context['recovery_sections'][0]['rows'][0]['fits'], 0)
        self.assertEqual(context['ivivc_fit_rows'][0]['fits'], 2)

    def test_active_validation_points_to_combined_controls_and_dataset_roles(self):
        cases = [
            ({'combined_recover_in_vivo': ''}, 'combined-assessments'),
            ({'combined_in_vivo_mode': 'invalid'}, 'combined_in_vivo_mode'),
            ({'combined_in_vivo_source': 'none'}, 'combined_in_vivo_source'),
            ({'combined_in_vivo_recovery_model': 'invalid'}, 'combined_in_vivo_recovery_model'),
            ({'combined_in_vivo_recovery_model': ''}, 'combined_in_vivo_recovery_model'),
            ({'combined_in_vivo_model': ''}, 'combined_in_vivo_model'),
            ({'combined_candidate_0_in_vivo_times': '0,0,4'}, 'combined_candidate_0_in_vivo_times'),
            ({'combined_candidate_0_in_vivo_times': ''}, 'combined_candidate_0_in_vivo_times'),
            ({'combined_candidate_0_in_vivo_replicates': '1.5'}, 'combined_candidate_0_in_vivo_replicates'),
            ({'combined_candidate_0_in_vivo_kind': 'invalid'}, 'combined_candidate_0_in_vivo_kind'),
            ({'combined_candidate_6_name': 'Seventh'}, 'combined-candidates'),
            ({'n_simulations': '201'}, 'n_simulations'),
            ({'combined_in_vivo_observation_kind': 'time_profile_sd'}, 'combined-in-vivo-sd-profile-file'),
        ]
        for changes, field in cases:
            with self.subTest(field=field), self.assertRaises(PlanningInputError) as caught:
                run(form(**changes), in_vivo_source=self.source)
            self.assertEqual(caught.exception.field_id, field)
        with self.assertRaises(PlanningInputError) as caught:
            run()
        self.assertEqual(caught.exception.field_id, 'combined-in-vivo-source-file')
        with self.assertRaises(PlanningInputError) as caught:
            run(form(combined_in_vivo_mode='fixed', combined_in_vivo_source='none'))
        self.assertEqual(caught.exception.field_id, 'combined-existing-in-vivo-file')

    def test_blank_active_ivivc_models_return_their_own_field_errors(self):
        cases = [
            (ivivc_form(combined_ivivc_in_vitro_model=''), 'combined_ivivc_in_vitro_model'),
            (ivivc_form(combined_ivivc_in_vivo_model=''), 'combined_ivivc_in_vivo_model'),
            (ivivc_form(combined_approach='approach1', combined_method='time_mapping', combined_model=''), 'combined_model'),
        ]
        for values, field in cases:
            with self.subTest(field=field), self.assertRaises(PlanningInputError) as caught:
                run(values, in_vivo_source=self.source, existing_in_vitro=self.source)
            self.assertEqual(caught.exception.field_id, field)

    def test_propagation_and_target_budgets_reject_before_fitting_sources(self):
        oversized = course(time=np.linspace(0., 8., 201), precision=False)
        cases = [
            (ivivc_form(combined_assess_target='on'), oversized, 'combined-target-file'),
            (ivivc_form(combined_interval_draws='501'), None, 'combined_interval_draws'),
            (ivivc_form(n_simulations='200', combined_interval_draws='500',
                combined_evaluation_times=','.join(str(value) for value in range(100)),
                combined_candidate_0_in_vivo_replicates='1,2,3,4,5,6',
                combined_candidate_1_name='Second', combined_candidate_1_in_vivo_times='0,4,8',
                combined_candidate_1_in_vivo_replicates='1,2,3,4,5,6'),
             None, 'combined_interval_draws'),
        ]
        for values, target, field in cases:
            with self.subTest(field=field), patch('utilities.design_calibration.fit_reference_profile') as fit:
                with self.assertRaises(PlanningInputError) as caught:
                    run(values, in_vivo_source=self.source, prediction=target)
                self.assertEqual(caught.exception.field_id, field)
                fit.assert_not_called()

    def test_presenter_counts_and_recovery_values_come_from_actual_combined_results(self):
        for result in (self.prospective, self.fixed):
            with self.subTest(varied=result.settings['varied_environment']):
                context = present_combined_result(result)
                candidate = result.comparison.results[CANDIDATE]
                counts = candidate.sampling_counts['in_vivo']
                row = context['schedules'][0]
                self.assertEqual((row['existing'], row['additional'], row['repeated'], row['measurements']),
                                 (counts.existing_distinct_times, counts.additional_distinct_times,
                                  counts.repeated_existing_times, counts.new_measurements))
                section = context['recovery_sections'][0]
                row = section['rows'][0]
                summary = result.comparison.summaries[CANDIDATE]['recovery']['in_vivo']
                self.assertEqual(row['total'], 2)
                self.assertEqual(row['fits'], summary['n_fit_available'])
                self.assertEqual(row['truth'], summary['n_truth_available'])
                for key, metric in row['metrics'].items():
                    expected = summary['metrics'][key]
                    self.assertEqual(metric['count'], expected['n_available'])
                    if expected['n_available']:
                        np.testing.assert_allclose(float(metric['mean']), expected['mean'], rtol=5e-5, atol=1e-8)
                    else:
                        self.assertEqual(metric['mean'], '—')
                actual = candidate.recovery['in_vivo']
                recovered_trace = section['figure']['data'][-1]
                np.testing.assert_allclose(recovered_trace['x'], actual.evaluation_times)
                np.testing.assert_allclose(recovered_trace['y'],
                    np.median(actual.fitted_curves[actual.curve_available], axis=0))
                self.assertFalse(context['assess_ivivc'])
                self.assertEqual(context['output_sections'], [])

    @unittest.skipIf(Environment is None, 'Rendering requires the installed Jinja environment.')
    def test_real_result_template_retains_counts_plot_coordinates_and_escaped_identity(self):
        environment = Environment(loader=FileSystemLoader(Path(__file__).parents[1] / 'templates'),
                                  autoescape=True, undefined=StrictUndefined)
        for result in (self.prospective, self.fixed):
            context = present_combined_result(result)
            page = environment.get_template('design/_combined_results.html').render(**context)
            rendered = RenderedResult()
            rendered.feed(page)
            self.assertFalse(any(tag == 'tag-marker' for tag, _ in rendered.elements))
            self.assertIn('Candidate &lt;tag-marker&gt;', page)
            figure = next(item for item in rendered.figures
                          if item['layout']['uirevision'] == 'combined-recovery-in_vivo')
            self.assertEqual(figure, context['recovery_sections'][0]['figure'])
            identifiers = [attrs['id'] for _, attrs in rendered.elements if 'id' in attrs]
            self.assertEqual(len(identifiers), len(set(identifiers)))
            json.dumps(rendered.figures, allow_nan=False)


if __name__ == '__main__':
    unittest.main()
