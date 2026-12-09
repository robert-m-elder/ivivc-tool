"""Combined candidate previews share the actual comparison preparation path.

These small real runs cover the boundaries between source preparation,
generation, retained data, and comparison. The numerical scheduling helper has
its own tests; no substitute optimizer or web framework is used here.
"""

from pathlib import Path
import re
import unittest
import warnings
from unittest.mock import patch

import numpy as np

from ivivc_core import ResolvedObservationUncertainty, TimeCourse
from study_design_core import EmpiricalTimeScaleDistribution
from utilities.design_combined import run_combined_comparison, run_combined_generation
from utilities.design_combined_results import present_combined_result
from utilities.design_planning import PlanningInputError
from test_design_combined import CANDIDATE, course, form
from test_design_combined_references import source_form
from test_design_reference_sources import courses

try:
    from jinja2 import Environment, FileSystemLoader, StrictUndefined
except ImportError:
    Environment = None


def generated_form(**changes):
    values = dict(
        combined_candidate_0_in_vivo_kind='generated',
        combined_candidate_0_in_vivo_number_of_times='3',
        combined_in_vivo_first_time='0', combined_in_vivo_last_time='8',
        combined_in_vivo_time_step='1', combined_in_vivo_baseline_time='0',
        combined_in_vivo_fixed_times='0',
    )
    values.update(changes)
    return form(**values)


def timing_window(**changes):
    values = dict(kind='window', label='Early observations',
                  lower_mode='numeric', lower_time='0',
                  upper_mode='numeric', upper_time='4',
                  minimum_count='2', count_scope='new')
    values.update(changes)
    return {'combined_in_vivo_timing_0_' + key: value for key, value in values.items()}


def partly_feasible_form():
    """One failed environment rejects only its whole named combination."""
    return generated_form(
        combined_recover_in_vitro='on',
        combined_in_vitro_mode='prospective', combined_in_vitro_source='file',
        combined_in_vitro_model='exponential_normalized',
        combined_in_vitro_recovery_model='exponential_normalized',
        combined_in_vitro_observation_kind='constant_sd',
        combined_in_vitro_observation_value='.03',
        combined_in_vitro_first_time='0', combined_in_vitro_last_time='8',
        combined_in_vitro_time_step='1', combined_in_vitro_fixed_times='0',
        combined_candidate_0_in_vivo_number_of_times='1',
        combined_candidate_0_in_vitro_kind='generated',
        combined_candidate_0_in_vitro_number_of_times='3',
        combined_candidate_0_in_vitro_replicates='2',
        combined_candidate_1_name='Complete candidate',
        combined_candidate_1_in_vivo_kind='generated',
        combined_candidate_1_in_vivo_number_of_times='3',
        combined_candidate_1_in_vivo_replicates='2',
        combined_candidate_1_in_vitro_kind='generated',
        combined_candidate_1_in_vitro_number_of_times='3',
        combined_candidate_1_in_vitro_replicates='2',
        **timing_window(),
    )


def execute(operation, values, **inputs):
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Mean of empty slice', category=RuntimeWarning)
        return operation(values, **inputs)


def generate(values=None, **inputs):
    values = generated_form() if values is None else values
    if values.get('combined_in_vivo_source') == 'file':
        inputs.setdefault('in_vivo_source', course())
    return execute(run_combined_generation, values, **inputs)


class CombinedCandidateGeneration(unittest.TestCase):
    def assert_matches_comparison(self, values, **inputs):
        preview = generate(values, **inputs)
        comparison = execute(run_combined_comparison, values, **inputs)
        self.assertIsNone(preview.comparison)
        self.assertEqual(set(preview.designs), set(comparison.designs))
        for side in preview.source_details:
            if preview.references.get(side) is None:
                continue
            np.testing.assert_array_equal(preview.references[side].time_grid,
                                          comparison.references[side].time_grid)
            np.testing.assert_array_equal(preview.references[side].value_draws,
                                          comparison.references[side].value_draws)
        for name in preview.designs:
            for side in ('in_vitro', 'in_vivo'):
                np.testing.assert_array_equal(getattr(preview.designs[name], side + '_times'),
                                              getattr(comparison.designs[name], side + '_times'))
        return preview, comparison

    def test_preview_ignores_simulation_assessment_and_manual_only_companion_inputs(self):
        values = generated_form(
            combined_recover_in_vivo='', combined_ivivc='on',
            combined_in_vivo_recovery_model='linear',
            combined_approach='unused invalid approach',
            combined_ivivc_in_vitro_model='unused invalid model',
            combined_ivivc_in_vivo_model='unused invalid model',
            combined_method='unused invalid method', combined_assess_target='on',
            combined_relationship='', combined_evaluation_times='not times',
            combined_interval_draws='not a count', n_simulations='not a count',
            combined_in_vitro_mode='prospective', combined_in_vitro_source='file',
            combined_in_vitro_model='unused invalid model',
            combined_in_vitro_observation_kind='time_profile_sd',
            combined_candidate_0_in_vitro_kind='manual',
            combined_candidate_0_in_vitro_times='0,2,4,8',
            combined_candidate_0_in_vitro_replicates='2',
        )
        with patch('utilities.design_combined.compare_combined_designs',
                   side_effect=AssertionError('Generation must not simulate studies')):
            result = generate(values, prediction=object(), in_vitro_source=object(),
                              existing_in_vitro=object(), in_vitro_profile=object())
        self.assertIsNone(result.comparison)
        self.assertEqual(set(result.source_details), {'in_vivo'})
        self.assertEqual(set(result.source_fits), {'in_vivo'})
        self.assertEqual(result.settings['generation_models']['in_vivo'], 'linear')
        self.assertEqual(result.source_fits['in_vivo'].model_name, 'exponential_normalized')
        generated, = [row for row in result.generation_outcomes if row['kind'] == 'generated']
        self.assertEqual(generated['status'], 'available')
        self.assertEqual(generated['generation_model'], 'linear')
        self.assertEqual(len(generated['times']), 3)

    def test_measured_preview_matches_comparison_across_the_entire_requested_range(self):
        values = generated_form(
            combined_in_vivo_last_time='9.5', combined_in_vivo_time_step='2',
            combined_in_vivo_allow_extrapolation='on',
            combined_candidate_1_name='Manual comparison',
            combined_candidate_1_in_vivo_kind='manual',
            combined_candidate_1_in_vivo_times='0,3,7.5',
            combined_candidate_1_in_vivo_replicates='2',
        )
        preview, compared = self.assert_matches_comparison(values, in_vivo_source=course())
        np.testing.assert_array_equal(preview.references['in_vivo'].time_grid[[0, -1]],
                                      [0., 9.5])
        self.assertLess(preview.designs[CANDIDATE].in_vivo_times.max(), 9.5)
        np.testing.assert_array_equal(preview.designs['Manual comparison'].in_vivo_times,
                                      [0., 3., 7.5])
        np.testing.assert_array_equal(
            compared.source_details['in_vivo']['recovery_evaluation_times'],
            preview.references['in_vivo'].time_grid)
        self.assertEqual(set(compared.comparison.results), {CANDIDATE, 'Manual comparison'})
        with self.assertRaises(PlanningInputError) as caught:
            generate(dict(values, combined_in_vivo_allow_extrapolation=''))
        self.assertEqual(caught.exception.field_id, 'combined_in_vivo_allow_extrapolation')

    def test_derived_preview_and_comparison_preserve_the_independent_reference_range(self):
        vitro, vivo, target = courses(sigma=.02, counts=np.full(9, 4))
        for source in ('scaling', 'ivivc'):
            with self.subTest(source=source):
                values = source_form(source, **generated_form(
                    combined_in_vivo_source=source,
                    combined_reference_first_time='0', combined_reference_last_time='8',
                    combined_in_vivo_last_time='6.5', combined_in_vivo_time_step='2',
                ))
                inputs = (dict(scaling_source=vitro,
                               distribution=EmpiricalTimeScaleDistribution([2., 3.], weights=[1., 3.]))
                          if source == 'scaling' else
                          dict(reference_in_vitro=vitro, reference_in_vivo=vivo,
                               reference_prediction=target))
                preview, compared = self.assert_matches_comparison(values, **inputs)
                np.testing.assert_array_equal(preview.references['in_vivo'].time_grid[[0, -1]],
                                              [0., 8.])
                self.assertLess(preview.designs[CANDIDATE].in_vivo_times.max(), 8.)
                self.assertIsNone(preview.analyzed_existing.get('in_vivo'))
                counts = compared.comparison.results[CANDIDATE].sampling_counts['in_vivo']
                self.assertEqual((counts.existing_distinct_times, counts.additional_distinct_times,
                                  counts.new_measurements), (0, 3, 9))
                self.assertEqual(preview.source_details['in_vivo']['source_kind'], source)

    def test_additions_count_mandatory_new_times_once_and_preserve_retained_sem(self):
        source = course()
        source = TimeCourse(source.time, 10 * source.value)
        old = TimeCourse([0., 2.], [10., 8.2], observation_uncertainty=
            ResolvedObservationUncertainty([.3, .4], response_kind='mean',
                                           replicate_counts=[4, 16], source='supplied_sem'))
        values = generated_form(
            combined_in_vivo_mode='additions', combined_normalization='initial_value',
            combined_in_vivo_first_time_mode='latest_completed',
            combined_in_vivo_first_time='inactive invalid first time',
            combined_in_vivo_future_policy='future_only', combined_in_vivo_fixed_times='0,4',
            combined_candidate_0_in_vivo_number_of_times='2',
        )
        preview, compared = self.assert_matches_comparison(
            values, in_vivo_source=source, existing_in_vivo=old)
        new = preview.designs[CANDIDATE].in_vivo_times
        self.assertEqual(len(new), 2)
        self.assertIn(4., new)
        self.assertTrue((new > 2.).all())
        self.assertFalse(np.isin(new, old.time).any())
        analyzed = preview.analyzed_existing['in_vivo']
        np.testing.assert_allclose(analyzed.value, old.value / 10)
        np.testing.assert_allclose(analyzed.observation_uncertainty.sigma, [.03, .04])
        np.testing.assert_array_equal(analyzed.observation_uncertainty.replicate_counts, [4, 16])
        np.testing.assert_array_equal(old.value, [10., 8.2])
        np.testing.assert_array_equal(old.observation_uncertainty.sigma, [.3, .4])
        row, = [item for item in preview.generation_outcomes if item['kind'] == 'generated']
        self.assertEqual(row['requested_additional_times'], 2)
        self.assertEqual(row['new_units'], 6)
        simulated = compared.comparison.results[CANDIDATE]
        self.assertEqual(simulated.sampling_counts['in_vivo'].additional_distinct_times, 2)
        self.assertEqual(simulated.sampling_counts['in_vivo'].new_measurements, 6)
        for batches in simulated.observation_batches['in_vivo']:
            np.testing.assert_allclose(batches['existing'].value, old.value / 10)
            np.testing.assert_allclose(batches['existing'].observation_uncertainty.sigma,
                                       [.03, .04])

    def test_generation_requires_explicit_historical_precision_without_inventing_counts(self):
        old = course(time=(0., 2.), precision=False)
        values = generated_form(
            combined_in_vivo_mode='additions',
            combined_in_vivo_future_policy='future_only',
            combined_candidate_0_in_vivo_number_of_times='2',
            combined_candidate_0_in_vivo_replicates='9',
        )
        with self.assertRaises(PlanningInputError) as caught:
            generate(values, existing_in_vivo=old)
        self.assertEqual(caught.exception.field_id, 'combined_in_vivo_historical_error')
        self.assertIsNone(old.observation_uncertainty)
        explicit = generate(dict(values, combined_in_vivo_historical_error='future_model'),
                            existing_in_vivo=old)
        precision = explicit.analyzed_existing['in_vivo'].observation_uncertainty
        np.testing.assert_allclose(precision.sigma, .03)
        self.assertEqual(precision.response_kind, 'individual')
        self.assertEqual(precision.source, 'future_model_assumption')
        self.assertIsNone(precision.replicate_counts)
        self.assertIsNone(old.observation_uncertainty)

    def test_infeasible_candidates_remain_diagnostics_and_are_never_simulated(self):
        values = generated_form(
            combined_candidate_0_in_vivo_number_of_times='1',
            combined_candidate_1_name='Feasible schedule',
            combined_candidate_1_in_vivo_kind='generated',
            combined_candidate_1_in_vivo_number_of_times='3',
            combined_candidate_1_in_vivo_replicates='2',
            **timing_window(),
        )
        preview, compared = self.assert_matches_comparison(values, in_vivo_source=course())
        self.assertEqual(set(preview.designs), {'Feasible schedule'})
        self.assertEqual(set(compared.comparison.results), {'Feasible schedule'})
        self.assertEqual(compared.settings['requested_candidate_count'], 2)
        outcomes = {row['candidate']: row for row in compared.generation_outcomes}
        self.assertEqual(outcomes[CANDIDATE]['status'], 'infeasible')
        self.assertEqual(len(outcomes[CANDIDATE]['times']), 0)
        self.assertTrue(outcomes[CANDIDATE]['message'])
        self.assertEqual(outcomes['Feasible schedule']['status'], 'available')
        self.assertEqual(outcomes['Feasible schedule']['requirement_evaluation'].status, 'satisfied')

        all_failed = generated_form(combined_candidate_0_in_vivo_number_of_times='1',
                                    **timing_window())
        result = execute(run_combined_comparison, all_failed, in_vivo_source=course())
        self.assertFalse(result.designs)
        self.assertIsNone(result.comparison)
        self.assertIsNone(result.request)
        self.assertEqual(result.settings['requested_candidate_count'], 1)
        self.assertEqual(result.generation_outcomes[0]['status'], 'infeasible')
        present_combined_result(result)


@unittest.skipUnless(Environment is not None, 'Rendering requires the installed Jinja environment.')
class CombinedGenerationRendering(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.templates = Environment(loader=FileSystemLoader(Path(__file__).parents[1] / 'templates'),
                                    autoescape=True, undefined=StrictUndefined)

    def render_generation(self, result):
        from utilities.design_combined_results import present_combined_generation_result

        context = present_combined_generation_result(result)
        return self.templates.get_template('design/_candidate_generation.html').render(**context)

    def test_preview_copies_only_complete_candidates_and_keeps_the_failed_side_visible(self):
        result = generate(partly_feasible_form(), in_vitro_source=course(rate=.2))
        self.assertEqual(set(result.designs), {'Complete candidate'})
        statuses = {(row['candidate_index'], row['side']): row['status']
                    for row in result.generation_outcomes}
        self.assertEqual(statuses[(0, 'in_vitro')], 'available')
        self.assertEqual(statuses[(0, 'in_vivo')], 'infeasible')
        html = self.render_generation(result)
        self.assertIn('Candidate &lt;tag-marker&gt;', html)
        self.assertNotIn('<tag-marker>', html)
        self.assertIn('infeasible', html.lower())
        copy_ids = set(re.findall(r'data-copy-generated-candidate="([^"]+)"', html))
        expected = {variant['variant_id']
                    for name, variant in result.settings['candidate_manifest']['variants'].items()
                    if name in result.designs}
        self.assertEqual(copy_ids, expected)
        self.assertNotRegex(html, r'>\s*(?:nan|[-+]?inf(?:inity)?)\s*<')

    def test_all_failed_preview_and_comparison_render_diagnostics_without_substitute_schedules(self):
        values = generated_form(combined_candidate_0_in_vivo_number_of_times='1',
                                **timing_window())
        preview = generate(values)
        self.assertFalse(preview.designs)
        html = self.render_generation(preview)
        self.assertIn('Candidate &lt;tag-marker&gt;', html)
        self.assertIn('infeasible', html.lower())
        self.assertNotIn('data-copy-generated-candidate=', html)
        compared = execute(run_combined_comparison, values, in_vivo_source=course())
        self.assertIsNone(compared.comparison)
        context = present_combined_result(compared)
        html = self.templates.get_template('design/_combined_results.html').render(**context)
        self.assertIn('data-combined-result', html)
        self.assertIn('Candidate &lt;tag-marker&gt;', html)
        self.assertNotIn('<tag-marker>', html)
        self.assertIn('infeasible', html.lower())
        self.assertNotRegex(html, r'>\s*(?:nan|[-+]?inf(?:inity)?)\s*<')


if __name__ == '__main__':
    unittest.main()
