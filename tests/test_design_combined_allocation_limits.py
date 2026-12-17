"""Combined allocation boundaries reach previews and real study simulation."""
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from ivivc_core import ResolvedObservationUncertainty, TimeCourse
from utilities.design_calibration import _candidate_requests
from utilities.design_combined import run_combined_comparison, run_combined_generation
from utilities.design_planning import PlanningInputError
from test_design_combined import CANDIDATE, course
from test_design_combined_candidates import SIDES, expand, inputs
from test_design_combined_generation import execute, generated_form
from test_design_combined_specifications import sweep

try:
    from jinja2 import Environment, FileSystemLoader, StrictUndefined
except ImportError:
    Environment = None


class CombinedAllocationLimits(unittest.TestCase):
    def test_named_generated_counts_accept_both_inclusive_boundaries_and_keep_preview_identity(self):
        for side in SIDES:
            prefix = 'combined_candidate_0_' + side + '_'
            other = next(item for item in SIDES if item != side)
            for count in (1, 30):
                with self.subTest(side=side, count=count):
                    values = inputs(**{prefix + 'kind': 'generated', prefix + 'number_of_times': str(count),
                                       prefix + 'replicates': '1,20'})
                    rows, manifest = expand(values)
                    self.assertEqual([row['sides'][side]['number_of_times'] for row in rows], [count, count])
                    self.assertEqual([row['sides'][side]['replicates'] for row in rows], [1, 20])
                    self.assertEqual(expand(values, prepared_sides=(other,))[1], manifest)

    def test_manual_named_schedules_accept_30_proposed_times_but_reject_31(self):
        for side in SIDES:
            field = 'combined_candidate_0_' + side + '_times'
            rows, _ = expand(inputs(**{field: ','.join(map(str, range(30)))}))
            np.testing.assert_array_equal(rows[0]['sides'][side]['times'], np.arange(30))
            with self.assertRaises(PlanningInputError) as caught:
                expand(inputs(**{field: ','.join(map(str, range(31)))}))
            self.assertEqual(caught.exception.field_id, 'cal_' + field[len('combined_'):])
            other = next(item for item in SIDES if item != side)
            preview, _ = expand(inputs(**{field: ','.join(map(str, range(31))),
                'combined_candidate_0_' + other + '_kind': 'generated'}), prepared_sides=(other,))
            self.assertEqual(set(preview[0]['sides']), {other})

    def test_all_sweep_modes_accept_30_times_and_20_replicates_in_each_future_environment(self):
        for mode in ('matched', 'in_vitro', 'in_vivo', 'independent'):
            with self.subTest(mode=mode):
                values = sweep(combined_sweep_mode=mode, combined_sweep_number_of_times='1,30',
                    combined_sweep_replicates='1,20',
                    combined_sweep_in_vitro_number_of_times='30', combined_sweep_in_vitro_replicates='20',
                    combined_sweep_in_vivo_number_of_times='30', combined_sweep_in_vivo_replicates='20')
                rows, manifest = expand(values)
                self.assertEqual(len(rows), 1 if mode == 'independent' else 4)
                self.assertTrue(all(max(v['allocation'][side]['number_of_times'] for v in manifest['variants'].values()) == 30
                                    and max(v['allocation'][side]['replicates'] for v in manifest['variants'].values()) == 20
                                    for side in SIDES))
        for suffix, maximum in (('number_of_times', 30), ('replicates', 20)):
            values = sweep(combined_sweep_number_of_times='1', combined_sweep_replicates='1')
            values['combined_sweep_' + suffix] = ','.join(map(str, range(1, maximum + 1)))
            self.assertEqual(len(expand(values)[0]), maximum)

    def test_out_of_range_allocations_fail_before_fitting_with_visible_input_targets(self):
        for operation in (run_combined_generation, run_combined_comparison):
            for systematic in (False, True):
                for suffix, invalid, maximum in (('number_of_times', '31', 30), ('replicates', '21', 20)):
                    with self.subTest(operation=operation.__name__, systematic=systematic, suffix=suffix):
                        values = generated_form()
                        prefix = 'combined_candidate_0_in_vivo_'
                        if systematic:
                            values = {key: value for key, value in values.items() if not key.startswith('combined_candidate_')}
                            values.update(combined_sweep_enabled='on', combined_sweep_number_of_times='30',
                                          combined_sweep_replicates='20')
                            prefix = 'combined_sweep_'
                        values[prefix + suffix] = invalid
                        with patch('utilities.design_combined.prepare_combined_environments',
                                   side_effect=AssertionError('Allocation validation must precede source fitting')):
                            with self.assertRaises(PlanningInputError) as caught:
                                operation(values)
                        self.assertEqual(caught.exception.field_id, prefix + suffix)
                        self.assertIn(str(maximum), str(caught.exception))

    def test_shared_calibration_parser_keeps_its_existing_defaults(self):
        prefix = 'cal_candidate_0_in_vivo_'
        settings = dict(varied_environment='in_vivo')
        values = {prefix + 'kind': 'generated', prefix + 'number_of_times': '20',
                  prefix + 'replicates': '100', 'cal_candidate_0_name': 'Legacy'}
        row, = _candidate_requests(values, settings, generation_only=True)
        self.assertEqual(row['sides']['in_vivo']['number_of_times'], 20)
        self.assertEqual(row['sides']['in_vivo']['replicates'], 100)
        for changes, suffix in (({'number_of_times': '21'}, 'number_of_times'), ({'replicates': '101'}, 'replicates'),
                               ({'kind': 'manual', 'times': ','.join(map(str, range(21)))}, 'times')):
            with self.assertRaises(PlanningInputError) as caught:
                _candidate_requests(dict(values, **{prefix + key: value for key, value in changes.items()}),
                                    settings, generation_only=True)
            self.assertEqual(caught.exception.field_id, prefix + suffix)

    def test_boundary_allocations_generate_and_simulate_with_600_new_measurements(self):
        source = course(time=np.linspace(0., 29., 9), rate=.05)
        named = generated_form(combined_candidate_0_in_vivo_number_of_times='30',
                               combined_candidate_0_in_vivo_replicates='20',
                               combined_in_vivo_last_time='29', combined_in_vivo_time_step='1')
        systematic = {key: value for key, value in named.items() if not key.startswith('combined_candidate_')}
        systematic.update(combined_sweep_enabled='on', combined_sweep_number_of_times='30', combined_sweep_replicates='20')
        for values in (named, systematic):
            with self.subTest(systematic=values is systematic):
                preview = execute(run_combined_generation, values, in_vivo_source=source)
                comparison = execute(run_combined_comparison, values, in_vivo_source=source)
                name, = preview.designs
                np.testing.assert_array_equal(preview.designs[name].in_vivo_times, np.arange(30.))
                np.testing.assert_array_equal(comparison.designs[name].in_vivo_times, preview.designs[name].in_vivo_times)
                trial = comparison.comparison.results[name]
                self.assertEqual(trial.sampling_counts['in_vivo'].additional_distinct_times, 30)
                self.assertEqual(trial.sampling_counts['in_vivo'].new_measurements, 600)
                for observations in trial.observations['in_vivo']:
                    np.testing.assert_allclose(observations.observation_uncertainty.sigma, .03 / np.sqrt(20))

    def test_historical_replicate_counts_above_20_remain_valid_at_the_new_allocation_boundary(self):
        source = course(time=np.linspace(0., 31., 9), rate=.05)
        old = course(time=(0., 1.))
        retained = TimeCourse(old.time, old.value, observation_uncertainty=ResolvedObservationUncertainty(
            old.observation_uncertainty.sigma, response_kind='mean', replicate_counts=np.full(2, 99)))
        values = generated_form(combined_in_vivo_mode='additions',
            combined_in_vivo_first_time_mode='latest_completed', combined_in_vivo_last_time='31',
            combined_candidate_0_in_vivo_number_of_times='30', combined_candidate_0_in_vivo_replicates='20')
        result = execute(run_combined_comparison, values, in_vivo_source=source, existing_in_vivo=retained)
        np.testing.assert_array_equal(result.designs[CANDIDATE].in_vivo_times, np.arange(2., 32.))
        self.assertEqual(result.comparison.results[CANDIDATE].sampling_counts['in_vivo'].new_measurements, 600)
        for batches in result.comparison.results[CANDIDATE].observation_batches['in_vivo']:
            np.testing.assert_array_equal(batches['existing'].observation_uncertainty.replicate_counts, [99, 99])
            np.testing.assert_array_equal(batches['existing'].observation_uncertainty.sigma, retained.observation_uncertainty.sigma)

    @unittest.skipIf(Environment is None, 'Markup checks require Jinja2.')
    def test_named_input_bounds_and_shared_help_show_inclusive_limits(self):
        from test_design_navigation_markup import ShellElements

        environment = Environment(loader=FileSystemLoader(Path(__file__).parents[1] / 'templates'),
                                  autoescape=True, undefined=StrictUndefined)
        environment.globals['url_for'] = lambda endpoint, **values: '/' + endpoint
        html = environment.get_template('design/_combined_inputs.html').module.combined_candidates(100)
        page = ShellElements()
        page.feed(html)
        times = [attrs for tag, attrs, _ in page.elements if tag == 'input'
                 and attrs.get('id', '').startswith('combined_candidate_') and attrs['id'].endswith('_number_of_times')]
        self.assertEqual(len(times), 12)
        self.assertTrue(all((attrs['min'], attrs['max']) == ('1', '30') for attrs in times))
        self.assertIn('N = 1–30 new distinct times and n = 1–20', html)
        self.assertIn('six distinct whole choices from 1 to 20, inclusive', html)


if __name__ == '__main__':
    unittest.main()
