"""Combined endpoints reuse retained fits, each baseline, and paired draws."""
from copy import deepcopy
import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from study_design_core import ReferenceTrajectoryEnsemble
from utilities.design_combined_endpoints import build_combined_endpoint_inspection
from test_design_combined import CANDIDATE, course, form, run


T50 = dict(kind='relative_decrease', value=50., direction='decreasing', label='T50')


def recovery(times, fitted, truth=None, *, success=None, functions=None):
    times, fitted = np.asarray(times, dtype=float), np.asarray(fitted, dtype=float)
    count = len(fitted)
    success = np.ones(count, dtype=bool) if success is None else np.asarray(success)
    fits = []
    for index, curve in enumerate(fitted):
        function = ((lambda new, curve=curve: np.interp(new, times, curve))
                    if functions is None else functions[index])
        fits.append(SimpleNamespace(predict=Mock(side_effect=function), success=bool(success[index])))
    return SimpleNamespace(evaluation_times=times, fitted_curves=fitted,
        true_curves=None if truth is None else np.asarray(truth, dtype=float),
        n_trials=count, fit_available=success, fits=tuple(fits))


def result_for(sides, *, baselines=None, indices=None, weights=None):
    """Use real reference interpolation and retained recovery-like records."""
    references, plans = {}, {}
    for side, item in sides.items():
        truth = item.true_curves
        references[side] = (None if truth is None else ReferenceTrajectoryEnsemble(
            item.evaluation_times, truth, [True] * len(truth),
            draw_weights=None if weights is None else weights.get(side), interpolation='linear'))
        plans[side] = SimpleNamespace(trajectory_draw_indices=np.arange(item.n_trials)
            if indices is None else np.asarray(indices[side]))
    return SimpleNamespace(
        settings=dict(recovery_models={side: 'linear' for side in sides},
                      recovery_baselines=baselines or {}, recovery_endpoints=[T50],
                      candidate_manifest=dict(variants={'Candidate': dict(variant_id='requested-3')})),
        designs={'Candidate': object()}, references=references,
        comparison=SimpleNamespace(results={'Candidate': SimpleNamespace(recovery=sides)},
                                   simulation_plans=plans))


def endpoint(data, side='in_vivo'):
    return data[side]['candidates'][0]['endpoints'][0]


class CombinedEndpointSemantics(unittest.TestCase):
    def test_one_selection_uses_separate_baselines_horizons_and_response_scales(self):
        vitro = recovery([0., 10.], [[80., 0.]], [[100., 0.]])
        vivo = recovery([0., 20.], [[100., 0.]], [[200., 0.]])
        result = result_for({'in_vitro': vitro, 'in_vivo': vivo},
                            baselines={'in_vitro': 0., 'in_vivo': 4.})
        data = build_combined_endpoint_inspection(result)
        self.assertEqual(data['in_vitro']['horizon'], 10.)
        self.assertEqual(data['in_vivo']['horizon'], 20.)
        self.assertEqual(data['in_vivo']['baseline_time'], 4.)
        for side, expected in (('in_vitro', 5.), ('in_vivo', 12.)):
            item = endpoint(data, side)
            self.assertEqual(item['definition'], T50)
            self.assertEqual(item['recovered']['quantiles'][1]['value'], expected)
            self.assertEqual(item['truth']['quantiles'][1]['value'], expected)
            self.assertEqual(item['paired']['median_absolute_error'], 0.)
            self.assertEqual(data[side]['candidates'][0]['id'], 'requested-3')
        json.dumps(data, allow_nan=False)

    def test_exact_missing_baseline_uses_retained_fit_predict_and_does_not_change_grid(self):
        times = np.array([0., 2., 4.])
        curve = 100. * np.exp(-.5 * times)
        fitted = recovery(times, [curve], [curve],
                          functions=[lambda new: 100. * np.exp(-.5 * new)])
        result = result_for({'in_vivo': fitted}, baselines={'in_vivo': 1.})
        original = deepcopy(fitted.fitted_curves)
        item = endpoint(build_combined_endpoint_inspection(result))
        target = .5 * 100. * np.exp(-.5)
        expected = 2. + 2. * (target - curve[1]) / (curve[2] - curve[1])
        self.assertAlmostEqual(item['recovered']['quantiles'][1]['value'], expected)
        self.assertNotEqual(item['truth']['quantiles'][1]['value'], expected)
        np.testing.assert_array_equal(fitted.fits[0].predict.call_args.args[0], [1.])
        np.testing.assert_array_equal(fitted.fitted_curves, original)
        np.testing.assert_array_equal(fitted.evaluation_times, times)

    def test_exact_baseline_truth_uses_study_draw_indices_and_reference_keeps_weights(self):
        # The retained truth rows follow sampled draws [1,0], not source order.
        source = np.array([[100., 10.], [100., 40.]])
        retained = source[[1, 0]]
        fitted = recovery([0., 10.], retained, retained)
        result = result_for({'in_vivo': fitted}, baselines={'in_vivo': 5.},
                            indices={'in_vivo': [1, 0]})
        result.references['in_vivo'] = ReferenceTrajectoryEnsemble(
            [0., 10.], source, [True, True], draw_weights=[.8, .2], interpolation='linear')
        data = build_combined_endpoint_inspection(result)
        item = endpoint(data)
        self.assertEqual(item['paired']['n_finite'], 1)
        self.assertEqual(item['paired']['neither'], 1)
        self.assertEqual(item['paired']['median_absolute_error'], 0.)
        reference = data['in_vivo']['reference'][0]['summary']
        self.assertEqual(reference['reached_weight'], .8)
        self.assertAlmostEqual(reference['quantiles'][1]['value'], 5. + 5. * 27.5 / 45.)
        self.assertEqual(reference['quantiles'][2]['status'], 'beyond_horizon')
        # Studies already sample reference weights; their outcomes are equal-weight.
        self.assertEqual(item['truth']['n_reached'], 1)
        self.assertEqual(item['truth']['n_beyond'], 1)
        json.dumps(data, allow_nan=False)

    def test_nonreach_invalid_and_failed_fits_keep_full_denominators(self):
        fitted = recovery([0., 10.],
            [[100., 80.], [100., 0.], [0., 0.], [100., 80.], [100., 0.]],
            [[100., 0.], [100., 80.], [100., 0.], [100., 80.], [100., 0.]],
            success=[True, True, True, True, False])
        item = endpoint(build_combined_endpoint_inspection(result_for({'in_vivo': fitted})))
        recovered, paired = item['recovered'], item['paired']
        self.assertEqual(item['n_simulations'], 5)
        self.assertEqual((recovered['n_valid'], recovered['n_invalid'], recovered['n_failed']),
                         (3, 1, 1))
        self.assertEqual((recovered['n_reached'], recovered['n_beyond']), (1, 2))
        self.assertEqual(recovered['quantiles'][1]['status'], 'beyond_horizon')
        self.assertEqual((paired['true_only'], paired['recovered_only'], paired['neither']), (1, 1, 1))
        self.assertEqual(paired['n_finite'], 0)
        self.assertIsNone(paired['median_absolute_error'])
        json.dumps(item, allow_nan=False)

    def test_rising_curves_remain_valid_beyond_horizon(self):
        fitted = recovery([0., 10.], [[1., 5.], [2., 6.]], [[1., 5.], [2., 6.]])
        item = endpoint(build_combined_endpoint_inspection(result_for({'in_vivo': fitted})))
        self.assertEqual(item['recovered']['n_invalid'], 0)
        self.assertEqual(item['recovered']['n_beyond'], 2)
        self.assertEqual(item['recovered']['quantiles'][1]['status'], 'beyond_horizon')
        self.assertEqual(item['paired']['neither'], 2)
        self.assertIsNone(item['paired']['median_absolute_error'])

    def test_no_reference_reports_recovered_times_without_inventing_timing_errors(self):
        fitted = recovery([0., 10.], [[100., 0.], [80., 0.]])
        data = build_combined_endpoint_inspection(result_for({'in_vivo': fitted}))
        self.assertFalse(data['in_vivo']['has_reference'])
        self.assertEqual(data['in_vivo']['reference'], [])
        item = endpoint(data)
        self.assertFalse(item['truth_available'])
        self.assertEqual(item['recovered']['n_reached'], 2)
        self.assertEqual(item['recovered']['quantiles'][1]['value'], 5.)
        self.assertEqual(item['paired']['n_finite'], 0)
        self.assertIsNone(item['paired']['median_absolute_error'])

    def test_out_of_support_baseline_is_unavailable_without_extrapolation(self):
        fitted = recovery([2., 10.], [[100., 0.]], [[100., 0.]])
        data = build_combined_endpoint_inspection(result_for({'in_vivo': fitted}))
        item = endpoint(data)
        self.assertEqual(item['recovered']['n_invalid'], 1)
        self.assertEqual(item['truth']['n_invalid'], 1)
        self.assertIsNone(item['recovered']['quantiles'][1]['value'])
        fitted.fits[0].predict.assert_not_called()
        self.assertEqual(data['in_vivo']['reference'][0]['summary']['invalid_weight'], 1.)

        # A historical-only fit uses retained-data support as its horizon and
        # does not extrapolate backwards to an unobserved default baseline.
        result = result_for({'in_vivo': recovery([2., 10.], [[100., 0.]])})
        data = build_combined_endpoint_inspection(result)
        self.assertFalse(data['in_vivo']['has_reference'])
        self.assertEqual(endpoint(data)['recovered']['n_invalid'], 1)

    def test_reference_evaluation_failure_does_not_claim_invalid_draw_weight(self):
        fitted = recovery([0., 10.], [[100., 0.]], [[100., 0.]])
        result = result_for({'in_vivo': fitted}, baselines={'in_vivo': 1.})
        with patch.object(result.references['in_vivo'], 'evaluate',
                          side_effect=RuntimeError('Evaluation unavailable.')):
            data = build_combined_endpoint_inspection(result)
        summary = data['in_vivo']['reference'][0]['summary']
        self.assertIsNone(summary['invalid_weight'])
        self.assertIsNone(summary['reached_weight'])
        self.assertTrue(all(item['status'] == 'unavailable' for item in summary['quantiles']))
        self.assertEqual(endpoint(data)['recovered']['n_reached'], 1)
        self.assertEqual(endpoint(data)['truth']['n_invalid'], 1)
        self.assertEqual(endpoint(data)['paired']['n_finite'], 0)
        json.dumps(data, allow_nan=False)

    def test_empty_selection_or_unassessed_result_has_no_endpoint_work(self):
        result = result_for({'in_vivo': recovery([0., 10.], [[100., 0.]])})
        result.settings['recovery_endpoints'] = []
        self.assertEqual(build_combined_endpoint_inspection(result), {})
        result.settings['recovery_endpoints'] = [T50]
        result.comparison = None
        self.assertEqual(build_combined_endpoint_inspection(result), {})


class CombinedRetainedEndpointIntegration(unittest.TestCase):
    def test_real_recovery_report_never_refits_or_resimulates_and_preserves_retained_arrays(self):
        result = run(form(), in_vivo_source=course())
        result.settings['recovery_endpoints'] = [T50]
        retained = result.comparison.results[CANDIDATE].recovery['in_vivo']
        original = [array.copy() for array in (retained.evaluation_times,
            retained.true_curves, retained.fitted_curves, result.references['in_vivo'].value_draws)]
        with patch('study_design_core.curve_recovery.fit_model_once',
                   side_effect=AssertionError('Endpoint reporting must not fit.')), \
             patch('study_design_core.combined_simulation.generate_observation_replicates',
                   side_effect=AssertionError('Endpoint reporting must not simulate.')):
            data = build_combined_endpoint_inspection(result)
        self.assertEqual(data['in_vivo']['candidates'][0]['name'], CANDIDATE)
        self.assertEqual(data['in_vivo']['candidates'][0]['endpoints'][0]['n_simulations'], 2)
        for before, after in zip(original, (retained.evaluation_times,
            retained.true_curves, retained.fitted_curves, result.references['in_vivo'].value_draws)):
            np.testing.assert_array_equal(before, after)
        json.dumps(data, allow_nan=False)


if __name__ == '__main__':
    unittest.main()
