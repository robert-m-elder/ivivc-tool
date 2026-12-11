"""Central IVIVC overlays use supplied central curves, not sampled truths."""
import json
import pickle
import unittest
from unittest.mock import patch

import numpy as np

from study_design_core.types import ReferenceTrajectoryEnsemble
from utilities.design_ivivc_reference import central_generating_relation


def reference(times, central, *, draws=None, weights=None, support=None, interpolation='linear'):
    curves = [central] if draws is None else draws
    return ReferenceTrajectoryEnsemble(
        times, curves, [True] * len(curves), draw_weights=weights,
        central_curve=central, supported_time_range=support, interpolation=interpolation,
    )


class CentralGeneratingRelation(unittest.TestCase):
    def test_explicit_central_curves_are_distinct_from_sampled_truth_medians(self):
        references = {
            'in_vitro': reference([0, 1, 2], [10, 8, 6],
                                  draws=[[1] * 3, [2] * 3, [100] * 3], weights=[.1, .1, .8]),
            'in_vivo': reference([0, 1, 2], [5, 4, 3],
                                 draws=[[10] * 3, [20] * 3, [900] * 3], weights=[.1, .1, .8]),
        }
        before = pickle.dumps(references)
        with patch('ivivc_core.fitting.fit_profile', side_effect=AssertionError('No refitting')), \
                patch('study_design_core.reference.sample_profile_trajectory', side_effect=AssertionError('No sampling')), \
                patch('numpy.random.default_rng', side_effect=AssertionError('No random draws')):
            result = central_generating_relation(references, 'value_ratio', [2, 0, 1])
        self.assertTrue(result['available'])
        self.assertEqual(result['source'], 'central_generating_reference')
        self.assertEqual(result['x'], [2., 0., 1.])
        self.assertEqual(result['y'], [.5, .5, .5])
        sampled_ratios = references['in_vivo'].value_draws / references['in_vitro'].value_draws
        self.assertFalse(np.allclose(result['y'], np.median(sampled_ratios, axis=0)))
        self.assertEqual(pickle.dumps(references), before)
        json.dumps(result, allow_nan=False)

    def test_ratio_retains_support_gaps_zero_denominators_and_requested_coordinates(self):
        references = {
            'in_vitro': reference([0, 1, 2], [2, 0, 2], support=(.5, 2)),
            'in_vivo': reference([0, 1, 2], [4, 4, 4]),
        }
        result = central_generating_relation(
            references, 'value_ratio', [-1, 0, .5, 1, 2, np.nan, np.inf])
        self.assertTrue(result['available'])
        self.assertEqual(result['x'], [-1., 0., .5, 1., 2., None, None])
        self.assertEqual(result['y'], [None, None, 4., None, 2., None, None])
        self.assertIn('gaps', result['message'])
        json.dumps(result, allow_nan=False)

    def test_time_mapping_matches_equal_central_responses_within_both_supports(self):
        references = {
            'in_vitro': reference([0, 1, 2], [10, 8, 6]),
            'in_vivo': reference([0, 2, 4], [10, 8, 6], support=(1, 4)),
        }
        result = central_generating_relation(references, 'time_mapping', [0, 1, 2, 3])
        self.assertEqual(result['x'], [0., 1., 2., 3.])
        self.assertEqual(result['y'], [None, 2., 4., None])

    def test_inverse_uses_vivo_reference_only_and_preserves_its_interpolation(self):
        references = {'in_vivo': reference([0, 2, 4], [0, 1, 4], interpolation='pchip')}
        result = central_generating_relation(
            references, 'observed_response_inverse', [.3125, 1, 5])
        self.assertTrue(result['available'])
        np.testing.assert_allclose(result['y'][:2], [1., 2.])
        self.assertIsNone(result['y'][2])

    def test_ambiguous_plateaus_and_nonmonotone_references_supply_no_invented_inverse(self):
        plateau = {'in_vivo': reference([0, 1, 2, 3], [3, 2, 2, 1])}
        result = central_generating_relation(plateau, 'observed_response_inverse', [3, 2, 1])
        self.assertEqual(result['y'], [0., None, 3.])
        for values in ([3, 1, 2, 0], [2, 2, 2, 2]):
            with self.subTest(values=values):
                references = {'in_vivo': reference([0, 1, 2, 3], values)}
                result = central_generating_relation(references, 'observed_response_inverse', [3, 2, 1])
                self.assertFalse(result['available'])
                self.assertEqual(result['y'], [None, None, None])
                self.assertIn('unique', result['message'])

    def test_time_constant_ratio_does_not_approximate_an_infinite_integral_from_finite_curves(self):
        references = {side: reference([0, 1, 2], [1, .5, .25])
                      for side in ('in_vitro', 'in_vivo')}
        result = central_generating_relation(references, 'tau_ratio', [1])
        self.assertFalse(result['available'])
        self.assertEqual(result['y'], [None])
        self.assertIn('finite reference grid', result['message'])
        self.assertIn('zero-to-infinity', result['message'])

    def test_empty_missing_and_nonfinite_inputs_remain_explicitly_unavailable(self):
        for references, method, coordinates in (
                ({}, 'value_ratio', [1, 2]),
                ({'in_vivo': reference([0, 1], [1, 0])}, 'time_mapping', [1]),
                ({}, 'value_ratio', []),
                ({}, 'value_ratio', [np.nan, np.inf]),
                ({}, 'unknown', [1]),
                (None, 'observed_response_inverse', [1])):
            with self.subTest(method=method, coordinates=coordinates):
                result = central_generating_relation(references, method, coordinates)
                self.assertFalse(result['available'])
                self.assertEqual(result['y'], [None] * len(coordinates))
                self.assertTrue(result['message'])
                json.dumps(result, allow_nan=False)


if __name__ == '__main__':
    unittest.main()
