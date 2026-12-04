"""Study references retain mixed calibration identities and selected draws."""

from dataclasses import replace
import unittest

import numpy as np

from ivivc_core import (
    AnalysisError, IVIVCAnalysis, IVIVCModelFit, ProfileFit, TimeCourse,
    generate_trajectory_ensembles, get_model_spec, prepare_data,
)
from study_design_core import reference_from_ivivc, reference_from_trajectory_ensemble


METHODS = ('value_ratio', 'tau_ratio', 'observed_response_inverse')
VITRO = ('exponential_normalized', {'b': -.2})
VIVO = ('stretched_exponential_normalized', {'b': -.08, 'c': 1.3})


def profile(name, parameters, time, covariance_scale):
    spec = get_model_spec(name)
    vector = np.array([parameters[key] for key in spec.parameter_names])
    values = spec.model_function(time, *vector)
    return ProfileFit(
        model_name=name, time=time, response=values,
        parameter_names=spec.parameter_names, parameters=parameters,
        covariance=covariance_scale * np.eye(len(vector)), initial_parameters=vector,
        fitted_values=values, residuals=np.zeros_like(values),
        residual_dof=len(time) - len(vector), fit_metrics={}, cv_scores={}, cv_means={},
    )


def analysis(vitro=VITRO, vivo=VIVO, covariance_scale=0.):
    time = np.linspace(0., 10., 21)
    iv = profile(*vitro, time, covariance_scale)
    ivv = profile(*vivo, 2. * time, covariance_scale)
    fit = IVIVCModelFit('approach2', in_vitro_fit=iv, in_vivo_fit=ivv)
    prepared = prepare_data(time, iv.response, 2. * time, ivv.response,
                            selected_interpolation=['none'])
    return IVIVCAnalysis(prepared, {fit.key: fit}), fit.key


class ModelPairReferenceTests(unittest.TestCase):
    def setUp(self):
        time = np.linspace(0., 10., 21)
        self.prediction = TimeCourse(time, np.exp(-.2 * time))

    def reference(self, source, key, method):
        return reference_from_ivivc(source, self.prediction, selection=key, method=method,
                                    n_samples=6, random_state=19, grid_size=31)

    def test_mixed_reference_preserves_component_identity_and_numerical_conversion(self):
        source, key = analysis()
        pair = {'in_vitro_model': VITRO[0], 'in_vivo_model': VIVO[0]}
        for method in METHODS:
            with self.subTest(method=method):
                ensemble = generate_trajectory_ensembles(
                    source, self.prediction, methods={'approach2': method},
                    n_samples=6, random_state=19,
                )[key + ':' + method]
                expected = reference_from_trajectory_ensemble(ensemble, grid_size=31)
                reference = self.reference(source, key, method)
                np.testing.assert_array_equal(reference.time_grid, expected.time_grid)
                np.testing.assert_array_equal(reference.value_draws, expected.value_draws)
                np.testing.assert_array_equal(reference.central_curve, expected.central_curve)
                self.assertEqual(reference.n_valid_draws, 6)
                self.assertIsNone(reference.metadata['ivivc_calibration_model'])
                self.assertIsNone(reference.metadata['source_model_name'])
                self.assertEqual(reference.metadata['ivivc_calibration_model_pair'], pair)
                self.assertEqual(reference.metadata['model_pair'], pair)
                self.assertEqual(reference.metadata['ivivc_prediction_auxiliary']['model_pair'], pair)
                self.assertEqual(reference.metadata['ivivc_selection'], key)
                self.assertEqual(reference.metadata['ivivc_prediction_key'], key + ':' + method)
                self.assertFalse(reference.metadata['future_observation_variability_included'])

    def test_identical_reference_retains_the_legacy_metadata_shape(self):
        source, key = analysis(vivo=('exponential_normalized', {'b': -.1}))
        for method in METHODS:
            with self.subTest(method=method):
                reference = self.reference(source, key, method)
                self.assertEqual(reference.metadata['ivivc_calibration_model'], VITRO[0])
                self.assertEqual(reference.metadata['source_model_name'], VITRO[0])
                self.assertNotIn('ivivc_calibration_model_pair', reference.metadata)
                self.assertNotIn('model_pair', reference.metadata)
                self.assertNotIn('model_pair', reference.metadata['ivivc_prediction_auxiliary'])

    def test_unrelated_pairs_and_failures_do_not_change_selected_mixed_draws(self):
        source, key = analysis(covariance_scale=1e-6)
        other, other_key = analysis(vivo=('exponential_normalized', {'b': -.1}))
        error = AnalysisError.from_exception(ValueError('Unrelated failed fit'))
        expanded = replace(source, model_results={other_key: other[other_key], **source.model_results},
                           errors={'approach1:failed': error})
        for method in METHODS:
            with self.subTest(method=method):
                original = self.reference(source, key, method)
                actual = self.reference(expanded, key, method)
                np.testing.assert_array_equal(actual.time_grid, original.time_grid)
                np.testing.assert_array_equal(actual.value_draws, original.value_draws)
                np.testing.assert_array_equal(actual.valid_draws, original.valid_draws)
                self.assertEqual(actual.metadata['ivivc_calibration_model_pair'],
                                 original.metadata['ivivc_calibration_model_pair'])
        self.assertEqual(expanded.errors, {'approach1:failed': error})
        self.assertEqual(tuple(expanded.model_results), (other_key, key))

    def test_unavailable_mixed_tau_keeps_other_reference_methods_usable(self):
        source, key = analysis(vitro=('mass_loss_one_phase_normalized', {'t50': 5., 's': 1.}))
        with self.assertRaisesRegex(ValueError, 'in vitro'):
            self.reference(source, key, 'tau_ratio')
        for method in ('value_ratio', 'observed_response_inverse'):
            with self.subTest(method=method):
                reference = self.reference(source, key, method)
                self.assertEqual(reference.n_valid_draws, 6)
                self.assertEqual(reference.metadata['ivivc_calibration_model_pair']['in_vitro_model'],
                                 'mass_loss_one_phase_normalized')


if __name__ == '__main__':
    unittest.main()
