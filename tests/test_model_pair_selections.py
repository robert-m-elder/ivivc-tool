from dataclasses import FrozenInstanceError
import unittest
from unittest.mock import patch

import numpy as np

import ivivc_core.api as core_api
from ivivc_core import (
    Approach2ModelPair, IVIVCAnalysis, IVIVCModelFit, PreparedIVIVCData,
    ProfileFit, TimeCourse, fit_ivivc, generate_trajectory_ensembles,
    get_model_spec, parse_selection, predict_in_vivo,
)


LEGACY = 'approach2:exponential'
EXPLICIT_SAME = 'approach2:exponential|exponential'
MIXED = 'approach2:exponential|stretched_exponential'


def _profile(model_name='exponential'):
    spec = get_model_spec(model_name)
    parameters = {'a': 1.0, 'b': -0.2}
    if model_name == 'stretched_exponential':
        parameters['c'] = 1.2
    time = np.arange(4.0)
    response = spec.model_function(time, **parameters)
    return ProfileFit(
        model_name=model_name, time=time, response=response,
        parameter_names=spec.parameter_names, parameters=parameters,
        covariance=np.zeros((len(parameters), len(parameters))),
        initial_parameters=np.array(list(parameters.values())),
        fitted_values=response, residuals=np.zeros(len(time)),
        residual_dof=len(time) - len(parameters), fit_metrics={},
        cv_scores={}, cv_means={},
    )


def _prepared():
    fit = _profile()
    return PreparedIVIVCData(
        TimeCourse(fit.time, fit.response), TimeCourse(fit.time, fit.response),
    )


class ModelPairSelectionsTests(unittest.TestCase):
    def test_selection_parser_preserves_legacy_forms_and_resolves_pairs(self):
        cases = [
            ('approach1:linear', 'approach1', 'linear'),
            ('approach3', 'approach3', None),
            (LEGACY, 'approach2', Approach2ModelPair('exponential', 'exponential')),
            (EXPLICIT_SAME, 'approach2', Approach2ModelPair('exponential', 'exponential')),
            (MIXED, 'approach2', Approach2ModelPair('exponential', 'stretched_exponential')),
            ('approach2:exponential_normalized', 'approach2',
             Approach2ModelPair('exponential_normalized', 'exponential_normalized')),
            ('approach2:exponential|exponential_normalized', 'approach2',
             Approach2ModelPair('exponential', 'exponential_normalized')),
        ]
        for selection, approach, model in cases:
            with self.subTest(selection=selection):
                self.assertEqual(parse_selection(selection), (approach, model))

    def test_pair_identity_is_ordered_variant_specific_and_immutable(self):
        same = Approach2ModelPair('exponential', 'exponential')
        mixed = Approach2ModelPair('exponential', 'stretched_exponential')
        reverse = Approach2ModelPair('stretched_exponential', 'exponential')
        variant = Approach2ModelPair('exponential', 'exponential_normalized')
        self.assertEqual(same.key, LEGACY)
        self.assertTrue(same.is_same_model)
        self.assertEqual(mixed.key, MIXED)
        self.assertFalse(mixed.is_same_model)
        self.assertEqual(reverse.key, 'approach2:stretched_exponential|exponential')
        self.assertEqual(variant.key, 'approach2:exponential|exponential_normalized')
        self.assertEqual(len({same, mixed, reverse, variant, parse_selection(EXPLICIT_SAME)[1]}), 4)
        with self.assertRaises(FrozenInstanceError):
            mixed.in_vivo_model = 'exponential'

    def test_pair_identifiers_must_be_unambiguous_strings(self):
        for identifier in ('', ' exponential', 'exponential ', 'exponential:extra',
                           'exponential|extra', None, 2):
            with self.subTest(identifier=identifier, environment='in_vitro'):
                with self.assertRaises((TypeError, ValueError)):
                    Approach2ModelPair(identifier, 'exponential')
            with self.subTest(identifier=identifier, environment='in_vivo'):
                with self.assertRaises((TypeError, ValueError)):
                    Approach2ModelPair('exponential', identifier)

    def test_malformed_or_inapplicable_selection_forms_are_rejected(self):
        cases = (
            '', 'approach2', 'approach2:', 'approach2:|exponential',
            'approach2:exponential|', 'approach2:exponential|exponential|exponential',
            'approach2:exponential:extra', 'approach3:exponential',
            'approach1:exponential|exponential', 'unknown:exponential', None,
        )
        for selection in cases:
            with self.subTest(selection=selection):
                with self.assertRaises((TypeError, ValueError, KeyError)):
                    parse_selection(selection)

    def test_registry_eligibility_is_checked_for_each_environment_at_selection_boundary(self):
        for models in (('unknown_model', 'exponential'), ('exponential', 'unknown_model'),
                       ('power', 'exponential'), ('exponential', 'power')):
            with self.subTest(models=models):
                pair = Approach2ModelPair(*models)
                with self.assertRaises((ValueError, KeyError)):
                    parse_selection(pair.key)

    def test_same_model_results_infer_or_preserve_legacy_identity(self):
        for common_name in (None, 'exponential'):
            with self.subTest(common_name=common_name):
                vitro, vivo = _profile(), _profile()
                result = IVIVCModelFit('approach2', common_name, None, vitro, vivo)
                self.assertEqual(result.model_name, 'exponential')
                self.assertEqual(result.key, LEGACY)
                self.assertEqual(result.model_pair, Approach2ModelPair('exponential', 'exponential'))
                self.assertIs(result.profile_fits['in_vitro'], vitro)
                self.assertIs(result.profile_fits['in_vivo'], vivo)

    def test_mixed_result_identity_comes_from_the_component_models(self):
        vitro, vivo = _profile(), _profile('stretched_exponential')
        result = IVIVCModelFit('approach2', in_vitro_fit=vitro, in_vivo_fit=vivo)
        self.assertEqual(result.key, MIXED)
        self.assertIsNone(result.model_name)
        self.assertEqual(result.model_pair, Approach2ModelPair(vitro.model_name, vivo.model_name))
        reverse = IVIVCModelFit('approach2', in_vitro_fit=vivo, in_vivo_fit=vitro)
        self.assertNotEqual(reverse.key, result.key)

    def test_mixed_result_rejects_a_singular_model_name(self):
        for common_name in ('exponential', 'stretched_exponential'):
            with self.subTest(common_name=common_name):
                with self.assertRaises(ValueError):
                    IVIVCModelFit('approach2', common_name, in_vitro_fit=_profile(),
                                  in_vivo_fit=_profile('stretched_exponential'))

    def test_result_rejects_a_common_name_that_conflicts_with_identical_component_models(self):
        with self.assertRaises(ValueError):
            IVIVCModelFit('approach2', 'stretched_exponential',
                          in_vitro_fit=_profile(), in_vivo_fit=_profile())

    def test_result_identity_does_not_impose_selection_registry_restrictions(self):
        linear = _profile('linear')
        result = IVIVCModelFit('approach2', 'linear', in_vitro_fit=linear, in_vivo_fit=linear)
        self.assertEqual(result.key, 'approach2:linear')
        self.assertEqual(result.model_pair, Approach2ModelPair('linear', 'linear'))
        with self.assertRaises(ValueError):
            parse_selection(result.key)
        self.assertEqual(IVIVCModelFit('approach1', 'linear', time_mapping_fit=linear).key,
                         'approach1:linear')
        self.assertEqual(IVIVCModelFit('approach3').key, 'approach3')

    def test_fitting_deduplicates_equivalent_selections_before_calculating(self):
        for selections in ((LEGACY, EXPLICIT_SAME), (EXPLICIT_SAME, LEGACY)):
            with self.subTest(selections=selections):
                def fake_fit(*args, model_name, **kwargs):
                    return _profile(model_name)

                with patch.object(core_api, 'fit_profile', side_effect=fake_fit) as fit:
                    analysis = fit_ivivc(_prepared(), selections=selections, selected_metrics=[])
                self.assertEqual(analysis.successful_keys, (LEGACY,))
                self.assertEqual(analysis.errors, {})
                self.assertEqual(fit.call_count, 2)
                self.assertEqual([call.kwargs['model_name'] for call in fit.call_args_list],
                                 ['exponential', 'exponential'])

    def test_mixed_fitting_uses_the_selected_component_models(self):
        def fake_fit(*args, model_name, **kwargs):
            return _profile(model_name)

        with patch.object(core_api, 'fit_profile', side_effect=fake_fit) as fit:
            analysis = fit_ivivc(_prepared(), selections=[MIXED, 'approach3'], selected_metrics=[])
        self.assertEqual(analysis.successful_keys, (MIXED, 'approach3'))
        self.assertEqual(analysis.errors, {})
        self.assertEqual([call.kwargs['model_name'] for call in fit.call_args_list],
                         ['exponential', 'stretched_exponential'])
        self.assertIsNone(analysis[MIXED].model_name)
        self.assertEqual(analysis[MIXED].model_pair,
                         Approach2ModelPair('exponential', 'stretched_exponential'))

    def test_mixed_result_predictions_and_ensembles_keep_the_pair_identity(self):
        model = IVIVCModelFit('approach2', in_vitro_fit=_profile(),
                              in_vivo_fit=_profile('stretched_exponential'))
        analysis = IVIVCAnalysis(_prepared(), {model.key: model})
        prediction = TimeCourse([0.0, 1.0], [1.0, 0.8])
        cases = (
            (predict_in_vivo, ('value_ratio', 'observed_response_inverse')),
            (generate_trajectory_ensembles,
             ('value_ratio', 'tau_ratio', 'observed_response_inverse')),
        )
        for operation, methods in cases:
            with self.subTest(operation=operation.__name__):
                batch = operation(
                    analysis, prediction, n_samples=2, fail_fast=True,
                    methods={'approach2': methods},
                )
                self.assertFalse(batch.errors)
                self.assertEqual(set(batch.results), {f'{MIXED}:{method}' for method in methods})
                for result in batch.results.values():
                    central = result.central if operation is generate_trajectory_ensembles else result
                    self.assertIsNone(central.model_name)
                    self.assertEqual(central.auxiliary['model_pair'], {
                        'in_vitro_model': 'exponential',
                        'in_vivo_model': 'stretched_exponential',
                    })


if __name__ == '__main__':
    unittest.main()
