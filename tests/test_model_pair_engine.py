"""The legacy facade shares pair fitting while retaining same-model outputs."""

from importlib.util import find_spec
import unittest
from unittest.mock import patch

import numpy as np

from ivivc_core import Approach2ModelPair, ObservationUncertainty, TimeCourse, prepare_data


ENGINE_AVAILABLE = all(find_spec(name) is not None for name in ('plotly', 'uncertainties'))
if ENGINE_AVAILABLE:
    import engine
else:
    engine = None

LEGACY = 'approach2:exponential_normalized'
EXPLICIT_SAME = 'approach2:exponential_normalized|exponential_normalized'
MIXED = 'approach2:exponential_normalized|stretched_exponential'
CONFIG = dict(
    cv_scheme='none', grid_search_num_points=3, grid_search_num_cores=1,
    grid_search_param_min=-2.0, grid_search_param_max=2.0,
    grid_search_random_state=12345, include_raw_residual_plots=False,
    include_residual_qq_plots=False, include_cv_fit_variability_plot=False,
)


def prepared_data(weighted=False):
    time = np.arange(6.0)
    response = np.exp(-0.2 * time) + [0., .002, -.001, .001, -.002, .001]
    uncertainty = ObservationUncertainty(.04, response_kind='mean', replicate_counts=4)
    return prepare_data(
        time, response, 2.0 * time, response, selected_interpolation=['none'],
        in_vitro_uncertainty=uncertainty if weighted else None,
    )


@unittest.skipUnless(ENGINE_AVAILABLE, 'requires declared Plotly and uncertainties dependencies')
class ModelPairEngineTests(unittest.TestCase):
    def test_shared_fitter_receives_facade_settings_and_each_environment_precision(self):
        prepared = prepared_data(weighted=True)
        plot_result = {'plot': '<fit>', 'table_html': ''}
        with (
            patch.object(engine, 'fit_profile', wraps=engine.fit_profile) as fit,
            patch.object(engine, 'make_pair_fitter', wraps=engine.make_pair_fitter) as make,
            patch.object(engine, 'create_plotly_a2', return_value=plot_result),
        ):
            result = engine.process_data(
                prepared, [LEGACY], ['approach2'], ['rmse'], analysis_config=CONFIG,
            )[LEGACY]

        self.assertNotIn('error', result)
        self.assertIs(result['plot'], plot_result)
        self.assertEqual(make.call_count, 1)
        vitro, vivo = make.call_args.args
        np.testing.assert_array_equal(vitro.time, prepared.in_vitro.time)
        np.testing.assert_array_equal(vivo.time, prepared.in_vivo.time)
        self.assertIs(vitro.observation_uncertainty, prepared.in_vitro.observation_uncertainty)
        self.assertIsNone(vivo.observation_uncertainty)
        self.assertIs(make.call_args.kwargs['profile_fitter'], fit)
        for key, value in CONFIG.items():
            self.assertEqual(make.call_args.kwargs['analysis_config'][key], value)
        self.assertEqual(make.call_args.kwargs['config_defaults']['grid_search_num_points'],
                         engine.num_points_for_grid_search)
        self.assertEqual(fit.call_count, 2)
        self.assertIs(fit.call_args_list[0].kwargs['observation_uncertainty'],
                      prepared.in_vitro.observation_uncertainty)
        self.assertNotIn('observation_uncertainty', fit.call_args_list[1].kwargs)
        for call in fit.call_args_list:
            self.assertEqual(call.kwargs['model_name'], 'exponential_normalized')
            self.assertEqual(call.kwargs['approach_id'], 'approach2')
            self.assertTrue(call.kwargs['calculate_tau'])

    def test_equivalent_same_model_selections_produce_one_legacy_result(self):
        for selections in ((LEGACY, EXPLICIT_SAME), (EXPLICIT_SAME, LEGACY)):
            with (
                self.subTest(selections=selections),
                patch.object(engine, 'fit_profile', wraps=engine.fit_profile) as fit,
                patch.object(engine, 'make_pair_fitter', wraps=engine.make_pair_fitter) as make,
                patch.object(engine, 'create_plotly_a2', return_value={'plot': '<fit>'}) as plot,
            ):
                results = engine.process_data(
                    prepared_data(), selections, ['approach2'], ['rmse'], analysis_config=CONFIG,
                )
                self.assertEqual(tuple(results), (LEGACY,))
                self.assertNotIn('error', results[LEGACY])
                self.assertEqual(make.call_count, 1)
                self.assertEqual(fit.call_count, 2)
                self.assertEqual(plot.call_count, 1)

    def test_mixed_presentation_uses_each_model_and_reuses_shared_component_fit(self):
        plot_result = {'plot': '<fit>'}
        with (
            patch.dict(engine.models['stretched_exponential'],
                       {'initial_guess': lambda t, y: np.array([y[0], -.1, 1.])}),
            patch.object(engine, 'fit_profile', wraps=engine.fit_profile) as fit,
            patch.object(engine, 'create_plotly_a2', return_value=plot_result) as plot,
        ):
            results = engine.process_data(
                prepared_data(weighted=True), [LEGACY, MIXED], ['approach2'],
                ['rmse'], analysis_config=CONFIG,
            )
        self.assertNotIn('error', results[LEGACY])
        self.assertNotIn('error', results[MIXED])
        self.assertEqual(fit.call_count, 3)
        self.assertEqual(plot.call_count, 2)
        info = plot.call_args.args[4]
        self.assertIs(info['model_function1'], engine.models['exponential_normalized']['model_function'])
        self.assertIs(info['model_function2'], engine.models['stretched_exponential']['model_function'])
        self.assertNotIn('model_function', info)
        self.assertEqual(info['model_name1'], engine.models['exponential_normalized']['display_name'])
        self.assertEqual(info['model_name2'], engine.models['stretched_exponential']['display_name'])
        self.assertEqual(set(info['params1']), {'b'})
        self.assertEqual(set(info['params2']), {'a', 'b', 'c'})
        self.assertIn('observation_uncertainty1', info)
        self.assertNotIn('observation_uncertainty2', info)
        self.assertEqual(results[LEGACY]['params'][0], results[MIXED]['params'][0])
        np.testing.assert_array_equal(results[LEGACY]['pcov'][0], results[MIXED]['pcov'][0])

    def test_prediction_adapter_passes_pair_to_all_methods_and_preserves_legacy_tables(self):
        prepared = prepared_data()
        prediction = TimeCourse([1., 2.], [.8, .6])
        fitted = {
            'params': [{'b': -.2}, {'b': -.1}],
            'pcov': [np.array([[1e-6]]), np.array([[1e-6]])],
            'residuals': [np.zeros(6), np.zeros(6)],
            'tau': None,
        }
        expected = engine.predict_value_ratio_with_uncertainty(
            prediction, model_name='exponential_normalized',
            in_vitro_parameters=fitted['params'][0], in_vivo_parameters=fitted['params'][1],
            in_vitro_covariance=fitted['pcov'][0], in_vivo_covariance=fitted['pcov'][1],
        )
        engine.annotate_prediction_domain(
            expected, in_vitro_time=prepared.in_vitro.time,
            in_vivo_time=prepared.in_vivo.time, in_vivo_response=prepared.in_vivo.value,
        )
        for selection in (LEGACY, EXPLICIT_SAME):
            with (
                self.subTest(selection=selection),
                patch.object(engine, 'predict_value_ratio_with_uncertainty',
                             wraps=engine.predict_value_ratio_with_uncertainty) as calculate,
                patch.object(engine, 'predict_tau_ratio', wraps=engine.predict_tau_ratio) as tau,
                patch.object(engine, 'predict_inverse_response', wraps=engine.predict_inverse_response) as inverse,
                patch.object(engine, 'create_prediction_plot_a2',
                             return_value={'plot': '<prediction>', 'table_html': ''}),
            ):
                results = engine.process_predictions(
                    prepared, prediction, {selection: fitted}, ['approach2'],
                )['approach2']
                self.assertEqual(tuple(results), ('exponential_normalized',))
                result = results['exponential_normalized']
                self.assertNotIn('error', result)
                for operation in (calculate, tau, inverse):
                    operation.assert_called_once()
                    self.assertEqual(operation.call_args.kwargs['model_pair'],
                                     Approach2ModelPair('exponential_normalized', 'exponential_normalized'))
                    self.assertNotIn('model_name', operation.call_args.kwargs)
                self.assertEqual(result['prediction_tables']['value_ratio'],
                                 engine._value_ratio_prediction_records(expected))

    def test_mixed_predictions_and_their_reverse_keep_distinct_keys_and_reference_functions(self):
        pair = Approach2ModelPair('exponential_normalized', 'stretched_exponential')
        reverse = Approach2ModelPair(pair.in_vivo_model, pair.in_vitro_model)
        prediction = TimeCourse([1., 2.], [.8, .6])
        params = {'exponential_normalized': {'b': -.2},
                  'stretched_exponential': {'a': 1., 'b': -.04, 'c': 2.}}
        fits = {
            current.key: {
                'params': [params[name] for name in (current.in_vitro_model, current.in_vivo_model)],
                'pcov': [np.eye(len(params[name]))*1e-7 for name in (current.in_vitro_model, current.in_vivo_model)],
                'residuals': [np.zeros(6), np.zeros(6)],
            } for current in (pair, reverse)
        }
        # An invalid selection remains a fitting error; it must not interrupt
        # prediction rendering for the successfully fitted pairs.
        fits['approach2:invalid:selection'] = {'error': 'Invalid selection'}
        with (
            patch.object(engine, 'predict_value_ratio_with_uncertainty',
                         wraps=engine.predict_value_ratio_with_uncertainty) as value,
            patch.object(engine, 'predict_tau_ratio', wraps=engine.predict_tau_ratio) as tau,
            patch.object(engine, 'predict_inverse_response', wraps=engine.predict_inverse_response) as inverse,
            patch.object(engine, 'create_prediction_plot_a2',
                         return_value={'plot': '<prediction>', 'table_html': ''}) as plot,
        ):
            results = engine.process_predictions(
                prepared_data(), prediction, fits, ['approach2'],
            )['approach2']
        self.assertEqual(set(results), {current.key.split(':', 1)[1] for current in (pair, reverse)})
        self.assertEqual(plot.call_count, 4)
        for operation in (value, tau, inverse):
            self.assertEqual([call.kwargs['model_pair'] for call in operation.call_args_list], [pair, reverse])
        for index, current in enumerate((pair, reverse)):
            result = results[current.key.split(':', 1)[1]]
            self.assertNotIn('error', result)
            self.assertIsNone(result['plot_tau'])
            self.assertIn('Time-constant rescaling is unavailable', result['plot_tau_skip_reason'])
            self.assertNotIn('error', fits[current.key])
            expected_times = ((-np.log(prediction.value)/.04)**.5 if index == 0
                              else -np.log(prediction.value)/.2)
            np.testing.assert_allclose(result['inverse_response_predictions']['predicted_in_vivo_time'],
                                       expected_times)
            for call in plot.call_args_list[index*2:(index+1)*2]:
                info = call.args[7]
                self.assertIs(info['model_function1'], engine.models[current.in_vitro_model]['model_function'])
                self.assertIs(info['model_function2'], engine.models[current.in_vivo_model]['model_function'])
                self.assertIn('In vitro:', info['model_name'])
                self.assertIn('In vivo:', info['model_name'])


if __name__ == '__main__':
    unittest.main()
