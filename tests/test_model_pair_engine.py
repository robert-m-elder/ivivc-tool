"""The legacy facade shares pair fitting while retaining same-model outputs."""

from importlib.util import find_spec
import unittest
from unittest.mock import patch

import numpy as np

from ivivc_core import ObservationUncertainty, prepare_data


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

    def test_mixed_presentation_is_rejected_before_fitting_and_other_results_survive(self):
        plot_result = {'plot': '<direct>'}
        with (
            patch.object(engine, 'make_pair_fitter', side_effect=AssertionError('Unexpected pair fit')) as make,
            patch.object(engine, 'fit_profile', side_effect=AssertionError('Unexpected profile fit')) as fit,
            patch.object(engine, 'create_plotly_a2', side_effect=AssertionError('Unexpected mixed plot')) as plot,
            patch.object(engine, 'create_plotly_a3', return_value=plot_result),
            patch.object(engine.traceback, 'print_exc'),
        ):
            results = engine.process_data(
                prepared_data(), [MIXED, 'approach3'], ['approach2', 'approach3'],
                ['rmse'], analysis_config=CONFIG,
            )
        self.assertIn('presentation', results[MIXED]['error'])
        self.assertIn('not yet supported', results[MIXED]['error'])
        self.assertEqual(results['approach3'], {'plot_v': plot_result, 'plot_t': plot_result})
        make.assert_not_called()
        fit.assert_not_called()
        plot.assert_not_called()


if __name__ == '__main__':
    unittest.main()
