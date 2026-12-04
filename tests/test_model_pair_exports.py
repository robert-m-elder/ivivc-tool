"""Numerical exports retain ordered pair identity and legacy CSV contracts."""

from importlib.util import find_spec
from io import BytesIO, StringIO
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from openpyxl import load_workbook

from models import approaches, models
from utilities.excel_export import build_accessible_excel, safe_excel_filename
from utilities.model_display import describe_model_selection, model_pair_export_filename
from utilities.word_report import safe_report_filename


MIXED = 'approach2:exponential_normalized|stretched_exponential_normalized'
REVERSE = 'approach2:stretched_exponential_normalized|exponential_normalized'
LEGACY = 'approach2:exponential_normalized'
OUTPUTS = ('fit', 'cv-in-vitro', 'residual-in-vivo', 'report-fit',
           'goodness-of-fit-in-vitro', 'goodness-of-fit-in-vivo',
           'report-value_ratio', 'report-tau_ratio', 'report-observed_response_inverse')


class ModelPairExportFilenameTests(unittest.TestCase):
    def test_legacy_exports_keep_the_existing_naming_path(self):
        for key in (LEGACY, LEGACY + '|exponential_normalized', 'approach1:linear', 'approach3'):
            self.assertIsNone(model_pair_export_filename(key, 'fit'))

    def test_all_registered_mixed_pairs_and_outputs_survive_both_filename_sanitizers(self):
        names = approaches['approach2']['models']
        seen = set()
        for vitro in names:
            for vivo in names:
                if vitro == vivo:
                    continue
                key = f'approach2:{vitro}|{vivo}'
                for output in OUTPUTS:
                    filename = model_pair_export_filename(key, output)
                    self.assertLessEqual(len(filename), 75)
                    self.assertRegex(filename, r'^[a-z0-9]+(?:-[a-z0-9]+)*$')
                    self.assertNotIn(filename, seen, (key, output))
                    seen.add(filename)
                    self.assertEqual(safe_report_filename(filename), filename)
                    self.assertEqual(safe_excel_filename(filename + '.xlsx'), filename + '.xlsx')

    def test_abbreviated_prefixes_do_not_merge_different_models_or_methods(self):
        first = 'approach2:long_shared_model_prefix_a|long_shared_model_prefix_b'
        second = 'approach2:long_shared_model_prefix_a|long_shared_model_prefix_c'
        before = model_pair_export_filename(first, 'long_shared_method_prefix_a')
        self.assertNotEqual(before, model_pair_export_filename(second, 'long_shared_method_prefix_a'))
        self.assertNotEqual(before, model_pair_export_filename(first, 'long_shared_method_prefix_b'))
        self.assertEqual(before, model_pair_export_filename(first, 'long_shared_method_prefix_a'))

    def test_excel_download_retains_full_pair_context_and_numeric_rows(self):
        filenames = set()
        for key in (MIXED, REVERSE):
            for method in ('value_ratio', 'tau_ratio', 'observed_response_inverse'):
                title = describe_model_selection(key, models)['label'] + ' — ' + method
                requested = model_pair_export_filename(key, 'prediction-' + method) + '.xlsx'
                stream, filename = build_accessible_excel({
                    'title': title, 'filename': requested,
                    'headers': ['Time', 'Prediction', 'Status'],
                    'rows': [[1., .8, 'predicted'], [2., None, 'outside_range']],
                })
                workbook = load_workbook(BytesIO(stream.getvalue()))
                self.assertEqual(filename, requested)
                self.assertNotIn(filename, filenames)
                filenames.add(filename)
                self.assertEqual(workbook.properties.title, title)
                self.assertEqual(list(workbook.active.values), [
                    ('Time', 'Prediction', 'Status'), (1., .8, 'predicted'),
                    (2., None, 'outside_range'),
                ])


ENGINE_AVAILABLE = all(find_spec(name) is not None for name in ('plotly', 'uncertainties'))
if ENGINE_AVAILABLE:
    import cli
    import engine


@unittest.skipUnless(ENGINE_AVAILABLE, 'requires the declared Plotly and uncertainties dependencies')
class ModelPairCLIExportsTests(unittest.TestCase):
    def test_fit_rows_name_both_models_and_the_component_without_changing_legacy_rows(self):
        fitted = {'stats': [pd.DataFrame([{'rmse': .1}]), pd.DataFrame([{'rmse': .2}])],
                  'tau': [SimpleNamespace(n=5., s=.1), SimpleNamespace(n=10., s=.2)]}
        for key in (MIXED, REVERSE):
            rows = cli.rows_from_result('fit.csv', None, None, key, fitted)
            vitro, vivo = key.partition(':')[2].split('|')
            self.assertEqual([row['component_model'] for row in rows], [vitro, vivo])
            for row in rows:
                self.assertEqual(row['in_vitro_model'], vitro)
                self.assertEqual(row['in_vivo_model'], vivo)
                self.assertEqual(row['model_key'], key)
            roundtrip = pd.read_csv(StringIO(pd.DataFrame(rows).to_csv(index=False)))
            self.assertEqual(roundtrip['component_model'].tolist(), [vitro, vivo])
        legacy = cli.rows_from_result('fit.csv', None, None, LEGACY, fitted)
        self.assertEqual(set(legacy[0]), {'file', 'sheet_index', 'sheet_name', 'model_key',
                                        'dataset', 'rmse', 'tau_nominal', 'tau_sd'})

    def test_cli_accepts_one_pair_and_rejects_invalid_models_before_loading_files(self):
        args = cli.build_parser().parse_args(['fit.csv', '--approach', 'approach2',
                                              '--model', MIXED.partition(':')[2], '--metric', 'rmse'])
        self.assertEqual(cli._selection_key(args.approach, args.model), MIXED)
        self.assertEqual(cli._selection_key('approach2', 'exponential_normalized|exponential_normalized'), LEGACY)
        for approach, model in (('approach2', 'unknown|exponential'),
                                ('approach2', 'power|exponential'),
                                ('approach1', 'exponential|stretched_exponential')):
            argv = ['cli.py', 'missing.csv', '--approach', approach, '--model', model, '--metric', 'rmse']
            with (self.subTest(approach=approach, model=model), patch('sys.argv', argv),
                  patch('sys.stderr', new_callable=StringIO),
                  patch.object(cli, 'load_fit_dataframes') as load):
                with self.assertRaises(SystemExit) as caught:
                    cli.main()
                self.assertEqual(caught.exception.code, 2)
                load.assert_not_called()

    def test_real_mixed_run_exports_methods_and_supplied_precision_with_ordered_identity(self):
        time = np.arange(6.)
        response = np.exp(-.2 * time) + [0., .002, -.001, .001, -.002, .001]
        frame = pd.DataFrame({'t1': time, 'y1': response, 't2': 2*time, 'y2': response})
        prediction = pd.DataFrame({'t': [1., 2.], 'y': [.8, .6], 'sem': [.02, .03], 'n': [4, 5]})
        config = dict(cv_scheme='none', grid_search_num_points=3, grid_search_num_cores=1,
                      grid_search_param_min=-2., grid_search_param_max=2.,
                      include_raw_residual_plots=False, include_residual_qq_plots=False,
                      include_cv_fit_variability_plot=False)
        options = dict(in_vitro_uncertainty_mode='constant', in_vitro_uncertainty_value=.02,
                       in_vivo_uncertainty_mode='constant', in_vivo_uncertainty_value=.02,
                       prediction_uncertainty_mode='column', prediction_uncertainty_column='sem',
                       prediction_response_kind='mean', prediction_replicate_column='n',
                       uncertainty_independence_confirmed=True)
        output = []
        with (patch.object(engine, 'create_plotly_a2', return_value={'plot': '<fit>'}),
              patch.object(engine, 'create_prediction_plot_a2', return_value={'plot': '<prediction>'}),
              patch.dict(models['stretched_exponential_normalized'],
                         {'initial_guess': lambda t, y: np.array([-.1, 1.])})):
            rows = cli.run_one_df(Path('fit.csv'), None, None, frame, 'approach2',
                                 MIXED.partition(':')[2], ['rmse'], 'none', [], [], config,
                                 uncertainty_options=options, prediction_frame=prediction,
                                 prediction_file='prediction.csv', prediction_rows=output)
        self.assertEqual(len(rows), 2)
        self.assertTrue(all('error' not in row for row in rows))
        self.assertEqual({row['method'] for row in output},
                         {'value_ratio', 'tau_ratio', 'observed_response_inverse'})
        self.assertEqual(len(output), 6)
        for row in output:
            self.assertEqual(row['model_key'], MIXED)
            self.assertEqual(row['in_vitro_model'], 'exponential_normalized')
            self.assertEqual(row['in_vivo_model'], 'stretched_exponential_normalized')
            self.assertEqual(row['input_uncertainty_kind'], 'sem')
            self.assertIn(row['input_replicate_count'], (4, 5))
            self.assertFalse(row['future_observation_variability_included'])
            self.assertEqual(row['in_vivo_covariance_scaling'], 'absolute')


if __name__ == '__main__':
    unittest.main()
