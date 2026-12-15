"""Reference previews use recorded source fits and exact upload provenance."""
from copy import deepcopy
import json
import unittest
from unittest.mock import patch

import numpy as np

from ivivc_core import get_model_spec
from study_design_core import EmpiricalTimeScaleDistribution
from utilities.design_calibration_results import _source_previews
from utilities.design_combined_results import _combined_sources
from utilities.design_planning_results import _number
from test_design_combined import course, form, run
from test_design_combined_references import source_form
from test_design_reference_sources import courses


def provenance(role, label, filename, worksheet=None):
    return dict(role=role, label=label, filename=filename, worksheet=worksheet,
                summary={})


class CombinedSourcePlots(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.measured = run(form(), in_vivo_source=course())
        cls.vitro, cls.vivo, cls.target = courses()
        cls.ivivc = run(source_form('ivivc'), reference_in_vitro=cls.vitro,
                        reference_in_vivo=cls.vivo, reference_prediction=cls.target)
        cls.scaled = run(source_form(), scaling_source=cls.vitro,
                         distribution=EmpiricalTimeScaleDistribution([2., 3.], weights=[1., 3.]))
        cls.mapping = run(source_form('ivivc', combined_reference_ivivc_approach='approach1',
            combined_reference_ivivc_model='linear', combined_reference_ivivc_method='time_mapping',
            combined_reference_first_time='1', combined_candidate_0_in_vivo_times='1,4,8'),
            reference_in_vitro=cls.vitro, reference_in_vivo=cls.vivo,
            reference_prediction=cls.target)

    def test_measured_preview_preserves_figure_and_uses_only_its_recorded_fit_metric(self):
        preview, = _combined_sources(self.measured)
        fit = self.measured.source_fits['in_vivo']
        diagnostic, = preview['diagnostics']
        self.assertEqual(diagnostic['rows'], len(fit.time))
        self.assertEqual(diagnostic['time_range'], '0–8')
        self.assertEqual(diagnostic['rmse'], _number(fit.fit_metrics['rmse']))
        self.assertEqual(diagnostic['model_label'], get_model_spec(fit.model_name).display_name)
        original = next(item for item in _source_previews(self.measured,
            identifier_prefix='combined-source-', retained_label='Retained observations',
            title_suffix='generating reference and retained observations', include_prior=True,
            band_label='Pointwise 95% reference range') if item['side'] == 'In vivo')
        self.assertEqual(preview['figure'], original['figure'])
        self.assertEqual(preview['plot'], original['plot'])
        self.assertEqual(preview['model_label'], diagnostic['model_label'])

    def test_import_identity_filters_other_sources_targets_and_profiles(self):
        imported = [
            provenance('combined-in-vivo-source-file', 'Source', 'expected.xlsx', 'Decay'),
            provenance('combined-in-vitro-source-file', 'Other environment', 'wrong-vitro.csv'),
            provenance('combined-target-file', 'Independent target', 'wrong-target.csv'),
            provenance('combined-in-vivo-sd-profile-file', 'SD profile', 'wrong-noise.csv'),
        ]
        preview, = _combined_sources(self.measured, source_summaries=imported)
        self.assertEqual(preview['provenance'], [dict(label='Source', filename='expected.xlsx',
                                                    worksheet='Decay')])
        self.assertEqual(_combined_sources(self.measured)[0]['provenance'], [])

    def test_retained_source_has_one_fit_diagnostic_and_no_reference_has_no_fit_metric(self):
        for kind in ('existing', 'none'):
            with self.subTest(source=kind):
                result = run(form(combined_in_vivo_mode='fixed', combined_in_vivo_source=kind),
                             existing_in_vivo=course())
                preview, = _combined_sources(result)
                diagnostic, = preview['diagnostics']
                self.assertEqual(diagnostic['label'], 'Retained observations')
                self.assertEqual(diagnostic['rows'], 5)
                self.assertEqual(preview['has_reference'], kind == 'existing')
                if kind == 'none':
                    self.assertIsNone(diagnostic['rmse'])
                    self.assertIsNone(diagnostic['model_label'])
                else:
                    self.assertEqual(diagnostic['rmse'],
                        _number(result.source_fits['in_vivo'].fit_metrics['rmse']))

    def test_ivivc_calibration_and_target_charts_keep_their_own_data_units_and_metrics(self):
        preview, = _combined_sources(self.ivivc)
        details = self.ivivc.source_details['in_vivo']
        curves = details['reference_source']['source_curves']
        self.assertEqual(preview['diagnostics'], [])  # Final predictions have no fit RMSE.
        for chart, curve in zip(preview['source_charts'], curves):
            with self.subTest(chart=curve['label']):
                diagnostic, = chart['diagnostics']
                self.assertEqual(diagnostic['rows'], len(curve['time']))
                self.assertEqual(chart['x_label'], curve['environment'].replace('_', ' ').capitalize() + ' time')
                observed = chart['figure']['data'][0]
                np.testing.assert_array_equal(observed['x'], curve['time'])
                np.testing.assert_array_equal(observed['y'], curve['value'])
                fit = details['source_fits'].get(curve['label'])
                if fit is None:
                    self.assertIsNone(diagnostic['rmse'])
                    self.assertIsNone(diagnostic['model_label'])
                    self.assertEqual(len(chart['figure']['data']), 1)
                else:
                    self.assertEqual(diagnostic['rmse'], _number(fit.fit_metrics['rmse']))
                    np.testing.assert_array_equal(chart['figure']['data'][1]['x'], curve['fitted_time'])
                    np.testing.assert_array_equal(chart['figure']['data'][1]['y'], curve['fitted_value'])
        self.assertEqual([chart['diagnostics'][0]['time_range'] for chart in preview['source_charts']],
                         ['0–8', '0–16', '0–8'])

    def test_calibration_series_provenance_and_generating_target_stay_separate(self):
        imported = [
            provenance('combined-reference-calibration-file', 'In vitro reference calibration',
                       'calibration.xlsx', 'Paired'),
            provenance('combined-reference-calibration-file', 'In vivo reference calibration',
                       'calibration.xlsx', 'Paired'),
            provenance('combined-reference-target-file', 'Generating target', 'generating.csv'),
            provenance('combined-target-file', 'Assessed target', 'independent.csv'),
        ]
        preview, = _combined_sources(self.ivivc, source_summaries=imported)
        vitro, vivo, target = preview['source_charts']
        self.assertEqual(vitro['provenance'][0]['label'], 'In vitro reference calibration')
        self.assertEqual(vivo['provenance'][0]['label'], 'In vivo reference calibration')
        self.assertEqual([row['filename'] for row in target['provenance']], ['generating.csv'])
        self.assertEqual({row['filename'] for row in preview['provenance']},
                         {'calibration.xlsx', 'generating.csv'})

    def test_time_scaling_source_chart_preserves_original_in_vitro_times(self):
        preview, = _combined_sources(self.scaled, source_summaries=[
            provenance('combined-scaling-source-file', 'Measured in vitro source', 'source.csv'),
            provenance('combined-time-scale-file', 'Empirical ratios', 'ratios.csv')])
        chart, = preview['source_charts']
        self.assertEqual(chart['x_label'], 'In vitro time')
        self.assertEqual(chart['diagnostics'][0]['time_range'], '0–8')
        self.assertEqual([row['filename'] for row in chart['provenance']], ['source.csv'])
        self.assertEqual({row['filename'] for row in preview['provenance']}, {'source.csv', 'ratios.csv'})
        np.testing.assert_array_equal(chart['figure']['data'][0]['x'], self.vitro.time)
        self.assertEqual(preview['diagnostics'], [])
        self.assertEqual(len(preview['ratios']), 2)

    def test_time_mapping_chart_reuses_retained_fit_pairs_on_two_time_axes(self):
        preview, = _combined_sources(self.mapping)
        mapping = self.mapping.source_details['in_vivo']['source_fits']['Time mapping']
        chart = preview['source_charts'][-1]
        self.assertEqual((chart['x_label'], chart['y_label']), ('In vitro time', 'In vivo time'))
        diagnostic, = chart['diagnostics']
        self.assertEqual(diagnostic['count_label'], 'fitted time pairs')
        self.assertEqual(diagnostic['rows'], len(mapping.time))
        self.assertEqual(diagnostic['rmse'], _number(mapping.fit_metrics['rmse']))
        points, line = chart['figure']['data']
        np.testing.assert_array_equal(points['x'], mapping.time)
        np.testing.assert_array_equal(points['y'], mapping.response)
        order = np.argsort(mapping.time, kind='stable')
        np.testing.assert_array_equal(line['x'], mapping.time[order])
        np.testing.assert_array_equal(line['y'], mapping.fitted_values[order])
        self.assertTrue(all(row['rmse'] is None for item in preview['source_charts'][:-1]
                            for row in item['diagnostics']))

    def test_deterministic_reference_does_not_acquire_fits_or_a_reference_band(self):
        result = run(source_form('ivivc', combined_reference_ivivc_approach='approach3',
            combined_reference_ivivc_method='value_scaling'), reference_in_vitro=self.vitro,
            reference_in_vivo=self.vivo, reference_prediction=self.target)
        preview, = _combined_sources(result)
        self.assertEqual(result.references['in_vivo'].n_draws, 1)
        self.assertEqual(preview['diagnostics'], [])
        self.assertEqual(len(preview['source_charts']), 3)
        for chart in preview['source_charts']:
            diagnostic, = chart['diagnostics']
            self.assertEqual(diagnostic['rows'], 9)
            self.assertIsNone(diagnostic['rmse'])
            self.assertIsNone(diagnostic['model_label'])
        self.assertFalse(any(trace.get('fill') == 'tonexty' for trace in preview['figure']['data']))

    def test_source_presentation_never_fits_or_simulates_and_preserves_original_arrays(self):
        for original in (self.measured, self.ivivc, self.scaled, self.mapping):
            result = deepcopy(original)
            reference = result.references['in_vivo']
            before = reference.value_draws.copy(), reference.draw_weights.copy(), reference.central_curve.copy()
            with patch('study_design_core.curve_recovery.fit_model_once',
                       side_effect=AssertionError('Presentation must not fit.')), \
                 patch('ivivc_core.api.fit_ivivc', side_effect=AssertionError('Presentation must not fit.')), \
                 patch('study_design_core.combined_simulation.generate_observation_replicates',
                       side_effect=AssertionError('Presentation must not simulate.')):
                preview, = _combined_sources(result)
            for expected, actual in zip(before, (reference.value_draws,
                reference.draw_weights, reference.central_curve)):
                np.testing.assert_array_equal(actual, expected)
            json.dumps(preview['figure'], allow_nan=False)
            for chart in preview['source_charts']:
                json.dumps(chart['figure'], allow_nan=False)


if __name__ == '__main__':
    unittest.main()
