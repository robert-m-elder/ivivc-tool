"""Integrated comparisons retain actual effort, metric denominators, and failures."""

from copy import copy, deepcopy
import json
from pathlib import Path
import unittest

import numpy as np

from study_design_core import summarize_curve_recovery
from study_design_core.calibration_performance import summarize_calibration_simulation
from utilities.design_combined_comparison import build_combined_comparison
from utilities.design_combined_results import present_combined_result
from test_design_combined import CANDIDATE, RenderedResult, course, ivivc_form, run
from test_design_combined_generation import generated_form, timing_window
from test_design_combined_presentation import ResultTree
from test_calibration_performance import evaluation

try:
    from jinja2 import Environment, FileSystemLoader, StrictUndefined
except ImportError:
    Environment = None


class CombinedIntegratedComparison(unittest.TestCase):
    def test_ivivc_study_widths_reach_comparison_and_details_with_both_denominators(self):
        result = run(ivivc_form(n_simulations='5', combined_assess_target='on'),
                     in_vivo_source=course(), existing_in_vitro=course(rate=.2),
                     prediction=course(time=(1., 3.), rate=.2, precision=False))
        candidate, = result.comparison.results.values()
        summary, = result.comparison.summaries.values()
        widths = {
            'relationship': [[0., 2.], [3., np.nan], [8., 10.], [100., 102.], [np.nan, np.nan]],
            'prediction': [[10., np.nan], [10., 14.], [100., 102.], [np.nan, np.nan], [np.nan, np.nan]],
        }
        for output, studies in widths.items():
            for assessment, values in zip(candidate.ivivc.assessments, studies):
                original = getattr(assessment, output)
                setattr(assessment, output, evaluation([1., 1.], [0., 0.], values,
                    coordinate=original.coordinate, quantity=original.quantity))
        summary['ivivc'] = summarize_calibration_simulation(candidate.ivivc)
        before = deepcopy(summary)
        context = present_combined_result(result)
        overview = context['comparison_overview']
        row, = overview['candidates']
        definitions = {metric['key']: metric for metric in overview['metrics']}
        for output, median, usable_studies, usable_points, complete in (
            ('relationship', 6., 4, 7, 3), ('prediction', 12., 3, 5, 2),
        ):
            key = 'ivivc.' + output + '.median_interval_width'
            metric = row['metrics'][key]
            self.assert_metric(metric, median, usable_studies, 5)
            self.assertEqual(metric['interval_points'], dict(count=usable_points, total=10))
            self.assertEqual(metric['complete_studies'], dict(count=complete, total=5))
            self.assertEqual(definitions[key]['denominator'], 'studies')
            self.assertEqual(definitions[key]['axis_label'], 'Median interval width')
            self.assertIn('within each study', definitions[key]['summary_description'])
            section = next(item for item in context['output_sections'] if item['key'] == output)
            detail, = section['candidates']
            self.assertEqual(float(detail['median_width']), median)
            self.assertEqual(detail['width_count'], usable_points)
            self.assertEqual(detail['width_study_count'], usable_studies)
            self.assertEqual(detail['complete_width_study_count'], complete)
            self.assertEqual(detail['width_point_total'], 10)
            self.assertAlmostEqual(float(detail['width']), summary['ivivc'][output]['mean_interval_width'], places=3)
        self.assertNotEqual(summary['ivivc']['relationship']['mean_interval_width'], 6.)
        self.assertNotEqual(summary['ivivc']['relationship']['p90_interval_width'], 6.)
        json.dumps(overview, allow_nan=False)
        np.testing.assert_equal(summary, before)

        if Environment is not None:
            overview['default_metric_key'] = 'ivivc.relationship.median_interval_width'
            environment = Environment(loader=FileSystemLoader(Path(__file__).parents[1] / 'templates'),
                                      autoescape=True, undefined=StrictUndefined)
            page = environment.get_template('design/_combined_results.html').render(**context)
            tree = ResultTree(page)
            self.assertIn('within each study', tree.by_id('combined-outcome-context')['text'])
            value, = tree.marked('data-combined-screening-value')
            self.assertEqual(value['text'], '6')
            self.assertIn('7 / 10 interval points', value['attrs']['aria-label'])
            availability, = tree.marked('data-combined-screening-availability')
            self.assertIn('4 / 5 studies', availability['text'])
            self.assertIn('incomplete intervals', availability['text'])
            self.assertNotIn('hidden', availability['attrs'])
            tables = tree.marked('data-combined-width-summary')
            self.assertEqual([table['attrs']['data-combined-width-summary'] for table in tables],
                             ['relationship', 'prediction'])
            for table in tables:
                self.assertIn('90th percentile', table['text'])
                self.assertIn('95th percentile', table['text'])
                self.assertIn('Pooled mean interval width', table['text'])
                self.assertIn('Studies with all widths', table['text'])
                self.assertTrue(any(parent['tag'] == 'details' for parent in table['ancestors']))

        # Older summaries keep their mean but cannot provide this new statistic.
        original = summary['ivivc']['relationship']
        for field in ('median_interval_width', 'p90_interval_width', 'p95_interval_width',
                      'width_study_count', 'complete_width_study_count',
                      'study_width_counts', 'study_mean_interval_width'):
            original.pop(field)
        for invalid in (None, np.nan, np.inf):
            if invalid is not None:
                original['median_interval_width'] = invalid
            unavailable, = build_combined_comparison(result)['candidates']
            metric = unavailable['metrics']['ivivc.relationship.median_interval_width']
            self.assertIsNone(metric['value'])
            self.assertEqual((metric['count'], metric['total']), (0, 5))
            self.assertEqual(metric['interval_points'], dict(count=7, total=10))
            self.assertIsNone(metric['complete_studies']['count'])
        legacy = present_combined_result(result)
        self.assertEqual(legacy['output_sections'][0]['candidates'][0]['median_width'], '—')
        self.assertNotEqual(legacy['output_sections'][0]['candidates'][0]['width'], '—')

    def assert_metric(self, metric, value, count, total):
        self.assertAlmostEqual(metric['value'], float(value))
        self.assertEqual((metric['count'], metric['total']), (count, total))

    def assert_inspection_identity(self, result, context):
        identifiers = {row['name']: row['id'] for row in context['comparison_overview']['candidates']}
        for row in context['comparison_overview']['candidates']:
            design = result.designs.get(row['name'])
            for side in result.settings['active_sides']:
                schedule = row['schedules'][side]
                if design is None:
                    self.assertIsNone(schedule)
                    continue
                self.assertEqual(schedule['times'], [float(time) for time in getattr(design, side + '_times')])
                model = getattr(design, side + '_observation_model')
                self.assertEqual(schedule['observation_model'], None if model is None else model.to_metadata())
        self.assertEqual([item['side'] for item in context['schedule_timelines']],
                         list(result.settings['active_sides']))
        for timeline in context['schedule_timelines']:
            side = timeline['side']
            data = timeline['inspection']['schedule_data']
            self.assertEqual([(row['name'], row['id']) for row in data['schedules']],
                             list(identifiers.items()))
            old = result.analyzed_existing.get(side)
            np.testing.assert_array_equal([point['time'] for point in data['completed_points']],
                                          [] if old is None else np.unique(old.time))
            for row in data['schedules']:
                if row['name'] in result.designs:
                    design = result.designs[row['name']]
                    np.testing.assert_array_equal([point['time'] for point in row['points']],
                                                  getattr(design, side + '_times'))
                elif not row['available']:
                    self.assertEqual(row['points'], [])
        records = context['schedules'] + context['schedule_sections'] + context['ivivc_fit_rows']
        records += [row for section in context['recovery_sections'] for row in section['rows']]
        records += [row for section in context['output_sections'] for row in section['candidates']]
        for row in records:
            self.assertEqual(row['candidate_id'], identifiers[row['name']])
        compared = {} if result.comparison is None else result.comparison.results
        for section in context['recovery_sections']:
            traces = [] if section['figure'] is None else section['figure']['data']
            reference = result.references.get(section['side'])
            references = [trace for trace in traces if trace['meta']['role'] == 'reference']
            self.assertEqual(len(references), int(reference is not None))
            if references:
                self.assertNotIn('candidate_id', references[0]['meta'])
                np.testing.assert_array_equal(references[0]['x'], reference.time_grid)
                np.testing.assert_array_equal(references[0]['y'], reference.central_curve)
            actual = {trace['meta']['candidate_id']: trace for trace in traces
                      if trace['meta'].get('component') == 'median'}
            expected = {identifiers[name]: candidate.recovery[section['side']]
                        for name, candidate in compared.items()
                        if candidate.recovery[section['side']].curve_available.any()}
            self.assertEqual(set(actual), set(expected))
            for identifier, recovery in expected.items():
                np.testing.assert_array_equal(actual[identifier]['x'], recovery.evaluation_times)
                np.testing.assert_array_equal(actual[identifier]['y'],
                    np.median(recovery.fitted_curves[recovery.curve_available], axis=0))
                bands = [trace for trace in traces if trace['meta'].get('candidate_id') == identifier
                         and trace['meta'].get('component') in ('range_lower', 'range_upper')]
                count = int(np.count_nonzero(recovery.curve_available))
                self.assertEqual(len(bands), 2 if count >= 2 else 0)
                if bands:
                    bounds = np.quantile(recovery.fitted_curves[recovery.curve_available], [.025, .975], axis=0)
                    for trace, expected_bound in zip(bands, bounds):
                        np.testing.assert_allclose(trace['y'], expected_bound)
                        self.assertFalse(trace['showlegend'])
                        self.assertEqual(trace['legendgroup'], actual[identifier]['legendgroup'])
                        self.assertEqual(trace['meta']['n_curves'], count)
            self.assertEqual(len({trace['uid'] for trace in traces}), len(traces))
            self.assertTrue(all(trace['uid'].replace('-', '').replace('_', '').isalnum() for trace in traces))
        for section in context['output_sections']:
            traces = [] if section['figure'] is None else section['figure']['data']
            actual = {trace['meta']['candidate_id']: trace for trace in traces
                      if trace['meta'].get('role') == 'candidate' and trace['meta'].get('component') == 'median'}
            expected = {}
            for name, candidate in compared.items():
                summary = result.comparison.summaries[name]['ivivc'].get(section['key'])
                if summary is None:
                    continue
                values = [[] for _ in summary['coordinate']]
                for assessment in candidate.ivivc.assessments:
                    output = getattr(assessment, section['key'])
                    if output is not None:
                        for index, estimate in enumerate(output.estimate):
                            if output.point_available[index] and np.isfinite(estimate):
                                values[index].append(estimate)
                if not any(values):
                    continue
                expected[identifiers[name]] = [float(np.median(column)) if column else None
                                              for column in values]
                trace = actual[identifiers[name]]
                self.assertEqual(trace['meta']['role'], 'candidate')
                self.assertEqual(trace['y'], expected[identifiers[name]])
                self.assertEqual(trace['x'], [float(coordinate) if column else None
                    for coordinate, column in zip(summary['coordinate'], values)])
            self.assertEqual(set(actual), set(expected))

    def test_recovery_comparison_uses_stored_study_medians_and_keeps_tail_statistics(self):
        result = run(ivivc_form(n_simulations='5', combined_recover_in_vitro='on',
            combined_in_vitro_recovery_model='exponential_normalized'),
            in_vivo_source=course(), existing_in_vitro=course(rate=.2))
        result.settings['recovery_endpoints'] = []
        candidate, = result.comparison.results.values()
        summary, = result.comparison.summaries.values()
        # Prescribe skewed study outcomes while retaining real fits, curves,
        # IVIVC calculations, and the existing numerical summary routine.
        outcomes = {
            'in_vivo': {
                'integrated_rmse': ([1., 2., 3., 4., 1e6], 3.),
                'normalized_integrated_rmse': ([.1, .2, .4, 1000., np.nan], .3),
                'maximum_absolute_error': ([0., np.nan, np.nan, np.nan, np.nan], 0.),
                'mean_curve_interval_width': ([.1, .12, .14, .16, 1000.], .14),
            },
            'in_vitro': {
                'integrated_rmse': ([np.nan] * 5, None),
                'normalized_integrated_rmse': ([0.] * 5, 0.),
                'maximum_absolute_error': ([7., np.nan, np.nan, np.nan, np.nan], 7.),
                'mean_curve_interval_width': ([0., 1., 1000., np.nan, np.nan], 1.),
            },
        }
        for side, metrics in outcomes.items():
            recovery = candidate.recovery[side]
            for key, (values, _) in metrics.items():
                getattr(recovery, key)[:] = values
            summary['recovery'][side] = summarize_curve_recovery(recovery)
        before = deepcopy(result.comparison.summaries)
        overview = build_combined_comparison(result)
        row, = overview['candidates']
        definitions = {metric['key']: metric for metric in overview['metrics']}
        for side, metrics in outcomes.items():
            for key, (values, expected) in metrics.items():
                identifier = 'recovery.' + side + '.' + key
                actual = row['metrics'][identifier]
                count = int(np.isfinite(values).sum())
                if expected is None:
                    self.assertIsNone(actual['value'])
                    self.assertEqual((actual['count'], actual['total']), (0, 5))
                else:
                    self.assert_metric(actual, expected, count, 5)
                self.assertTrue(definitions[identifier]['short_label'].startswith('Median '))
                self.assertTrue(definitions[identifier]['axis_label'].startswith('Median '))
        width = summary['recovery']['in_vivo']['metrics']['mean_curve_interval_width']
        self.assertGreater(width['mean'], 200.)
        self.assertGreater(width['p90'], width['median'])
        self.assertGreater(width['p95'], width['p90'])
        for key in ('rmse', 'median_interval_width'):
            expected = summary['ivivc']['relationship'][key]
            actual = row['metrics']['ivivc.relationship.' + key]['value']
            if np.isfinite(expected):
                self.assertAlmostEqual(actual, expected)
            else:
                self.assertIsNone(actual)
        self.assertEqual(definitions['ivivc.relationship.median_interval_width']['short_label'],
                         'Median interval width')
        np.testing.assert_equal(result.comparison.summaries, before)
        for side, metrics in outcomes.items():
            for key, (values, _) in metrics.items():
                np.testing.assert_array_equal(getattr(candidate.recovery[side], key), values)
        json.dumps(overview, allow_nan=False)
        # An unavailable stored median must not silently become the finite mean.
        width.pop('median')
        for invalid in (None, np.nan, np.inf):
            if invalid is not None:
                width['median'] = invalid
            row, = build_combined_comparison(result)['candidates']
            metric = row['metrics']['recovery.in_vivo.mean_curve_interval_width']
            self.assertIsNone(metric['value'])
            self.assertEqual((metric['count'], metric['total']), (5, 5))

    def test_swept_effort_and_outcomes_preserve_identity_and_study_or_point_denominators(self):
        result = run(ivivc_form(
            combined_in_vivo_mode='additions',
            combined_candidate_0_in_vivo_times='2,6,8',
            combined_candidate_0_in_vivo_replicates='1,4',
            combined_in_vitro_source='file', combined_in_vitro_model='exponential_normalized',
            combined_assess_target='on',
        ), existing_in_vivo=course(time=(0., 2.)), existing_in_vitro=course(rate=.2),
            in_vivo_source=course(), in_vitro_source=course(rate=.2),
            prediction=course(time=(1., 3.), rate=.2, precision=False))
        context = present_combined_result(result)
        self.assert_inspection_identity(result, context)
        overview = context['comparison_overview']
        variants = result.settings['candidate_manifest']['variants']
        self.assertEqual([row['name'] for row in overview['candidates']], list(variants))
        self.assertEqual([row['display_id'] for row in overview['candidates']],
                         [f'D{index + 1:02d}' for index in range(len(variants))])
        self.assertEqual({row['key'] for row in overview['environments']}, {'in_vitro', 'in_vivo'})
        self.assertEqual({metric['key'] for metric in overview['metrics']}, {
            'recovery.in_vivo.integrated_rmse', 'recovery.in_vivo.normalized_integrated_rmse',
            'recovery.in_vivo.maximum_absolute_error', 'recovery.in_vivo.mean_curve_interval_width',
            'recovery.in_vivo.endpoint-0.time', 'recovery.in_vivo.endpoint-0.absolute_time_error',
            'recovery.in_vivo.endpoint-1.time', 'recovery.in_vivo.endpoint-1.absolute_time_error',
            'ivivc.relationship.rmse', 'ivivc.relationship.median_interval_width',
            'ivivc.prediction.rmse', 'ivivc.prediction.median_interval_width',
        })
        self.assertEqual(len({row['id'] for row in overview['candidates']}), len(variants))
        default_key = overview['default_metric_key']
        self.assertIn(default_key, {metric['key'] for metric in overview['metrics']})
        self.assertTrue(default_key.endswith(('.integrated_rmse', '.rmse')))
        self.assertTrue(any(row['metrics'][default_key]['value'] is not None and
                            row['metrics'][default_key]['count'] > 0
                            for row in overview['candidates']))
        self.assertEqual(overview['studies_per_candidate'], result.comparison.results[
            next(iter(variants))].ivivc.n_simulations)
        for row in overview['candidates']:
            actual = result.comparison.results[row['name']]
            self.assertTrue(row['simulated'])
            count = variants[row['name']]['replicate_counts']['in_vivo']
            effort = row['effort']['in_vivo']
            self.assertEqual((effort['measurements'], effort['additional'], effort['repeated'],
                              effort['total']), (3 * count, 2, 1, 4))
            self.assertEqual(effort['replicates'], count)
            self.assertEqual(row['replicate_counts'], variants[row['name']]['replicate_counts'])
            self.assertEqual(row['specification_index'], 0)
            self.assertEqual(row['specification_name'], CANDIDATE)
            self.assertEqual(row['effort']['in_vitro']['measurements'], 0)
            self.assertIsNone(row['effort']['in_vitro']['replicates'])
            recovery = actual.recovery['in_vivo']
            for key in ('integrated_rmse', 'normalized_integrated_rmse',
                        'maximum_absolute_error', 'mean_curve_interval_width'):
                finite = getattr(recovery, key)
                finite = finite[np.isfinite(finite)]
                self.assert_metric(row['metrics']['recovery.in_vivo.' + key],
                                   np.median(finite), len(finite), recovery.n_trials)
            self.assertEqual(row['ivivc_fits'], {'count': 2, 'total': 2})
            for output in ('relationship', 'prediction'):
                errors, widths, study_widths = [], [], []
                for trial, assessment in enumerate(actual.ivivc.assessments):
                    evaluation = getattr(assessment, output)
                    truth = actual.ivivc.truth[output][trial]
                    valid = evaluation.point_available & np.isfinite(truth)
                    errors.extend(evaluation.estimate[valid] - truth[valid])
                    valid_width = evaluation.interval_available & np.isfinite(evaluation.interval_width)
                    widths.extend(evaluation.interval_width[valid_width])
                    if valid_width.any():
                        study_widths.append(np.mean(evaluation.interval_width[valid_width]))
                total = actual.ivivc.n_simulations * len(actual.ivivc.truth[output][0])
                self.assert_metric(row['metrics']['ivivc.' + output + '.rmse'],
                                   np.sqrt(np.mean(np.square(errors))), len(errors), total)
                metric = row['metrics']['ivivc.' + output + '.median_interval_width']
                self.assert_metric(metric, np.median(study_widths), len(study_widths), actual.n_simulations)
                self.assertEqual(metric['interval_points'], dict(count=len(widths), total=total))
                self.assertAlmostEqual(result.comparison.summaries[row['name']]['ivivc'][output]['mean_interval_width'],
                                       np.mean(widths))

        # Use stored study-width medians, never the pooled or pointwise means.
        # The RMSE keeps its existing pointwise denominator and definition.
        partial = copy(result)
        partial.comparison = copy(result.comparison)
        partial.comparison.summaries = deepcopy(result.comparison.summaries)
        name = next(iter(variants))
        summary = partial.comparison.summaries[name]['ivivc']['relationship']
        summary.update(rmse=float(np.sqrt(7.)), error_counts=np.array([1, 2]),
                       pointwise_rmse=np.array([1., np.sqrt(10.)]),
                       mean_interval_width=13. / 3., width_counts=np.array([2, 1]),
                       pointwise_mean_interval_width=np.array([2., 9.]),
                       median_interval_width=5.5, width_study_count=2, complete_width_study_count=1)
        row = next(item for item in build_combined_comparison(partial)['candidates'] if item['name'] == name)
        self.assert_metric(row['metrics']['ivivc.relationship.rmse'], np.sqrt(7.), 3, 4)
        self.assert_metric(row['metrics']['ivivc.relationship.median_interval_width'], 5.5, 2, 2)
        json.dumps(overview, allow_nan=False)

        # Older results without a manifest use the same insertion-order IDs in
        # the overview, detail records, and plotted candidate curves.
        legacy = copy(result)
        legacy.settings = {key: value for key, value in result.settings.items() if key != 'candidate_manifest'}
        legacy_context = present_combined_result(legacy)
        self.assertEqual([row['id'] for row in legacy_context['comparison_overview']['candidates']],
                         ['candidate-' + str(index) for index in range(len(result.designs))])
        self.assert_inspection_identity(legacy, legacy_context)

        if Environment is not None:
            environment = Environment(
                loader=FileSystemLoader(Path(__file__).parents[1] / 'templates'),
                autoescape=True, undefined=StrictUndefined)
            page = environment.get_template('design/_combined_results.html').render(**context)
            rendered = RenderedResult()
            rendered.feed(page)
            self.assertFalse(any(tag == 'tag-marker' for tag, _ in rendered.elements))
            self.assertIn('Candidate &lt;tag-marker&gt;', page)
            tree = ResultTree(page)
            for candidate, table_row in zip(overview['candidates'], tree.marked('data-combined-screening-row')):
                counters = {node['attrs']['data-combined-screening-measurements']: node
                            for node in tree.marked('data-combined-screening-measurements') if table_row in node['ancestors']}
                effort = candidate['effort']['in_vivo']
                self.assertEqual(counters['in_vivo']['text'], f"{effort['measurements']} new")
                self.assertNotEqual(effort['measurements'], effort['additional'] * effort['replicates'])
                self.assertEqual(counters['in_vitro']['text'], '0 new')
            identifiers = [attrs['id'] for _, attrs in rendered.elements if 'id' in attrs]
            self.assertEqual(len(identifiers), len(set(identifiers)))

    def test_fixed_history_keeps_available_precision_without_inventing_error_truth(self):
        result = run(ivivc_form(
            combined_in_vivo_mode='fixed', combined_in_vivo_source='none',
        ), existing_in_vitro=course(rate=.2), existing_in_vivo=course())
        context = present_combined_result(result)
        self.assert_inspection_identity(result, context)
        overview = context['comparison_overview']
        row, = overview['candidates']
        self.assertEqual(row['name'], CANDIDATE)
        self.assertTrue(row['simulated'])
        for side in ('in_vitro', 'in_vivo'):
            self.assertEqual(row['effort'][side]['measurements'], 0)
            self.assertEqual(row['effort'][side]['total'], 5)
            self.assertIsNone(row['effort'][side]['replicates'])
        for key in ('recovery.in_vivo.integrated_rmse', 'recovery.in_vivo.normalized_integrated_rmse',
                    'recovery.in_vivo.maximum_absolute_error', 'ivivc.relationship.rmse'):
            self.assertIsNone(row['metrics'][key]['value'])
            self.assertEqual(row['metrics'][key]['count'], 0)
        for key in ('recovery.in_vivo.mean_curve_interval_width',
                    'ivivc.relationship.median_interval_width'):
            self.assertGreater(row['metrics'][key]['value'], 0.)
            self.assertGreater(row['metrics'][key]['count'], 0)
        self.assertEqual(row['ivivc_fits'], {'count': 2, 'total': 2})
        first_usable = next(metric['key'] for metric in overview['metrics']
                            if row['metrics'][metric['key']]['value'] is not None and
                            row['metrics'][metric['key']]['count'] > 0)
        self.assertEqual(overview['default_metric_key'], first_usable)
        json.dumps(overview, allow_nan=False)

    def test_unavailable_generated_variants_stay_in_requested_order_with_unknown_effort(self):
        values = generated_form(
            combined_candidate_0_in_vivo_number_of_times='1',
            combined_candidate_0_in_vivo_replicates='1,3',
            combined_candidate_1_name='Feasible specification',
            combined_candidate_1_in_vivo_kind='generated',
            combined_candidate_1_in_vivo_number_of_times='3',
            combined_candidate_1_in_vivo_replicates='1,3', **timing_window())
        all_failed = {key: value for key, value in values.items()
                      if not key.startswith('combined_candidate_1_')}
        systematic = {key: value for key, value in values.items()
                      if not key.startswith('combined_candidate_')}
        systematic.update(combined_sweep_enabled='on', combined_sweep_number_of_times='1,3',
                          combined_sweep_replicates='1,3')
        for label, settings in (('partial named', values), ('all failed', all_failed),
                                ('partial systematic', systematic)):
            with self.subTest(label=label):
                result = run(settings, in_vivo_source=course())
                context = present_combined_result(result)
                self.assert_inspection_identity(result, context)
                overview = context['comparison_overview']
                variants = result.settings['candidate_manifest']['variants']
                self.assertEqual(overview['specifications'],
                                 result.settings['candidate_manifest']['specifications'])
                self.assertEqual([row['name'] for row in overview['candidates']], list(variants))
                self.assertEqual([row['display_id'] for row in overview['candidates']],
                                 [f'D{index + 1:02d}' for index in range(len(variants))])
                compared = {} if result.comparison is None else result.comparison.results
                self.assertEqual(sum(row['simulated'] for row in overview['candidates']), len(compared))
                if not compared:
                    self.assertEqual(overview['default_metric_key'], overview['metrics'][0]['key'])
                    self.assertIsNone(overview['studies_per_candidate'])
                for row in overview['candidates']:
                    variant = variants[row['name']]
                    for key in ('allocation', 'shared_coordinates', 'replicate_counts',
                                'specification_index', 'specification_name', 'origin', 'sweep_mode'):
                        self.assertEqual(row[key], variant[key])
                    if row['name'] in compared:
                        self.assertIsNotNone(row['effort']['in_vivo'])
                        continue
                    self.assertFalse(row['simulated'])
                    self.assertIsNone(row['effort']['in_vivo'])
                    self.assertTrue(any(problem['status'] == 'infeasible' for problem in row['problems']))
                    for metric in row['metrics'].values():
                        self.assertIsNone(metric['value'])
                        self.assertEqual(metric['count'], 0)
                json.dumps(overview, allow_nan=False)

    def test_ivivc_failure_does_not_hide_available_recovery_metrics(self):
        result = run(ivivc_form(combined_ivivc_in_vivo_model='double_exponential'),
                     in_vivo_source=course(), existing_in_vitro=course(rate=.2))
        context = present_combined_result(result)
        self.assert_inspection_identity(result, context)
        row, = context['comparison_overview']['candidates']
        self.assertTrue(row['simulated'])
        self.assertEqual(row['ivivc_fits'], {'count': 0, 'total': 2})
        self.assertEqual(row['effort']['in_vivo']['measurements'], 9)
        for key in ('recovery.in_vivo.integrated_rmse', 'recovery.in_vivo.mean_curve_interval_width'):
            self.assertIsNotNone(row['metrics'][key]['value'])
            self.assertEqual((row['metrics'][key]['count'], row['metrics'][key]['total']), (2, 2))
        for key in ('ivivc.relationship.rmse', 'ivivc.relationship.median_interval_width'):
            self.assertIsNone(row['metrics'][key]['value'])
            self.assertEqual((row['metrics'][key]['count'], row['metrics'][key]['total']),
                             (0, 2 if key.endswith('median_interval_width') else 4))


if __name__ == '__main__':
    unittest.main()
