"""Real Flask imports, uploads, and rendering for the Combined task.

No framework substitutes are used when the web environment is unavailable.
"""

import io
import json
from threading import Event, current_thread
import unittest
from unittest.mock import patch

import numpy as np

from test_design_combined import CANDIDATE, RenderedResult, course, form, ivivc_form
from test_design_combined_generation import generated_form, partly_feasible_form, timing_window
from test_design_combined_references import source_form
from utilities.design_combined import run_combined_comparison, run_combined_generation
from utilities.design_uploads import DATASETS


try:
    import flask
except ModuleNotFoundError as error:
    if error.name != 'flask':
        raise
    WEB_AVAILABLE = False
else:
    WEB_AVAILABLE = True
if WEB_AVAILABLE:
    from design_app import create_app


def csv_text(*, rate=.1, times=(0., 2., 4., 6., 8.), amplitude=1.):
    data = course(time=times, rate=rate)
    return 'time,response\n' + ''.join(f'{time:.17g},{value:.17g}\n'
                                      for time, value in zip(data.time, amplitude * data.value))


def calibration_csv():
    data = course(rate=.2)
    return 'unused,t_iv,y_iv,t_vivo,y_vivo\n' + ''.join(
        f'999,{time:.17g},{value:.17g},{2*time:.17g},{value:.17g}\n'
        for time, value in zip(data.time, data.value))


VIVO = csv_text()
VITRO = csv_text(rate=.2)
TARGET = csv_text(rate=.2, times=(1., 3.))
PROFILE = 'time,sd\n0,.02\n8,.04\n'
CALIBRATION = calibration_csv()
RATIOS = 'tau_ratio,probability,source_name\n2,1,A\n3,3,B\n9,0,Unused\n'
REFERENCE_MAPPING = {
    'combined-reference-calibration-file__in_vitro__time_column': 't_iv',
    'combined-reference-calibration-file__in_vitro__response_column': 'y_iv',
    'combined-reference-calibration-file__in_vivo__time_column': 't_vivo',
    'combined-reference-calibration-file__in_vivo__response_column': 'y_vivo',
}
RATIO_MAPPING = {
    'combined-time-scale-file__ratio_column': 'tau_ratio',
    'combined-time-scale-file__weight_column': 'probability',
    'combined-time-scale-file__source_column': 'source_name',
}


@unittest.skipUnless(WEB_AVAILABLE, 'Combined HTTP tests require the installed Flask web environment.')
class CombinedDesignRoutes(unittest.TestCase):
    def setUp(self):
        self.app = create_app({'TESTING': True})
        self.client = self.app.test_client()

    @staticmethod
    def upload(content, filename):
        return io.BytesIO(content.encode('utf-8') if isinstance(content, str) else content), filename

    @staticmethod
    def mapped(role, **options):
        return {role + '__profile__' + key: value for key, value in options.items()}

    def calculate(self, values=None, *, source_vivo=VIVO, source_vitro=None,
                  existing_vivo=None, existing_vitro=None,
                  profile_vivo=None, profile_vitro=None, target=None,
                  reference_calibration=None, reference_target=None,
                  scaling_source=None, ratios=None, endpoint='/calculate',
                  accept='application/json', buffered=True, **changes):
        data = dict(form() if values is None else values)
        data.update(changes)
        for field, content, filename in (
            ('combined_in_vivo_source_file', source_vivo, 'expected-vivo.csv'),
            ('combined_in_vitro_source_file', source_vitro, 'expected-vitro.csv'),
            ('combined_existing_in_vivo', existing_vivo, 'retained-vivo.csv'),
            ('combined_existing_in_vitro', existing_vitro, 'retained-vitro.csv'),
            ('combined_in_vivo_profile', profile_vivo, 'vivo-sd.csv'),
            ('combined_in_vitro_profile', profile_vitro, 'vitro-sd.csv'),
            ('combined_prediction', target, 'independent-target.csv'),
            ('combined_reference_calibration_file', reference_calibration, 'generating-calibration.csv'),
            ('combined_reference_target_file', reference_target, 'generating-target.csv'),
            ('combined_scaling_source_file', scaling_source, 'generating-in-vitro.csv'),
            ('combined_time_scale_file', ratios, 'generating-ratios.csv'),
        ):
            if content is not None:
                data[field] = self.upload(content, filename)
        return self.client.post(endpoint, data=data, content_type='multipart/form-data',
                                headers={'Accept': accept}, buffered=buffered)

    def stream_events(self, response):
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.mimetype, 'application/x-ndjson')
        self.assertEqual(response.headers['Cache-Control'], 'no-store')
        self.assertEqual(response.headers['X-Accel-Buffering'], 'no')
        self.assertFalse(response.headers.getlist('Set-Cookie'))
        return [json.loads(line) for line in response.get_data(as_text=True).splitlines() if line]

    def test_live_progress_renders_the_same_real_calculation_as_json(self):
        expected = self.calculate().get_json()
        events = self.stream_events(self.calculate(accept='application/x-ndjson, application/json'))
        self.assertEqual(events[0], dict(type='progress', stage='preparing', completed=0, total=None))
        self.assertEqual(events[-1], dict(expected, type='result'))
        updates = [event for event in events if event['type'] == 'progress' and event['total'] is not None]
        self.assertTrue(updates)
        self.assertEqual(updates[-1]['stage'], 'summarizing')
        self.assertEqual(updates[-1]['completed'], 2)
        self.assertEqual(updates[-1]['total'], 2)

    def test_progress_is_available_before_work_finishes_and_worker_never_reads_request(self):
        from flask import has_request_context
        started, finish = Event(), Event()
        recorded = []

        def calculate(values, **arguments):
            recorded.append((has_request_context(), current_thread().name, type(values).__name__))
            started.set()
            if not finish.wait(5):
                raise AssertionError('Test did not release calculation.')
            return run_combined_comparison(values, **arguments)

        with patch('utilities.design_combined.run_combined_comparison', side_effect=calculate):
            response = self.calculate(accept='application/x-ndjson', buffered=False)
            try:
                self.assertTrue(started.wait(5))
                first = json.loads(next(iter(response.response)))
                self.assertEqual(first['stage'], 'preparing')
                self.assertEqual(recorded, [(False, 'combined-calculation', 'MultiDict')])
            finally:
                finish.set()
            remaining = b''.join(response.response).decode()
            self.assertTrue(json.loads(remaining.splitlines()[-1])['ok'])
            response.close()

    def test_streamed_planning_errors_retain_field_links(self):
        response = self.calculate(accept='application/x-ndjson', n_simulations='201')
        events = self.stream_events(response)
        self.assertFalse(events[-1]['ok'])
        self.assertEqual(events[-1]['errors'][0]['field_id'], 'n_simulations')
        self.assertNotIn('html', events[-1])

    def test_upload_and_explicit_choice_errors_remain_json_before_streaming(self):
        response = self.calculate(accept='application/x-ndjson', source_vivo=None)
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.mimetype, 'application/json')
        self.assertFalse(response.get_json()['ok'])
        response = self.calculate(ivivc_form(combined_approach=''), accept='application/x-ndjson')
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.get_json()['errors'][0]['field_id'], 'combined_approach')

    def test_streamed_unexpected_failure_is_logged_and_omits_private_details(self):
        with patch('utilities.design_combined.run_combined_comparison', side_effect=RuntimeError('PRIVATE FAILURE')):
            with self.assertLogs(self.app.logger, level='ERROR'):
                events = self.stream_events(self.calculate(accept='application/x-ndjson'))
        self.assertFalse(events[-1]['ok'])
        self.assertNotIn('PRIVATE FAILURE', json.dumps(events))
        self.assertIn('earlier displayed results', events[-1]['errors'][0]['message'])

    def test_disconnected_response_stops_worker_at_next_observer_call(self):
        from utilities.design_progress import CalculationCancelled
        started, resume, stopped = Event(), Event(), Event()
        cancelled = []

        def calculate(values, *, progress_callback, **arguments):
            started.set()
            try:
                if not resume.wait(5):
                    raise AssertionError('Test did not release calculation.')
                progress_callback(dict(stage='preparing', completed=0, total=None))
            except CalculationCancelled:
                cancelled.append(True)
                raise
            finally:
                stopped.set()

        with patch('utilities.design_combined.run_combined_comparison', side_effect=calculate):
            response = self.calculate(accept='application/x-ndjson', buffered=False)
            self.assertTrue(started.wait(5))
            response.close()
            resume.set()
            self.assertTrue(stopped.wait(5))
        self.assertEqual(cancelled, [True])

    def test_wildcard_accept_and_generation_keep_plain_json(self):
        for accept in ('*/*', 'application/json'):
            with self.subTest(accept=accept):
                response = self.calculate(accept=accept)
                self.assertEqual(response.mimetype, 'application/json')
                self.assertTrue(response.get_json()['ok'])
        response = self.calculate(generated_form(), endpoint='/generate-candidates',
                                  accept='application/x-ndjson')
        self.assertEqual(response.mimetype, 'application/json')
        self.assertTrue(response.get_json()['ok'])

    def test_progress_skips_unavailable_schedules_without_stopping_short(self):
        events = self.stream_events(self.calculate(partly_feasible_form(), source_vitro=VITRO,
                                                   accept='application/x-ndjson'))
        final_progress = [event for event in events if event['type'] == 'progress'][-1]
        self.assertEqual(final_progress['completed'], final_progress['total'])
        self.assertGreater(final_progress['skipped'], 0)
        self.assertEqual(final_progress['requested_total'], final_progress['total'] + final_progress['skipped'])
        self.assertTrue(events[-1]['ok'])

    def generate(self, values=None, **inputs):
        return self.calculate(generated_form() if values is None else values,
                              endpoint='/generate-candidates', **inputs)

    def generation_success(self, response):
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        payload = response.get_json()
        self.assertIs(payload['ok'], True)
        self.assertTrue(payload['html'])
        self.assertFalse(response.headers.getlist('Set-Cookie'))
        for row in payload['schedules']:
            self.assertTrue(np.isfinite(row['times']).all())
            self.assertEqual(len(row['times']), len(set(row['times'])))
        return payload

    @staticmethod
    def copy_ids(html):
        rendered = RenderedResult()
        rendered.feed(html)
        return {attrs['data-copy-generated-candidate'] for tag, attrs in rendered.elements
                if tag == 'button' and 'data-copy-generated-candidate' in attrs}

    def success(self, response):
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        payload = response.get_json()
        self.assertIs(payload['ok'], True)
        self.assertIn('data-combined-result', payload['html'])
        self.assertNotRegex(payload['html'], r'>\s*(?:nan|[-+]?inf(?:inity)?)\s*<')
        self.assertFalse(response.headers.getlist('Set-Cookie'))
        return payload

    def error(self, response, field):
        self.assertEqual(response.status_code, 400, response.get_data(as_text=True))
        payload = response.get_json()
        self.assertIs(payload['ok'], False)
        self.assertNotIn('html', payload)
        self.assertTrue(any(item.get('field_id') == field for item in payload['errors']), payload)

    def test_one_side_calculates_from_current_upload_and_ignores_inactive_files(self):
        with patch('utilities.design_combined.run_combined_comparison',
                   wraps=run_combined_comparison) as calculate:
            payload = self.success(self.calculate(
                source_vitro=b'\xff\x00', existing_vivo=b'\xff\x00',
                profile_vivo=b'\xff\x00', target=b'\xff\x00',
                reference_calibration=b'\xff\x00', reference_target=b'\xff\x00',
                scaling_source=b'\xff\x00', ratios=b'\xff\x00',
                combined_in_vitro_mode='inactive invalid value',
                combined_interval_draws='inactive invalid value',
                cal_approach='inactive invalid value',
            ))
        inputs = calculate.call_args.kwargs
        self.assertEqual(set(inputs), {'in_vivo_source'})
        np.testing.assert_allclose(inputs['in_vivo_source'].value, course().value)
        self.assertIn('Candidate &lt;tag-marker&gt;', payload['html'])
        self.assertNotIn('<tag-marker>', payload['html'])

    def test_fixed_baseline_maps_historical_sd_to_sem_once_and_requires_no_source(self):
        retained = []

        def record(*args, **kwargs):
            result = run_combined_comparison(*args, **kwargs)
            retained.append(result)
            return result

        with patch('utilities.design_combined.run_combined_comparison', side_effect=record) as calculate:
            self.success(self.calculate(form(
                combined_in_vivo_mode='fixed', combined_in_vivo_source='none',
                combined_candidate_0_in_vivo_times='inactive invalid value',
            ), source_vivo=None, existing_vivo=VIVO, **self.mapped(
                'combined-existing-in-vivo-file', uncertainty='mean_sd',
                error_source='constant', error_value='.06',
                count_source='constant', count_value='4')))
        old = calculate.call_args.kwargs['existing_in_vivo']
        np.testing.assert_allclose(old.observation_uncertainty.sigma, .03)
        np.testing.assert_array_equal(old.observation_uncertainty.replicate_counts, [4] * 5)
        result, = retained
        simulated = result.comparison.results[CANDIDATE]
        self.assertIsNone(result.references['in_vivo'])
        self.assertEqual(simulated.sampling_counts['in_vivo'].new_measurements, 0)
        for data in simulated.observations['in_vivo']:
            np.testing.assert_array_equal(data.value, old.value)
            np.testing.assert_allclose(data.observation_uncertainty.sigma, .03)

    def test_combined_upload_roles_use_the_shared_inspect_and_preview_routes(self):
        for role, dataset in DATASETS.items():
            if not role.startswith('combined-'):
                continue
            content = {'sd_profile': PROFILE, 'pair': CALIBRATION,
                       'ratios': RATIOS, 'course': VIVO}[dataset['kind']]
            with self.subTest(role=role):
                response = self.client.post('/data/inspect', data={
                    'dataset_id': role, 'file': self.upload(content, 'current.csv'),
                }, content_type='multipart/form-data')
                self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
                self.assertEqual(response.get_json()['dataset_id'], role)
                self.assertFalse(response.get_json()['requires_sheet'])
                preview = dict(dataset_id=role, file=self.upload(content, 'current.csv'))
                if dataset['kind'] == 'sd_profile':
                    preview.update({role + '__time_column': 'time', role + '__sd_column': 'sd'})
                elif dataset['kind'] == 'pair':
                    preview.update(REFERENCE_MAPPING)
                elif dataset['kind'] == 'ratios':
                    preview.update(RATIO_MAPPING)
                response = self.client.post('/data/preview', data=preview,
                                            content_type='multipart/form-data')
                self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
                self.assertEqual(response.get_json()['dataset_id'], role)

    def test_active_profile_and_independent_target_are_parsed_without_second_sem_division(self):
        with patch('utilities.design_combined.run_combined_comparison',
                   wraps=run_combined_comparison) as calculate:
            self.success(self.calculate(ivivc_form(
                combined_in_vivo_observation_kind='time_profile_sd',
                combined_assess_target='on',
            ), existing_vitro=VITRO, profile_vivo=PROFILE, target=TARGET,
                **self.mapped('combined-target-file', uncertainty='mean_sem',
                    error_source='constant', error_value='.04',
                    count_source='constant', count_value='16'),
                **{'combined-in-vivo-sd-profile-file__time_column': 'time',
                   'combined-in-vivo-sd-profile-file__sd_column': 'sd'}))
        inputs = calculate.call_args.kwargs
        self.assertEqual(inputs['in_vivo_profile'].kind, 'time_profile_sd')
        target = inputs['prediction']
        np.testing.assert_allclose(target.observation_uncertainty.sigma, .04)
        np.testing.assert_array_equal(target.observation_uncertainty.replicate_counts, [16, 16])
        self.assertIsNot(target, inputs['existing_in_vitro'])

    def test_generating_ivivc_uploads_and_model_pair_stay_separate_from_assessment_target(self):
        retained = []

        def record(*args, **kwargs):
            result = run_combined_comparison(*args, **kwargs)
            retained.append(result)
            return result

        mapping = dict(REFERENCE_MAPPING)
        mapping.update({
            'combined-reference-calibration-file__in_vivo__' + key: value
            for key, value in dict(uncertainty='mean_sd', error_source='constant',
                                   error_value='.06', count_source='constant', count_value='9').items()
        })
        mapping.update(self.mapped('combined-reference-target-file', uncertainty='mean_sem',
                                   error_source='constant', error_value='.01',
                                   count_source='constant', count_value='4'))
        mapping.update(self.mapped('combined-target-file', uncertainty='mean_sem',
                                   error_source='constant', error_value='.04',
                                   count_source='constant', count_value='16'))
        with patch('utilities.design_combined.run_combined_comparison', side_effect=record) as calculate:
            self.success(self.calculate(ivivc_form(
                combined_in_vivo_source='ivivc', combined_assess_target='on',
                combined_reference_ivivc_approach='approach2',
                combined_reference_ivivc_in_vitro_model='exponential',
                combined_reference_ivivc_in_vivo_model='exponential_normalized',
                combined_reference_ivivc_method='value_ratio',
                combined_reference_first_time='0', combined_reference_last_time='8',
            ), source_vivo=b'\xff\x00', existing_vitro=VITRO,
                reference_calibration=CALIBRATION, reference_target=VITRO, target=TARGET,
                scaling_source=b'\xff\x00', ratios=b'\xff\x00', **mapping))
        inputs = calculate.call_args.kwargs
        self.assertEqual(set(inputs), {'existing_in_vitro', 'reference_in_vitro',
                                      'reference_in_vivo', 'reference_prediction', 'prediction'})
        np.testing.assert_array_equal(inputs['reference_in_vitro'].time, [0., 2., 4., 6., 8.])
        np.testing.assert_array_equal(inputs['reference_in_vivo'].time, [0., 4., 8., 12., 16.])
        np.testing.assert_allclose(inputs['reference_in_vivo'].observation_uncertainty.sigma, .02)
        np.testing.assert_allclose(inputs['reference_prediction'].observation_uncertainty.sigma, .01)
        np.testing.assert_allclose(inputs['prediction'].observation_uncertainty.sigma, .04)
        self.assertIsNot(inputs['reference_prediction'], inputs['prediction'])
        self.assertIsNot(inputs['reference_in_vitro'], inputs['existing_in_vitro'])
        result, = retained
        source = result.source_details['in_vivo']['reference_source']
        self.assertEqual(source['selection'], 'approach2:exponential|exponential_normalized')
        self.assertEqual(source['method'], 'value_ratio')
        assessment_pair = result.request.ivivc_options['model_pair']
        self.assertEqual(assessment_pair.in_vitro_model, 'exponential_normalized')
        self.assertEqual(assessment_pair.in_vivo_model, 'exponential')
        self.assertEqual(result.request.in_vivo.recovery_model_name, 'exponential_normalized')
        np.testing.assert_array_equal(result.references['in_vivo'].time_grid[[0, -1]], [0., 8.])
        np.testing.assert_array_equal(result.request.ivivc_options['prediction'].time, [1., 3.])
        np.testing.assert_array_equal(
            result.comparison.summaries[CANDIDATE]['ivivc']['prediction']['coordinate'], [1., 3.])

    def test_fixed_scaling_update_routes_future_profile_and_preserves_analyzed_history(self):
        retained = []

        def record(*args, **kwargs):
            result = run_combined_comparison(*args, **kwargs)
            retained.append(result)
            return result

        values = form(
            combined_in_vivo_mode='fixed', combined_in_vivo_source='scaling',
            combined_in_vivo_reference_update='reweight_prior',
            combined_in_vivo_historical_error='future_model',
            combined_in_vivo_observation_kind='time_profile_sd',
            combined_normalization='initial_value',
            combined_reference_scaling_model='exponential_normalized',
            combined_reference_first_time='0', combined_reference_last_time='8',
        )
        with patch('utilities.design_combined.run_combined_comparison', side_effect=record) as calculate:
            self.success(self.calculate(values,
                source_vivo=b'\xff\x00', existing_vivo=csv_text(amplitude=.85),
                scaling_source=csv_text(rate=.2, amplitude=10.), ratios=RATIOS,
                profile_vivo=PROFILE, reference_calibration=b'\xff\x00',
                reference_target=b'\xff\x00', target=b'\xff\x00', **RATIO_MAPPING))
        inputs = calculate.call_args.kwargs
        self.assertEqual(set(inputs), {'existing_in_vivo', 'in_vivo_profile',
                                      'scaling_source', 'distribution'})
        self.assertIsNone(inputs['existing_in_vivo'].observation_uncertainty)
        np.testing.assert_allclose(inputs['scaling_source'].value, 10. * course(rate=.2).value)
        np.testing.assert_array_equal(inputs['distribution'].ratios, [2., 3., 9.])
        np.testing.assert_allclose(inputs['distribution'].weights, [.25, .75, 0.])
        self.assertEqual(inputs['distribution'].source_ids, ('A', 'B', 'Unused'))
        self.assertEqual(inputs['in_vivo_profile'].kind, 'time_profile_sd')
        result, = retained
        old = result.analyzed_existing['in_vivo']
        np.testing.assert_allclose(old.value, .85 * course().value)
        np.testing.assert_allclose(old.observation_uncertainty.sigma, [.02, .02, .02, .04, .04])
        self.assertEqual(old.observation_uncertainty.source, 'future_model_assumption')
        self.assertEqual(old.observation_uncertainty.response_kind, 'individual')
        details = result.source_details['in_vivo']
        self.assertEqual(details['reference_update'], 'reweight_prior')
        np.testing.assert_allclose(details['reference_source']['source_curves'][0]['value'],
                                   course(rate=.2).value)
        prior, updated = details['prior_reference'], result.references['in_vivo']
        np.testing.assert_array_equal(updated.value_draws, prior.value_draws)
        self.assertFalse(np.allclose(updated.draw_weights, prior.draw_weights))
        simulated = result.comparison.results[CANDIDATE]
        self.assertEqual(simulated.sampling_counts['in_vivo'].new_measurements, 0)
        for data in simulated.observations['in_vivo']:
            np.testing.assert_array_equal(data.time, old.time)
            np.testing.assert_array_equal(data.value, old.value)
            np.testing.assert_array_equal(data.observation_uncertainty.sigma,
                                          old.observation_uncertainty.sigma)

    def test_derived_reference_missing_files_and_invalid_active_controls_link_to_current_inputs(self):
        ivivc = form(
            combined_in_vivo_source='ivivc',
            combined_reference_ivivc_approach='approach2',
            combined_reference_ivivc_in_vitro_model='exponential',
            combined_reference_ivivc_in_vivo_model='exponential_normalized',
            combined_reference_ivivc_method='value_ratio',
            combined_reference_first_time='0', combined_reference_last_time='8',
        )
        scaling = form(
            combined_in_vivo_source='scaling',
            combined_reference_scaling_model='exponential_normalized',
            combined_reference_first_time='0', combined_reference_last_time='8',
        )
        for values, uploads, field in (
            (ivivc, {}, 'combined-reference-calibration-file'),
            (ivivc, {'reference_calibration': CALIBRATION}, 'combined-reference-target-file'),
            (scaling, {}, 'combined-scaling-source-file'),
            (scaling, {'scaling_source': VITRO}, 'combined-time-scale-file'),
        ):
            with self.subTest(field=field):
                self.error(self.calculate(values, **uploads, **REFERENCE_MAPPING), field)
        self.error(self.calculate(ivivc,
            reference_calibration=CALIBRATION, reference_target=VITRO,
            combined_reference_ivivc_method='unsupported', **REFERENCE_MAPPING),
            'combined_reference_ivivc_method')
        self.error(self.calculate(ivivc,
            reference_calibration=CALIBRATION, reference_target=VITRO,
            **{**REFERENCE_MAPPING,
               'combined-reference-calibration-file__in_vivo__response_column': 'missing'}),
            'combined-reference-calibration-file__in_vivo__response_column')
        self.error(self.calculate(scaling, scaling_source=VITRO, ratios=RATIOS,
            **{**RATIO_MAPPING, 'combined-time-scale-file__ratio_column': 'missing'}),
            'combined-time-scale-file__ratio_column')
        self.error(self.calculate(scaling, scaling_source=VITRO, ratios=RATIOS,
            existing_vivo=VIVO, combined_in_vivo_mode='fixed',
            combined_in_vivo_reference_update='reweight_prior',
            combined_in_vivo_historical_error='future_model',
            combined_in_vivo_observation_kind='time_profile_sd', **RATIO_MAPPING),
            'combined-in-vivo-sd-profile-file')

    def test_missing_files_and_invalid_current_mapping_link_to_combined_controls(self):
        self.error(self.calculate(source_vivo=None), 'combined-in-vivo-source-file')
        self.error(self.calculate(combined_in_vivo_mode='additions'),
                   'combined-existing-in-vivo-file')
        self.error(self.calculate(combined_in_vivo_observation_kind='time_profile_sd'),
                   'combined-in-vivo-sd-profile-file')
        with patch('utilities.design_combined.run_combined_comparison') as calculate:
            self.error(self.calculate(**self.mapped(
                'combined-in-vivo-source-file', response_column='absent-column')),
                'combined-in-vivo-source-file__profile__response_column')
            calculate.assert_not_called()

    def test_no_outcome_and_empty_prospective_schedule_return_actionable_errors(self):
        self.error(self.calculate(combined_recover_in_vivo=''), 'combined-assessments')
        self.error(self.calculate(combined_candidate_0_in_vivo_times=''),
                   'combined_candidate_0_in_vivo_times')
        self.error(self.calculate(combined_candidate_6_name='Seventh'), 'combined-candidates')

    def test_generation_endpoint_needs_only_the_generated_environments_inputs(self):
        values = generated_form(
            combined_recover_in_vivo='', combined_ivivc='on',
            combined_in_vitro_mode='prospective', combined_in_vitro_source='file',
            combined_in_vitro_observation_kind='time_profile_sd',
            combined_candidate_0_in_vitro_kind='manual',
            combined_candidate_0_in_vitro_times='0,2,4,8',
            combined_candidate_0_in_vitro_replicates='2',
            combined_approach='unused invalid value', combined_method='unused invalid value',
            combined_relationship='', combined_assess_target='on',
            combined_evaluation_times='not times', combined_interval_draws='not a count',
            n_simulations='not a count',
        )
        with patch('utilities.design_combined.run_combined_generation',
                   wraps=run_combined_generation) as generate, \
                patch('utilities.design_combined.compare_combined_designs') as compare:
            payload = self.generation_success(self.generate(values,
                source_vitro=b'\xff\x00', existing_vitro=b'\xff\x00',
                profile_vitro=b'\xff\x00', target=b'\xff\x00',
                reference_calibration=b'\xff\x00', reference_target=b'\xff\x00',
                scaling_source=b'\xff\x00', ratios=b'\xff\x00'))
        compare.assert_not_called()
        self.assertEqual(set(generate.call_args.kwargs), {'in_vivo_source'})
        row, = payload['schedules']
        self.assertEqual((row['candidate_index'], row['side']), (0, 'in_vivo'))
        self.assertEqual(len(row['times']), 3)
        self.assertIn('Candidate &lt;tag-marker&gt;', payload['html'])
        self.assertNotIn('<tag-marker>', payload['html'])
        self.assertEqual(self.copy_ids(payload['html']), {row['variant_id']})

    def test_generation_uses_the_current_request_upload_and_mapping_without_state(self):
        first = self.generation_success(self.generate())
        second = self.generation_success(self.generate())
        self.assertEqual(first, second)
        self.error(self.generate(source_vivo=None), 'combined-in-vivo-source-file')
        with patch('utilities.design_combined.run_combined_generation') as generate:
            self.error(self.generate(**self.mapped(
                'combined-in-vivo-source-file', response_column='missing-column')),
                'combined-in-vivo-source-file__profile__response_column')
        generate.assert_not_called()

    def test_generation_reads_the_selected_derived_reference_and_ignores_assessment_uploads(self):
        for source in ('ivivc', 'scaling'):
            with self.subTest(source=source):
                values = source_form(source, **generated_form(combined_in_vivo_source=source,
                    combined_ivivc='on', combined_assess_target='on',
                    combined_in_vitro_mode='fixed', combined_in_vitro_source='none'))
                uploads = dict(
                    source_vivo=b'\xff\x00', existing_vitro=b'\xff\x00', target=b'\xff\x00',
                    reference_calibration=CALIBRATION if source == 'ivivc' else b'\xff\x00',
                    reference_target=VITRO if source == 'ivivc' else b'\xff\x00',
                    scaling_source=VITRO if source == 'scaling' else b'\xff\x00',
                    ratios=RATIOS if source == 'scaling' else b'\xff\x00',
                )
                with patch('utilities.design_combined.run_combined_generation',
                           wraps=run_combined_generation) as generate:
                    payload = self.generation_success(self.generate(
                        values, **uploads, **REFERENCE_MAPPING, **RATIO_MAPPING))
                expected = ({'reference_in_vitro', 'reference_in_vivo', 'reference_prediction'}
                            if source == 'ivivc' else {'scaling_source', 'distribution'})
                self.assertEqual(set(generate.call_args.kwargs), expected)
                self.assertEqual(len(payload['schedules']), 1)
                self.assertEqual(len(payload['schedules'][0]['times']), 3)

    def test_copy_payload_excludes_a_whole_candidate_if_either_generated_side_fails(self):
        payload = self.generation_success(self.generate(partly_feasible_form(), source_vitro=VITRO))
        self.assertEqual({(row['candidate_index'], row['side']) for row in payload['schedules']},
                         {(1, 'in_vitro'), (1, 'in_vivo')})
        self.assertEqual(self.copy_ids(payload['html']),
                         {row['variant_id'] for row in payload['schedules']})
        self.assertIn('Candidate &lt;tag-marker&gt;', payload['html'])
        self.assertIn('infeasible', payload['html'].lower())

    def test_all_failed_generation_is_a_reviewable_result_with_no_copyable_schedule(self):
        values = generated_form(combined_candidate_0_in_vivo_number_of_times='1',
                                **timing_window())
        payload = self.generation_success(self.generate(values))
        self.assertEqual(payload['schedules'], [])
        self.assertNotIn('data-copy-generated-candidate=', payload['html'])
        self.assertIn('infeasible', payload['html'].lower())
        compared = self.success(self.calculate(values))
        self.assertIn('Candidate &lt;tag-marker&gt;', compared['html'])
        self.assertIn('infeasible', compared['html'].lower())

    def test_generation_validation_links_to_combined_schedule_and_precision_controls(self):
        self.error(self.generate(form()), 'combined-candidates')
        self.error(self.generate(combined_candidate_0_in_vivo_number_of_times='31'),
                   'combined_candidate_0_in_vivo_number_of_times')
        self.error(self.generate(combined_candidate_0_in_vivo_replicates='21'),
                   'combined_candidate_0_in_vivo_replicates')
        self.error(self.generate(combined_in_vivo_observation_kind='time_profile_sd'),
                   'combined-in-vivo-sd-profile-file')
        self.error(self.generate(combined_in_vivo_mode='additions',
                                existing_vivo='time,response\n0,1\n2,.82\n'),
                   'combined_in_vivo_historical_error')

    def test_allowed_counts_above_20_return_infeasible_previews_when_the_grid_is_too_small(self):
        for count in (21, 30):
            with self.subTest(count=count):
                payload = self.generation_success(self.generate(
                    combined_candidate_0_in_vivo_number_of_times=str(count),
                    combined_candidate_0_in_vivo_replicates='20'))
                variant, = payload['candidate_manifest']['variants'].values()
                self.assertEqual(variant['allocation']['in_vivo'], dict(number_of_times=count, replicates=20))
                self.assertEqual(payload['schedules'], [])
                self.assertIn('infeasible', payload['html'].lower())

    def test_generated_sweep_payload_preserves_full_combination_identity_without_companion_uploads(self):
        retained = []

        def record(*args, **kwargs):
            result = run_combined_generation(*args, **kwargs)
            retained.append(result)
            return result

        values = generated_form(
            combined_recover_in_vitro='on', combined_in_vitro_mode='prospective',
            combined_in_vitro_source='file', combined_in_vitro_model='unused invalid model',
            combined_in_vitro_observation_kind='time_profile_sd',
            combined_candidate_0_in_vitro_kind='manual', combined_candidate_0_in_vitro_times='0,2,4,8',
            combined_candidate_0_in_vitro_replicates='2,5',
            combined_candidate_0_in_vivo_replicates='1,3',
            combined_candidate_0_replicate_combinations='all', n_simulations='unused invalid count')
        with patch('utilities.design_combined.run_combined_generation', side_effect=record) as generate:
            payload = self.generation_success(self.generate(
                values, source_vitro=b'\xff\x00', profile_vitro=b'\xff\x00', target=b'\xff\x00'))
        self.assertEqual(set(generate.call_args.kwargs), {'in_vivo_source'})
        result, = retained
        variants = result.settings['candidate_manifest']['variants']
        self.assertEqual(len(payload['schedules']), 4)
        self.assertEqual({row['candidate_name'] for row in payload['schedules']}, set(variants))
        self.assertEqual(self.copy_ids(payload['html']), {row['variant_id'] for row in variants.values()})
        for row in payload['schedules']:
            variant = variants[row['candidate_name']]
            self.assertEqual(row['variant_id'], variant['variant_id'])
            self.assertEqual(row['replicate_counts'], variant['replicate_counts'])
            self.assertTrue(row['is_sweep'])
            self.assertEqual((row['candidate_index'], row['side']), (0, 'in_vivo'))
            np.testing.assert_array_equal(row['times'], result.designs[row['candidate_name']].in_vivo_times)

    def test_sweep_calculation_and_validation_use_expanded_workload_and_current_counts(self):
        retained = []

        def record(*args, **kwargs):
            result = run_combined_comparison(*args, **kwargs)
            retained.append(result)
            return result

        with patch('utilities.design_combined.run_combined_comparison', side_effect=record):
            payload = self.success(self.calculate(combined_candidate_0_in_vivo_replicates='2,4'))
        result, = retained
        self.assertEqual(result.settings['requested_candidate_count'], 2)
        self.assertEqual({design.in_vivo_observation_model.replicates_per_time
                          for design in result.designs.values()}, {2, 4})
        for name in result.designs:
            self.assertIn(name.replace('<', '&lt;').replace('>', '&gt;'), payload['html'])
        self.error(self.calculate(combined_candidate_0_in_vivo_replicates='2,1.5'),
                   'combined_candidate_0_in_vivo_replicates')
        with patch('utilities.design_combined.prepare_combined_environments',
                   side_effect=AssertionError('An oversized expanded request must fail before fitting')):
            self.error(self.calculate(ivivc_form(), existing_vitro=VITRO,
                combined_candidate_0_in_vivo_replicates='1,2,3,4,5,6',
                combined_candidate_1_name='Second specification',
                combined_candidate_1_in_vivo_times='0,4,8',
                combined_candidate_1_in_vivo_replicates='1,2,3,4,5,6', n_simulations='200',
                combined_interval_draws='500',
                combined_evaluation_times=','.join(str(value) for value in range(100))), 'combined_interval_draws')

    def test_systematic_requests_serialize_the_same_allocations_in_preview_and_calculation(self):
        values = {key: value for key, value in generated_form(
            combined_sweep_enabled='on', combined_sweep_number_of_times='3',
            combined_sweep_replicates='1,2').items()
            if not key.startswith('combined_candidate_')}
        preview = self.generation_success(self.generate(values))
        manifest = preview['candidate_manifest']
        self.assertEqual(manifest['candidate_count'], 2)
        self.assertEqual(preview['workload']['candidate_simulations'], 0)
        self.assertEqual(set(self.copy_ids(preview['html'])),
                         {variant['variant_id'] for variant in manifest['variants'].values()})
        self.assertEqual(len(preview['schedules']), 2)
        for row in preview['schedules']:
            variant = manifest['variants'][row['candidate_name']]
            self.assertEqual(row['origin'], 'systematic')
            self.assertEqual(row['variant_id'], variant['variant_id'])
            self.assertEqual(row['allocation'], variant['allocation'])
            self.assertEqual(row['shared_coordinates'], variant['shared_coordinates'])
        retained = []

        def record(*args, **kwargs):
            result = run_combined_comparison(*args, **kwargs)
            retained.append(result)
            return result

        with patch('utilities.design_combined.run_combined_comparison', side_effect=record):
            self.success(self.calculate(values))
        result, = retained
        self.assertEqual(result.settings['candidate_manifest'], manifest)
        self.assertEqual(result.settings['workload']['candidate_simulations'], 4)
        self.assertEqual(set(result.designs), set(manifest['variants']))


if __name__ == '__main__':
    unittest.main()
