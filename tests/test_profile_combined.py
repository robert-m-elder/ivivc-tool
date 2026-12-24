"""Small profiler checks; no benchmark, large sweep or logistic simulation run."""
from __future__ import annotations

import io
import importlib
import importlib.util
import json
from pathlib import Path
import pstats
import sys
import tempfile
from threading import Event
from types import ModuleType
import unittest
from unittest.mock import patch

from tools.profile_app import ACTIVE, Timings, timed
from tools.profile_combined import (
    RUN, TARGETS, ProfileRequests, ProfileRun, install_timers, profiled_progress_class,
)
from utilities.design_progress import CalculationProgress


ENVIRON = {'REQUEST_METHOD': 'POST', 'PATH_INFO': '/calculate'}


def metadata(directory):
    return json.loads(next(Path(directory).glob('*.json')).read_text(encoding='utf-8'))


class CombinedProfileTests(unittest.TestCase):
    def test_production_timer_bindings_exist(self):
        for module_name, names in TARGETS.items():
            if module_name == 'design_app' and importlib.util.find_spec('flask') is None:
                continue
            module = importlib.import_module(module_name)
            for name in names:
                with self.subTest(module=module_name, name=name):
                    self.assertTrue(callable(getattr(module, name)))

    def test_aliases_are_wrapped_once_and_restored(self):
        source, alias = ModuleType('utilities.profile_fixture'), ModuleType('study_design_core.profile_fixture')
        result = object()
        original = lambda **kwargs: result
        source.work = alias.work = original
        with patch.dict(sys.modules, {source.__name__: source, alias.__name__: alias}):
            restore = install_timers({source.__name__: ('work',)})
            try:
                self.assertIs(source.work, alias.work)
                timings = Timings()
                token = ACTIVE.set(timings)
                try:
                    self.assertIs(alias.work(model_name='logistic'), result)
                finally:
                    ACTIVE.reset(token)
                self.assertEqual(timings.records()[0]['calls'], 1)
            finally:
                restore()
            self.assertIs(source.work, original)
            self.assertIs(alias.work, original)

    def test_non_calculation_requests_are_not_profiled_or_buffered(self):
        result = [b'preview']
        with tempfile.TemporaryDirectory() as directory:
            middleware = ProfileRequests(lambda *args: result, directory)
            for method, path in [('GET', '/'), ('POST', '/data/preview'), ('POST', '/generate-candidates')]:
                self.assertIs(middleware({'REQUEST_METHOD': method, 'PATH_INFO': path}, lambda *args: None), result)
            self.assertFalse(list(Path(directory).iterdir()))

    def test_json_and_streaming_bodies_are_preserved_with_no_network_wait_in_timers(self):
        for detailed in (False, True):
            with self.subTest(detailed=detailed), tempfile.TemporaryDirectory() as directory:
                closed = []
                def body():
                    try:
                        yield b'{"type":"progress"}\n'
                        timed(lambda: None, 'presentation')()
                        yield b'{"type":"result","ok":true}\n'
                    finally:
                        closed.append(True)
                def application(environ, start_response):
                    timed(lambda **kwargs: None, 'import')(model_name='logistic')
                    start_response('200 OK', [('Content-Type', 'application/x-ndjson')])
                    return body()
                middleware = ProfileRequests(application, directory, detailed=detailed, label='local-case')
                with patch('sys.stdout', new=io.StringIO()):
                    response = middleware(ENVIRON, lambda *args: None)
                    self.assertEqual(next(response), b'{"type":"progress"}\n')
                    self.assertFalse(list(Path(directory).iterdir()))
                    self.assertEqual(list(response), [b'{"type":"result","ok":true}\n'])
                self.assertEqual(closed, [True])
                report = metadata(directory)
                self.assertEqual(report['label'], 'local-case')
                self.assertEqual(report['status'], '200 OK')
                self.assertTrue(report['response_completed'])
                self.assertGreaterEqual(report['elapsed_seconds'], report['server_seconds'])
                csv = next(Path(directory).glob('*.csv')).read_text()
                self.assertIn('presentation', csv)
                self.assertIn('import', csv)
                self.assertEqual(bool(list(Path(directory).glob('*.prof'))), detailed)
                self.assertIsNone(RUN.get())
                self.assertIsNone(ACTIVE.get())

    def test_worker_function_statistics_and_presentation_are_both_recorded(self):
        started, finish = Event(), Event()
        channels = []
        Progress = profiled_progress_class(CalculationProgress)

        def worker_marker():
            return sum(range(50))
        measured = timed(worker_marker, 'IVIVC fitting')
        def calculate(report):
            started.set()
            if not finish.wait(5):
                raise AssertionError('Test did not release worker.')
            measured()
            return 'complete'
        def application(environ, start_response):
            channel = Progress(calculate, interval=0)
            channels.append(channel)
            start_response('200 OK', [('Content-Type', 'application/x-ndjson')])
            def body():
                for kind, value in channel.events():
                    if kind == 'result':
                        timed(lambda: None, 'presentation')()
                    yield (kind + '\n').encode()
            return body()

        with tempfile.TemporaryDirectory() as directory, patch('sys.stdout', new=io.StringIO()):
            response = ProfileRequests(application, directory, detailed=True)(ENVIRON, lambda *args: None)
            try:
                self.assertEqual(next(response), b'progress\n')
                self.assertTrue(started.wait(5))
                self.assertFalse(list(Path(directory).iterdir()))
                finish.set()
                self.assertEqual(list(response), [b'result\n'])
            finally:
                finish.set()
                response.close()
                if channels: channels[0].thread.join(5)
            csv = next(Path(directory).glob('*.csv')).read_text()
            self.assertIn('IVIVC fitting', csv)
            self.assertIn('presentation', csv)
            stats = pstats.Stats(str(next(Path(directory).glob('*.prof'))))
            self.assertTrue(any(key[2] == 'worker_marker' for key in stats.stats))
            self.assertIsNone(RUN.get())
            self.assertIsNone(ACTIVE.get())

    def test_disconnect_defers_report_until_the_worker_stops(self):
        started, resume = Event(), Event()
        channels = []
        Progress = profiled_progress_class(CalculationProgress)
        def calculate(report):
            started.set()
            if not resume.wait(5):
                raise AssertionError('Test did not release worker.')
            timed(lambda: None, 'finished in-flight work')()
            report(dict(stage='preparing', completed=0, total=None))
        def application(environ, start_response):
            channel = Progress(calculate)
            channels.append(channel)
            start_response('200 OK', [])
            def body():
                for event in channel.events():
                    yield b'progress\n'
            return body()
        with tempfile.TemporaryDirectory() as directory, patch('sys.stdout', new=io.StringIO()):
            response = ProfileRequests(application, directory, detailed=True)(ENVIRON, lambda *args: None)
            try:
                next(response)
                self.assertTrue(started.wait(5))
                response.close()
                self.assertFalse(list(Path(directory).iterdir()))
            finally:
                resume.set()
                if channels: channels[0].thread.join(5)
            self.assertFalse(channels[0].thread.is_alive())
            self.assertFalse(metadata(directory)['response_completed'])
            self.assertIn('finished in-flight work', next(Path(directory).glob('*.csv')).read_text())
            self.assertEqual(len(list(Path(directory).glob('*.json'))), 1)

    def test_errors_and_output_write_failures_do_not_change_the_response(self):
        failure = ValueError('test failure')
        def application(environ, start_response):
            raise failure
        with tempfile.TemporaryDirectory() as directory, patch('sys.stdout', new=io.StringIO()):
            response = ProfileRequests(application, directory, detailed=True)(ENVIRON, lambda *args: None)
            with self.assertRaises(ValueError) as caught:
                list(response)
            self.assertIs(caught.exception, failure)
            self.assertFalse(metadata(directory)['response_completed'])
            self.assertIsNone(ACTIVE.get())
            self.assertIsNone(RUN.get())
        def success(environ, start_response):
            start_response('200 OK', [])
            return [b'result']
        with tempfile.TemporaryDirectory() as directory, patch('sys.stdout', new=io.StringIO()), \
                patch('sys.stderr', new=io.StringIO()), \
                patch('tools.profile_combined.save_profile', side_effect=OSError('disk full')):
            self.assertEqual(list(ProfileRequests(success, directory)(ENVIRON, lambda *args: None)), [b'result'])

    def test_inability_to_enable_detailed_profiling_keeps_coarse_results(self):
        profiler = unittest.mock.Mock()
        profiler.enable.side_effect = ValueError('another profiling tool is active')
        def application(environ, start_response):
            timed(lambda: None, 'calculation')()
            start_response('200 OK', [])
            return [b'result']
        with tempfile.TemporaryDirectory() as directory, patch('sys.stdout', new=io.StringIO()), \
                patch('sys.stderr', new=io.StringIO()), \
                patch('tools.profile_combined.cProfile.Profile', return_value=profiler):
            profiler.getstats.return_value = []
            result = list(ProfileRequests(application, directory, detailed=True)(ENVIRON, lambda *args: None))
            self.assertEqual(result, [b'result'])
            self.assertIn('calculation', next(Path(directory).glob('*.csv')).read_text())
            self.assertEqual(metadata(directory)['cprofile_error'], 'ValueError')
            self.assertFalse(list(Path(directory).glob('*.prof')))
            self.assertIsNone(ACTIVE.get())
            self.assertIsNone(RUN.get())

    def test_two_study_backend_smoke_preserves_results_and_records_counts_without_data(self):
        import numpy as np
        from utilities import design_combined
        from test_design_combined import CANDIDATE, course, form

        baseline = design_combined.run_combined_comparison(form(), in_vivo_source=course())
        targets = {
            'utilities.design_combined': ('run_combined_comparison', '_prepare_combined_candidates'),
            'study_design_core.curve_recovery': ('assess_curve_recovery',),
            'study_design_core.fitting': ('fit_model_once',),
            'utilities.evaluation': ('auto_grid_search',),
        }
        restore = install_timers(targets)
        try:
            with tempfile.TemporaryDirectory() as directory, patch('sys.stdout', new=io.StringIO()):
                run = ProfileRun(directory)
                observed = run.main_call(lambda: design_combined.run_combined_comparison(
                    form(), in_vivo_source=course()))
                run.response_closed()
                np.testing.assert_equal(baseline.comparison.summaries, observed.comparison.summaries)
                report = metadata(directory)
                self.assertEqual(report['assessed_candidate_count'], 1)
                self.assertEqual(report['settings']['n_simulations'], 2)
                self.assertEqual(report['last_progress']['completed'], 2)
                self.assertNotIn(CANDIDATE, json.dumps(report))
                self.assertIn('assess_curve_recovery[in_vivo]', next(Path(directory).glob('*.csv')).read_text())
        finally:
            restore()

    def test_small_approach1_run_keeps_ivivc_results_and_records_fitting_and_intervals(self):
        import numpy as np
        from utilities import design_combined
        from test_design_combined import course, ivivc_form

        values = ivivc_form(combined_approach='approach1', combined_model='linear',
            combined_method='time_mapping', combined_interval_draws='2')
        inputs = dict(in_vivo_source=course(), existing_in_vitro=course(rate=.2))
        baseline = design_combined.run_combined_comparison(values, **inputs)
        targets = {name: names for name, names in TARGETS.items() if name != 'design_app'}
        restore = install_timers(targets)
        try:
            with tempfile.TemporaryDirectory() as directory, patch('sys.stdout', new=io.StringIO()):
                run = ProfileRun(directory, detailed=True)
                observed = run.main_call(lambda: design_combined.run_combined_comparison(values, **inputs))
                run.response_closed()
                np.testing.assert_equal(baseline.comparison.summaries, observed.comparison.summaries)
                report = metadata(directory)
                self.assertEqual(report['calculation_status'], 'completed')
                self.assertEqual(report['settings']['approach_id'], 'approach1')
                self.assertFalse(report['settings']['ivivc_random_initialization'])
                self.assertEqual(report['settings']['ivivc_random_starts'], 0)
                self.assertEqual(report['last_progress']['completed'], 2)
                csv = next(Path(directory).glob('*.csv')).read_text()
                self.assertIn('ivivc_core.api.fit_ivivc', csv)
                self.assertIn('ivivc_core.intervals.curve_parameter_intervals', csv)
                self.assertTrue(list(Path(directory).glob('*.prof')))
        finally:
            restore()


@unittest.skipIf(importlib.util.find_spec('flask') is None, 'Requires the real Flask web environment.')
class CombinedProfilerHTTPTests(unittest.TestCase):
    def test_existing_upload_and_calculate_routes_work_in_json_and_stream_modes(self):
        from design_app import create_app
        from test_design_combined import form
        from test_design_combined_routes import VIVO

        for accept in ('application/json', 'application/x-ndjson'):
            with self.subTest(accept=accept), tempfile.TemporaryDirectory() as directory, \
                    patch('sys.stdout', new=io.StringIO()):
                restore = install_timers()
                try:
                    app = create_app({'TESTING': True})
                    app.wsgi_app = ProfileRequests(app.wsgi_app, directory, detailed=True)
                    data = dict(form(), combined_in_vivo_source_file=(io.BytesIO(VIVO.encode()), 'source.csv'))
                    response = app.test_client().post('/calculate', data=data, headers={'Accept': accept}, buffered=True)
                    self.assertEqual(response.status_code, 200)
                    if accept == 'application/json':
                        payload = response.get_json()
                    else:
                        payload = json.loads(response.get_data(as_text=True).splitlines()[-1])
                    response.close()
                    self.assertTrue(payload['ok'])
                    self.assertTrue(payload['html'])
                    self.assertEqual(metadata(directory)['calculation_status'], 'completed')
                    self.assertEqual(metadata(directory)['assessed_candidate_count'], 1)
                    self.assertTrue(list(Path(directory).glob('*.prof')))
                finally:
                    restore()


if __name__ == '__main__':
    unittest.main()
