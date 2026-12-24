"""Opt-in profiler for calculations submitted through the design app's own UI.

From the project root: python tools/profile_combined.py
Use --cprofile for detailed function statistics, including the calculation worker.
No calculation is run until you submit one in the browser.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from contextvars import ContextVar
import cProfile
import csv
from datetime import datetime, timezone
from functools import wraps
import importlib
from importlib.metadata import PackageNotFoundError, version
import io
import json
from pathlib import Path
import platform
import pstats
import sys
from threading import Lock
from time import perf_counter
from uuid import uuid4


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.profile_app import ACTIVE, Timings, timed


RUN = ContextVar('combined_profile_run', default=None)
ASSESSMENT = ContextVar('combined_profile_assessment', default='')
TARGETS = {
    'utilities.design_data': (
        'read_upload', 'interpret_time_course', 'interpret_sd_profile', 'interpret_time_scales',
    ),
    'utilities.design_combined': ('run_combined_comparison', '_prepare_combined_candidates'),
    'utilities.design_combined_references': ('prepare_combined_environments',),
    'utilities.design_combined_schedules': ('generate_combined_schedules',),
    'study_design_core.combined_simulation': (
        'compare_combined_designs', '_candidate_observations', '_assess_candidate_ivivc',
    ),
    'study_design_core.curve_recovery': ('assess_curve_recovery', 'summarize_curve_recovery'),
    'study_design_core.fitting': ('fit_model_once',),
    'study_design_core.calibration_assessment': ('assess_ivivc_calibration',),
    'study_design_core.calibration_performance': (
        '_finish_calibration_simulation', 'summarize_calibration_simulation',
    ),
    'ivivc_core.preprocessing': ('prepare_ivivc_data',),
    'ivivc_core.api': ('fit_ivivc', 'predict_in_vivo'),
    'ivivc_core.fitting': ('fit_profile',),
    'ivivc_core.intervals': ('curve_parameter_intervals',),
    'utilities.evaluation': (
        'auto_grid_search', 'cross_validation_curve_fit', 'calculate_tau_with_uncertainty',
    ),
    'utilities.design_combined_results': ('present_combined_result',),
    'design_app': ('render_template',),
}
SETTING_KEYS = (
    'n_simulations', 'reference_draws', 'interval_draws', 'random_seed',
    'approach_id', 'method', 'model_name', 'model_pair', 'interpolation',
    'ivivc_random_initialization', 'ivivc_random_starts',
    'relationship', 'assess_target', 'recover_in_vitro', 'recover_in_vivo',
    'recovery_models', 'generation_models', 'active_sides', 'modes', 'sources',
    'requested_candidate_count', 'workload',
)


def _merged_timings(groups):
    merged = Timings()
    for group in groups:
        for record in group.records():
            row = merged.rows[record['path'], record['model']]
            for key in ('calls', 'inclusive_seconds', 'exclusive_seconds', 'exceptions'):
                row[key] += record[key]
            row['max_seconds'] = max(row['max_seconds'], record['max_seconds'])
    return merged


def save_profile(directory, metadata, timings, profiles):
    """Save aggregate timings only, never result objects or uploaded observations."""
    prefix = Path(directory) / metadata['request_id']
    records = timings.records()
    with prefix.with_suffix('.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=(
            'path', 'model', 'calls', 'inclusive_seconds', 'exclusive_seconds',
            'max_seconds', 'exceptions',
        ))
        writer.writeheader()
        writer.writerows(records)
    prefix.with_suffix('.json').write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    text = io.StringIO()
    text.write(f"Combined calculation: {metadata['request_id']}\n")
    text.write(f"Label: {metadata['label']}\n")
    text.write(f"HTTP status: {metadata['status']}; response: {metadata['response_bytes']} bytes\n")
    text.write(f"Server-active time: {metadata['server_seconds']:.3f} s\n")
    text.write(f"Calculation status: {metadata.get('calculation_status', 'not reached')}\n\n")
    text.write('Coarse timers, ordered by inclusive time:\n')
    text.write('Nested totals overlap. Exclusive time subtracts other timed calls only.\n')
    for row in records:
        text.write(f"{row['inclusive_seconds']:10.3f} s inclusive  "
                   f"{row['exclusive_seconds']:10.3f} s exclusive  "
                   f"{row['calls']:6d} calls  {row['exceptions']:3d} exceptions  "
                   f"{row['model'] or '-'}  {row['path']}\n")
    if profiles:
        stats = pstats.Stats(*profiles, stream=text)
        stats.dump_stats(str(prefix.with_suffix('.prof')))
        text.write('\nDetailed profiles merge request and worker threads. Waits overlap work.\n')
        text.write('Top 40 functions by cumulative time:\n')
        stats.strip_dirs().sort_stats('cumulative').print_stats(40)
        text.write('\nTop 40 functions by self time:\n')
        stats.sort_stats('tottime').print_stats(40)
        text.write('\nCallers of fitting, propagation, integration and inverse searches:\n')
        stats.print_callers(r'(auto_grid_search|curve_fit|evaluate_curve_draws|evaluate_tau|inverse_response_times)')
    prefix.with_suffix('.txt').write_text(text.getvalue(), encoding='utf-8')
    print(f"\n[combined profile] {metadata['request_id']}: "
          f"{metadata['server_seconds']:.3f} s server-active, "
          f"{metadata.get('calculation_status', 'calculation not reached')}", flush=True)
    for row in records[:12]:
        print(f"  {row['inclusive_seconds']:9.3f} s  {row['calls']:5d} calls  "
              f"{row['model'] or '-':24s} {row['path'].rsplit(' > ', 1)[-1]}", flush=True)
    print(f'  Nested totals overlap. Saved: {prefix}.*\n', flush=True)


class ProfileRun:
    """Separate thread stacks/profilers, joined only after the request is closed."""

    def __init__(self, directory, *, detailed=False, label=''):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.detailed = detailed
        self.lock = Lock()
        self.timings = Timings()
        self.profiler = cProfile.Profile() if detailed else None
        self.main_profile_enabled = False
        self.groups = [self.timings]
        self.profiles = [self.profiler] if detailed else []
        self.workers = 0
        self.closed = self.saved = False
        self.started = perf_counter()
        self.metadata = dict(
            request_id=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid4().hex[:8],
            label=label, method='POST', path='/calculate', status='exception',
            response_bytes=0, response_completed=False, server_seconds=0., cprofile=detailed,
            python=platform.python_version(), platform=platform.platform(),
        )
        self.metadata['packages'] = {}
        for name in ('Flask', 'numpy', 'scipy', 'pandas', 'plotly'):
            try:
                self.metadata['packages'][name] = version(name)
            except PackageNotFoundError:
                pass

    @contextmanager
    def scope(self, timings, profiler):
        run_token, timing_token = RUN.set(self), ACTIVE.set(timings)
        enabled = False
        try:
            if profiler is not None:
                enabled = self.enable_profile(profiler)
            yield
        finally:
            if enabled:
                profiler.disable()
            ACTIVE.reset(timing_token)
            RUN.reset(run_token)

    def main_call(self, function, *args):
        started = perf_counter()
        try:
            with self.scope(self.timings, None):
                self.resume_main_profile()
                try:
                    return function(*args)
                finally:
                    self.pause_main_profile()
        finally:
            self.metadata['server_seconds'] += perf_counter() - started

    def enable_profile(self, profiler):
        try:
            profiler.enable()
            return True
        except (ValueError, RuntimeError) as error:
            self.metadata['cprofile_error'] = type(error).__name__
            print('[combined profile] Detailed profiler unavailable; keeping coarse timers.',
                  file=sys.stderr, flush=True)
            return False

    def pause_main_profile(self):
        if self.main_profile_enabled:
            self.profiler.disable()
            self.main_profile_enabled = False

    def resume_main_profile(self):
        if self.profiler is not None and not self.main_profile_enabled and not self.workers:
            self.main_profile_enabled = self.enable_profile(self.profiler)

    def worker_started(self):
        # Some Python versions allow only one active cProfile object. Hand off
        # explicitly before the worker starts; coarse request timers stay live.
        self.pause_main_profile()
        with self.lock:
            self.workers += 1

    def worker_finished(self, timings=None, profiler=None):
        with self.lock:
            if timings is not None:
                self.groups.append(timings)
            if profiler is not None:
                self.profiles.append(profiler)
            self.workers -= 1
        self.maybe_save()

    def response_closed(self):
        with self.lock:
            self.metadata['elapsed_seconds'] = perf_counter() - self.started
            self.closed = True
        self.maybe_save()

    def maybe_save(self):
        with self.lock:
            if not self.closed or self.workers or self.saved:
                return
            self.saved = True
        try:
            profiles = [profile for profile in self.profiles if profile.getstats()]
            save_profile(self.directory, dict(self.metadata), _merged_timings(self.groups), profiles)
        except Exception as error:
            # Diagnostics must never replace a successful response or its error.
            print(f'[combined profile] Could not save timings: {error}', file=sys.stderr, flush=True)


def _calculation(function, label):
    measured = timed(function, label)

    @wraps(function)
    def wrapper(form, **kwargs):
        run = RUN.get()
        if run is None:
            return function(form, **kwargs)
        observer = kwargs.get('progress_callback')
        token = ASSESSMENT.set('')

        def progress(event):
            ASSESSMENT.set(event.get('assessment', ''))
            # Scalar work counts only, independent of the user's data/labels.
            with run.lock:
                run.metadata['last_progress'] = {key: event[key] for key in (
                    'stage', 'completed', 'total', 'requested_total', 'skipped',
                    'candidate_index', 'candidate_count',
                ) if key in event}
            if observer is not None:
                observer(event)

        if observer is None or callable(observer):
            kwargs = dict(kwargs, progress_callback=progress)
        try:
            result = measured(form, **kwargs)
            with run.lock:
                run.metadata.update(calculation_status='completed',
                    assessed_candidate_count=len(result.designs),
                    settings={key: result.settings[key] for key in SETTING_KEYS if key in result.settings})
            return result
        except BaseException as error:
            with run.lock:
                run.metadata['calculation_status'] = type(error).__name__
            raise
        finally:
            ASSESSMENT.reset(token)
    return wrapper


def _timer(function, label):
    if label.endswith('.run_combined_comparison'):
        return _calculation(function, label)
    if label.endswith('.assess_curve_recovery'):
        timers = {side: timed(function, label + '[' + side + ']') for side in ('in_vitro', 'in_vivo')}
        fallback = timed(function, label)

        @wraps(function)
        def recovery(*args, **kwargs):
            return timers.get(ASSESSMENT.get(), fallback)(*args, **kwargs)
        return recovery
    return timed(function, label)


def profiled_progress_class(original):
    """Transfer only profiling state to the worker, never Flask's request context."""
    class ProfiledProgress(original):
        def __init__(self, *args, **kwargs):
            self.profile_run = RUN.get()
            super().__init__(*args, **kwargs)

        def events(self):
            run = self.profile_run
            if run is None:
                yield from super().events()
                return
            run.worker_started()
            try:
                for kind, value in super().events():
                    if run.detailed and kind in ('result', 'error'):
                        # Numerical work has finished. Wait for profiler cleanup
                        # before handing detailed profiling back to rendering.
                        self.thread.join()
                        run.resume_main_profile()
                    yield kind, value
            finally:
                # Thread.start can fail before _work has a chance to clean up.
                if self.thread is None or self.thread.ident is None:
                    run.worker_finished()

        def _work(self):
            run = self.profile_run
            if run is None:
                return super()._work()
            timings = Timings()
            profiler = cProfile.Profile() if run.detailed else None
            try:
                with run.scope(timings, profiler):
                    super()._work()
            finally:
                run.worker_finished(timings, profiler)
    return ProfiledProgress


def install_timers(targets=None):
    """Install optional wrappers in this launcher process; return an undo function."""
    targets = TARGETS if targets is None else targets
    replacements = {}
    for module_name, names in targets.items():
        module = importlib.import_module(module_name)
        for name in names:
            function = getattr(module, name)
            replacements[id(function)] = _timer(function, f'{module_name}.{name}')
    progress_module = importlib.import_module('utilities.design_progress')
    replacements[id(progress_module.CalculationProgress)] = profiled_progress_class(progress_module.CalculationProgress)
    bindings = []
    for module_name, module in list(sys.modules.items()):
        if module is None or not (module_name in ('design_app', 'ivivc_core', 'study_design_core') or
                                 module_name.startswith(('utilities.', 'ivivc_core.', 'study_design_core.'))):
            continue
        for name, value in list(vars(module).items()):
            replacement = replacements.get(id(value))
            if replacement is not None:
                bindings.append((module, name, value, replacement))
                setattr(module, name, replacement)

    def restore():
        for module, name, value, replacement in reversed(bindings):
            if getattr(module, name, None) is replacement:
                setattr(module, name, value)
    return restore


class ProfileRequests:
    """Profile /calculate without buffering or altering the NDJSON response."""

    def __init__(self, application, directory, *, detailed=False, label=''):
        self.application, self.directory = application, Path(directory)
        self.detailed, self.label = detailed, label

    def __call__(self, environ, start_response):
        if environ.get('REQUEST_METHOD') != 'POST' or environ.get('PATH_INFO') != '/calculate':
            return self.application(environ, start_response)
        return self._profile(environ, start_response)

    def _profile(self, environ, start_response):
        run = ProfileRun(self.directory, detailed=self.detailed, label=self.label)
        print(f"[combined profile] Started {run.metadata['request_id']}", flush=True)
        response = None

        def capture_status(status, headers, exc_info=None):
            run.metadata['status'] = status
            return start_response(status, headers, exc_info)

        try:
            response = run.main_call(self.application, environ, capture_status)
            iterator = iter(response)
            while True:
                try:
                    chunk = run.main_call(next, iterator)
                except StopIteration:
                    run.metadata['response_completed'] = True
                    break
                run.metadata['response_bytes'] += len(chunk)
                yield chunk
        finally:
            try:
                if response is not None and hasattr(response, 'close'):
                    run.main_call(response.close)
            finally:
                run.response_closed()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=5002)
    parser.add_argument('--output', type=Path, default=ROOT / 'profiling-output' / 'combined')
    parser.add_argument('--label', default='', help='Optional case label stored in timing reports.')
    parser.add_argument('--cprofile', action='store_true',
                        help='Also profile individual functions on both threads; adds overhead.')
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error('--port must be between 1 and 65535.')
    try:
        from design_app import create_app
    except ModuleNotFoundError as error:
        if error.name != 'flask':
            raise
        parser.error('Use the Python environment with the app requirements installed (Flask is missing).')
    restore = install_timers()
    app = create_app()
    app.wsgi_app = ProfileRequests(app.wsgi_app, args.output, detailed=args.cprofile, label=args.label)
    print(f'Open http://127.0.0.1:{args.port}/ and use the design app normally.')
    print(f'Timing output: {args.output.resolve()}')
    print('No calculation starts automatically. Begin with 2–5 studies and a small candidate set.')
    print('One HTTP request is served at a time; the calculation worker and live progress remain enabled.')
    try:
        app.run(host='127.0.0.1', port=args.port, debug=False, use_reloader=False, threaded=False)
    finally:
        restore()


if __name__ == '__main__':
    main()
