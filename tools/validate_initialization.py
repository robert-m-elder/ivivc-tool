"""Capture Combined cases through the UI, then compare initialization locally.

Capture: python tools/validate_initialization.py --serve
Replay:  python tools/validate_initialization.py PATH-TO-CAPTURE.json --random-starts 3
Normal app defaults and source files are not changed.
"""

import argparse
from contextlib import contextmanager
from copy import deepcopy
import csv
from functools import wraps
import inspect
import json
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import scipy

import ivivc_core.fitting as fitting
from ivivc_core.component_fit_cache import reuse_component_fits
from study_design_core.calibration_assessment import assess_ivivc_calibration
from study_design_core.calibration_performance import _evaluation_spec
from tools.initialization_cases import capture_result, identifier, load_capture, select_evenly
from utilities.evaluation import _sample_log_uniform_real_space


@contextmanager
def initialization_policy(random_starts=None):
    """Temporarily replace only the fitting module's search binding.

    None delegates unchanged to the current search. The smaller policy takes a
    prefix of that same search's random vectors and keeps all model starts.
    Candidate searches use the ordinary optimizer via a zero-random-start call.
    """
    original = fitting.auto_grid_search
    stats = dict(search_calls=0, baseline_random_starts=0, optimized_random_starts=0,
                 model_starts=0, total_starts=0, search_seconds=0.)

    @wraps(original)
    def search(func, x, y, param_min=-1e6, param_max=1e6, num_points=100,
               num_cores=None, random_state=12345, initial_points=None, *, sigma=None):
        started = perf_counter()
        stats['search_calls'] += 1
        try:
            count = len(inspect.signature(func).parameters)-1
            points = np.empty((0, count))
            if initial_points is not None:
                points = np.atleast_2d(np.asarray(initial_points, dtype=float))
                if points.shape[1] != count:
                    raise ValueError('Model-specific initial points have the wrong number of parameters.')
                points = points[np.all(np.isfinite(points), axis=1)]
            used = num_points if random_starts is None else min(random_starts, num_points)
            stats['baseline_random_starts'] += num_points
            stats['optimized_random_starts'] += used
            stats['model_starts'] += len(points)
            stats['total_starts'] += used + len(points)
            if random_starts is None:
                return original(func, x, y, param_min=param_min, param_max=param_max,
                    num_points=num_points, num_cores=num_cores, random_state=random_state,
                    initial_points=initial_points, sigma=sigma)
            rng = np.random.default_rng(None if random_state in (None, '') else int(random_state))
            full = _sample_log_uniform_real_space(param_min, param_max, (num_points, count), rng)
            # auto_grid_search visits model-derived starts before random ones.
            # Retain that order, including tie-breaking, in the smaller policy.
            selected = np.vstack([points, full[:used]])
            if not len(selected):
                raise ValueError('The smaller policy has no starting points for this model.')
            return original(func, x, y, param_min=param_min, param_max=param_max,
                num_points=0, num_cores=num_cores, random_state=random_state,
                initial_points=selected, sigma=sigma)
        finally:
            stats['search_seconds'] += perf_counter()-started

    fitting.auto_grid_search = search
    try:
        yield stats
    finally:
        fitting.auto_grid_search = original


def controlled_options(options, seed):
    options = deepcopy(options)
    options.setdefault('selected_normalizations', ())
    config = dict(options.get('analysis_config') or {})
    resolved = fitting._resolved_config(config, None)
    fixed = []
    for name, needed in (('grid_search_random_state', True),
                         ('cv_random_state', resolved.get('cv_scheme') == 'shuffle_split')):
        if needed and resolved.get(name) in (None, ''):
            config[name] = seed
            fixed.append(name)
    options['analysis_config'] = config
    if options.get('random_state', 12345) is None:
        options['random_state'] = seed
        fixed.append('random_state')
    return options, fixed


def run_one(case, options, random_starts):
    inputs, arguments = deepcopy(case), deepcopy(options)
    started = perf_counter()
    result, exception = None, None
    with reuse_component_fits(enabled=False), initialization_policy(random_starts) as stats:
        try:
            result = assess_ivivc_calibration(inputs['in_vitro'], inputs['in_vivo'], **arguments)
        except Exception as error:
            exception = type(error).__name__
    return result, dict(stats, seconds=perf_counter()-started, exception_type=exception)


def clean(value):
    if isinstance(value, dict):
        return {key: clean(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean(item) for item in value]
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def difference(before, after, rtol, atol):
    before, after = np.asarray(before, dtype=float), np.asarray(after, dtype=float)
    if before.shape != after.shape:
        return dict(changed=True, max_absolute_change=None)
    finite = np.isfinite(before) & np.isfinite(after)
    return clean(dict(changed=not np.allclose(before, after, rtol=rtol, atol=atol, equal_nan=True),
        max_absolute_change=float(np.max(np.abs(after[finite]-before[finite]))) if finite.any() else None))


def components(assessment):
    if assessment is None or assessment.analysis is None or not assessment.analysis.model_results:
        return {}
    fit = next(iter(assessment.analysis.model_results.values()))
    return {role: value for role, value in (
        ('time_mapping', fit.time_mapping_fit), ('in_vitro', fit.in_vitro_fit),
        ('in_vivo', fit.in_vivo_fit)) if value is not None}


def objective(fit):
    residuals = fit.residuals
    if fit.observation_uncertainty is not None:
        residuals = residuals/fit.observation_uncertainty.sigma
    with np.errstate(all='ignore'):
        return float(np.sum(residuals**2))


def compare(case, options, baseline, candidate, *, objective_rtol, objective_atol, rtol, atol):
    flags, fit_rows, output_rows = set(), [], []
    bfit, cfit = bool(baseline and baseline.fit_available), bool(candidate and candidate.fit_available)
    if not bfit: flags.add('baseline_fit_unavailable')
    if not cfit: flags.add('candidate_fit_unavailable')
    left, right = components(baseline), components(candidate)
    for role in sorted(set(left) | set(right)):
        b, c = left.get(role), right.get(role)
        row = dict(role=role, model=(b or c).model_name,
                   baseline_available=b is not None, candidate_available=c is not None)
        if b is not None and c is not None:
            bsse, csse = objective(b), objective(c)
            worse = (np.isfinite(bsse) and (not np.isfinite(csse) or
                     csse > bsse + objective_atol + objective_rtol*abs(bsse)))
            params = difference(b.parameter_vector, c.parameter_vector, rtol, atol)
            covariance = difference(b.covariance, c.covariance, rtol, atol)
            row.update(observations=len(b.time), baseline_objective=bsse, candidate_objective=csse,
                objective_worse=bool(worse), parameters=params, covariance=covariance,
                baseline_covariance_finite=bool(np.isfinite(b.covariance).all()),
                candidate_covariance_finite=bool(np.isfinite(c.covariance).all()))
            if not np.isfinite(bsse): flags.add('baseline_objective_unavailable')
            if not np.isfinite(csse): flags.add('candidate_objective_unavailable')
            if not row['baseline_covariance_finite']: flags.add('baseline_covariance_unavailable')
            if not row['candidate_covariance_finite']: flags.add('candidate_covariance_unavailable')
            if worse: flags.add('objective_worse')
            if params['changed']: flags.add('parameters_changed')
            if covariance['changed']: flags.add('covariance_changed')
        fit_rows.append(row)
    spec, _ = _evaluation_spec(options)
    for name, item in spec.items():
        coordinate = np.asarray(item['coordinate'])
        size = len(coordinate)
        values = []
        for assessment in (baseline, candidate):
            output = getattr(assessment, name, None)
            if output is None:
                values.append((np.full(size, np.nan), np.full(size, np.nan), np.full(size, np.nan),
                               np.zeros(size, dtype=bool), np.zeros(size, dtype=bool)))
            elif (output.coordinate.shape != coordinate.shape or
                  not np.array_equal(output.coordinate, coordinate, equal_nan=True)):
                flags.add('output_coordinates_changed')
                values.append((np.full(size, np.nan), np.full(size, np.nan), np.full(size, np.nan),
                               np.zeros(size, dtype=bool), np.zeros(size, dtype=bool)))
            else:
                values.append((output.estimate, output.lower, output.upper,
                               output.point_available, output.interval_available))
        (be, bl, bu, bp, bi), (ce, cl, cu, cp, ci) = values
        common_points, common_intervals = bp & cp, bi & ci
        estimates_changed = common_points & ~np.isclose(be, ce, rtol=rtol, atol=atol)
        intervals_changed = common_intervals & (~np.isclose(bl, cl, rtol=rtol, atol=atol) |
                                                ~np.isclose(bu, cu, rtol=rtol, atol=atol))
        row = dict(output=name, requested_points=size, baseline_points=int(bp.sum()),
            candidate_points=int(cp.sum()), baseline_intervals=int(bi.sum()), candidate_intervals=int(ci.sum()),
            lost_points=int((bp & ~cp).sum()), gained_points=int((cp & ~bp).sum()),
            lost_intervals=int((bi & ~ci).sum()), gained_intervals=int((ci & ~bi).sum()),
            estimates_changed=int(estimates_changed.sum()), intervals_changed=int(intervals_changed.sum()),
            estimates=difference(be[common_points], ce[common_points], rtol, atol),
            lower_bounds=difference(bl[common_intervals], cl[common_intervals], rtol, atol),
            upper_bounds=difference(bu[common_intervals], cu[common_intervals], rtol, atol))
        truth = np.asarray(case.get('truth', {}).get(name, np.full(size, np.nan)), dtype=float)
        if truth.shape != coordinate.shape:
            raise ValueError('Captured truth does not match the evaluation grid.')
        known = np.isfinite(truth)
        bc, cc = known & bi & (bl <= truth) & (truth <= bu), known & ci & (cl <= truth) & (truth <= cu)
        row.update(known_truth_points=int(known.sum()), baseline_covered=int(bc.sum()), candidate_covered=int(cc.sum()),
                   lost_coverage=int((bc & ~cc).sum()), gained_coverage=int((cc & ~bc).sum()))
        for key in ('lost_points', 'gained_points', 'lost_intervals', 'gained_intervals',
                    'estimates_changed', 'intervals_changed', 'lost_coverage', 'gained_coverage'):
            if row[key]: flags.add(key)
        for policy in ('baseline', 'candidate'):
            if not row[policy+'_points']: flags.add(policy+'_'+name+'_unavailable')
            if not row[policy+'_intervals']: flags.add(policy+'_'+name+'_intervals_unavailable')
        output_rows.append(row)
    return clean(dict(baseline_fit_available=bfit, candidate_fit_available=cfit,
        baseline_errors={} if baseline is None else {key: value.exception_type for key, value in baseline.errors.items()},
        candidate_errors={} if candidate is None else {key: value.exception_type for key, value in candidate.errors.items()},
        flags=sorted(flags), fits=fit_rows, outputs=output_rows))


def validate(cases, options, *, random_starts=3, repeats=1, seed=12345,
             objective_rtol=1e-6, objective_atol=1e-10, rtol=1e-4, atol=1e-8, announce=True):
    options, fixed = controlled_options(options, seed)
    records, interrupted = [], False
    try:
        for repeat in range(repeats):
            for index, case in enumerate(cases):
                order = ('baseline', 'candidate') if (index+repeat) % 2 == 0 else ('candidate', 'baseline')
                results, timings = {}, {}
                if announce:
                    print(f"[initialization validation] {case['case_id']} repeat {repeat+1}/{repeats}", flush=True)
                for policy in order:
                    results[policy], timings[policy] = run_one(case, options,
                        None if policy == 'baseline' else random_starts)
                comparison = compare(case, options, results['baseline'], results['candidate'],
                    objective_rtol=objective_rtol, objective_atol=objective_atol, rtol=rtol, atol=atol)
                records.append(dict(case_id=case['case_id'], repeat=repeat+1,
                    input_rows={side: len(case[side].time) for side in ('in_vitro', 'in_vivo')},
                    order=list(order), timing=timings, **comparison))
    except KeyboardInterrupt:
        interrupted = True
    bseconds = sum(row['timing']['baseline']['seconds'] for row in records)
    cseconds = sum(row['timing']['candidate']['seconds'] for row in records)
    comparable = sum(row['baseline_fit_available'] and row['candidate_fit_available'] and
                     any(output['baseline_points'] and output['candidate_points'] for output in row['outputs'])
                     for row in records)
    summary = dict(completed_pairs=len(records), distinct_cases=len({row['case_id'] for row in records}),
        requested_pairs=len(cases)*repeats, interrupted=interrupted, comparable_pairs=comparable,
        flagged_pairs=sum(bool(row['flags']) for row in records),
        baseline_seconds=bseconds, candidate_seconds=cseconds,
        measured_speedup=bseconds/cseconds if cseconds else None,
        flags={flag: sum(flag in row['flags'] for row in records)
               for flag in sorted({flag for row in records for flag in row['flags']})},
        baseline_total_starts=sum(row['timing']['baseline']['total_starts'] for row in records),
        candidate_total_starts=sum(row['timing']['candidate']['total_starts'] for row in records))
    totals = ('requested_points', 'baseline_points', 'candidate_points', 'baseline_intervals',
              'candidate_intervals', 'known_truth_points', 'baseline_covered', 'candidate_covered')
    summary['outputs'] = {name: {key: sum(output[key] for row in records for output in row['outputs']
                                        if output['output'] == name) for key in totals}
                          for name in sorted({output['output'] for row in records for output in row['outputs']})}
    assessment = {key: options.get(key) for key in ('approach_id', 'method', 'model_name', 'n_samples', 'confidence_level')}
    assessment['approach_id'] = options.get('approach_id', 'approach2')
    pair = options.get('model_pair')
    if pair is not None:
        assessment['model_pair'] = dict(in_vitro=pair.in_vitro_model, in_vivo=pair.in_vivo_model)
    resolved = fitting._resolved_config(options.get('analysis_config'), None)
    assessment['fitting_config'] = {key: value if value is None or isinstance(value, (str, bool, int, float, np.generic))
                                    else type(value).__name__ for key, value in resolved.items()
                                    if key in fitting._DEFAULT_ANALYSIS_CONFIG}
    return clean(dict(schema='ivivc-initialization-validation-v1', python=platform.python_version(),
        numpy=np.__version__, scipy=scipy.__version__, random_starts=random_starts,
        assessment=assessment,
        baseline_policy='unchanged captured search', candidate_policy='random prefix plus all model starts',
        cache_reuse=False, fixed_unseeded_options=fixed, validation_seed=seed,
        tolerances=dict(objective_rtol=objective_rtol, objective_atol=objective_atol, rtol=rtol, atol=atol),
        summary=summary, cases=records))


def save_report(report, directory, *, label=''):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    prefix = directory / identifier('validation')
    report = dict(report, label=label)
    prefix.with_suffix('.summary.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    rows = [dict(case_id=row['case_id'], repeat=row['repeat'],
        baseline_seconds=row['timing']['baseline']['seconds'], candidate_seconds=row['timing']['candidate']['seconds'],
        baseline_starts=row['timing']['baseline']['total_starts'], candidate_starts=row['timing']['candidate']['total_starts'],
        baseline_fit_available=row['baseline_fit_available'], candidate_fit_available=row['candidate_fit_available'],
        flags='; '.join(row['flags'])) for row in report['cases']]
    with prefix.with_suffix('.cases.csv').open('w', newline='', encoding='utf-8') as stream:
        names = ('case_id', 'repeat', 'baseline_seconds', 'candidate_seconds', 'baseline_starts',
                 'candidate_starts', 'baseline_fit_available', 'candidate_fit_available', 'flags')
        writer = csv.DictWriter(stream, fieldnames=names)
        writer.writeheader(); writer.writerows(rows)
    summary = report['summary']
    text = [f"Initialization validation: {prefix.name}", f'Label: {label}',
        f"Completed pairs: {summary['completed_pairs']} / {summary['requested_pairs']}",
        f"Comparable fit/output pairs: {summary['comparable_pairs']}",
        f"Pairs with review flags: {summary['flagged_pairs']}",
        f"Baseline: {summary['baseline_seconds']:.3f} s; smaller policy: {summary['candidate_seconds']:.3f} s",
        f"Optimization starts: {summary['baseline_total_starts']} -> {summary['candidate_total_starts']}",
        f"Flags: {summary['flags']}",
        'Timing covers replayed IVIVC assessments only; it is not a whole-app speedup.',
        'Tolerances highlight differences for review; this is not automatic scientific acceptance.',
        'An unavailable baseline/output cannot establish equivalence. Coefficients can be nonunique.',
        'Inspect covariance, objectives, output availability and bounds together.', '']
    for name, values in summary['outputs'].items():
        text.append(f"{name}: estimates {values['baseline_points']} -> {values['candidate_points']} / "
                    f"{values['requested_points']}; intervals {values['baseline_intervals']} -> "
                    f"{values['candidate_intervals']} / {values['requested_points']}; "
                    f"covered {values['baseline_covered']} -> {values['candidate_covered']} / "
                    f"{values['known_truth_points']} known-truth points")
    text.append(f"Screening tolerances: {report['tolerances']}")
    summary_lines = len(text)
    for row in report['cases']:
        text.append(f"{row['case_id']} repeat {row['repeat']}: " + (', '.join(row['flags']) or 'no differences flagged'))
    prefix.with_suffix('.summary.txt').write_text('\n'.join(text)+'\n', encoding='utf-8')
    print('\n'+'\n'.join(text[:summary_lines]), flush=True)
    print(f'Saved reports: {prefix}.*', flush=True)
    return prefix


def install_capture(directory, *, limit=12, label='', random_starts=3):
    from utilities import design_combined
    original = design_combined.run_combined_comparison

    @wraps(original)
    def capture(*args, **kwargs):
        result = original(*args, **kwargs)
        try:
            path = capture_result(result, directory, limit=limit, label=label)
            print(f'[initialization capture] Saved: {path}' if path else
                  '[initialization capture] No replayable IVIVC input pairs.', flush=True)
            if path:
                command = [sys.executable, str(ROOT/'tools'/'validate_initialization.py'),
                           str(path), '--random-starts', str(random_starts),
                           '--max-cases', str(limit), '--output', str(directory)]
                print('Replay command: ' + (subprocess.list2cmdline(command) if os.name == 'nt'
                                            else shlex.join(command)), flush=True)
        except Exception as error:
            print(f'[initialization capture] Capture failed ({type(error).__name__}); calculation result retained.',
                  file=sys.stderr, flush=True)
        return result
    design_combined.run_combined_comparison = capture

    def restore():
        if design_combined.run_combined_comparison is capture:
            design_combined.run_combined_comparison = original
    return restore


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture', nargs='?', type=Path)
    parser.add_argument('--serve', action='store_true', help='Launch the normal design UI and capture a small sample.')
    parser.add_argument('--port', type=int, default=5003)
    parser.add_argument('--output', type=Path, default=ROOT/'profiling-output'/'initialization')
    parser.add_argument('--max-cases', type=int, default=12)
    parser.add_argument('--random-starts', type=int, default=3)
    parser.add_argument('--repeats', type=int, default=1)
    parser.add_argument('--seed', type=int, default=12345, help='Fix otherwise unseeded validation options.')
    parser.add_argument('--label', default='')
    parser.add_argument('--objective-rtol', type=float, default=1e-6)
    parser.add_argument('--objective-atol', type=float, default=1e-10)
    parser.add_argument('--rtol', type=float, default=1e-4)
    parser.add_argument('--atol', type=float, default=1e-8)
    args = parser.parse_args(argv)
    if args.serve == bool(args.capture): parser.error('Choose --serve or supply one capture file.')
    if not 1 <= args.max_cases <= 10000 or not 1 <= args.repeats <= 20:
        parser.error('--max-cases must be 1–10000 and --repeats 1–20.')
    if args.random_starts < 0 or args.seed < 0 or not 1 <= args.port <= 65535:
        parser.error('Use a nonnegative start count/seed and a port between 1 and 65535.')
    if any(not np.isfinite(value) or value < 0 for value in (args.objective_rtol, args.objective_atol, args.rtol, args.atol)):
        parser.error('Tolerances must be finite and nonnegative.')
    if args.serve:
        try:
            from design_app import create_app
        except ModuleNotFoundError as error:
            if error.name != 'flask': raise
            parser.error('Use the app Python environment; Flask is missing.')
        restore = install_capture(args.output, limit=args.max_cases, label=args.label, random_starts=args.random_starts)
        print(f'Open http://127.0.0.1:{args.port}/ and run a small Combined calculation with IVIVC selected.')
        print('Use a few candidates and 2–5 studies initially. Capture does not change the calculation.')
        print(f'At most {args.max_cases} actual input pairs will be saved under {args.output.resolve()}.')
        try:
            create_app().run(host='127.0.0.1', port=args.port, debug=False, use_reloader=False, threaded=False)
        finally:
            restore()
        return
    try:
        payload, options, cases = load_capture(args.capture)
        selected = select_evenly(cases, args.max_cases)
        report = validate(selected, options, random_starts=args.random_starts, repeats=args.repeats,
            seed=args.seed, objective_rtol=args.objective_rtol, objective_atol=args.objective_atol,
            rtol=args.rtol, atol=args.atol)
        report['capture_sampling'] = {key: payload.get(key) for key in (
            'replayable_studies', 'missing_input_studies', 'selected_cases')}
        save_report(report, args.output, label=args.label or payload.get('label', ''))
        if report['summary']['interrupted']:
            raise SystemExit(130)
    except (ValueError, TypeError, KeyError, OSError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
