#!/usr/bin/env python3
"""Measure numerical Combined workloads without making this a routine test.

Run each case in a fresh process so peak RSS is attributable to that case:
    python examples/benchmark_combined_sweeps.py --candidates 9 --assessment recovery
    python examples/benchmark_combined_sweeps.py --candidates 81 --assessment ivivc --simulations 2 --target

The 9-candidate case matches each allocation across environments; 36 and 81
cross independent allocation grids. These synthetic, prospective examples use
the public numerical APIs and do not exercise browser parsing, rendering,
uploads, completed observations, or timing-requirement searches. Sources are
specified ensembles rather than an inference from experimental measurements.
Results characterize the selected models on the executing machine, not a
guaranteed runtime or scientific validation of any design or IVIVC.
This optional core benchmark does not enforce the web request workload limits;
large IVIVC runs can take substantially longer than recovery-only runs.
"""
from __future__ import annotations

import argparse
from itertools import product
import json
from pathlib import Path
import platform
import resource
import sys
from time import perf_counter
import warnings

import numpy as np
import scipy

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ivivc_core import Approach2ModelPair, TimeCourse
from study_design_core import (
    CalibrationDesign, CombinedEnvironment, CombinedStudyRequest,
    DesignConstraints, ObservationModel, ReferenceTrajectoryEnsemble,
    fit_reference_model_ensemble, optimize_local_i_optimal_designs,
)
from study_design_core.combined_simulation import compare_combined_designs


SIDES = ('in_vitro', 'in_vivo')


def benchmark(args):
    start = perf_counter()
    rng = np.random.default_rng(args.seed)
    grid = np.linspace(0., 8., 101)
    models = dict(in_vitro='exponential_normalized',
                  in_vivo=('stretched_exponential' if args.family == 'mixed'
                           else 'exponential_normalized'))
    references = {}
    for side, rate in zip(SIDES, (.3, .15)):
        rates = rate * rng.uniform(.96, 1.04, args.reference_draws)
        power = 1.25 if side == 'in_vivo' and args.family == 'mixed' else 1.
        values = np.exp(-rates[:, None] * grid[None, :] ** power)
        references[side] = ReferenceTrajectoryEnsemble(
            grid, values, np.ones(args.reference_draws, dtype=bool),
            interpolation='linear')
    counts = (4, 5, 6) if args.family == 'mixed' else (3, 4, 5)
    replicates = (1, 2) if args.candidates == 36 else (1, 2, 3)
    allocations = list(product(counts, replicates))
    schedules = {}
    for side in SIDES:
        fitted = fit_reference_model_ensemble(
            references[side], model_name=models[side], fallback_grid_search=True,
            grid_search_config=dict(num_points=25, num_cores=1, random_state=args.seed))
        for count, reps in allocations:
            observation = ObservationModel('constant_sd', .03, reps)
            constraints = DesignConstraints(
                np.linspace(0., 8., args.opportunities), fixed_times=np.array([0.]),
                min_number_of_times=count, max_number_of_times=count,
                replicates_per_time=reps)
            generated = optimize_local_i_optimal_designs(
                fitted, observation, constraints, refine=True, max_exchange_iterations=10)
            schedules[side, count, reps] = generated.design_for_n(count, refined=True).times
    combinations = ([(item, item) for item in allocations] if args.candidates == 9
                    else list(product(allocations, allocations)))
    designs = {}
    for vitro, vivo in combinations:
        kwargs = {}
        for side, (count, reps) in zip(SIDES, (vitro, vivo)):
            kwargs[side + '_times'] = schedules[side, count, reps]
            kwargs[side + '_observation_model'] = ObservationModel('constant_sd', .03, reps)
        designs[f'vitro {vitro[0]}x{vitro[1]}; vivo {vivo[0]}x{vivo[1]}'] = CalibrationDesign(**kwargs)
    preparation_seconds = perf_counter() - start
    print(f'Prepared {len(designs)} candidates in {preparation_seconds:.3f}s; assessing.',
          file=sys.stderr, flush=True)

    options = None
    if args.assessment == 'ivivc':
        options = dict(
            model_pair=Approach2ModelPair(models['in_vitro'], models['in_vivo']),
            method='value_ratio', evaluation_times=np.linspace(.5, 7.5, 9),
            n_samples=args.interval_draws, random_state=args.seed,
            analysis_config=dict(cv_scheme='none', grid_search_num_points=25,
                                 grid_search_num_cores=1, grid_search_random_state=args.seed))
        if args.target:
            times = np.linspace(1., 7., 5)
            options['prediction'] = TimeCourse(times, np.exp(-.25 * times))
    request = CombinedStudyRequest(designs, ivivc_options=options, **{
        side: CombinedEnvironment(reference=references[side], recovery_model_name=models[side])
        for side in SIDES})
    assessment_start = perf_counter()
    result = compare_combined_designs(
        request, n_simulations=args.simulations, random_state=args.seed,
        recovery_options={side: dict(
            evaluation_times=grid, fallback_grid_search=True,
            grid_search_config=dict(num_points=25, num_cores=1, random_state=args.seed))
            for side in SIDES})
    assessment_seconds = perf_counter() - assessment_start
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_mib = rss / (1024 ** 2 if sys.platform == 'darwin' else 1024)
    return dict(
        case=dict(vars(args), output=str(args.output) if args.output else None),
        runtime=dict(python=platform.python_version(), numpy=np.__version__,
                     scipy=scipy.__version__, platform=platform.platform()),
        models=models, candidate_count=len(designs), additional_times=list(counts),
        replicates=list(replicates), unique_allocations_per_environment=len(allocations),
        recovery_points_per_environment=len(grid), relationship_points=9 if options else 0,
        target_points=5 if options and args.target else 0,
        preparation_seconds=preparation_seconds, assessment_seconds=assessment_seconds,
        total_seconds=perf_counter()-start, process_peak_rss_mib=rss_mib,
        recovery_curve_available={side: sum(int(np.count_nonzero(
            candidate.recovery[side].curve_available)) for candidate in result.results.values())
            for side in SIDES},
        requested_candidate_studies=len(designs)*args.simulations,
        ivivc_fit_available=(None if options is None else sum(
            int(np.count_nonzero(candidate.ivivc.fit_success))
            for candidate in result.results.values())),
        ivivc_interval_points_available=(None if options is None else {
            kind: sum(int(np.count_nonzero(evaluation.interval_available))
                      for candidate in result.results.values()
                      for assessment in candidate.ivivc.assessments
                      if (evaluation := getattr(assessment, kind)) is not None)
            for kind in ('relationship', 'prediction')}),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidates', type=int, choices=(9, 36, 81), default=9)
    parser.add_argument('--assessment', choices=('recovery', 'ivivc'), default='recovery')
    parser.add_argument('--family', choices=('same', 'mixed'), default='same')
    parser.add_argument('--simulations', type=int, default=100)
    parser.add_argument('--interval-draws', type=int, default=100)
    parser.add_argument('--reference-draws', type=int, default=100)
    parser.add_argument('--opportunities', type=int, default=25)
    parser.add_argument('--seed', type=int, default=12345)
    parser.add_argument('--target', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if min(args.simulations, args.interval_draws, args.reference_draws) < 1 or args.opportunities < 6:
        parser.error('Counts must be positive and at least six opportunities are required.')
    if args.target and args.assessment != 'ivivc':
        parser.error('--target requires --assessment ivivc.')
    warnings.filterwarnings('ignore', message='Mean of empty slice', category=RuntimeWarning)
    result = benchmark(args)
    text = json.dumps(result, indent=2, default=lambda value: value.tolist()
                      if isinstance(value, np.ndarray) else str(value), allow_nan=False)
    if args.output:
        args.output.write_text(text + '\n')
    print(text)


if __name__ == '__main__':
    main()
