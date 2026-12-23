"""Assess explicit combined candidates using shared simulated observations."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field, replace
from numbers import Integral

import numpy as np

from ivivc_core import AnalysisError, TimeCourse
from ivivc_core.component_fit_cache import reuse_component_fits

from .calibration_assessment import IVIVCCalibrationAssessment, assess_ivivc_calibration
from .calibration_data import append_calibration_observations
from .calibration_performance import (
    CalibrationSimulationResult, _finish_calibration_simulation,
    _validate_output_truth, summarize_calibration_simulation,
)
from .calibration_simulation import create_calibration_simulation_plans, _validate_plans
from .combined import CombinedStudyRequest, SamplingCounts
from .curve_recovery import (
    CurveRecoveryResult, _prepare_recovery_options,
    assess_curve_recovery, summarize_curve_recovery,
)
from .observation_simulation import assemble_observation_batches, generate_observation_replicates
from .types import SimulationPlan


_ENVIRONMENTS = ('in_vitro', 'in_vivo')
_OBSERVATION_EXCEPTIONS = (ValueError, TypeError, FloatingPointError, OverflowError, RuntimeError)


@dataclass
class CombinedSimulationResult:
    """Separate assessment outcomes for every requested candidate experiment.

    ``observations`` uses strict SD/SEM-compatible assembly. Original historical
    and new batches are retained even when that assembly fails. Approach 1 may
    use unweighted numerical copies of those same batches; its actual datasets
    are in ``ivivc``. No overall success flag combines the independent results.
    """

    observation_batches: dict[str, tuple[dict[str, TimeCourse | None], ...]]
    observations: dict[str, tuple[TimeCourse | None, ...]]
    observation_errors: dict[str, tuple[dict[str, AnalysisError], ...]]
    recovery: dict[str, CurveRecoveryResult]
    ivivc: CalibrationSimulationResult | None
    sampling_counts: dict[str, SamplingCounts]
    metadata: dict = field(default_factory=dict)

    @property
    def n_simulations(self) -> int:
        return len(self.observations['in_vivo'])


@dataclass
class CombinedSimulationComparison:
    """Explicit candidates with common draws and separate recovery/IVIVC summaries."""

    simulation_plans: dict[str, SimulationPlan]
    results: dict[str, CombinedSimulationResult]
    summaries: dict[str, dict]
    metadata: dict = field(default_factory=dict)


def _recovery_settings(environments, options):
    if options is None:
        options = {}
    if not isinstance(options, Mapping):
        raise TypeError('recovery_options must map selected environments to recovery settings.')
    selected = {side for side, environment in environments.items()
                if environment is not None and environment.recovery_model_name is not None}
    if set(options) - selected:
        raise ValueError('recovery_options may only name environments with curve recovery selected.')
    settings = {}
    for side in _ENVIRONMENTS:
        if side not in selected:
            continue
        supplied = options.get(side, {})
        if not isinstance(supplied, Mapping):
            raise TypeError('Each environment recovery setting must be a mapping.')
        config = deepcopy(dict(supplied))
        environment = environments[side]
        reference = environment.reference
        if 'evaluation_times' not in config:
            if reference is None:
                config['evaluation_times'] = np.unique(environment.existing.time)
            else:
                lower, upper = reference.supported_time_range
                interior = reference.time_grid[(reference.time_grid > lower) & (reference.time_grid < upper)]
                config['evaluation_times'] = np.unique(np.r_[lower, interior, upper])
        config = _prepare_recovery_options(**config)
        grid = config['evaluation_times']
        if reference is not None:
            lower, upper = reference.supported_time_range
            if grid[0] < lower or grid[-1] > upper:
                raise ValueError(f'{side} recovery evaluation times extend beyond the generating reference domain.')
        settings[side] = config
    return settings


def _candidate_observations(design, existing, references, plans, count):
    batches, observations, errors = {}, {}, {}
    for side in _ENVIRONMENTS:
        times = getattr(design, side + '_times')
        old = existing[side]
        generated, generation_error = None, None
        if len(times):
            model = getattr(design, side + '_observation_model')
            try:
                generated = generate_observation_replicates(references[side], times, model, plans[side])
                if model.kind == 'constant_cv' and model.value > 0 and np.all(generated.fitting_sd == 0):
                    raise ValueError('Set a positive minimum_sd for zero central CV responses.')
            except _OBSERVATION_EXCEPTIONS as exception:
                generation_error = AnalysisError.from_exception(exception)
        side_batches, side_observations, side_errors = [], [], []
        for experiment in range(count):
            additions, assembled, row_errors = None, None, {}
            if generation_error is not None:
                row_errors['generation'] = generation_error
            elif generated is not None:
                try:
                    additions = generated.additions(
                        experiment, existing=old, source='simulated_' + side + '_calibration',
                    )
                except _OBSERVATION_EXCEPTIONS as exception:
                    row_errors['generation'] = AnalysisError.from_exception(exception)
            # A failed addition never silently turns the requested study into a
            # history-only fit. A wholly absent, unassessed side is not a failure.
            if not row_errors and (old is not None or additions is not None):
                try:
                    assembled = assemble_observation_batches(old, additions)
                except _OBSERVATION_EXCEPTIONS as exception:
                    row_errors['assembly'] = AnalysisError.from_exception(exception)
            side_batches.append({'existing': old, 'additions': additions})
            side_observations.append(assembled)
            side_errors.append(row_errors)
        batches[side] = tuple(side_batches)
        observations[side] = tuple(side_observations)
        errors[side] = tuple(side_errors)
    return batches, observations, errors


def _assess_candidate_ivivc(batches, observations, errors, *, options, references, plans, truth, metadata,
                            progress_callback=None):
    approach1 = options.get('approach_id', 'approach2') == 'approach1'
    count = len(observations['in_vivo'])
    assessments, datasets = [], {side: [] for side in _ENVIRONMENTS}
    for experiment in range(count):
        assembled, input_errors = {}, {}
        for side in _ENVIRONMENTS:
            row_errors = errors[side][experiment]
            data = observations[side][experiment]
            if approach1 and 'assembly' in row_errors and 'generation' not in row_errors:
                try:
                    data = assemble_observation_batches(
                        **batches[side][experiment], allow_incomplete_precision=True,
                    )
                    row_errors = {}
                except _OBSERVATION_EXCEPTIONS as exception:
                    row_errors = {'assembly': AnalysisError.from_exception(exception)}
            assembled[side] = data
            input_errors.update({side + '.' + stage: error for stage, error in row_errors.items()})
            datasets[side].append(data)
        if input_errors:
            assessment = IVIVCCalibrationAssessment(errors=input_errors)
        else:
            # Freeze assessor RNG/config state for each experiment. Neither
            # assessment ordering nor a target output consumes measurement draws.
            assessment = assess_ivivc_calibration(
                assembled['in_vitro'], assembled['in_vivo'], **deepcopy(options),
            )
        if approach1:
            assessment.metadata['calibration_batches'] = deepcopy({
                side: batches[side][experiment] for side in _ENVIRONMENTS})
        assessments.append(assessment)
        if progress_callback is not None:
            progress_callback(experiment + 1, count)
    record = dict(metadata)
    record.update(weighting='unweighted' if approach1 else 'fixed_at_central_reference')
    if approach1:
        record['calibration_uncertainty_usage'] = 'simulation_only'
    finish_options = dict(
        options=options,
        in_vitro_reference=references['in_vitro'], in_vivo_reference=references['in_vivo'],
        in_vitro_draw_indices=None if 'in_vitro' not in plans else plans['in_vitro'].trajectory_draw_indices,
        in_vivo_draw_indices=None if 'in_vivo' not in plans else plans['in_vivo'].trajectory_draw_indices,
        truth=truth, metadata=record,
    )
    try:
        return _finish_calibration_simulation(
            assessments, datasets['in_vitro'], datasets['in_vivo'], **finish_options)
    except (ValueError, FloatingPointError, OverflowError, RuntimeError) as exception:
        # Numerical reference evaluation can fail even for structurally valid
        # finite source arrays. Keep the completed fits and any explicit truth.
        error = AnalysisError.from_exception(exception)
        record['reference_truth_error'] = error
        for assessment in assessments:
            assessment.errors['reference_truth'] = error
        finish_options.update(in_vitro_reference=None, in_vivo_reference=None)
        return _finish_calibration_simulation(
            assessments, datasets['in_vitro'], datasets['in_vivo'], **finish_options)


def compare_combined_designs(
    request: CombinedStudyRequest,
    *,
    n_simulations: int = 1000,
    random_state=None,
    simulation_plans: Mapping[str, SimulationPlan] | None = None,
    paired_reference_draws: bool = False,
    recovery_options: Mapping[str, Mapping[str, object]] | None = None,
    truth: Mapping[str, object] | None = None,
    progress_callback=None,
    reuse_ivivc_fits: bool = True,
) -> CombinedSimulationComparison:
    """Assess independent curve recovery and optional IVIVC on the same studies.

    Recovery models come from each CombinedEnvironment; IVIVC models and
    optional independent targets come from request.ivivc_options. Generating
    references are never replaced with those analysis fits. Each environment's
    additions are generated once and reused by all selected assessments.

    ``recovery_options`` contains assess_curve_recovery evaluation/fitting
    keywords for each selected environment. By default recovery is evaluated
    across the reference's supported grid, or at retained historical times
    when no reference is supplied. In the latter case truth-based errors stay
    unavailable. ``truth`` is optional explicit IVIVC output truth, using the
    calibration comparator's relationship/prediction conventions.

    Fixed seeds/plans retain observations and recovery when assessments are
    toggled. Reference rows are independent across environments unless paired
    explicitly. With supplied plans, their experiment count takes precedence
    over n_simulations. Every requested experiment remains in the results.

    ``progress_callback(event)`` optionally receives plain progress snapshots.
    A candidate-study is processed once after its last selected assessment,
    including failed attempts. Earlier assessments report their own subcounts.
    The observer does not consume random draws or alter returned results; its
    exceptions propagate so a caller can cooperatively stop a disconnected run.

    Approach 2 reuses exact deterministic component fits within this comparison.
    Each assessment retains independent fit objects. ``reuse_ivivc_fits=False``
    disables this optimization for numerical/profiling comparisons. It does not
    change the simulated studies, recovery fits or propagation streams.
    """
    if not isinstance(reuse_ivivc_fits, (bool, np.bool_)):
        raise TypeError('reuse_ivivc_fits must be a boolean.')
    if progress_callback is not None and not callable(progress_callback):
        raise TypeError('progress_callback must be callable or None.')
    if not isinstance(request, CombinedStudyRequest):
        raise TypeError('request must be a CombinedStudyRequest.')
    # Revalidate mutable request mappings and snapshot assessor state before any
    # observation RNG is advanced. Existing data are copied separately below.
    request = replace(request)
    if (isinstance(n_simulations, (bool, np.bool_)) or not isinstance(n_simulations, Integral)
            or n_simulations < 1):
        raise ValueError('n_simulations must be a positive integer.')
    if not isinstance(paired_reference_draws, (bool, np.bool_)):
        raise TypeError('paired_reference_draws must be a boolean.')
    if simulation_plans is not None and not isinstance(simulation_plans, Mapping):
        raise TypeError('simulation_plans must be a mapping or None.')
    if truth is not None and request.ivivc_options is None:
        raise ValueError('Explicit IVIVC truth requires an IVIVC assessment.')
    if request.ivivc_options is not None:
        config = request.ivivc_options.get('analysis_config')
        if config is not None and not isinstance(config, Mapping):
            raise TypeError('IVIVC analysis_config must be a mapping or None.')
    truth = deepcopy(truth)
    environments = {side: getattr(request, side) for side in _ENVIRONMENTS}
    references = {side: None if env is None else env.reference for side, env in environments.items()}
    existing = {
        side: None if env is None or env.existing is None else append_calibration_observations(env.existing, None)
        for side, env in environments.items()
    }
    recovery_settings = _recovery_settings(environments, recovery_options)
    counts = request.sampling_counts()
    plans = (create_calibration_simulation_plans(
        request.candidates, in_vitro_reference=references['in_vitro'],
        in_vivo_reference=references['in_vivo'], n_simulations=n_simulations,
        random_state=random_state, paired_reference_draws=paired_reference_draws,
    ) if simulation_plans is None else dict(simulation_plans))
    count = _validate_plans(plans, references, request.candidates, paired_reference_draws, n_simulations)
    if request.ivivc_options is not None:
        _validate_output_truth(request.ivivc_options, truth, count)
    recovery_truth, truth_errors = {}, {}
    for side, settings in recovery_settings.items():
        recovery_truth[side] = None
        if references[side] is not None:
            try:
                recovery_truth[side] = references[side].evaluate(
                    settings['evaluation_times'], draw_indices=plans[side].trajectory_draw_indices)
            except (ValueError, FloatingPointError, OverflowError, RuntimeError) as exception:
                truth_errors[side] = AnalysisError.from_exception(exception)
    common = dict(n_simulations=count, common_random_numbers=True,
                  reference_draws='paired' if paired_reference_draws else 'independent')
    reuse = bool(reuse_ivivc_fits and request.ivivc_options is not None
                 and request.ivivc_options.get('approach_id', 'approach2') == 'approach2')
    with reuse_component_fits(enabled=reuse):
        results, summaries = {}, {}
        candidate_count = len(request.candidates)
        final_assessment = 'ivivc' if request.ivivc_options is not None else next(reversed(recovery_settings))
        for candidate_index, (candidate_id, design) in enumerate(request.candidates.items(), 1):
            def report(assessment, completed=0):
                if progress_callback is not None:
                    progress_callback(dict(
                        stage='simulating',
                        completed=(candidate_index - 1) * count + (
                            completed if assessment == final_assessment else 0),
                        total=candidate_count * count,
                        candidate_index=candidate_index, candidate_count=candidate_count,
                        assessment=assessment, assessment_completed=completed, assessment_total=count))

            report('observations')
            batches, observations, observation_errors = _candidate_observations(
                design, existing, references, plans, count)
            recovery = {}
            for side, settings in recovery_settings.items():
                report(side)
                recovery[side] = assess_curve_recovery(
                    observations[side], model_name=environments[side].recovery_model_name,
                    true_curves=recovery_truth[side], input_errors=observation_errors[side], **settings,
                    progress_callback=lambda done, total, side=side: report(side, done),
                )
            for side, error in truth_errors.items():
                for row in recovery[side].errors:
                    row['reference_truth'] = error
            metadata = dict(common, design_label=candidate_id,
                            calibration_measurement_noise_simulated=any(
                                len(getattr(design, side + '_times')) for side in _ENVIRONMENTS),
                            future_observation_variability_included=False,
                            weighting='fixed_at_central_reference')
            for side in _ENVIRONMENTS:
                model = getattr(design, side + '_observation_model')
                metadata[side + '_additional_times'] = getattr(design, side + '_times').copy()
                metadata[side + '_observation_model'] = None if model is None else model.to_metadata()
                metadata[side + '_existing_rows'] = 0 if existing[side] is None else len(existing[side].time)
            ivivc = None
            if request.ivivc_options is not None:
                report('ivivc')
                ivivc = _assess_candidate_ivivc(
                    batches, observations, observation_errors, options=request.ivivc_options,
                    references=references, plans=plans, truth=truth, metadata=metadata,
                    progress_callback=lambda done, total: report('ivivc', done))
            results[candidate_id] = CombinedSimulationResult(
                batches, observations, observation_errors, recovery, ivivc, counts[candidate_id], metadata)
            summaries[candidate_id] = {
                'recovery': {side: summarize_curve_recovery(result) for side, result in recovery.items()},
                'ivivc': None if ivivc is None else summarize_calibration_simulation(ivivc),
            }
        if progress_callback is not None:
            progress_callback(dict(stage='summarizing', completed=candidate_count * count,
                                   total=candidate_count * count))
        return CombinedSimulationComparison(plans, results, summaries,
                                            metadata=dict(common, design_labels=tuple(request.candidates)))
