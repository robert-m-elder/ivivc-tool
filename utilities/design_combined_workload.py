"""Request budgets for Combined comparisons, separate from calibration limits."""

from .design_calibration import (
    _candidate_budget, _validate_prediction_and_workload,
)

# Candidate expansion and the browser use this single count limit. Numerical
# work is also bounded independently by studies and propagated point draws.
MAX_EXPANDED_CANDIDATES = 100
MAX_CANDIDATE_SIMULATIONS = 20000
MAX_PROPAGATION_DRAWS = 10000000
MAX_POINT_DRAWS = 100000000


def combined_workload_limits():
    """Expose the request limits for the browser's pre-calculation summary."""
    return dict(candidates=MAX_EXPANDED_CANDIDATES,
                recovery_candidate_simulations=MAX_CANDIDATE_SIMULATIONS,
                ivivc_candidate_simulations=MAX_CANDIDATE_SIMULATIONS,
                ivivc_propagation_draws=MAX_PROPAGATION_DRAWS,
                ivivc_point_draws=MAX_POINT_DRAWS)


def validate_combined_workload(settings, candidates, *, prediction=None,
                               existing_in_vitro=None, existing_in_vivo=None):
    """Check requested work before fitting, including candidates that may fail.

    Recovery and IVIVC use the same study budget. IVIVC additionally bounds
    propagated draws and evaluated point draws. These Combined-specific count
    budgets leave calibration limits unchanged and do not predict runtime.
    Preview generates schedules without simulation or IVIVC assessment.
    """
    preview = settings['generation_only']
    ivivc = settings['assess_ivivc']
    limit = MAX_CANDIDATE_SIMULATIONS
    points = 0
    if not preview:
        _candidate_budget(settings, candidates, max_candidate_simulations=limit,
                          max_propagation_draws=MAX_PROPAGATION_DRAWS)
        if ivivc:
            points = _validate_prediction_and_workload(settings, candidates, prediction=prediction,
                existing_in_vitro=existing_in_vitro, existing_in_vivo=existing_in_vivo,
                max_point_draws=MAX_POINT_DRAWS)
    simulations = 0 if preview else settings['n_simulations']
    draws = settings['interval_draws'] if ivivc else 0
    studies = len(candidates) * simulations
    return dict(
        candidate_count=len(candidates), simulated_studies_per_candidate=simulations,
        candidate_simulations=studies, ivivc_draws_per_fit=draws,
        ivivc_propagation_draws=studies * draws, ivivc_evaluation_points=points,
        ivivc_point_draws=studies * draws * points,
        limits=dict(candidates=MAX_EXPANDED_CANDIDATES, candidate_simulations=limit,
                    ivivc_propagation_draws=MAX_PROPAGATION_DRAWS, ivivc_point_draws=MAX_POINT_DRAWS),
    )
