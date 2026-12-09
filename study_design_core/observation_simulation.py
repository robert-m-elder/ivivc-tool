"""Generate and assemble one environment's observations without fitting models."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral

import numpy as np

from ivivc_core import TimeCourse

from .calibration_data import append_calibration_observations, _new_calibration_batch
from .types import ObservationModel, ReferenceTrajectoryEnsemble, SimulationPlan


@dataclass
class SimulatedReplicates:
    """Raw draws and the fixed fitting SD for one proposed environment schedule.

    ``values`` has experiment, replicate, and time axes. Noise follows each
    selected generating trajectory; ``fitting_sd`` is individual SD evaluated
    at the central reference. Invalid generated values remain in their trial
    so consumers can record a failure without discarding other trials.
    """

    times: np.ndarray
    values: np.ndarray
    fitting_sd: np.ndarray

    def additions(
        self,
        experiment: int,
        *,
        existing: TimeCourse | None = None,
        source: str = 'simulated_measurements',
    ) -> TimeCourse:
        """Represent one trial's new measurements, without appending history.

        Prospective data use means and SEM. Existing data with supplied
        uncertainty determine the individual/mean interpretation; existing
        data without uncertainty use individual rows. Replicate SD is converted
        to SEM once by the shared batch constructor. No new noise is drawn.
        """
        if (isinstance(experiment, (bool, np.bool_)) or not isinstance(experiment, Integral)
                or not 0 <= experiment < self.values.shape[0]):
            raise IndexError('experiment must identify one of the simulated studies.')
        if existing is not None and not isinstance(existing, TimeCourse):
            raise TypeError('Existing observations must be a TimeCourse or None.')
        kind = ('mean' if existing is None else 'individual' if existing.observation_uncertainty is None
                else existing.observation_uncertainty.response_kind)
        return _new_calibration_batch(
            self.times, self.values[experiment], self.fitting_sd,
            response_kind=kind, source=source,
        )


def generate_observation_replicates(
    reference: ReferenceTrajectoryEnsemble,
    times,
    observation_model: ObservationModel,
    simulation_plan: SimulationPlan,
) -> SimulatedReplicates:
    """Evaluate a supplied simulation plan for one environment, without new RNG.

    Select the plan's trajectory rows, first requested replicate draws, and
    matching time columns. This permits different candidate allocations to
    share observations through the existing plan builder. Neither a companion
    environment nor an IVIVC assessment is required.

    This function does not fit models or catch trial failures. The
    caller retains per-trial failures from ``additions()`` and assembly.
    """
    if not isinstance(reference, ReferenceTrajectoryEnsemble):
        raise TypeError('reference must be a ReferenceTrajectoryEnsemble.')
    if not isinstance(observation_model, ObservationModel):
        raise TypeError('observation_model must be an ObservationModel.')
    if not isinstance(simulation_plan, SimulationPlan):
        raise TypeError('simulation_plan must be a SimulationPlan.')
    times = np.asarray(times, dtype=float)
    if times.ndim != 1 or not len(times) or not np.isfinite(times).all():
        raise ValueError('Proposed times must be a nonempty finite one-dimensional array.')
    if len(np.unique(times)) != len(times):
        raise ValueError('Use replicate counts rather than duplicate proposed times.')
    replicates = int(observation_model.replicates_per_time)
    if simulation_plan.n_replicates < replicates:
        raise ValueError('Simulation plan has too few replicate draws.')
    indices = simulation_plan.trajectory_draw_indices
    if (np.any(indices < 0) or np.any(indices >= reference.n_draws)
            or np.any(~reference.valid_draws[indices])
            or np.any(reference.draw_weights[indices] <= 0)):
        raise ValueError('Simulation plan selects an invalid generating reference draw.')
    columns = simulation_plan.indices_for_times(times)

    expected = reference.evaluate(times, draw_indices=indices)
    noise_sd = observation_model.standard_deviation(expected, times=times)
    normals = simulation_plan.standard_normal_errors[:, :replicates, :][:, :, columns]
    with np.errstate(over='ignore', invalid='ignore'):
        values = expected[:, None, :] + noise_sd[:, None, :] * normals
    fitting_sd = observation_model.standard_deviation(reference.evaluate_central(times), times=times)
    return SimulatedReplicates(times.copy(), values, fitting_sd)


def assemble_observation_batches(
    existing: TimeCourse | None,
    additions: TimeCourse | None,
    *,
    allow_incomplete_precision: bool = False,
) -> TimeCourse:
    """Append copied observations, with an explicit unweighted-fit exception.

    The default requires compatible supplied uncertainty, as in
    ``append_calibration_observations``. When an unweighted assessment permits
    incomplete precision and exactly one batch has uncertainty, assemble
    numerical copies without uncertainty. The original batches keep all their
    SD/SEM and count metadata; callers retain them for provenance before calling
    this helper. No errors are inferred, pooled, or divided by replicate counts.
    """
    if not isinstance(allow_incomplete_precision, (bool, np.bool_)):
        raise TypeError('allow_incomplete_precision must be a boolean.')
    for course in (existing, additions):
        if course is not None and not isinstance(course, TimeCourse):
            raise TypeError('Observation batches must be a TimeCourse or None.')
    if (allow_incomplete_precision and existing is not None and additions is not None
            and ((existing.observation_uncertainty is None)
                 != (additions.observation_uncertainty is None))):
        existing = TimeCourse(existing.time, existing.value, label=existing.label)
        additions = TimeCourse(additions.time, additions.value, label=additions.label)
    return append_calibration_observations(existing, additions)
