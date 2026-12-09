"""Inputs and sampling counts for combined study-design assessments.

These contracts consume prepared data on compatible time and response scales.
They do not preprocess data, generate schedules, fit models, or simulate studies.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from ivivc_core import TimeCourse, get_model_spec

from .calibration_performance import _validate_assessment_options
from .calibration_simulation import CalibrationDesign
from .types import ReferenceTrajectoryEnsemble


_ENVIRONMENTS = ('in_vitro', 'in_vivo')
_TIME_ATOL = 1e-12  # Same membership tolerance as scheduling and SimulationPlan.


def _existing_times(existing):
    if existing is None:
        return np.empty(0)
    if not isinstance(existing, TimeCourse):
        raise TypeError('Existing observations must be a TimeCourse or None.')
    time = np.asarray(existing.time, dtype=float)
    response = np.asarray(existing.value, dtype=float)
    if not len(time) or not np.isfinite(time).all() or not np.isfinite(response).all():
        raise ValueError('Existing observations require prepared, nonempty finite rows; '
                         'use None for an absent dataset.')
    return np.unique(time)


def _distinct_proposals(times):
    if np.any(np.diff(times) <= _TIME_ATOL):
        raise ValueError('Proposed times must be distinct at the 1e-12 time tolerance; '
                         'use replicate counts for repeated measurements.')


@dataclass(frozen=True)
class SamplingCounts:
    """Resource counts for one environment, without inferring historical n.

    Existing mean rows may have unknown replicate counts. Only new measurements
    are counted here; historical rows, SD/SEM, and counts remain untouched.
    """

    existing_distinct_times: int
    proposed_measurement_times: int
    additional_distinct_times: int
    new_measurements: int

    @property
    def repeated_existing_times(self) -> int:
        return self.proposed_measurement_times - self.additional_distinct_times

    @property
    def total_distinct_times(self) -> int:
        return self.existing_distinct_times + self.additional_distinct_times


def count_candidate_sampling(
    design: CalibrationDesign,
    *,
    existing_in_vitro: TimeCourse | None = None,
    existing_in_vivo: TimeCourse | None = None,
) -> dict[str, SamplingCounts]:
    """Count proposed sampling against retained observations in each environment.

    References are deliberately absent from this interface: their coordinates
    are not completed observations. A new baseline consumes an additional-time
    slot. A proposed time matching history adds replicates but no distinct time.
    Matching uses rtol=0, atol=1e-12; ambiguous matches are rejected without
    rounding coordinates or pooling historical rows.
    """
    if not isinstance(design, CalibrationDesign):
        raise TypeError('A combined candidate must be a CalibrationDesign.')
    counts = {}
    for side, existing in zip(_ENVIRONMENTS, (existing_in_vitro, existing_in_vivo)):
        history = _existing_times(existing)
        times = getattr(design, side + '_times')
        model = getattr(design, side + '_observation_model')
        _distinct_proposals(times)
        matches = np.isclose(times[:, None], history[None, :], rtol=0., atol=_TIME_ATOL)
        if np.any(matches.sum(axis=1) > 1) or np.any(matches.sum(axis=0) > 1):
            raise ValueError(f'Proposed {side} times ambiguously match existing coordinates '
                             'at the 1e-12 time tolerance.')
        if model is not None and isinstance(model.replicates_per_time, (bool, np.bool_)):
            raise ValueError('New replicate counts must be positive integers, not booleans.')
        counts[side] = SamplingCounts(
            existing_distinct_times=len(history),
            proposed_measurement_times=len(times),
            additional_distinct_times=int(np.count_nonzero(~matches.any(axis=1))),
            new_measurements=len(times) * (int(model.replicates_per_time) if model else 0),
        )
    return counts


@dataclass(frozen=True)
class CombinedEnvironment:
    """Retained observations, generating reference, and independent analysis model.

    ``existing`` contains only observations to include in candidate fits.
    ``reference`` defines expected behavior; its source provenance stays in its
    metadata. It need not come from a parametric model. A recovery model of None
    leaves independent curve recovery unrequested for this environment.

    Prepared datasets and references are retained by reference, without changing
    their arrays or uncertainty. Simulation will copy observations when assembling
    each study. This also preserves identity for target/calibration validation.
    """

    existing: TimeCourse | None = None
    reference: ReferenceTrajectoryEnsemble | None = None
    recovery_model_name: str | None = None

    def __post_init__(self):
        _existing_times(self.existing)
        if self.reference is not None and not isinstance(self.reference, ReferenceTrajectoryEnsemble):
            raise TypeError('reference must be a ReferenceTrajectoryEnsemble or None.')
        if self.recovery_model_name is not None:
            if not isinstance(self.recovery_model_name, str) or not self.recovery_model_name:
                raise TypeError('recovery_model_name must be a registered model name or None.')
            get_model_spec(self.recovery_model_name)


@dataclass
class CombinedStudyRequest:
    """Explicit candidates and selected assessments for the third analysis task.

    Candidate keys are caller-assigned string identities, independent of their
    order or schedule. Values reuse CalibrationDesign. The candidate mapping is
    copied; its designs, environment datasets, and references are retained.

    Curve recovery is selected by each environment's recovery_model_name.
    Optional ``ivivc_options`` uses the existing calibration-assessor keywords,
    including Approach 2 model_pair and independent target prediction inputs.
    It is validated and copied without fitting. Calibration data belong in the
    environments, allowing either or both environments to be prospective.

    Missing generating references and absent assessment data are configuration
    errors. Sparse data and possible fit failures remain assessment outcomes.
    A fixed environment need not have a reference solely to provide truth-based
    metrics; those metrics can remain unavailable in the subsequent assessment.
    """

    candidates: Mapping[str, CalibrationDesign]
    in_vitro: CombinedEnvironment | None = None
    in_vivo: CombinedEnvironment | None = None
    ivivc_options: Mapping[str, object] | None = None

    def __post_init__(self):
        if not isinstance(self.candidates, Mapping) or not self.candidates:
            raise ValueError('Supply at least one identified combined candidate.')
        candidates = dict(self.candidates)
        for candidate_id, design in candidates.items():
            if (not isinstance(candidate_id, str) or not candidate_id.strip()
                    or candidate_id != candidate_id.strip()):
                raise ValueError('Candidate identities must be nonempty strings without outer whitespace.')
            if not isinstance(design, CalibrationDesign):
                raise TypeError('Each combined candidate must be a CalibrationDesign.')
        environments = {side: getattr(self, side) for side in _ENVIRONMENTS}
        for side, environment in environments.items():
            if environment is not None and not isinstance(environment, CombinedEnvironment):
                raise TypeError(f'{side} must be a CombinedEnvironment or None.')
        if self.ivivc_options is None and not any(
            environment is not None and environment.recovery_model_name is not None
            for environment in environments.values()
        ):
            raise ValueError('Select curve recovery for an environment or an IVIVC assessment.')

        options = self.ivivc_options
        # Check original objects before the shared validator copies the target.
        target = options.get('prediction') if isinstance(options, Mapping) else None
        if target is not None and any(
            environment is not None and target is environment.existing
            for environment in environments.values()
        ):
            raise ValueError('Target prediction measurements must be independent of calibration measurements.')
        if options is not None:
            options = _validate_assessment_options(options)

        for side, environment in environments.items():
            history = None if environment is None else environment.existing
            reference = None if environment is None else environment.reference
            assessed = options is not None or (
                environment is not None and environment.recovery_model_name is not None)
            # A shared simulation plan must resolve times uniquely across candidates.
            master = np.unique(np.concatenate([
                getattr(design, side + '_times') for design in candidates.values()]))
            _distinct_proposals(master)
            for candidate_id, design in candidates.items():
                times = getattr(design, side + '_times')
                if len(times):
                    if reference is None:
                        raise ValueError(f'{candidate_id}: proposed {side} measurements require a generating reference.')
                    lower, upper = reference.supported_time_range
                    if times[0] < lower or times[-1] > upper:
                        raise ValueError(f'{candidate_id}: proposed {side} times extend beyond the reference domain.')
                elif assessed and history is None:
                    raise ValueError(f'{candidate_id}: the {side} assessment requires existing or proposed observations.')

        self.candidates = candidates
        self.ivivc_options = options
        self.sampling_counts()  # Validate historical matches without changing inputs.

    def sampling_counts(self) -> dict[str, dict[str, SamplingCounts]]:
        """Return separate environment counts, keyed by stable candidate identity."""
        return {
            candidate_id: count_candidate_sampling(
                design,
                existing_in_vitro=None if self.in_vitro is None else self.in_vitro.existing,
                existing_in_vivo=None if self.in_vivo is None else self.in_vivo.existing,
            )
            for candidate_id, design in self.candidates.items()
        }
