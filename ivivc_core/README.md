# IVIVC numerical core

`ivivc_core` contains the reusable numerical backend shared by the existing
IVIVC application and future study-design modules. It intentionally does not
create Plotly figures, HTML, Word reports, or Flask objects.

The current browser and CLI continue to use `engine.py`, which acts as a
compatibility and presentation facade over these functions.

## Data-flow overview

```text
raw arrays
    -> prepare_data / prepare_time_course
    -> PreparedIVIVCData or TimeCourse
    -> fit_time_course or fit_ivivc
    -> ProfileFit / IVIVCAnalysis
    -> predict_in_vivo
    -> PredictedTrajectory
    -> generate_trajectory_ensembles
    -> TrajectoryEnsemble
```

All arrays passed to fitting and prediction functions are assumed to be on the
same analyzed scale. The public API does not silently apply or reverse
normalization, scaling, or interpolation.

The experimental-uncertainty representation, preprocessing transport, weighted
Approach 2 calibration, fitted uncertainty summaries, and prediction-input
propagation are documented in
[Supplied observation uncertainty](OBSERVATION_UNCERTAINTY.md). The browser and CLI
expose constant or named-column SD/SEM inputs for Approach 2. See the
[repository README](../README.md) and [guide source](../docs/user_guide.tex) for
user-facing controls and command-line examples; direct backend callers use the
typed inputs described below.

Preprocessing accepts `one_minus` to apply `1 - response` after the selected
normalizations and before logarithmic scaling or interpolation. It applies to
each supplied profile and records its fixed reference value of 1 in preprocessing
metadata. Already fractional inputs need no other normalization for this option.

Approach 2 also provides `exponential_normalized`, `double_exponential_normalized`,
and `stretched_exponential_normalized`. These fix amplitudes or their sum at 1;
they do not transform the input data. 

`logistic_logistic` and `logistic_logistic_normalized` are Approach 2 models
combining two decreasing logistic components, each normalized by its own value
at time zero. The standard parameters are `A, w, t1, t2, k1, k2`; the normalized
variant fixes `A=1`. Fits constrain `A >= 0`, `0 <= w <= 1`, and both rates to be
positive. Midpoints may precede zero. Both forms approach zero at long times
and use the existing generic tau and inverse calculations. Component labels are
interchangeable, and overlapping transitions may leave parameters poorly identified.

## In vivo-only fitting

```python
from ivivc_core import fit_time_course

fits = fit_time_course(
    time,
    response,
    model_names=["exponential", "stretched_exponential"],
    selected_metrics=["r_squared", "rmse", "aicc"],
    analysis_config={"cv_scheme": "leave_one_timepoint_out"},
    approach_id="approach2",
)

exponential_fit = fits.results["exponential"]
failed_models = fits.errors
```

`fit_time_course` is the intended entry point for measured in vivo data in the
study-design workflow. Candidate models are independent: unless `fail_fast=True`,
one failed model is recorded in `errors` without discarding successful fits.

## Paired IVIVC fitting

```python
from ivivc_core import fit_ivivc, prepare_data

prepared = prepare_data(
    in_vitro_time,
    in_vitro_response,
    in_vivo_time,
    in_vivo_response,
    selected_interpolation=["none"],
)

analysis = fit_ivivc(
    prepared,
    selections=[
        "approach1:linear",
        "approach2:exponential",
    ],
    selected_metrics=["r_squared", "rmse", "aicc"],
    analysis_config={"cv_scheme": "shuffle_split"},
)
```

Selection keys intentionally match the existing application. Approach 1 stores
a fitted time-to-time relationship. Approach 2 stores separate in vitro and in
vivo profile fits. Approach 3 has no parametric fit and is represented only when
explicitly selected.

### Approach 2 pair identity

The numerical core represents an ordered pair with
`Approach2ModelPair(in_vitro_model, in_vivo_model)`. Its canonical key preserves
`approach2:exponential` when both models are Exponential. Different models use
`approach2:exponential|stretched_exponential`, in in vitro/in vivo order.
Standard and Normalized model identifiers remain distinct.

`parse_selection` validates the registered models and returns the approach plus
a model name (Approach 1), an `Approach2ModelPair` (Approach 2), or `None`
(Approach 3). An explicit identical pair such as
`approach2:exponential|exponential` resolves to the legacy key; `fit_ivivc`
does not fit it again when that same selection is already present.

An Approach 2 `IVIVCModelFit.model_pair` is derived from its component fits.
The existing `model_name` is the common model for identical pairs and `None`
for mixed pairs. Result identity does not check registry eligibility, so
manually supplied profile fits retain their existing use independently of
the selectable model list.

`fit_ivivc` supports explicitly selected mixed pairs. It fits each distinct
environment/model component once per analysis and reuses it across pairs.
Each component keeps its own parameters, covariance, cross-validation results,
and supplied observation uncertainty. Failed attempts are also retained so
another pair does not repeat the same unsuccessful fit. Affected pair errors
identify the environment and model; unrelated pairs can still succeed unless
`fail_fast=True`.

Reused components reference the same `ProfileFit` object. Treat these as shared
result data; make an independent copy before editing a component for one pair.
There is no fit cache across separate analyses or different data/settings.

For example, `selections=["approach2:exponential",
"approach2:exponential|stretched_exponential"]` fits the in vitro Exponential
component once and the two different in vivo components separately.

Mixed pairs support all three Approach 2 methods through `predict_in_vivo` and
`generate_trajectory_ensembles`: `value_ratio`, `tau_ratio`, and
`observed_response_inverse`. Each method retains its numerical availability
checks. An unavailable time constant or inverse mapping does not remove a
usable result from another method.

The browser/CLI retains its same-model inputs and presentation, using the shared
component fitter and pair-aware prediction calculations internally. Mixed-pair
presentation and the additional-pair UI are subsequent development steps.

## Central predictions and complete uncertainty draws

```python
from ivivc_core import (
    TimeCourse,
    generate_trajectory_ensembles,
    predict_in_vivo,
)

prediction = TimeCourse(prediction_time, prediction_response)

central = predict_in_vivo(
    analysis,
    prediction,
    methods={"approach2": ["value_ratio", "tau_ratio"]},
)

ensembles = generate_trajectory_ensembles(
    analysis,
    prediction,
    methods={"approach2": ["value_ratio", "tau_ratio"]},
    n_samples=1000,
    random_state=12345,
)
```

`PredictedTrajectory` contains one central in vivo trajectory.
`TrajectoryEnsemble` retains complete joint draws across all prediction times;
it does not treat pointwise uncertainty bounds as independent observations.
Approach 3 has no fitted covariance and therefore yields a deterministic
one-draw ensemble.

### Response-value ratio uncertainty

The response ratio is the fitted in vivo response divided by the fitted in vitro
response at each prediction time. Each environment uses its own model function,
parameter order, covariance, and parameter constraints. The prediction input's
response is multiplied by this ratio once.

The three low-level functions `predict_value_ratio`,
`predict_value_ratio_with_uncertainty`, and `sample_value_ratio_trajectories`
accept `model_pair=Approach2ModelPair(...)`. The existing `model_name=...` call
form remains supported for identical models. Supplying both forms is allowed
only when they describe the same identical pair; contradictions are argument
errors and do not become unavailable-interval results.

For mixed Approach 2 prediction outputs, `model_name` is `None` and
`trajectory.auxiliary["model_pair"]` records `in_vitro_model` and `in_vivo_model`.
Ensembles also retain this dictionary in `ensemble.metadata["model_pair"]`.
The API result key includes the ordered pair and prediction method. Identical
pairs retain the existing common `model_name` and metadata shape.

`predict_value_ratio` remains the point-only operation.
`predict_value_ratio_with_uncertainty` (also used by `predict_in_vivo`) returns
`value_lower`/`value_upper` and per-point diagnostics in `auxiliary`. It samples
the two parameter vectors independently from their fitted normal covariance
approximations and takes pointwise percentiles of **input response times ratio**.
Input times are fixed. Optional supplied response SD/SEM contributes independent
normal input draws once per original row. No residual noise is added;
future-observation noise is optional.
The center is the fitted-parameter prediction, not the Monte Carlo mean. These
are, by default, approximate propagated-uncertainty intervals, not future-observation
prediction intervals or simultaneous bands. Model choice, preprocessing, and
transferability of the fitted relationship are not included.

Use `random_state` on the low-level wrapper for repeatable draws. Browser and CLI
response-ratio plots use 1,000 draws, 95% intervals, and seed 12345.
Covariance/sampling failures retain
usable central predictions but mark intervals unavailable. No denominator floor
or physical-response clipping is applied. A pointwise interval is withheld if
any requested draw is unusable there or the denominator's sampled equal-tailed
interval includes zero (a conservative display safeguard, not a formal ratio
confidence procedure). Statuses, draw counts, denominator bounds, and sampling
errors are retained, rather than silently conditioning on valid draws.

The ratio ensemble preserves partially finite rows for these pointwise checks.
Its `valid_draws` mask still identifies **complete** finite trajectories for
study-design callers; observation-noise simulation remains separate.

### Time-constant and observed-response inverse prediction

`predict_tau_ratio`, `sample_tau_ratio_trajectories`, `predict_inverse_response`,
and `sample_inverse_response_trajectories` accept the same `model_pair` and
legacy `model_name` forms described above.

Time-constant scaling uses `tau_in_vivo / tau_in_vitro`. Each integral and its
sampled values use that environment's own model and parameter distribution.
Existing model support and integration checks still apply. Both time constants
and their ratio must be finite and positive; mixed failures identify the
affected environment/model. Extreme ratios that overflow or underflow are
unavailable in both point predictions and ensembles. An unavailable interval
can still leave a usable central prediction.

Observed-response inverse mapping uses the selected in vivo model, parameters,
and covariance. The in vitro model remains part of the pair's provenance but
does not enter this calculation. Pairs sharing an in vivo fit therefore have
the same nominal inverse result for the same prediction inputs and settings.
Finite Monte Carlo bounds can differ because the existing ensemble dispatcher
assigns separate random streams to separate requested results; no cross-pair
draw cache is introduced. Inverse extrapolation, failed-draw accounting, and
conditional/strict interval policies retain their existing definitions.

Time-constant scaling carries input-response uncertainty on the response axis;
its time intervals still depend only on calibration. Inverse mapping uses the
same sampled response for its mapped time and response value.
Both methods report input-only response-axis bounds analytically from the
supplied normal SD/SEM. Prediction measurements must be independent of the
calibration measurements. Approach 1 and 3 reject supplied input errors per
selected method, retaining successful Approach 2 results in mixed batches.

`study_design_core.reference_from_ivivc` can convert an explicitly selected
mixed-pair ensemble into a reference. It retains both model names in
`ivivc_calibration_model_pair` metadata; the singular `ivivc_calibration_model`
is `None` for mixed pairs. Identical pairs retain their existing common name
and metadata shape. This backend support adds no study-design pair-selection
controls or additional observation noise.

## Error handling

Low-level numerical functions such as `fit_profile` raise their original
exceptions. Batch-oriented public functions return structured `AnalysisError`
records by default. Set `fail_fast=True` while debugging or when any failure
should abort the operation.

## Compatibility boundary

Backend code for a new module should import from `ivivc_core`, not from
`engine.py`. Existing UI code can continue to import `preprocess_data`,
`process_data`, and `process_predictions` from `engine.py`; their legacy return
contracts are preserved by adapters in that facade.

### Time-constant availability

`ProfileFit.tau_estimate` is evaluated at the fitted parameters by one generic,
checked `quad` calculation (default tolerances, `limit=100`). Unsupported models,
integration warnings, invalid evaluations/results, or nonpositive tau produce
NaN, with a reason in `tau_diagnostics`; they do not invalidate the profile fit.
`tau_sd` is separate: sampling failure or any invalid sampled tau produces NaN
uncertainty while retaining a valid central estimate. The fitting API uses 50
draws and seed 12345 for the tau table. Plotted tau-ratio intervals separately
propagate 1,000 pairs of parameter draws; table-SD availability is not their
gate. Valid time-scaled points remain available if the new propagation fails.
Trajectory ensembles use the same checked evaluator and retain invalid-draw
masks; no model-specific formulas or custom convergence search are introduced.
The numerical safeguards are not a guarantee of convergence for arbitrary
functions. The table retains its local tau interval; plotted intervals follow
the shared percentile convention below.


## Common plotted parameter uncertainty

`ivivc_core.intervals.curve_parameter_intervals` and `parameter_interval_summary`
provide pointwise equal-tailed bounds and diagnostics. Browser and CLI fitting
plots, response-ratio predictions, and tau-ratio predictions request 1,000
covariance-aware normal parameter draws; inverse predictions request 100. These
calculations use seed 12345, with requested/valid counts and sampling status
retained in prediction metadata. No residual noise is added; future-measurement
noise is included only when explicitly selected in the browser, CLI, or backend option
[described here](OBSERVATION_UNCERTAINTY.md#optional-future-in-vivo-measurements-backend).
Supplied prediction-input SD/SEM is propagated separately as described above.
Separate fits are sampled independently. The center remains the fitted-parameter
calculation; percentile bounds can exclude it and are never moved to fit error-bar
geometry.

The public `predict_in_vivo` API instead defaults to `n_samples=1000` and forwards
that setting to every selected parametric method, including inverse mapping.
`generate_trajectory_ensembles` also defaults to 1,000 draws. Direct numerical
wrappers have their own signature defaults; pass `n_samples` and `random_state`
explicitly when a caller needs a particular sampling convention.

All requested draws must be usable at a point for its interval to be displayed,
except for inverse time intervals and their optional future-response intervals.
These allow a conditional interval when the configured minimum fraction of
requested draws maps successfully at that point (stock threshold: 95%).
If any draws fail, its bounds enclose the middle 95% of successful mappings,
not all requested outcomes; the status, counts, policy, and threshold are retained.
Whole-trajectory validity masks remain separate for study-design callers.
`predict_in_vivo` has an optional `random_state` to control reproducibility. Low-level
`predict_time_mapping` remains central-only unless `include_uncertainty=True`.
`predict_tau_ratio` requires both fitted parameter mappings/covariances for its
intervals; legacy tau values alone still supply central times, not intervals.
The legacy `generate_prediction_bands` accepts but ignores `residuals` and now
returns parameter-only bounds; new callers should use the diagnostic-aware
helper. The inverse helper likewise ignores its legacy residuals argument.

Inverse mapping uses one generic mapper (`ivivc_core.inverse`) for central and
sampled calculations, including trajectory-ensemble draws. It checks a finite,
numerically monotonic calibration grid, then searches the indicated continuation
using the configured number of doubling extensions and Brent roots. The default
is three extensions; grid density is configurable, with at least 101 calibration
points and at most 129 points per extension.
There is no response clipping or model-specific inverse. Plateaus/rounded tails,
nonmonotonic continuations, nonfinite domains and unresolved roots are explicit
unavailable statuses. These checks establish numerical support on the examined
branch, not global mathematical uniqueness. The finite search budget is not a
physical endpoint. An invalid distant target cannot alter an earlier result.

Low-level inverse functions accept `allow_extrapolation`, `minimum_time` (default
0) and `max_expansions` (default 3). Use `minimum_time=None` for transformed time
coordinates such as log10 time. The public API and Flask adapter apply this choice
from **applied** scaling metadata. A negative calibration minimum on unlogged
coordinates remains allowed; the app does not invent a domain excluding data.
Failed sampled inverses are counted by reason. In `ivivc_core.predictions`,
`DEFAULT_INVERSE_INTERVAL_POLICY="conditional"` and
`DEFAULT_INVERSE_MIN_VALID_FRACTION=0.95` control the backend defaults, including
browser and CLI runs. Set the policy to `"strict"` to require every draw; restart
the app after editing these defaults. Low-level prediction functions accept
`interval_policy` and `min_valid_fraction` overrides. The public API accepts
`inverse_interval_policy` and `inverse_min_valid_fraction`; for example:

```python
predictions = predict_in_vivo(
    analysis, prediction, inverse_interval_policy="strict",
)
```

These settings affect inverse time intervals and their optional future-response
intervals. Nominal predictions, numerical
searches, and draw counts retain their existing behavior. Extra raw-mass or
raw-response sign constraints are not imposed on normalized/log-transformed
responses.

`annotate_prediction_domain` keeps calibration coverage distinct from numerical
validity. Prediction auxiliary metadata carries ranges, per-point reasons,
point/interval flags and caution messages. The high-level API and app use actual
paired-time fitting ranges for Approach 1, both evaluation-time ranges for
response ratios, input/output time ranges for tau rescaling, and only in vivo
response/time ranges for inverse mapping. Lookup-only Approach 3 remains bounded;
no endpoint-hold or linear extrapolation rule is silently introduced. Plots,
downloads, and reports reuse these annotations. Within-range status is not
validation of transfer between devices or of the underlying model.
Parameter-table and tau-table local intervals and descriptive CV variability
retain their distinct meanings. Normal covariance draws remain a local
approximation, conditional on the preprocessing and model selection; no
interpolation-error or model-discrepancy coverage is claimed. Future-response
intervals additionally depend on the specified measurement-error assumptions.
