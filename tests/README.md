# Regression checks

With the app requirements and pytest installed, run from the project directory:

```bash
python -m pytest -q --durations=0 --durations-min=0.1
```

The tests cover complete numerical tables, method availability, mathematical
equations, preprocessing and CV metadata, prediction/error-bar fidelity, and
request-to-report handling. Full request and plotting checks explicitly skip
when the corresponding app dependencies are unavailable.

For the browser payload functions, using Node.js:

```bash
node tests/test_report_export.cjs
node tests/test_accessibility_descriptions.cjs
```

The browser check verifies that all rows are retained, author text is preserved,
selection rationales stay with the correct report, and missing images remain
explicit. The accessibility check distinguishes parameter-uncertainty intervals
from descriptive CV-refit shading. Neither check requires installing JavaScript packages.

## Response-value ratio uncertainty

Run the full suite with `python -m pytest`. The targeted checks are:

```bash
python -m pytest tests/test_value_ratio_uncertainty.py tests/test_value_ratio_outputs.py tests/test_report_metadata.py tests/test_report_content.py
```

These cover parameter-only percentile propagation, non-unit ratio scaling,
pointwise validity, denominator safeguards, reproducibility, response-unit
invariance, and fidelity of plots/downloads/reports. They do not establish
frequentist coverage of the local parameter approximation on real datasets.

## Approach 2 model pairs

Run the focused integration check with the app requirements and pytest installed:

```bash
python -m pytest -q tests/test_model_pair_integration.py
```

This checks public-core predictions and the example's CSV/JSON outputs. The
request-to-report check also exercises pair-row submission, comparisons and
selected Word/Excel outputs; it skips when the full web/report runtime is unavailable.

For the complete model-pair regression group and browser selection/download checks:

```bash
python -m pytest -q tests/test_model_pair_*.py
node tests/test_model_pair_editor.cjs
node tests/test_model_pair_downloads.cjs
```

The runnable synthetic example uses different model shapes and parameter counts:

```bash
python -m examples.approach2_model_pairs --output-dir mixed-pair-example
```

It writes calibration and prediction inputs, fitted parameters, method-specific
outputs and a numerical summary. These checks demonstrate software behavior;
they do not establish interval coverage or the credibility of a particular IVIVC.

## Combined study design

Run the Combined request, simulation, generation, and presentation checks with
the application dependencies installed:

```bash
python -m pytest -q \
  tests/test_combined_study_request.py \
  tests/test_combined_design_simulation.py \
  tests/test_design_combined*.py

node --test \
  tests/test_design_frontend.cjs \
  tests/test_design_combined_inputs.cjs \
  tests/test_design_combined_views.cjs \
  tests/test_design_combined_comparison.cjs \
  tests/test_design_combined_inspection.cjs \
  tests/test_design_plots.cjs
```

The numerical checks cover shared observations across selected assessments,
unchanged historical precision, additional-time counts, source/update semantics,
generation constraints, and replicate expansion. Presentation checks retain
candidate identity, unavailable outcomes, and the correct metric denominators.
The JavaScript tests check submitted state, request freshness, explicit
combinations, copying the intended generated variant, and the selected
effort/outcome plot data, matrix slices, five-candidate inspection, recovery-key
colors, reserved plot heights through resize/replacement, PNG download settings,
and unavailable-value handling. They do not establish visual alignment or
live-browser behavior; manual recovery sizing, legend, and actual PNG download
checks are in `docs/design_frontend.md`.

For the predicted in vivo points shown with IVIVC-derived references:

```bash
python -m pytest -q tests/test_design_ivivc_prediction_points.py tests/test_design_combined_model_reference_presentation.py
```

These checks retain the actual nominal prediction coordinates through reference
fitting and updating, and keep markers separate from interpolation knots,
extrapolated curves, and retained measurements.

For Combined recovery medians and the retained distribution details:

```bash
python -m pytest -q tests/test_design_combined_comparison.py tests/test_design_combined_local_details.py
```

These checks distinguish the median from the mean using skewed study outcomes,
retain unavailable-study denominators and tail summaries, and preserve the
separate IVIVC aggregation rules.

For a change to the shared routes or controls, include the planning and
calibration route tests:

```bash
python -m pytest -q \
  tests/test_design_planning_routes.py \
  tests/test_design_calibration_routes.py
```

HTTP tests may skip when Flask or another required app dependency is absent.
Inspect the test summary before treating a partial-runtime run as request-level
verification. Use the full suite for broader release checks; do not add separate
tests that freeze explanatory wording or incidental panel placement.

## Coverage and runtime

Numerical and structured-report tests cover model/method combinations. The
ordered-pair/method report matrix remains in `test_model_pair_report_content.py`;
actual Word generation covers representative response/time outputs, reversed
component roles, and fit-only reporting. The full request workflow checks all
six structured selections and serializes three representative Word/Excel
exports. Supplied errors, replicate counts, interval bounds, and unavailable
statuses are checked in structured output and representative Word/Excel exports.

Inverse-caution placement, escaping, and plot-unavailable behavior use the real
page renderer in `test_model_pair_results.py`, not template-source fragments.
Chart checks protect meaningful series/axis descriptions and escaping rather
than every punctuation variant. Real POC planning and timing workflows remain,
without rerunning every illustrative model combination.

Compare full-suite timings on the same machine and environment. Do not reduce
simulation counts in statistical checks or hide tests behind new markers just
to shorten a run. `unittest discover` alone does not run the pytest functions.


### Shared demonstration runs

The calibration POC tests reuse three lazily calculated session fixtures: the
same two-/three-trial Approach 2 runs and three-trial Approach 1 run previously
calculated separately for numerical and reporting checks. Each consuming test
class gets its own copy of mutable inputs, fits, evaluated trajectories,
summaries, and result containers. Only frozen preprocessing-source snapshots
with read-only arrays are shared. Fresh seeded-repeat and changed-count checks
remain independent calculations, not cached calls to the numerical API. These tests use pytest,
including when the individual files are executed directly.

The mixed-planning fixture also covers two study sizes in its adaptive-measured
mode. Both optimizers and Monte Carlo calculations are real; the extra size is
reused by the shared-plan check. The ground-truth invariance check reuses a
completed baseline and recalculates the altered curve. Only the dedicated
scenario-dispatch test stubs its downstream planning operation. Adaptive
candidate-policy checks use the smaller normalized reference model, while model
families, four-parameter/underdetermined fits and refinement retain their focused
coverage in the preset, design-size-evolution and optimizer tests.


### Behavior rather than wording

Prefer numerical reference values, structured statuses, data/selection identity,
complete exports, escaping, and usable accessible controls over copies of prose
or assertions about a private helper's exact call sequence. Report-table titles
and field names may still be used to find the data under test; explanatory
sentences and punctuation are not test contracts. A supplied label, filename,
error, or caution can be used as a sentinel to check correct routing or escaping.

Do not add tests that read guide/help source only to look for literal sentences,
freeze an obsolete control's absence, or prescribe incidental panel/column
placement and collapse defaults. Documentation accuracy and interpretation
caveats require documentation review; numerical tests do not verify those words.
Retain real rendering smoke checks and checks that the presented data match
calculations. Before adding another integration case, identify the distinct
behavior it protects rather than repeating a supported example combination.
