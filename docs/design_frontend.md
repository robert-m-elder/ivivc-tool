# Study-design Flask frontend

The study-design interface has a separate Flask entry point and shares the
repository's Python environment with the IVIVC app. The applications use separate entry points and interfaces with a shared numerical backend.

For a workflow guide, see
[Using Combined study design](combined_study_design.md). The sections below
describe input interpretation, calculation behavior, and deployment in detail.

The workspace opens in Combined study design. The task-selector toolbar is
hidden, with its enabled, form-owned select retained for submission and existing
controller hooks. The planning and calibration templates, routes, and task code
remain available for development; their older workflows are described below.
The live setup reads the task as form metadata even while its toolbar is hidden.
Visibility checks still exclude inactive source, model, and assessment controls
from both the setup overview and its calculation map.

## Appearance

The design page loads `static/css/app-theme.css` before its own `design.css`.
Edit the shared theme to change the palette, font family, common corner radii,
or focus colors for both apps. The design stylesheet maps its `--design-*`
variables to those shared settings and keeps its layout and responsive rules
local. It does not load the IVIVC app's `styles.css`.

The header reuses the existing blue FDA logo and favicon. The logo and title
stack on narrow screens. Controls use the shared primary, hover, active, focus,
and error colors; disabled controls keep their disabled appearance. Plot series
and timeline-key colors remain tied to the displayed data and figure builders.
See [Shared app theme](app_theme.md) for the theme definitions and branch rollout.

Input framing is consistent across Study planning, Calibration sampling, and
Combined study design. Main input sections use the same white cards, full
borders, and padding as output sections. White subframes with lighter borders
identify environment groups, individual candidates, and other substantial
subsections. Selected groups inside them use a light neutral-gray surface:
retained observations, expected-behavior inputs, candidate allocations, and
larger timing or advanced groups. The same gray applies to both environments.
Each main section has at most two framed sublevels; individual controls,
upload/mapping internals, and visibility wrappers stay unframed and inherit the
containing surface.

Environment frames retain a blue left border for in vitro or a green left
border for in vivo. A nested group in the same environment context uses a
neutral outline instead of a second accent. Explicit labels identify
opposite-environment source data inside a reference group, so color remains
supplementary. The generic candidate wrapper has no duplicate frame; each
named candidate and the systematic sweep have their own white frame.

Within an environment, the source selector is labeled **Expected behavior
from**, a separate measured-source upload is **Measured source data**, and its
model selector is **Source model**. Fully descriptive dataset names remain in
mapping, errors, and output records. Future-measurement controls retain one
labeled group; wrappers needed for visibility have no separate visual frame.

Each upload's outer disclosure has a full-width **File settings** header with
a larger chevron, neutral background, and border. Its filename, worksheet, and
column/preview status wrap on a separate line beneath the title. Inner mapping
and uncertainty disclosures remain smaller and visually subordinate. The
header remains a native summary: keyboard and pointer toggles collapse the
whole file panel without disabling its active inputs or clearing the upload.
The floating navigation omits the task label for the Combined interface;
retained Study planning and Calibration sampling pages keep their labels.

These styles are scoped to `#design-inputs` in `design.css`. The
`design-input-frame` and `design-input-subframe` classes explicitly select white
and gray groups; DOM nesting and purpose metadata do not automatically create
frames. Shared macros select the appropriate presentation for their context.
`design-environment-group` and `data-input-environment` identify environment
accents, while `data-input-purpose` remains descriptive metadata. Existing
task/source/visibility attributes still control submission and active fields.
Native fieldsets, legends, labels, and validation associations remain available.
Error, warning, focus, disabled, result-panel, and plot-color treatments keep
their existing meanings.

Sampling controls share responsive rows across all three tasks: first
opportunity, last opportunity bound, and step use the same adaptive grid.
Required/fixed times and unavailable times appear side by side where space
permits. With retained observations, the opportunity-start selector and the
policy for new measurements share a row; study planning shows both together
above the opportunity grid. These controls stack on narrow screens. Conditional
first-time fields retain their visibility wrappers and align with neighboring
fields. The milestone baseline remains separate from the time lists and near
the timing-requirements disclosure. This setting defines a reference
response; it does not itself request a measurement.

Study planning and Combined keep required/fixed times, unavailable times, and
the milestone baseline inside a closed **Advanced time inclusion/exclusion
options** disclosure. Combined provides one per environment. Closing these
sections keeps their active settings in the calculation; validation opens the
section containing an invalid field. Combined's headings summarize the current
required times, unavailable times, and milestone baseline per environment;
disabled fields are reported as not applied. Its recovery-endpoint heading uses
the same live summary pattern as Study planning, with separate Combined choices.
Summaries shorten long entries for display without changing the entered values
or applying inactive settings. Advanced calculation settings use the
same light-gray disclosure treatment across all three tasks. Thin rules and
spacing separate active timing requirements, including after earlier rows are
removed, without adding another level of framed boxes.

Subsection headings and table captions use darker, semibold text, with captions
at the normal body size. Captions remain native table captions, including the
empirical time-scale ratio and weight table; no duplicate headings are added.
Explanatory notes retain their smaller, muted treatment. Successfully rendered
plots clear their status message and its empty spacing. The existing live
status region still reports loading, empty results, and unavailable interactive
plots, with numerical and static fallbacks retained.

Selected-design plots reserve the height supplied by their figure specification,
including space for wrapped legend entries. The renderer sets the host height
before drawing, so responsive width changes cannot derive a new height from
the plot's own contents. Unsized figures keep their original CSS sizing; failed
or purged figures release the reserved height. Combined plots keep a fixed
drawing area while their total height grows with selected legend entries.
Recovery plot titles identify the environment and registered
model display name; the duplicate heading is omitted, and internal model keys
remain in the complete settings. IVIVC plots use compact axis labels while
hover text and numerical tables retain the full quantity definitions. The
central generating relation is a neutral dashed 4-pixel line drawn above
candidate curves, with the same emphasis in static fallbacks.

## Run locally

From the repository root, using the project's Python 3.12 environment with
`requirements.txt` installed:

```bash
python design_app.py
```

Open `http://127.0.0.1:5001`. The separate port permits running the IVIVC app
on its usual port at the same time. Debug mode is off by default.
The existing double-click launchers start the IVIVC app; use the command above
to start the design app. Both use the same installed Python dependencies.

For a hosted installation, use the hosting service's normal WSGI configuration
with `design_app:app`, or import `app` from `design_app` as its application
object. The built-in development server is for local use. A future landing
page can link to the two applications without combining their entry points.

The checkout must be importable by the WSGI worker. Templates and static files
are located relative to `design_app.py`, so the worker's current directory need
not be the checkout. Importing `design_app:app` creates the application without
starting the development server. `create_app(config)` is also available for a
host's application factory or a deployment-specific wrapper.

A deployment may serve the app at `/` or mount it at a prefix such as `/design`.
For a prefixed mount, the WSGI server or middleware must set `SCRIPT_NAME` to the
mount prefix and pass the remaining route in `PATH_INFO`. Flask then generates
prefixed links for scripts, styles, uploads, generation, and calculation. Merely
adding a prefix to the public URL without the corresponding WSGI mount is not
sufficient. No proxy-header middleware is enabled automatically.

Allow the web server's request body limit to accommodate the configured Flask
upload limit, including multipart overhead, and allow enough request time for
the selected numerical workload. All work finishes in the same request; a
server timeout does not create a result that can be retrieved later. Reducing
draws, simulated studies, candidate designs, or grid size can shorten a trial
calculation. No session affinity is needed between requests: required files
and settings are submitted each time.

## Calculation and request handling

- `GET /` serves the input and comparison workspace.
- `POST /calculate` imports and validates the current files and settings, then
  completes the selected planning, calibration, or combined comparison within
  that request. It returns server-rendered comparison HTML or field-linked errors.
  Combined requests can opt into streamed progress as described below; ordinary
  JSON clients retain the same response contract.
  The form declares this URL with `url_for`, and the controller reads its
  explicit `action` attribute to retain hosting prefixes. Calculate/Recalculate
  is the single submission action; Enter in a single-line input follows the
  same calculation path. File previews remain separate requests.
- `POST /generate-candidates` returns proposed curve-recovery schedules with a
  review preview for calibration or Combined comparison. Combined imports only
  environments with generated schedules and uses the same preparation path as
  its full comparison. Generation does not run study simulations or assessments.
- **Calculate comparison** supports new studies and additions to completed
  observations, using measured reference data, an IVIVC prediction, or empirical
  time scaling. Timing windows and deadlines can constrain proposed future times.
  The separate **Compare calibration sampling** task compares candidate in vitro
  and in vivo calibration studies through the shared IVIVC workflow.
  **Combined study design** assesses specified or generated candidates for independent curve
  recovery in either environment and optional IVIVC effects. Report generation
  remains unavailable.

JavaScript is required for the workspace. It leaves the input form mounted,
including selected browser files, while a normal request runs to completion.
Displayed results change only after a successful calculation, which replaces
the previous comparison. Validation, network,
and server errors preserve earlier output. Edits during a request are
distinguished from the settings submitted in that request; successful results
retain their original input summary and are marked out of date when needed.
The completed input summary identifies the analysis task and reference source
or varied environment alongside the file interpretations and numerical settings
used for that calculation. It remains tied to the submitted inputs when the
current draft changes.
Combined IVIVC assessments default to model-derived starting points only.
**Advanced calculation settings → IVIVC initialization** offers an unchecked
**Include random starting points** option. Enabling it reveals an additional
start count of 25, accepting 1–200 per fitted model. All model-derived starts
remain included and optimized. Only active assessment controls are validated
and submitted; switching assessments, approaches or tasks preserves the draft
choice. The live setup and map describe the choice with editing links and local
attention for an invalid active count. Completed settings and explanations keep
the submitted policy. This control applies to the assessed IVIVC within each
simulated study; source, reference-building, generation, recovery and legacy
task fitting retain their own initialization settings.
All three tasks begin with concise inputs and interpretation: a description of
what was assessed, key source/model choices, and common calculation context.
The complete input record follows immediately in a closed **Complete settings
used** disclosure; warnings and planning timing exceptions stay visible. File
names, worksheets, mappings, and retained-row information identify the source
data together; a separate
abbreviated filename introduction is omitted. Freshness remains in the existing
comparison status displays.

The top navigation remains visible while scrolling. Its section buttons follow
the selected analysis task and move focus to the corresponding input heading.
Inputs and Comparisons switch views without replacing the form or its selected
files. The bottom calculation bar stays available in either view. It shows
whether a comparison exists and whether it still matches the current inputs;
after a comparison exists, the action is labelled **Recalculate comparison**.
An out-of-date comparison stays available with its original settings.

Requests show a spinner and descriptive text in the bottom bar. Combined
calculations show **Processed X / Y candidate-study simulations**, the current
design and assessment, and that assessment's study count. One candidate-study
counts once after its last selected assessment, including unsuccessful attempts;
in vitro recovery, in vivo recovery and IVIVC do not multiply the total. Earlier
assessments update their subcount while the overall processed count stays fixed.
Source fitting and candidate generation show a preparation message. Summarizing
results remains a separate phase even after every study has been processed.
Unavailable schedules are excluded from Y, with their skipped candidate-study
count shown explicitly. Propagation draws are not additional studies.
The counter describes completed work; it does not estimate time remaining or
indicate fit success. The animation respects reduced-motion preferences.
After a successful calculation for unchanged inputs, the app opens Comparisons
and focuses its heading. If the user edited inputs or navigated during the
request, it preserves the current view and position. Results retain their
submitted settings and are labelled out of date if needed. Validation
errors lead to an error summary with links to the relevant input controls.
Navigation and focus offsets account for the persistent bars so their targets
remain visible. No calculation runs merely from moving between sections.

Only the current browser page holds the working form and displayed comparison.
Refreshing or closing it clears that state. There is no project/result store,
session storage, job queue, polling or separately retrievable calculation job.
For streamed Combined requests a request-owned worker runs numerical work;
the request thread delivers updates and renders the final result. Closing the
response requests cooperative cancellation at the next progress callback. A
source fit or numerical assessment already in progress can finish first.
The upload limit defaults to 25 MiB per request. Hosted request timeouts will
limit numerical calculations. The request helper also bounds candidate-grid
size, study sizes, reference draws, and simulated fits to keep this first
request-scoped workflow manageable; an oversized request gives an input error.

The Combined browser controller requests `Accept: application/x-ndjson,
application/json` when streaming APIs are available. `POST /calculate` then
returns newline-delimited UTF-8 JSON with content type `application/x-ndjson`:

- `type: "progress"` has `stage` (`preparing`, `simulating`, `summarizing`),
  `completed` and `total` (initially null until schedules are prepared).
  Simulation events also identify the candidate index/count, assessment and
  assessment completed/total counts. After preparation, `requested_total` and
  `skipped` explain unavailable schedules.
- `type: "heartbeat"` keeps an otherwise quiet response active during a long fit.
- Exactly one `type: "result"` contains the usual `ok` and `html` or `errors`.
  Errors after streaming starts use `ok: false` in that terminal event because
  the HTTP status has already been sent. Upload and active-choice errors found
  before streaming still use the ordinary HTTP 400 JSON response.

Progress snapshots are coalesced in one slot and delivered at most four times
per second while work is running; the final snapshot can be delivered sooner.
The worker never reads request uploads or Flask context, and it does not retain
results after the response closes. Streams send `Cache-Control: no-store` and
`X-Accel-Buffering: no`; deployments should also disable response buffering for
this endpoint. A buffering proxy can delay updates, and normal server request
timeouts still apply. Unsupported browsers use the ordinary JSON calculation.
Malformed or interrupted streams preserve earlier displayed results, clear
calculation activity and show the existing retry error. There is no automatic
retry, which would otherwise run an expensive calculation twice. Progress never
changes the submitted input snapshot, freshness or navigation decisions.

The app factory `create_app(config=None)` supports ordinary Flask configuration
for deployment and testing. Server failures are logged; their details are not
inserted into browser error messages.

## Data import and interpretation

For each active file role:

1. Select a CSV, XLS, or XLSX file with a header row.
2. Choose **Read columns**. A workbook with multiple worksheets first offers
   a worksheet selector; select one and read its columns. A single worksheet
   is selected automatically and named in the preview.
3. Check the suggested column mappings. Time-course defaults use the first two
   columns; a paired IVIVC calibration file uses its first four columns, two per
   environment. Mappings can be changed to other named columns.
4. Select the uncertainty interpretation and its supplied constant or column.
   Enter actual historical precision/counts; no numerical values are assumed.
5. Choose **Preview interpreted data**. The preview records the file,
   worksheet, mappings, row counts, ranges, and uncertainty interpretation.
   **Hide preview** collapses it; **Show preview** restores the same content
   without rereading the file or changing the mappings. Use **Preview interpreted
   data** again to refresh it after changing the interpretation.

Data roles remain separate: prior reference data, IVIVC calibration/prediction
inputs, completed target-study observations, future individual-SD profiles,
and empirical time-scale distributions. Existing calibration files are also
available for the calibration-comparison task. Calculation imports only the
files required by the selected reference source and future measurement model.

### Reported observation uncertainty

Column mapping groups the time, response, and optional response units together.
The adjacent **Measurement uncertainty** group contains **Response and
uncertainty**, the SD/SEM source and value or column, and independent counts
when applicable. Changing interpretation retains entered values but only active
controls are submitted. Means with replicate SD still require a count; means
with SEM may omit it. CV interpretations are available for individual observations
and reported means with independent counts. Enter a fraction (0.1 means 10%).
The importer resolves `SD = CV * abs(original response)` and, for means,
`SEM = SD / sqrt(n)` before fitting or normalization. Previews retain both entered
CV and resolved absolute SD/SEM. Zero responses require absolute errors; no SD
floor is inferred for existing observations.

| Supplied information | Interpreted observation uncertainty |
| --- | --- |
| Individual observations with SD | Supplied SD |
| Individual observations with CV | CV fraction times the absolute original response |
| Means with replicate SD and independent counts | SD divided by the square root of each count, once |
| Means with replicate CV and independent counts | CV fraction times the absolute original mean, divided by the square root of each count |
| Means with SEM | Supplied SEM; optional counts never divide it again |
| Unspecified uncertainty | No precision is invented; existing fitting behavior is retained |

SD/SEM must be positive and finite for retained observations. Independent counts
must be positive integers. The original measurement errors are assumed
independent. Counts should describe independent experimental units rather than
multiple dependent readings from the same unit. Supplying precision here does
not imply that every downstream IVIVC approach weights its calibration fit.

The reader rejects duplicate/empty column headers, malformed records, invalid
mapped values, and incomplete time/response pairs. Rows whose mapped time and
response are both blank are omitted and their source table-row numbers are
reported. This is handled independently for each side of paired files, allowing
unequal-length datasets padded with blank pairs. Original row order and repeated
times are preserved. No automatic aggregation, normalization, interpolation,
clipping, or uncertainty estimation occurs during import.

The preview shows at most ten retained rows; all retained rows are checked.
Response units can be recorded without converting values. Source row numbers
include the header as row 1; they are table-record numbers, rather than physical
line numbers in a CSV cell containing embedded newlines.

### Future variability profiles and empirical scaling

The three design tasks share compact future-measurement controls:
**Variability model**, the individual SD or **CV (fraction)**, and the minimum
individual SD when CV is selected. Planning also specifies independent replicates
per time; calibration and Combined candidates retain their own replicate allocation. Constant
absolute SD uses the same spread at every response. CV uses
`SD = max(CV * |expected response|, minimum SD)`; `0.05` means 5%. Absolute SD,
the minimum SD, and profile SDs use the analyzed response scale. Existing-data CV inputs instead use their original observed responses and do not
add this future-simulation SD floor. The IVIVC app also offers future CV. It
evaluates the error in original in vivo response units before transporting it
to the analyzed scale; absolute SD/SEM and reuse of resolved source errors remain
separate options.

Future profiles map a time column and an **individual SD** column. Times must
increase strictly; finite nonnegative SDs follow the shared observation-model
rules. Planning applies replicate counts separately. The profile uses the
nearest time, extending the endpoint SDs beyond the supplied profile range.
It describes future measurement variability, not reference-curve uncertainty.

Empirical distributions map a positive in vivo/in vitro time-scale ratio and
optional weight/source-identifier columns. No weight column means equal
weights. A selected weight column must contain finite nonnegative values with
positive total weight; blank supplied weights are errors. Previews retain the
records and show supplied and normalized weights without fitting or resampling
the distribution. Time-scale definitions and time units must be compatible.

`POST /data/inspect` and `POST /data/preview` reread the supplied file in each
request. No uploaded-file cache, job, or server-side session store is created.
The browser keeps its File selections and mapping controls. Changing files,
worksheets, or interpretation marks earlier previews as out of date while
retaining their original captions. Failed or superseded requests do not replace
successful previews or apply errors to newer inputs.

Preview visibility is independent for each dataset and survives view/task
switches. A successful refresh opens its new preview; a failed or superseded
request preserves the earlier preview and its visibility. An out-of-date notice
stays visible outside a collapsed preview. Showing or hiding a preview does not
change calculation inputs or comparison freshness.

The numerical import helpers live in `utilities/design_data.py`. They return
typed `TimeCourse`, `ObservationModel`, or `EmpiricalTimeScaleDistribution`
values for subsequent request handlers. Later calculations must reconstruct
and validate these values from the current uploaded file and form settings,
rather than trusting browser preview output.

## Sampling choices and optional settings

Sampling choices initially shows the opportunity range/step and study-size
range. Three optional sections start collapsed, in this order: **Alternative
comparison schedules**, **Timing requirements**, and **Advanced time
inclusion/exclusion options**. Their summaries show the current choices.

Closing a section retains its values and includes its active controls in the
calculation. The existing defaults are unchanged: evenly spaced comparisons
included, no timing requirements, fixed time `0`, milestone baseline `0`, and
no excluded times. Fixed times, the milestone baseline, exclusions, and the
ongoing-study gap-filling policy are in the advanced time section. Validation
links open the relevant section before focusing its control.

For an ongoing study, **Start proposed sampling opportunities** includes
**Latest completed time** as an alternative to specifying the first time.
The default remains **Specify a time**: changing the starting point can shift
the candidate grid and affect proposed schedules. The latest completed time
itself is excluded from new sampling under the future-only policy.

## Measured-reference planning

1. Choose **Plan or extend an in vivo study**, **Measured in vivo data**, and
   supply prior reference observations. These observations inform expected
   behavior; they are not completed measurements in the proposed new study.
2. Check the data preview and uncertainty interpretation. Select the reference
   and study analysis model, optional response normalization, and optional
   one-minus response conversion. Both source values and supplied SD/SEM pass
   through the shared preprocessing once. Initial-value normalization uses the
   first retained row; place the intended baseline first. Normalization constants
   are fixed.
   Logarithmic axis scaling is unavailable for study planning.
3. Specify future individual-measurement variability as constant SD, constant
   CV with an absolute SD floor, or a time/SD profile. Use the **analyzed response
   scale after preprocessing**. Set the number of independent replicates at
   every proposed time. Historical uncertainty is never silently reused as
   future measurement variability.
4. Enter the first/last feasible times and step, a range of total distinct study
   times, and optional fixed times. The first/last range also defines the curve
   recovery assessment horizon. Every fixed time receives the planned replicate
   count. Extending beyond the historical observations relies on model
   extrapolation and is flagged in the output.
5. Optionally include evenly spaced comparisons at each size and named manual
   schedules, one per line (`Early: 0, 2, 4`). Manual schedules must satisfy the
   same allowed opportunities, fixed times, and study-size bounds. Alternative
   schedules form a separate comparison group in the inputs.
6. Choose **Calculate comparison**. Changing inputs does not trigger a
   calculation. Advanced settings control reference parameter draws, simulated
   studies per candidate, and the random seed.

The request helper in `utilities/design_planning.py` fits the measured reference,
samples joint fitted parameters into complete trajectories, and fits the study
analysis model to that ensemble. It uses the existing local I-optimal heuristic
to propose times and the existing simulation/refitting APIs to assess schedules.
The same model form is used for the measured source fit and study refits.
This is an assessment under the selected assumptions, not independent
evidence that a model or schedule is correct.

Exponential and stretched-exponential models, including normalized variants,
provide data-derived starting guesses through the existing model interface.
Stretched-exponential initialization considers a few fixed shape values,
including the ordinary exponential case. Log-response estimates are used only
to choose starting parameters; final fitting still uses the original response
scale, all supplied finite observations, and the existing uncertainty weights.
The models continue to allow growth as well as decay. This initialization does
not change model equations, fit bounds, grid-search settings, or the shared
fitting routines, and it does not guarantee a global nonlinear optimum.

Double-exponential models start with distinct rates estimated from observed
trends and data-derived component coefficients. Finite-time power models use
absolute elapsed times to keep late-only observations away from a flat starting
tail. Exponential + Logistic models try response-derived and early/middle/late
transition times; Modified Gompertz models use signed slope and log-log
estimates. These starts support rising profiles wherever the existing equations
permit them, including unrestricted double-exponential coefficients. Both the
free and normalized variants use the existing fitting interface; final fits
retain the original responses, uncertainty weights, equations, and bounds.

All schedules share trajectory selections and simulated measurement-error draws.
Reference-curve uncertainty and future measurement variability remain separate.
Replicate counts reduce the variability of simulated time-point means, and the
same observation model determines refit weighting. Supplied historical SEM is
not divided again. Source rows at repeated times are retained without pooling.

The comparison shows the reference curve and its parameter-uncertainty band,
expected curve recovery versus study size, explicit times and experimental-unit
counts, recovery errors, fitted-curve interval widths, and fit failures. Recovery
errors summarize successful fits; check failure rates alongside them. Small
differences may reflect Monte Carlo noise. No automatic winner, global optimality
claim, cost optimization, or universal data-adequacy cutoff is provided.

Calculation rebuilds typed inputs from the current upload and mapping on every
request; a previously generated preview is not required or trusted as input.
Neither reference construction nor simulation changes the original files.

### Interactive reference, source, and study-size plots

The main in vivo reference plot uses Plotly for hover values, zoom and pan,
legend toggles, and PNG figure download. Its curves, observations, and weighted
pointwise uncertainty range are the same numerical results used by the static
plot. The plot remains on the analyzed response scale. Changing a plot view
does not rerun the analysis or change the submitted inputs. Double-clicking the
plot or using its reset control restores the axis range.

The camera button in Study planning, Calibration comparison, and Combined study
design downloads a PNG at three times the rendered figure's width and height.
It preserves the current proportions, axis ranges, visible traces, and the
figure's own legend. The extra pixels help when placing plots in documents or
slides; PNG remains a raster image. Static fallback plots remain SVG. PDF export
is deferred to report-generation work.

**Curve recovery versus study size** uses the same interactive renderer and
the same mean/90th-percentile IRMSE values as its static fallback and performance
table. The horizontal axis counts all distinct proposed times for prospective
planning and only new times for adaptive planning. Manual comparisons remain
separate points. Circle/diamond markers and hover labels distinguish means
from 90th percentiles, including when only one study size is assessed.

The plots in **How the reference was constructed** use the same renderer.
For an IVIVC reference, the in vitro calibration, in vivo calibration, and
target in vitro data remain on their own time axes after preprocessing. A
source fit is drawn when available; the target plot shows the supplied
observations. Empirical time scaling also
uses an interactive in vitro source preview. Hover, legend controls, zoom/reset,
and PNG download operate on the retained source values without refitting or
changing the reference. Source-fit parameters remain in the accompanying table.

The design page loads the versioned Plotly 3.0.1 script once from
`https://cdn.plot.ly/plotly-3.0.1.min.js`, matching the version used by the IVIVC
results page. The browser needs access to that CDN for interactive plotting.
If the library cannot load or a plot cannot be rendered, the reference and
study-size and source plots retain their static fallbacks with a short status
message.
Local serving can be added later without changing the numerical result format.
Calibration-comparison plots retain their existing static presentation.

The small shared renderer is in `static/js/design-plots.js`. Figure payloads
contain ordinary numeric `data` and `layout` values from
`utilities.design_plotly.make_figure`, serialized separately from the HTML.
Nonfinite values are represented by gaps. The workspace initializes figures
after a successful result insertion, resizes them when Comparisons becomes
visible, and releases replaced figures. Switching workspace views retains the
existing plot state; a new calculation starts with a new figure.

Selected Combined recovery and IVIVC figures opt into `fit_legend` sizing.
After drawing or resizing, the renderer measures the native legend's SVG
scrollbox and adjusts only the bottom margin and total figure height, preserving
the 255px data area. Layout updates share the render queue, so a newer selection
cannot race a spacing update. A single `plotly_afterplot` listener follows legend
changes and is removed on purge. Hidden plots wait until visible; failed or
unavailable measurements retain conservative spacing. Layout-only updates keep
zoom and legend visibility, and PNG downloads use the resulting figure size.

## IVIVC-derived references

Select **IVIVC prediction**, supply the paired calibration file and target in vitro
file, and choose one approach and prediction method. Approach 1 uses one
time-mapping model; Approach 2 has separate **In vitro calibration model** and
**In vivo calibration model** selectors. Both default to exponential and may
be the same or different. Approach 3 has no model selector.
The app fits that selection using the shared IVIVC pipeline. It does not select
a model or substitute a different method if the requested prediction fails.
Changing approaches retains each model choice and prediction method. Hidden
model controls do not enter a calculation. The calibration-comparison task
has its own independent choices with the same approach-switching behavior.

The **study analysis model** controls schedule optimization and simulated-study
refitting. It is independent of the IVIVC calibration model choices. The selected
response normalization and one-minus operation apply once to each calibration dataset
and the target dataset, using each dataset's own constants as in the IVIVC app.
Time and response logarithms remain unavailable for study planning.

- **Approach 1** uses the shared interpolation and fitted time mapping. Its
  reference uncertainty comes from that fitted relationship, without propagation
  of experimental response SD/SEM.
- **Approach 2** uses supplied calibration SD/SEM and target-input uncertainty
  through its existing response-ratio, time-constant-ratio, or inverse-response
  prediction. Target measurement errors are assumed independent of calibration
  measurement errors; overlapping experimental units are not detected.
- **Approach 3** supplies a deterministic reference, using response or time
  scaling. Its calibration and interpolation uncertainty are not quantified.

Supplied response SD/SEM is rejected for Approaches 1 and 3. Select Approach 2
to use that precision, or explicitly choose unspecified uncertainty for those
datasets when evaluating the other approaches. Nothing is silently discarded.
Future in vivo measurement variability remains a separate planning input for
every approach; it does not make an uncertain reference fully characterized.

The requested planning range, including fixed times, must fit inside the common
supported domain of the usable IVIVC trajectories. An error reports the
available range rather than moving the baseline or extending the reference.
Changing the prediction dataset or method can change this domain. Existing
method-specific extrapolation diagnostics remain relevant even within the
converted reference's numerical domain.

Results include interactive source-data/fitting previews with static fallbacks,
the selected IVIVC settings,
input provenance, and the reference used for planning. These are planning aids.
Use the IVIVC app for detailed diagnostics and investigation of questionable
data or model choices.

## Empirical time scaling

Select **Empirical time scaling** and supply both an in vitro source file and
an empirical ratio file. Ratios are `tau_in_vivo / tau_in_vitro`, with optional
weights and source identifiers. Their definitions, time units, and elapsed-time
origin must be compatible with the source and planned study.

Choose the in vitro source model separately from the study analysis model.
The source is preprocessed and fitted using its supplied SD/SEM. The reference
then evaluates each complete curve as `f_in_vitro(in_vivo_time / ratio)`.
Source-parameter uncertainty and empirical ratios are assumed independent.
Every positive-weight ratio is crossed with the requested parameter draws;
the original ratio weights are preserved rather than replaced by random draws
of the empirical records. Duplicate and zero-weight records remain in provenance.

The **Reference parameter draws** setting is the number per positive-weight ratio,
so the total reference-curve count can exceed that setting. A request is limited
to 2000 complete curves and 5000 ratio records; reduce the parameter draw count
if needed. Results distinguish requested parameter draws from generated curves
and report the ratio distribution used.

Extrapolation beyond the observed in vitro source times requires explicitly
selecting **Allow source-model extrapolation**. The default rejects a horizon
that any positive-weight ratio cannot support. No empirical mass is dropped to
make the horizon fit. The results show any permitted extrapolation and keep
future in vivo measurement variability separate from source/ratio uncertainty.

All three sources enter the same schedule-generation and Monte Carlo assessment
path. Changing source or construction settings marks an earlier comparison as
out of date; requests continue to use the current files and mappings.

Source-parameter sampling and future-study simulation use separate reproducible
random streams derived from the entered seed. Schedules still share the same
simulation plan. This separation can change seeded Monte Carlo values relative
to F3, while preserving reproducibility within this version.

## Adaptive planning with completed observations

In **1 · Data**, first select **This target study already has completed
observations** if applicable, then choose the source of expected in vivo
behavior. For measured data, choose how completed observations inform the
reference before uploading files. The default fits completed observations alone
and needs no separate prior. The alternative shows **Separate prior in vivo
data** as well as the completed-observations upload. Switching choices retains
selected files; only the active data roles enter a calculation.

Import the current cumulative target-study data. Repeated rows are retained.
Each row's supplied SD or SEM is used directly; reported counts do not divide
SEM again. Completed responses are held fixed in every simulated study and are never
generated again using the proposed future replicate count.

With a measured reference, choose one of two roles:

- **Fit this study's completed observations** uses the current study's completed
  observations alone to fit the reference. Shared preprocessing is applied once to their values and
  precision. These observations are not also used in a likelihood update.
- **Update a separate prior reference with completed observations** fits the
  separately supplied prior reference data, then updates its complete trajectory
  weights using the completed target data.
  The two studies are not pooled into a common measured curve.

IVIVC and empirical-scaling references also update trajectory weights using the
completed target data. Each request reconstructs the original prior and applies
the cumulative observations once. It does not update an already updated prior.
Empirical scaling retains its ratio provenance and reports the changed weights.

For any prior-weight update, completed values and SD/SEM must **already use the
analyzed response scale of the reference**. This is the raw scale when no
response transformation is selected. A partial completed dataset is not
normalized independently by its own initial value or extrema. By contrast,
refitting the completed data as the source applies the selected preprocessing
to that source and uses those same transformed rows in study refits.

If completed precision is unspecified, explicitly choose to reuse the future
measurement model or supply SD/SEM. Reusing the future model treats those
historical rows as individual observations: their SD is evaluated at the
completed times and observed responses once, then held fixed for fitting,
weighting, and likelihood calculations. This is an additional historical-error
assumption; for constant CV it uses the observed response as a plug-in value.
Supplied completed SD/SEM always takes precedence over this fallback.

Completed times are automatically retained in every schedule. The study-size
inputs still count **total distinct times**, including completed and fixed
proposed times. The adaptive results additionally show new time counts, new
times, and new experimental-unit counts. Proposed replicate counts apply only
to new observations; unknown historical unit counts are not inferred from them.

Choose **Future times only** to exclude times at or before the latest completed
measurement. Alternatively, allow earlier unmeasured elapsed times for gap
filling when that is experimentally possible. Selecting **Latest completed
measurement** as the first opportunity anchors the candidate grid there; the
future-only rule still requires new times to be strictly later. Completed times
and the milestone baseline remain in the reference/evaluation domain rather
than being cut off by this candidate restriction.

An optional list of unavailable proposed times removes those opportunities
from the candidate grid. It cannot conflict with a fixed proposed measurement.
Completed observations remain in the analysis even if their time appears in
that exclusion list.

Weight concentration and agreement summaries help assess whether an updated
reference is still informative. Their effective draw counts are numerical
diagnostics, not numbers of independent animals or universal adequacy cutoffs.
An update cannot introduce behavior absent from the original reference curves.

## Timing windows and deadlines

Add up to eight timing requirements. For each bound, use a specified in vivo
time or a degradation milestone and reference quantile. For example, a degraded
fraction of `0.5` and quantile `0.25` uses the 25th percentile of reference T50.
The **milestone baseline time** defines the response from which degradation is
measured; specifying that time does not automatically add an experimental unit.

- **Informative point(s) in a window** requests a minimum number of distinct
  times in `(lower bound, upper bound]`, selected for information alongside the
  other schedule choices. Count either new observations only or all qualifying
  times, including completed nonbaseline observations.
- **Latest feasible point before a deadline** reserves a point as late as
  feasible before that deadline, jointly with the other latest-point requests.
  The remaining times are selected for information.

Fixed or completed observations at the designated baseline time do not count
toward window coverage. An already elapsed deadline
or a milestone not sufficiently reached within the reference horizon can make a
requirement unavailable. Increase the horizon or revise the requirement when
scientifically appropriate; the app does not discard nonreaching reference
weight or change the requested quantile to produce a deadline.

Before the result plots, a short timing summary shows counts of requested
windows and deadlines, available suggested study sizes, and grouped exceptions.
**Infeasible**, **unresolved**, and **search limit reached** have different
meanings. Reaching a search limit is not evidence that no schedule exists. A
feasible schedule whose improvement search reaches a limit remains feasible.
These exceptions stay visible even if no schedule is available for simulation.

The recovery plot and performance/selection table remain together. The table
retains numerical performance metrics, while exact sampling-time lists and
lengthy timing messages move into **Exact times and explanations**. Short flags
beside schedule names identify unmet requirements, unavailable assessment, or
unverified latestness. Evenly spaced and manual comparisons can be assessed
without satisfying the timing requirements.

Selected schedules have one compact timing table showing achieved/required
window counts, eligible deadline times or retained latest-before selections,
and status, followed by the per-time explanations. A comparison point before a
deadline establishes eligibility, not that it is the latest feasible selection.
The closed **Timing details** disclosure contains shared requested/resolved
bounds and groups study-size outcomes by availability and optimization status.
It remains available for study sizes without a selectable schedule. Separate
global latest-before tables and repeated timing-inspection columns are omitted.

This frontend currently combines timing requirements with future-only adaptive
planning. Gap filling can be assessed without timing requirements; their
combination is rejected explicitly because the shared timing scheduler defines
new points as occurring after the latest completed time.

## Combined study design

**Combined study design** is the default and sole visible task for comparing
in vitro and/or in vivo sampling schedules for selected outcomes.

All eleven Combined model selectors start with a selectable **Choose a model**
option. This includes each environment's source and generation/recovery models,
both IVIVC model pairs, both Approach 1 time-mapping models, and the empirical
scaling source model. The shared input macros opt into these blanks only for
Combined. Model filtering retains the blank option rather than selecting the
first registered model; approach-specific choices, including an explicitly
cleared choice, survive switches. Inactive fields stay disabled and are omitted from requests. Active
blank models use existing field-linked validation, and the live overview/map
show their missing-choice indicators. Starting points preserve model values.

Combined also opts into explicit IVIVC approach and prediction-method choices
for both generating-reference and assessed IVIVCs. Each starts blank. Methods
remain disabled until an approach is selected; filtering retains the blank
choice even when an approach offers only one method. Previously selected
methods are remembered by approach, including deliberately cleared choices.
Approach 1 interpolation starts blank and is required when active. The same
compatible interpolation choice survives switches. Reference-building Approach 3
keeps its existing interpolation default; an internally supplied default is
cleared on entering Approach 1, while an explicit user choice is preserved.
Study modes, sources, preprocessing, uncertainty, and numerical defaults retain
their previous behavior. The legacy planning and calibration macros do not opt
into the new choice requirements or blanks.

Missing active choices block submission with field-linked messages in the
browser and server. Server validation runs in `combined_input_settings()`
before importing required data or fitting references, so omitted keys cannot
fall through to shared helpers' legacy defaults. Generation previews ignore
the assessed-IVIVC choices. They require reference-building choices only for
an environment whose schedule they generate. Inactive sources and manual-only
companions are ignored. The live overview/map mark the owning IVIVC step and
offer a direct interpolation link; a disabled method waits for an approach
rather than becoming an unreachable missing-choice warning. Guided starting
points retain existing compatible choices and leave missing ones to the user.

1. **Assessments:** select in vitro curve recovery, in vivo curve recovery, and/or
   IVIVC assessment. In vivo recovery is selected initially. Each generation and
   recovery model is independent of its generating-source model and any IVIVC model. Optional
   IVIVC assessment supports Approach 1 and Approach 2, including different
   Approach 2 models by environment and independent target predictions.
2. **Data and expected behavior:** each required environment can be a new study,
   additions to retained observations, or retained observations only. Expected
   behavior can be fitted from a separate measured source or the retained observations.
   In vivo behavior can also come from an IVIVC prediction or an in vitro source
   scaled using empirical in vivo / in vitro time ratios.
   A fixed environment can omit a generating reference. Source-only rows never
   become study observations automatically. The common preprocessing controls
   establish fixed source constants once, including the corresponding SD/SEM
   transformation. Retained data for a derived in vivo reference must already
   use its analyzed response scale. Extrapolating a fitted source or fitted IVIVC
   reference requires explicit selection.
3. **Future measurements:** use the same compact SD, CV, or time-profile controls
   as calibration sampling. Future variability is separate from generating-source
   uncertainty. Historical SD/SEM remains fixed; any use of the future model for
   missing historical precision must be explicitly selected.
4. **Candidate designs:** the compact count sweep is enabled initially, with
   matched new-distinct-time choices N = `3,4,5` and replicate choices n = `1,2,3`.
   Select a one-environment or independent sweep when needed. The optional
   named-design section starts empty and accepts up to six specifications of
   explicit times or generated schedules. Named replicate fields accept one
   count or up to six choices, with an explicit pairing rule. All systematic
   and named candidates share the 100-candidate cap. Each candidate uses one
   constant replicate count per proposed time in each environment. Blank manual
   times retain existing data without additions; a new study requires proposed
   times. Sampling again at an existing time adds measurements without adding a
   distinct time. Generated schedules request additional distinct times;
   retained times are excluded, and a mandatory new baseline consumes one of
   the requested additions.
5. **Calculation:** shared settings control reference draws, simulated studies,
   and the seed. Optional IVIVC propagation has its own draw count. The same
   workload bounds apply to the expanded candidate count before fitting
   generating sources. Curve recovery permits larger sweeps than IVIVC
   assessment; the limits are specified below.

Combined controls and upload roles have separate names. Switching tasks or
hiding an environment preserves entered values and selected files while
excluding inactive fields from the calculation. Mode-specific source choices
are retained. The calculation reimports the active files directly; previews
remain optional. The existing status bar, input/result navigation, stale-result
handling, and field-linked validation also apply to this task.

### Time-zero defaults and count meanings

Combined uses **N = new distinct times** and **n = independent replicates per
proposed time**, separately by environment. For generated new studies, an
included zero consumes one of the N times: N = 3 means zero plus two other times.
For additions, a retained zero is separate: N = 3 adds three new distinct times
and leaves four total distinct times if zero was the only retained time.
Manual repeats at retained coordinates add measurements without adding another
distinct time. Historical replicate counts and SD/SEM remain unchanged.

The per-environment **Time zero in generated new studies** choice defaults to
**Include when available** and is active only for a new study with generated
requests. Its submitted field is `combined_<side>_include_zero` (`on` or `off`);
an omitted field uses the same default for active generated new studies. Other
modes ignore this field. The default is separate from the explicit required-time
list, which remains editable and is never silently cleared or supplemented.

The schedule adapter applies the default only after reference preparation and
only at an allowed existing opportunity inside reference support. It passes zero
as an internal fixed time to the existing generation routine without changing N,
the opportunity grid, or reference support. If that attempt does not produce a
usable schedule, the adapter can retry without only the automatic zero, reusing
the existing fitted-model cache. Explicit required times remain fixed in both
attempts. A search-limit result does not prove that a zero-containing schedule
is impossible. No core optimization, fitting, or simulation machinery changes.

The retained outcome records the default policy, its use or release, and the
reason. Automatic zero is identified separately from a user-required time or a
time selected by the information heuristic. An unavailable schedule gains no
point from the policy alone. **Let schedule generation choose** removes the
preference and does not exclude zero. Neither normalization nor the reference
curve's initial value creates a retained measurement. The milestone baseline
used for response decreases remains an independent analysis setting.

### Additional reference sources and completed observations

For **IVIVC predictions**, supply separate calibration and target in vitro data.
Choose the generating approach, models, and prediction method independently of
the recovery models and the IVIVC assessed on the simulated studies. Approach 2
supports different models by environment and the existing calibration/target
uncertainty propagation. Approach 1 retains mapping-fit uncertainty. Approach 3
provides a deterministic reference. These inputs do not become retained study
observations or the independent assessment target automatically.

Combined then fits the selected **In vivo reference model** to the full supported
IVIVC prediction trajectories, including their central curve. This fitted model
supplies the generating reference over the requested evaluation grid. It is
selected separately from the IVIVC calibration models and the schedule-generation
and recovery model. Fitting can smooth or change predictions inside their
original range too; this is the default representation, without a separate
representation selector.

**Allow fitted reference extrapolation** is off by default. Without it, the
requested reference range must lie inside the original IVIVC prediction range.
With it, the fitted in vivo model is evaluated over the requested grid even
outside that range. It does not extend the IVIVC inverse mapping, create
unsupported IVIVC predictions, or splice fitted tails onto the original curve.
The original prediction must still provide a valid supported range for fitting.
The app preserves the requested reference boundaries and sampling times.

The fit reuses the existing reference-model ensemble routine and fits each
retained positive-weight trajectory once, plus the central curve. It adds no
covariance draws or measurement noise. Original trajectory identities and
relative weights are retained for successful finite model evaluations; failed
fits or nonfinite evaluations have zero weight and their count and lost source
weight are reported. If the central model is unusable or no positive-weight
trajectory survives, the request fails with a linked input error. Optional
retained-observation updating reweights these fitted reference curves afterward.

The reference plot compares the original IVIVC prediction with the fitted
generating reference. The original line stays on its original supported times;
only the fitted reference can extend beyond them. A separate marker series,
**Predicted in vivo points**, retains the finite nominal
prediction coordinates before common-grid interpolation. The points use the
central prediction, with no randomly selected realization or extra measurement
noise. They remain separate from retained observations and keep their original
coordinates when the fitted reference is extrapolated or reweighted. Hover and
legend controls apply to this series, which also appears in the static fallback.
The settings record the model,
fit range, extrapolation permission and actual use, and trajectory availability.
Downstream evaluations keep the existing interpolation between reference-grid
points; this change introduces no new simulation or prediction engine.

For **empirical time scaling**, supply an in vitro curve and positive in vivo /
in vitro time ratios with optional record weights. The source is evaluated at
in vivo time divided by each ratio. Every positive-weight ratio is crossed with
the source parameter draws, subject to the existing 2,000-trajectory limit.
Duplicate and zero-weight records remain in the recorded inputs. Source-fit and
ratio uncertainty are assumed independent. Fitted-source extrapolation requires
explicit permission; unsupported ratios are not silently discarded.

Both derived choices use an explicit in vivo reference range, initially 0 to
52. It must include all retained and proposed in vivo times and any active
opportunity range, required times, and milestone baseline. The complete range
must also be supported by the fitted reference or scaling method, including any
explicit extrapolation permission. The app does not
move observations, shorten the range, or invent a baseline to satisfy support.
This range supplies the independent recovery evaluation grid.

With retained observations and a separate source, **Reference update** offers
an optional likelihood update. The default leaves the separate reference
unchanged. Selecting an update reweights the original complete trajectories
once using all retained observations; it does not refit their shapes. The prior
must be independent of those observations. Selecting **Fit the retained
observations** instead fits those data once and never applies their likelihood
again. Retained observations remain fixed in every simulated study in either case.

The update uses supplied individual SD or mean SEM directly. Historical count
metadata never divides SEM again. If precision is missing, explicitly select
the future-model assumption: its SD is evaluated once at the retained response
values and times. For a fixed environment, those controls appear only when this
fallback is requested for an update; they do not add future measurements.
Unspecified precision remains permitted when neither an update nor schedule
generation requires it, with independent assessment availability reported as before.

For a measured source, retained responses and SD/SEM receive the same fixed
transformation as that source. For an IVIVC or time-scaled reference, enter
retained responses and SD/SEM already on the analyzed reference scale. The app
does not apply an in vitro source's transformation to them or normalize a partial
completed dataset by its own baseline or extrema. Source, calibration, and target
preprocessing occurs once, before constructing the reference.

### Generated schedules and environment-specific timing

For each generated environment, choose the first opportunity, last bound, and
step between opportunities. The grid has at most 500 points. The last bound may
fall between grid points; it still contributes to the measured reference range.
For additions, the first opportunity can instead be the latest retained time.
Choose future-only additions or gap filling, and optionally specify mandatory
new times and exclusions. Mandatory times may be between grid points but must
lie within the opportunity range. Exclusions affect proposed measurements,
not observations already retained.

The requested count is **additional distinct times**. History remains fixed and
is counted separately. All mandatory new times, including a new baseline, consume
that count. The milestone baseline defines the response decrease for timing
bounds; it does not add a measurement automatically. Generated schedules never
repeat a retained time. Use manual times to request independent replicates there.

Add up to eight timing requirements independently in each environment. Windows
require a minimum number of distinct nonbaseline times in `(lower, upper]`,
counting either new times or retained and new times. Latest-before requests
reserve distinct times as late as jointly feasible before their deadlines, in
the entered priority order. Numeric bounds use that environment's time scale.
Milestone bounds use the selected quantile of crossing times calculated on the
actual prepared reference trajectories, including any updated weights. Each
trajectory uses its own response at the milestone baseline. Unresolved bounds
are reported as unavailable; they are not moved to the end of the study.
Timing requirements with retained data currently require future-only additions;
gap filling remains available without timing requirements.

The selected generation and recovery model approximates the generating
reference for the local information calculation. Selecting generation makes
this model available even if independent recovery is not assessed. It does not
change the source model or request another assessment. Generation uses the
shared local I-optimal curve-recovery heuristic, with joint timing feasibility
when requirements are present. It does not guarantee global optimality or
optimize IVIVC performance. Historical SD/SEM is used directly; generation
requires supplied historical precision or an explicit future-model assumption.

Select **Generate and preview candidate times** to inspect schedules before
running studies. Preview and comparison use the same source and generation
path. The preview needs sources, retained observations, future variability, and
generation settings only for environments that contain generated requests.
Replicate choices for both varied environments still define the candidate
combinations, even when one environment has only manual schedules. That
companion's uploaded data and source settings, independent assessment targets,
and simulation/IVIVC-assessment settings are not required for preview. Preview
resource totals cover only the displayed generated schedules.

For a specification with one allocation, copying changes its generated sides
to editable manual times. For a sweep, **Add editable copy** creates a separate
named row for the selected variant and preserves the original sweep. It copies
the resolved counts for both environments and leaves the manual companion's
times intact. This requires an unused row and room within the 100-candidate limit.
Both actions activate manual constraints for the copied generated environments.
Leaving a side in generated mode makes comparison generate it again from the
current inputs. Input changes mark the preview out of date and disable copying
until it is regenerated.

Manual schedules are unconstrained unless **Apply sampling constraints to
manually specified schedules** is selected. With this option, proposed
measurements must follow the opportunity grid, mandatory times, exclusions, and
addition policy, including new replicates at retained coordinates. Timing
requirements are inspected without moving the entered times. An unmet timing
requirement does not suppress a manual candidate's selected assessments.
Deadline eligibility alone does not establish latestness or a distinct
assignment across multiple latest-before requests.

### Replicate sweeps and explicit combinations

Enter one independent replicate count or up to six distinct choices separated
by commas or spaces, such as `2, 4, 6`. Counts must be integers from 1 to 20, inclusive.
The entered order is retained. Each count applies at every proposed time within
that environment and candidate; historical values, SEM, and independent-count
metadata remain unchanged.

When both environments have lists, choose their combination rule within the
named specification:

| In vitro counts | In vivo counts | Rule | Candidate allocations (in vitro, in vivo) |
| --- | --- | --- | --- |
| `3` | `2, 4, 6` | Pair entries in order | `(3, 2)`, `(3, 4)`, `(3, 6)` |
| `2, 4` | `3, 6` | Pair entries in order | `(2, 3)`, `(4, 6)` |
| `2, 4` | `3, 6` | All combinations | `(2, 3)`, `(2, 6)`, `(4, 3)`, `(4, 6)` |

Pairing is the default. A single count is reused against every entry in the
other list. Two longer lists must have equal lengths for pairing; unequal
lengths produce a linked error and are never truncated. **All combinations**
explicitly requests the Cartesian product of the two replicate lists within
that row. Different named schedule specifications are kept separate.

Each row shows its resolved count combinations before calculation. Expanded
candidate names record their actual replicate allocations. Results retain the
entered lists, combination rule, and original specification name separately
from the number of requested and assessed candidates. Single-allocation rows
retain their existing names and behavior. Fixed and inactive environments
ignore replicate controls. A manual row with no proposed measurements cannot
use a replicate sweep in that environment, because it would duplicate the same
retained-data baseline.

Manual schedules hold the entered times constant across replicate choices.
Generated schedules are calculated using each distinct allocation: changing
future replication relative to fixed historical information can change the
preferred sampling times. The app reuses a generated environment schedule when
its time count and replicate count recur within the same request, while
retaining every candidate's separate identity and diagnostics. To isolate the
effect of replication at unchanged times, use a manual schedule or add an
editable copy of a generated variant and enter the desired replicate list there.

There are at most 100 expanded candidates per request, including unavailable
generated candidates. Recovery and IVIVC requests allow 20,000 candidate-study
simulations. IVIVC requests additionally allow 10 million propagation draws and
100 million evaluated point draws. The 2–200 studies-per-candidate and 2–500
IVIVC draws-per-study controls retain their ranges. A candidate-study is one simulated study for one joint
candidate; selecting both recovery environments does not count it twice.
Propagation draws multiply candidate-studies by the requested IVIVC draw count.
Point draws additionally multiply by the relationship and target evaluation
point count, including the scalar time-constant ratio where applicable.
Exceeding a limit produces a linked error before source fitting; the app does
not silently remove combinations or reduce simulation settings. These are work
limits, not runtime guarantees. Calibration and ordinary planning keep their
existing limits.

Within a comparison, alternatives share reference selections and measurement
errors at common times. An allocation with fewer replicates uses the initial
replicate draws from the same plan. Changing the candidate set between requests
can change the shared time grid and largest replicate count, so an unchanged
seed alone does not guarantee identical measurements across different sets.

### Systematic count requests and compact controls

The compact browser controls use the systematic request support introduced in
Combined 09. Shared count inputs appear beside the mode selector. Independent
mode exposes both environment lists; a one-environment sweep exposes one held
future-companion allocation when applicable. The held and independent values
are retained separately, and inactive count fields are excluded from submission.
Retained-only environments need no future allocation. If all selected
environments are retained-only, the sweep is inactive and a named baseline can
still be added.

Named designs occupy a secondary collapsible section. Each environment uses
one compact row for time selection, its times or additional-time count, and
replication. The name and remove action share a header; longer explanations
appear once in accessible expandable help. Collapsing a section does not
disable included designs. All named rows can be removed while retaining a
sweep; a request with neither path selected produces an input error.

Request fields are:

| Field | Meaning |
| --- | --- |
| `combined_sweep_enabled` | Check to include systematic candidates; absence preserves named-only requests. |
| `combined_sweep_mode` | `matched` (default), `in_vitro`, `in_vivo`, or `independent`. |
| `combined_sweep_number_of_times` | Additional-time choices shared by matched environments, or used by the swept environment in a one-environment sweep. |
| `combined_sweep_replicates` | Corresponding replicate choices. Every time-count choice combines with every replicate-count choice. |
| `combined_sweep_<side>_number_of_times` | Environment-specific choices for independent sweeps, or one held count for a future companion environment. |
| `combined_sweep_<side>_replicates` | Environment-specific replicate choices, with one value for a held future companion. |

`<side>` is `in_vitro` or `in_vivo`. Lists accept commas or spaces, preserve
entered order, and require distinct whole counts: 1–30 additional times and
1–20 replicates, inclusive. Named generated schedules use the same bounds;
named manual schedules accept up to 30 proposed times and the same replicate
choices. The shared calibration row parser receives Combined-specific bounds,
while its other callers retain their existing defaults. These bounds do not
restrict retained observations or historical independent-count metadata.
An omitted active count field defaults to 3; an explicitly
empty field is an error. Zero-addition baselines continue to use named rows.
Fixed or inactive environments ignore sweep controls. A selected one-environment
sweep must refer to an environment with proposed measurements.

Matched lists `3,4,5` and `1,2,3` create nine joint candidates. Both selected
future environments receive the same count pair, but generate their actual
times independently using their own references and timing requirements.
A one-environment sweep also creates nine candidates when its companion has
one constant future allocation; retained-only companions need no allocation.
Independent 3-by-3 environment grids create 81 joint candidates. The total cap
includes any named designs, which remain separate even if their allocations
match a systematic candidate.

Expansion precedes source fitting. The manifest records each candidate's
origin, stable identity, per-environment counts, sweep mode, and shared
coordinates for matched sweeps. Systematic IDs depend on mode and allocation,
not list position. Preview and comparison use the same manifest and schedule
generation path. Unavailable allocations retain their provenance and diagnostic
rows. Preview applies the candidate-count cap but does not simulate studies or
require IVIVC assessment settings. An available systematic allocation can be
added as a new editable named design with its scalar replicate counts and
actual generated times. This preserves the original sweep, opens the named
section, and keeps the sampling constraints active. A copy requires an unused
named row and space under the total candidate cap. A single-allocation
systematic sweep also creates a new named copy. Named single-allocation
previews retain their existing in-place copy behavior.

The browser validates returned systematic identities, allocations, expected
environments, and times before accepting a preview. Duplicate, incomplete,
unrequested, or stale responses cannot overwrite the current draft or earlier
preview. The same request signature continues to track whether comparison
results correspond to the current inputs.

For example, 81 candidates with 100 simulated studies request 8,100
candidate-studies. With IVIVC assessment and 100 propagation draws they request
810,000 propagation draws; the point budget must also be satisfied. Both
recovery-only and IVIVC requests can use this study count. No calculation
setting is lowered automatically.
`settings['workload']` records the requested counts and applicable limits,
including all requested candidates before schedule feasibility is known.
The browser receives limits from `combined_workload_limits()` and uses a small
pure helper for sweep expansion and work arithmetic. It displays known counts
even when they exceed a cap, and identifies invalid or oversized requests
before submission. The server remains authoritative. An uploaded target's row
count is not inferred from browser state; when target assessment is selected,
the full point-draw total remains unknown until calculation imports the target.
Generation previews ignore assessment workload settings. No client check
changes simulations, propagation draws, or selected count lists.

**Calculation size** is a noncollapsible section above the live setup and map,
inside the Combined inputs. A headline shows candidates and candidate-study
simulations; subordinate lines show systematic/named composition, applicable
draw totals, and request limits. Unknown counts are cleared rather than keeping
the previous estimate. With no selected assessment, the panel asks for one.
An imported target leaves the full point-draw total pending, with the server
performing the complete check. Errors and pending notices remain distinct.
Candidate-local feedback is retained, while the prominent headline and notice
own the workload live announcements. The renderer updates these text nodes
only when their text changes.

The panel's links use the same guarded navigation as setup/map links. They open
closed settings and focus an active control or section without changing form
values, submitting a request, or losing navigation during a pending calculation.
Environment-specific sampling links follow proposed-measurement modes; the IVIVC
draw link follows that assessment. Stable sampling-fieldset IDs make those
destinations focusable. Counts lead the setup's Compared designs entry and the
map's Candidate allocations summary; Results to calculate includes requested
candidate-studies and its limit. The browser reads the server's limits, with
matching frozen defaults in the pure input helper. Combined passes its own
study, propagation, and point budgets to shared validation helpers; their
calibration defaults remain unchanged.

`examples/benchmark_combined_sweeps.py` measures numerical preparation and
assessment separately using generated schedules and public core APIs. It is
an optional benchmark, outside the test suite. Its synthetic cases do not
establish a runtime guarantee or scientific validation of a study or IVIVC.

### Reading combined results

All three tasks add shared model-role descriptions and complementary active
settings to their existing input records. `build_result_details(result, task)`
in `utilities/design_result_details.py` reads the validated settings and retained
source metadata without fitting, simulating, or changing numerical summaries.
It uses registry display names and equations, retains internal keys, and keeps
source, generation/recovery, reference-building IVIVC, and assessed IVIVC roles
separate. Ordered Approach 2 pairs remain ordered by environment. Approach 3
reference construction has no fabricated parametric model or equation.

The shared `_result_details.html` partial renders model families and grouped
active settings. Existing file/worksheet/column provenance and full candidate
allocation tables remain available. Additional settings cover source modes,
transformations, reference updates, historical precision, future variability,
sampling/timing controls, requested IVIVC coordinates, and target-input precision.
Measured-source metadata records extrapolation permission and actual use.
Future variability is retained before generation so an all-failed request still
records its assumptions. Independent target metadata distinguishes supplied
from transformed SD/SEM, including unknown counts. Original uncertainty/count
constants remain in import mappings rather than being reconstructed from SEM.

The local `DesignModelEquations` helper loads before optional asynchronous
MathJax 3. Automatic document scanning is disabled. Initializing a result waits
for library startup when necessary and converts marked TeX expressions on
detached nodes; only a current result receives the rendered output. Replacing a
result disposes pending equation state and load listeners. Model identities and
TeX fallbacks stay readable if the library or conversion is unavailable, and
equation loading does not block successful calculation or plotting. This
equation-rendering support does not change fitting policy or simulation settings.

The shared `build_result_context(result, task, model_descriptions)` helper
builds the opening context from retained settings and actual schedules. It
identifies measured, IVIVC-derived, or time-scaled references without describing
them as newly measured in vivo data. Retained observations stay distinct from
simulated additions. Fixed-only and zero-addition comparisons do not claim that
new measurements were generated; generation failures do not claim simulation
was completed. Requested design counts remain separate from assessed counts,
including planning sizes omitted by timing feasibility. The common simulation
count uses the retained comparison results.

Combined adds a six-part **Calculation used for these results** overview through
`utilities/design_combined_overview.py`. It reads only the retained context,
model descriptions, candidate manifest, generation outcomes, and analyzed
observations. Its ordered sections describe purpose, expected behavior,
retained measurements, compared designs, repeated study analysis, and calculated
results. Model rows preserve roles even when several roles use the same family;
generation-only models are not presented as recovery fits. Requested count
choices include unavailable generated designs, while assessed counts come from
the actual comparison. Retained-row counts do not infer historical replicate
totals. The server renders this completed overview without client-side state or
additional calculations, and inspection selection does not filter it.

`utilities/design_combined_map.py` extends that retained overview with a
completed calculation map. `_combined_calculation_map.html` renders native,
initially closed disclosures for the map and its stages. Responsive CSS grids
and decorative connectors show proposed versus retained observations, recovery
and IVIVC branches, and their separate outcomes. Reference-construction steps
keep source/calibration/target data, fitted reference models, and one-time
weight updates distinct from the study assessments. The map lists only selected
analyses and outputs; assumed truth never becomes a study measurement.

Requested future paths come from retained modes and generation outcomes, while
actual simulation comes from assessed candidates' new-measurement counts.
Assessment state comes from the comparison itself. These separate records
handle partial failures and a retained baseline assessed after every proposed
generated schedule failed. Stage status describes execution, not fit success;
per-outcome availability remains in the existing results. The map stays within
the shared completed context, outside candidate filtering, and reads neither
the editable form nor generation previews. It adds no JavaScript dependency,
fitting, schedule generation, or simulation.

`DesignCombinedOverview` provides the separate **Current calculation setup**
disclosure above the Combined controls. `design.js` supplies the existing
candidate-expansion and workload records after input synchronization. The
overview reads enabled controls in active groups, including closed disclosures
and the input workspace when it is temporarily hidden by the results view.
It uses selected option labels for model names and keeps reference-building,
generation/recovery, and assessed IVIVC roles separate. It does not fetch,
interpret uploads, generate schedules, or change form values. Upload descriptions
use current file selections and mapping controls, never retained preview rows.
Missing inputs and existing count/workload issues appear beside their setup
entries; no readiness or feasibility determination is made. Text is inserted
with native text nodes, preserving file controls, focus, and disclosure state.
An unavailable optional renderer cannot block editing or calculation. Completed
result markup and its captured inputs remain separate from this live record.

The descriptor retains structured `entries`, destinations, and issues alongside
the text/model records used by the map. Issue identities use setting IDs and
codes, including exact dynamically loaded column controls with their file input
as a fallback. Entry ownership uses those identities, without parsing displayed
messages. Missing files and models retain visible placeholders. Labels and amber
highlighting apply to the issue text at its entry, leaving neighboring settings
unmarked. A shared issue affecting several model roles counts once. Intentional
no-reference or zero-addition choices remain informational. The existing polite
status announces a compact count; an initially closed linked checklist and a
count beside the overview title support scanning when details are collapsed.

Ordinary entries also expose contextual editing links. The controller handles
them as input navigation: recheck the destination, fall back to its file or
section if it has disappeared or become inactive, open ancestor disclosures,
and focus/scroll to the control. Navigation updates the navigation revision,
preserving the user's location when an in-flight calculation returns, without
changing form values or the draft revision. Refreshed links preserve focus when
their destination remains represented. The setup and checklist keep their native
disclosure state, and the rendering adds no submitted fields or import requests.

`DesignCombinedMap` renders the separate **Current calculation map** from the
overview's normalized `flow` records. The overview resolves active controls once
for both views, retaining per-environment source/recovery roles, selected files
and mapping notes, variability, IVIVC outputs, and endpoints. The map reuses the
completed map's stage/connector CSS and native disclosures, with `draft` phase
and **Planned** execution labels. It never infers readiness or successful
generation from the form. Fixed and empty-addition paths omit new-measurement
simulation; missing truth remains explicit. No-reference, reference-building,
recovery, and assessed IVIVC roles remain distinct.

The map attaches the overview's structured entries to their owning stages and
uses its shared `renderEntries()` helper for text, issue labels, and editing
links. It performs no additional input validation or message parsing. Future
variability belongs to simulation; fixed historical-precision controls belong
to retained observations. Endpoint controls stay beside recovery outcomes;
IVIVC calibration and independent target inputs retain their separate roles.
Entry keys preserve ownership across serialization as well as ordinary updates.

Each box collects unique issue IDs from its own entries and any nested reference
disclosures. Attention propagates through containment, never along calculation
dependencies. Marked boxes have an amber border, tinted summary, and a textual
badge distinguishing direct issues from contained ones. The map title shows a
deduplicated overall count; **Input and workload notes** remains a linked
checklist. Intentional missing truth stays informational. Summary badges contain
no editing links, leaving native expansion behavior intact. Body links use the
same guarded input-navigation handler as the setup, including mapping/file
fallbacks and navigation revision tracking during an in-flight calculation.

The optional renderer reads neither form controls nor result/preview markup and
adds no network requests or submitted fields. Input and workload notes reuse
the overview's existing diagnostics without adding a second live-announcement
region. Text uses native text nodes. Updates preserve the outer disclosure and
each stage's open state, restore focus to a refreshed summary or editing link
when necessary, and skip redraws for unchanged map descriptions. Applying starting points uses
the normal synchronization path. Missing/failing explanation components cannot
block editing or calculation, and live updates never rewrite completed maps.

`DesignCombinedStartingPoints` adds five optional workflow starting points above
the live overview. Its picker has no submitted name and previews changes until
the explicit **Apply starting point** action. The controller applies the
selected assessment/mode/sweep fields, invokes the existing `syncInputs()` path
once, and records one draft edit. It preserves scientific inputs and existing
named designs, enabling a named baseline only when the retained-only starting
point needs one. Source and count caches keep their existing switching rules.
All target controls are checked before mutation; an incomplete or unavailable
optional component leaves ordinary calculation available.

The applied label tracks only the structural fields set by that starting point
and, where required, the presence of a named baseline. Subsequent changes to
those fields display **Customized from…**; model, source, and numeric edits stay
authoritative without resetting the form. Picker input/change events update
only the preview, so they do not alter freshness or count as edits during a
pending calculation. Applying does change the current draft, and an in-flight
comparison still retains its submitted inputs and completed overview. No
starting-point identifier or label is submitted as a second configuration.

Combined results follow this order: **Calculation used for these results**, a closed
**Complete settings used** disclosure immediately below, expanded **References
and source data**, the collapsible **Visual comparison** panel,
compact **Designs and selected outcome** table, selected sampling and
recovery/IVIVC plots, then collapsed **Supporting information and calculation
details**. The concise source/model choices use registry display names. The
complete record retains model keys/equations, imported provenance, all settings,
and candidate-count combinations. It appears once, above the comparison,
independently of the inspection selection. Visual comparison shows one matrix
or effort plot at a time; its candidate table remains visible below it.

Ordinary planning and calibration use the same opening summary/disclosure
pattern while retaining their existing result sections afterward. Their longer
interpretation text is in a separate **Interpretation details** disclosure.
Planning's timing summary stays principal because unresolved rules, infeasible
sizes, and limited searches may not also appear in generic warnings. Combined's
longer interpretation stays in supporting information. All tasks keep
consequential warnings outside closed disclosures.

Combined selected-design tables sit in closed disclosures beside the results
they explain: sampling counts and timing checks under the schedules, recovery
values/distributions under each environment's plot, output values under each
IVIVC plot, and IVIVC fit availability/failures in the same section. They retain
the shared inspection IDs, colors, counts, diagnostics, and numerical values.
Incomplete fit/curve/interval/truth counts and conditional-interval notices stay
visible beside the plots. Technical reading notes move inside the corresponding
details while short visible explanations identify the questions each plot answers.

Supporting information retains only the comprehensive **All outcomes** table
and a closed **Calculation assumptions and interpretation** disclosure.
Both are independent of the Inspect selection. There are no duplicate
selected-design tables or empty-selection messages in this appendix.

The reference section precedes the design comparison and reuses the retained
source/reference figures. Calibration/source-fit plots and target in vitro
points are expanded with the final generating-reference plots. Basic diagnostics
identify the available upload provenance, observation counts, observed time
ranges, and actual fit RMSE on the analyzed scale. A target dataset or final
predicted/reweighted reference has no invented fit statistic. Retained-only
environments still show their observations when no reference is supplied.
Mappings, coefficients, response transformations, update diagnostics, and ratio
weight tables stay in closed disclosures alongside these plots. Each chart
appears once and retains its static fallback. Reference plots have no candidate
inspection hooks, so changing selected designs does not filter them.

Comparison navigation begins with **Summary** and **Settings used**; Combined
then offers **References** before **Comparison**. The
settings destination opens its native disclosure before focus/scroll; existing
technical-interpretation targets open their enclosing details too. Section
navigation and `data-design-result-link` anchors open every enclosing `details`
before focusing a result target. Result links stay scoped to the current
comparison and do not submit forms or alter inspection selections.

The shared plot renderer listens directly for native `toggle` events on each
enclosing `details` (these events do not bubble). Expanding either the appendix
or a nested source section resizes only already-rendered, visible charts,
without replotting or resetting zoom/legend state. Pending renders resize after
completion; purge removes all expansion listeners before replacement/reuse.
Plot failures keep local numerical disclosures reachable. Timeline fallbacks retain
actual selected coordinates; recovery/IVIVC fallbacks avoid unselected SVGs and
direct users to the values and diagnostics immediately below their plots.

**Compare designs** keeps shared Assessment and Metric controls above one
initially open **Visual comparison** disclosure. A single View selector offers
the joint allocation matrix, N × n matrix, and effort plot as applicable.
Exactly one visual view is visible. The candidate table and its independent
filter/sort controls sit below the disclosure and stay usable when it is closed.
The table initially shows all candidates; it can show the inspection selection
or a linked set of equivalent schedule variants. The
server-rendered table retains every requested candidate in input order, including
generated variants that could not be simulated. Compact rows use stable D01,
D02, … display IDs and each environment's (N, n) pair. IDs are assigned by the
presenter in manifest order and do not replace the manifest IDs used for selection.
Systematic rows show **D01 · Systematic**; named rows show their base specification
name. Each environment's second line shows actual new measurements as **12 new**,
with the full meaning in its hover and accessible label. These counts include
measurements at revisited retained times and may exceed N × n. Retained-only
counts stay zero; unknown actual counts stay unavailable, including when the row
has a requested allocation. Native closed Details retain
the full expanded name, total distinct times, new measurements, repeated existing
times, and generation/timing notices. The summary retains a notice count.
Retained-only environments have an explicit label and no future replication;
failed schedules can show marked requested pairs without assuming actual effort.
Unknown counts remain unavailable. The app does not add measurement counts into a
common cost. The table uses normal text size, a keyboard-reachable scrolling
region, and a header that stays visible while scrolling.

The Combined overview uses the stored medians for integrated RMSE, normalized integrated
RMSE, maximum absolute error, and curve-interval width for each selected
recovery assessment, with each metric's available-study count. Normalized RMSE
is dimensionless; other recovery metrics use the analyzed response scale.
The selector, compact axes, screening table, matrix, performance plot, and
all-outcomes table identify the same across-study median. Each study's metric
is calculated first; interval width remains an arithmetic mean over evaluation
times within that study. Local recovery values also lead with medians, with
the mean, 90th and 95th percentiles, and counts in the existing distribution
details. A modest median can coexist with extreme or failed fits, so those
details remain part of interpreting reliability. This reads retained summaries
without refitting, excluding additional outcomes, or changing covariance,
simulation, or model initialization. Pointwise median recovered curves and
their across-study ranges keep their existing meaning.
IVIVC fitting has its own availability count. Selected relationship and
target outputs show median interval width and RMSE. Widths are averaged over
usable evaluation points within each study, then summarized across available
studies. The median's denominator counts studies; RMSE retains its pooled
estimate/truth-pair denominator. The same width median appears in the metric
selector, candidate table, both matrix views, effort plot, and All outcomes.
Width hover text, accessible descriptions, and expanded details also retain
usable evaluation-point counts and studies with all widths. A value remains
partial when any requested width is missing, even if every study contributes
a partial-point mean. Matrix links mark partial availability with an asterisk. Expanded
IVIVC values retain the original pooled mean and add the 90th and 95th
percentiles of study means; these differ from the across-study estimate ranges
shown on the IVIVC output plots. Missing truth leaves error
unavailable even when a fit and its intervals are usable. Generation failure,
assessment failure, and unavailable truth do not become zero-valued outcomes.
The additive core summary fields are `median_interval_width`,
`p90_interval_width`, `p95_interval_width`, `study_mean_interval_width`,
`study_width_counts`, `width_study_count`, and `complete_width_study_count`.
The study arrays preserve simulation order, including NaN means/zero counts
for unavailable studies. With an empty evaluation grid no study is complete.
The existing `mean_interval_width` and pointwise means retain their previous
definitions. An old summary without the new statistics cannot supply the
median; presentation does not substitute its pooled mean or rerun a study.

Shared **Assessment** and **Metric** controls update the screening table,
systematic matrix, and performance plot. Recovery endpoint metrics belong to
their environment's recovery assessment. The initial server-rendered table and
browser controls use the same selected metric and assessment. The screening heading stays **Selected outcome**,
with the full outcome and units retained in its title and accessible label.
The metric menu uses short names, with its scale/units immediately below and an
assessment-specific explanation beside the shared controls. A small shared formatter supplies concise matrix captions and plot
titles while preserving the recovery environment or IVIVC output context.
Matrix replication headers use **n = value**, with their full meaning in hover
and accessible text. The Inspect column has a nonwrapping minimum width;
sampling and outcome columns use narrower bounds without disabling table
scrolling or wrapping design names. Complete values omit a repeated count; partial values show their actual
availability denominator, and unavailable values retain a dash and an explicit
status. The Availability column is hidden only when every visible candidate
has complete availability for that outcome. Exact counts remain in hover and
accessible descriptions and in the full **All outcomes** table. The shared
simulated-study count is stated once when available and is separate from
IVIVC coordinate-level denominators.

The N-by-n layout of **Systematic sweep matrix** uses requested new-distinct-time
counts (N) as rows and replicate counts as columns, sorted numerically. It uses systematic
candidate allocations, so a generation failure retains its requested cell.
Each cell retains its metric value and availability count, with complete counts
available in its description rather than repeated beneath every value. An unavailable
value is a dash; a real zero remains zero. Candidate identity and generation
diagnostics are available on the cell and in the full comparison. An
unrequested cell is distinct from an unavailable requested result. If multiple
candidates occupy a cell, they are identified as multiple results rather than
averaged or silently overwritten.

`comparison_overview.assessments` partitions the metric keys and records each
output's count environments and explanatory text. Curve recovery uses its own
environment. Observed-response inverse relationship and target outputs use in
vivo counts, because the in vitro calibration fit does not enter those time
estimates or intervals. Their explanation retains the separate possibility of
an in vitro fit failure affecting availability. Other IVIVC outputs depend on
both calibration datasets. This metadata does not recompute or pool results.

Count controls belong to the visual panel. The applicable environment is
automatic for single-environment outputs. An Explore counts in selector
appears for joint outputs in the count matrix and effort plot when both
environments have proposed measurements. Companion counts are offered only
when they define the active view's slice: they are absent from the full joint
matrix, single-environment outputs, and all/selected-candidate effort plots.

Single-environment assessments default to the N × n matrix if available;
joint assessments default to the joint allocation matrix if available.
The fallback is the count matrix or, without a grid, the effort plot.
Assessment-specific metric, view, environment, plot-axis, and plot-scope
preferences survive round trips, as do companion preferences for each
orientation. A compatible metric carries on the first assessment switch.

For single-environment count views, `matrix(..., {singleEnvironment: true})`
includes all companion allocations rather than choosing one. The presenter
records each available design's actual per-environment times and observation
model in `comparison_overview.candidates[].schedules`. Unknown schedules stay
null. `DesignCombinedViews.groupCandidates` conservatively groups simulated
variants within the same sweep or named specification only when those
schedules, actual effort, and every comparison metric for the selected
assessment are identical. Single-environment IVIVC outputs also require equal
IVIVC fit counts. No values or availability counts are averaged or added.
Different results, unavailable joint candidates, and older records without
schedule metadata retain their individual identities.

The N × n matrix shows a shared value for an equivalent group and a link to
all its joint design IDs. Distinct results in one count cell remain separate.
Grouped effort points retain the representative's original value and denominator,
with all member IDs in `meta.candidate_groups` and hover text. Selecting plot
members filters before grouping. Named specifications retain separate legend
identities. The complete table and detailed inspection keep every joint
candidate and its original outcomes.

Matched sweeps keep their requested grid. An explicit outcome environment
is respected even when held in a one-environment sweep. With no grid for that
environment, no other environment's grid is substituted. The plot and table
still provide known actual effort and outcomes. The joint allocation view,
when available, always keeps in vitro (N, n) rows and in vivo (N, n) columns.

`DesignCombinedViews.jointMatrix` groups existing systematic candidates by the
two requested allocation pairs and sorts each axis numerically by N then n.
It retains unavailable candidates at their requested coordinates. Missing
combinations remain unrequested cells; duplicate candidates retain separate
values and links instead of an aggregate. Named designs stay outside the grid.
The selected metric supplies raw, finite, positive-availability values for the
color range; not-simulated and beyond-horizon outcomes do not enter it. No
simulation, fitting, metric aggregation, or candidate payload mutation occurs.

The HTML joint grid shows stable D IDs and the selected value. An asterisk
immediately after a design ID marks incomplete availability, including partial
beyond-horizon outcomes. The N × n view uses the same marker on design/group
links. A definition below the table explains partial availability and is
associated with the scroll region through `aria-describedby`. The visual
asterisk is hidden from assistive technology; the link's accessible label
states partial availability and retains exact counts.
Unavailable, not-simulated, and beyond-horizon states stay explicit. Denominator
prose is omitted from visible joint cells, including duplicate entries, while
full names, allocation pairs, units, exact counts, and unrounded values remain
in descriptions. Design links expose these counts in their title and accessible
label as well. The candidate table and full outcome records keep their counts.
A light-to-dark blue scale means increasing
value, and every cell retains text independently of color. Constant values use
a solid middle shade and a constant-value legend. Missing values retain their
status without numeric shading. The grid works without Plotly, uses a bounded
keyboard-scrollable region, and keeps column and row headings visible while scrolling.

Choosing a cell's design ID reveals the existing candidate-table row, opens its
Details, and focuses Inspect. A hidden target switches only the table filter
to All candidates while preserving sort, visual view, and inspection state. At the five-design
limit, an unchecked target instead focuses its Details summary. The action
does not alter selection or colors. Its delegated listener is removed on disposal.
For observed-response inverse outputs, repeated values across in vitro rows at
fixed in vivo counts are expected; the existing assessment explanation still
identifies the separate possibility of in vitro fit availability affecting results.

The table’s Candidates in table filter starts at All candidates, can follow
the inspection selection, or can show a snapshot of matching IDs linked from
an equivalent matrix group. It does not inherit plot scope or companion counts.
Its visible/total status includes selections outside the current table view,
and its empty state leaves All candidates available.

Designs in plot belongs to the effort plot. Single-environment outputs offer
All schedules and Show selected. Joint outputs offer the current count slice
plus named designs, All candidates, or Show selected. All/selected joint
scopes use markers across companion slices. Equivalent single-environment
variants can use the existing fixed-N or fixed-n systematic series without
introducing duplicate coordinates.

The table's sort control offers input order, either direction of the selected metric,
actual new measurements ascending or descending for each environment, and N then n /
n then N ascending. Pure helpers in
`design-combined-views.js` select and sort references to existing candidates without
mutating the payload or pooling values. Metric sorting uses raw finite values with
positive availability; unavailable, nonfinite, not-simulated, and beyond-horizon
outcomes stay last in both directions. Ties use original input order. Measurement
sorting reads only nonnegative integer counts from each environment's recorded
effort; zero is valid and unknown counts stay last in either direction. Requested
N × n never replaces an unknown actual measurement count. N/n sorting uses actual
effort first and requested counts only when effort is unavailable; unknown counts
stay last and retained replication remains unknown.

The controller hides rows for filtering and moves existing row elements for sorting,
preserving checkboxes, open details, and colors. Sorting only refreshes the table;
an outcome sort follows subsequent metric changes. Focus and table scroll survive
row moves; hiding the focused row moves focus to another visible checkbox or the
scope control. Inspection publishes `design-combined-selection-changed` on the
result container after committing the selection and updating its checkboxes and
status. This includes initial selection, rejected sixth checks, and Clear
selection. The comparison controller then reads inspection's public selection
to refresh its count, selected-only table, and selected-only effort plot.
It also reads the current selection when initialized after inspection and removes
its listener on disposal. It never owns or rewrites the inspection selection.
Synchronization uses the committed-selection notification rather than a microtask
from the original click/change event: native user events can run microtasks between
listeners, before inspection has handled that event. Regression checks include
these listener checkpoints, sorting, and an 81-candidate independent sweep.

The **Sampling effort and outcomes** plot offers new distinct times (N),
replicates per proposed time (n), and new measurements for one explicit
environment. The joint-output slice scope includes the displayed systematic
slice and all named candidates. Within that slice, systematic lines hold replicate
count fixed, or time count fixed when replicates are on the horizontal axis.
Unavailable outcomes remain gaps. Held companion axes, duplicate horizontal
coordinates, and long series lists use markers rather than ambiguous or
crowded lines. Named candidates always use separate markers, grouped by their
specification in the legend with individual identities and availability in
hover information. **All candidates** uses a scatter view, grouping systematic
points into one legend entry. No candidate values are aggregated by that
display grouping.

Plot counts use actual sampling effort. In particular, a named schedule's
additional-time count excludes proposed times already present in retained
observations. Retained-only baselines have zero additional measurements and no
future replicate count. Requested allocation counts locate unavailable
systematic candidates only as gaps; they do not supply simulated outcomes.
Generated schedules can change with replication, so connected points compare
complete designs rather than replication at unchanged actual times.

The performance count axis uses a padded range around the current slice and
named candidates, or all candidates in the scatter view. It updates when the
environment, horizontal axis, or slice changes. Real zero-addition counts stay
at zero; missing replicate counts remain unavailable. Finite counts retain
their positions when an outcome is unavailable, without creating a plotted
value. Single-count comparisons retain a nonzero span, and tick spacing uses
whole counts. Concise vertical labels and a separate title area keep plot text
apart; full outcome identity, response scale, and units remain in hover text,
the accessible chart description, and the numerical tables.

The numerical **All outcomes** table retains entered order and every
outcome with its full count, including candidates without plot markers and
the reasons for generation failures. It starts collapsed inside Supporting
information below the selected plots. The active matrix or effort plot lives
inside Visual comparison. Matrix data and the candidate table remain usable
if Plotly fails; the initial table values and full outcome table remain
available without browser scripting.

The controller keeps the same plot wrapper and rendered chart while changing
visual visibility. It defers plot rendering while another view is active or
the disclosure is closed. A signature of actual plot inputs avoids a redraw
when switching back to an unchanged plot; activation resizes it instead,
preserving zoom and legend state. Changed inputs render on the next activation.
Selection changes refresh a selected-only plot only while it is visible.
Table-only filtering and sorting never redraw the plot.
Changing selectors does not fit, simulate, or request new calculations. There
is no overall ranking, combined score, or automatic best candidate. Compare
availability and the other environment's effort before interpreting a lower
error or narrower interval as a preferable design.

**Inspect** checkboxes in **Designs and selected outcome** immediately select up to five
designs for the detailed sections. **Clear selection** removes the current
selection. The first requested
candidate is selected initially, including when its generation failed. This
default does not rank outcomes or substitute a successful design. At five
selections, unchecked controls are disabled until a design is deselected.
Keeping a design selected preserves its assigned color.

The shared selection filters actual schedule rows, generation and timing
details, independent recovery curves and distributions, and IVIVC fitting,
relationship, target, and coordinate-level details. Each view retains its
existing numerical summaries and failure counts. A failure in one assessment
does not hide a usable selected outcome in another. Stable manifest IDs link
rows and traces; displayed names are not used to infer identity. All requested
candidates, including generation failures and retained-only designs, remain
selectable from the screening table. The full outcome table does not duplicate
the selection controls.

The **Selected sampling schedules** timelines stack up to five selected designs, using
the shared inspection colors and original candidate order. In vitro and in vivo
use separate plots with their native time coordinates. Each plot combines the
environment's common retained observations with each candidate's proposed
measurements. Neither IVIVC mapping nor requested time-count allocations create
timeline coordinates.

Retained observations use open circles. Proposed times use filled markers;
user-fixed times and selected latest-before anchors use the corresponding
stored role markers. Sampling again at a retained time produces two markers at
the same horizontal coordinate, separated slightly in the vertical direction.
Hover descriptions distinguish retained rows, reported independent units, and
new replicates. Historical units remain unknown when count information was not
supplied. The latest retained time is a neutral guide. Each Combined schedule's
resolved windows and deadlines are drawn only across its own timeline row;
its milestone baseline is also a row-specific guide where supplied. The shared
ordinary-planning guides retain their existing full-height presentation.
Unconstrained manual rows do not inherit another design's requirements. Known
bounds can remain visible for an unavailable schedule without implying a
successful timing check or creating a sampling point. Missing bounds stay
undrawn. Hover text identifies the requirement, window scope/counts, and
available evaluation or certified latest-before selection. Exact coordinates
and sampling policies remain recorded in the detailed schedule sections. The
timeline's numerical fallback includes requirement bounds and status.

Schedule availability is separate from simulation and fitting availability.
An excluded design keeps any known retained or proposed coordinates, including
an explicit companion schedule when the other environment could not be
generated. A selected row with no known coordinates retains its label and
availability explanation without a fabricated point. Clearing the inspection
selection clears timeline markers too. Numerical fallback tables preserve the
retained coordinates and the selected designs' proposed times and replication.

**Exact times and explanations** sits beneath the timelines and starts collapsed,
as in ordinary planning. It follows the same five-design inspection selection
and colors. Each candidate/environment lists retained observations and proposed
measurements separately, preserving the numerical time coordinates, original
row counts, reported independent units, and new replicate counts. Repeating a
retained time adds measurements without another distinct-time count. Source-only
rows and reference-grid coordinates do not become sampled points.

Point explanations use the retained outcome's kind, mandatory new times,
certified latest-before anchors, and evaluated qualifying times. Baselines
annotate sampled points without creating observations. Inactive manual controls
do not impose timing roles. Window contribution is distinct from mandatory
selection, and deadline eligibility alone does not establish latestness. The
remaining generated points belong to the locally generated information-based
schedule; no per-point marginal information gain or separate optimality claim
is inferred. The full timing definitions and search diagnostics remain in the
local sampling details. Native HTML exposes every requested schedule when
scripting is unavailable; plotting failures do not hide the new disclosure.
The **Exact times** navigation entry in each task opens its native disclosure;
the links beside the calibration design table and Combined timelines do the same.

The timeline marker data stores common retained observations once per environment.
Exact-time records also carry candidate-specific historical explanations so that
different active timing rules do not alter the shared timeline history.
The existing timeline figure helper builds only the selected rows and accepts
environment labels and a selection limit; ordinary planning keeps its existing
three-schedule defaults. Timeline updates share the Combined inspection
controller and plot lifecycle, so changing a selection does not request new
generation, fitting, or simulation.

Selected recovery plots show medians and pointwise 2.5th–97.5th percentile ranges
over the same complete usable recovered curves. Partial curves and failed fits
do not contribute at any coordinate. At least two complete curves are needed
for shading; one gives a median only and zero gives neither. These across-study
ranges are not fitted mean-curve intervals or simultaneous bands. The presenter
reuses the planning quantile helper with the complete-curve mask and sends only
compact bounds, medians, and counts, without fitting or simulating again.

Each design has one legend entry; `groupclick: 'togglegroup'` hides or restores
its median and both range boundaries together. All band pairs precede median
lines so fills remain behind the curves. Component metadata identifies medians
and lower/upper boundaries, while candidate IDs retain manifest identity. The
inspection controller recolors filled ranges with the shared selection colors
and assigns distinct, stable CSS-safe trace UIDs independently of semantic IDs.
Changing selections resets the graph's legend visibility consistently across
all components. The generating reference retains its separate legend group.
Below each Combined recovery plot, only designs with availability notices have
an external colored name and explanation, including designs with no usable
curve. These rows wrap and use the existing inspection identity/color hooks;
they remain available if interactive plotting fails. Native Plotly legends
identify available curves, including a single curve, for grouped interaction
and exports. Numerical panels retain every design's name and values.

Combined source previews draw retained observations last as larger open
diamonds, above filled source observations. The presenter supplies the optional
marker style and foreground flag to the shared figure builder and static SVG
template; other tasks retain their marker defaults. No points move or disappear
when source and retained observations coincide. Calculation notes use a closed
native disclosure with a count and are omitted when empty.

IVIVC plots retain pointwise median estimates at their native coordinates.
Selection does not reconstruct IVIVC source profiles, choose example studies,
or change the interval meanings below. A
shared generating reference keeps its neutral style. When it is the only
remaining curve, the display identifies it as an assumption rather than a
recovered fit. Clearing every selection removes candidate curves and references
and displays selection prompts.

Inspection leaves the screening table, matrix, performance plot, full outcome table, and
source/reference panels unchanged. Replacing a completed comparison disposes
the old selection and pending plot state before initializing the new result.
The browser filters stored figure specifications without altering their
coordinates or numerical values. Once inspection activates, its static
all-candidate SVG fallbacks are replaced by pointers to the selected numerical
summaries, so a plotting failure cannot display unselected curves. Without
the inspection script, the server-rendered details remain available for every
candidate.

The schedule table distinguishes retained distinct times, additional distinct
times, repeated existing times, total distinct times, and new measurements for
each environment. It does not infer historical sample counts from reported
means without count metadata.

Generation details retain requested and achieved counts, mandatory new times,
timing resolution, selected deadline times, and search outcomes. If a generated
environment is unavailable, its complete named candidate is excluded before
simulation; other complete candidates can still be assessed. These exclusions
are separate from failed calculations within simulated studies. An all-failed
generation request still returns diagnostics and source details. A search limit
does not prove infeasibility. A feasible schedule remains available when its
subsequent improvement search reaches a search or exchange limit.

Independent recovery sections use the actual selected recovery fits. They show
integrated RMSE, normalized integrated RMSE, maximum absolute error, and fitted
mean-curve interval width. Requested-study and metric-availability counts remain
in the local details and supporting tables, with incomplete counts beside the
principal plots. Metric tables lead with the across-study median and retain
means and upper percentiles in their distribution details. The plots show pointwise medians across complete available recovered
curves; each numerical error still uses that study's own generating trajectory.
The central reference provides visual context. Covariance interval width
describes uncertainty in a fitted mean curve, excluding future-observation
scatter. It is distinct from variation across simulated studies.

Optional IVIVC relationship and target sections retain the calibration assessor's
point availability, interval availability, truth, error, and coverage conventions.
Their plots show pointwise medians across available estimates; counts can differ
by coordinate. Shading shows the pointwise 2.5th–97.5th percentiles from the same
available estimates, with range bars for scalar or isolated coordinates. One
usable estimate supplies a median only; two are required for a range. Candidate
medians and ranges share selection colors and one legend group. These ranges
describe variation across simulated studies, separately from each fit's
intervals or simultaneous whole-curve coverage. Failed calculations remain in
the requested-study denominators. The numerical details retain the plotted
median, range, and usable-estimate count for both IVIVC approaches.
An unavailable assessment does not discard a usable result in another assessment
or environment. Missing truth remains unavailable rather than zero error.

The relationship plot also shows a dashed **Central generating relation** when
the selected references support it. It uses their explicit central trajectories
on the analyzed response scales, independently of candidate selection. It is
not the median of sampled truths or fitted estimates. Response ratios evaluate
the two central curves at the same in vitro time. Time mapping matches the
central in vitro response to its unique supported in vivo time; inverse-response
mapping uses the central in vivo curve alone. Missing references, unsupported
coordinates, zero ratio denominators, and ambiguous inversions remain unavailable.
Finite reference grids do not define the zero-to-infinity integrals for a central
time-constant ratio; that view explains why no central relation is shown. No
source or IVIVC is refitted to construct the overlay. Central values and reasons
for unavailable values remain in native HTML beside the plot.

The source section records uploaded-file provenance, retained observations,
generating fits, and fixed response transformations. Calculation details retain
failure stages and examples. The outcomes are presented separately without an
overall ranking.

When a reference is updated, its original and updated central curves are shown
together. Reference ranges use the current trajectory weights. Effective
trajectory counts and continuous agreement diagnostics describe the update;
they do not establish model adequacy or count independent experiments. Time
scaling retains original and current record weights, including zero-weight
records. Input curves are shown on their own environment's time axis. Reference
ranges exclude future measurement scatter and retain each source's uncertainty
scope; a deterministic reference cannot learn a new shape through reweighting.

The planning and calibration tasks retain their existing controls and
calculations. Replicate-list expansion applies to the Combined task.

## Calibration-sampling comparison

Choose **Compare calibration sampling** to assess how proposed measurements may
affect an IVIVC relationship or target prediction. The inputs have four roles:
fixed existing calibration observations, assumed generating trajectories,
future calibration measurement variability, and optional independent target
in vitro observations. They are not interchangeable.

1. Choose whether in vitro, in vivo, or both environments receive proposed
   measurements. For each varied environment, choose a prospective study or
   additions to existing calibration data. The other environment remains fixed
   at its uploaded calibration observations. Existing observations are held
   fixed in every simulation; additions never reduce historical SEM.
2. Specify expected behavior using a fitted source curve for each varied
   environment. Its source may be the existing calibration data or a separate
   uploaded time course. Select its generating model independently of the
   IVIVC calibration models. A fixed environment may omit a generating reference
   when only precision and calculation success are needed; error or coverage calculations
   requiring that missing reference remain unavailable.
3. Specify individual future measurement variability in each varied environment
   using constant SD, constant CV with an SD floor, or a time/SD profile. Values
   use the analyzed response scale. Existing reported SD/SEM takes precedence.
   If old precision is missing and needed for weighted additions or schedule
   generation, supply it or explicitly assume the future error model for those
   historical rows. That assumption treats unqualified rows as individuals,
   evaluates SD at their observed responses/times once, and holds it fixed.
4. Choose Approach 1 or 2 and the prediction method. Approach 1 uses one
   time-mapping model. Approach 2 has separate in vitro and in vivo calibration
   models, both initially exponential; choose the same or different models.
   One selected pair is used for every candidate. These choices do not change
   the source models describing expected data. Define relationship evaluation
   times or response levels as appropriate, and optionally supply a separate
   target in vitro dataset. The same target inputs
   are used for every candidate and experiment.
5. Add named candidates, specifying proposed times and independent replicates
   per time in each varied environment. Alternatively, generate a candidate
   schedule from a first/last/step grid and a number of proposed times. Use
   **Generate and preview candidate times** to review the proposed times before calculating
   the full comparison, or calculate directly to generate and assess them
   in one request.

There are at most six candidates per request. Manually specified times may
include times already measured: the requested replicates are additional
independent observations, not replacements for the old measurements. In
additions mode, an empty manual schedule requests no additional measurements
in that environment. This permits an existing-data-only baseline when both
environments already have calibration observations. A prospective environment
must receive proposed measurements.

Synchronous requests are limited to 200 simulated experiments per candidate,
200 source parameter draws, 500 propagated interval draws, and 200 optional
target observations. Combined simulation/propagation limits can require smaller
settings when several candidates or many output coordinates are requested.

Generated schedules use the existing local information criterion for expected
**curve recovery**, followed by calibration assessment. Existing observations
contribute their actual precision and remain fixed. Generated additions use
previously unmeasured times; use manual schedules to request more replicates at
existing times. With both environments varied, their candidate schedules are
generated separately. This is not optimization specifically for IVIVC quality
or joint optimization of a complete paired study.

### Reviewing generated candidates

The separate generation action fits the selected generating sources and uses
the same curve-recovery optimizer as the full comparison. It does not simulate
new calibration datasets, fit an IVIVC, or assess target predictions. Only
inputs for the varied environments are needed; the fixed environment, target
uploads, relationship evaluation settings, and simulation/interval-draw
settings can be completed later. Source parameter draws and the random seed
still apply. All active candidates in the varied environments are interpreted
so generation uses the same source domains as the subsequent comparison.

The preview reports proposed times, new replicate counts, existing times held
fixed, source and measurement assumptions, and feasible generation grids.
Existing data contribute their supplied precision; the proposed replicate
count does not replace that precision. With both environments varied,
generation runs independently in each environment.

Use **Copy to editable schedule** to transfer a candidate's generated times to
its manual inputs. This is an explicit schedule snapshot: later source or
measurement changes do not silently optimize it again. Leave the candidate
in generated mode when it should be regenerated during calculation. After
changing inputs, the old preview remains visible and is marked out of date;
generate again before copying it. A failed generation preserves both the
previous preview and the last successful comparison. No preview is required
or trusted as numerical input by the calculation endpoint.

### Response scales and uncertainty

Initial-value or min-max normalization uses constants calculated once from each
environment's selected source, or its existing data when no generating curve is
requested. The same affine transformation is applied to its existing values,
source values, and SD/SEM. Optional one-minus reversal is also fixed. Those
constants remain unchanged across candidates and simulated experiments; each
newly simulated calibration dataset is not normalized by its own noisy extrema
or baseline. Optional target data use their own fixed preprocessing constants,
as in the IVIVC app. Logarithmic axis scaling is unavailable in this workflow.

The numerical adapter calls the shared calibration-simulation and IVIVC APIs.
Each experiment samples complete generating curves, simulates only the proposed
calibration measurements, assembles them with the fixed historical rows, and
repeats the selected IVIVC fit and prediction. New mean observations have
SD divided by the square root of their own replicate count; already supplied
historical SEM is never divided again. Independent raw observations and
reported means retain the existing backend's row/precision conventions.

Approach 2 uses observation uncertainty in its fitted curves and propagates
fitted and supported target-input uncertainty. Approach 1 repeats the ordinary
interpolation and time-to-time fit used by the IVIVC app. Measurement variability
affects the simulated datasets, but supplied response SD/SEM does not weight
that mapping fit or enter its regression-parameter intervals. Its variation
across simulated studies is reported separately from those fitted intervals.
Target response uncertainty is not supported for Approach 1.

Source-curve uncertainty is distinct from future calibration measurement noise.
Separate environment reference ensembles and measurement errors are treated as
independent. Candidates share trajectory selections and standard-normal errors
at common times, including shared replicate draws when counts differ. Future
calibration noise does not add scatter for individual downstream in vivo target
measurements to the target prediction intervals.

### Reading calibration results

**Selected sampling times** provides a collapsed **Exact times and explanations**
disclosure for both approaches. It follows the existing three-design Inspect
selection, independently of reconstructed-curve availability or fit success.
Each environment retains its own time coordinates and its actual retained and
proposed measurements. Manual and generated origins come from the saved schedule
records. Existing `fixed_times` in calibration generation denote history rather
than mandatory new measurements. Historical counts are not replaced with planned
replicate counts, and unknown independent units remain unreported. A link beside
the candidate table opens the disclosure. Selection preserves its open/closed
state; without scripting all schedules remain accessible in native HTML.

For Approach 2, **Recovered calibration curves** leads the graphical results.
Select up to three candidates in the design table. The default environment is
the varied environment (in vivo when both vary); switch between in vitro and
in vivo without recalculation. Each design has a consistent color. Its median
fitted response and shaded pointwise 2.5th–97.5th percentile range share one
legend entry, so clicking the entry hides or shows the curve and range together.
The gray dashed guide is the central generating reference when supplied.

These curves are evaluated from retained calibration profile fits on a common
environment-specific time grid. No new fit or simulation is performed.
Pointwise summaries use available fitted responses; failed fits and available
study counts stay visible. A median can use one value; a range needs two.
The ranges describe variation across simulated studies under the source and
measurement assumptions, separately from confidence intervals within one fit.
Identical reconstructions in a fixed environment are shown once without a
sampled range; unchanged historical observations do not imply known truth.
Curves outside a candidate's sampled time range depend on model extrapolation.

The collapsed **Illustrative simulated study** always uses study 1 for every
selected candidate, including failed fits. It overlays retained existing
observations once, newly simulated calibration rows, fitted responses, and the
matching sampled generating truth where available. Added rows at existing
times remain additional rows. The example is unavailable if shared generating
selections cannot be verified; a different successful study is never substituted.
Numerical tables provide the plotted responses and example observations, and
remain usable when Plotly is unavailable. Design selection and environment
switching do not mark calculation inputs changed. Approach 1 retains its
time-mapping results and an explicit explanation that separate parametric
calibration response curves are not available for that approach.

**IVIVC relationship** and **Specified target predictions** now overlay the
selected designs using that same selection and palette, including Approach 1.
One legend entry toggles a design's estimate and its uncertainty region together.
The first candidate is initially selected for display, without assigning a rank.
These displays reuse retained output evaluations; they do not fit or simulate
again. Their leading curves show pointwise median estimates and empirical
2.5th–97.5th percentile ranges across available simulated studies. A central
estimate needs one value; a range needs two. Per-design usable counts retain
the number of requested experiments as their denominator, and missing values
remain gaps. Gray assumed-truth guides are shown only where retained truth
exists in target-prediction and study-1 views, with availability counts, and
describe generating assumptions rather than external validation. The
relationship summary instead uses the dashed **Central generating relation**
described above. It is evaluated from the central references, not from the
median of sampled truth values. Clearing the selection leaves that generating
context while removing candidate estimates and ranges. Its numerical values
and an explicit explanation when unavailable are rendered without JavaScript.

The repeated calibration assessor requests derived time constants and their
sampled uncertainty only for `tau_ratio`. Response-ratio and observed-response
inverse assessments still fit both environments, retaining the same coefficients,
covariances and selected output evaluations. Their unused profile `tau_estimate`
and `tau_sd` fields remain unset. The general `fit_ivivc` API defaults to
`calculate_tau=True`; callers restricted to methods that do not need tau can opt
out explicitly with `calculate_tau=False`. Approach 1 continues to omit tau.
The shared starting-value search retains its complete random/model-specific
start set, optimizer and seed. Runtime warnings are suppressed around each
optimizer, including in process workers, instead of resetting that filter at
every objective evaluation. A single finite-value check replaces separate NaN
and infinity checks; the weighted/unweighted residual sum of squares is unchanged.

Combined Approach 2 comparisons use a calculation-owned component-fit reuse
scope. Keys retain exact array dtype, shape, row order and bytes, uncertainty
values and metadata (including replicate counts), environment role, model and
callable identities, registry fit settings, selected metrics, tau requirements,
and explicit/resolved fitting configuration. There is no rounding or matching
on N/n alone. Inputs have already passed the ordinary preprocessing path.
Cache hits return independent copies of `ProfileFit`, including nested
diagnostics, and preserve read-only uncertainty arrays. Only successful fit
returns are stored; raised failures continue through every assessment's existing
error handling. Recovery and output evaluation are not cached by this change.

The context-local store is limited to 4,096 entries and an estimated 32 MiB of
retained keys/results, evicting least-recently-used entries. Large entries are
not retained. Unseeded grid searches, unseeded shuffled cross-validation, mutable
RNGs and opaque configuration objects bypass reuse. All entries are cleared
in a `finally` path on completion, failure or cancellation; separate/nested
calculations and threads have separate scopes. Source preparation and ordinary
IVIVC API/legacy app calls outside this scope keep their existing behavior.
The backend-only `compare_combined_designs(..., reuse_ivivc_fits=False)` switch
supports local equivalence/profiling comparisons. There is no new UI setting.
With the optional profiler, compare the `ivivc_core.fitting.fit_profile` call
counts: assessment and processed-study counts still include every requested
study, even when a component fit is reused. Approach 1 has no component reuse.

Relationships keep the selected method's native quantity and coordinate:
response ratio versus in vitro time, in vivo versus in vitro time, time versus
response, or a scalar time-constant ratio compared by design. Target predictions
lead with **In vivo response versus in vivo time**, with the native evaluation
view also available. For response-ratio prediction, times are fixed and the
response range is vertical. Time-based methods show a horizontal range of
predicted times at each supplied target response; this is not a response range
on a common in vivo time grid. Coordinates retain the target observation order.
Nonmonotone/repeated response levels use interval markers rather than a filled
region that could suggest a single-valued response curve. If the supposedly
fixed coordinate varies across studies, the native view remains available and
the response summary states why it cannot be constructed.

Each output also has a collapsed **Illustrative simulated study 1** view using
the same predetermined experiment as the calibration-curve example. Its fitted
bounds describe uncertainty within that IVIVC, separately from the across-study
ranges. Failed first evaluations stay unavailable, and bounds are not altered
to force them to contain the point estimate. Numerical plotted values follow
selection and view changes and open when plotting is unavailable. The former
interval-width-only plots are replaced by these direct output views. Width,
RMSE, coverage, availability, and detailed statuses for all designs remain in
the collapsed **Precision, error, and availability for all designs** section.
Those server-rendered pointwise tables also retain the plotted median, central
95% range, and usable-estimate count for both approaches, including when plotting
or scripting is unavailable. These ranges use point estimates across studies;
they do not pool the lower and upper fitted bounds from individual studies.
Results retain explicit proposed times/counts, fixed-data and source provenance,
normalization constants, generating-model assumptions, and whether schedules
were specified or generated. The comparison reports fit success, point and
interval availability, interval widths, and error/coverage where generating
truth is available. Coordinates and units identify whether an output is an
in vivo response, an in vivo time, or a dimensionless ratio.

Widths and errors are conditional on the corresponding calculations being
available, with their counts retained. Coverage uses the backend's stated
denominator: every experiment with known truth, including unavailable intervals
as not covering; conditional coverage among available intervals is separate.
Missing truth produces unavailable error/coverage, not zero error. Calculation
failures remain in success and availability denominators, with stage details.
For example, a finite reference time grid does not define a time-constant
integral to infinity, and uncertain target observations do not by themselves
specify the latent target truth. Precision can still be reported when those
error or coverage quantities are unavailable.

Generating curves are assumptions, not externally observed truth for a future
study. A narrow interval or favorable simulated error does not establish an
overall best model, transferability, or sufficient calibration data. Compare
the tradeoffs and check scientific plausibility. Small differences can reflect
Monte Carlo variation; advanced controls set source parameter draws, propagated
interval draws, simulated experiments, and the seed.

## Schedule inspection data and endpoint ranges

In **Calculation settings → Recovery endpoints**, select T50/T90 (the defaults),
additional percentage decreases, and/or fixed absolute response thresholds.
The absolute thresholds share an explicit decreasing/increasing direction and
use the analyzed response scale after preprocessing. Duplicate definitions are
reported once; at most 20 endpoints can be selected. Unchecking both defaults
and leaving the optional fields empty selects none. These reporting choices
do not alter optimization, IRMSE, or independently specified timing requirements.

The reference endpoint table includes the median time, central 95% range, and
reference weight reaching each selected endpoint by the assessment horizon.
Tx means an x% decrease from each trajectory's **own** positive, finite response
at the shared milestone baseline time. Absolute thresholds keep one fixed
response level for all true and recovered curves. Endpoint times are in vivo
time coordinates, not durations since baseline. Search starts at baseline,
including an absolute threshold already satisfied there, and ends at the
assessment horizon. Crossings use linear interpolation between assessment
grid points, with the exact baseline and horizon included. Missing baseline
values are evaluated from the reference or retained fitted parameters without
refitting or changing the IRMSE evaluation grid.

Reference bounds are the weighted 2.5th and 97.5th percentiles of crossing
times. Non-reaching trajectories retain their weight beyond the
horizon. An unresolved percentile reads **Beyond the assessment horizon**;
it is neither discarded nor replaced by the last sample or assessment time.
An invalid baseline leaves the milestone unavailable. One usable reference
trajectory supplies a median when resolvable, but no sampled uncertainty range.

**Endpoint recovery** follows the existing schedule selection and colors.
Endpoints are computed separately for every simulated true/recovered curve,
then summarized; an endpoint of the median curve is a different quantity.
Recovered medians and central 95% ranges use equally weighted simulated studies
with valid endpoint outcomes, including noncrossings beyond the horizon.
Failed fits and invalid successful curves remain separate counts. A range
requires at least two valid outcomes and describes variation across studies,
not uncertainty within one fitted curve.

Timing errors pair each recovered endpoint with that simulated study's own
true endpoint. Median and 90th-percentile absolute errors use only pairs with
two finite times and show their denominator. Expanded availability details
report true-only crossings, recovered-only crossings, neither reaching,
invalid curves, failed fits, and median signed error (recovered minus true).
Two noncrossings never count as zero timing error.

In **Curve recovery versus study size**, **Recovery measure** switches the plot
and schedule-performance table together between whole-curve IRMSE and any
selected endpoint. Endpoints offer **Absolute timing error** (median and 90th
percentile, with finite-pair counts) or **Recovered endpoint time** (median and
central 95% range, with valid/reached counts). The successful-fit and failure
columns remain visible. Endpoint-time ranges describe variation across
simulated studies, separately from the fitted curve interval widths shown
with IRMSE. Unavailable/beyond-horizon percentiles stay explicit in the table;
they are never mapped to the assessment horizon. An error bar is drawn only
when both range bounds are finite and at least two valid outcomes exist.

All schedules remain on the study-size plot. Colors identify schedule types:
suggested schedules in teal, evenly spaced schedules in orange, and manual
schedules in purple. Solid/circle and dashed/diamond traces distinguish the
two error statistics; manual schedules remain separate points. Inspect controls
the detailed views below without adding duplicate plot points or legend items.
Switching measures preserves the detailed-view selection, performs no request,
and does not change comparison freshness. Returning to IRMSE restores its
original numerical measures. If Plotly is unavailable, the measure controls
still update the numerical table; a stale plot is not left under a new label.
Changing the measure or endpoint summary draws a fresh figure, resetting the
axes and legend state for the new units and statistics. A view with no finite
values retains its axes and an explanatory annotation; it is not a rendering
failure and does not discard beyond-horizon outcomes. Returning to a usable
measure restores the ordinary plot. Actual rendering errors retain their
original exception in the browser console, together with the plot and view IDs.

Each calculated planning result also contains compact numerical inspection
data. Select up to three schedules in the performance table to inspect their
timelines. The first suggested schedule is selected initially; this is a display
default rather than a ranking. All selected schedules share one time axis,
with a separate vertically stacked row for each schedule. Remaining selected
schedules keep their colors when another schedule is added or removed. Once
three are selected, deselect one before choosing another. Clearing all
selections hides the timelines until a schedule is chosen again.

The study-size performance plot uses concise vertical labels with full units
and measure definitions in its hover text, help, and table. Its horizontal
range follows the compared total or new-time counts, including a zero-addition
baseline when present. Both the initial SVG fallback and interactive measure
views use integer count ticks and preserve space around a single count.
Changing the inspection selection leaves this full performance comparison
unchanged.

The timeline uses open circles for completed observations, squares for fixed
proposed times, diamonds for explicitly selected latest-before anchors, and
filled circles for other proposed times. An anchor takes diamond precedence
when a point is also fixed; hover text and **Exact times and explanations**
retain all roles and overlapping timing contributions. The baseline remains a
vertical guide even when it is not sampled. Latest completion is a separate
guide where applicable, including gap filling with earlier new opportunities.
Shading shows resolved windows, with deadline lines for latest-before rules.
Exact requested/resolved bounds and statuses remain under **Timing details**;
unresolved bounds are not drawn at the study end. A time inside a
window is not thereby individually mandated.

Selection changes use the current result without further requests or
simulations, and never mark the analysis inputs changed. The comparison's
existing settings and out-of-date behavior apply to the inspection data as
well. Switching workspace views preserves the current selection; a successful
new calculation starts a fresh selection. A failed calculation
preserves it. The timeline supports hover, zoom/reset, and PNG download through
the shared Plotly renderer. If interactive rendering is unavailable, selection
still updates the exact-time tables, which open automatically. If the inspection
controller itself is unavailable, the native disclosure retains all schedules'
exact-time and compliance tables. The other
performance results remain available. On narrow screens, the timeline scrolls
horizontally; its explanatory key wraps below the chart rather than clipping
inside it.

The same selection controls the overlaid recovery plots. **Recovered response**
shows the median recovered curve for each schedule alongside the central
reference. **Recovery error** shows summaries of recovered minus each simulated
study's own generating curve, with a zero-error guide. Errors are paired before
summarizing; subtracting the central reference from a median recovered curve
does not produce that error summary. Values use the analyzed response scale.

Each selected schedule shows its pointwise central 95% recovery range when
available. The plot legend identifies the central reference and recovered
curves. Clicking a schedule's legend entry hides or shows its median and range
together; numerical tables and availability counts still follow the schedule
selection in the performance table. Changing the view or selection restores
the current curves and their available ranges together. These ranges reflect
the sampled reference trajectories and future
measurement assumptions across successful simulated studies; they describe a
different quantity from individual-fit confidence intervals or a reference-only
range. They are not simultaneous bands. A singleton supplies a median without
a plotted range. Fit success/failure counts and pointwise usable counts remain
visible even with a curve hidden through the legend, and missing values stay unavailable.
Curve portions outside a schedule's sampled time range rely on the model's
extrapolation; the timeline shows that sampling coverage.

Expand **Illustrative simulated study** to see the same predetermined first
simulation for the selected schedules. It always shows response, independently
of the summary view. Its generating true curve appears once, alongside
successful recovered curves and the means of newly simulated replicates.
Original completed rows appear once with their unchanged precision and reported
counts. A failed fit retains its explanation and observations; another study is
not substituted. This example has no study-number selector or fitted confidence
band because pointwise fitted bounds are not retained by the simulation output.
The existing fitted mean-curve interval-width metric remains separate.

**Numerical recovery values** and **Numerical illustrative-study values** expose
the retained grid values, ranges, counts, and observations. They are populated
only when opened and include at most the selected schedules. If interactive
plotting is unavailable, the corresponding numerical table opens automatically.
Selection, response/error views, legend controls, and the collapsed example all
operate on retained results without calculation requests. The selected view
survives schedule selection changes and workspace navigation. A successful new
comparison starts fresh; failed requests retain the prior display.

The shared selection and color state is available through
`DesignScheduleInspection.getSelection(resultElement)` and the display-only
`design-schedule-selection-changed` event. The shared renderer's
`DesignPlots.update(wrapper, figure)` serializes plot updates and coalesces
rapid changes to the latest selection. Result replacement disposes the
inspection controls and plots before initializing the new comparison.

The result contains an inert `application/json` element marked
`data-planning-inspection`, serialized with Jinja's HTML-safe `tojson` filter.
Its versioned payload has these sections:

- `reference` retains the central curve and existing pointwise weighted
  reference range, on their original time/response coordinates and analyzed
  response scale, separately from simulated recovery spread.
- `schedule_data` retains numeric times, point roles, baseline guides,
  resolved windows/deadlines, and unavailable schedule-generation outcomes.
  A point may be completed, user-fixed, or a retained latest-before anchor,
  and may contribute to multiple windows. Window contributions do not imply
  that an individual time was mandated. A manual or evenly spaced comparison
  does not inherit certified latest-before attribution from a suggested
  schedule with the same times. Completed measurements and planned new
  replicates remain separate. The milestone baseline guide and explicitly
  fixed timing-baseline points have separate flags: only the latter are
  excluded by the timing backend from window counts. Latest completed time,
  first sampling opportunity, evaluation range, and timing-context start are
  retained separately, so gap filling does not hide earlier new opportunities.
- `recovery` contains pointwise 2.5th, 50th, and 97.5th percentiles for recovered
  responses and recovery errors, with total, successful, failed, and usable
  counts. Errors are recovered minus that simulation's own true response,
  calculated before summarization. Simulations already sample the reference
  weights; these summaries use equal simulation weights and NumPy's linear
  empirical quantile method. They describe variation across successful
  simulated studies, separately from fitted-model confidence intervals and
  reference uncertainty. Fewer than two usable values leave the range
  unavailable; a singleton median remains available. Missing coordinates are
  JSON `null`, preserving gaps rather than substituting zero.
- `recovery.shared_example` identifies the predetermined first simulated
  study, using the same shared trajectory selection for every schedule. A
  failed fit stays failed; another successful study is not substituted. Each
  schedule retains that study's true/recovered curves and observed time means.
  Those means summarize the simulated replicates, rather than displaying all
  individual replicate observations. Original completed rows, their SD/SEM,
  and reported counts remain available separately. Pointwise fitted confidence
  bounds are explicitly unavailable because the simulation result does not
  retain them; the existing mean fitted interval width remains separate.
- `performance` supplies finite plot/table coordinates for IRMSE and selected
  endpoint measures, their labels, availability counts, and percentile statuses.
  It reuses the completed simulation summaries without recalculating endpoints.
- `endpoint_recovery` retains the selected endpoint definitions, equal-weight
  simulated endpoint quantiles, availability counts, and paired timing errors
  for each schedule. Nonfinite times are represented by null plus an explicit
  status; neither NaN nor Infinity is serialized.
- `endpoints` retains numeric crossing quantiles with explicit availability
  statuses, so unresolved horizon bounds do not require nonfinite JSON values.

Performance rows and both schedule inspection sections share stable
`schedule-N` identifiers within the calculated result. Only summary curves
and one example per schedule are included; the browser does not receive all
simulated studies. Presentation does not refit curves or rerun simulations.

## Checks

Install the test dependencies in the same environment used to run the app:

```bash
python -m pip install -r requirements-test.txt
python -m pytest tests/test_design_*.py
python -m pytest tests/test_study_design*.py
node --test tests/test_design_frontend.cjs tests/test_design_data_frontend.cjs tests/test_design_plots.cjs tests/test_design_timeline_figure.cjs tests/test_design_schedule_frontend.cjs tests/test_design_recovery_figure.cjs tests/test_design_recovery_frontend.cjs
python -m pytest tests/test_design_combined*.py tests/test_design_plotly.py
node --test tests/test_design_combined*.cjs tests/test_design_plots.cjs tests/test_design_frontend.cjs
```

The frontend checks use Node's built-in test runner and a small DOM fixture;
they require no additional JavaScript packages. Existing numerical and IVIVC
tests should continue to run in the usual application environment.
Routing checks exercise the Calculate button and Enter submission at standalone
and prefixed URLs while retaining uploaded files and comparison freshness.
They also check that the controller reads the declared URL even if a named
control shadows the form's URL property.

`test_design_navigation_markup.py` renders the shared input shell and
URL prefixes. It checks the persistent button's form ownership, focusable
navigation targets, and live feedback outside the busy form and hidden views.
The JS checks cover freshness, concurrent request cleanup, preserved editing,
and measured-offset updates; mocked rectangles do not verify browser geometry.

The integration tests run small real numerical workflows through Flask's test
client: import and uncertainty preview, schedule generation, adoption of
explicit times, calibration comparison, completed-only adaptive planning, and
switching reference sources. They check that each request uses its own current
uploads and that reported SEM is not divided by a new replicate count.
The deployment tests exercise a real WSGI prefix mount, static files, all POST
upload limits, JSON errors, and import/startup from a different working
directory. They use the WSGI application directly; they do not start a network
server or verify a particular hosting provider. Run the repository's full test
suite with `python -m pytest` when checking integration with other app changes.

### Browser and hosting smoke checks

Before using a deployment, run these checks in an actual browser against that
installation. DOM-fixture tests do not replace this check of both browser
controllers working together.

1. Open the workspace and check that styles, the application scripts, and the
   Plotly CDN script load. Confirm that the FDA logo, blue title, and shared
   control colors appear. Narrow the window to check that the header stacks
   without horizontal overflow. Check button hover/pressed states and keyboard
   focus, including the skip link. These assets should also load when the app
   is hosted under a URL prefix.
   Scroll through each task's inputs and check that section navigation and the
   bottom calculation bar remain available. Use keyboard navigation to jump to
   sections and confirm the focused heading or control is not behind either bar.
   Check narrow windows, browser zoom, and reduced-motion settings. Change tasks
   and workspace views; only the relevant section buttons should be shown.
   If using a prefix, complete the remaining checks at that prefixed URL.
   With a small configured comparison, check Calculate comparison and Enter in
   a single-line field. Both should submit the same calculation. A successful
   recalculation should replace the earlier comparison and its input record.
   After calculating a comparison, check hover values, zoom/reset, legend
   toggles, and figure download on the reference plot. Switch between Inputs
   and Comparisons and resize the browser; the plot should fit the visible
   panel. Recalculate to check that the replacement figure works. With CDN
   access blocked, the static reference plot and other results should remain
   available.
2. Import a small CSV and a workbook with multiple sheets. Read the columns,
   select the sheet and mappings, and preview mean/SD/count and mean/SEM data.
   Confirm the selected files remain available when changing workspace views.
   Hide and show each interpreted preview. Its caption and contents should
   stay intact without another request. Change a mapping while collapsed and
   check that the out-of-date notice stays visible. A successful new preview
   should open; a failed refresh should retain the earlier preview and its
   visibility.
   Confirm that import requests show the spinner and clear it after success or
   failure, without changing the current comparison's input provenance.
3. In Sampling choices, expand and collapse the three optional sections.
   Verify the summaries reflect edited values, closing sections retains their
   inputs, and validation links reveal the relevant controls. For an ongoing
   study, try Latest completed time, then return to a specified first time.
   Calculate a small measured-reference study comparison. Check the endpoint
   median and central 95% range, including a milestone that some or all
   reference trajectories do not reach by the horizon. Such bounds should
   state **Beyond the assessment horizon**. Select three schedules and verify
   stacked timeline rows, a shared time axis, point-role hover text, and exact
   times. Deselect and reselect schedules; the remaining colors should stay
   consistent. Clear all selections, then choose one again. Check that these
   actions leave the comparison/input status unchanged and make no new
   calculation request. With CDN access blocked, selection and exact-time
   tables should still work. Switch the recovery plot between response and
   error, use the legend to hide/show a schedule's curve and range together,
   and inspect numerical values. Check hover/zoom/download on the study-size
   plot as well. Switch its recovery measure between IRMSE, Tx, and an absolute
   threshold, then switch endpoint error/time views. Confirm headers, values,
   units, availability counts, and schedule-type colors follow the
   controls without recalculation or a freshness change. Try beyond-horizon
   bounds, failed fits, and a comparison with no selected endpoints. Select and
   deselect schedules: the study-size plot should retain its original points
   and legend while the detailed views follow the selection. Switch rapidly
   between measures, including an entirely unreached endpoint, then return to
   IRMSE and confirm that the graph and ordinary status return. With the
   Plotly CDN blocked, the numerical table should still switch measures and
   should not retain an old plot under the new label. Expand
   the shared illustrative study, confirming that a failed example remains
   failed and that original completed observations appear once. With CDN
   access blocked, the recovery tables should open automatically and continue
   to follow the same selection. Exercise an IVIVC
   reference and an empirical time-scale reference with their own input files.
   In **How the reference was constructed**, check hover, zoom, legend controls,
   and download for each source plot. For an IVIVC reference, verify both
   calibration plots and the target in vitro observations on their own time
   axes, with clean captions and source fits only where available. With CDN
   access blocked, each plot should retain its static fallback.
   Add completed observations and one timing requirement, then recalculate.
   Check the short timing summary and schedule-name flags. Expand Timing
   details for the shared bounds and grouped study-size diagnostics, then Exact
   times and explanations for selected compliance counts and deadline choices.
   Try an unavailable milestone and an infeasible study size; their outcomes
   should remain visible without selecting a schedule. If inspection scripts
   are unavailable, exact-time tables should remain accessible for all schedules.
4. In calibration comparison, generate a candidate, copy it to editable times,
   and assess it alongside an explicit candidate. Check both Approach 1 and
   Approach 2 when they are to be used. In both planning and calibration, try
   a different model for each environment and switch approaches, sources, and
   tasks. The choices should be retained, with only active controls submitted.
   Check both model names in the calculated inputs and source-fit records.
   Varying both environments should retain
   their separate source and measurement assumptions.
   For Approach 2, select up to three designs and switch the recovered-curve
   environment. Click a legend entry and confirm that its line and shaded range
   hide together. A fixed environment should show an identical fitted curve
   once. Open the shared study-1 example; check its observations, matched truth,
   and explicit failures. None of these controls should send a calculation or
   mark inputs changed. With the CDN unavailable, numerical tables should still
   work. Approach 1 should show its mapping explanation and retain its existing
   relationship and target results.
   In both approaches, check the relationship overlays and target prediction
   views with the same selected designs/colors. A legend entry should hide its
   central curve and range together. Time-method target ranges should run
   horizontally; nonmonotone response levels should use interval markers.
   Check scalar time-constant comparisons, unavailable points, and a failed
   first study. Expand the precision/error details to inspect all designs and
   confirm that narrower fitted intervals are considered alongside coverage,
   error, and availability. None of these display controls should recalculate.
5. After a successful calculation, change an input, replace a file, and submit
   an invalid request. Earlier output should remain visible with its original
   provenance and an out-of-date label. Stale generated times must not be
   copied into the current inputs. Check that validation links reach the
   relevant control and that requests work again after correcting the inputs.
   Check that the bottom bar switches between current and out-of-date messages,
   and that Recalculate comparison is available from both workspace views.
   Start a calculation and edit an input while it runs; completion should retain
   the editing position. An unchanged successful calculation should instead open
   Comparisons at its heading. Check spinner cleanup after both success and an
   unavailable connection.
6. Open a second tab to confirm it starts with a separate draft. Refreshing the
   original tab should start a new workspace; uploads and results are not
   restored. If running the IVIVC app too, verify it remains available at its
   own entry point and port.
7. In Combined results, select one and then five designs with long names.
   Resize repeatedly between narrow and wide windows, switch workspace views,
   and reopen nested details. Recovery curves should retain their drawing
   height, with bottom space following the native legend's actual rows. Only
   availability exceptions should have external colored names and notices;
   those names should wrap beside their dots. Clear and
   restore selections, then check colors against the comparison table and
   curves. Legend clicks should hide each design's line and range together;
   resizing should retain that visibility and zoom. Use the camera button after
   zooming and hiding a design. Open the downloaded PNG and check its current
   axes, visible curves/ranges, and native legend. Repeat with narrow and wide
   windows and a tall five-design timeline; image dimensions should be three
   times the rendered figure dimensions, without stretching or clipped legends.
   Check a download in each task. Block Plotly and confirm static fallbacks,
   availability notices and numerical details remain available. With coincident
   source and retained observations, check that the larger open diamonds remain
   visible above source points in both interactive and static plots. Calculation
   notes should start closed, show their count, open by keyboard, and be absent
   when empty.

For a live progress smoke check, run several candidates with both recoveries
and IVIVC. Confirm the study total counts each candidate-study once, assessment
subcounts advance, and summarization precedes replacement of results. Change
inputs or navigate while it runs and check that the current position is kept.
Repeat with a failed fit, an unavailable schedule and an interrupted connection;
earlier results must remain available on failure. Check a buffering deployment
and the JSON fallback separately. Verify the status text wraps on narrow screens
and that screen-reader announcements remain usable during frequent updates.

Reports remain a disabled placeholder. Detached jobs and saved workspaces
are outside this request-scoped interface.
