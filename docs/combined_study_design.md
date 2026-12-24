# Using Combined study design

Combined study design compares proposed in vitro and in vivo measurements under
supplied assumptions about expected behavior and measurement variability. It
can assess recovery of either response curve, the fitted IVIVC, and predictions
for a specified independent target. Each assessment uses the same simulated
study observations, and its results remain separate.

## Open the workspace

The design app opens directly in **Combined study design**, its sole visible
task. Use its assessments and study modes to plan or extend an in vivo study,
compare calibration plans, or balance measurements across both environments.
Start the design app with `python design_app.py` and open
`http://127.0.0.1:5001`. See the [frontend reference](design_frontend.md) for
installation and hosting details.

Model selectors start at **Choose a model**. Select every model needed by the
current setup: source models, generation/recovery models, and any IVIVC mapping
or calibration models. In vivo reference fitting and empirical scaling also
have their own model choices. The live overview and map identify missing
choices and link to the relevant controls. Switching approaches or sources
preserves both chosen models and intentionally blank choices. Guided starting
points leave model and analysis choices to you. IVIVC approach and prediction
method also start blank, separately for reference-building and assessment.
Choose an approach before choosing its method, even when it offers only one
method. Approach 1 requires an explicit interpolation choice, including when
you want its default alignment or no interpolation. Missing active choices are
highlighted in the live setup/map with links to their settings and block
submission until resolved. Compatible choices are retained across source,
approach, assessment, and task switches; a cleared choice stays blank.

Approach 3 reference-building keeps its existing interpolation default. That
automatic default is not carried into Approach 1 as a user choice; an explicit
interpolation selection remains available when compatible. Study modes,
expected-behavior sources, preprocessing, uncertainty controls, and numerical
settings keep their existing defaults. Generation previews require IVIVC
choices only when they build a reference for a generated environment; they do
not require choices for the later assessment of simulated studies.

## Keep the data roles clear

**Expected behavior** supplies the trajectories from which proposed
measurements are simulated. A separate measured source does not count as
completed observations. In vivo expected behavior can also come from a model
fitted to IVIVC predictions or an in vitro curve with empirical time-scale ratios. The ratio
convention is **in vivo / in vitro**: a ratio below one represents a faster
in vivo process under that scaling assumption.

**Retained observations** are measurements already completed in the environment
being studied. Their responses and supplied SD/SEM stay fixed across candidates.
For each environment, select a new study, additions to retained observations,
or retained observations only. A fixed environment may omit an expected-behavior
reference; calculations requiring its assumed truth are then unavailable.

An **independent assessment target** supplies in vitro data for the prediction
whose performance you want to assess. It stays the same across candidates. It
is separate from any target used to generate an in vivo reference and from the
calibration observations simulated for each candidate.

## Start with a common question

The optional **Guided starting points** panel appears above the live setup
overview. Choosing an item previews its changes; **Apply starting point** sets
those workflow choices in the ordinary controls. Selecting an item alone does
not change inputs or make completed results out of date.

| Starting point | Initial workflow |
| --- | --- |
| Plan an in vivo study | New in vivo study, in vivo recovery, matched count sweep. |
| Add measurements to an ongoing study | Retained in vivo observations plus additions, in vivo recovery, matched count sweep. |
| Compare IVIVC calibration plans | New in vivo calibration measurements, retained in vitro observations, IVIVC relationship assessment, matched count sweep; independent target assessment starts off. |
| Balance in vitro and in vivo effort | New studies and curve recovery in both environments, independent count grids; IVIVC assessment can be added afterward. |
| Assess existing measurements | Both study modes set to retained-only, in vivo recovery, no systematic sweep; a named baseline row is enabled if needed. |

Uploads, source/model choices, variability, preprocessing, numeric entries, and
named-design values remain available. Compatible references and existing named
designs remain selected; the normal source controls resolve an incompatible
reference choice when study mode changes. Review the expected-behavior source,
required uploads, and live overview before calculating. A starting point does
not establish that the data, requested workload, or study design are feasible.

The **Current setup** label identifies the applied starting point. Editing a
workflow choice set by that starting point changes the label to **Customized
from…**. Model, source, and numeric edits do not reapply or reset the starting
point. Selecting a different item previews another option until Apply is used.

## Set up a comparison

1. **Select the assessments.** Choose curve recovery in either environment,
   IVIVC assessment, or both. Approach 2 can use different in vitro and in vivo
   models. The source model, generation/recovery model, and assessed IVIVC model
   have different roles and are selected independently.
2. **Supply data and expected behavior.** Check the mapped columns, uncertainty
   interpretation, and response scale. Measured sources and their retained data
   use the same fixed preprocessing constants. For an IVIVC-derived or scaled
   in vivo reference, retained responses and SD/SEM must already use the
   analyzed reference scale. Specify a supported reference range; extrapolation
   is an explicit assumption where the selected source method permits it.
3. **Decide whether to update a separate reference.** An optional update
   reweights complete reference trajectories using retained observations and
   their precision. Those observations must be independent of the prior source.
   Fitting retained observations directly uses them once and does not also
   apply this update.
4. **Specify future variability.** Choose individual SD, CV, or an individual-SD
   time profile in each varied environment. CV is a fraction: `0.1` means 10%.
   Future SD is `max(CV * abs(expected response), minimum SD)` on the analyzed
   response scale. Replicate counts describe independent units. Historical SEM
   is never divided by the future count; any assumption used for missing
   historical precision must be selected explicitly.
5. **Choose a count sweep.** The default **Matched counts** combines the
   new-distinct-time choices N = `3, 4, 5` with replicate choices n = `1, 2, 3`, giving
   nine candidates. Both selected future environments use the same count pair
   and generate their actual times separately. To hold one future environment
   constant, choose **Vary in vitro only** or **Vary in vivo only** and enter one
   count pair for the companion. **Independent counts** crosses the environment
   grids; two three-by-three grids give 81 candidates. Lists accept commas or
   spaces and can contain irregular choices. Switching modes preserves separate
   independent and held-companion entries.
6. **Add specific or named designs when needed.** Open the optional section and
   add an explicit schedule or a generated schedule with selected count choices.
   Named designs are included alongside the sweep; closing the section does not
   remove them. Uncheck the sweep option to compare named designs alone. Each
   named replicate field accepts one count or up to six choices. Pair lists in
   order or request all combinations within that row; a single count is reused.
   Different named rows are not combined automatically. Shared expandable help
   explains these inputs without repeating it beneath every field.
7. **Preview generated times, then calculate.** Check the proposed allocations,
   timing diagnostics, and measurement totals. A generated sweep variant can
   be added as an editable copy while preserving the sweep. Calculation uses
   the current active inputs; later edits mark the displayed comparison out
   of date until recalculated.

Generated N means **new distinct times**, including required new times and an
included proposed zero. Retained times do not consume that count. Manual sampling at an existing
time adds new measurements without adding a distinct time. When all selected
environments contain retained observations only, the sweep controls are inactive;
add a named design to assess that baseline.

There are at most six named rows, six replicate choices per environment, and
100 expanded candidates. Generated counts range from 1 to 30 new distinct times,
and independent replicates range from 1 to 20 per proposed time, inclusive.
Named manual schedules accept up to 30 proposed times. These bounds apply to
new allocations; retained observations and historical replicate counts keep
their own recorded values. Recovery and IVIVC comparisons allow up to 20,000
candidate-study simulations. IVIVC assessment additionally allows up to
10 million propagation draws and 100 million evaluated point draws. Each
candidate still permits 2–200 studies, and each study permits 2–500 IVIVC draws.
The separate calibration task retains its existing limits. These totals
use the expanded candidate count, including schedules that may prove
unavailable. Exceeding a limit gives an input error before source fitting;
the app preserves the requested settings rather than reducing them silently.
The always-visible **Calculation size** panel above Current calculation setup
and Current calculation map shows the requested candidate and candidate-study
totals prominently, with systematic/named counts, applicable draw totals, and
request limits. Its links reach count choices, named designs, each active
environment's sampling opportunities, studies per candidate, and IVIVC draws.
Links open the relevant collapsed settings without changing values or running
a calculation. Local feedback remains beside the candidate controls. The live
setup and map repeat candidate counts in Compared designs/Candidate allocations
and the candidate-study total in Results to calculate, with editing links.
Incomplete counts stay unresolved; clearing all assessments clears the estimate.
If an imported target is needed to count
the evaluation points, the complete point-draw total is checked during
calculation. The summary does not predict elapsed runtime.

Repeated IVIVC assessments calculate time constants and their sampled uncertainty
only when the selected prediction method is time-constant rescaling. Response
ratios and observed-response inverse mapping retain both calibration fits but
omit these unused derived quantities. Starting-point searches retain the existing
local optimizer, residual weighting and sum-of-squares objective. Objective
evaluations share the enclosing optimizer's runtime-warning filter and use one
finite-value check. Study counts and uncertainty-draw defaults are unchanged.

Every registered model supplies a deterministic initialization hook. Linear
uses the least-squares intercept and slope; Linear (zero intercept) uses the
least-squares slope through the origin. Power starts with that same through-origin
slope and exponent one, then fits both parameters freely. These guesses retain
zero times and signed responses; finite pairs are used only to construct the
guesses, without changing the fitting pipeline's input handling. Empty or
degenerate data receive finite neutral guesses; this does not establish
identifiability or make unavailable fit uncertainty usable. The hooks are shared
by IVIVC and study-design fitting.

The assessed IVIVC within each simulated study uses **model-derived starts only**
by default. Every valid model-derived start is still optimized; this does not
mean taking one unrefined guess. In **Advanced calculation settings**, enable
**Include random starting points** to add 1–200 random starts per fitted model;
the count starts at 25, matching the previous search. Approach 1 fits one
time-mapping model and Approach 2 fits one calibration model per environment.
The random starts use the existing bounds, seed and sampling scheme. Source,
reference-building IVIVC, schedule-generation and curve-recovery fitting retain
their own initialization settings. The separate calibration task and ordinary
IVIVC APIs retain their existing defaults.

Use additional random starts to check fit stability or investigate an unexpected
or failed fit. Convergence alone does not certify the best solution. Disabling
the option requests zero random starts, including after a fit failure; failed
fits remain in the availability diagnostics. The count is ignored when the
option or IVIVC assessment is inactive, and generation previews ignore both
assessment-initialization controls. Existing choices are retained in the draft
when switching assessments or approaches. The live setup/map describe the active
initialization policy with links to the advanced controls. The completed
overview/map and complete settings record the submitted policy. Local validation captures
retain the actual search count, and profiler metadata records the selected
policy. Model-derived-only fitting can be checked using `--random-starts 0`.

Within one Combined calculation, Approach 2 reuses a profile fit when that
environment's analyzed observations, uncertainty/replicate metadata, model and
fitting settings match exactly. This is useful when independent allocation
sweeps repeat one environment alongside several companion allocations, or when
an environment stays fixed. Each assessment still receives its own result and
independent fit object. Relationship/target evaluation, recovery fits, truth,
availability and processed-study counts retain their existing definitions.
The reuse store has entry and estimated-memory limits, is cleared after the
calculation, and bypasses uncontrolled fitting randomness or unsupported
configuration values. Failed fits are still attempted and recorded separately.
Approach 1 keeps its ordinary time-mapping fitting path.

While calculating, the spinner shows **Processed X / Y candidate-study
simulations**, the current design and assessment, and that assessment's study
count. Each candidate-study counts once across the selected recoveries and IVIVC;
failed attempts count as processed. Preparation of source curves/schedules and
summarization of results have their own messages. Unavailable schedules reduce
the assessed total, with skipped studies stated alongside it. Propagation draws
do not add to the study counter. These counts describe work, not fit success or
time remaining. Earlier results stay visible until a successful result arrives.
Editing inputs or navigating during calculation keeps the existing freshness
and navigation rules. Browsers without streaming support retain the spinner
and receive the final result in the usual way.

Manual schedules keep their times across replicate choices. Generated times
can change with replication, especially when existing observations already
supply information. To isolate the effect of replicate count at unchanged
times, use a manual schedule or an editable copy of a generated variant.

## Time zero and measurement counts

**N is the number of new distinct sampling times in that environment.** For a
new study with time zero included, N = 3 means a proposed time-zero measurement
and two other times. With retained data, N counts only new distinct times beyond
the retained times. **n is the number of independent replicates at each proposed
time**; it does not change the precision or replicate counts of retained data.

| Example | Retained times | Proposed times | New distinct times | Total distinct times | New measurements at n = 2 |
| --- | --- | --- | --- | --- | --- |
| New study, zero included within N = 3 | None | 0 and two later times | 3 | 3 | 6 |
| Add N = 3 times to a retained zero | 0 | Three new times | 3 | 4 | 6 |
| Manual repeat at retained zero | 0 | 0, 4, 8 | 2 | 3 | 6 |

Generated new studies default to **Include when available** for time zero.
This uses an existing opportunity within the supported reference range and
respects excluded times. The generator first tries zero within the requested N;
if no usable schedule is found under the other requirements and search limits,
it can release this default and try without requiring zero. Results record
whether the default was included or released and why. The setting does not
extend the reference, insert an opportunity outside the grid, or increase N.

Choose **Let schedule generation choose** to remove this preference; the
optimizer may still select zero. Use unavailable proposed times to exclude it,
or required proposed times to make it mandatory. Explicitly required times stay
mandatory even when the default cannot be used. Manual schedules and additions
to retained data do not acquire zero automatically.

A proposed zero is simulated using the chosen replication and future
variability, then contributes to recovery like the other study measurements.
To use an already measured baseline, import it as a retained observation instead.
A normalized response of one or a model's value at zero does not supply a
retained observation. The milestone baseline used for percentage decreases is
a separate analysis setting; changing it does not add a measurement.

## IVIVC-derived in vivo references

The IVIVC first predicts in vivo trajectories from the target in vitro data.
Combined fits the selected **In vivo reference model** to those trajectories
over their full supported time range. The fitted curves then supply the assumed
in vivo behavior on the requested reference grid. This reference model is
separate from the IVIVC calibration models and the generation/recovery model.
Fitting can smooth or change the reference inside the original prediction range
as well as outside it. Compare the original prediction and fitted reference in
**References and source data**.

The reference plot also shows **Predicted in vivo points** at
the original predicted coordinates, before interpolation. These points describe
the central prediction from the target in vitro data; they are not retained
in vivo measurements. Hover to inspect their values, or use the legend to hide
or restore them. They also appear in the static plot when interaction is
unavailable. Extending the fitted reference does not add prediction points.

**Allow fitted reference extrapolation** starts unchecked. Leave it unchecked
to keep the requested range within the original IVIVC prediction times. Enable
it to evaluate the fitted in vivo model over a longer requested range, including
earlier times where the model is finite. This extends the fitted reference;
the IVIVC inverse mapping and original predictions keep their supported domain.
A valid prediction range is still needed to fit the model. The app does not
move the baseline, sampling times, or reference boundaries to make them fit.

The fit reuses the original trajectories and their relative weights. It adds
no covariance samples or measurement noise. Unsuccessful fits or nonfinite
evaluations receive zero weight, with their counts and excluded source weight
reported; surviving weights are renormalized. A failed central fit or no usable
positive-weight trajectories stops the request. Optional updating with retained
observations happens afterward and changes only the fitted curves' weights.
The results record the fit domain, model, extrapolation permission and use, and
trajectory availability. Values between reference-grid points use the existing
interpolation.

## Sampling opportunities and timing requirements

Each environment has its own opportunity grid, required times, exclusions, and
optional timing windows or latest-before requirements. Generated schedules use
these constraints. Manual schedules use them only when the corresponding
constraint option is selected; timing inspection does not move entered times.
An unmet manual timing requirement does not prevent its assessments.

Milestone timing uses each reference trajectory's own response at the chosen
baseline. That baseline does not add a measurement automatically. Unresolved
milestones remain unavailable. With retained observations, timing requirements
currently require future-only additions; gap filling is available without timing
requirements. Generation is a curve-recovery heuristic, not a guarantee of
global optimality or improved IVIVC performance. See
[generation and timing details](design_frontend.md#generated-schedules-and-environment-specific-timing).

Input panels use the same visual cues as the other two tasks: pale blue for
in vitro inputs, pale green for in vivo inputs, and a neutral frame for paired
or shared data. Headings and labels retain each input's meaning. Source,
measurement-variability, preprocessing, and sampling subboxes use consistent
framing to make their boundaries easier to follow. An in vitro dataset used to
construct an in vivo reference keeps its in vitro input color. These cues apply
to input roles; result-plot colors continue to identify the selected designs.

Each file panel has a full-width **File settings** header, with the filename,
worksheet, and column/preview status beneath it. Its larger arrow collapses or
expands the whole panel; the inner mapping controls remain subordinate.
Collapsing preserves the selected file and active settings. The floating bar
shows Inputs and Comparisons without a repeated Combined study design label.

## Read the results

The input record includes a **Models used by role** table with readable names,
internal keys, and model-family equations. Source models, schedule-generation
and independent recovery models, and assessed IVIVC models have separate roles
for each environment. If an IVIVC generates the assumed in vivo reference, its
models are identified separately from the IVIVC assessed using simulated studies.
The equations show symbolic model families; fitted parameter estimates remain
in the corresponding detailed results. Equations remain available in TeX
notation when formatted rendering is unavailable.

Additional active settings record each environment's source and study mode,
fixed response transformation, reference updating, future SD/CV/profile and CV
floor, sampling controls, timing definitions, and requested IVIVC coordinates.
Independent target precision is recorded on both the supplied and analyzed
response scales. Imported constant uncertainty and replicate-count values are
retained in the file-mapping descriptions. Inactive choices are omitted;
missing historical counts or precision are not inferred. Active variability
assumptions remain available even if no generated candidate can be assessed.

Results begin with **Calculation used for these results**. Six labeled items
describe the purpose, expected behavior, retained measurements, compared designs,
analysis within each simulated study, and results calculated. Model names appear
beside their roles: reference-building IVIVCs and fitted references are separate
from schedule-generation, recovery, and assessed IVIVC models. The overview
identifies named and systematic allocations, requested generated time counts and
replicate choices, and requested versus assessed designs. Retained rows are not
treated as independent replicate totals. No new measurements are claimed for a
retained-only comparison, and a failed generation request does not become a
completed assessment. Selected endpoints and outcome-availability guidance stay
visible. Brief interpretation remains alongside the overview.

This overview uses the completed calculation's retained records. Editing the
inputs or changing which designs are inspected does not rewrite it.

The collapsed **Calculation map** beneath the overview shows the completed
data paths. Expand it, then open individual stages to inspect their inputs,
models, and options. Proposed measurements pass through reference preparation,
candidate allocations, and future-measurement simulation. Retained observations
follow a separate path and stay fixed. Recovery and IVIVC assessment branches
share each study's observations; assumed truth is used for outcome evaluation.
Reference-building IVIVCs and their target data remain separate from the
assessed IVIVC and independent assessment targets.

Stage labels distinguish prepared references, requested allocations, stages
that ran, and stages that did not run. They do not certify successful fits or
complete outcome availability; those counts remain beside the results. A
retained-only comparison omits new-measurement simulation. If proposed schedule
generation fails but a retained baseline can be assessed, the map shows those
execution states separately. The map uses captured records and performs no
additional fitting or simulation.

Above the Combined inputs, **Current calculation setup** describes the active
choices using the same six-part structure, with **Results to calculate** for
the prospective outputs. It updates locally as assessments, source/model roles,
retained-data modes, variability, allocations, timing controls, and endpoints
change. Selected files are identified by role; missing files or column mappings
are called out without reading row counts from earlier previews. Counts and
workload messages reuse the existing request helpers. Generated times, fitting
success, data interpretation, and outcome availability still require preview or
calculation. The overview does not certify that a calculation is ready or feasible.
It can be collapsed while editing and retains that choice when its text updates.

Missing information appears beside the relevant setup entry, with a text label
such as **Missing file**, **Missing input**, **Check mapping**, or **Check value**
and an amber highlight on the attention message. Surrounding descriptions keep
their normal appearance. Missing files and models stay visible as unselected
entries. Intentional choices such as omitting a generating reference or making
no additions do not become missing-input warnings. A compact count and the
expandable **Items to review** checklist summarize the same issues.

Use the links beside entries to choose files, review mappings, change models,
or edit other settings, including settings that are already complete. Links
open the containing disclosures and focus the relevant control. Mapping links
use the current column controls, falling back to the file input when mappings
have been replaced. Following a link preserves entered values and does not
start a calculation or change the recorded inputs of completed results.

**Current calculation map**, just below the live overview, shows these draft
choices as expandable stages. Its paths update with active environments,
reference sources, retained-data modes, selected assessments, allocations,
variability, and endpoints. Expand **Candidate allocations** to inspect entered
times and requested generated counts for named designs. Applying a guided
starting point updates the map through the ordinary controls. Missing files,
mapping work, and count issues appear beside their settings inside the relevant
step. An amber border, tinted step heading, and **Needs input or review** label
make affected boxes visible while collapsed. A collapsed parent shows
**Contains … items to review** when an enclosed reference step needs attention.
Shared issues count once in each box and once in the map's overall count.

Open a marked step to inspect the highlighted message and follow its link to
the relevant input. Editing links are also available for complete settings.
They open containing disclosures and focus the current control; following a
link preserves input values and does not start a calculation. **Input and
workload notes** retains a linked checklist of the same issues. Selected files
are identified by role without interpreting their contents or borrowing earlier
preview data. Attention stays with the input or setting that needs review;
unrelated downstream results are not marked.

The live map labels stages **Planned**. It describes the intended calculation;
preview or calculation must establish schedule feasibility, fitting success,
and outcome availability. Retained-only setups omit new-measurement simulation,
and no-reference setups identify truth-dependent outcomes as unavailable.
Intentional unavailable outcomes are informational. Open stages and the map's
expanded/collapsed state are preserved as inputs change. The map performs no
calculation and leaves completed maps tied to their original inputs.

**Complete settings used** is immediately below and starts collapsed. Expand it
to inspect all settings, model roles/equations, and candidate-count combinations.
The input record is shared by the full comparison and is not filtered by design
selection. **Summary** and **Settings used** in the navigation return to these
sections; navigating to the settings opens the disclosure automatically.

**References and source data** follows the opening summary and settings. Its
plots start expanded so you can check the supplied data, source/calibration fits,
target in vitro points, and final generating references before comparing designs.
The section is independent of the design inspection selection. Brief records
beside the plots identify the available file/worksheet, observation count, and
observed time range. RMSE is shown only for an actual source or calibration fit,
on its analyzed scale; a predicted or reweighted reference does not acquire a
new fit-error statistic. A fixed environment with no reference still shows its
retained observations and explains which truth-based outcomes are unavailable.
Retained observations use larger open diamonds above source points, so identical
source and retained values remain distinguishable in interactive plots and their
static fallbacks. Their coordinates are unchanged.
Import mappings, detailed parameters, response transformations, reference-update
diagnostics, and empirical ratio weights stay collapsed nearby. **References**
in the navigation returns to this section.

An initially open **Visual comparison** panel follows. Its **View** selector
shows one of **Joint allocation matrix**, **N × n matrix**, or **Effort plot**
at a time. The compact candidate table stays visible below the panel, followed
by selected schedule and recovery/IVIVC plots. Collapsing Visual comparison
leaves the candidate table and inspection controls available.
The collapsed **Exact times and explanations** and **Sampling counts and timing
checks** panels sit with the selected sampling timelines. Each recovery and
IVIVC plot has its own closed values-and-diagnostics panel, including distributions,
availability counts, and recorded failures. The IVIVC section also has a closed
fit-availability panel. These details follow the Inspect selection and appear
once, beside the results they explain.

**Supporting information and calculation details** contains **All outcomes** for
every requested design and **Calculation assumptions and interpretation**. Both
start collapsed and remain independent of the Inspect selection. Settings and
source records are not repeated there. Ordinary planning and Calibration sampling use the same concise
summary and expandable-settings pattern at the top of their results.

Open a panel beside its plot or use section navigation to reach the relevant
details. Enclosing panels open
automatically, and revealed charts resize without another calculation.
**Calculation notes** starts collapsed and shows the number of notes in its
heading; it is omitted when there are no notes. Schedule/timing exceptions and
incomplete assessment counts remain visible in the main results. Full denominators
remain in the numerical tables. If interactive plotting fails, the local panels
still provide the selected values and diagnostics; schedule timelines retain
numerical fallback tables.

Compare measurement effort with each selected outcome and its availability.
There is no overall score or automatic preferred candidate. Additional times,
repeated retained times, new measurements, and historical observations have
separate counts; unknown historical replicate totals are not inferred.

In **Compare designs**, choose an **Assessment**, then a **Metric** for the compact
table, systematic matrix, and performance plot. The metric menu contains only
the selected assessment's metrics; recovery endpoints stay with their environment's
curve recovery. Metric choices are remembered by assessment, and compatible
metrics carry between environments on the first switch. Recovery options
include median integrated RMSE, median normalized RMSE, median maximum absolute error,
and median curve-interval width across available simulated studies. Selected IVIVC relationship and independent
target outputs offer RMSE and median interval width. For each output separately,
usable interval widths are averaged within each simulated study, then the median
of those study means is reported. Each available study contributes once, even
when different numbers of evaluation points are usable. Studies with no usable
widths remain unavailable; genuine zero widths remain valid. Study counts retain
all requested simulations in their denominator. Evaluation-point counts and the
number of studies with all widths remain in hovers and expanded details. Partial
evaluation-point availability marks a result as partial even if every study has
at least one usable width. The IVIVC values and diagnostics include the 90th and
95th percentiles of study means and retain the earlier pooled mean over all
usable point widths, under its original `mean_interval_width` summary key.
Pointwise mean widths, RMSE, coverage, fits, and interval construction are
unchanged. Older summaries without the new statistics show the median as
unavailable until recalculated; the pooled mean is never relabeled as a median.
The table uses a compact
**Selected outcome** heading. The controls identify the selected output, with
its response scale or units immediately below. Matrix and performance-plot
titles use short labels, such as **In vivo · Median interval width**. Full outcome
names and units remain in hover text and accessible descriptions. Each value
retains its own availability count and denominator.

Count controls sit inside Visual comparison, beside the view they affect.
Single-environment outputs, including curve recovery, start with an N × n
matrix when a grid exists; outputs that depend on both environments start
with the joint allocation matrix when available. Named-only results start
with the effort plot. Only applicable views are offered. View, metric,
count-environment, and plot preferences are remembered by assessment.

Curve recovery automatically uses its own environment and includes every
companion allocation. Equivalent variants within a systematic sweep or named
specification share one displayed result when their actual sampling times,
measurement model, sampling effort, and all comparison metrics for the
assessment agree. This does not combine different numerical values. Older
records without actual schedule metadata, unavailable joint candidates, and
differing schedules or outcomes stay separate. Group links in the N × n
matrix reveal the matching joint designs in the candidate table; grouped
plot hovers identify their D IDs.

Outputs that depend on both environments offer **Explore counts in** for
the N × n matrix and effort plot when both environments have proposed
measurements. A fixed companion selector appears beside these views when
it defines a count slice. It is hidden for a full joint matrix, for
single-environment outputs, and for an effort plot showing all or selected
designs. A single applicable environment is identified in text.

**IVIVC: in vivo time at response levels** identifies the observed-response
inverse relationship assessment. It uses the fitted in vivo curve to estimate
times and intervals at the specified response levels. The in vitro calibration
fit does not enter that inverse calculation, although in vitro sampling can
affect IVIVC fit availability. Its plot and slice views therefore use in vivo sampling.
Independent targets assessed by the same inverse method likewise use their
supplied responses, supported target response uncertainty, and the in vivo fit.
The method explanation appears beside the controls.

Each recovery metric is calculated separately for each study before taking
the median. For curve-interval width, each study's width is first averaged over
the evaluation times. The local **recovery values and diagnostics** also retain
the mean, 90th and 95th percentiles, and available/total study counts. These
details help identify very large or failed fits that a modest median can hide.
The statistic change applies to every recovery model, including Logistic;
model fitting, interval calculations, and availability rules are unchanged.

The candidate table has independent **Candidates in table** and **Sort
candidate table** controls directly above it. It starts with **All candidates**.
**Show selected** displays the designs checked for inspection. Choosing an
equivalent-schedule group in the N × n matrix adds a **Matching designs**
filter. Changing the visual view, count slice, or plot scope preserves the
table's filter, sort, and selections. Choose All candidates to clear a linked
filter. The table status reports visible/total designs and selections outside
the table view. An empty selected view explains how to return to all candidates.

**Designs and selected outcome** shows a stable input-order ID (D01, D02, …), a
compact (N, n) pair for each environment, and the selected outcome. Systematic
rows read **D01 · Systematic**; named designs show their specification name.
Below each environment's pair, **12 new**, for example, means 12 actual new
measurements. This includes measurements at revisited retained times and can
exceed N × n. A retained-only environment shows **0 new**. Unknown actual
counts show **— new**, even when a requested allocation is available.
Expand **Details** for the full expanded name,
total distinct times, new measurements, repeated existing times, and recorded
generation/timing notices; a notice count stays visible while details are closed.
Retained-only environments say **Retained only**, without inventing a future
replicate count. Unavailable actual effort can show a clearly marked **Requested**
pair; unknown counts remain a dash.

**Sort candidate table** starts with **Input order**. Choose selected outcome from
low to high or high to low, either environment's actual new measurements in either
direction, or N then n / n then N in ascending order. Outcome sorts use the
underlying value rather than rounded text. Unavailable
and beyond-horizon outcomes sort last in both directions; ties keep input order.
New-measurement sorts use recorded actual counts and keep unknown counts last in
both directions. They do not substitute N × n. N/n sorts use actual effort where
available, otherwise requested counts. Sorting
does not change the plot, candidate IDs, open details, or Inspect selections.
Changing the selected metric reapplies an outcome sort to that metric.

The table scrolls within a bounded area and can be reached by keyboard.
Complete outcomes show the value without repeating their counts.
Partial outcomes show the available count and denominator; unavailable outcomes
show a dash and their availability status. The availability column is hidden
when all visible designs are complete. Exact counts remain in each value's hover and
accessible description and in **All outcomes** in Supporting information. The simulated-study count
is stated once when available; IVIVC counts can instead refer to point
calculations or estimate/truth pairs.

For independent sweeps in both environments, the **Joint allocation matrix**
view shows all joint allocations. Rows are requested in vitro
(N, n) pairs; columns are requested in vivo pairs, both sorted by N then n. Each
cell shows its design ID and the selected metric. An asterisk after a design ID
marks incomplete availability, with a definition below the table. The N × n
matrix uses the same marker on design/group links. Exact counts remain in hover text and accessible descriptions,
including on the design link. The candidate table and All outcomes retain the
full denominators. Shading
runs from lighter to darker as the numeric value increases, using the full
matrix's available values. Constant values use uniform shading. Unavailable,
beyond-horizon, and not-simulated outcomes keep their text status without
numeric shading. Unrequested combinations say **Not requested**; duplicate
candidates in a cell retain separate values. Counts and outcomes are never
averaged across allocations. The grid scrolls with its headers visible.

The joint matrix stays on the full independent sweep when the environment,
fixed companion counts, or candidate-table filter changes. Choose a
cell's design ID to reveal that design in the candidate table with Details
expanded. If needed, the table filter changes to All candidates; the
current sort and Inspect selections stay intact. Use Inspect to add the design
to the detailed plots. Named designs stay in the plot and candidate table.

The **N × n matrix** view places new distinct times in rows and replicates
per time in columns. Single-environment outputs include all companion
allocations, grouping only equivalent schedule variants and comparison
results. Joint outputs use the selected companion allocation. Matched sweeps
keep their requested counts. An explicitly selected environment is never
replaced with the other's count grid. When there is no applicable grid,
the effort plot and complete candidate table remain available.

For the observed-response inverse IVIVC method, values can repeat across
in vitro rows at the same in vivo allocation: the in vitro fit does not enter
the inverse estimates. Its fit availability can still affect which outcomes
are available.

The **Effort plot** view shows the selected outcome against new distinct
times, replicates per proposed time, or new measurements. Its horizontal-axis
and **Designs in plot** controls sit with the plot. For a single-environment
output, choose **All schedules** or **Show selected**; equivalent variants
share a marker or series value. Joint outputs also offer **Current slice and
named designs** and **All candidates**. The latter gives a scatter view of the
full comparison; selected designs likewise use markers across count slices.

Systematic lines compare schedules at fixed replicate counts, or fixed
time counts when replicates form the horizontal axis. Gaps retain unavailable
outcomes. Generated times can change with replicate count, so these comparisons
do not isolate replication at unchanged sampling times. Named specifications
retain separate markers and remain outside systematic matrix cells.
Switching visual views or collapsing and reopening the panel preserves an
unchanged effort plot's zoom and legend state. A changed plot is rendered
when it becomes visible.

The horizontal axis focuses on the counts in the displayed comparison rather
than starting at zero. A retained-only design still appears at its actual zero
count. Count ticks are integers, and a comparison with one count retains space
around its markers. Short vertical labels keep the plot readable; the selected
outcome, response scale, units, and availability remain in the selector, hover
text, and numerical tables. The Inspect column stays on one line; the table
keeps horizontal scrolling when the available width is small.

**All outcomes** retains the full comparison with each environment's effort,
all selected outcomes and counts, and generation reasons. It starts collapsed
inside Supporting information and always retains every requested design. Changing result
selectors only changes the display. Counts from the two
environments are not added into a common cost; candidates without a usable
metric remain in the applicable table view even if they have no plot marker. A retained-only
baseline can appear at zero new measurements or additional times; it has no
future replicate count.

Use the **Inspect** checkboxes in **Designs and selected outcome** to compare up to
five designs in the detailed sections below. Changes take effect immediately.
Filtering and sorting preserve selections and their colors, including selections
outside the current table view. Use the table’s Show selected option to review or remove those selections.
The first requested candidate is
selected initially; this is an input-order default, not a performance ranking.
Colors stay consistent across the selected schedules, recovery curves, and
IVIVC details. Deselect a design to make room for another, or use **Clear
selection** to start again. Both selection counts and the table and effort plot's
Show selected views follow the same current selection. Clearing it leaves those
selected-only views empty until another design is chosen.

In **Independent curve recovery**, lines show pointwise medians and shading
shows the 2.5th–97.5th percentiles across the same complete available recovered
curves. Click a design's legend entry to hide or restore its median and shading
together. The generating reference has its own entry. With one complete curve,
only the median is shown; with none, neither a recovered line nor shading is
shown. This pointwise across-study range is separate from the fitted mean-curve
interval-width statistic and is not a simultaneous band.
The legend inside each figure identifies the available curves, controls their
lines and shading, and is included in plot downloads. Its space follows the
rendered legend rows as the window width changes, while the curve drawing area
keeps its height. Below the figure, only designs with availability notices have
an additional colored name and explanation, including designs with no usable
curve. These names wrap on narrow screens.

Use a plot's camera button to download a PNG of the current figure, including
its visible traces, axis ranges, and legend. Downloads use three times the
rendered width and height for more pixels in documents and slides. PNG remains
a raster image; PDF export is deferred to report-generation work.

In **IVIVC assessment**, candidate medians and pointwise central 95% ranges use
the available estimates at each evaluation coordinate. Counts can differ across
coordinates. A range needs two estimates; a single estimate has a median only.
Scalar or isolated values use markers and range bars. A design's legend entry
controls its median and range together. The numerical details retain those
medians, ranges, and usable-estimate counts even if plotting is unavailable.
These across-study ranges describe study-to-study variation, separately from
the uncertainty interval within an individual fitted IVIVC.

The relationship plot's dashed **Central generating relation** comes from the
central generating reference trajectories on the analyzed response scales. It
is a generating assumption, separate from the median of simulated truths or
recovered estimates, and remains visible when the selection is cleared. Ratio
and time-mapping relations need both generating references; inverse-response
mapping needs the in vivo reference. Unsupported coordinates, zero ratio
denominators, and ambiguous inverse times remain gaps. A central time-constant
ratio is unavailable because finite trajectories do not determine its
zero-to-infinity integrals. The plot explains unavailable central relations and
provides their available numerical values without requiring interactive plotting.

Inspection shows the selected candidates' actual schedules, timing information,
recovery summaries and distributions, and applicable IVIVC outputs and
diagnostics in the following **Selected sampling schedules**, **Independent curve
recovery**, and **IVIVC assessment** sections. Failed candidates remain
selectable. If no selected recovery curve is available, any remaining dashed
generating reference is identified as an
assumption. The screening table, matrix, performance plot, full outcome table, and source
information remain available independently of this selection. Inspection uses
the completed results and does not run another calculation.

**Selected sampling schedules** now includes a stacked timeline for each active
environment. The same selected designs and colors appear in both timelines,
each on its own time axis. Coordinates come from the entered or generated
schedule and retained observations; an IVIVC does not rescale these axes.
Open circles identify retained observations and filled markers identify new
measurements. When new measurements repeat a retained time, the two markers
are separated vertically without changing their time coordinates. Hover shows
the proposed replication and the historical row and independent-unit counts
where supplied. An unreported historical replicate count remains unknown.

Shaded windows and deadline lines extend only across the design row to which
they apply. Milestone baselines are guides, including when not sampled. Hover
shows the requirement label, resolved bounds, and available timing checks.
Window lower bounds are excluded and upper bounds are included. A deadline
line does not certify that a sampled time is a latest-before selection; that
role requires the retained generation record. Unconstrained manual designs do
not inherit another design's requirements. Known bounds may be shown for an
unavailable schedule, while unresolved bounds remain undrawn. If interactive
plotting is unavailable, the timeline table includes requirement bounds and
their status.

Open **Exact times and explanations** beneath the timelines for the selected
designs' sampled times in each environment. It starts collapsed and uses the
same selection and colors. Retained observations and newly proposed measurements
have separate rows, even when their times coincide. The table preserves the
sampled coordinates and reported counts without rounding them to the short
summary labels. Reference-source observations do not appear as retained study
measurements unless they were supplied in that role.

The explanations identify manually specified times, mandatory new times,
retained latest-before selections, sampled baselines, and actual window or
deadline contributions where available. A time's contribution to a window
does not establish that the individual time was mandatory. Deadline eligibility
does not certify latestness. Other generated times are identified as part of
the schedule chosen by the local curve-recovery information heuristic; the
tool does not retain a separate marginal benefit or optimality proof for each
point. Unavailable schedules do not acquire times from requested counts. These
tables remain usable without interactive plotting; without browser scripting,
all requested designs' retained details remain available.

A selected design keeps its timeline row when its proposed schedule is
unavailable. Known retained observations and any available schedule in the
other environment remain visible, with the unavailable schedule and simulation
status explained. A complete candidate still requires all its requested
schedules before simulation. If interactive plotting is unavailable, numerical
tables retain the sampling times and counts for the selected designs.

| Result | Interpretation |
| --- | --- |
| Recovery error | Difference between each recovered curve and that simulated study's generating trajectory, over the selected evaluation domain. |
| Recovery interval width | Approximate uncertainty in the fitted mean curve from parameter covariance; averaged over evaluation times within each study, then summarized by its median across available studies. Excludes future-observation scatter. |
| IVIVC relationship or target interval width | Precision of that selected output under the supported propagation method. |
| Variation across simulated studies | Variation arising from the reference draws and simulated measurements under the supplied assumptions. |
| Error or coverage without assumed truth | Unavailable; a narrow interval alone cannot establish accuracy. |

**Recovery endpoints** adds one shared T50/T90/custom-Tx selection for the
environments selected for independent curve recovery. Tx is the first x%
decrease from each individual curve's own positive response at that
environment's milestone baseline. Use percentages strictly between 0 and 100;
up to 20 distinct endpoints can be selected. Clearing all choices omits endpoint
reporting. These choices do not change schedules, fits, reference draws, or
simulated measurements.

The collapsed endpoint heading shows T50/T90 and any entered custom Tx choices,
or **None selected**. Each environment's advanced-time heading summarizes its
required times, unavailable times, and milestone baseline. Inactive time lists
are marked **not applied**. These summaries reflect the current inputs and keep
the milestone baseline separate from the time-zero measurement default.

The comparison outcome selector includes median recovered endpoint times and
median absolute timing errors, separately for each environment and its time
units. Open **In vitro endpoint recovery** or **In vivo endpoint recovery**
beneath the corresponding plot for the weighted reference summary, selected
designs' recovered medians and across-study central 95% ranges, 90th-percentile
absolute errors, signed errors, and crossing/availability counts. These tables
remain usable without interactive plotting and follow the shared design
selection. Complete settings record the selected endpoints, baseline, and
assessment horizon.

Each simulated study's recovered endpoint is compared with that same study's
generating trajectory. Timing errors use only pairs of finite crossing times;
two unreached endpoints do not imply zero error. With no generating reference,
recovered endpoint times can be available while timing errors remain
unavailable. Valid rising curves that never attain a percentage decrease stay
beyond the horizon. Noncrossings retain their probability mass in time
quantiles; failed fits and invalid curves are excluded and counted separately.
A range needs at least two valid outcomes. Reference summaries retain the
original trajectory weights; simulated-study summaries use equal study weights.
Crossings use linear interpolation on the retained assessment grid with exact
baseline and horizon evaluations where needed. Endpoints are never capped to
the horizon or extrapolated beyond the assessment domain. The milestone baseline
must lie within the supported reference range, or within the retained observation
range when no reference is available; an out-of-range baseline leaves endpoint
times unavailable and is explained beside the endpoint tables.

Metric summaries use available calculations. Review any incomplete availability
and the full counts in **All outcomes**: a smaller error based on a few successful calculations may not be
preferable to a slightly larger error with reliable availability. Recovery
availability uses requested studies as its denominator. IVIVC summaries also
identify coordinate-level counts. Coverage over all known truth counts an
unavailable interval as not covering; conditional coverage uses available
interval/truth pairs. These are pointwise coverage summaries.

If generation fails in either required environment, the complete candidate is
not simulated and its diagnostics remain visible. An assessment failure within
a simulated study does not discard a usable outcome in another environment or
assessment. Missing values do not mean zero error. A search limit does not prove
that a feasible schedule is impossible.

The plots and tables describe performance conditional on the selected data,
models, reference sources, variability, and constraints. They do not establish
the credibility or transferability of an individual IVIVC. The app currently
keeps the working comparison in the browser page; refreshing clears it, and
design-report generation remains unavailable. For full output definitions and
source provenance, see [reading Combined results](design_frontend.md#reading-combined-results).
