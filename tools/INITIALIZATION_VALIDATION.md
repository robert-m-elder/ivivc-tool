# Compare IVIVC initialization locally

This optional tool tests a smaller initialization search against the current
search on exactly the same IVIVC input pairs. It uses the existing assessor,
optimizer, final fitter, covariance calculation, and prediction machinery.
Normal application defaults and launchers remain unchanged.

## 1. Capture a small calculation

From the app's top-level folder, using its usual Python environment:

```bash
python tools/validate_initialization.py --serve
```

Open <http://127.0.0.1:5003/>. Set up a small calculation with IVIVC assessment
selected, using your actual files and usual models and settings. Start with a
few candidates and 2–5 simulated studies per candidate. Curve recovery can remain
selected. To compare the previous 25-random-start policy against model-derived
starts only, open **Advanced calculation settings → IVIVC initialization**,
enable **Include random starting points**, and leave its count at 25. Click
Calculate and wait for the calculation to finish. Combined 69 defaults that
option off, so an ordinary capture otherwise records a zero-random-start
baseline. This launcher preserves whichever policy you choose.

The terminal prints the saved capture path and a ready-to-copy replay command.
The capture contains at most 12 input pairs, sampled evenly across the assessed
candidates and studies. It includes replayable inputs from failed fits; it does
not select only successful results. Input-generation failures without both time
courses cannot be replayed and are counted separately. Capturing saves existing
results; it does not run a second analysis.

Use Control-C to stop this launcher before replaying. You can change its port or
capture size, for example:

```bash
python tools/validate_initialization.py --serve --port 5004 --max-cases 6 --label logistic-small
```

## 2. Replay the saved pairs

Copy the printed replay command, or substitute your actual capture filename:

```bash
python tools/validate_initialization.py "profiling-output/initialization/capture-ID.json" --random-starts 3
```

Use `--random-starts 0` to compare against model-derived starts only. Existing
captures with a 25-start baseline can be reused. The smaller policy never adds
random starts beyond its captured baseline count; a capture with zero random
starts compares zero against zero, regardless of a larger CLI request.

For each captured pair, the script runs two assessments:

- **Baseline:** the captured initialization search, with its original random
  start count, bounds, model-derived starts, and seed.
- **Smaller search:** the first three vectors from that same full random set,
  plus every valid model-derived start. Start order, weights, and all subsequent
  fitting and prediction settings are preserved.

Generating the full random set before taking its prefix matters: drawing a
smaller array can otherwise change the vectors, even with the same seed.
`--random-starts` counts only random starts. For a model with six model-derived
starts and a baseline of 25 random starts, the default comparison is 31 versus
9 optimization starts. The report records the actual counts. Zero random starts
is allowed for a model-starts-only experiment; models without model-derived
starts will report a failed candidate fit.

Both policies receive independent copies of the same inputs and propagation RNG
state. Component-fit reuse is disabled for replay so cached fits cannot conceal
work or alter the timing comparison. Baseline/candidate execution order
alternates across cases and repeats. Otherwise unseeded fitting, shuffled CV,
or propagation options are fixed with the validation seed and listed in the
report; existing seeds and RNG states are retained.

Approach 1, Approach 2, mixed Approach 2 model pairs, and independent target
outputs use their existing backend paths. This tool changes only initialization,
not the numbers of studies or propagation draws. It does not assess whether
those two defaults can be reduced.

## Read and share the results

Outputs go into the ignored `profiling-output/initialization/` directory by
default:

- `validation-ID.summary.txt`: concise timing, availability, coverage counts,
  and review flags.
- `validation-ID.summary.json`: detailed per-case objectives, coefficient and
  covariance differences, output differences, runtime versions, settings,
  tolerances, and timing.
- `validation-ID.cases.csv`: one row per paired replay, with timings, start
  counts, fit availability, and flags.

Share the `.summary.txt` and `.summary.json` files for review. The JSON report
includes the CSV information. Reports use case IDs and omit observation arrays,
input paths, and course labels. A user-supplied label is included verbatim.

**The capture JSON contains actual observations, uncertainty, any target data,
course labels, settings, and available generating truth.** It uses a data-only
numeric format, without pickle. Keep the capture locally unless you intend to
share those data. Reports and captures are separate files.

Checks include weighted or unweighted residual sum of squares as appropriate,
fitted coefficients and covariance, point and interval availability, estimates,
and interval bounds. Where the calculation supplied generating truth, the
report also compares interval coverage counts. Missing truth is excluded from
the known-truth denominator. Unavailable baseline results are flagged and
cannot establish equivalence.

The default objective tolerances are relative `1e-6` and absolute `1e-10`;
coefficient, covariance, and output comparisons use relative `1e-4` and absolute
`1e-8`. These are difference-screening thresholds, not scientific acceptance
criteria. A changed coefficient can reflect nonunique parameterizations; assess
objectives, covariance, and outputs together. A small capture cannot establish
coverage accuracy or reliability across datasets, and the baseline is not a
known global optimum.

Replay timing covers only these IVIVC assessments, not source fitting, schedule
generation, curve recovery, page rendering, or the speed of a complete
calculation with fit reuse. Run without cProfile or other competing analyses.
For a more balanced timing check, repeat each pair twice:

```bash
python tools/validate_initialization.py "profiling-output/initialization/capture-ID.json" --random-starts 3 --max-cases 6 --repeats 2
```

That example performs 24 assessments: six cases, two policies, two repeats.
Use a small sample first. Control-C during replay saves completed pairs and
marks the report interrupted; an unfinished pair is excluded.

Use `--output PATH` to choose another local destination, `--seed` to control
otherwise unseeded options, or `--help` for tolerance and other options.

This tool requires Combined 67 and the app's existing dependencies. The optional
Combined profiler is not required. Remove the two initialization scripts, this
guide, and their dedicated test to remove the tool; no numerical backend or
application source changes need to be reverted.
