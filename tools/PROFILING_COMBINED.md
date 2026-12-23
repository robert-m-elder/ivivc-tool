# Profile a Combined design calculation locally

This optional launcher runs the existing design app. Set up a calculation in
the browser with your own files and settings; no configuration file, synthetic
dataset or separate numerical implementation is required. Nothing calculates
until you click Calculate. It requires the app's existing Python environment
and adds no dependencies. Normal app launchers are unaffected.

From the project's top-level folder, using the same Python environment that
runs the app:

```bash
python tools/profile_combined.py
```

Open <http://127.0.0.1:5002/> and use the design UI normally. This is a separate
server, so a form already open on port 5001 will continue to use the normal app.
Load files and enter settings in the profiling server's page. Use `--port 5003`
if needed. Stop the server with Control-C.

Start with **one or a few candidates and 2–5 Monte Carlo studies per candidate**.
For the current investigation, select Approach 1, your Logistic models, curve
recovery and relationship assessment, leaving independent target prediction off.
Keep the uncertainty-draw count at your current value initially. The launcher
preserves all calculation defaults, limits and numerical choices; choose the
small workload explicitly in the UI. This tool measures where time is spent;
it does not decide whether fewer studies or draws are sufficiently accurate.

## Files and interpretation

Each POST to `/calculate` creates a unique timestamped group of files under
`profiling-output/combined/`, which is already excluded by `.gitignore`:

| File | Contents |
| --- | --- |
| `.txt` | Readable stage timings, call counts and completion status |
| `.csv` | The same coarse timers, including their calling paths and model keys |
| `.json` | Runtime/package versions, work counts, selected model/method settings and request status |
| `.prof` | Detailed function statistics, only with `--cprofile` |

The console prints the saved file prefix and the slowest coarse timers. Use an
optional label to distinguish runs:

```bash
python tools/profile_combined.py --label approach1-logistic-small
```

The timers cover file interpretation, source/reference and schedule preparation,
simulation, each environment's recovery, IVIVC fitting, grid-search initialization,
parameter intervals, numerical summaries, result presentation and template
rendering. Recovery labels distinguish in vitro from in vivo. Timer exception
counts include handled failures as well as exceptions that abort a calculation.
No uploaded observations, fitted parameter values, file names, candidate names or
complete form snapshots are written to timing reports. The optional label and
selected model identifiers are recorded; detailed function profiles also contain
source-code paths. Keep any additional scenario notes separately.

**Do not add inclusive times together.** Parent timers include their children.
Exclusive time subtracts other wrapped calls only; it is not a full line-level
CPU breakdown. `server_seconds` measures time executing or waiting inside the
WSGI application and response iterator, including the streamed calculation wait.
It excludes time between yielded chunks and report-file writes. `elapsed_seconds`
also includes gaps while the server consumes the response. Neither measures
JavaScript or browser rendering. Worker timings and streamed waits overlap.

`response_completed` says whether the response iterator was fully consumed.
An HTTP 200 alone does not establish calculation success: streamed errors can
also use 200. Check `calculation_status`, exception counts and the app's displayed
result/error together. If all schedules are unavailable, preparation can finish
with zero assessed candidates; the requested and skipped counts remain explicit.
Input errors can produce a report without reaching numerical calculation.

## Detailed profiling

After the coarse report identifies a slow case, restart with:

```bash
python tools/profile_combined.py --cprofile --label approach1-logistic-detail
```

The `.txt` now includes the top functions by cumulative and self time, plus
callers of fitting, parameter-draw evaluation, integration and inverse searches.
The `.prof` can be inspected with Python's own tools:

```bash
python -m pstats profiling-output/combined/REPLACE-WITH-RUN-ID.prof
```

At the `pstats` prompt, enter `sort cumulative`, `stats 30`, then `quit`.

Live progress remains streamed. The launcher explicitly hands detailed profiling
to the Combined65 calculation worker and back to the request thread before
presentation, then merges their statistics. It never copies Flask's request
context into the worker. Request waits during numerical work appear in coarse
server time but are omitted from detailed request-thread profiling. No extra
study fits or propagation draws are requested by the profiler.

Detailed profiling adds overhead. Use coarse-timer runs for approximate wall
times and detailed runs to identify expensive functions. Do not compare their
elapsed times as an optimization speedup. Child process internals are not
captured; the current Combined calculation configures fitting searches to use
one core. The launcher serves one HTTP request at a time to avoid competing
calculations, while retaining the numerical worker needed for live progress.

Reports are saved after the response closes and its worker stops. On disconnect,
the existing cooperative cancellation still applies; an in-flight fit can finish
before the report appears. Failures to save diagnostic files are printed to the
console and do not replace the calculation response.

## First comparison

1. Run a small version of the slow case with coarse timers and retain its report.
2. Repeat the same case to distinguish startup effects from repeated work.
3. Run it once with `--cprofile` to inspect optimizer and model-evaluation calls.
4. Share the relevant `.txt` and `.json` for interpretation before choosing an
   optimization or running a larger study/draw-count stability experiment.

This is an optional diagnostic tool, not a benchmark that runs automatically.
No PDF or generated documentation include is needed. Remove the launcher, its
guide and its tests to remove the tool; no production calculation code is changed.
