/* Display existing candidate summaries without changing or rerunning a study. */
(() => {
    'use strict';
    if (window.DesignCombinedComparison) return;

    const states = new WeakMap();
    const finite = value => typeof value === 'number' && Number.isFinite(value);
    const number = value => finite(value) ? String(Number(value.toPrecision(6))) : '—';
    const escape = value => String(value ?? '').replace(/[&<>"']/g, character =>
        ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[character]));

    function roots(container) {
        if (!container) return [];
        const found = Array.from(container.querySelectorAll('[data-combined-comparison]'));
        if (container.matches?.('[data-combined-comparison]')) found.unshift(container);
        return found;
    }

    function options(select, rows, value) {
        if (!select) return;
        select.innerHTML = rows.map(row => '<option value="' + escape(row.key) + '">' +
            escape(row.label) + '</option>').join('');
        select.value = value || '';
        select.disabled = rows.length < 2;
    }

    function metricDescription(metric) {
        return metric.label + (metric.quantity_label ? ' (' + metric.quantity_label + ')' : '');
    }

    function defaultMetric(state, keys) {
        const choices = state.overview.metrics.filter(item => keys.includes(item.key));
        const usable = choices.filter(item => state.overview.candidates.some(candidate => candidate.simulated &&
            finite(candidate.metrics[item.key]?.value) && candidate.metrics[item.key].count > 0));
        return (usable.find(item => /\.(integrated_rmse|rmse)$/.test(item.key)) || usable[0] || choices[0])?.key;
    }

    function selectAssessment(state, key) {
        const previous = state.currentAssessment;
        const oldMetric = state.overview.metrics.find(item => item.key === state.metric.value);
        if (previous) {
            state.metricChoices.set(previous.key, state.metric.value);
            state.environmentChoices.set(previous.key, state.environment.value);
            state.viewChoices.set(previous.key, state.view.value);
            state.plotChoices.set(previous.key, {axis: state.axis?.value, scope: state.scope?.value});
        }
        const assessment = state.assessments.find(item => item.key === key) || state.assessments[0];
        state.currentAssessment = assessment;
        state.view.value = state.viewChoices.get(assessment.key) || '';
        const plotChoice = state.plotChoices.get(assessment.key);
        if (state.axis) state.axis.value = plotChoice?.axis || 'additional';
        if (state.scope) state.scope.value = plotChoice?.scope || (assessment.environments.length === 1 ? 'all' : 'slice');
        const keys = assessment.metric_keys;
        const suffix = oldMetric?.key.slice((previous?.key || assessment.key).length);
        const preferred = [state.metricChoices.get(assessment.key), oldMetric?.key,
            assessment.key + suffix].find(value => keys.includes(value)) || defaultMetric(state, keys);
        options(state.assessment, state.assessments, assessment.key);
        options(state.metric, state.overview.metrics.filter(item => keys.includes(item.key))
            .map(item => ({key: item.key, label: item.short_label || item.label})), preferred);
        const relevant = state.overview.environments.filter(item => assessment.environments.includes(item.key));
        const proposed = relevant.filter(item => state.overview.candidates.some(candidate =>
            candidate.effort?.[item.key]?.measurements > 0 || candidate.allocation?.[item.key]?.number_of_times > 0));
        const environments = proposed.length ? proposed : relevant.length > 1 ?
            [relevant.find(item => item.key === state.defaultEnvironment) || relevant[0]] : relevant;
        state.allowedEnvironments = environments.map(item => item.key);
        const environment = [state.environmentChoices.get(assessment.key), state.environment.value, state.defaultEnvironment]
            .find(value => environments.some(item => item.key === value)) || environments[0]?.key || '';
        options(state.environment, environments, environment);
        state.pendingCompanion = state.companionChoices.get(environment) || '';
        if (state.description) {
            state.description.textContent = assessment.description;
            state.description.hidden = !assessment.description;
        }
    }

    function metricResult(candidate, metric) {
        const value = candidate.metrics[metric.key];
        const available = candidate.simulated && finite(value?.value) && value.count > 0;
        const beyond = candidate.simulated && value?.status === 'beyond_horizon' && value.count > 0;
        const intervals = window.DesignCombinedViews.intervalAvailability(value);
        const complete = available && value.total > 0 && value.count === value.total && intervals.complete;
        const state = !candidate.simulated ? 'not_simulated' :
            beyond ? 'beyond_horizon' : !available ? 'unavailable' : complete ? 'complete' : 'partial';
        const result = beyond ? 'Beyond horizon' : available ? (value.display ?? number(value.value)) : '—';
        const studyCounts = (value?.count ?? '—') + ' / ' + (value?.total ?? '—') + ' ' + metric.denominator;
        const counts = candidate.simulated ? studyCounts + (intervals.description ? '; ' + intervals.description : '') : 'Not simulated';
        const note = state === 'not_simulated' ? 'Not simulated' :
            beyond ? studyCounts : state === 'unavailable' ? 'Unavailable' + (value?.total > 0 ? ' · ' + studyCounts : '') :
                complete ? '' : studyCounts + (!intervals.complete ? ' · incomplete intervals' : '');
        const details = [candidate.display_id ? candidate.display_id + ': ' + candidate.name : candidate.name, candidate.status,
            ...(candidate.problems || []).map(problem => problem.side + ': ' + (problem.message || problem.status))];
        return {state, result, note, counts,
            description: details.join('\n') + '\n' + metricDescription(metric) + ': ' + result + '\n' + counts};
    }

    function renderScreening(state, metric) {
        const scope = state.tableScope?.value || 'all';
        const visible = new Set(scope === 'matching' ? state.matchingIds : scope === 'selected' ?
            state.selectedIds : state.overview.candidates.map(candidate => candidate.id));
        const ordered = window.DesignCombinedViews.sortCandidates(state.overview, state.overview.candidates, {
            sort: state.screeningSort?.value || 'input', metric: metric.key,
        }).map(candidate => state.rowsById.get(candidate.id)).filter(Boolean);
        const reordered = ordered.some((row, index) => row !== state.rowOrder[index]);
        const active = state.root.ownerDocument?.activeElement;
        const activeRow = active && state.screeningRows.find(row => row.contains(active));
        const scrollTop = state.screening?.scrollTop, scrollLeft = state.screening?.scrollLeft;
        if (reordered && state.screeningBody) {
            // Move the existing rows so checkboxes, open details, and inspection
            // colors survive a sort. Never rebuild candidate markup here.
            ordered.forEach(row => state.screeningBody.append(row));
            state.rowOrder = ordered;
        }
        if (state.screeningHeading) {
            state.screeningHeading.textContent = 'Selected outcome';
            state.screeningHeading.setAttribute('title', metricDescription(metric));
            state.screeningHeading.setAttribute('aria-label', 'Selected outcome: ' + metricDescription(metric));
        }
        if (state.outcomeContext) {
            state.outcomeContext.textContent = [metric.quantity_label, metric.summary_description].filter(Boolean).join('. ');
            state.outcomeContext.hidden = !state.outcomeContext.textContent;
        }
        let exceptions = false;
        for (const row of state.screeningRows) {
            const candidate = state.byId.get(row.getAttribute('data-combined-screening-row'));
            if (!candidate) continue;
            row.hidden = !visible.has(candidate.id);
            const shown = metricResult(candidate, metric);
            row.setAttribute('data-combined-availability-state', shown.state);
            const value = row.querySelector('[data-combined-screening-value]');
            const availability = row.querySelector('[data-combined-screening-availability]');
            if (value) value.textContent = shown.result;
            if (availability) availability.textContent = shown.note;
            for (const cell of [value, availability]) if (cell) {
                cell.setAttribute('title', shown.description);
                cell.setAttribute('aria-label', shown.description);
            }
            exceptions ||= !row.hidden && shown.state !== 'complete';
        }
        if (state.screeningAvailabilityHeading) state.screeningAvailabilityHeading.hidden = !exceptions;
        for (const row of state.screeningRows) {
            const availability = row.querySelector('[data-combined-screening-availability]');
            if (availability) availability.hidden = !exceptions;
        }
        if (state.screeningStatus) {
            const outside = state.selectedIds.filter(id => !visible.has(id)).length;
            state.screeningStatus.textContent = 'Showing ' + visible.size + ' of ' + state.overview.candidates.length +
                ' designs · ' + state.selectedIds.length + ' selected' + (outside ? ' (' + outside + ' outside view)' : '') + '.';
        }
        if (state.screeningEmpty) state.screeningEmpty.hidden = visible.size > 0;
        if (activeRow?.hidden) {
            const index = ordered.indexOf(activeRow);
            const next = [...ordered.slice(index + 1), ...ordered.slice(0, index)].find(row => !row.hidden);
            (next?.querySelector('[data-combined-inspection-select]') || state.tableScope)?.focus?.({preventScroll: true});
        } else if (activeRow && reordered) active.focus?.({preventScroll: true});
        if (reordered && state.screening) {
            state.screening.scrollTop = scrollTop;
            state.screening.scrollLeft = scrollLeft;
        }
    }

    function syncSelection(state) {
        if (state.selectionPending) return;
        state.selectionPending = true;
        // Inspection owns the selection and enforces its five-design limit.
        // Read after its event handler, including when it rejects a sixth check.
        Promise.resolve().then(() => {
            state.selectionPending = false;
            if (state.disposed) return;
            state.selectedIds = window.DesignCombinedInspection?.getSelection(state.owner).selectedIds || [];
            const metric = state.overview.metrics.find(item => item.key === state.metric.value);
            if (metric) renderScreening(state, metric);
            if (state.scope?.value === 'selected') renderPlot(state);
        });
    }

    function matrixCell(state, candidates, metric) {
        if (!candidates.length) return '<td>Not requested</td>';
        const groups = window.DesignCombinedViews.groupCandidates(state.overview, candidates, {
            assessment: state.currentAssessment, environment: state.environment.value});
        const entries = groups.map(candidate => {
            const shown = metricResult(candidate, metric), members = candidate.comparison_ids;
            if (members) state.groupsById.set(candidate.id, members);
            const description = shown.description + (members ? '\nMatching designs: ' + candidate.comparison_labels.join(', ') : '');
            const content = '<button type="button" class="design-combined-matrix-link" data-combined-matrix-' +
                (members ? 'group' : 'reveal') + '="' + escape(candidate.id) + '" aria-label="' +
                escape(members ? 'Show matching designs: ' + candidate.comparison_labels.join(', ') :
                    'Show ' + state.displayIds.get(candidate.id) + ': ' + candidate.name + ' in the candidate table') + '">' +
                escape(members ? members.length + ' designs' : state.displayIds.get(candidate.id)) + '</button><strong>' +
                escape(shown.result) + '</strong>' + (shown.note ? '<span class="design-combined-cell-count">' + escape(shown.note) + '</span>' : '');
            return {candidate, shown, description, content};
        });
        if (entries.length > 1) return '<td>' + entries.length + ' distinct results<ul class="design-combined-matrix-duplicates">' +
            entries.map(item => '<li title="' + escape(item.description) + '">' + item.content + '</li>').join('') + '</ul></td>';
        const item = entries[0];
        return '<td data-combined-matrix-candidate="' + escape(item.candidate.id) + '" data-combined-availability-state="' +
            item.shown.state + '" title="' + escape(item.description) + '" aria-label="' + escape(item.description) + '">' + item.content + '</td>';
    }

    function jointCell(state, candidates, metric, scale) {
        if (!candidates.length) return '<td data-combined-availability-state="not_requested">Not requested</td>';
        const entry = candidate => {
            const shown = metricResult(candidate, metric), id = state.displayIds.get(candidate.id);
            const value = candidate.metrics[metric.key];
            const numeric = ['complete', 'partial'].includes(shown.state);
            const shade = numeric ? window.DesignCombinedViews.matrixShade(value.value, scale) : null;
            const pair = side => {
                const requested = candidate.allocation[side];
                return 'N = ' + requested.number_of_times + ', n = ' + requested.replicates;
            };
            const partial = shown.state === 'partial' || shown.state === 'beyond_horizon' && value.count < value.total;
            const description = shown.description + '\nIn vitro: ' + pair('in_vitro') + '\nIn vivo: ' + pair('in_vivo') +
                (numeric ? '\nValue before display rounding: ' + String(value.value) : '') + (partial ? '\nPartial availability' : '');
            const note = shown.state === 'not_simulated' ? 'Not simulated' : shown.state === 'unavailable' ? 'Unavailable' : '';
            const content = '<button type="button" class="design-combined-matrix-link" data-combined-matrix-reveal="' +
                escape(candidate.id) + '" title="' + escape(description) + '" aria-label="' +
                escape('Show ' + id + ': ' + candidate.name + ' in the candidate table; ' + shown.counts + (partial ? '; Partial availability' : '')) +
                '">' + escape(id) + '</button><strong>' + escape(shown.result) + '</strong>' +
                (partial ? '<span class="design-combined-matrix-partial" data-combined-matrix-partial>Partial</span>' :
                    note ? '<span class="design-combined-cell-count">' + note + '</span>' : '');
            return {shown, shade, description, content};
        };
        if (candidates.length > 1) return '<td data-combined-availability-state="multiple">' + candidates.length +
            ' designs<ul class="design-combined-matrix-duplicates">' + candidates.map(candidate => {
                const item = entry(candidate);
                return '<li title="' + escape(item.description) + '">' + item.content + '</li>';
            }).join('') + '</ul></td>';
        const candidate = candidates[0], item = entry(candidate);
        return '<td data-combined-matrix-candidate="' + escape(candidate.id) + '" data-combined-availability-state="' +
            item.shown.state + '" title="' + escape(item.description) + '" aria-label="' + escape(item.description) + '"' +
            (item.shade ? ' data-combined-shaded style="background-color: ' + item.shade + '"' : '') + '>' + item.content + '</td>';
    }

    function renderJointMatrix(state, metric, joint) {
        const pairText = pair => '(' + number(pair.number_of_times) + ', ' + number(pair.replicates) + ')';
        const heading = '<thead><tr><th scope="col" rowspan="2">In vitro (N, n)</th>' +
            '<th scope="colgroup" colspan="' + joint.columnPairs.length + '">In vivo (N, n)</th></tr><tr>' +
            joint.columnPairs.map(pair => '<th scope="col" aria-label="In vivo: ' + pair.label + '">' +
                pairText(pair) + '</th>').join('') + '</tr></thead>';
        const rows = joint.rows.map(row => '<tr><th scope="row" aria-label="In vitro: ' + row.pair.label + '">' +
            pairText(row.pair) + '</th>' + row.cells.map(cell => jointCell(state, cell.candidates, metric, joint.scale)).join('') + '</tr>').join('');
        const description = 'Joint allocations: in vitro rows and in vivo columns. ' + metricDescription(metric);
        state.matrixTable.innerHTML = '<caption title="' + escape(description) + '" aria-label="' + escape(description) + '">' +
            escape(window.DesignCombinedViews.outcomeLabel(state.overview, metric)) + '</caption>' +
            '<colgroup><col></colgroup><colgroup span="' + joint.columnPairs.length + '"></colgroup>' + heading + '<tbody>' + rows + '</tbody>';
        if (state.matrixCaption) state.matrixCaption.textContent =
            'Full independent sweep: in vitro (N, n) pairs in rows; in vivo (N, n) pairs in columns. ' +
            'Candidate-table filters are independent of this grid.';
        if (state.matrixScaleLabel) {
            const {minimum, maximum} = joint.scale;
            state.matrixScaleLabel.textContent = !finite(minimum) ? 'No available numerical values to shade.' : minimum === maximum ?
                'All available values are ' + String(minimum) + '; uniform shading.' :
                'Darker means larger values. Range: ' + String(minimum) + ' to ' + String(maximum) + '.';
        }
        if (state.matrixScale) {
            state.matrixScale.hidden = !finite(joint.scale.minimum);
            state.matrixScale.setAttribute('style', 'background: ' + (joint.scale.minimum === joint.scale.maximum ?
                window.DesignCombinedViews.matrixShade(joint.scale.minimum, joint.scale) || 'transparent' :
                'linear-gradient(to right, #f5f9fc, #91bed0)'));
        }
    }

    function revealCandidate(state, id) {
        const row = state.rowsById.get(id);
        if (!row) return;
        if (row.hidden) {
            tableScope(state, 'all');
            renderScreening(state, state.overview.metrics.find(item => item.key === state.metric.value));
        }
        const details = row.querySelector('[data-combined-candidate-details]');
        if (details) details.open = true;
        const control = row.querySelector('[data-combined-inspection-select]');
        const target = control && !control.disabled ? control : row.querySelector('[data-combined-candidate-summary]');
        row.scrollIntoView?.({block: 'nearest', inline: 'nearest'});
        (target || state.screening)?.focus?.({preventScroll: true});
    }

    function tableScope(state, value) {
        const rows = [{key: 'all', label: 'All candidates'}, {key: 'selected', label: 'Show selected'}];
        if (state.matchingIds.length) rows.push({key: 'matching', label: 'Matching designs (' + state.matchingIds.length + ')'});
        if (!rows.some(row => row.key === value)) value = 'all';
        options(state.tableScope, rows, value);
        if (state.tableContext) state.tableContext.textContent = value === 'matching' ?
            'Linked from ' + state.matchingLabel + '. Choose All candidates to clear this filter.' :
            'The table filter applies to this table. Every requested joint design remains available.';
    }

    function prepareViews(state, metric) {
        const singleEnvironment = state.currentAssessment.environments.length === 1;
        // A native select drops values absent from its current options. Keep a
        // restored companion in state until this environment's options exist.
        const companion = state.pendingCompanion === undefined ? state.companion?.value : state.pendingCompanion;
        state.pendingCompanion = undefined;
        const slice = window.DesignCombinedViews.matrix(state.overview, {
            environment: state.environment.value, companion, singleEnvironment});
        const joint = window.DesignCombinedViews.jointMatrix(state.overview, {metric: metric.key});
        state.matrixView = slice;
        state.jointView = joint;
        const choices = [];
        if (joint.available) choices.push({key: 'joint', label: 'Joint allocation matrix'});
        if (slice.available) choices.push({key: 'slice', label: 'N × n matrix'});
        choices.push({key: 'plot', label: 'Effort plot'});
        const preferred = singleEnvironment ? (slice.available ? 'slice' : 'plot') :
            joint.available ? 'joint' : slice.available ? 'slice' : 'plot';
        options(state.view, choices, choices.some(item => item.key === state.view.value) ? state.view.value : preferred);
        const plotted = state.view.value === 'plot', jointShown = state.view.value === 'joint';
        if (state.matrix) state.matrix.hidden = plotted;
        if (state.plotPanel) state.plotPanel.hidden = !plotted;
        if (state.environmentField) state.environmentField.hidden = jointShown || state.allowedEnvironments.length < 2;
        const scopes = [{key: 'all', label: 'All schedules'}, {key: 'selected', label: 'Show selected'}];
        if (!singleEnvironment && slice.available) {
            scopes.unshift({key: 'slice', label: 'Current slice and named designs'});
            scopes[1].label = 'All candidates';
        }
        options(state.scope, scopes, scopes.some(item => item.key === state.scope?.value) ? state.scope.value : scopes[0].key);
        options(state.companion, slice.companions, slice.companion);
        if (state.companionField) state.companionField.hidden = jointShown || singleEnvironment ||
            slice.companions.length < 2 || plotted && state.scope?.value !== 'slice';
        if (state.companionLabel) {
            const other = state.overview.environments.find(item => item.key === slice.companionSide);
            state.companionLabel.textContent = other ? 'Fixed ' + other.label.toLowerCase() + ' counts' : 'Fixed companion counts';
        }
        if (slice.companion) state.companionChoices.set(state.environment.value, slice.companion);
        if (state.countsContext) {
            const environment = state.overview.environments.find(item => item.key === state.environment.value);
            state.countsContext.textContent = jointShown ?
                'Full independent sweep. Rows show in vitro allocations; columns show in vivo allocations.' :
                'Counts and sampling effort: ' + environment.label + '. ' +
                (singleEnvironment ? 'Equivalent schedule variants are grouped when actual schedules and comparison metrics match. ' :
                    plotted && state.scope?.value !== 'slice' ? 'The plot shows ' +
                        (state.scope?.value === 'selected' ? 'the selected designs. ' : 'all candidates. ') :
                        slice.available ? slice.context + ' ' : '') +
                'Every joint design remains available in the candidate table.';
        }
    }

    function renderMatrix(state, metric) {
        const view = state.matrixView, jointShown = state.view.value === 'joint';
        const joint = state.jointView;
        state.groupsById.clear();
        if (state.matrixLegend) state.matrixLegend.hidden = !jointShown;
        if (state.matrixTable) state.matrixTable.setAttribute('data-combined-matrix-mode', jointShown ? 'joint' : 'slice');
        if (state.matrixHeading) state.matrixHeading.textContent = jointShown ? 'Joint allocation matrix' : 'N × n matrix';
        if (state.matrixHelp) state.matrixHelp.textContent = jointShown ?
            'Pairs are requested (N, n): new distinct times and independent replicates per proposed time. ' +
            'Partial marks incomplete availability; exact counts remain in hover text and accessible descriptions. ' +
            'Choose a design ID to reveal its candidate-table details, then use Inspect for the plots below. Named designs remain in the plot and table.' :
            'N counts new distinct times; n counts independent replicates per proposed time. Retained times stay separate. ' +
            (view.singleEnvironment ? 'Equivalent variants within a schedule specification share a value when actual times, measurement models, and all comparison metrics for the assessment agree. ' : '') +
            'Choose a design link to reach its candidate-table details. Named designs remain in the plot and table.';
        if (jointShown && state.matrixTable) renderJointMatrix(state, metric, joint);
        else if (view.available && state.matrixTable) {
            if (state.matrixCaption) state.matrixCaption.textContent = view.label + '. ' + view.context;
            const heading = '<thead><tr><th scope="col">New distinct times (N)</th>' +
                view.columnValues.map(value => '<th scope="col" title="Independent replicates per proposed time" aria-label="n = ' +
                    number(value) + ' independent replicates per proposed time">n = ' + number(value) + '</th>').join('') + '</tr></thead>';
            const rows = view.rows.map(row => '<tr><th scope="row">' + number(row.number_of_times) + '</th>' +
                row.cells.map(cell => matrixCell(state, cell.candidates, metric)).join('') + '</tr>').join('');
            const description = view.label + ': ' + metricDescription(metric);
            state.matrixTable.innerHTML = '<caption title="' + escape(description) +
                '" aria-label="' + escape(description) + '">' +
                escape(window.DesignCombinedViews.outcomeLabel(state.overview, metric)) + '</caption>' + heading + '<tbody>' + rows + '</tbody>';
        }
        if (state.matrixStatus && (jointShown || view.available)) {
            const candidates = jointShown ? joint.candidates : view.candidates;
            const groups = jointShown ? candidates : window.DesignCombinedViews.groupCandidates(state.overview, candidates,
                {assessment: state.currentAssessment, environment: state.environment.value});
            const available = groups.filter(candidate => ['complete', 'partial'].includes(metricResult(candidate, metric).state)).length;
            state.matrixStatus.textContent = available + ' of ' + groups.length +
                (groups.length === candidates.length ? ' systematic candidates' : ' schedule/outcome groups from ' + candidates.length + ' joint candidates') +
                ' in this view have an available value. Full counts remain in All outcomes.';
        }
    }

    function fallback(state) {
        const target = state.plot.querySelector('[data-design-plot-target]');
        const values = state.plot.querySelector('[data-design-plot-fallback]');
        const status = state.plot.querySelector('[data-design-plot-status]');
        if (target) target.hidden = true;
        if (values) values.hidden = false;
        if (status) status.textContent = 'Interactive plot unavailable. Numerical values and availability remain in the candidate table.';
    }

    function resizePlot(state) {
        if (state.disposed || state.view.value !== 'plot' || !state.panel.open) return;
        try { window.DesignPlots?.resize?.(state.plot); } catch (error) { /* Numerical values remain available. */ }
    }

    function renderPlot(state) {
        if (state.disposed || state.view.value !== 'plot' || !state.panel.open) return;
        const metric = state.overview.metrics.find(item => item.key === state.metric.value);
        const signature = JSON.stringify([state.environment.value, metric.key, state.axis?.value, state.scope?.value,
            state.matrixView.companion, state.scope?.value === 'selected' ? state.selectedIds : []]);
        if (signature === state.plotSignature && !state.plotFailed) { resizePlot(state); return; }
        const {specification, xLabel, yLabel, valueLabel, availableCount, requestedCount, candidateCount} = window.DesignCombinedViews.performance(
            state.overview, {environment: state.environment.value, metric: metric.key,
                axis: state.axis?.value || 'additional', scope: state.scope?.value || 'all',
                matrix: state.matrixView, selectedIds: state.selectedIds, assessment: state.currentAssessment});
        const target = state.plot.querySelector('[data-design-plot-target]');
        if (target) target.setAttribute('aria-label', (valueLabel || yLabel) + ' versus ' + xLabel + '.');
        state.availability.textContent = availableCount + ' of ' + requestedCount +
            (requestedCount === candidateCount ? ' candidates' : ' schedule/outcome groups from ' + candidateCount + ' joint candidates') +
            ' in this plot have a value. Every requested design remains in the candidate table.';
        if (typeof window.DesignPlots?.update !== 'function') { fallback(state); return; }
        const version = ++state.version;
        state.plotSignature = signature;
        state.plotFailed = false;
        try {
            Promise.resolve(window.DesignPlots.update(state.plot, specification)).then(result => {
                if (state.disposed || state.version !== version) return;
                if (result?.ok === false) { state.plotFailed = true; fallback(state); }
                else resizePlot(state);
            }).catch(() => {
                if (!state.disposed && state.version === version) { state.plotFailed = true; fallback(state); }
            });
        } catch (error) { state.plotFailed = true; fallback(state); }
    }

    function render(state) {
        if (!state.allowedEnvironments.includes(state.environment.value)) state.environment.value = state.allowedEnvironments[0] || '';
        const metric = state.overview.metrics.find(item => item.key === state.metric.value);
        if (!metric || !state.environment.value) return;
        prepareViews(state, metric);
        renderMatrix(state, metric);
        renderScreening(state, metric);
        renderPlot(state);
    }

    function initialize(root) {
        if (states.has(root) || typeof window.DesignCombinedViews?.assessments !== 'function') return;
        let overview;
        try {
            overview = JSON.parse(root.querySelector('[data-combined-comparison-data]')?.textContent || 'null');
        } catch (error) { return; }
        if (!Array.isArray(overview?.candidates) || !overview.environments?.length || !overview.metrics?.length) return;
        const find = hook => root.querySelector('[data-combined-' + hook + ']');
        const state = {root, owner: root.closest('[data-combined-result]') || root,
            overview, assessments: window.DesignCombinedViews.assessments(overview), selectedIds: [], matchingIds: [],
            version: 0, disposed: false, companionChoices: new Map(), metricChoices: new Map(), environmentChoices: new Map(),
            viewChoices: new Map(), plotChoices: new Map(), groupsById: new Map(),
            byId: new Map(overview.candidates.map(candidate => [candidate.id, candidate])),
            displayIds: new Map(overview.candidates.map((candidate, index) =>
                [candidate.id, candidate.display_id || 'D' + String(index + 1).padStart(2, '0')])),
            screeningRows: Array.from(root.querySelectorAll('[data-combined-screening-row]')),
            screening: find('screening'), screeningBody: find('screening-body'), screeningSort: find('screening-sort'),
            tableScope: find('screening-scope'), tableContext: find('screening-context'),
            screeningStatus: find('screening-status'), screeningEmpty: find('screening-empty'),
            screeningHeading: find('screening-heading'),
            outcomeContext: find('outcome-context'),
            assessment: find('comparison-assessment'), description: find('comparison-description'),
            countsContext: find('counts-context'), environmentField: find('effort-environment-field'),
            screeningAvailabilityHeading: find('screening-availability-heading'),
            environment: find('effort-environment'), metric: find('effort-metric'),
            axis: find('effort-axis'), scope: find('view-scope'), panel: find('visualization'),
            view: find('visual-view'), plotPanel: find('effort-panel'),
            plot: find('effort-plot'), availability: find('effort-availability'),
            matrix: find('matrix'), matrixTable: find('matrix-table'),
            matrixCaption: find('matrix-caption'), matrixStatus: find('matrix-status'),
            matrixHeading: find('matrix-heading'), matrixHelp: find('matrix-help'),
            matrixLegend: find('matrix-legend'), matrixScale: find('matrix-scale'), matrixScaleLabel: find('matrix-scale-label'),
            companion: find('companion-select'), companionField: find('companion-field'), companionLabel: find('companion-label')};
        if (!state.assessments.length || !state.assessment || !state.environment || !state.metric || !state.plot ||
            !state.availability || !state.view || !state.panel || !state.tableScope) return;
        state.rowsById = new Map(state.screeningRows.map(row => [row.getAttribute('data-combined-screening-row'), row]));
        state.rowOrder = [...state.screeningRows];
        tableScope(state, 'all');
        if (state.screeningSort) { state.screeningSort.value = 'input'; state.screeningSort.disabled = false; }
        const hasAdditions = item => overview.candidates.some(candidate =>
            candidate.simulated && candidate.effort[item.key]?.measurements > 0);
        const environment = overview.environments.find(item => item.key === 'in_vivo' && hasAdditions(item)) ||
            overview.environments.find(hasAdditions) || overview.environments[0];
        const usableMetric = item => overview.candidates.some(candidate => candidate.simulated &&
            finite(candidate.metrics[item.key]?.value) && candidate.metrics[item.key].count > 0);
        const metric = overview.metrics.find(item => item.key === overview.default_metric_key) ||
            overview.metrics.find(item => /\.(integrated_rmse|rmse)$/.test(item.key) && usableMetric(item)) ||
            overview.metrics.find(usableMetric) || overview.metrics[0];
        state.defaultEnvironment = environment.key;
        state.metric.value = metric.key;
        selectAssessment(state, state.assessments.find(item => item.metric_keys.includes(metric.key)).key);
        if (state.axis) state.axis.disabled = false;
        state.changed = event => {
            if (event.target === state.assessment) selectAssessment(state, state.assessment.value);
            else if (event.target === state.metric) {
                if (!state.currentAssessment.metric_keys.includes(state.metric.value)) {
                    state.metric.value = state.metricChoices.get(state.currentAssessment.key) || defaultMetric(state, state.currentAssessment.metric_keys);
                }
                state.metricChoices.set(state.currentAssessment.key, state.metric.value);
            } else if (event.target === state.environment) {
                if (!state.allowedEnvironments.includes(state.environment.value)) { render(state); return; }
                state.environmentChoices.set(state.currentAssessment.key, state.environment.value);
                state.pendingCompanion = state.companionChoices.get(state.environment.value) || '';
            } else if (event.target === state.companion) {
                state.companionChoices.set(state.environment.value, state.companion.value);
            }
            if (event.target === state.view) state.viewChoices.set(state.currentAssessment.key, state.view.value);
            if ([state.axis, state.scope].includes(event.target)) state.plotChoices.set(state.currentAssessment.key,
                {axis: state.axis?.value, scope: state.scope?.value});
            if ([state.screeningSort, state.tableScope].includes(event.target)) {
                if (event.target === state.tableScope) tableScope(state, state.tableScope.value);
                const metric = state.overview.metrics.find(item => item.key === state.metric.value);
                if (metric) renderScreening(state, metric);
            } else if ([state.assessment, state.environment, state.metric, state.axis, state.scope, state.companion, state.view].includes(event.target)) render(state);
        };
        state.selectionChanged = event => {
            if (event.target.matches?.('[data-combined-inspection-select]')) syncSelection(state);
        };
        state.selectionClicked = event => {
            if (event.target.closest?.('[data-combined-inspection-clear]')) syncSelection(state);
        };
        state.clicked = event => {
            const button = event.target.closest?.('[data-combined-matrix-reveal]');
            if (button && state.matrix?.contains(button)) revealCandidate(state, button.getAttribute('data-combined-matrix-reveal'));
            const group = event.target.closest?.('[data-combined-matrix-group]');
            if (group && state.matrix?.contains(group)) {
                const ids = state.groupsById.get(group.getAttribute('data-combined-matrix-group'));
                if (!ids?.length) return;
                state.matchingIds = [...ids];
                state.matchingLabel = state.currentAssessment.label + ': ' + ids.map(id => state.displayIds.get(id)).join(', ');
                tableScope(state, 'matching');
                renderScreening(state, state.overview.metrics.find(item => item.key === state.metric.value));
                revealCandidate(state, ids[0]);
            }
        };
        state.toggled = () => { if (state.panel.open) renderPlot(state); };
        root.addEventListener('change', state.changed);
        root.addEventListener('click', state.clicked);
        state.owner.addEventListener('change', state.selectionChanged);
        state.owner.addEventListener('click', state.selectionClicked);
        state.panel?.addEventListener('toggle', state.toggled);
        states.set(root, state);
        render(state);
        syncSelection(state);
    }

    window.DesignCombinedComparison = Object.freeze({
        initialize(container) { roots(container).forEach(initialize); },
        dispose(container) {
            roots(container).forEach(root => {
                const state = states.get(root);
                if (!state) return;
                state.disposed = true;
                root.removeEventListener('change', state.changed);
                root.removeEventListener('click', state.clicked);
                state.owner.removeEventListener('change', state.selectionChanged);
                state.owner.removeEventListener('click', state.selectionClicked);
                state.panel?.removeEventListener('toggle', state.toggled);
                states.delete(root);
            });
        },
    });
})();
