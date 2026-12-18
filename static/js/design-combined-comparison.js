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
        }
        const assessment = state.assessments.find(item => item.key === key) || state.assessments[0];
        state.currentAssessment = assessment;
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
        if (state.environmentField) state.environmentField.hidden = environments.length < 2;
        if (state.companion) state.companion.value = state.companionChoices.get(environment) || '';
        if (state.description) {
            state.description.textContent = assessment.description;
            state.description.hidden = !assessment.description;
        }
    }

    function metricResult(candidate, metric) {
        const value = candidate.metrics[metric.key];
        const available = candidate.simulated && finite(value?.value) && value.count > 0;
        const beyond = candidate.simulated && value?.status === 'beyond_horizon' && value.count > 0;
        const complete = available && value.total > 0 && value.count === value.total;
        const state = !candidate.simulated ? 'not_simulated' :
            beyond ? 'beyond_horizon' : !available ? 'unavailable' : complete ? 'complete' : 'partial';
        const result = beyond ? 'Beyond horizon' : available ? (value.display ?? number(value.value)) : '—';
        const counts = candidate.simulated ?
            (value?.count ?? '—') + ' / ' + (value?.total ?? '—') + ' ' + metric.denominator : 'Not simulated';
        const note = state === 'not_simulated' ? 'Not simulated' :
            beyond ? counts : state === 'unavailable' ? 'Unavailable' + (value?.total > 0 ? ' · ' + counts : '') :
                complete ? '' : counts;
        const details = [candidate.name, candidate.status,
            ...(candidate.problems || []).map(problem => problem.side + ': ' + (problem.message || problem.status))];
        return {state, result, note,
            description: details.join('\n') + '\n' + metricDescription(metric) + ': ' + result + '\n' + counts};
    }

    function renderScreening(state, metric) {
        if (state.screeningHeading) {
            state.screeningHeading.textContent = 'Selected outcome';
            state.screeningHeading.setAttribute('title', metricDescription(metric));
            state.screeningHeading.setAttribute('aria-label', 'Selected outcome: ' + metricDescription(metric));
        }
        if (state.outcomeContext) {
            state.outcomeContext.textContent = metric.quantity_label || '';
            state.outcomeContext.hidden = !metric.quantity_label;
        }
        let exceptions = false;
        for (const row of state.screeningRows) {
            const candidate = state.byId.get(row.getAttribute('data-combined-screening-row'));
            if (!candidate) continue;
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
            exceptions ||= shown.state !== 'complete';
        }
        if (state.screeningAvailabilityHeading) state.screeningAvailabilityHeading.hidden = !exceptions;
        for (const row of state.screeningRows) {
            const availability = row.querySelector('[data-combined-screening-availability]');
            if (availability) availability.hidden = !exceptions;
        }
    }

    function matrixCell(candidates, metric) {
        if (!candidates.length) return '<td>Not requested</td>';
        if (candidates.length > 1) {
            return '<td title="' + escape(candidates.map(candidate => candidate.name).join('\n')) +
                '">' + candidates.length + ' candidates; see screening table</td>';
        }
        const candidate = candidates[0], shown = metricResult(candidate, metric);
        return '<td data-combined-matrix-candidate="' + escape(candidate.id) +
            '" data-combined-availability-state="' + shown.state + '" title="' + escape(shown.description) +
            '" aria-label="' + escape(shown.description) + '"><strong>' + escape(shown.result) + '</strong>' +
            (shown.note ? '<span class="design-combined-cell-count">' + escape(shown.note) + '</span>' : '') + '</td>';
    }

    function renderMatrix(state, metric) {
        const view = window.DesignCombinedViews.matrix(state.overview, {
            environment: state.environment.value,
            companion: state.companion?.value,
        });
        state.matrixView = view;
        if (state.matrix) state.matrix.hidden = !view.available;
        if (state.scope) {
            if (!view.available) state.scope.value = 'all';
            else if (state.scope.disabled || !['all', 'slice'].includes(state.scope.value)) state.scope.value = 'slice';
            state.scope.disabled = !view.available;
        }
        options(state.companion, view.companions, view.companion);
        if (state.companionField) state.companionField.hidden = view.companions.length < 2;
        if (state.companionLabel) {
            const other = state.overview.environments.find(item => item.key === view.companionSide);
            state.companionLabel.textContent = other ? 'Fixed ' + other.label.toLowerCase() + ' counts' : 'Fixed companion counts';
        }
        if (view.companion) state.companionChoices.set(state.environment.value, view.companion);
        if (state.countsContext) {
            const environment = state.overview.environments.find(item => item.key === state.environment.value);
            state.countsContext.textContent = 'Counts and sampling effort: ' + environment.label + '. ' +
                (view.available ? view.context + ' ' : 'No systematic count grid is available for this environment. ') +
                'The candidate table retains the full comparison.';
        }
        if (!view.available) return view;
        if (state.matrixCaption) state.matrixCaption.textContent = view.label + '. ' + view.context;
        if (state.matrixTable) {
            const heading = '<thead><tr><th scope="col">New distinct times (N)</th>' +
                view.columnValues.map(value => '<th scope="col" title="Independent replicates per proposed time" aria-label="n = ' +
                    number(value) + ' independent replicates per proposed time">n = ' + number(value) + '</th>').join('') +
                '</tr></thead>';
            const rows = view.rows.map(row => '<tr><th scope="row">' + number(row.number_of_times) + '</th>' +
                row.cells.map(cell => matrixCell(cell.candidates, metric)).join('') + '</tr>').join('');
            const description = view.label + ': ' + metricDescription(metric);
            state.matrixTable.innerHTML = '<caption title="' + escape(description) +
                '" aria-label="' + escape(description) + '">' +
                escape(window.DesignCombinedViews.outcomeLabel(state.overview, metric)) + '</caption>' +
                heading + '<tbody>' + rows + '</tbody>';
        }
        if (state.matrixStatus) {
            const available = view.candidates.filter(candidate => candidate.simulated &&
                finite(candidate.metrics[metric.key]?.value) && candidate.metrics[metric.key].count > 0).length;
            state.matrixStatus.textContent = available + ' of ' + view.candidates.length +
                ' systematic candidates in this view have an available value. Counts are shown for incomplete results; full counts remain in All outcomes.';
        }
        return view;
    }

    function fallback(state) {
        const target = state.plot.querySelector('[data-design-plot-target]');
        const values = state.plot.querySelector('[data-design-plot-fallback]');
        const status = state.plot.querySelector('[data-design-plot-status]');
        if (target) target.hidden = true;
        if (values) values.hidden = false;
        if (status) status.textContent = 'Interactive plot unavailable. Numerical values and availability remain in the matrix and candidate tables.';
    }

    function render(state) {
        if (!state.allowedEnvironments.includes(state.environment.value)) {
            state.environment.value = state.allowedEnvironments[0] || '';
        }
        const environment = state.overview.environments.find(item => item.key === state.environment.value);
        const metric = state.overview.metrics.find(item => item.key === state.metric.value);
        if (!environment || !metric) return;
        renderScreening(state, metric);
        const view = renderMatrix(state, metric);
        const version = ++state.version;
        const {specification, xLabel, yLabel, valueLabel, availableCount, requestedCount} = window.DesignCombinedViews.performance(
            state.overview, {environment: environment.key, metric: metric.key,
                axis: state.axis?.value || 'measurements', scope: state.scope?.value || 'all', matrix: view});
        const target = state.plot.querySelector('[data-design-plot-target]');
        if (target) target.setAttribute('aria-label', (valueLabel || yLabel) + ' versus ' + xLabel + '.');
        state.availability.textContent = availableCount + ' of ' + requestedCount + ' candidates in this plot selection have a value (' +
            state.overview.candidates.length + ' requested overall). The candidate tables retain the full comparison.';
        if (typeof window.DesignPlots?.update !== 'function') {
            fallback(state);
            return;
        }
        try {
            Promise.resolve(window.DesignPlots.update(state.plot, specification)).then(result => {
                if (!state.disposed && state.version === version && result?.ok === false) fallback(state);
            }).catch(() => {
                if (!state.disposed && state.version === version) fallback(state);
            });
        } catch (error) { fallback(state); }
    }

    function initialize(root) {
        if (states.has(root) || typeof window.DesignCombinedViews?.assessments !== 'function') return;
        let overview;
        try {
            overview = JSON.parse(root.querySelector('[data-combined-comparison-data]')?.textContent || 'null');
        } catch (error) { return; }
        if (!Array.isArray(overview?.candidates) || !overview.environments?.length || !overview.metrics?.length) return;
        const find = hook => root.querySelector('[data-combined-' + hook + ']');
        const state = {overview, assessments: window.DesignCombinedViews.assessments(overview),
            version: 0, disposed: false, companionChoices: new Map(), metricChoices: new Map(), environmentChoices: new Map(),
            byId: new Map(overview.candidates.map(candidate => [candidate.id, candidate])),
            screeningRows: Array.from(root.querySelectorAll('[data-combined-screening-row]')),
            screeningHeading: find('screening-heading'),
            outcomeContext: find('outcome-context'),
            assessment: find('comparison-assessment'), description: find('comparison-description'),
            countsContext: find('counts-context'), environmentField: find('effort-environment-field'),
            screeningAvailabilityHeading: find('screening-availability-heading'),
            environment: find('effort-environment'), metric: find('effort-metric'),
            axis: find('effort-axis'), scope: find('view-scope'), panel: find('effort-panel'),
            plot: find('effort-plot'), availability: find('effort-availability'),
            matrix: find('matrix'), matrixTable: find('matrix-table'),
            matrixCaption: find('matrix-caption'), matrixStatus: find('matrix-status'),
            companion: find('companion-select'), companionField: find('companion-field'), companionLabel: find('companion-label')};
        if (!state.assessments.length || !state.assessment || !state.environment || !state.metric || !state.plot || !state.availability) return;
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
        if (state.axis) { state.axis.value = 'additional'; state.axis.disabled = false; }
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
                if (state.companion) state.companion.value = state.companionChoices.get(state.environment.value) || '';
            } else if (event.target === state.companion) {
                state.companionChoices.set(state.environment.value, state.companion.value);
            }
            if ([state.assessment, state.environment, state.metric, state.axis, state.scope, state.companion].includes(event.target)) render(state);
        };
        state.toggled = () => {
            if (state.panel?.open && typeof window.DesignPlots?.resize === 'function') {
                try { window.DesignPlots.resize(state.plot); } catch (error) { /* Numerical values remain available. */ }
            }
        };
        root.addEventListener('change', state.changed);
        state.panel?.addEventListener('toggle', state.toggled);
        states.set(root, state);
        render(state);
    }

    window.DesignCombinedComparison = Object.freeze({
        initialize(container) { roots(container).forEach(initialize); },
        dispose(container) {
            roots(container).forEach(root => {
                const state = states.get(root);
                if (!state) return;
                state.disposed = true;
                root.removeEventListener('change', state.changed);
                state.panel?.removeEventListener('toggle', state.toggled);
                states.delete(root);
            });
        },
    });
})();
