/* Display existing candidate summaries without changing or rerunning a study. */
(() => {
    'use strict';
    if (window.DesignCombinedComparison) return;

    const states = new WeakMap();
    const colors = ['#296a83', '#a75328', '#557a46', '#8458a4', '#a32f48', '#487f77'];
    const symbols = ['circle', 'square', 'diamond', 'cross'];
    const finite = value => typeof value === 'number' && Number.isFinite(value);
    const escape = value => String(value ?? '').replace(/[&<>"']/g, character =>
        ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[character]));

    function roots(container) {
        if (!container) return [];
        const found = Array.from(container.querySelectorAll('[data-combined-comparison]'));
        if (container.matches?.('[data-combined-comparison]')) found.unshift(container);
        return found;
    }

    function figure(overview, environment, metric) {
        const xLabel = environment.label + ' new measurements';
        const yLabel = (metric.short_label || metric.label) +
            (metric.quantity_label ? ' (' + metric.quantity_label + ')' : '');
        const data = [];
        overview.candidates.forEach((candidate, index) => {
            const effort = candidate.effort[environment.key];
            const value = candidate.metrics[metric.key];
            if (!candidate.simulated || !finite(effort?.measurements) ||
                    !finite(value?.value) || !(value.count > 0)) return;
            data.push({
                type: 'scatter', mode: 'markers', name: escape(candidate.name),
                uid: candidate.id, legendgroup: candidate.id,
                x: [effort.measurements], y: [value.value],
                marker: {color: colors[index % colors.length], size: 10,
                    symbol: symbols[Math.floor(index / colors.length) % symbols.length]},
                customdata: [[value.count, value.total]], meta: {candidate_id: candidate.id},
                hovertemplate: escape(xLabel) + ': %{x:.6g}<br>' + escape(yLabel) + ': %{y:.6g}<br>' +
                    'Available: %{customdata[0]} / %{customdata[1]} ' + escape(metric.denominator) +
                    '<extra>%{fullData.name}</extra>',
            });
        });
        const key = 'combined-comparison-' + environment.key + '-' + metric.key;
        const specification = {data, render_key: key, layout: {
            title: {text: escape(metric.label), x: 0},
            xaxis: {title: {text: escape(xLabel)}, rangemode: 'tozero',
                showgrid: false, zeroline: false, automargin: true},
            yaxis: {title: {text: escape(yLabel)}, rangemode: 'tozero',
                gridcolor: '#e5ebef', zeroline: false, automargin: true},
            font: {family: 'Arial, sans-serif', color: '#20313d'},
            paper_bgcolor: 'white', plot_bgcolor: 'white', height: 460,
            margin: {l: 80, r: 25, t: 65, b: 120},
            legend: {orientation: 'h', x: 0, y: -.25, groupclick: 'togglegroup'},
            hovermode: 'closest', uirevision: key,
        }};
        if (!data.length) {
            specification.empty_message = 'No available values for this selection. All candidates remain in the comparison table.';
            specification.layout.annotations = [{xref: 'paper', yref: 'paper', x: .5, y: .5,
                text: 'No available values for this selection.', showarrow: false}];
        }
        return {specification, xLabel, yLabel};
    }

    function fallback(state) {
        const target = state.plot.querySelector('[data-design-plot-target]');
        const values = state.plot.querySelector('[data-design-plot-fallback]');
        const status = state.plot.querySelector('[data-design-plot-status]');
        if (target) target.hidden = true;
        if (values) values.hidden = false;
        if (status) status.textContent = 'Interactive plot unavailable. Candidate values and availability remain in the comparison table.';
    }

    function render(state) {
        const environment = state.overview.environments.find(item => item.key === state.environment.value);
        const metric = state.overview.metrics.find(item => item.key === state.metric.value);
        if (!environment || !metric) return;
        const version = ++state.version;
        const {specification, xLabel, yLabel} = figure(state.overview, environment, metric);
        const target = state.plot.querySelector('[data-design-plot-target]');
        if (target) target.setAttribute('aria-label', yLabel + ' versus ' + xLabel + '.');
        state.availability.textContent = specification.data.length + ' of ' + state.overview.candidates.length +
            ' candidates have a value for this selection. The table retains all requested candidates and their calculation counts.';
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
        if (states.has(root)) return;
        let overview;
        try {
            overview = JSON.parse(root.querySelector('[data-combined-comparison-data]')?.textContent || 'null');
        } catch (error) { return; }
        if (!Array.isArray(overview?.candidates) || !overview.environments?.length || !overview.metrics?.length) return;
        const state = {overview, version: 0, disposed: false,
            environment: root.querySelector('[data-combined-effort-environment]'),
            metric: root.querySelector('[data-combined-effort-metric]'),
            panel: root.querySelector('[data-combined-effort-panel]'),
            plot: root.querySelector('[data-combined-effort-plot]'),
            availability: root.querySelector('[data-combined-effort-availability]')};
        if (!state.environment || !state.metric || !state.plot || !state.availability) return;
        const hasAdditions = item => overview.candidates.some(candidate =>
            candidate.simulated && candidate.effort[item.key]?.measurements > 0);
        const environment = overview.environments.find(item => item.key === 'in_vivo' && hasAdditions(item)) ||
            overview.environments.find(hasAdditions) || overview.environments[0];
        const metric = overview.metrics.find(item => overview.candidates.some(candidate =>
            candidate.simulated && finite(candidate.metrics[item.key]?.value) && candidate.metrics[item.key].count > 0)) ||
            overview.metrics[0];
        state.environment.value = environment.key;
        state.metric.value = metric.key;
        state.environment.disabled = overview.environments.length < 2;
        state.metric.disabled = overview.metrics.length < 2;
        state.changed = event => {
            if (event.target === state.environment || event.target === state.metric) render(state);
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
