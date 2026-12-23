/* Inspect retained Combined results; selection never changes a calculation. */
(() => {
    'use strict';
    if (window.DesignCombinedInspection) return;

    const states = new WeakMap();
    const palette = ['#24535c', '#b34f00', '#7550a2', '#0077b6', '#a13462'];
    const maximum = 5;
    const finite = value => typeof value === 'number' && Number.isFinite(value);
    const escape = value => String(value ?? '').replace(/[&<>"']/g, character =>
        ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[character]));

    function legendName(value) {
        const lines = []; let remaining = String(value ?? '');
        while (remaining.length > 24) {
            let split = remaining.lastIndexOf(' ', 24);
            if (split < 8) split = 24;
            lines.push(remaining.slice(0, split)); remaining = remaining.slice(split).trimStart();
        }
        return [...lines, remaining].map(escape).join('<br>');
    }

    function roots(container) {
        if (!container) return [];
        const found = Array.from(container.querySelectorAll('[data-combined-result]'));
        if (container.matches?.('[data-combined-result]')) found.unshift(container);
        return found;
    }

    function selection(state) {
        const selectedIds = state.candidates.filter(candidate => state.selected.has(candidate.id)).map(candidate => candidate.id);
        return {selectedIds, colors: Object.fromEntries(selectedIds.map(id => [id, state.colors.get(id)]))};
    }

    function hasPoints(trace) {
        return Array.isArray(trace.x) && Array.isArray(trace.y) &&
            trace.x.some((value, index) => finite(value) && finite(trace.y[index]));
    }

    function figure(state, chart, chosen) {
        const data = [];
        for (const [index, trace] of (chart.base?.data || []).entries()) {
            // Keep IDs stable across selections and distinct for every band component.
            // Semantic candidate IDs can contain punctuation unsafe in Plotly CSS selectors.
            const uid = 'combined-inspection-' + index;
            const id = trace.meta?.candidate_id;
            if (trace.meta?.role === 'reference' &&
                    (chosen.selectedIds.length || trace.meta?.component === 'central_relation')) data.push({...trace, uid});
            else if (trace.meta?.role === 'candidate' && state.selected.has(id)) {
                const color = chosen.colors[id];
                const rgb = [1, 3, 5].map(start => parseInt(color.slice(start, start + 2), 16)).join(',');
                data.push({...trace, uid, legendgroup: id,
                    ...(trace.showlegend !== false ? {name: legendName(state.byId.get(id).name)} : {}),
                    ...(trace.fill ? {fillcolor: 'rgba(' + rgb + ',0.13)'} : {}),
                    ...(trace.error_y ? {error_y: {...trace.error_y, color}} : {}),
                    ...(trace.error_x ? {error_x: {...trace.error_x, color}} : {}),
                    line: {...trace.line, color}, marker: {...trace.marker, color}});
            }
        }
        const available = new Set(data.filter(trace => trace.meta?.role === 'candidate' && hasPoints(trace))
            .map(trace => trace.meta.candidate_id)).size;
        const reference = data.some(trace => trace.meta?.role === 'reference' && hasPoints(trace));
        const message = !chosen.selectedIds.length ? 'Choose up to ' + maximum + ' designs in the comparison table.' :
            available ? available + ' of ' + chosen.selectedIds.length + ' selected designs have a usable curve in this view. Open the values and diagnostics below.' :
                reference ? 'No selected recovered curve is available. Only the central generating reference is shown; it is an assumption, not a recovered fit.' :
                    'No estimates are available for the selected designs in this view. Their calculation counts and diagnostics remain available.';
        const key = 'combined-inspection-' + chart.id + '-' + chosen.selectedIds.map(id => id + chosen.colors[id]).join('-');
        const legendLines = data.filter(trace => trace.showlegend !== false)
            .reduce((count, trace) => count + String(trace.name || '').split('<br>').length, 0);
        // Start conservatively while hidden. The shared renderer then fits the
        // actual legend rows, retaining the same 255px plotting area on resize.
        const bottom = 65 + 18 * legendLines;
        const title = {...chart.base?.layout?.title};
        if (typeof title.text === 'string' && title.text.length > 45) {
            title.text = title.text.replace(' · ', '<br>');
        }
        const specification = {data, render_key: key,
            fit_legend: {plot_height: 255, gap: 45, padding: 12, minimum_bottom: 65},
            layout: {...chart.base?.layout, uirevision: key,
                showlegend: data.some(trace => trace.showlegend !== false && hasPoints(trace)),
                title: {...title, font: {...title.font, size: 14}},
                margin: {...chart.base?.layout?.margin, t: 80, b: bottom}, height: 335 + bottom,
                legend: {...chart.base?.layout?.legend, orientation: 'h', x: 0, y: -45 / 255,
                    yanchor: 'top', font: {size: 11}, groupclick: 'togglegroup', uirevision: key}}};
        if (!data.some(hasPoints)) {
            specification.empty_message = message;
            specification.layout.annotations = [{xref: 'paper', yref: 'paper', x: .5, y: .5,
                text: chosen.selectedIds.length ? 'No available estimates for the selected designs.' : 'Choose designs to inspect.',
                showarrow: false}];
        }
        return {specification, message};
    }

    function timelineFigure(chart, chosen) {
        const label = chart.side === 'in_vitro' ? 'In vitro' : 'In vivo';
        const title = label + ' sampling schedules';
        const key = 'combined-timeline-' + chart.side + '-' +
            chosen.selectedIds.map(id => id + chosen.colors[id]).join('-');
        if (!chosen.selectedIds.length) {
            const message = 'Choose designs in the comparison table to inspect their sampling times.';
            return {message, specification: {data: [], render_key: key, empty_message: message,
                layout: {title: {text: title, x: 0}, height: 240, uirevision: key,
                    xaxis: {visible: false}, yaxis: {visible: false},
                    annotations: [{xref: 'paper', yref: 'paper', x: .5, y: .5,
                        text: 'Choose designs to inspect.', showarrow: false}]}}};
        }
        const schedules = chart.inspection?.schedule_data?.schedules || [];
        const selected = schedules.filter(schedule => chosen.selectedIds.includes(schedule.id));
        const unavailable = selected.filter(schedule => schedule.available === false).length;
        const notSimulated = selected.filter(schedule => schedule.simulated === false).length;
        const message = unavailable ? unavailable + ' selected designs have an unavailable proposed schedule in this environment. Known times remain visible.' :
            notSimulated ? notSimulated + ' selected designs were not simulated. Their available sampling times are shown.' : '';
        const specification = window.DesignTimelineFigure?.build(chart.inspection, chosen.selectedIds, chosen.colors,
            {maximum, timeLabel: label + ' time', title, revision: key});
        if (specification) specification.render_key = key;
        return {specification, message};
    }

    function fallback(chart) {
        if (!chart.plot) return;
        const target = chart.plot.querySelector('[data-design-plot-target]');
        const fallback = chart.plot.querySelector('[data-design-plot-fallback]');
        const status = chart.plot.querySelector('[data-design-plot-status]');
        if (target) target.hidden = true;
        if (fallback) fallback.hidden = false;
        if (status) status.textContent = chart.timeline ?
            'Interactive timeline unavailable. Selected sampling times remain in the table below.' :
            'Interactive plot unavailable. Open the values and diagnostics below for the selected designs.';
    }

    function renderChart(state, chart, chosen, version) {
        if (!chart.plot) return;
        // The server SVG contains every candidate. It must never stand in for
        // a selected-only graph while rendering is pending or unavailable.
        const values = chart.plot.querySelector('[data-design-plot-fallback]');
        if (values && !chart.timeline) values.textContent = 'Open the values and diagnostics below for selected-design summaries and calculation counts.';
        const current = () => !state.disposed && version === state.version;
        try {
            const {specification, message} = chart.timeline ? timelineFigure(chart, chosen) : figure(state, chart, chosen);
            if (chart.status) chart.status.textContent = message;
            if (!(chart.timeline ? chart.inspection : chart.base) || !specification ||
                    typeof window.DesignPlots?.update !== 'function') { fallback(chart); return; }
            Promise.resolve(window.DesignPlots.update(chart.plot, specification)).then(result => {
                if (current() && result?.ok === false) fallback(chart);
            }).catch(() => { if (current()) fallback(chart); });
        } catch (error) { if (current()) fallback(chart); }
    }

    function render(state) {
        const version = ++state.version, chosen = selection(state), count = chosen.selectedIds.length;
        state.controls.forEach(control => {
            const id = control.dataset.combinedInspectionSelect;
            control.checked = state.selected.has(id);
            control.disabled = !state.byId.has(id) || (!control.checked && count === maximum);
        });
        state.root.querySelectorAll('[data-combined-inspection-candidate]').forEach(element => {
            element.hidden = !state.selected.has(element.dataset.combinedInspectionCandidate);
        });
        state.root.querySelectorAll('[data-combined-inspection-swatch]').forEach(element => {
            const id = element.dataset.combinedInspectionSwatch;
            element.hidden = !state.selected.has(id);
            if (!element.hidden) element.style.setProperty('--schedule-color', chosen.colors[id]);
        });
        state.root.querySelectorAll('[data-combined-inspection-empty]').forEach(element => { element.hidden = count > 0; });
        const message = count ? count + ' of ' + maximum + ' designs selected.' +
            (count === maximum ? ' Deselect a design to choose another.' : '') :
            'No designs selected. Choose up to ' + maximum + ' in the comparison table.';
        state.statuses.forEach(element => { element.textContent = message; });
        state.clearButtons.forEach(button => { button.disabled = !count; });
        state.charts.forEach(chart => renderChart(state, chart, chosen, version));
        state.root.dispatchEvent(new CustomEvent('design-combined-selection-changed', {
            detail: chosen, bubbles: true,
        }));
    }

    function initialize(root) {
        if (states.has(root)) return;
        let overview;
        try { overview = JSON.parse(root.querySelector('[data-combined-comparison-data]')?.textContent || 'null'); }
        catch (error) { return; }
        const candidates = overview?.candidates;
        if (!Array.isArray(candidates) || !candidates.length ||
                candidates.some(candidate => typeof candidate?.id !== 'string') ||
                new Set(candidates.map(candidate => candidate.id)).size !== candidates.length) return;
        const all = hook => Array.from(root.querySelectorAll('[data-combined-inspection-' + hook + ']'));
        const controls = all('select');
        if (!controls.length) return;
        const first = candidates[0].id;
        const state = {root, candidates, controls, byId: new Map(candidates.map(candidate => [candidate.id, candidate])),
            selected: new Set([first]), colors: new Map([[first, palette[0]]]), version: 0, disposed: false,
            statuses: all('status'), clearButtons: all('clear'), charts: []};
        all('chart').forEach(element => {
            const plot = element.querySelector('[data-design-plot]');
            let base;
            try { base = JSON.parse(plot?.querySelector('[data-design-plot-spec]')?.textContent || 'null'); }
            catch (error) { base = null; }
            if (!Array.isArray(base?.data) || !base.layout) base = null;
            state.charts.push({plot, base, id: element.dataset.combinedInspectionChart,
                status: element.querySelector('[data-combined-inspection-chart-status]')});
        });
        all('timeline').forEach(element => {
            const side = element.dataset.combinedInspectionTimeline;
            if (!['in_vitro', 'in_vivo'].includes(side)) return;
            let inspection;
            try { inspection = JSON.parse(element.querySelector('[data-combined-timeline-data]')?.textContent || 'null'); }
            catch (error) { inspection = null; }
            if (inspection?.schema_version !== 1 || !Array.isArray(inspection.schedule_data?.schedules)) inspection = null;
            state.charts.push({timeline: true, inspection, side, id: 'timeline-' + side,
                plot: element.querySelector('[data-design-plot]'),
                status: element.querySelector('[data-combined-inspection-chart-status]')});
        });
        state.changed = event => {
            const control = event.target;
            if (!state.controls.includes(control)) return;
            const id = control.dataset.combinedInspectionSelect;
            if (!state.byId.has(id)) return;
            if (control.checked && !state.selected.has(id) && state.selected.size < maximum) {
                const used = new Set(selection(state).selectedIds.map(key => state.colors.get(key)));
                const previous = state.colors.get(id);
                state.colors.set(id, previous && !used.has(previous) ? previous : palette.find(color => !used.has(color)));
                state.selected.add(id);
            } else if (!control.checked) state.selected.delete(id);
            render(state);
        };
        state.clicked = event => {
            const clear = event.target.closest?.('[data-combined-inspection-clear]') || event.target;
            if (state.clearButtons.includes(clear)) { state.selected.clear(); render(state); }
        };
        root.addEventListener('change', state.changed);
        root.addEventListener('click', state.clicked);
        states.set(root, state);
        render(state);
    }

    window.DesignCombinedInspection = Object.freeze({
        initialize(container) { roots(container).forEach(initialize); },
        dispose(container) {
            roots(container).forEach(root => {
                const state = states.get(root);
                if (!state) return;
                state.disposed = true; state.version++;
                root.removeEventListener('change', state.changed);
                root.removeEventListener('click', state.clicked);
                for (const chart of state.charts) {
                    try { if (chart.plot) window.DesignPlots?.purge(chart.plot); } catch (error) { /* Results may already be detached. */ }
                }
                states.delete(root);
            });
        },
        getSelection(root) {
            const state = states.get(root);
            return state ? selection(state) : {selectedIds: [], colors: {}};
        },
    });
})();
