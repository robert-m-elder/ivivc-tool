/* Inspect retained Combined results; selection never changes a calculation. */
(() => {
    'use strict';
    if (window.DesignCombinedInspection) return;

    const states = new WeakMap();
    const palette = ['#24535c', '#b34f00', '#7550a2'];
    const maximum = 3;
    const finite = value => typeof value === 'number' && Number.isFinite(value);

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
        for (const trace of chart.base?.data || []) {
            const id = trace.meta?.candidate_id;
            if (trace.meta?.role === 'reference' && chosen.selectedIds.length) data.push({...trace});
            else if (trace.meta?.role === 'candidate' && state.selected.has(id)) {
                const color = chosen.colors[id];
                data.push({...trace, uid: id, legendgroup: id,
                    line: {...trace.line, color}, marker: {...trace.marker, color}});
            }
        }
        const available = new Set(data.filter(trace => trace.meta?.role === 'candidate' && hasPoints(trace))
            .map(trace => trace.meta.candidate_id)).size;
        const reference = data.some(trace => trace.meta?.role === 'reference' && hasPoints(trace));
        const message = !chosen.selectedIds.length ? 'Choose up to three designs in All candidate designs.' :
            available ? available + ' of ' + chosen.selectedIds.length + ' selected designs have a usable curve in this view. Read their calculation counts below.' :
                reference ? 'No selected recovered curve is available. Only the central generating reference is shown; it is an assumption, not a recovered fit.' :
                    'No estimates are available for the selected designs in this view. Their calculation counts and diagnostics remain available.';
        const key = 'combined-inspection-' + chart.id + '-' + chosen.selectedIds.map(id => id + chosen.colors[id]).join('-');
        const specification = {data, render_key: key,
            layout: {...chart.base?.layout, uirevision: key}};
        if (!data.some(hasPoints)) {
            specification.empty_message = message;
            specification.layout.annotations = [{xref: 'paper', yref: 'paper', x: .5, y: .5,
                text: chosen.selectedIds.length ? 'No available estimates for the selected designs.' : 'Choose designs to inspect.',
                showarrow: false}];
        }
        return {specification, message};
    }

    function fallback(chart) {
        if (!chart.plot) return;
        const target = chart.plot.querySelector('[data-design-plot-target]');
        const fallback = chart.plot.querySelector('[data-design-plot-fallback]');
        const status = chart.plot.querySelector('[data-design-plot-status]');
        if (target) target.hidden = true;
        if (fallback) fallback.hidden = false;
        if (status) status.textContent = 'Interactive plot unavailable. Selected candidate summaries and calculation details remain below.';
    }

    function renderChart(state, chart, chosen, version) {
        const {specification, message} = figure(state, chart, chosen);
        if (chart.status) chart.status.textContent = message;
        if (!chart.plot) return;
        // The server SVG contains every candidate. It must never stand in for
        // a selected-only graph while rendering is pending or unavailable.
        const values = chart.plot.querySelector('[data-design-plot-fallback]');
        if (values) values.textContent = 'Selected candidate summaries and calculation details are provided below.';
        if (!chart.base || typeof window.DesignPlots?.update !== 'function') {
            fallback(chart);
            return;
        }
        const current = () => !state.disposed && version === state.version;
        try {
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
        const names = state.candidates.filter(candidate => state.selected.has(candidate.id))
            .map(candidate => candidate.name + (candidate.simulated ? '' : ' (not simulated)'));
        const message = count ? count + ' of ' + maximum + ' designs selected: ' + names.join('; ') + '.' +
            (count === maximum ? ' Deselect a design to choose another.' : '') :
            'No designs selected. Choose up to three in All candidate designs.';
        state.statuses.forEach(element => { element.textContent = message; });
        state.clearButtons.forEach(button => { button.disabled = !count; });
        state.charts.forEach(chart => renderChart(state, chart, chosen, version));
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
            statuses: all('status'), clearButtons: all('clear'), chooseButtons: all('choose'), charts: []};
        all('chart').forEach(element => {
            const plot = element.querySelector('[data-design-plot]');
            let base;
            try { base = JSON.parse(plot?.querySelector('[data-design-plot-spec]')?.textContent || 'null'); }
            catch (error) { base = null; }
            if (!Array.isArray(base?.data) || !base.layout) base = null;
            state.charts.push({plot, base, id: element.dataset.combinedInspectionChart,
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
            const choose = event.target.closest?.('[data-combined-inspection-choose]') || event.target;
            if (state.clearButtons.includes(clear)) { state.selected.clear(); render(state); }
            if (state.chooseButtons.includes(choose)) {
                const table = root.querySelector('[data-combined-all-designs]');
                if (table) { table.open = true; table.scrollIntoView?.({block: 'start'}); }
                state.controls.find(control => !control.disabled)?.focus?.();
            }
        };
        state.chooseButtons.forEach(button => { button.disabled = false; });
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
