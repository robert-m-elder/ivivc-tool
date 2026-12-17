/* Shared rendering for numerical Plotly specifications in returned results. */
(() => {
    'use strict';
    if (window.DesignPlots) return;

    const states = new WeakMap();

    function figures(container) {
        if (!container) return [];
        const found = Array.from(container.querySelectorAll('[data-design-plot]'));
        if (container.matches && container.matches('[data-design-plot]')) found.unshift(container);
        return found;
    }

    function visible(target) {
        for (let node = target; node; node = node.parentElement) if (node.hidden) return false;
        return !target.getClientRects || target.getClientRects().length > 0;
    }

    function clear(state) {
        if (state.legendListener) {
            state.target?.removeListener?.('plotly_afterplot', state.legendListener);
            state.legendListener = null;
        }
        state.legendLayout = null;
        state.legendDirty = false;
        if (state.started) {
            try { state.plotly.purge(state.target); } catch (error) { /* Results may already be removed. */ }
        }
        if (state.target?.style) state.target.style.height = state.originalHeight;
    }

    function fallback(state) {
        if (state.target) state.target.hidden = true;
        if (state.fallback) state.fallback.hidden = false;
        if (state.status) state.status.textContent = 'Interactive plot unavailable. The accompanying numerical results remain available.';
    }

    function resizeFigure(state) {
        if (state.disposed || !state.rendered || !visible(state.target)) return;
        try {
            // A view may become hidden again before Plotly finishes resizing.
            Promise.resolve(state.plotly.Plots.resize(state.target)).then(() => requestLegendFit(state)).catch(() => {});
        } catch (error) { /* A failed resize must not change a successful calculation. */ }
    }

    async function fitLegend(state) {
        const sizing = state.legendLayout;
        if (!sizing || !state.rendered || !visible(state.target) || typeof state.plotly.relayout !== 'function') return;
        const content = state.target.querySelector('.legend .scrollbox');
        if (!content || typeof content.getBBox !== 'function') return;
        const bounds = content.getBBox();
        if (!Number.isFinite(bounds.height) || bounds.height <= 0) return;
        const bottom = Math.max(sizing.minimum_bottom, Math.ceil(sizing.gap + bounds.height + sizing.padding));
        const height = sizing.top + sizing.plot_height + bottom;
        if (bottom === sizing.bottom && height === sizing.height) return;
        const original = state.target.style?.height;
        state.fittingLegend = true;
        try {
            if (state.target.style) state.target.style.height = height + 'px';
            // Layout-only changes preserve zoom, trace visibility, and grouped
            // legend controls. The scrollbox measures all rows even if clipped.
            await state.plotly.relayout(state.target, {'margin.b': bottom, height});
            if (state.disposed || state.target.isConnected === false) clear(state);
            else { sizing.bottom = bottom; sizing.height = height; }
        } catch (error) {
            // Optional spacing must not invalidate a successfully rendered plot.
            if (!state.disposed && state.target.style) state.target.style.height = original;
        } finally {
            state.fittingLegend = false;
        }
    }

    function requestLegendFit(state) {
        if (state.legendLayout && state.rendered && !state.disposed && !state.fittingLegend && visible(state.target)) {
            enqueue(state, null, true);
        }
    }

    function watchLegend(state) {
        if (state.legendListener || typeof state.target.on !== 'function') return;
        state.legendListener = () => requestLegendFit(state);
        state.target.on('plotly_afterplot', state.legendListener);
    }

    function stateFor(wrapper) {
        const previous = states.get(wrapper);
        if (previous && !previous.disposed) return previous;
        const target = wrapper.querySelector('[data-design-plot-target]');
        const state = {
            target, originalHeight: target?.style?.height || '',
            fallback: wrapper.querySelector('[data-design-plot-fallback]'),
            status: wrapper.querySelector('[data-design-plot-status]'),
            plotly: window.Plotly, started: false, rendered: false, disposed: false,
            draining: false, pending: null, ready: Promise.resolve(),
            renderKey: null, outcome: {ok: false},
            legendLayout: null, legendListener: null, legendDirty: false, fittingLegend: false,
            // A wrapper can be intentionally reused after purge. Let a prior
            // in-flight render finish its cleanup before touching its target.
            predecessor: previous && previous.draining ? previous.ready : null,
        };
        // Native toggle events do not bubble. Listen on each enclosing details
        // element, including nested source sections, and release them on purge.
        state.details = [];
        state.expanded = event => { if (event.target.open) resizeFigure(state); };
        for (let node = wrapper.parentElement; node; node = node.parentElement) {
            if (node.tagName === 'DETAILS') {
                node.addEventListener('toggle', state.expanded);
                state.details.push(node);
            }
        }
        states.set(wrapper, state);
        return state;
    }

    function enqueue(state, spec, legendOnly = false) {
        if (legendOnly) state.legendDirty = true;
        else state.pending = {spec};
        if (state.draining) return state.ready;
        state.draining = true;
        state.ready = Promise.resolve().then(async () => {
            try {
                if (state.predecessor) await state.predecessor;
                state.predecessor = null;
                while (!state.disposed && (state.pending || state.legendDirty)) {
                    if (!state.pending) {
                        state.legendDirty = false;
                        try { await fitLegend(state); } catch (error) { /* Retain conservative spacing if measurement fails. */ }
                        if (state.disposed) return {ok: false, disposed: true};
                        continue;
                    }
                    const next = state.pending;
                    state.pending = null;
                    state.legendDirty = false;
                    try {
                        const figure = next.spec;
                        const plotly = window.Plotly;
                        if (!state.target || !plotly || typeof plotly.react !== 'function' ||
                                !figure || !Array.isArray(figure.data) || !figure.layout ||
                                typeof figure.layout !== 'object' || Array.isArray(figure.layout)) throw new Error('Unavailable plot specification.');
                        state.plotly = plotly;
                        // A performance measure can change trace counts, units,
                        // ranges, and legend state. Start that view on a clean
                        // graph rather than diffing it against the prior measure.
                        const fresh = typeof figure.render_key === 'string' &&
                            figure.render_key !== state.renderKey;
                        if (fresh && state.started) {
                            clear(state);
                            state.started = false;
                        }
                        state.rendered = false;
                        if (state.fallback) state.fallback.hidden = false;
                        if (state.status) state.status.textContent = 'Preparing interactive plot.';
                        // Plotly needs a layout box even when the workspace
                        // containing this result will be shown just afterward.
                        state.target.hidden = false;
                        // Responsive Plotly reads the host box on resize. An
                        // auto-height host can otherwise grow from its own
                        // legend contents instead of retaining the figure size.
                        const height = figure.layout.height;
                        if (state.target.style) state.target.style.height =
                            typeof height === 'number' && Number.isFinite(height) && height > 0 ?
                                height + 'px' : state.originalHeight;
                        state.started = true;
                        const draw = fresh && typeof plotly.newPlot === 'function' ?
                            plotly.newPlot : plotly.react;
                        await draw.call(plotly, state.target, figure.data, {
                            ...figure.layout,
                            uirevision: figure.layout.uirevision ?? (state.target.id || 'design-plot'),
                        }, {
                            responsive: true, displaylogo: false, scrollZoom: false,
                            // Preserve the current figure's proportions and
                            // legend space; export each dimension at 3x size.
                            toImageButtonOptions: {format: 'png', filename: state.target.id || 'study-design-plot',
                                width: null, height: null, scale: 3},
                        });
                        if (state.disposed || state.target.isConnected === false) {
                            clear(state);
                            return {ok: false, disposed: true};
                        }
                        state.renderKey = typeof figure.render_key === 'string' ? figure.render_key : null;
                        // A more recent selection may arrive while react is
                        // pending. Render only its latest spec next, without
                        // marking the superseded frame as ready.
                        if (state.pending) continue;
                        state.rendered = true;
                        const sizing = figure.fit_legend;
                        state.legendLayout = sizing && ['plot_height', 'gap', 'padding', 'minimum_bottom'].every(key =>
                            Number.isFinite(sizing[key]) && sizing[key] >= 0) && sizing.plot_height > 0 ?
                            {...sizing, top: figure.layout.margin?.t || 0,
                                bottom: figure.layout.margin?.b || 0, height: figure.layout.height} : null;
                        if (state.legendLayout) {
                            watchLegend(state);
                            state.legendDirty = true;
                        }
                        state.outcome = {ok: true, empty: Boolean(figure.empty_message)};
                        if (state.fallback) state.fallback.hidden = true;
                        if (state.status) state.status.textContent = figure.empty_message || '';
                        resizeFigure(state);
                    } catch (error) {
                        clear(state);
                        state.started = false;
                        state.rendered = false;
                        state.renderKey = null;
                        state.outcome = {ok: false, error};
                        if (typeof console !== 'undefined' && typeof console.warn === 'function') {
                            console.warn('Study-design plot could not render', {
                                plot: state.target && state.target.id,
                                view: next.spec && next.spec.render_key,
                            }, error);
                        }
                        if (!state.disposed && !state.pending) fallback(state);
                    }
                }
            } finally {
                state.draining = false;
            }
            return state.outcome;
        });
        return state.ready;
    }

    function initializeFigure(wrapper) {
        const previous = states.get(wrapper);
        if (previous && !previous.disposed) return previous.ready;
        const state = stateFor(wrapper);
        let spec = null;
        try {
            const encoded = wrapper.querySelector('[data-design-plot-spec]');
            spec = JSON.parse(encoded ? encoded.textContent : 'null');
        } catch (error) { /* Invalid specs use the ordinary numerical fallback. */ }
        return enqueue(state, spec);
    }

    window.DesignPlots = Object.freeze({
        initialize(container) {
            return Promise.all(figures(container).map(initializeFigure));
        },
        update(wrapper, spec) {
            if (!wrapper || typeof wrapper.querySelector !== 'function') return Promise.resolve();
            return enqueue(stateFor(wrapper), spec);
        },
        purge(container) {
            figures(container).forEach(wrapper => {
                const state = states.get(wrapper);
                if (!state || state.disposed) return;
                state.disposed = true;
                state.pending = null;
                state.details.forEach(node => node.removeEventListener('toggle', state.expanded));
                clear(state);
            });
        },
        resize(container) {
            figures(container).forEach(wrapper => {
                const state = states.get(wrapper);
                if (state) resizeFigure(state);
            });
        },
    });
})();
