/* Optional MathJax rendering for model definitions in returned design results. */
(() => {
    'use strict';
    if (window.DesignModelEquations) return;
    // This local helper loads before the optional asynchronous CDN script.
    // Keep MathJax from scanning/replacing result content independently.
    if (!window.MathJax) window.MathJax = {startup: {typeset: false}};

    const states = new WeakMap();
    let queue = Promise.resolve();

    function blocks(container) {
        if (!container || typeof container.querySelectorAll !== 'function') return [];
        const found = Array.from(container.querySelectorAll('[data-design-model-equations]'));
        if (container.matches?.('[data-design-model-equations]')) found.unshift(container);
        return found;
    }

    function current(state) {
        return !state.disposed && states.get(state.block) === state && state.block.isConnected !== false;
    }

    function fallback(state) {
        state.equations.forEach(({element}) => { element.hidden = true; });
        state.fallbacks.forEach(element => { element.hidden = false; });
    }

    function unlisten(state) {
        state.script?.removeEventListener('load', state.loaded);
        state.script = null;
    }

    function stylesheet(mathjax) {
        // String conversion does not update the document's CHTML stylesheet.
        // Refresh it after conversion so it includes all symbols used so far.
        const sheet = mathjax.chtmlStylesheet();
        if (!sheet || sheet.nodeType !== 1 || !document.head) throw new Error('Unavailable equation styles.');
        const previous = document.getElementById('MJX-CHTML-styles');
        if (previous && previous !== sheet) previous.replaceWith(sheet);
        else if (!previous) document.head.appendChild(sheet);
    }

    function render(state) {
        if (!current(state) || state.rendered) return Promise.resolve();
        if (state.pending) return state.pending;
        const mathjax = window.MathJax;
        if (!mathjax || (!mathjax.startup?.promise && typeof mathjax.tex2chtmlPromise !== 'function')) {
            return Promise.resolve();
        }
        // MathJax 3 conversions share parser/output state. Serialize them, but
        // convert detached nodes so a disposed result can never alter its replacement.
        const job = queue.then(async () => {
            try {
                if (!current(state)) return;
                if (mathjax.startup?.promise) await mathjax.startup.promise;
                if (!current(state) || typeof mathjax.tex2chtmlPromise !== 'function' ||
                        typeof mathjax.chtmlStylesheet !== 'function' || !state.equations.length) return;
                const rendered = [];
                for (const {tex} of state.equations) {
                    const element = await mathjax.tex2chtmlPromise(tex, {display: true});
                    if (!current(state)) return;
                    if (!element || element.nodeType !== 1) throw new Error('Unavailable model equation.');
                    rendered.push(element);
                }
                stylesheet(mathjax);
                state.equations.forEach(({element}, index) => {
                    element.replaceChildren(rendered[index]);
                    element.hidden = false;
                });
                state.fallbacks.forEach(element => { element.hidden = true; });
                state.rendered = true;
                unlisten(state);
            } catch (error) {
                // Equations are supplementary. Model names, keys, and readable
                // definitions must survive a blocked CDN or rejected conversion.
                if (current(state)) fallback(state);
            }
        });
        queue = job.catch(() => {});
        state.pending = queue.finally(() => { state.pending = null; });
        return state.pending;
    }

    function initialize(block) {
        let state = states.get(block);
        if (!state) {
            state = {
                block, disposed: false, rendered: false, pending: null,
                equations: Array.from(block.querySelectorAll('[data-design-model-equation]'))
                    .map(element => ({element, tex: element.textContent.trim()})).filter(row => row.tex),
                fallbacks: Array.from(block.querySelectorAll('[data-design-model-fallback]')),
                script: null,
            };
            states.set(block, state);
            fallback(state);
            state.loaded = () => { if (current(state)) render(state); };
        }
        if (!state.rendered && !state.script) {
            state.script = document.getElementById('design-mathjax-script');
            state.script?.addEventListener('load', state.loaded);
        }
        return render(state);
    }

    window.DesignModelEquations = Object.freeze({
        initialize(container) { return Promise.all(blocks(container).map(initialize)); },
        dispose(container) {
            blocks(container).forEach(block => {
                const state = states.get(block);
                if (!state) return;
                state.disposed = true;
                unlisten(state);
                state.equations.forEach(({element, tex}) => { element.textContent = tex; });
                fallback(state);
                states.delete(block);
            });
        },
    });
})();
