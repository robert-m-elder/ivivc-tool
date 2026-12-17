'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

const source = fs.readFileSync(path.join(__dirname, '../static/js/design-plots.js'), 'utf8');
const plain = value => JSON.parse(JSON.stringify(value));

function fixture({missing = false, react, resize, resizeEvent = true, relayout, legendHeight = null, nested = false} = {}) {
    class Element {
        constructor(attributes = {}) {
            this.attributes = attributes;
            this.children = [];
            this.parentElement = null;
            this.hidden = false;
            this.textContent = '';
            this.style = {height: '', width: ''};
            this.tagName = 'DIV'; this.open = false; this.listeners = {};
            this.plotEvents = {};
        }
        get id() { return this.attributes.id || ''; }
        get isConnected() {
            for (let node = this; node; node = node.parentElement) if (node === root) return true;
            return false;
        }
        append(child) { child.parentElement = this; this.children.push(child); return child; }
        matches(selector) { return this.attributes[selector.slice(1, -1)] !== undefined; }
        querySelectorAll(selector) {
            const found = [];
            const visit = node => node.children.forEach(child => {
                if (child.matches(selector)) found.push(child);
                visit(child);
            });
            visit(this);
            return found;
        }
        querySelector(selector) {
            if (selector === '.legend .scrollbox') return legendHeight === null ? null :
                {getBBox: () => ({height: typeof legendHeight === 'function' ? legendHeight(this) : legendHeight})};
            return this.querySelectorAll(selector)[0] || null;
        }
        on(type, listener) { (this.plotEvents[type] ||= new Set()).add(listener); }
        removeListener(type, listener) { this.plotEvents[type]?.delete(listener); }
        emitPlotly(type) { for (const listener of this.plotEvents[type] || []) listener(); }
        addEventListener(type, listener) { (this.listeners[type] ||= new Set()).add(listener); }
        removeEventListener(type, listener) { this.listeners[type]?.delete(listener); }
        toggle(open) { this.open = open; for (const listener of this.listeners.toggle || []) listener({target: this}); }
        getClientRects() {
            for (let node = this; node; node = node.parentElement)
                if (node.hidden || (node.tagName === 'DETAILS' && !node.open)) return [];
            return this.isConnected ? [{}] : [];
        }
    }
    const root = new Element();
    const outer = root.append(new Element()), inner = outer.append(new Element());
    if (nested) outer.tagName = inner.tagName = 'DETAILS';
    const wrapper = inner.append(new Element({'data-design-plot': ''}));
    const target = wrapper.append(new Element({'data-design-plot-target': '', id: 'reference-plot'}));
    target.hidden = true;
    const spec = wrapper.append(new Element({'data-design-plot-spec': ''}));
    spec.textContent = JSON.stringify({
        data: [{x: [0, 1, 2], y: [1, null, .5], name: 'Reference'}],
        layout: {title: {text: 'Reference'}, uirevision: 'reference'},
    });
    const fallback = wrapper.append(new Element({'data-design-plot-fallback': ''}));
    const status = wrapper.append(new Element({'data-design-plot-status': ''}));
    const calls = {react: [], purge: [], resize: [], relayout: []};
    const Plotly = {
        react(...args) { calls.react.push(args); return react ? react(...args) : Promise.resolve(); },
        purge(element) { calls.purge.push(element); },
        relayout(element, update) {
            calls.relayout.push({element, update: plain(update)});
            return Promise.resolve(relayout ? relayout(element, update) : undefined).then(() => element.emitPlotly('plotly_afterplot'));
        },
        Plots: {resize(element) {
            calls.resize.push(element);
            return Promise.resolve(resize ? resize(element) : undefined).then(() => {
                if (resizeEvent) element.emitPlotly('plotly_afterplot');
            });
        }},
    };
    const window = missing ? {} : {Plotly};
    vm.runInNewContext(source, {window});
    return {root, wrapper, target, spec, fallback, status, calls, window, outer, inner, api: window.DesignPlots};
}

test('initialization renders finite numerical data once and uses shared interactive settings', async () => {
    const f = fixture();
    await Promise.all([f.api.initialize(f.root), f.api.initialize(f.wrapper)]);
    assert.equal(f.calls.react.length, 1);
    const [target, data, layout, config] = f.calls.react[0];
    assert.equal(target, f.target);
    assert.deepEqual(plain(data[0].y), [1, null, .5]);
    assert.equal(layout.uirevision, 'reference');
    assert.equal(config.responsive, true);
    assert.equal(config.scrollZoom, false);
    assert.equal(config.displaylogo, false);
    assert.deepEqual(plain(config.toImageButtonOptions), {
        format: 'png', filename: 'reference-plot', width: null, height: null, scale: 3,
    });
    assert.equal(f.target.hidden, false);
    assert.equal(f.fallback.hidden, true);
    assert.equal(f.status.textContent, '');
});

test('a failed CDN load preserves static output and does not reject the result request', async () => {
    const f = fixture({missing: true});
    await f.api.initialize(f.root);
    assert.equal(f.calls.react.length, 0);
    assert.equal(f.target.hidden, true);
    assert.equal(f.fallback.hidden, false);
    assert.match(f.status.textContent, /accompanying numerical results remain available/);
});

test('malformed or incomplete figure data falls back without executing payload text', async () => {
    for (const encoded of ['window.injected = true', '{}', '{"data": [], "layout": []}']) {
        const f = fixture();
        f.spec.textContent = encoded;
        await f.api.initialize(f.wrapper);
        assert.equal(f.calls.react.length, 0);
        assert.equal(f.window.injected, undefined);
        assert.equal(f.fallback.hidden, false);
        assert.equal(f.target.hidden, true);
    }
});

test('a rejected render is purged and leaves the numerical/static result available', async () => {
    const f = fixture({react: () => Promise.reject(new Error('Plotly render failed'))});
    await f.api.initialize(f.root);
    assert.equal(f.calls.purge.length, 1);
    assert.equal(f.calls.purge[0], f.target);
    assert.equal(f.fallback.hidden, false);
    assert.equal(f.target.hidden, true);
    assert.match(f.status.textContent, /Interactive plot unavailable/);
});

test('plots rendered in a hidden workspace resize when its result view becomes visible', async () => {
    const f = fixture();
    f.root.hidden = true;
    await f.api.initialize(f.root);
    assert.equal(f.calls.react.length, 1);
    assert.equal(f.calls.resize.length, 0);
    f.root.hidden = false;
    f.api.resize(f.root);
    assert.deepEqual(f.calls.resize, [f.target]);
    assert.equal(f.calls.react.length, 1, 'Resizing must retain the plot and its zoom/legend state.');
});

test('a view opened before a pending render resolves is resized after completion', async () => {
    let resolve;
    const f = fixture({react: () => new Promise(done => { resolve = done; })});
    f.root.hidden = true;
    const ready = f.api.initialize(f.root);
    await Promise.resolve();
    f.root.hidden = false;
    f.api.resize(f.root);
    assert.equal(f.calls.resize.length, 0);
    resolve();
    await ready;
    assert.deepEqual(f.calls.resize, [f.target]);
});

test('removing pending results purges resources and does not apply a late successful plot', async () => {
    let resolve;
    const f = fixture({react: () => new Promise(done => { resolve = done; })});
    const ready = f.api.initialize(f.root);
    await Promise.resolve();
    f.api.purge(f.root);
    const pendingStatus = f.status.textContent;
    f.root.children = [];
    f.wrapper.parentElement = null;
    resolve();
    await ready;
    assert.equal(f.status.textContent, pendingStatus);
    assert.equal(f.fallback.hidden, false);
    assert.equal(f.calls.resize.length, 0);
    assert.equal(f.calls.purge.length, 2, 'Clean up both the partial and late completed render.');
});

test('purging before rendering starts prevents the obsolete result from drawing', async () => {
    const f = fixture();
    const ready = f.api.initialize(f.root);
    f.api.purge(f.root);
    await ready;
    assert.equal(f.calls.react.length, 0);
});

test('purging a completed plot supports a fresh render without retaining old UI state', async () => {
    const f = fixture();
    await f.api.initialize(f.root);
    f.api.purge(f.root);
    assert.deepEqual(f.calls.purge, [f.target]);
    f.spec.textContent = JSON.stringify({data: [], layout: {uirevision: 'new-result'}});
    await f.api.initialize(f.root);
    assert.equal(f.calls.react.length, 2);
    assert.equal(f.calls.react[1][2].uirevision, 'new-result');
});

test('missing optional containers and rejected resizes leave the successful chart intact', async () => {
    const f = fixture({resize: () => Promise.reject(new Error('View resized again'))});
    await f.api.initialize(null);
    await f.api.initialize(f.root);
    f.api.resize(f.wrapper);
    await Promise.resolve();
    assert.equal(f.target.hidden, false);
    assert.equal(f.fallback.hidden, true);
    assert.equal(f.calls.react.length, 1);
    f.api.purge(null);
    f.api.resize(null);
});

function updatedSpec(label) {
    return {data: [{x: [0, 1], y: [1, 2], name: label}],
        layout: {title: {text: label}, uirevision: 'selection-view'}};
}

test('explicit figure heights reserve the responsive host box through width changes and expansion', async () => {
    const measurements = [];
    const f = fixture({nested: true,
        react(target, data, layout) {
            assert.equal(target.style.height, layout.height + 'px', 'Reserve space before Plotly draws.');
        },
        resize(target) { measurements.push({height: target.style.height, width: target.clientWidth}); },
    });
    f.target.style.width = '100%';
    f.spec.textContent = JSON.stringify({...updatedSpec('Selected recovery curves'), layout: {height: 640}});
    await f.api.initialize(f.root);
    assert.equal(f.target.style.height, '640px');
    assert.equal(measurements.length, 0, 'A closed section must not be resized.');
    f.target.clientWidth = 900;
    f.outer.toggle(true); f.inner.toggle(true);
    for (const width of [380, 1100, 600]) {
        f.target.clientWidth = width;
        f.api.resize(f.root);
    }
    assert.deepEqual(measurements, [900, 380, 1100, 600].map(width => ({height: '640px', width})));
    assert.equal(f.target.style.width, '100%', 'Width stays responsive.');
    assert.equal(f.calls.react.length, 1, 'Resizing retains zoom and grouped legend state without replotting.');
    assert.equal(f.calls.purge.length, 0);
});

test('updated figures replace the reserved height and unsized figures restore the original host style', async () => {
    const f = fixture();
    f.target.style.height = '50vh';
    const sized = height => ({...updatedSpec('Recovery curves'), layout: {height}});
    await f.api.update(f.wrapper, {...sized(640), render_key: 'first-selection'});
    assert.equal(f.target.style.height, '640px');
    await f.api.update(f.wrapper, {...sized(820), render_key: 'more-designs'});
    assert.equal(f.calls.purge.length, 1, 'A fresh view can clear the graph without losing its new size.');
    assert.equal(f.target.style.height, '820px');
    await f.api.update(f.wrapper, updatedSpec('Unspecified height'));
    assert.equal(f.target.style.height, '50vh');
    for (const height of [0, -10, NaN, Infinity, '600']) {
        await f.api.update(f.wrapper, sized(height));
        assert.equal(f.target.style.height, '50vh', 'Only finite positive numerical heights reserve pixels.');
    }
});

test('failed renders and purged figures release the reserved host height', async () => {
    let fail = false;
    const f = fixture({react: () => fail ? Promise.reject(new Error('Unavailable recovery plot')) : Promise.resolve()});
    f.target.style.height = '45vh';
    const spec = {...updatedSpec('Recovery curves'), layout: {height: 700}};
    await f.api.update(f.wrapper, spec);
    assert.equal(f.target.style.height, '700px');
    fail = true;
    await f.api.update(f.wrapper, spec);
    assert.equal(f.target.style.height, '45vh');
    assert.equal(f.target.hidden, true);
    assert.equal(f.fallback.hidden, false);
    fail = false;
    await f.api.update(f.wrapper, spec);
    assert.equal(f.target.style.height, '700px');
    f.api.purge(f.root);
    assert.equal(f.target.style.height, '45vh');
    await f.api.update(f.wrapper, updatedSpec('Reused wrapper'));
    assert.equal(f.target.style.height, '45vh', 'Reuse starts with the original dimensions.');
});

test('late completion after disposal restores the original height before reusing the target', async () => {
    const releases = [];
    const f = fixture({react: () => new Promise(resolve => releases.push(resolve))});
    f.target.style.height = '40vh';
    const first = f.api.update(f.wrapper, {...updatedSpec('Obsolete'), layout: {height: 680}});
    await Promise.resolve();
    assert.equal(f.target.style.height, '680px');
    f.api.purge(f.root);
    assert.equal(f.target.style.height, '40vh');
    const reused = f.api.update(f.wrapper, {...updatedSpec('Current'), layout: {height: 790}});
    f.target.style.height = '680px'; // An in-flight draw may finish after purge.
    releases[0]();
    await first;
    await Promise.resolve();
    assert.equal(f.calls.react.length, 2);
    assert.equal(f.target.style.height, '790px');
    releases[1]();
    await reused;
    f.api.purge(f.root);
    assert.equal(f.target.style.height, '40vh');
});

test('plot status reports pending and empty views, then clears when estimates return', async () => {
    let release;
    const f = fixture({react: () => new Promise(resolve => { release = resolve; })});
    const empty = {...updatedSpec('Empty'), data: [], empty_message: 'No estimates are available.'};
    const pending = f.api.update(f.wrapper, empty);
    await Promise.resolve();
    assert.ok(f.status.textContent.trim());
    assert.equal(f.fallback.hidden, false);
    release();
    assert.deepEqual(plain(await pending), {ok: true, empty: true});
    assert.equal(f.status.textContent, empty.empty_message);

    const recovered = f.api.update(f.wrapper, updatedSpec('Available'));
    await Promise.resolve();
    assert.ok(f.status.textContent.trim());
    release();
    assert.deepEqual(plain(await recovered), {ok: true, empty: false});
    assert.equal(f.target.hidden, false);
    assert.equal(f.fallback.hidden, true);
    assert.equal(f.status.textContent, '');
});

test('a supplied update can initialize a figure and later updates preserve shared configuration', async () => {
    const f = fixture();
    f.spec.textContent = 'This script is not the requested figure.';
    await f.api.update(f.wrapper, updatedSpec('First selection'));
    await f.api.update(f.wrapper, updatedSpec('Second selection'));
    await f.api.initialize(f.root);
    assert.equal(f.calls.react.length, 2);
    assert.equal(f.calls.react[1][1][0].name, 'Second selection');
    assert.equal(f.calls.react[1][2].uirevision, 'selection-view');
    assert.deepEqual(plain(f.calls.react[1][3].toImageButtonOptions), {
        format: 'png', filename: 'reference-plot', width: null, height: null, scale: 3,
    });
    assert.equal(f.fallback.hidden, true);
});

test('rapid selection changes before rendering coalesce into the latest supplied figure', async () => {
    const f = fixture();
    await Promise.all([
        f.api.initialize(f.root),
        f.api.update(f.wrapper, updatedSpec('Superseded')),
        f.api.update(f.wrapper, updatedSpec('Current selection')),
    ]);
    assert.equal(f.calls.react.length, 1);
    assert.equal(f.calls.react[0][1][0].name, 'Current selection');
});

test('selection updates wait for an in-flight render and skip obsolete queued figures', async () => {
    const releases = [];
    let active = 0;
    let maximumActive = 0;
    const f = fixture({react: () => {
        active += 1;
        maximumActive = Math.max(maximumActive, active);
        return new Promise(resolve => releases.push(() => { active -= 1; resolve(); }));
    }});
    const initial = f.api.initialize(f.root);
    await Promise.resolve();
    const superseded = f.api.update(f.wrapper, updatedSpec('Superseded'));
    let finished = false;
    const current = f.api.update(f.wrapper, updatedSpec('Latest')).then(() => { finished = true; });
    assert.equal(f.calls.react.length, 1);
    releases[0]();
    await new Promise(resolve => setImmediate(resolve));
    assert.equal(f.calls.react.length, 2);
    assert.equal(f.calls.react[1][1][0].name, 'Latest');
    assert.equal(f.fallback.hidden, false, 'A superseded frame must not hide the numerical fallback.');
    assert.equal(finished, false);
    releases[1]();
    await Promise.all([initial, superseded, current]);
    assert.equal(maximumActive, 1);
    assert.equal(finished, true);
    assert.equal(f.fallback.hidden, true);
});

test('an invalid update uses the numerical fallback and a subsequent valid update can recover', async () => {
    const f = fixture();
    await f.api.initialize(f.root);
    await f.api.update(f.wrapper, {data: [], layout: []});
    assert.equal(f.calls.react.length, 1);
    assert.equal(f.calls.purge.length, 1);
    assert.equal(f.target.hidden, true);
    assert.equal(f.fallback.hidden, false);
    await f.api.update(f.wrapper, updatedSpec('Recovered'));
    assert.equal(f.calls.react.length, 2);
    assert.equal(f.target.hidden, false);
    assert.equal(f.fallback.hidden, true);
});

test('a rejected update resolves without losing the fallback and a later update can recover', async () => {
    let fail = false;
    const f = fixture({react: () => fail ? Promise.reject(new Error('Selection render failed')) : Promise.resolve()});
    await f.api.initialize(f.root);
    fail = true;
    await f.api.update(f.wrapper, updatedSpec('Failure'));
    assert.equal(f.calls.purge.length, 1);
    assert.equal(f.fallback.hidden, false);
    assert.equal(f.target.hidden, true);
    fail = false;
    await f.api.update(f.wrapper, updatedSpec('Recovered'));
    assert.equal(f.calls.react.length, 3);
    assert.equal(f.target.hidden, false);
    assert.equal(f.fallback.hidden, true);
});

test('purging an in-flight plot discards its queued updates without applying late status changes', async () => {
    let release;
    const f = fixture({react: () => new Promise(resolve => { release = resolve; })});
    const initial = f.api.initialize(f.root);
    await Promise.resolve();
    const queued = f.api.update(f.wrapper, updatedSpec('Obsolete'));
    f.api.purge(f.root);
    const status = f.status.textContent;
    release();
    await Promise.all([initial, queued]);
    assert.equal(f.calls.react.length, 1);
    assert.equal(f.status.textContent, status);
    assert.equal(f.calls.resize.length, 0);
});

test('intentional reuse after purge waits for the old target render to finish cleanup', async () => {
    const releases = [];
    const f = fixture({react: () => new Promise(resolve => releases.push(resolve))});
    const initial = f.api.initialize(f.root);
    await Promise.resolve();
    f.api.purge(f.root);
    const reused = f.api.update(f.wrapper, updatedSpec('New selection'));
    await Promise.resolve();
    assert.equal(f.calls.react.length, 1, 'The reused target must not receive overlapping react calls.');
    releases[0]();
    await initial;
    await Promise.resolve();
    assert.equal(f.calls.react.length, 2);
    assert.equal(f.calls.react[1][1][0].name, 'New selection');
    releases[1]();
    await reused;
    assert.equal(f.fallback.hidden, true);
});

test('missing update targets or an unavailable CDN resolve safely with numerical output retained', async () => {
    const f = fixture({missing: true});
    await f.api.update(null, updatedSpec('No target'));
    await f.api.update({}, updatedSpec('No target'));
    await f.api.update(f.wrapper, updatedSpec('No CDN'));
    assert.equal(f.calls.react.length, 0);
    assert.equal(f.fallback.hidden, false);
    assert.equal(f.target.hidden, true);
    assert.match(f.status.textContent, /accompanying numerical results remain available/);
});

test('expanding nested supporting sections resizes visible charts without replotting or losing UI state', async () => {
    const f = fixture({nested: true});
    await f.api.initialize(f.root);
    assert.equal(f.calls.resize.length, 0);
    f.outer.toggle(true);
    assert.equal(f.calls.resize.length, 0, 'An inner section is still closed.');
    f.inner.toggle(true);
    assert.equal(f.calls.resize.length, 1);
    f.outer.toggle(false); f.outer.toggle(true);
    assert.equal(f.calls.resize.length, 2);
    assert.equal(f.calls.react.length, 1);
    assert.equal(f.calls.purge.length, 0);
    assert.equal(f.fallback.hidden, true);
});

test('expansion during pending rendering and after disposal respects the renderer lifecycle', async () => {
    let finish;
    const f = fixture({nested: true, react: () => new Promise(resolve => {finish = resolve;})});
    const pending = f.api.initialize(f.root);
    await Promise.resolve();
    f.outer.toggle(true); f.inner.toggle(true);
    assert.equal(f.calls.resize.length, 0);
    finish(); await pending;
    assert.equal(f.calls.resize.length, 1);
    f.api.purge(f.root);
    assert.equal(f.outer.listeners.toggle.size, 0);
    assert.equal(f.inner.listeners.toggle.size, 0);
    f.inner.toggle(false); f.inner.toggle(true);
    assert.equal(f.calls.resize.length, 1);
    f.window.Plotly.react = () => Promise.resolve();
    await f.api.initialize(f.root);
    assert.equal(f.outer.listeners.toggle.size, 1);
    assert.equal(f.inner.listeners.toggle.size, 1);
    const count = f.calls.resize.length;
    f.inner.toggle(false); f.inner.toggle(true);
    assert.equal(f.calls.resize.length, count + 1);
});

const settleLegend = () => new Promise(resolve => setImmediate(resolve));
const legendSpec = (name = 'Recovery curves') => ({
    data: [{x: [0, 2, 5], y: [1, null, .2], name, uid: 'curve', legendgroup: 'curve'}],
    render_key: name,
    fit_legend: {plot_height: 255, gap: 45, padding: 12, minimum_bottom: 65},
    layout: {height: 535, margin: {t: 80, b: 200}, uirevision: name,
        xaxis: {range: [0, 5]}, legend: {groupclick: 'togglegroup', uirevision: name}},
});

test('measured legend rows remove excess space while preserving the plot area and trace data', async () => {
    const f = fixture({legendHeight: 24}), spec = legendSpec(), before = JSON.stringify(spec);
    const result = await f.api.update(f.wrapper, spec);
    assert.equal(result.ok, true);
    assert.equal(f.calls.relayout.length, 1);
    assert.deepEqual(f.calls.relayout[0].update, {'margin.b': 81, height: 416});
    assert.equal(416 - 80 - 81, 255);
    assert.equal(f.target.style.height, '416px');
    assert.equal(f.calls.react.length, 1); assert.equal(f.calls.purge.length, 0);
    assert.deepEqual(plain(f.calls.react[0][1]), spec.data);
    assert.equal(JSON.stringify(spec), before);
    f.target.emitPlotly('plotly_afterplot'); await settleLegend();
    assert.equal(f.calls.relayout.length, 1, 'Unchanged measurements must not create a relayout loop.');
});

test('legend fitting follows narrow and wide layouts without resetting zoom or grouped visibility', async () => {
    const f = fixture({legendHeight: target => target.clientWidth < 500 ? 96 : 24});
    f.target.clientWidth = 1000; await f.api.update(f.wrapper, legendSpec());
    assert.equal(f.target.style.height, '416px');
    f.target.clientWidth = 320; f.api.resize(f.root); await settleLegend();
    assert.equal(f.target.style.height, '488px');
    f.target.clientWidth = 1000; f.api.resize(f.root); await settleLegend();
    assert.equal(f.target.style.height, '416px');
    assert.equal(f.calls.react.length, 1);
    assert.equal(f.calls.purge.length, 0);
    assert.ok(f.calls.relayout.every(call => Object.keys(call.update).sort().join() === 'height,margin.b'));
    assert.equal(f.target.style.width, '');
});

test('hidden plots refit when opened even if resizing does not emit another draw event', async () => {
    const f = fixture({legendHeight: 24, resizeEvent: false}); f.root.hidden = true;
    await f.api.update(f.wrapper, legendSpec());
    assert.equal(f.calls.relayout.length, 0); assert.equal(f.target.style.height, '535px');
    f.root.hidden = false; f.api.resize(f.root); await settleLegend();
    assert.equal(f.calls.relayout.length, 1); assert.equal(f.target.style.height, '416px');
});

test('missing, invalid or failed legend measurement never invalidates a rendered chart', async () => {
    for (const legendHeight of [null, 0, NaN, Infinity, () => { throw new Error('Not measurable'); }]) {
        const f = fixture({legendHeight});
        assert.equal((await f.api.update(f.wrapper, legendSpec())).ok, true);
        assert.equal(f.calls.relayout.length, 0); assert.equal(f.target.style.height, '535px');
        assert.equal(f.target.hidden, false); assert.equal(f.fallback.hidden, true);
    }
    const f = fixture({legendHeight: 24}); delete f.window.Plotly.relayout;
    assert.equal((await f.api.update(f.wrapper, legendSpec())).ok, true);
    assert.equal(f.target.style.height, '535px');
});

test('failed optional spacing restores the reserved height and keeps numerical output visible', async () => {
    const f = fixture({legendHeight: 24, relayout: () => Promise.reject(new Error('Relayout unavailable'))});
    assert.equal((await f.api.update(f.wrapper, legendSpec())).ok, true);
    assert.equal(f.calls.relayout.length, 1); assert.equal(f.target.style.height, '535px');
    assert.equal(f.target.hidden, false); assert.equal(f.fallback.hidden, true);
    assert.equal(f.status.textContent, '');
});

test('a new selection waits for pending legend fitting and only its final geometry remains', async () => {
    let release;
    const pending = new Promise(resolve => { release = resolve; });
    let first = true;
    const f = fixture({legendHeight: 24, relayout: () => {
        if (!first) return undefined;
        first = false; return pending;
    }});
    const old = f.api.update(f.wrapper, legendSpec('Old selection'));
    await settleLegend(); assert.equal(f.calls.relayout.length, 1);
    const current = f.api.update(f.wrapper, legendSpec('Current selection'));
    assert.equal(f.calls.react.length, 1);
    release(); await Promise.all([old, current]);
    assert.equal(f.calls.react.at(-1)[1][0].name, 'Current selection');
    assert.equal(f.target.style.height, '416px');
    assert.equal(f.calls.relayout.length, 2);
    assert.equal(f.target.plotEvents.plotly_afterplot.size, 1);
});

test('purging during legend fitting releases event handlers and delays safe reuse until cleanup', async () => {
    let release;
    const pending = new Promise(resolve => { release = resolve; });
    let first = true;
    const f = fixture({legendHeight: 24, relayout: () => {
        if (!first) return undefined;
        first = false; return pending;
    }});
    const old = f.api.update(f.wrapper, legendSpec('Disposed'));
    await settleLegend(); f.api.purge(f.root);
    assert.equal(f.target.style.height, ''); assert.equal(f.target.plotEvents.plotly_afterplot.size, 0);
    const reused = f.api.update(f.wrapper, legendSpec('Replacement'));
    assert.equal(f.calls.react.length, 1);
    release(); const [disposed, result] = await Promise.all([old, reused]);
    assert.equal(disposed.disposed, true); assert.equal(result.ok, true);
    assert.equal(f.calls.react.at(-1)[1][0].name, 'Replacement');
    assert.equal(f.target.style.height, '416px'); assert.equal(f.target.plotEvents.plotly_afterplot.size, 1);
});
