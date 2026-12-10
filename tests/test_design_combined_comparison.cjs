'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');
const source = fs.readFileSync(path.join(__dirname, '../static/js/design-combined-comparison.js'), 'utf8');
const renderer = fs.readFileSync(path.join(__dirname, '../static/js/design-plots.js'), 'utf8');
const plain = value => JSON.parse(JSON.stringify(value));
const settle = () => new Promise(resolve => setImmediate(resolve));

function payload() {
    return {
        environments: [{key: 'in_vitro', label: 'In vitro'}, {key: 'in_vivo', label: 'In vivo'}],
        metrics: [
            {key: 'recovery.in_vivo.integrated_rmse', label: 'In vivo recovery — mean integrated RMSE',
                quantity_label: 'Response', denominator: 'studies'},
            {key: 'ivivc.prediction.mean_interval_width', label: 'Target prediction — mean interval width',
                quantity_label: 'Response', denominator: 'interval points'},
        ],
        candidates: [0, 1, 2].map(index => ({id: 'candidate-' + index,
            name: index === 0 ? '<b>Candidate A</b>' : 'Candidate ' + index,
            simulated: index < 2,
            effort: index === 2 ? {in_vitro: null, in_vivo: null} : {
                in_vitro: {measurements: 20 + index * 10}, in_vivo: {measurements: 3 + index * 3}},
            metrics: {
                'recovery.in_vivo.integrated_rmse': {value: [.4, .3, null][index],
                    count: index === 2 ? 0 : 3 - index, total: index === 2 ? 0 : 4},
                'ivivc.prediction.mean_interval_width': {value: index === 0 ? .25 : null,
                    count: index === 0 ? 5 : 0, total: index === 2 ? 0 : 8},
            },
        })),
    };
}

function fixture(data = payload(), {missingRenderer = false} = {}) {
    class Element {
        constructor(attribute = '') {
            this.attributes = {[attribute]: ''}; this.children = []; this.listeners = {};
            this.parentElement = null; this.textContent = ''; this.value = ''; this.hidden = false; this.disabled = true;
        }
        append(child) { child.parentElement = this; this.children.push(child); return child; }
        matches(selector) { return Object.hasOwn(this.attributes, selector.slice(1, -1)); }
        querySelectorAll(selector) {
            return this.children.flatMap(child => [...(child.matches(selector) ? [child] : []), ...child.querySelectorAll(selector)]);
        }
        querySelector(selector) { return this.querySelectorAll(selector)[0] || null; }
        setAttribute(key, value) { this.attributes[key] = String(value); }
        addEventListener(type, listener) { (this.listeners[type] ||= new Set()).add(listener); }
        removeEventListener(type, listener) { this.listeners[type]?.delete(listener); }
        dispatchEvent(event) {
            event.target ||= this;
            for (const listener of this.listeners[event.type] || []) listener(event);
            if (event.bubbles && this.parentElement) this.parentElement.dispatchEvent(event);
        }
    }
    const holder = new Element(), root = holder.append(new Element('data-combined-comparison'));
    const add = (attribute, parent = root) => parent.append(new Element(attribute));
    const encoded = add('data-combined-comparison-data'); encoded.textContent = JSON.stringify(data);
    const environment = add('data-combined-effort-environment'), metric = add('data-combined-effort-metric');
    const availability = add('data-combined-effort-availability'), panel = add('data-combined-effort-panel');
    const plot = add('data-combined-effort-plot', panel); plot.setAttribute('data-design-plot', '');
    const target = add('data-design-plot-target', plot); target.hidden = true;
    const fallback = add('data-design-plot-fallback', plot), status = add('data-design-plot-status', plot);
    const calls = {draws: [], purges: [], resizes: [], fail: false};
    const window = {fetch() { throw new Error('Changing a result view must not request a calculation.'); }};
    if (!missingRenderer) {
        const draw = (target, traces, layout) => {
            calls.draws.push(plain({data: traces, layout}));
            return calls.fail ? Promise.reject(new Error('Plot renderer failed')) : Promise.resolve();
        };
        window.Plotly = {react: draw, newPlot: draw, purge: target => calls.purges.push(target),
            Plots: {resize: target => { calls.resizes.push(target); return Promise.resolve(); }}};
        vm.runInNewContext(renderer, {window, console: {warn() {}}});
    }
    vm.runInNewContext(source, {window});
    window.DesignCombinedComparison.initialize(holder);
    // Same initialization order as the calculation controller, with the real
    // shared renderer handling queueing, replacement, and fallback behavior.
    window.DesignPlots?.initialize(holder);
    return {holder, root, environment, metric, panel, target, fallback, status, encoded, availability, calls, window,
        latest: () => calls.draws.at(-1),
        change(field, value) { field.value = value; field.dispatchEvent({type: 'change', bubbles: true}); }};
}

test('plot retains candidate identity, native values, and study or point counts when axes change', async () => {
    const data = payload(), before = JSON.stringify(data), f = fixture(data);
    await settle();
    assert.equal(f.calls.draws.length, 1);
    assert.deepEqual(f.latest().data.map(trace => [trace.meta.candidate_id, trace.x[0], trace.y[0], trace.customdata[0]]),
        [['candidate-0', 3, .4, [3, 4]], ['candidate-1', 6, .3, [2, 4]]]);
    assert.equal(f.latest().data[0].name, '&lt;b&gt;Candidate A&lt;/b&gt;');
    const firstView = f.latest().layout.uirevision;
    f.change(f.environment, 'in_vitro');
    f.change(f.metric, 'ivivc.prediction.mean_interval_width');
    await settle();
    assert.deepEqual(f.latest().data.map(trace => [trace.meta.candidate_id, trace.x[0], trace.y[0], trace.customdata[0]]),
        [['candidate-0', 20, .25, [5, 8]]]);
    assert.notEqual(f.latest().layout.uirevision, firstView);
    assert.equal(JSON.stringify(data), before);
    assert.equal(f.encoded.textContent, before);
});

test('fixed zero-effort candidates retain usable precision without inventing an error', async () => {
    const data = payload();
    data.candidates = [data.candidates[0]];
    data.candidates[0].effort = {in_vitro: {measurements: 0}, in_vivo: {measurements: 0}};
    data.candidates[0].metrics['recovery.in_vivo.integrated_rmse'] = {value: null, count: 0, total: 4};
    const f = fixture(data);
    await settle();
    assert.equal(f.metric.value, 'ivivc.prediction.mean_interval_width');
    assert.deepEqual(f.latest().data[0].x, [0]);
    f.change(f.metric, 'recovery.in_vivo.integrated_rmse');
    await settle();
    assert.deepEqual(f.latest().data, []);
    assert.ok(f.latest().layout.annotations.length);
    assert.equal(JSON.parse(f.encoded.textContent).candidates.length, 1);
});

test('unavailable generated candidates never become zero effort or zero error markers', async () => {
    const data = payload();
    data.candidates = [data.candidates[2]];
    const f = fixture(data);
    await settle();
    assert.deepEqual(f.latest().data, []);
    assert.equal(JSON.parse(f.encoded.textContent).candidates[0].effort.in_vivo, null);
    assert.equal(JSON.parse(f.encoded.textContent).candidates[0].metrics['recovery.in_vivo.integrated_rmse'].value, null);
});

test('renderer failure and disposal preserve numerical data and stop obsolete view updates', async () => {
    const f = fixture();
    await settle();
    const encoded = f.encoded.textContent;
    f.panel.open = true;
    f.panel.dispatchEvent({type: 'toggle'});
    assert.ok(f.calls.resizes.includes(f.target));
    f.calls.fail = true;
    f.change(f.metric, 'ivivc.prediction.mean_interval_width');
    await settle();
    assert.equal(f.target.hidden, true);
    assert.equal(f.fallback.hidden, false);
    assert.equal(f.encoded.textContent, encoded);
    f.window.DesignCombinedComparison.dispose(f.holder);
    f.window.DesignPlots.purge(f.holder);
    const count = f.calls.draws.length;
    f.change(f.metric, 'recovery.in_vivo.integrated_rmse');
    await settle();
    assert.equal(f.calls.draws.length, count);
    const missing = fixture(payload(), {missingRenderer: true});
    assert.equal(missing.target.hidden, true);
    assert.equal(missing.fallback.hidden, false);
    assert.equal(missing.encoded.textContent, JSON.stringify(payload()));
});
