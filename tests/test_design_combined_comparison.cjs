'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');
const source = fs.readFileSync(path.join(__dirname, '../static/js/design-combined-comparison.js'), 'utf8');
const views = fs.readFileSync(path.join(__dirname, '../static/js/design-combined-views.js'), 'utf8');
const renderer = fs.readFileSync(path.join(__dirname, '../static/js/design-plots.js'), 'utf8');
const inspection = fs.readFileSync(path.join(__dirname, '../static/js/design-combined-inspection.js'), 'utf8');
const plain = value => JSON.parse(JSON.stringify(value));
const settle = () => new Promise(resolve => setImmediate(resolve));

function payload() {
    return {
        environments: [{key: 'in_vitro', label: 'In vitro'}, {key: 'in_vivo', label: 'In vivo'}],
        metrics: [
            {key: 'recovery.in_vivo.integrated_rmse', label: 'In vivo recovery — Median integrated RMSE',
                group: 'recovery.in_vivo', short_label: 'Median integrated RMSE', axis_label: 'Median IRMSE',
                quantity_label: 'Response', denominator: 'studies'},
            {key: 'ivivc.prediction.median_interval_width', label: 'Target prediction — median interval width',
                group: 'ivivc.prediction', short_label: 'Median interval width', axis_label: 'Median interval width',
                quantity_label: 'Response', denominator: 'studies',
                summary_description: 'Mean of usable interval widths within each study, then median across studies.'},
        ],
        groups: [{key: 'recovery.in_vivo', label: 'In vivo curve recovery'},
            {key: 'ivivc.prediction', label: 'Independent target predictions'}],
        candidates: [0, 1, 2].map(index => ({id: 'candidate-' + index,
            name: index === 0 ? '<b>Candidate A</b>' : 'Candidate ' + index,
            simulated: index < 2,
            effort: index === 2 ? {in_vitro: null, in_vivo: null} : {
                in_vitro: {measurements: 20 + index * 10, additional: 5 + index * 5, replicates: 4 - index},
                in_vivo: {measurements: 3 + index * 3, additional: 3, replicates: 1 + index}},
            metrics: {
                'recovery.in_vivo.integrated_rmse': {value: [.4, .3, null][index],
                    count: index === 2 ? 0 : 3 - index, total: index === 2 ? 0 : 4},
                'ivivc.prediction.median_interval_width': {value: index === 0 ? .25 : null,
                    count: index === 0 ? 5 : 0, total: index === 2 ? 0 : 8,
                    interval_points: {count: index === 0 ? 9 : 0, total: index === 2 ? 0 : 16},
                    complete_studies: {count: index === 0 ? 4 : 0, total: index === 2 ? 0 : 8}},
            },
        })),
    };
}

function fixture(data = payload(), {missingRenderer = false, closed = false} = {}) {
    const document = {activeElement: null};
    class Element {
        constructor(attribute = '') {
            this.attributes = {[attribute]: ''}; this.children = []; this.listeners = {};
            this.dataset = {}; this.parentElement = null; this.textContent = ''; this.value = '';
            this.hidden = false; this.disabled = true; this.checked = false; this.open = false;
            this.ownerDocument = document; this.scrollTop = 0; this.scrollLeft = 0;
        }
        get textContent() { return this._text + this.children.map(child => child.textContent).join(''); }
        set textContent(value) { this._text = String(value); this.children = []; this._html = ''; }
        get value() { return this._value || ''; }
        set value(value) {
            const proposed = String(value);
            this._value = this._isSelect && !this.children.some(child => child.getAttribute('value') === proposed) ? '' : proposed;
        }
        get innerHTML() { return this._html || this.textContent; }
        set innerHTML(value) {
            const select = this._isSelect || String(value).includes('<option');
            this._html = String(value); this._text = ''; this.children = [];
            for (const match of this._html.matchAll(/<option value="([^"]*)">([^<]*)<\/option>/g)) {
                const option = new Element('value'); option.setAttribute('value', match[1]); option.textContent = match[2];
                option.parentElement = this; this.children.push(option);
            }
            if (select) { this._isSelect = true; this._value = this.children[0]?.getAttribute('value') || ''; }
        }
        append(child) {
            if (child.parentElement) {
                const siblings = child.parentElement.children;
                siblings.splice(siblings.indexOf(child), 1);
                if (child.contains(document.activeElement)) document.activeElement = null;
            }
            child.parentElement = this; this.children.push(child); return child;
        }
        contains(element) { return this === element || this.children.some(child => child.contains(element)); }
        closest(selector) { return this.matches(selector) ? this : this.parentElement?.closest(selector); }
        focus() { document.activeElement = this; }
        scrollIntoView() { this.scrolledIntoView = true; }
        matches(selector) {
            const match = selector.match(/^\[([^=\]]+)(?:=["']([^"']*)["'])?\]$/);
            return !!match && Object.hasOwn(this.attributes, match[1]) &&
                (match[2] === undefined || this.attributes[match[1]] === match[2]);
        }
        querySelectorAll(selector) {
            return this.children.flatMap(child => [...(child.matches(selector) ? [child] : []), ...child.querySelectorAll(selector)]);
        }
        querySelector(selector) { return this.querySelectorAll(selector)[0] || null; }
        getAttribute(key) { return this.attributes[key] ?? null; }
        setAttribute(key, value) {
            this.attributes[key] = String(value);
            if (key.startsWith('data-')) this.dataset[key.slice(5).replace(/-([a-z])/g,
                (_, letter) => letter.toUpperCase())] = String(value);
        }
        addEventListener(type, listener) { (this.listeners[type] ||= new Set()).add(listener); }
        removeEventListener(type, listener) { this.listeners[type]?.delete(listener); }
        dispatchEvent(event) {
            event.target ||= this;
            for (const listener of this.listeners[event.type] || []) listener(event);
            if (event.bubbles && this.parentElement) this.parentElement.dispatchEvent(event);
        }
        async dispatchTrustedEvent(event) {
            event.target ||= this;
            const path = [];
            for (let element = this; element; element = event.bubbles ? element.parentElement : null) path.push(element);
            for (const element of path) for (const listener of [...(element.listeners[event.type] || [])]) {
                listener(event);
                // Native user events can run a microtask checkpoint between
                // listeners. Scripted dispatchEvent holds the JS call stack.
                await Promise.resolve();
            }
        }
    }
    const holder = new Element('data-combined-result'), root = holder.append(new Element('data-combined-comparison'));
    const add = (attribute, parent = root) => parent.append(new Element(attribute));
    const encoded = add('data-combined-comparison-data'); encoded.textContent = JSON.stringify(data);
    const sharedControls = add('data-combined-comparison-controls');
    const assessment = add('data-combined-comparison-assessment', sharedControls), metric = add('data-combined-effort-metric', sharedControls);
    const description = add('data-combined-comparison-description'), outcomeContext = add('data-combined-outcome-context');
    metric.setAttribute('aria-describedby', 'combined-outcome-context');
    const panel = add('data-combined-visualization'); panel.open = !closed;
    const view = add('data-combined-visual-view', panel), visualControls = add('data-combined-visual-controls', panel);
    const environmentField = add('data-combined-effort-environment-field', visualControls);
    const environment = add('data-combined-effort-environment', environmentField);
    const companionField = add('data-combined-companion-field', visualControls);
    const companionLabel = add('data-combined-companion-label', companionField), companion = add('data-combined-companion-select', companionField);
    const countsContext = add('data-combined-counts-context', panel);
    const matrix = add('data-combined-matrix', panel), matrixHeading = add('data-combined-matrix-heading', matrix);
    const matrixLegend = add('data-combined-matrix-legend', matrix);
    const matrixScale = add('data-combined-matrix-scale', matrixLegend), matrixScaleLabel = add('data-combined-matrix-scale-label', matrixLegend);
    const matrixHelp = add('data-combined-matrix-help', matrix), matrixTable = add('data-combined-matrix-table', matrix);
    const matrixCaption = add('data-combined-matrix-caption', matrix), matrixStatus = add('data-combined-matrix-status', matrix);
    const plotPanel = add('data-combined-effort-panel', panel), axis = add('data-combined-effort-axis', plotPanel);
    const scope = add('data-combined-view-scope', plotPanel), availability = add('data-combined-effort-availability', plotPanel);
    const plot = add('data-combined-effort-plot', plotPanel); plot.setAttribute('data-design-plot', '');
    const target = add('data-design-plot-target', plot); target.hidden = true;
    const fallback = add('data-design-plot-fallback', plot), status = add('data-design-plot-status', plot);
    const tableControls = add('data-combined-screening-controls');
    const tableScope = add('data-combined-screening-scope', tableControls), tableContext = add('data-combined-screening-context', tableControls);
    const sort = add('data-combined-screening-sort', tableControls), tableStatus = add('data-combined-screening-status');
    const tableEmpty = add('data-combined-screening-empty'), clear = add('data-combined-inspection-clear');
    const inspectionStatus = add('data-combined-inspection-status');
    const screening = add('data-combined-screening'), screeningHeading = add('data-combined-screening-heading', screening);
    const screeningAvailabilityHeading = add('data-combined-screening-availability-heading', screening), screeningBody = add('data-combined-screening-body', screening);
    const screeningRows = new Map();
    for (const candidate of data.candidates) {
        const row = add('data-combined-screening-row', screeningBody); row.setAttribute('data-combined-screening-row', candidate.id);
        const details = add('data-combined-candidate-details', row), summary = add('data-combined-candidate-summary', details);
        const name = add('data-screening-name', summary); name.textContent = candidate.name;
        const control = add('data-combined-inspection-select', row); control.setAttribute('data-combined-inspection-select', candidate.id);
        screeningRows.set(candidate.id, {row, control, details, summary, value: add('data-combined-screening-value', row),
            availability: add('data-combined-screening-availability', row)});
    }
    const calls = {draws: [], purges: [], resizes: [], fail: false};
    const window = {fetch() { throw new Error('Changing a result view must not request a calculation.'); }};
    if (!missingRenderer) {
        const rendered = new WeakMap();
        const cleanup = target => {
            for (const trace of rendered.get(target) || []) if (!/^[A-Za-z0-9_-]+$/.test(trace.uid))
                throw new SyntaxError('Invalid cleanup selector: .cb' + trace.uid);
        };
        const draw = (target, traces, layout) => {
            calls.draws.push(plain({data: traces, layout})); cleanup(target);
            if (calls.fail) return Promise.reject(new Error('Plot renderer failed'));
            rendered.set(target, traces); return Promise.resolve();
        };
        window.Plotly = {react: draw, newPlot: draw, purge: target => {
            calls.purges.push(target); cleanup(target); rendered.delete(target);
        }, Plots: {resize: target => { calls.resizes.push(target); return Promise.resolve(); }}};
        vm.runInNewContext(renderer, {window, console: {warn() {}}});
    }
    vm.runInNewContext(views, {window}); vm.runInNewContext(source, {window});
    vm.runInNewContext(inspection, {window,
        CustomEvent: class {constructor(type, options = {}) {this.type = type; Object.assign(this, options);}}});
    window.DesignCombinedComparison.initialize(holder); window.DesignCombinedInspection.initialize(holder);
    window.DesignPlots?.initialize(holder);
    return {holder, root, assessment, metric, description, outcomeContext, panel, view, environmentField, environment,
        companionField, companionLabel, companion, countsContext, matrix, matrixHeading, matrixTable, matrixCaption, matrixStatus,
        matrixLegend, matrixScale, matrixScaleLabel, matrixHelp, plotPanel, axis, scope, availability, target, fallback, status, encoded, calls, window,
        screening, screeningHeading, screeningAvailabilityHeading, screeningRows, tableScope, tableContext, sort, tableStatus, tableEmpty, clear, inspectionStatus, document,
        selection: () => plain(window.DesignCombinedInspection.getSelection(holder)),
        screeningIds: () => screening.querySelectorAll('[data-combined-screening-row]').map(row => row.getAttribute('data-combined-screening-row')),
        visibleIds: () => screening.querySelectorAll('[data-combined-screening-row]').filter(row => !row.hidden).map(row => row.getAttribute('data-combined-screening-row')),
        latest: () => calls.draws.at(-1),
        points: () => calls.draws.at(-1)?.data.flatMap(trace => trace.x.map((x, index) =>
            [trace.meta.candidate_ids[index], x, trace.y[index], trace.customdata[index].slice(0, 2)])) || [],
        cells: () => [...(matrixTable.innerHTML || '').matchAll(/data-combined-matrix-candidate="([^"]*)"/g)].map(match => match[1]),
        select(id, checked) { const control = screeningRows.get(id).control;
            control.checked = checked; control.dispatchEvent({type: 'change', bubbles: true}); },
        async trustedSelect(id, checked) { const control = screeningRows.get(id).control;
            control.checked = checked; await control.dispatchTrustedEvent({type: 'change', bubbles: true}); },
        async trustedClear() { await clear.dispatchTrustedEvent({type: 'click', bubbles: true}); },
        reveal(id, grouped = false) {
            const button = add(grouped ? 'data-combined-matrix-group' : 'data-combined-matrix-reveal', matrixTable);
            button.setAttribute(grouped ? 'data-combined-matrix-group' : 'data-combined-matrix-reveal', id);
            button.dispatchEvent({type: 'click', bubbles: true});
        },
        toggle(open) { panel.open = open; panel.dispatchEvent({type: 'toggle'}); },
        change(field, value) {
            if (field === metric) {
                const group = window.DesignCombinedViews.assessments(data).find(item => item.metric_keys.includes(value));
                if (group && assessment.value !== group.key) {
                    assessment.value = group.key; assessment.dispatchEvent({type: 'change', bubbles: true});
                }
            }
            field.value = value; field.dispatchEvent({type: 'change', bubbles: true});
        }};
}

function independentPayload() {
    const data = payload(), named = data.candidates[0];
    named.origin = 'named'; named.specification_index = 0; named.specification_name = 'Named schedule';
    data.candidates = [];
    for (const nVitro of [3, 7]) for (const rVitro of [1, 4])
        for (const nVivo of [3, 7]) for (const rVivo of [1, 4]) {
            const id = [nVitro, rVitro, nVivo, rVivo].join('_');
            data.candidates.push({id, name: 'Systematic ' + id, simulated: true, status: 'Simulated',
                origin: 'systematic', sweep_id: 'systematic', sweep_mode: 'independent',
                allocation: {in_vitro: {number_of_times: nVitro, replicates: rVitro},
                    in_vivo: {number_of_times: nVivo, replicates: rVivo}},
                effort: {in_vitro: {additional: nVitro, replicates: rVitro, measurements: nVitro * rVitro},
                    in_vivo: {additional: nVivo, replicates: rVivo, measurements: nVivo * rVivo}},
                metrics: Object.fromEntries(data.metrics.map((metric, index) => [metric.key,
                    {value: (index + 1) / (nVitro * rVitro + nVivo * rVivo), count: 2, total: 3}]))});
        }
    data.candidates.push(named);
    return data;
}

function assessmentPayload({inverse = false} = {}) {
    const data = independentPayload();
    for (const [key, group, short_label] of [
        ['recovery.in_vitro.integrated_rmse', 'recovery.in_vitro', 'Median integrated RMSE'],
        ['recovery.in_vitro.mean_curve_interval_width', 'recovery.in_vitro', 'Median curve-interval width'],
        ['recovery.in_vivo.mean_curve_interval_width', 'recovery.in_vivo', 'Median curve-interval width'],
        ['recovery.in_vitro.endpoint-0.time', 'recovery.in_vitro.endpoints', 'Median T50 time'],
        ['ivivc.relationship.rmse', 'ivivc.relationship', 'RMSE'],
        ['ivivc.relationship.median_interval_width', 'ivivc.relationship', 'Median interval width'],
    ]) {
        data.metrics.push({key, group, short_label, axis_label: short_label, label: group + ' — ' + short_label,
            quantity_label: 'Analyzed scale', denominator: 'studies'});
        for (const [index, candidate] of data.candidates.entries()) candidate.metrics[key] = {
            value: (index + 1) / 100, count: 2, total: 3};
    }
    const {assessments} = require('../static/js/design-combined-views.js');
    data.assessments = assessments(data).map(row => ({...row, description: row.label + ' explanation.'}));
    if (inverse) {
        const row = data.assessments.find(item => item.key === 'ivivc.relationship');
        Object.assign(row, {environments: ['in_vivo'], label: 'IVIVC: in vivo time at response levels',
            description: 'Inverse mapping uses the in vivo fit. In vitro sampling can affect fit availability.'});
        for (const metric of data.metrics.filter(item => row.metric_keys.includes(item.key))) {
            metric.comparison_label = row.label;
        }
    }
    data.default_metric_key = 'recovery.in_vitro.integrated_rmse';
    return data;
}

function groupedPayload({inverse = false} = {}) {
    const data = assessmentPayload({inverse});
    for (const candidate of data.candidates) {
        candidate.schedules = Object.fromEntries(data.environments.map(({key}) => {
            const effort = candidate.effort[key], number = effort.additional;
            return [key, {times: Array.from({length: number}, (_, i) => i * (key === 'in_vivo' ? 2 : 1)),
                observation_model: {kind: 'constant_sd', value: .05, replicates_per_time: effort.replicates}}];
        }));
        for (const [index, metric] of data.metrics.entries()) {
            const side = /^recovery\.(in_vitro|in_vivo)/.exec(metric.key)?.[1] ||
                (inverse && metric.key.startsWith('ivivc.relationship') ? 'in_vivo' : null);
            if (side) candidate.metrics[metric.key] = {value: (index + 1) /
                (candidate.effort[side].additional * candidate.effort[side].replicates), count: 2, total: 3};
        }
    }
    return data;
}

function matrixCell(f, id) {
    const cell = [...f.matrixTable.innerHTML.matchAll(/<td data-combined-matrix-candidate="([^"]*)"([^>]*)>(.*?)<\/td>/gs)]
        .find(match => match[1] === id);
    assert.ok(cell, 'Requested matrix candidate remains present: ' + id);
    return {description: cell[2], html: cell[3], text: cell[3].replace(/<[^>]*>/g, '')};
}

function assertUnchanged(f, data, before) {
    assert.equal(JSON.stringify(data), before); assert.equal(f.encoded.textContent, before);
}

function assertPoints(f, data) {
    for (const [id, x, y, counts] of f.points()) {
        const candidate = data.candidates.find(item => item.id === id), metric = candidate.metrics[f.metric.value];
        assert.equal(x, candidate.effort[f.environment.value][f.axis.value]);
        assert.equal(y, metric.value); assert.deepEqual(counts, [metric.count, metric.total]);
    }
}

test('single-environment defaults use the count matrix with no companion selector and an independent complete table', async () => {
    const data = groupedPayload(), before = JSON.stringify(data), f = fixture(data); await settle();
    assert.equal(f.panel.open, true); assert.equal(f.view.value, 'slice');
    assert.equal(f.matrix.hidden, false); assert.equal(f.plotPanel.hidden, true);
    assert.equal(f.environment.value, 'in_vitro'); assert.equal(f.environmentField.hidden, true);
    assert.equal(f.companionField.hidden, true); assert.equal(f.companion.disabled, true);
    assert.equal(f.cells().length, 4); assert.equal(f.visibleIds().length, 17);
    assert.equal(f.tableScope.value, 'all'); assert.equal(f.calls.draws.length, 0);
    assert.match(f.matrixTable.innerHTML, /data-combined-matrix-group=/);
    assert.match(f.countsContext.textContent, /Equivalent schedule variants/);
    assertUnchanged(f, data, before);
});

test('joint outputs default to the full allocation matrix with only the relevant visual controls', async () => {
    const data = groupedPayload(); data.default_metric_key = 'ivivc.prediction.median_interval_width';
    const f = fixture(data); await settle();
    assert.equal(f.view.value, 'joint'); assert.equal(f.cells().length, 16);
    assert.equal(f.environmentField.hidden, true); assert.equal(f.companionField.hidden, true);
    assert.equal(f.plotPanel.hidden, true); assert.equal(f.matrixLegend.hidden, false);
    assert.equal(f.calls.draws.length, 0); assert.equal(f.visibleIds().length, 17);
    assert.match(f.matrixTable.innerHTML, /colspan="4">In vivo \(N, n\)/);
    assert.equal(f.cells().includes(data.candidates.at(-1).id), false);
});

test('assessment choices restrict metrics and count environments and preserve explicit metric preferences', async () => {
    const data = groupedPayload(), f = fixture(data); await settle();
    assert.match(f.metric.innerHTML, /endpoint-0.time/); assert.doesNotMatch(f.metric.innerHTML, /in_vivo|ivivc/);
    f.change(f.metric, 'recovery.in_vitro.mean_curve_interval_width');
    f.change(f.assessment, 'recovery.in_vivo'); await settle();
    assert.equal(f.metric.value, 'recovery.in_vivo.mean_curve_interval_width');
    assert.equal(f.environment.value, 'in_vivo'); assert.equal(f.companionField.hidden, true);
    f.change(f.metric, 'recovery.in_vivo.integrated_rmse');
    f.change(f.environment, 'in_vitro'); await settle(); assert.equal(f.environment.value, 'in_vivo');
    f.change(f.assessment, 'recovery.in_vitro'); await settle();
    assert.equal(f.metric.value, 'recovery.in_vitro.mean_curve_interval_width');
    f.change(f.metric, 'recovery.in_vitro.endpoint-0.time'); await settle();
    assert.equal(f.assessment.value, 'recovery.in_vitro'); assert.equal(f.view.value, 'slice');
});

test('view, horizontal axis, and plot scope choices are remembered by assessment', async () => {
    const f = fixture(groupedPayload()); await settle();
    f.change(f.view, 'plot'); f.change(f.axis, 'replicates'); f.change(f.scope, 'selected'); await settle();
    f.change(f.assessment, 'recovery.in_vivo'); await settle(); assert.equal(f.view.value, 'slice');
    f.change(f.assessment, 'ivivc.prediction'); await settle(); assert.equal(f.view.value, 'joint');
    f.change(f.view, 'plot'); f.change(f.environment, 'in_vitro'); f.change(f.companion, '7:4');
    f.change(f.axis, 'measurements'); f.change(f.scope, 'all'); await settle();
    f.change(f.assessment, 'recovery.in_vitro'); await settle();
    assert.equal(f.view.value, 'plot'); assert.equal(f.axis.value, 'replicates'); assert.equal(f.scope.value, 'selected');
    assert.equal(f.companion.value, '');
    f.change(f.assessment, 'ivivc.prediction'); await settle();
    assert.equal(f.view.value, 'plot'); assert.equal(f.axis.value, 'measurements'); assert.equal(f.scope.value, 'all');
    assert.equal(f.environment.value, 'in_vitro'); assert.equal(f.companion.value, '7:4');
});

test('inverse-response outputs use in vivo schedules and retain distinct availability outcomes', async () => {
    const data = groupedPayload({inverse: true}), f = fixture(data); await settle();
    f.change(f.assessment, 'ivivc.relationship'); await settle();
    assert.equal(f.view.value, 'slice'); assert.equal(f.environment.value, 'in_vivo');
    assert.equal(f.environmentField.hidden, true); assert.equal(f.companionField.hidden, true);
    assert.equal(f.cells().length, 4); assert.match(f.description.textContent, /fit availability/);
    f.change(f.view, 'plot'); await settle(); assert.equal(f.points().length, 5);
    assert.match(f.latest().layout.title.text, /in vivo time at response levels/);
    assert.equal(f.latest().data[0].meta.candidate_groups[0].length, 4);
});

test('a selected fixed environment never substitutes the other environment grid', async () => {
    const data = groupedPayload(); data.default_metric_key = 'recovery.in_vivo.integrated_rmse';
    for (const candidate of data.candidates) {
        if (candidate.allocation) delete candidate.allocation.in_vivo;
        candidate.effort.in_vivo = {additional: 0, measurements: 0, replicates: null};
    }
    const f = fixture(data); await settle();
    assert.equal(f.view.value, 'plot'); assert.equal(f.matrix.hidden, true);
    assert.equal(f.environment.value, 'in_vivo'); assert.equal(f.companionField.hidden, true);
    assert.doesNotMatch(f.view.innerHTML, /value="slice"/);
    assert.ok(f.points().every(([, x]) => x === 0)); assert.equal(f.visibleIds().length, 17);
});

test('named-only comparisons offer the plot and retain legacy candidate values', async () => {
    const data = payload(), before = JSON.stringify(data), f = fixture(data); await settle();
    assert.equal(f.view.value, 'plot'); assert.equal(f.view.disabled, true); assert.equal(f.matrix.hidden, true);
    assert.equal(f.calls.draws.length, 1); assert.equal(f.target.hidden, false); assert.equal(f.fallback.hidden, true);
    assert.equal(f.points().length, 2); assertPoints(f, data);
    assertUnchanged(f, data, before);
});

test('only one visual view is visible and switching back preserves the rendered chart without redrawing', async () => {
    const f = fixture(groupedPayload()); await settle();
    f.change(f.view, 'plot'); await settle();
    assert.equal(f.plotPanel.hidden, false); assert.equal(f.matrix.hidden, true);
    const draws = f.calls.draws.length, figure = f.latest();
    f.target.userZoom = {range: [1, 2]}; f.target.hiddenTraces = ['one'];
    for (const view of ['joint', 'slice', 'plot']) { f.change(f.view, view); await settle(); }
    assert.equal(f.calls.draws.length, draws); assert.equal(f.latest(), figure);
    assert.deepEqual(f.target.userZoom, {range: [1, 2]}); assert.deepEqual(f.target.hiddenTraces, ['one']);
    assert.ok(f.calls.resizes.includes(f.target)); assert.equal(f.calls.purges.length, 0);
});

test('closing the panel keeps the table usable and defers plot updates until it reopens', async () => {
    const f = fixture(payload(), {closed: true}); await settle();
    assert.equal(f.calls.draws.length, 0); assert.equal(f.visibleIds().length, 3);
    f.change(f.axis, 'replicates'); f.select('candidate-1', true); await settle();
    assert.equal(f.calls.draws.length, 0); assert.equal(f.selection().selectedIds.length, 2);
    f.toggle(true); await settle(); assert.equal(f.calls.draws.length, 1);
    assert.match(f.latest().layout.xaxis.title.text, /replicates/);
    f.toggle(false); f.change(f.axis, 'measurements'); await settle();
    assert.equal(f.calls.draws.length, 1);
    f.toggle(true); await settle(); assert.equal(f.calls.draws.length, 2);
});

test('joint plot slice controls affect the active plot without filtering the candidate table', async () => {
    const data = groupedPayload(), before = JSON.stringify(data), f = fixture(data); await settle();
    f.change(f.assessment, 'ivivc.prediction'); f.change(f.view, 'plot'); f.change(f.environment, 'in_vivo'); await settle();
    assert.equal(f.environmentField.hidden, false); assert.equal(f.companionField.hidden, false);
    assert.equal(f.points().length, 5); assert.equal(f.visibleIds().length, 17);
    f.change(f.companion, '7:4'); await settle();
    assert.ok(f.points().filter(([id]) => id !== 'candidate-0').every(([id]) => id.startsWith('7_4_')));
    f.change(f.scope, 'all'); await settle();
    assert.equal(f.companionField.hidden, true); assert.equal(f.points().length, 17);
    assert.ok(f.latest().data.every(trace => trace.mode === 'markers'));
    f.change(f.scope, 'selected'); await settle(); assert.equal(f.points().length, 1);
    assert.equal(f.visibleIds().length, 17); assertPoints(f, data);
    assertUnchanged(f, data, before);
});

test('joint slice orientation remembers companion choices and the full joint grid remains accessible', async () => {
    const f = fixture(groupedPayload()); await settle(); f.change(f.assessment, 'ivivc.prediction');
    f.change(f.view, 'slice'); f.change(f.environment, 'in_vivo'); f.change(f.companion, '7:4'); await settle();
    const first = f.cells(); assert.equal(first.length, 4); assert.ok(first.every(id => id.startsWith('7_4_')));
    f.change(f.environment, 'in_vitro'); f.change(f.companion, '3:4'); await settle();
    assert.ok(f.cells().every(id => id.endsWith('_3_4')));
    f.change(f.environment, 'in_vivo'); await settle(); assert.deepEqual(f.cells(), first);
    f.change(f.view, 'joint'); await settle();
    assert.equal(f.cells().length, 16); assert.equal(f.companionField.hidden, true); assert.equal(f.environmentField.hidden, true);
});

test('single-environment plot groups equivalent variants but retains original values and per-study counts', async () => {
    const data = groupedPayload(), before = JSON.stringify(data), f = fixture(data); await settle();
    f.change(f.view, 'plot'); await settle();
    assert.equal(f.points().length, 5); assert.equal(f.scope.value, 'all'); assert.doesNotMatch(f.scope.innerHTML, /value="slice"/);
    assert.match(f.availability.textContent, /5 schedule\/outcome groups from 17 joint candidates/);
    assert.match(f.latest().data[0].customdata[0][5], /Matching joint designs: D01, D02, D03, D04/);
    for (const trace of f.latest().data) for (const group of trace.meta.candidate_groups) {
        const members = group.map(id => data.candidates.find(item => item.id === id));
        for (const candidate of members.slice(1)) {
            assert.deepEqual(candidate.schedules.in_vitro, members[0].schedules.in_vitro);
            assert.deepEqual(candidate.metrics[f.metric.value], members[0].metrics[f.metric.value]);
        }
    }
    assertPoints(f, data); assertUnchanged(f, data, before);
});

test('legacy or differing schedules and outcomes remain separate rather than being averaged by count pair', async () => {
    const legacy = fixture(independentPayload()); await settle(); legacy.change(legacy.view, 'plot'); await settle();
    assert.equal(legacy.points().length, 17);
    const data = groupedPayload();
    data.candidates[1].schedules.in_vitro.times[1] += .1;
    data.candidates[2].metrics['recovery.in_vitro.mean_curve_interval_width'].count = 1;
    const f = fixture(data); await settle(); f.change(f.view, 'plot'); await settle();
    assert.equal(f.points().length, 7);
    assert.equal(f.latest().data.some(trace => trace.meta.candidate_groups.some(group =>
        group.includes(data.candidates[1].id) && group.includes(data.candidates[0].id))), false);
    assert.match(f.matrixTable.innerHTML, /distinct results/);
});

test('a grouped matrix link filters matching joint designs without changing inspection or plot preferences', async () => {
    const data = groupedPayload(), f = fixture(data); await settle();
    const chosen = f.selection(); f.change(f.sort, 'metric-desc');
    f.reveal('3_1_3_1', true); await settle();
    assert.equal(f.tableScope.value, 'matching');
    assert.deepEqual(new Set(f.visibleIds()), new Set(['3_1_3_1', '3_1_3_4', '3_1_7_1', '3_1_7_4']));
    assert.equal(f.screeningRows.get('3_1_3_1').details.open, true);
    assert.deepEqual(f.selection(), chosen); assert.equal(f.sort.value, 'metric-desc');
    assert.match(f.tableContext.textContent, /Linked from In vitro curve recovery/);
    f.change(f.view, 'joint'); f.change(f.assessment, 'recovery.in_vivo'); await settle();
    assert.equal(f.visibleIds().length, 4); assert.equal(f.tableScope.value, 'matching');
    assert.match(f.tableContext.textContent, /Linked from In vitro curve recovery/);
    f.change(f.tableScope, 'all'); await settle(); assert.equal(f.visibleIds().length, 17);
});

test('table-only selected filtering preserves plot scope and reports selections outside matching rows', async () => {
    const f = fixture(groupedPayload()); await settle();
    f.select('7_4_7_4', true); await settle();
    const chosen = f.selection(); f.reveal('3_1_3_1', true); await settle();
    assert.match(f.tableStatus.textContent, /2 selected \(1 outside view\)/);
    f.change(f.view, 'plot'); await settle(); const count = f.calls.draws.length, pointCount = f.points().length;
    f.change(f.tableScope, 'selected'); await settle();
    assert.deepEqual(new Set(f.visibleIds()), new Set(chosen.selectedIds));
    assert.equal(f.calls.draws.length, count); assert.equal(f.points().length, pointCount);
    assert.equal(f.scope.value, 'all'); assert.deepEqual(f.selection(), chosen);
});

test('sorting moves existing rows, preserves details and focus, and restores input order', async () => {
    const data = independentPayload(), before = JSON.stringify(data), f = fixture(data); await settle();
    const row = f.screeningRows.get(data.candidates[0].id); row.details.open = true; row.control.focus();
    f.screening.scrollTop = 72; f.change(f.sort, 'metric-asc'); await settle();
    assert.equal(f.screeningIds()[0], '7_4_7_4'); assert.equal(f.document.activeElement, row.control);
    assert.equal(f.screening.scrollTop, 72); assert.equal(row.details.open, true);
    f.change(f.sort, 'metric-desc'); await settle(); assert.equal(f.screeningIds()[0], data.candidates.at(-1).id);
    f.change(f.sort, 'in_vivo-replicates'); await settle();
    const counts = f.screeningIds().map(id => data.candidates.find(item => item.id === id).effort.in_vivo);
    assert.ok(counts.every((item, i) => !i || counts[i - 1].replicates < item.replicates ||
        counts[i - 1].replicates === item.replicates && counts[i - 1].additional <= item.additional));
    f.change(f.sort, 'input'); await settle(); assert.deepEqual(f.screeningIds(), data.candidates.map(item => item.id));
    assert.equal(f.screening.querySelector('[data-combined-screening-row="' + data.candidates[0].id + '"]'), row.row);
    assertUnchanged(f, data, before);
});

test('actual-measurement sorts preserve table state, selections, and plot state while leaving unknown effort last', async () => {
    const data = payload(), [first, second, unknown] = data.candidates;
    first.effort = {in_vitro: {additional: 2, replicates: 3, measurements: 9, repeated: 1},
        in_vivo: {additional: 3, replicates: 2, measurements: 6, repeated: 0}};
    second.effort = {in_vitro: {additional: 4, replicates: 2, measurements: 8, repeated: 0},
        in_vivo: {additional: 3, replicates: 2, measurements: 8, repeated: 1}};
    unknown.allocation = {in_vitro: {number_of_times: 1, replicates: 1}, in_vivo: {number_of_times: 1, replicates: 1}};
    const before = JSON.stringify(data), f = fixture(data); await settle();
    f.select(second.id, true); await settle();
    const chosen = f.selection(), draws = f.calls.draws.length, figure = f.latest();
    const row = f.screeningRows.get(first.id); row.details.open = true; row.control.focus();
    f.change(f.sort, 'in_vitro-measurements-asc'); await settle();
    assert.deepEqual(f.screeningIds(), [second.id, first.id, unknown.id]);
    f.change(f.sort, 'in_vitro-measurements-desc'); await settle();
    assert.deepEqual(f.screeningIds(), [first.id, second.id, unknown.id]);
    f.change(f.sort, 'in_vivo-measurements-asc'); await settle();
    assert.deepEqual(f.screeningIds(), [first.id, second.id, unknown.id]);
    f.change(f.sort, 'in_vivo-measurements-desc'); await settle();
    assert.deepEqual(f.screeningIds(), [second.id, first.id, unknown.id]);
    f.change(f.tableScope, 'selected'); await settle();
    assert.deepEqual(f.visibleIds(), [second.id, first.id]);
    assert.equal(row.details.open, true); assert.equal(f.document.activeElement, row.control);
    assert.deepEqual(f.selection(), chosen); assert.equal(f.calls.draws.length, draws); assert.equal(f.latest(), figure);
    f.change(f.sort, 'input'); await settle(); assert.deepEqual(f.screeningIds(), data.candidates.map(candidate => candidate.id));
    assertUnchanged(f, data, before);
});

test('outcome sorting follows the selected metric and unavailable results stay last', async () => {
    const data = independentPayload(), missing = data.candidates[1];
    missing.simulated = false; data.candidates.at(-1).metrics[data.metrics[1].key].value = 0;
    const f = fixture(data); await settle(); f.change(f.sort, 'metric-asc');
    assert.equal(f.screeningIds()[0], '7_4_7_4'); assert.equal(f.screeningIds().at(-1), missing.id);
    f.change(f.metric, data.metrics[1].key); await settle();
    assert.equal(f.screeningIds()[0], data.candidates.at(-1).id); assert.equal(f.sort.value, 'metric-asc');
    f.change(f.sort, 'metric-desc'); await settle(); assert.equal(f.screeningIds().at(-1), missing.id);
});

test('the five-design limit, deselection focus, and clear operate independently of the visual panel', async () => {
    const data = independentPayload(), f = fixture(data); await settle();
    for (const candidate of data.candidates.slice(1, 6)) f.select(candidate.id, true);
    await settle(); assert.equal(f.selection().selectedIds.length, 5);
    assert.equal(f.screeningRows.get(data.candidates[5].id).control.checked, false);
    f.change(f.tableScope, 'selected'); await settle();
    const [first, second] = f.visibleIds(); f.screeningRows.get(first).control.focus();
    f.select(first, false); await settle();
    assert.equal(f.document.activeElement, f.screeningRows.get(second).control);
    f.clear.dispatchEvent({type: 'click', bubbles: true}); await settle();
    assert.deepEqual(f.visibleIds(), []); assert.equal(f.tableEmpty.hidden, false);
    assert.equal(f.view.value, 'slice'); assert.equal(f.matrix.hidden, false);
    f.change(f.tableScope, 'all'); await settle(); assert.equal(f.visibleIds().length, 17);
});

test('selected-only plots update after real inspection handlers without applying their filter to the table', async () => {
    const f = fixture(groupedPayload()); await settle(); f.change(f.view, 'plot'); f.change(f.scope, 'selected'); await settle();
    assert.equal(f.points().length, 1);
    f.select('7_4_7_4', true); await settle(); assert.equal(f.points().length, 2);
    assert.equal(f.visibleIds().length, 17);
    f.clear.dispatchEvent({type: 'click', bubbles: true}); await settle();
    assert.deepEqual(f.latest().data, []); assert.equal(f.visibleIds().length, 17);
    assert.match(f.availability.textContent, /0 of 0 candidates/);
});

test('native event checkpoints keep checkbox counts and selected-only table and plot in sync', async () => {
    const data = independentPayload(), template = data.candidates[0];
    data.candidates = [];
    for (const vitroN of [3, 5, 7]) for (const vitroRep of [1, 2, 4])
        for (const vivoN of [3, 5, 7]) for (const vivoRep of [1, 2, 4]) {
            const candidate = plain(template), id = 'joint-' + data.candidates.length;
            Object.assign(candidate, {id, name: id,
                allocation: {in_vitro: {number_of_times: vitroN, replicates: vitroRep},
                    in_vivo: {number_of_times: vivoN, replicates: vivoRep}},
                effort: {in_vitro: {additional: vitroN, replicates: vitroRep, measurements: vitroN * vitroRep},
                    in_vivo: {additional: vivoN, replicates: vivoRep, measurements: vivoN * vivoRep}}});
            candidate.metrics[data.metrics[0].key].value = data.candidates.length / 100;
            data.candidates.push(candidate);
        }
    const before = JSON.stringify(data), f = fixture(data); await settle();
    f.change(f.view, 'plot'); f.change(f.scope, 'selected'); f.change(f.tableScope, 'selected'); await settle();
    const assertSelection = ids => {
        assert.deepEqual(f.selection().selectedIds, ids);
        assert.deepEqual([...f.screeningRows].filter(([, row]) => row.control.checked).map(([id]) => id), ids);
        assert.deepEqual(new Set(f.visibleIds()), new Set(ids));
        assert.match(f.tableStatus.textContent, new RegExp('Showing ' + ids.length + ' of 81 designs · ' + ids.length + ' selected'));
        assert.match(f.inspectionStatus.textContent, ids.length ? new RegExp(ids.length + ' of 5 designs selected') : /No designs selected/);
        assert.deepEqual(new Set(f.latest().data.flatMap(trace => trace.meta.candidate_ids)), new Set(ids));
    };
    assertSelection(['joint-0']);
    for (let index = 1; index < 5; index++) {
        await f.trustedSelect('joint-' + index, true); await settle();
        assertSelection(data.candidates.slice(0, index + 1).map(candidate => candidate.id));
    }
    // Rejected programmatic changes must also publish the accepted selection.
    f.select('joint-5', true); await settle();
    assertSelection(['joint-0', 'joint-1', 'joint-2', 'joint-3', 'joint-4']);
    f.change(f.sort, 'metric-desc'); await settle();
    assert.deepEqual(f.visibleIds(), ['joint-4', 'joint-3', 'joint-2', 'joint-1', 'joint-0']);
    await f.trustedSelect('joint-1', false); await settle();
    assertSelection(['joint-0', 'joint-2', 'joint-3', 'joint-4']);
    await f.trustedClear(); await settle();
    assertSelection([]);
    assert.equal(f.tableEmpty.hidden, false);
    assert.equal(f.clear.disabled, true);
    f.change(f.tableScope, 'all'); await settle();
    assert.equal(f.visibleIds().length, 81);
    await f.trustedSelect('joint-8', true); await settle();
    f.change(f.tableScope, 'selected'); await settle();
    assertSelection(['joint-8']);
    assertUnchanged(f, data, before);
});

test('matrix navigation reveals hidden candidates while retaining the sort and assigned inspection colors', async () => {
    const f = fixture(groupedPayload()); await settle(); f.change(f.view, 'joint');
    f.change(f.sort, 'metric-desc'); f.change(f.tableScope, 'selected'); await settle();
    const chosen = f.selection(), row = f.screeningRows.get('7_4_7_4');
    f.reveal('7_4_7_4'); await settle();
    assert.equal(f.tableScope.value, 'all'); assert.equal(f.sort.value, 'metric-desc'); assert.deepEqual(f.selection(), chosen);
    assert.equal(row.details.open, true); assert.equal(row.row.scrolledIntoView, true); assert.equal(f.document.activeElement, row.control);
    assert.equal(f.view.value, 'joint');
    for (const id of ['3_1_3_4', '3_1_7_1', '3_1_7_4', '3_4_3_1']) f.select(id, true);
    await settle(); f.change(f.tableScope, 'selected'); f.reveal('7_4_7_4'); await settle();
    assert.equal(row.control.disabled, true); assert.equal(f.document.activeElement, row.summary);
    assert.equal(f.selection().selectedIds.length, 5);
});

test('true zeros, failed schedules, beyond-horizon values, and missing outcomes remain distinct in the joint grid', async () => {
    const data = independentPayload(), key = data.metrics[0].key;
    const [zero, failed, beyond, missing] = data.candidates;
    zero.metrics[key] = {value: 0, count: 3, total: 3};
    failed.simulated = false; failed.metrics[key] = {value: null, count: 0, total: 0};
    beyond.metrics[key] = {value: null, count: 2, total: 3, status: 'beyond_horizon'};
    missing.metrics[key] = {value: 0, count: 0, total: 3};
    data.candidates.splice(5, 1);
    const f = fixture(data, {missingRenderer: true}); await settle(); f.change(f.view, 'joint'); await settle();
    assert.equal(f.matrix.hidden, false); assert.equal(f.plotPanel.hidden, true);
    const cell = matrixCell(f, zero.id); assert.match(cell.html, /<strong>0<\/strong>/); assert.match(cell.description, /3 \/ 3 studies/);
    for (const candidate of [failed, beyond, missing]) assert.doesNotMatch(matrixCell(f, candidate.id).description, /data-combined-shaded/);
    assert.match(matrixCell(f, failed.id).text, /Not simulated/);
    assert.match(matrixCell(f, beyond.id).text, /\*Beyond horizon/);
    assert.match(matrixCell(f, beyond.id).description, /2 \/ 3 studies/);
    assert.match(matrixCell(f, missing.id).text, /Unavailable/);
    assert.match(matrixCell(f, missing.id).description, /0 \/ 3 studies/);
    assert.match(f.matrixTable.innerHTML, /not_requested">Not requested/);
    assert.equal(f.screeningRows.get(zero.id).value.textContent, '0'); assert.equal(f.screeningRows.get(missing.id).value.textContent, '—');
});

test('compact joint cells retain exact availability in hover and link labels across outcomes and status types', async () => {
    const data = independentPayload(), key = 'ivivc.relationship.rmse';
    data.metrics.push({key, group: 'ivivc.relationship', label: 'Relationship RMSE', short_label: 'RMSE',
        quantity_label: 'Response', denominator: 'estimate/truth pairs'});
    data.default_metric_key = key;
    for (const candidate of data.candidates) candidate.metrics[key] = {value: .5, count: 23456, total: 23456};
    const [partial, missing, beyond, failed, complete, censored] = data.candidates;
    partial.metrics[key] = {value: 0, count: 12345, total: 23456};
    missing.metrics[key] = {value: null, count: 0, total: 23456};
    beyond.metrics[key] = {value: null, count: 8, total: 12, status: 'beyond_horizon'};
    failed.simulated = false;
    censored.metrics[key] = {value: null, count: 12, total: 12, status: 'beyond_horizon'};
    const before = JSON.stringify(data), f = fixture(data); await settle();
    assert.equal(f.view.value, 'joint');
    const values = matrixCell(f, partial.id);
    assert.match(values.text, /D01\*0/);
    assert.match(values.description, /12345 \/ 23456 estimate\/truth pairs/);
    const button = values.html.match(/<button([^>]*)>/s)[1];
    assert.match(button, /title="[^"]*12345 \/ 23456 estimate\/truth pairs/);
    assert.match(button, /aria-label="[^"]*12345 \/ 23456 estimate\/truth pairs/);
    assert.match(button, /aria-label="[^"]*Partial availability/);
    assert.match(values.html, /<button[^>]*>D01<span data-combined-matrix-partial aria-hidden="true">\*<\/span><\/button>/);
    assert.match(matrixCell(f, missing.id).text, /Unavailable/);
    assert.match(matrixCell(f, missing.id).description, /0 \/ 23456 estimate\/truth pairs/);
    assert.match(matrixCell(f, beyond.id).text, /\*Beyond horizon/);
    assert.match(matrixCell(f, failed.id).text, /Not simulated/);
    assert.doesNotMatch(matrixCell(f, complete.id).text, /\*/);
    assert.doesNotMatch(matrixCell(f, censored.id).text, /\*/);
    for (const candidate of data.candidates.filter(item => item.origin === 'systematic'))
        assert.doesNotMatch(matrixCell(f, candidate.id).text, /\d+\s*\/\s*\d+|estimate\/truth pairs/);
    assert.match(f.screeningRows.get(partial.id).availability.textContent, /12345 \/ 23456 estimate\/truth pairs/);
    assert.doesNotMatch(f.matrixTable.innerHTML, />Partial</);
    f.change(f.metric, data.metrics[1].key); await settle();
    const width = matrixCell(f, partial.id);
    assert.match(width.text, /D01\*/); assert.doesNotMatch(width.text, /interval points|2\s*\/\s*3/);
    assert.match(width.description, /2 \/ 3 studies/);
    assert.match(width.html.match(/<button([^>]*)>/s)[1], /aria-label="[^"]*2 \/ 3 studies/);
    assertUnchanged(f, data, before);
});

test('all-unavailable matrices retain their requested candidates and no invented numerical shading', async () => {
    const data = independentPayload();
    for (const candidate of data.candidates) for (const key of Object.keys(candidate.metrics))
        candidate.metrics[key] = {value: null, count: 0, total: 3};
    const f = fixture(data); await settle(); f.change(f.view, 'joint'); await settle();
    assert.equal(f.cells().length, 16); assert.equal(f.matrixScale.hidden, true);
    assert.match(f.matrixScaleLabel.textContent, /No available numerical values/);
    assert.doesNotMatch(f.matrixTable.innerHTML, /data-combined-shaded/);
    f.change(f.view, 'plot'); await settle(); assert.deepEqual(f.latest().data, []);
});

test('IVIVC width medians retain study and point counts, including partial points in every study', async () => {
    const data = independentPayload(), key = data.metrics[1].key;
    data.default_metric_key = key;
    for (const candidate of data.candidates) candidate.metrics[key] = {value: 7, count: 3, total: 3,
        interval_points: {count: 6, total: 6}, complete_studies: {count: 3, total: 3}};
    const [partial, fewerStudies, missing, complete, excluded] = data.candidates;
    partial.metrics[key] = {value: 0, count: 3, total: 3,
        interval_points: {count: 3, total: 6}, complete_studies: {count: 0, total: 3}};
    fewerStudies.metrics[key] = {value: 8, count: 2, total: 3,
        interval_points: {count: 4, total: 6}, complete_studies: {count: 2, total: 3}};
    missing.metrics[key] = {value: null, count: 0, total: 3,
        interval_points: {count: 0, total: 6}, complete_studies: {count: 0, total: 3}};
    excluded.simulated = false;
    const before = JSON.stringify(data), f = fixture(data); await settle();
    assert.equal(f.view.value, 'joint');
    const cell = matrixCell(f, partial.id);
    assert.match(cell.text, /D01\*0/);
    assert.doesNotMatch(cell.text, /studies|interval points|\d+\s*\/\s*\d+/);
    assert.match(cell.description, /3 \/ 3 studies; 3 \/ 6 interval points; 0 \/ 3 studies with all widths/);
    assert.match(cell.html.match(/<button([^>]*)>/s)[1], /aria-label="[^"]*3 \/ 6 interval points/);
    assert.equal(f.screeningRows.get(partial.id).row.getAttribute('data-combined-availability-state'), 'partial');
    assert.match(f.screeningRows.get(partial.id).availability.textContent, /3 \/ 3 studies · incomplete intervals/);
    assert.match(matrixCell(f, fewerStudies.id).text, /D02\*/);
    assert.match(matrixCell(f, missing.id).text, /Unavailable/);
    assert.doesNotMatch(matrixCell(f, complete.id).text, /\*/);
    assert.match(matrixCell(f, excluded.id).text, /Not simulated/);
    assert.match(f.outcomeContext.textContent, /within each study, then median across studies/);
    f.change(f.sort, 'metric-asc'); await settle();
    assert.equal(f.screeningIds()[0], partial.id);
    f.change(f.view, 'slice'); await settle();
    const slice = matrixCell(f, partial.id);
    assert.match(slice.description, /3 \/ 6 interval points/);
    assert.match(slice.html, /<button[^>]*>D01<span data-combined-matrix-partial aria-hidden="true">\*<\/span><\/button>/);
    assert.match(slice.html.match(/<button([^>]*)>/s)[1], /aria-label="[^"]*Partial availability/);
    f.change(f.view, 'plot'); f.change(f.scope, 'all'); await settle();
    const trace = f.latest().data.find(item => item.meta.candidate_ids.includes(partial.id));
    const index = trace.meta.candidate_ids.indexOf(partial.id);
    assert.equal(trace.y[index], 0);
    assert.deepEqual(trace.customdata[index].slice(0, 2), [3, 3]);
    assert.match(trace.customdata[index][6], /3 \/ 6 interval points; 0 \/ 3 studies with all widths/);
    assert.match(trace.hovertemplate, /studies/);
    assert.match(trace.hovertemplate, /customdata\[6\]/);
    assert.match(f.latest().layout.yaxis.title.text, /Median interval width/);
    assertUnchanged(f, data, before);
});

test('constant joint values have uniform shading and switching views retains the same native values', async () => {
    const data = independentPayload();
    data.candidates.forEach(candidate => { candidate.metrics[data.metrics[0].key] = {value: .125, count: 3, total: 3}; });
    const f = fixture(data); await settle(); f.change(f.view, 'joint'); await settle();
    const colors = [...f.matrixTable.innerHTML.matchAll(/background-color: (#[0-9a-f]{6})/g)].map(match => match[1]);
    assert.equal(colors.length, 16); assert.equal(new Set(colors).size, 1);
    assert.match(f.matrixScaleLabel.textContent, /All available values are 0.125; uniform shading/);
    assert.doesNotMatch(f.matrixScale.getAttribute('style'), /gradient/);
    f.change(f.view, 'plot'); await settle(); assert.ok(f.points().every(([, , y]) => y === .125));
});

test('axis and environment round trips preserve native values, identities, and selector-safe traces', async () => {
    const data = independentPayload(), before = JSON.stringify(data), f = fixture(data); await settle();
    f.change(f.assessment, 'ivivc.prediction'); f.change(f.view, 'plot'); await settle();
    const chosen = f.selection();
    for (const environment of ['in_vitro', 'in_vivo']) for (const axis of ['replicates', 'measurements', 'additional'])
        for (const scope of ['slice', 'all']) {
            f.change(f.environment, environment); f.change(f.axis, axis); f.change(f.scope, scope); await settle();
            assert.equal(f.target.hidden, false); assert.equal(f.fallback.hidden, true); assertPoints(f, data);
            assert.ok(f.latest().data.every(trace => /^[A-Za-z0-9_-]+$/.test(trace.uid)));
        }
    assert.deepEqual(f.selection(), chosen); assertUnchanged(f, data, before);
});

test('complete availability is compact while exact counts and units remain accessible after metric changes', async () => {
    const data = payload(), key = data.metrics[0].key;
    data.metrics[0].quantity_label = 'Response <fraction> & scale';
    for (const candidate of data.candidates) { candidate.simulated = true; candidate.metrics[key] = {value: .5, count: 3, total: 3}; }
    const f = fixture(data); await settle();
    assert.equal(f.screeningAvailabilityHeading.hidden, true);
    for (const row of f.screeningRows.values()) {
        assert.equal(row.availability.hidden, true); assert.match(row.value.getAttribute('aria-label'), /3 \/ 3 studies/);
        assert.match(row.value.getAttribute('aria-label'), /Response <fraction> & scale/);
    }
    assert.match(f.screeningHeading.getAttribute('title'), /In vivo recovery/);
    f.change(f.metric, data.metrics[1].key); await settle();
    assert.equal(f.screeningAvailabilityHeading.hidden, false);
    assert.match(f.screeningRows.get(data.candidates[0].id).availability.textContent, /5 \/ 8 studies/);
    assert.match(f.target.getAttribute('aria-label'), /median interval width/i);
});

test('joint duplicate cells retain separate design links and escape candidate names', async () => {
    const data = independentPayload(), duplicate = plain(data.candidates[0]);
    duplicate.id = 'duplicate'; duplicate.name = '<img src=x> & "alternate"'; duplicate.metrics[data.metrics[0].key].value = 99;
    data.candidates.push(duplicate);
    const f = fixture(data); await settle(); f.change(f.view, 'joint'); await settle();
    const cell = f.matrixTable.innerHTML.match(/<td data-combined-availability-state="multiple">(.*?)<\/td>/s)[1];
    assert.match(cell, /2 designs/); assert.match(cell, /data-combined-matrix-reveal="duplicate"/);
    assert.match(cell, /<strong>99<\/strong>/); assert.match(cell, /&lt;img src=x&gt; &amp; &quot;alternate&quot;/);
    assert.doesNotMatch(cell, /<img/);
    assert.equal([...cell.matchAll(/data-combined-matrix-partial/g)].length, 2);
    assert.doesNotMatch(cell.replace(/<[^>]*>/g, ''), /2\s*\/\s*3|studies/);
    assert.equal([...cell.matchAll(/aria-label="[^"]*2 \/ 3 studies/g)].length, 2);
});

test('renderer failures keep table values intact and a subsequent view update can recover', async () => {
    const f = fixture(payload()); await settle();
    f.calls.fail = true; f.change(f.axis, 'replicates'); await settle();
    assert.equal(f.target.hidden, true); assert.equal(f.fallback.hidden, false); assert.equal(f.visibleIds().length, 3);
    f.calls.fail = false; f.change(f.axis, 'measurements'); await settle();
    assert.equal(f.target.hidden, false); assert.equal(f.fallback.hidden, true);
    const missing = fixture(payload(), {missingRenderer: true}); await settle();
    assert.equal(missing.fallback.hidden, false); assert.match(missing.status.textContent, /Numerical values/);
});

test('disposal removes visual and selection listeners while reinitialization reads the current selection', async () => {
    const f = fixture(payload()); await settle();
    f.select('candidate-1', true);
    const status = f.tableStatus.textContent, ids = f.screeningIds(), draws = f.calls.draws.length;
    assert.match(status, /2 selected/);
    f.window.DesignCombinedComparison.dispose(f.holder);
    await f.trustedClear(); await settle();
    assert.equal(f.tableStatus.textContent, status);
    assert.deepEqual(f.selection().selectedIds, []);
    f.change(f.axis, 'replicates'); f.change(f.sort, 'metric-desc'); f.toggle(true); await settle();
    assert.equal(f.calls.draws.length, draws); assert.deepEqual(f.screeningIds(), ids);
    const row = f.screeningRows.get('candidate-0'); f.reveal('candidate-0'); assert.equal(row.details.open, false);
    f.window.DesignCombinedComparison.initialize(f.holder); await settle();
    assert.match(f.tableStatus.textContent, /0 selected/);
    f.change(f.tableScope, 'selected');
    assert.deepEqual(f.visibleIds(), []);
    await f.trustedSelect('candidate-1', true); await settle();
    assert.deepEqual(f.visibleIds(), ['candidate-1']);
    assert.match(f.tableStatus.textContent, /1 selected/);
});
