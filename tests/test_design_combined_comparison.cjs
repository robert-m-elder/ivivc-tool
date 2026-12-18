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
            {key: 'ivivc.prediction.mean_interval_width', label: 'Target prediction — mean interval width',
                group: 'ivivc.prediction', short_label: 'Mean interval width', axis_label: 'Mean interval width',
                quantity_label: 'Response', denominator: 'interval points'},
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
                'ivivc.prediction.mean_interval_width': {value: index === 0 ? .25 : null,
                    count: index === 0 ? 5 : 0, total: index === 2 ? 0 : 8},
            },
        })),
    };
}

// Most existing assertions exercise the N-by-n slice; joint cases opt in below.
function fixture(data = payload(), {missingRenderer = false, layout = 'slice'} = {}) {
    const document = {activeElement: null};
    class Element {
        constructor(attribute = '') {
            this.attributes = {[attribute]: ''}; this.children = []; this.listeners = {};
            this.dataset = {}; this.parentElement = null; this.textContent = ''; this.value = '';
            this.hidden = false; this.disabled = true; this.checked = false;
            this.ownerDocument = document; this.scrollTop = 0; this.scrollLeft = 0;
        }
        get textContent() { return this._text + this.children.map(child => child.textContent).join(''); }
        set textContent(value) { this._text = String(value); this.children = []; this._html = ''; }
        get innerHTML() { return this._html || this.textContent; }
        set innerHTML(value) { this._html = String(value); this._text = ''; this.children = []; }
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
    }
    const holder = new Element('data-combined-result'), root = holder.append(new Element('data-combined-comparison'));
    const add = (attribute, parent = root) => parent.append(new Element(attribute));
    const encoded = add('data-combined-comparison-data'); encoded.textContent = JSON.stringify(data);
    const sharedControls = add('data-combined-comparison-controls');
    const assessment = add('data-combined-comparison-assessment', sharedControls);
    const environmentField = add('data-combined-effort-environment-field', sharedControls);
    const environment = add('data-combined-effort-environment', environmentField), metric = add('data-combined-effort-metric', sharedControls);
    const description = add('data-combined-comparison-description');
    const countsContext = add('data-combined-counts-context');
    const outcomeContext = add('data-combined-outcome-context');
    outcomeContext.setAttribute('id', 'combined-outcome-context');
    metric.setAttribute('aria-describedby', 'combined-outcome-context');
    const axis = add('data-combined-effort-axis'), scope = add('data-combined-view-scope', sharedControls);
    for (const value of ['slice', 'all', 'selected']) add('value', scope).setAttribute('value', value);
    const sort = add('data-combined-screening-sort'), tableStatus = add('data-combined-screening-status');
    const tableEmpty = add('data-combined-screening-empty'), clear = add('data-combined-inspection-clear');
    const screening = add('data-combined-screening');
    const screeningHeading = add('data-combined-screening-heading', screening);
    const screeningAvailabilityHeading = add('data-combined-screening-availability-heading', screening);
    const screeningBody = add('data-combined-screening-body', screening);
    const screeningRows = new Map();
    for (const candidate of data.candidates) {
        const row = add('data-combined-screening-row', screeningBody);
        row.setAttribute('data-combined-screening-row', candidate.id);
        const details = add('data-combined-candidate-details', row); details.open = false;
        const summary = add('data-combined-candidate-summary', details);
        const name = add('data-screening-name', summary); name.textContent = candidate.name;
        const control = add('data-combined-inspection-select', row);
        control.setAttribute('data-combined-inspection-select', candidate.id);
        screeningRows.set(candidate.id, {row, control, details, summary,
            value: add('data-combined-screening-value', row),
            availability: add('data-combined-screening-availability', row)});
    }
    const matrix = add('data-combined-matrix');
    const matrixLayoutField = add('data-combined-matrix-layout-field', matrix);
    const matrixLayout = add('data-combined-matrix-layout', matrixLayoutField); matrixLayout.value = layout;
    const matrixLegend = add('data-combined-matrix-legend', matrix);
    const matrixScale = add('data-combined-matrix-scale', matrixLegend), matrixScaleLabel = add('data-combined-matrix-scale-label', matrixLegend);
    const matrixHelp = add('data-combined-matrix-help', matrix);
    const companionField = add('data-combined-companion-field', sharedControls);
    const companionLabel = add('data-combined-companion-label', companionField);
    const companion = add('data-combined-companion-select', companionField);
    const matrixTable = add('data-combined-matrix-table', matrix);
    add('data-combined-matrix-caption', matrix); add('data-combined-matrix-status', matrix);
    const availability = add('data-combined-effort-availability'), panel = add('data-combined-effort-panel');
    const plot = add('data-combined-effort-plot', panel); plot.setAttribute('data-design-plot', '');
    const target = add('data-design-plot-target', plot); target.hidden = true;
    const fallback = add('data-design-plot-fallback', plot), status = add('data-design-plot-status', plot);
    const calls = {draws: [], purges: [], resizes: [], fail: false};
    const window = {fetch() { throw new Error('Changing a result view must not request a calculation.'); }};
    if (!missingRenderer) {
        const rendered = new WeakMap();
        const cleanup = target => {
            // Plotly 3.0.1 uses old UIDs in unescaped .cb<uid> cleanup selectors.
            for (const trace of rendered.get(target) || [])
                if (!/^[A-Za-z0-9_-]+$/.test(trace.uid))
                    throw new SyntaxError('Invalid cleanup selector: .cb' + trace.uid);
        };
        const draw = (target, traces, layout) => {
            calls.draws.push(plain({data: traces, layout}));
            cleanup(target);
            if (calls.fail) return Promise.reject(new Error('Plot renderer failed'));
            rendered.set(target, traces);
            return Promise.resolve();
        };
        window.Plotly = {react: draw, newPlot: draw, purge: target => {
            calls.purges.push(target); cleanup(target); rendered.delete(target);
        },
            Plots: {resize: target => { calls.resizes.push(target); return Promise.resolve(); }}};
        vm.runInNewContext(renderer, {window, console: {warn() {}}});
    }
    vm.runInNewContext(views, {window});
    vm.runInNewContext(source, {window});
    vm.runInNewContext(inspection, {window});
    window.DesignCombinedComparison.initialize(holder);
    window.DesignCombinedInspection.initialize(holder);
    // Same initialization order as the calculation controller, with the real
    // shared renderer handling queueing, replacement, and fallback behavior.
    window.DesignPlots?.initialize(holder);
    return {holder, root, assessment, environment, environmentField, metric, description, countsContext,
        companionField, companionLabel, outcomeContext, axis, scope, matrix, companion,
        matrixTable, panel, target, fallback, status, encoded, availability, calls, window,
        matrixLayout, matrixLayoutField, matrixLegend, matrixScale, matrixScaleLabel, matrixHelp,
        screening, screeningHeading, screeningAvailabilityHeading, screeningRows, sort, tableStatus, tableEmpty, clear, document,
        selection: () => plain(window.DesignCombinedInspection.getSelection(holder)),
        screeningIds: () => screening.querySelectorAll('[data-combined-screening-row]')
            .map(row => row.getAttribute('data-combined-screening-row')),
        visibleIds: () => screening.querySelectorAll('[data-combined-screening-row]')
            .filter(row => !row.hidden).map(row => row.getAttribute('data-combined-screening-row')),
        latest: () => calls.draws.at(-1),
        points: () => calls.draws.at(-1).data.flatMap(trace => trace.x.map((x, index) =>
            [trace.meta.candidate_ids[index], x, trace.y[index], trace.customdata[index].slice(0, 2)])),
        cells: () => [...(matrixTable.innerHTML || '').matchAll(/data-combined-matrix-candidate="([^"]*)"/g)].map(match => match[1]),
        select(id, checked) { const control = screeningRows.get(id).control;
            control.checked = checked; control.dispatchEvent({type: 'change', bubbles: true}); },
        reveal(id) {
            const button = add('data-combined-matrix-reveal', matrixTable);
            button.setAttribute('data-combined-matrix-reveal', id);
            button.dispatchEvent({type: 'click', bubbles: true});
        },
        change(field, value) {
            if (field === metric) {
                const group = window.DesignCombinedViews.assessments(data).find(item => item.metric_keys.includes(value));
                if (group && assessment.value !== group.key) {
                    assessment.value = group.key; assessment.dispatchEvent({type: 'change', bubbles: true});
                }
            }
            field.value = value; field.dispatchEvent({type: 'change', bubbles: true}); }};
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
        ['ivivc.relationship.mean_interval_width', 'ivivc.relationship', 'Mean interval width'],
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

test('assessment selection locks recovery counts to the correct environment and restricts metric choices', async () => {
    const data = assessmentPayload(), before = JSON.stringify(data), f = fixture(data);
    await settle();
    assert.equal(f.assessment.value, 'recovery.in_vitro');
    assert.equal(f.environment.value, 'in_vitro'); assert.equal(f.environment.disabled, true);
    assert.equal(f.environmentField.hidden, true);
    assert.match(f.metric.innerHTML, /endpoint-0.time/); assert.doesNotMatch(f.metric.innerHTML, /in_vivo|ivivc/);
    assert.equal(f.companionLabel.textContent, 'Fixed in vivo counts');
    assert.match(f.latest().layout.xaxis.title.text, /In vitro/);
    for (const [id, x] of f.points()) assert.equal(x, data.candidates.find(item => item.id === id).effort.in_vitro.additional);
    f.change(f.assessment, 'recovery.in_vivo'); await settle();
    assert.equal(f.environment.value, 'in_vivo'); assert.equal(f.environmentField.hidden, true);
    assert.doesNotMatch(f.metric.innerHTML, /in_vitro|ivivc/);
    f.change(f.environment, 'in_vitro'); await settle();
    assert.equal(f.environment.value, 'in_vivo');
    assert.match(f.latest().layout.xaxis.title.text, /In vivo/);
    assert.equal(f.screeningIds().length, 17);
    assert.equal(f.encoded.textContent, before); assert.equal(JSON.stringify(data), before);
});

test('assessment round trips retain explicit metrics, carry compatible metrics, and keep endpoint metrics with recovery', async () => {
    const f = fixture(assessmentPayload()); await settle();
    f.change(f.metric, 'recovery.in_vitro.mean_curve_interval_width');
    f.change(f.assessment, 'recovery.in_vivo'); await settle();
    assert.equal(f.metric.value, 'recovery.in_vivo.mean_curve_interval_width');
    f.change(f.metric, 'recovery.in_vivo.integrated_rmse');
    f.change(f.assessment, 'recovery.in_vitro'); await settle();
    assert.equal(f.metric.value, 'recovery.in_vitro.mean_curve_interval_width');
    f.change(f.metric, 'recovery.in_vitro.endpoint-0.time');
    assert.equal(f.assessment.value, 'recovery.in_vitro');
    f.change(f.assessment, 'ivivc.relationship'); await settle();
    assert.equal(f.metric.value, 'ivivc.relationship.rmse');
    f.change(f.assessment, 'recovery.in_vivo'); await settle();
    assert.equal(f.metric.value, 'recovery.in_vivo.integrated_rmse');
    f.change(f.assessment, 'recovery.in_vitro'); await settle();
    assert.equal(f.metric.value, 'recovery.in_vitro.endpoint-0.time');
});

test('inverse-response dependencies stay on in vivo counts while joint outputs remember the shared exploration and companion', async () => {
    const data = assessmentPayload({inverse: true}), before = JSON.stringify(data), f = fixture(data);
    await settle(); f.select(data.candidates.at(-1).id, true);
    const selection = f.selection();
    f.change(f.assessment, 'ivivc.prediction'); f.change(f.environment, 'in_vitro');
    f.change(f.companion, '7:4'); await settle();
    assert.equal(f.environmentField.hidden, false); assert.equal(f.environment.disabled, false);
    const jointCells = f.cells();
    f.change(f.assessment, 'ivivc.relationship'); await settle();
    assert.equal(f.environment.value, 'in_vivo'); assert.equal(f.environmentField.hidden, true);
    assert.match(f.description.textContent, /in vivo fit.*fit availability/);
    assert.match(f.latest().layout.title.text, /in vivo time at response levels/);
    f.change(f.metric, 'ivivc.relationship.mean_interval_width'); await settle();
    assert.equal(f.environment.value, 'in_vivo');
    f.change(f.assessment, 'ivivc.prediction'); await settle();
    assert.equal(f.environment.value, 'in_vitro'); assert.equal(f.companion.value, '7:4');
    assert.deepEqual(f.cells(), jointCells); assert.deepEqual(f.selection(), selection);
    assert.equal(JSON.stringify(data), before); assert.equal(f.encoded.textContent, before);
});

test('a fixed outcome environment never falls back to the other environment count grid', async () => {
    const data = assessmentPayload();
    data.default_metric_key = 'recovery.in_vivo.integrated_rmse';
    for (const candidate of data.candidates) {
        if (candidate.allocation) delete candidate.allocation.in_vivo;
        candidate.effort.in_vivo = {additional: 0, measurements: 0, replicates: null};
    }
    const f = fixture(data); await settle();
    assert.equal(f.environment.value, 'in_vivo'); assert.equal(f.matrix.hidden, true);
    assert.equal(f.scope.value, 'all'); assert.equal(f.scope.disabled, false);
    assert.equal(f.scope.querySelector('[value="slice"]').disabled, true);
    assert.match(f.countsContext.textContent, /No systematic count grid/);
    assert.ok(f.points().length); assert.ok(f.points().every(([, x]) => x === 0));
    assert.equal(f.screeningIds().length, 17);
    f.change(f.assessment, 'ivivc.relationship'); await settle();
    assert.equal(f.environment.value, 'in_vitro'); assert.equal(f.environmentField.hidden, true);
    assert.equal(f.matrix.hidden, false);
});

function visibleScreening(row) {
    return [row.value, row.availability].filter(cell => !cell.hidden).map(cell => cell.textContent).join(' ');
}

function screeningDescription(row, attribute) {
    return [row.row, row.value, row.availability].map(element =>
        element.getAttribute(attribute) || (attribute === 'title' && element.title) || '').join(' ');
}

function matrixCell(fixture, id) {
    const cell = [...fixture.matrixTable.innerHTML.matchAll(/<td data-combined-matrix-candidate="([^"]*)"([^>]*)>(.*?)<\/td>/gs)]
        .find(match => match[1] === id);
    assert.ok(cell, 'Requested matrix candidate remains present: ' + id);
    return {description: cell[2], html: cell[3], visible: cell[3].replace(/<[^>]*>/g, '')};
}

function matrixCaption(fixture) {
    const match = fixture.matrixTable.innerHTML.match(/<caption([^>]*)>(.*?)<\/caption>/s);
    assert.ok(match, 'The matrix retains its caption.');
    return {attributes: match[1], visible: match[2].replace(/<[^>]*>/g, '')};
}

for (const [control, values] of [['axis', ['replicates', 'measurements', 'additional']], ['scope', ['all', 'slice']]]) {
    test(control + ' dropdown round trips keep the plot visible and retain candidate values', async () => {
        const data = independentPayload(), before = JSON.stringify(data), f = fixture(data);
        const check = () => {
            assert.equal(f.target.hidden, false);
            assert.equal(f.fallback.hidden, true);
            const selected = data.candidates.filter(candidate => f.scope.value === 'all' ||
                candidate.origin !== 'systematic' || f.cells().includes(candidate.id));
            const expected = selected.map(candidate => {
                const value = candidate.metrics[f.metric.value];
                return [candidate.id, candidate.effort.in_vivo[f.axis.value], value.value, [value.count, value.total]];
            });
            const byId = ([a], [b]) => a.localeCompare(b);
            assert.deepEqual(f.points().sort(byId), expected.sort(byId));
        };
        await settle();
        check();
        for (const value of values) {
            f.change(f[control], value);
            await settle();
            check();
        }
        assert.equal(f.encoded.textContent, before);
        assert.equal(JSON.stringify(data), before);
    });
}

test('plot retains candidate identity, native values, and study or point counts when axes change', async () => {
    const data = payload(), before = JSON.stringify(data), f = fixture(data);
    await settle();
    assert.equal(f.calls.draws.length, 1);
    assert.deepEqual(f.points(),
        [['candidate-0', 3, .4, [3, 4]], ['candidate-1', 3, .3, [2, 4]]]);
    assert.equal(f.latest().data[0].customdata[0][2], '&lt;b&gt;Candidate A&lt;/b&gt;');
    const firstView = f.latest().layout.uirevision;
    f.change(f.metric, 'ivivc.prediction.mean_interval_width');
    f.change(f.environment, 'in_vitro');
    f.change(f.axis, 'measurements');
    await settle();
    assert.deepEqual(f.points(),
        [['candidate-0', 20, .25, [5, 8]]]);
    assert.notEqual(f.latest().layout.uirevision, firstView);
    assert.equal(JSON.stringify(data), before);
    assert.equal(f.encoded.textContent, before);
});

test('fixed zero-effort candidates retain usable precision without inventing an error', async () => {
    const data = payload();
    data.candidates = [data.candidates[0]];
    data.candidates[0].effort = {
        in_vitro: {measurements: 0, additional: 0, replicates: null},
        in_vivo: {measurements: 0, additional: 0, replicates: null}};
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

test('noncrossing endpoint medians remain explicit in tables and gaps in the effort plot', async () => {
    const data = independentPayload();
    const metric = {key: 'recovery.in_vivo.endpoint-1.time', label: 'In vivo — Median T90 time',
        quantity_label: 'In vivo time units', denominator: 'studies with valid endpoint outcomes'};
    data.metrics.push(metric);
    data.default_metric_key = metric.key;
    for (const candidate of data.candidates) candidate.metrics[metric.key] = {
        value: 12, display: '12', status: 'resolved', count: 4, total: 4};
    const beyond = data.candidates[0], invalid = data.candidates[1];
    beyond.metrics[metric.key] = {value: null, display: 'Beyond horizon',
        status: 'beyond_horizon', count: 3, total: 4};
    invalid.metrics[metric.key] = {value: null, display: '—',
        status: 'unavailable', count: 0, total: 4};
    const before = JSON.stringify(data), f = fixture(data);
    await settle();
    const beyondRow = f.screeningRows.get(beyond.id), invalidRow = f.screeningRows.get(invalid.id);
    assert.equal(beyondRow.value.textContent, 'Beyond horizon');
    assert.equal(beyondRow.row.getAttribute('data-combined-availability-state'), 'beyond_horizon');
    assert.match(beyondRow.availability.textContent, /3\s*\/\s*4/);
    assert.doesNotMatch(beyondRow.availability.textContent, /unavailable/i);
    assert.equal(invalidRow.value.textContent, '—');
    assert.equal(invalidRow.row.getAttribute('data-combined-availability-state'), 'unavailable');
    assert.match(invalidRow.availability.textContent, /unavailable/i);
    const cell = f.matrixTable.innerHTML.match(new RegExp('<td data-combined-matrix-candidate="' +
        beyond.id + '"[^>]*>(.*?)</td>'))[1];
    assert.match(cell, /Beyond horizon/);
    assert.match(cell, /3 \/ 4/);
    assert.equal(f.points().some(point => (point[0] === beyond.id || point[0] === invalid.id) &&
        point[2] !== null), false);
    assert.ok(f.points().some(point => point[2] === 12));
    assert.equal(JSON.stringify(data), before);
    assert.equal(f.encoded.textContent, before);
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

test('independent matrix slices and plot axes retain exact candidates without changing stored results', async () => {
    const data = independentPayload(), before = JSON.stringify(data), f = fixture(data);
    await settle();
    const expected = (side, times, replicates) => data.candidates.filter(candidate =>
        candidate.origin === 'systematic' && candidate.allocation[side].number_of_times === times &&
        candidate.allocation[side].replicates === replicates).map(candidate => candidate.id).sort();
    assert.equal(f.matrix.hidden, false);
    assert.deepEqual(f.cells().sort(), expected('in_vitro', 3, 1));
    assert.deepEqual(f.points().map(point => point[0]).sort(), [...f.cells(), 'candidate-0'].sort());
    f.change(f.companion, '7:4');
    f.change(f.axis, 'replicates');
    await settle();
    assert.deepEqual(f.cells().sort(), expected('in_vitro', 7, 4));
    for (const [id, x, y] of f.points()) {
        const candidate = data.candidates.find(item => item.id === id);
        assert.equal(x, candidate.effort.in_vivo.replicates);
        assert.equal(y, candidate.metrics[f.metric.value].value);
    }
    f.change(f.metric, 'ivivc.prediction.mean_interval_width');
    f.change(f.environment, 'in_vitro');
    f.change(f.companion, '7:4');
    await settle();
    assert.equal(f.environment.value, 'in_vitro');
    assert.deepEqual(f.cells().sort(), expected('in_vivo', 7, 4));
    f.change(f.environment, 'in_vivo');
    await settle();
    assert.equal(f.companion.value, '7:4');
    assert.deepEqual(f.cells().sort(), expected('in_vitro', 7, 4));
    f.change(f.scope, 'all');
    f.change(f.metric, 'ivivc.prediction.mean_interval_width');
    await settle();
    assert.equal(f.latest().data.length, 2);
    assert.equal(f.points().length, 17);
    assert.ok(f.latest().data.every(trace => trace.mode === 'markers'));
    assert.equal(f.cells().length, 4);
    assert.equal(f.encoded.textContent, before);
    assert.equal(JSON.stringify(data), before);
});

test('numerical matrix remains available without plotting and distinguishes true zero from missing outcomes', () => {
    const data = independentPayload();
    const zero = data.candidates[0], unavailable = data.candidates[1];
    zero.metrics[data.metrics[0].key].value = 0;
    unavailable.simulated = false;
    unavailable.effort = {in_vitro: null, in_vivo: null};
    unavailable.status = 'Not simulated';
    unavailable.problems = [{side: 'In vivo', message: '<img> unavailable schedule'}];
    for (const metric of data.metrics) unavailable.metrics[metric.key] = {value: null, count: 0, total: 0};
    const f = fixture(data, {missingRenderer: true});
    assert.equal(f.matrix.hidden, false);
    assert.ok(f.cells().includes(zero.id));
    assert.ok(f.cells().includes(unavailable.id));
    const cell = id => f.matrixTable.innerHTML.match(new RegExp('<td data-combined-matrix-candidate="' + id + '"[^>]*>(.*?)</td>'))[1];
    assert.match(cell(zero.id), /<strong>0<\/strong>/);
    assert.match(cell(unavailable.id), /<strong>—<\/strong>/);
    assert.equal(f.screeningRows.get(zero.id).value.textContent, '0');
    assert.equal(f.screeningRows.get(unavailable.id).value.textContent, '—');
    assert.match(visibleScreening(f.screeningRows.get(unavailable.id)), /not simulated/i);
    assert.deepEqual(f.screeningIds(), data.candidates.map(candidate => candidate.id));
    assert.equal(f.matrixTable.innerHTML.includes('<img>'), false);
    assert.equal(f.target.hidden, true);
    assert.equal(f.fallback.hidden, false);
    const retained = f.matrixTable.innerHTML;
    f.window.DesignCombinedComparison.dispose(f.holder);
    f.change(f.companion, '7:4');
    assert.equal(f.matrixTable.innerHTML, retained);
});

test('short plot axes retain the full outcome and units in hover and accessible descriptions', async () => {
    const data = payload();
    data.metrics[0].axis_label = 'IRMSE';
    data.metrics[1].axis_label = 'Interval width';
    data.metrics[1].quantity_label = 'Concentration (mg/L)';
    const f = fixture(data);
    for (const metric of data.metrics) {
        f.change(f.metric, metric.key);
        await settle();
        assert.equal(f.latest().layout.yaxis.title.text, metric.axis_label);
        const description = f.target.getAttribute('aria-label');
        assert.ok(description.includes(metric.label));
        assert.ok(description.includes(metric.quantity_label));
        for (const trace of f.latest().data) {
            assert.ok(trace.hovertemplate.includes(metric.label));
            assert.ok(trace.hovertemplate.includes(metric.quantity_label));
        }
    }
});

test('the server-selected outcome is shared by the compact table, matrix, and effort plot', async () => {
    const data = independentPayload();
    const metric = {key: 'ivivc.relationship.rmse', label: 'Relationship RMSE',
        quantity_label: 'Response', denominator: 'estimate/truth pairs'};
    data.metrics.push(metric);
    for (const candidate of data.candidates) candidate.metrics[metric.key] = {value: .125, count: 3, total: 4};
    data.default_metric_key = metric.key;
    const f = fixture(data);
    await settle();
    const first = data.candidates[0];
    assert.equal(f.metric.value, metric.key);
    assert.equal(f.screeningHeading.textContent, 'Selected outcome');
    assert.ok(f.screeningHeading.getAttribute('title').includes(metric.label));
    assert.ok(f.screeningHeading.getAttribute('aria-label').includes(metric.quantity_label));
    assert.ok(f.matrixTable.innerHTML.includes(metric.label));
    assert.equal(Number(f.screeningRows.get(first.id).value.textContent),
        Number(first.metrics[metric.key].value.toPrecision(6)));
    assert.match(visibleScreening(f.screeningRows.get(first.id)), /3\s*\/\s*4.*estimate\/truth pairs/i);
    assert.equal(f.points().find(point => point[0] === first.id)[2], first.metrics[metric.key].value);

    // Old saved payloads and an unknown preference still choose a usable error.
    for (const defaultKey of [undefined, 'no-longer-present']) {
        const legacy = payload();
        if (defaultKey !== undefined) legacy.default_metric_key = defaultKey;
        const older = fixture(legacy);
        await settle();
        assert.equal(older.metric.value, legacy.metrics[0].key);
        assert.equal(older.screeningHeading.textContent, 'Selected outcome');
        assert.ok(older.screeningHeading.getAttribute('title').includes(legacy.metrics[0].label));
    }
});

test('outcome and view changes preserve every screening row and the real inspection selection', async () => {
    const data = independentPayload();
    data.metrics[0].quantity_label = 'Fraction dissolved';
    data.metrics[1].quantity_label = 'Concentration (mg/L)';
    const failed = data.candidates[1];
    failed.simulated = false; failed.status = 'Not simulated';
    failed.effort = {in_vitro: null, in_vivo: null};
    for (const metric of data.metrics) failed.metrics[metric.key] = {value: null, count: 0, total: 0};
    const before = JSON.stringify(data), f = fixture(data);
    await settle();
    f.select(failed.id, true);
    f.select(data.candidates.at(-1).id, true);
    const selection = f.selection(), rows = [...f.screeningRows.values()];
    const ids = data.candidates.map(candidate => candidate.id);
    const initialValue = rows[0].value.textContent;
    const checkStable = () => {
        assert.deepEqual(f.screeningIds(), ids);
        assert.deepEqual(f.selection(), selection);
        for (const row of rows) {
            assert.equal(f.screening.querySelector('[data-combined-screening-row="' +
                row.row.getAttribute('data-combined-screening-row') + '"]'), row.row);
            assert.equal(row.row.querySelector('[data-combined-inspection-select]'), row.control);
            const id = row.row.getAttribute('data-combined-screening-row');
            assert.equal(row.row.hidden, f.scope.value === 'slice' && !f.cells().includes(id) && id !== data.candidates.at(-1).id);
            assert.equal(row.control.checked, selection.selectedIds.includes(row.control.dataset.combinedInspectionSelect));
        }
        assert.equal(f.matrix.hidden, false);
        assert.equal(f.target.hidden, false);
        assert.equal(f.encoded.textContent, before);
        assert.equal(JSON.stringify(data), before);
    };
    checkStable();
    f.change(f.metric, data.metrics[1].key);
    await settle();
    assert.equal(f.screeningHeading.textContent, 'Selected outcome');
    assert.ok(f.screeningHeading.getAttribute('title').includes(data.metrics[1].label));
    assert.ok(f.screeningHeading.getAttribute('aria-label').includes('Concentration (mg/L)'));
    assert.equal(f.screeningHeading.getAttribute('aria-label').includes('Fraction dissolved'), false);
    assert.notEqual(rows[0].value.textContent, initialValue);
    assert.match(visibleScreening(rows[0]), /2\s*\/\s*3.*interval points/i);
    assert.match(visibleScreening(f.screeningRows.get(failed.id)), /not simulated/i);
    checkStable();
    for (const [control, value] of [[f.companion, '7:4'], [f.axis, 'replicates'],
        [f.scope, 'all'], [f.environment, 'in_vitro'], [f.scope, 'slice'],
        [f.metric, data.metrics[0].key]]) {
        f.change(control, value);
        await settle();
        checkStable();
    }
    assert.equal(rows[0].value.textContent, initialValue);
    assert.match(visibleScreening(rows[0]), /2\s*\/\s*3.*studies/i);
    assert.ok(f.cells().length < f.screeningIds().length);
});

test('compact labels retain full outcome context without changing selections or numerical results', async () => {
    const data = independentPayload();
    data.metrics[0].label = 'In vivo curve recovery — Median integrated RMSE';
    data.metrics[0].quantity_label = 'Response <fraction> & scale';
    data.metrics[1].quantity_label = 'Concentration (mg/L)';
    const before = JSON.stringify(data), f = fixture(data);
    await settle();
    f.select(data.candidates.at(-1).id, true);
    const selected = f.selection();
    for (const [metric, expected] of [[data.metrics[0], 'In vivo · Median IRMSE'],
                                    [data.metrics[1], 'Independent target predictions · Mean interval width']]) {
        f.change(f.metric, metric.key);
        await settle();
        assert.equal(f.screeningHeading.textContent, 'Selected outcome');
        for (const attribute of ['title', 'aria-label']) {
            assert.ok(f.screeningHeading.getAttribute(attribute).includes(metric.label));
            assert.ok(f.screeningHeading.getAttribute(attribute).includes(metric.quantity_label));
        }
        assert.ok(f.outcomeContext.textContent.includes(metric.quantity_label));
        assert.equal(f.metric.getAttribute('aria-describedby'), 'combined-outcome-context');
        const caption = matrixCaption(f);
        assert.ok(caption.visible.includes(expected));
        assert.equal(caption.visible.includes(metric.label), false);
        assert.equal(caption.visible.includes(metric.quantity_label), false);
        assert.ok(caption.attributes.includes(metric.label));
        assert.ok(caption.attributes.includes(metric.quantity_label.replace(/&/g, '&amp;')
            .replace(/</g, '&lt;').replace(/>/g, '&gt;')));
        assert.ok(f.latest().layout.title.text.includes(expected));
        assert.equal(f.latest().layout.title.text.includes(metric.quantity_label), false);
        assert.ok(f.target.getAttribute('aria-label').includes(metric.label));
        assert.ok(f.target.getAttribute('aria-label').includes(metric.quantity_label));
        for (const row of f.screeningRows.values()) {
            const description = row.value.getAttribute('aria-label');
            assert.ok(description.includes(metric.label));
            assert.ok(description.includes(metric.quantity_label));
        }
        for (const [id, , value, counts] of f.points()) {
            const expectedValue = data.candidates.find(candidate => candidate.id === id).metrics[metric.key];
            assert.equal(value, expectedValue.value);
            assert.deepEqual(counts, [expectedValue.count, expectedValue.total]);
        }
        f.change(f.environment, 'in_vitro');
        f.change(f.scope, 'all');
        await settle();
        assert.ok(matrixCaption(f).visible.includes(expected));
        assert.deepEqual(f.selection(), selected);
        assert.equal(f.encoded.textContent, before);
        assert.equal(JSON.stringify(data), before);
        f.change(f.environment, 'in_vivo');
        f.change(f.scope, 'slice');
        await settle();
    }
});

test('complete counts stay accessible while zero, partial, missing, and empty outcomes remain distinct', async () => {
    const data = independentPayload(), [complete, incomplete] = data.metrics;
    for (const candidate of data.candidates) candidate.metrics[complete.key] = {value: .5, count: 3, total: 3};
    const [zero, countZero, missing, empty] = data.candidates;
    zero.metrics[complete.key].value = 0;
    zero.metrics[incomplete.key] = {value: 0, count: 1234567, total: 2345678};
    countZero.metrics[incomplete.key] = {value: 0, count: 0, total: 8};
    delete missing.metrics[incomplete.key];
    empty.metrics[incomplete.key] = {value: 0, count: 0, total: 0};
    const f = fixture(data);
    await settle();
    const assertComplete = () => {
        assert.equal(f.screeningAvailabilityHeading.hidden, true);
        for (const row of f.screeningRows.values()) {
            assert.equal(row.availability.hidden, true);
            assert.equal(row.row.getAttribute('data-combined-availability-state'), 'complete');
            assert.doesNotMatch(visibleScreening(row), /3\s*\/\s*3/);
            for (const attribute of ['title', 'aria-label'])
                assert.match(screeningDescription(row, attribute), /3\s*\/\s*3.*studies/i);
        }
        for (const id of f.cells()) {
            const cell = matrixCell(f, id);
            assert.doesNotMatch(cell.visible, /3\s*\/\s*3/);
            for (const attribute of ['title', 'aria-label'])
                assert.match(cell.description.match(new RegExp(attribute + '="([^"]*)"'))?.[1] || '',
                    /3\s*\/\s*3.*studies/i);
        }
        assert.equal(f.screeningRows.get(zero.id).value.textContent, '0');
        assert.equal(matrixCell(f, zero.id).visible.trim(), '0');
    };
    assertComplete();
    f.change(f.metric, incomplete.key);
    await settle();
    assert.equal(f.screeningAvailabilityHeading.hidden, false);
    assert.equal(f.screeningRows.get(zero.id).value.textContent, '0');
    const exactCounts = /1234567\s*\/\s*2345678.*interval points/i;
    const zeroRow = f.screeningRows.get(zero.id), zeroCell = matrixCell(f, zero.id);
    assert.match(visibleScreening(zeroRow), exactCounts);
    assert.match(zeroCell.visible, exactCounts);
    for (const attribute of ['title', 'aria-label']) {
        assert.match(screeningDescription(zeroRow, attribute), exactCounts);
        assert.match(zeroCell.description.match(new RegExp(attribute + '="([^"]*)"'))?.[1] || '', exactCounts);
    }
    for (const candidate of [countZero, missing, empty]) {
        const row = f.screeningRows.get(candidate.id);
        assert.equal(row.value.textContent, '—');
        assert.equal(row.row.getAttribute('data-combined-availability-state'), 'unavailable');
        assert.equal(row.availability.hidden, false);
        assert.ok(row.availability.textContent.trim().length > 0);
        assert.ok(matrixCell(f, candidate.id).visible.includes('—'));
        // Connected systematic series may retain this ID as a gap, but never
        // turn an unavailable value into a plotted zero.
        assert.equal(f.points().some(point => point[0] === candidate.id && Number.isFinite(point[2])), false);
    }
    assert.match(visibleScreening(f.screeningRows.get(countZero.id)), /0\s*\/\s*8.*interval points/i);
    assert.match(visibleScreening(f.screeningRows.get(empty.id)), /unavailable/i);
    f.change(f.metric, complete.key);
    await settle();
    assertComplete();
});

test('plot and table share slices and selected scope while hidden selections and colors survive changes', async () => {
    const data = independentPayload(), before = JSON.stringify(data), f = fixture(data);
    await settle();
    const named = data.candidates.at(-1).id;
    const initial = ['3_1_3_1', '3_1_3_4', '3_1_7_1', '3_1_7_4', named];
    assert.deepEqual(f.visibleIds(), initial);
    assert.match(f.tableStatus.textContent, /Showing 5 of 17 designs/);
    assert.equal(f.scope.parentElement.getAttribute('data-combined-comparison-controls'), '');
    const offSlice = '7_4_7_4';
    f.change(f.scope, 'all'); await settle();
    assert.equal(f.visibleIds().length, 17);
    f.select(offSlice, true); await settle();
    const chosen = f.selection();
    assert.ok(chosen.selectedIds.includes(offSlice));
    f.change(f.scope, 'slice'); await settle();
    assert.deepEqual(f.visibleIds(), initial);
    assert.deepEqual(f.selection(), chosen);
    assert.match(f.tableStatus.textContent, /2 selected \(1 outside view\)/);
    const grid = f.cells();
    f.change(f.scope, 'selected'); await settle();
    assert.deepEqual(f.visibleIds(), chosen.selectedIds);
    assert.deepEqual(new Set(f.points().map(point => point[0])), new Set(chosen.selectedIds));
    assert.ok(f.latest().data.every(trace => trace.mode === 'markers'));
    assert.deepEqual(f.cells(), grid);
    f.change(f.companion, '7:4'); f.change(f.sort, 'metric-desc');
    f.change(f.metric, data.metrics[1].key); f.change(f.environment, 'in_vitro');
    await settle();
    assert.equal(f.scope.value, 'selected');
    assert.deepEqual(new Set(f.visibleIds()), new Set(chosen.selectedIds));
    assert.deepEqual(f.selection(), chosen);
    for (const id of chosen.selectedIds) assert.equal(f.screeningRows.get(id).control.checked, true);
    assert.equal(f.encoded.textContent, before); assert.equal(JSON.stringify(data), before);
});

test('table sorting reuses rows and open details, follows the metric, and restores input order', async () => {
    const data = independentPayload(), before = JSON.stringify(data), f = fixture(data);
    await settle(); f.change(f.scope, 'all'); await settle();
    const selection = f.selection(), rows = [...f.screeningRows.values()];
    const focused = f.screeningRows.get(data.candidates[0].id);
    focused.details.open = true; focused.control.focus(); f.screening.scrollTop = 72;
    const plot = f.latest(), draws = f.calls.draws.length;
    f.change(f.sort, 'metric-asc'); await settle();
    const ids = f.screeningIds();
    assert.equal(ids[0], '7_4_7_4');
    assert.equal(f.calls.draws.length, draws); assert.equal(f.latest(), plot);
    assert.equal(f.document.activeElement, focused.control); assert.equal(f.screening.scrollTop, 72);
    assert.equal(focused.details.open, true);
    f.change(f.sort, 'metric-desc'); await settle();
    assert.equal(f.screeningIds()[0], data.candidates.at(-1).id);
    f.change(f.sort, 'in_vivo-replicates'); await settle();
    const counts = f.screeningIds().map(id => data.candidates.find(item => item.id === id).effort.in_vivo);
    assert.ok(counts.every((item, index) => !index || counts[index - 1].replicates < item.replicates ||
        counts[index - 1].replicates === item.replicates && counts[index - 1].additional <= item.additional));
    f.change(f.sort, 'input'); await settle();
    assert.deepEqual(f.screeningIds(), data.candidates.map(item => item.id));
    for (const row of rows) {
        assert.equal(f.screening.querySelector('[data-combined-screening-row="' + row.control.dataset.combinedInspectionSelect + '"]'), row.row);
        assert.equal(row.row.querySelector('[data-combined-inspection-select]'), row.control);
    }
    assert.deepEqual(f.selection(), selection);
    assert.equal(JSON.stringify(data), before); assert.equal(f.encoded.textContent, before);
});

test('Show selected follows deselection, the inspection limit, clear, and an empty selection without a grid', async () => {
    const data = independentPayload(), f = fixture(data);
    await settle(); f.change(f.scope, 'all');
    for (const candidate of data.candidates.slice(1, 6)) f.select(candidate.id, true);
    await settle();
    assert.equal(f.selection().selectedIds.length, 5);
    assert.equal(f.screeningRows.get(data.candidates[5].id).control.checked, false);
    f.change(f.scope, 'selected'); await settle();
    assert.equal(f.visibleIds().length, 5); assert.equal(f.tableEmpty.hidden, true);
    const [first, second] = f.visibleIds(), control = f.screeningRows.get(first).control;
    control.focus(); f.select(first, false); await settle();
    assert.equal(f.screeningRows.get(first).row.hidden, true);
    assert.equal(f.document.activeElement, f.screeningRows.get(second).control);
    assert.equal(f.points().some(point => point[0] === first), false);
    f.clear.dispatchEvent({type: 'click', bubbles: true}); await settle();
    assert.deepEqual(f.visibleIds(), []); assert.deepEqual(f.selection().selectedIds, []);
    assert.equal(f.tableEmpty.hidden, false); assert.equal(f.screeningAvailabilityHeading.hidden, true);
    assert.match(f.tableStatus.textContent, /Showing 0 of 17 designs · 0 selected/);
    assert.deepEqual(f.latest().data, []);
    f.change(f.scope, 'all'); await settle();
    assert.equal(f.visibleIds().length, 17); assert.equal(f.tableEmpty.hidden, true);

    const namedOnly = fixture(payload()); await settle();
    assert.equal(namedOnly.scope.querySelector('[value="slice"]').disabled, true);
    assert.equal(namedOnly.scope.disabled, false);
    namedOnly.change(namedOnly.scope, 'selected'); await settle();
    assert.deepEqual(namedOnly.visibleIds(), namedOnly.selection().selectedIds);
    const last = namedOnly.visibleIds()[0];
    namedOnly.screeningRows.get(last).control.focus(); namedOnly.select(last, false); await settle();
    assert.equal(namedOnly.document.activeElement, namedOnly.scope);
    assert.equal(namedOnly.tableEmpty.hidden, false);
});

test('metric sorting responds to outcome changes and ignores availability exceptions outside the filtered view', async () => {
    const data = independentPayload();
    data.candidates.at(-1).metrics[data.metrics[1].key].value = 0;
    const f = fixture(data);
    await settle(); f.change(f.scope, 'all'); f.change(f.sort, 'metric-asc'); await settle();
    assert.equal(f.screeningIds()[0], '7_4_7_4');
    f.change(f.metric, data.metrics[1].key); await settle();
    assert.equal(f.screeningIds()[0], data.candidates.at(-1).id);
    assert.equal(f.sort.value, 'metric-asc');

    const complete = independentPayload();
    for (const candidate of complete.candidates) candidate.metrics[complete.metrics[0].key] = {value: .5, count: 3, total: 3};
    const missing = complete.candidates.at(-2);
    missing.metrics[complete.metrics[0].key] = {value: null, count: 0, total: 3};
    const g = fixture(complete); await settle();
    assert.equal(g.screeningRows.get(missing.id).row.hidden, true);
    assert.equal(g.screeningAvailabilityHeading.hidden, true);
    g.change(g.scope, 'all'); await settle();
    assert.equal(g.screeningAvailabilityHeading.hidden, false);
    g.change(g.sort, 'metric-desc'); await settle();
    assert.equal(g.screeningIds().at(-1), missing.id);
    const status = g.tableStatus.textContent, ids = g.screeningIds();
    g.select(missing.id, true);
    g.window.DesignCombinedComparison.dispose(g.holder);
    await settle();
    assert.equal(g.tableStatus.textContent, status);
    g.change(g.sort, 'input');
    assert.deepEqual(g.screeningIds(), ids);
});

test('independent sweeps default to the full joint matrix while plot and table retain their shared slice', async () => {
    const data = independentPayload(), before = JSON.stringify(data), f = fixture(data, {layout: ''});
    await settle();
    assert.equal(f.matrixLayout.value, 'joint'); assert.equal(f.matrixLayoutField.hidden, false);
    assert.equal(f.matrixTable.getAttribute('data-combined-matrix-mode'), 'joint');
    assert.equal(f.cells().length, 16); assert.equal(f.visibleIds().length, 5); assert.equal(f.points().length, 5);
    assert.match(f.matrixTable.innerHTML, /In vitro \(N, n\)/);
    assert.match(f.matrixTable.innerHTML, /colspan="4">In vivo \(N, n\)/);
    assert.match(f.matrixTable.innerHTML, /scope="row" aria-label="In vitro: N = 7, n = 4"/);
    assert.match(f.matrixTable.innerHTML, /scope="col" aria-label="In vivo: N = 3, n = 4"/);
    assert.equal(f.cells().includes(data.candidates.at(-1).id), false);
    assert.match(f.countsContext.textContent, /Plot and table slice/);
    const cells = f.cells(), chosen = f.selection();
    for (const [field, value] of [[f.companion, '7:4'], [f.scope, 'all'], [f.scope, 'selected']]) {
        f.change(field, value); await settle(); assert.deepEqual(f.cells(), cells);
    }
    const draws = f.calls.draws.length;
    f.change(f.matrixLayout, 'slice'); await settle();
    assert.equal(f.cells().length, 4); assert.equal(f.matrixLegend.hidden, true);
    assert.equal(f.calls.draws.length, draws);
    f.change(f.matrixLayout, 'joint'); await settle();
    assert.deepEqual(f.cells(), cells); assert.deepEqual(f.selection(), chosen);
    assert.equal(f.calls.draws.length, draws);
    assert.equal(JSON.stringify(data), before); assert.equal(f.encoded.textContent, before);
});

test('joint matrix outcomes follow assessment dependencies without rotating or collapsing the allocation axes', async () => {
    const data = assessmentPayload({inverse: true}), relationship = 'ivivc.relationship.rmse';
    for (const candidate of data.candidates) if (candidate.origin === 'systematic')
        candidate.metrics[relationship] = {value: candidate.allocation.in_vivo.number_of_times / 100, count: 3, total: 3};
    const before = JSON.stringify(data), f = fixture(data, {layout: 'joint'});
    await settle(); const ids = f.cells();
    for (const key of ['recovery.in_vitro', 'recovery.in_vivo', 'ivivc.relationship', 'ivivc.prediction']) {
        f.change(f.assessment, key); await settle();
        assert.equal(f.cells().length, 16); assert.deepEqual(f.cells(), ids);
        for (const id of ids) {
            const candidate = data.candidates.find(item => item.id === id), cell = matrixCell(f, id);
            assert.ok(cell.description.includes(data.metrics.find(item => item.key === f.metric.value).label));
            assert.ok(cell.html.includes('<strong>' + Number(candidate.metrics[f.metric.value].value.toPrecision(6)) + '</strong>'));
        }
        if (key === 'ivivc.relationship') {
            assert.equal(f.environment.value, 'in_vivo'); assert.equal(f.environmentField.hidden, true);
            assert.match(f.description.textContent, /In vitro sampling can affect fit availability/);
            const a = matrixCell(f, '3_1_7_4'), b = matrixCell(f, '7_4_7_4');
            const shade = cell => cell.description.match(/background-color: (#[0-9a-f]{6})/)[1];
            assert.match(a.visible, /0\.07/); assert.match(b.visible, /0\.07/);
            assert.equal(shade(a), shade(b));
        }
    }
    assert.equal(JSON.stringify(data), before); assert.equal(f.encoded.textContent, before);
});

test('joint cells preserve zeros, availability denominators, beyond-horizon status, and unrequested combinations without plotting', async () => {
    const data = independentPayload(), metric = data.metrics[0].key;
    for (const candidate of data.candidates) candidate.metrics[metric] = {value: .5, count: 3, total: 3};
    const [zero, failed, beyond, missing] = data.candidates;
    zero.metrics[metric].value = 0;
    failed.simulated = false; failed.metrics[metric] = {value: null, count: 0, total: 0};
    beyond.metrics[metric] = {value: null, count: 2, total: 3, status: 'beyond_horizon'};
    missing.metrics[metric] = {value: 0, count: 0, total: 3};
    data.candidates.splice(5, 1);
    const f = fixture(data, {layout: 'joint', missingRenderer: true}); await settle();
    assert.equal(f.matrix.hidden, false); assert.equal(f.fallback.hidden, false);
    const zeroCell = matrixCell(f, zero.id);
    assert.match(zeroCell.visible, /D01.*0/); assert.match(zeroCell.description, /data-combined-shaded/);
    assert.match(zeroCell.description, /3 \/ 3 studies/);
    for (const candidate of [failed, beyond, missing]) assert.doesNotMatch(matrixCell(f, candidate.id).description, /data-combined-shaded/);
    assert.match(matrixCell(f, failed.id).visible, /Not simulated/);
    assert.match(matrixCell(f, beyond.id).visible, /Beyond horizon.*2 \/ 3 studies/);
    assert.match(matrixCell(f, missing.id).visible, /—Unavailable.*0 \/ 3 studies/);
    assert.match(f.matrixTable.innerHTML, /data-combined-availability-state="not_requested">Not requested/);
    assert.match(f.matrixScaleLabel.textContent, /Range: 0 to 0.5/);
    const emptyData = independentPayload();
    for (const candidate of emptyData.candidates) for (const key of Object.keys(candidate.metrics))
        candidate.metrics[key] = {value: null, count: 0, total: 3};
    const empty = fixture(emptyData, {layout: 'joint'}); await settle();
    assert.equal(empty.matrix.hidden, false); assert.equal(empty.cells().length, 16);
    assert.equal(empty.matrixScale.hidden, true); assert.match(empty.matrixScaleLabel.textContent, /No available numerical values/);
    assert.doesNotMatch(empty.matrixTable.innerHTML, /data-combined-shaded/);
});

test('constant joint values use uniform shading and a truthful scale while layout is unavailable for other sweep modes', async () => {
    const data = independentPayload();
    for (const candidate of data.candidates) candidate.metrics[data.metrics[0].key] = {value: .125, count: 3, total: 3};
    const f = fixture(data, {layout: 'joint'}); await settle();
    const colors = [...f.matrixTable.innerHTML.matchAll(/background-color: (#[0-9a-f]{6})/g)].map(match => match[1]);
    assert.equal(colors.length, 16); assert.equal(new Set(colors).size, 1);
    assert.match(f.matrixScaleLabel.textContent, /All available values are 0.125; uniform shading/);
    assert.doesNotMatch(f.matrixScale.getAttribute('style'), /gradient/);
    f.change(f.companion, '7:4'); f.change(f.scope, 'selected'); await settle();
    assert.equal(f.cells().length, 16); assert.equal(f.matrixLegend.hidden, false);
    for (const mode of ['matched', 'in_vitro', 'in_vivo']) {
        const otherData = independentPayload();
        otherData.candidates.forEach(candidate => { if (candidate.origin === 'systematic') candidate.sweep_mode = mode; });
        const other = fixture(otherData, {layout: 'joint'}); await settle();
        assert.equal(other.matrixLayoutField.hidden, true); assert.equal(other.matrixLayout.disabled, true);
        assert.equal(other.matrixTable.getAttribute('data-combined-matrix-mode'), 'slice');
    }
    const named = fixture(payload(), {layout: 'joint'}); await settle();
    assert.equal(named.matrix.hidden, true); assert.equal(named.matrixLayoutField.hidden, true);
});

test('joint cell navigation reveals filtered rows and preserves sorting, inspection colors, and the five-design limit', async () => {
    const data = independentPayload(), before = JSON.stringify(data), f = fixture(data, {layout: 'joint'});
    await settle(); f.change(f.sort, 'metric-desc'); await settle();
    const targetId = '7_4_7_4', row = f.screeningRows.get(targetId), chosen = f.selection();
    assert.equal(row.row.hidden, true);
    f.reveal(targetId); await settle();
    assert.equal(f.scope.value, 'all'); assert.equal(f.sort.value, 'metric-desc');
    assert.equal(row.row.hidden, false); assert.equal(row.details.open, true);
    assert.equal(row.row.scrolledIntoView, true); assert.equal(f.document.activeElement, row.control);
    assert.deepEqual(f.selection(), chosen); assert.equal(row.control.checked, false);
    for (const candidate of data.candidates.slice(1, 5)) f.select(candidate.id, true);
    await settle(); assert.equal(f.selection().selectedIds.length, 5);
    const fullSelection = f.selection();
    f.change(f.scope, 'selected'); await settle(); f.reveal(targetId); await settle();
    assert.equal(row.control.disabled, true); assert.equal(f.document.activeElement, row.summary);
    assert.deepEqual(f.selection(), fullSelection);
    assert.equal(JSON.stringify(data), before); assert.equal(f.encoded.textContent, before);
    row.details.open = false;
    f.window.DesignCombinedComparison.dispose(f.holder);
    f.reveal(targetId); await settle(); assert.equal(row.details.open, false);
});

test('joint duplicate cells keep each value and design link separate and escape all candidate text', async () => {
    const data = independentPayload(), duplicate = plain(data.candidates[0]);
    duplicate.id = 'duplicate'; duplicate.name = '<img src=x> & "alternate"';
    duplicate.metrics[data.metrics[0].key].value = 99;
    data.candidates.push(duplicate);
    const f = fixture(data, {layout: 'joint'}); await settle();
    const cell = f.matrixTable.innerHTML.match(/<td data-combined-availability-state="multiple">(.*?)<\/td>/s)[1];
    assert.match(cell, /2 designs/); assert.match(cell, /data-combined-matrix-reveal="3_1_3_1"/);
    assert.match(cell, /data-combined-matrix-reveal="duplicate"/); assert.match(cell, /<strong>99<\/strong>/);
    assert.match(cell, /&lt;img src=x&gt; &amp; &quot;alternate&quot;/);
    assert.doesNotMatch(cell, /<img/);
});
