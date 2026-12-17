'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');
const source = fs.readFileSync(path.join(__dirname, '../static/js/design-combined-inspection.js'), 'utf8');
const renderer = fs.readFileSync(path.join(__dirname, '../static/js/design-plots.js'), 'utf8');
const timelineBuilder = fs.readFileSync(path.join(__dirname, '../static/js/design-timeline-figure.js'), 'utf8');
const plain = value => JSON.parse(JSON.stringify(value));
const settle = () => new Promise(resolve => setImmediate(resolve));

function payload() {
    return {candidates: ['A <tag>', 'B & name', 'C "name"', 'Unavailable <design>', 'Zero result'].map((name, index) => ({
        id: 'design-' + index, name, simulated: index !== 3,
        status: index === 3 ? 'Not simulated' : 'Simulated',
        problems: index === 3 ? [{side: 'In vivo', status: 'infeasible', message: '<img> timing failure'}] : [],
        metrics: {recovery: {value: index === 3 ? null : index === 4 ? 0 : .1 + index, count: index === 3 ? 0 : 3, total: 4}},
    }))};
}

function figure(kind) {
    const reference = {type: 'scatter', name: 'Central generating reference', x: [0, 2, 5], y: [1, .6, .2],
        line: {color: '#20313d', dash: 'dash'}, meta: {role: 'reference'}};
    const indices = kind === 'recovery' ? [0, 1, 4] : [0, 2, 4];
    const medians = indices.map(index => ({
        type: 'scatter', mode: 'lines', name: 'Unrelated displayed label', legendgroup: 'old-' + index,
        x: kind === 'recovery' ? [0, 2, 5] : [0.9, 0.5, 0.1],
        y: index === 4 ? [0, 0, 0] : [1 + index, null, .2 + index],
        line: {color: '#abcdef', dash: index === 1 ? 'dot' : 'solid'}, marker: {color: '#abcdef'},
        meta: {role: 'candidate', candidate_id: 'design-' + index,
            ...(kind === 'recovery' ? {component: 'median'} : {})},
    }));
    const bands = kind === 'recovery' ? medians.filter(trace => trace.meta.candidate_id !== 'design-4').flatMap(trace =>
        ['range_lower', 'range_upper'].map((component, index) => ({...trace,
            y: trace.y.map(value => value === null ? null : value + (index ? .1 : -.1)),
            showlegend: false, line: {width: 0},
            ...(index ? {fill: 'tonexty', fillcolor: 'rgba(1,2,3,0.13)'} : {hoverinfo: 'skip'}),
            meta: {...trace.meta, component},
        }))) : [];
    return {data: [...bands, ...(kind === 'recovery' ? [reference] : []), ...medians],
        layout: {title: {text: kind}, xaxis: {title: {text: 'Native coordinate'}},
        yaxis: {title: {text: 'Native quantity'}}}};
}

function timelineInspection(environment, data) {
    const completed = environment === 'in_vitro' ?
        [{time: 0, completed: true, completed_rows: 1, completed_units: null}] : [];
    return {schema_version: 1, schedule_data: {completed_points: completed,
        schedules: data.candidates.map((candidate, index) => {
            const available = candidate.simulated || environment === 'in_vitro';
            const points = [];
            if (available) for (const time of environment === 'in_vitro' ? [0, .75] : [2, 8])
                points.push({time, completed: false, new_replicates: index + 1});
            return {id: candidate.id, name: candidate.name, available, simulated: candidate.simulated,
                status: available ? 'available' : 'infeasible', message: available ? '' : 'No generated schedule', points};
        })}};
}

function fixture(data = payload(), {missingRenderer = false, missingTimelineBuilder = false, fail = false, figures = {}} = {}) {
    class Element {
        constructor(tagName = 'div', attributes = {}) {
            this.tagName = tagName.toUpperCase(); this.attributes = {...attributes}; this.children = [];
            this.listeners = {}; this.parentElement = null; this.dataset = {}; this.hidden = false;
            this.disabled = false; this.checked = false; this.open = false; this._text = '';
            this.properties = new Map(); this.style = {setProperty: (name, value) => this.properties.set(name, value),
                getPropertyValue: name => this.properties.get(name) || ''};
            for (const [name, value] of Object.entries(attributes)) this.setAttribute(name, value);
        }
        get textContent() { return this._text + this.children.map(child => child.textContent).join(''); }
        set textContent(value) { this._text = String(value); this.children = []; }
        get innerHTML() { return this._html || this.textContent; }
        set innerHTML(value) { this._html = String(value); this._text = ''; this.children = []; }
        append(child) { child.parentElement = this; this.children.push(child); return child; }
        appendChild(child) { return this.append(child); }
        replaceChildren(...children) { this.children = []; this._text = ''; children.forEach(child => this.append(child)); }
        matches(selector) {
            return selector.split(',').some(part => {
                part = part.trim();
                if (!part.startsWith('[')) return part.toUpperCase() === this.tagName;
                const match = part.match(/^\[([^=\]]+)(?:="([^"]*)")?\]$/);
                return match && Object.hasOwn(this.attributes, match[1]) &&
                    (match[2] === undefined || this.attributes[match[1]] === match[2]);
            });
        }
        closest(selector) { return this.matches(selector) ? this : this.parentElement?.closest(selector) || null; }
        querySelectorAll(selector) {
            return this.children.flatMap(child => [...(child.matches(selector) ? [child] : []), ...child.querySelectorAll(selector)]);
        }
        querySelector(selector) { return this.querySelectorAll(selector)[0] || null; }
        getAttribute(name) { return this.attributes[name] ?? null; }
        setAttribute(name, value) {
            this.attributes[name] = String(value);
            if (name.startsWith('data-')) this.dataset[name.slice(5).replace(/-([a-z])/g, (_, letter) => letter.toUpperCase())] = String(value);
        }
        removeAttribute(name) { delete this.attributes[name]; }
        addEventListener(type, listener) { (this.listeners[type] ||= new Set()).add(listener); }
        removeEventListener(type, listener) { this.listeners[type]?.delete(listener); }
        dispatchEvent(event) {
            event.target ||= this; event.preventDefault ||= () => {};
            for (const listener of this.listeners[event.type] || []) listener(event);
            if (event.bubbles && this.parentElement) this.parentElement.dispatchEvent(event);
        }
    }
    const holder = new Element(), root = holder.append(new Element('div', {'data-combined-result': ''}));
    const add = (attribute, parent = root, value = '', tag = 'div') => parent.append(new Element(tag, {[attribute]: value}));
    const encoded = add('data-combined-comparison-data'); encoded.textContent = JSON.stringify(data);
    const status = add('data-combined-inspection-status');
    const clear = add('data-combined-inspection-clear', root, '', 'button'); clear.disabled = true;
    const screening = add('data-combined-screening');
    screening.setAttribute('id', 'combined-screening-table'); screening.setAttribute('tabindex', '0');
    const all = add('data-combined-all-outcomes', root, '', 'details');
    const controls = new Map(), details = new Map(), swatches = new Map(), overviewRows = [];
    for (const candidate of [...data.candidates].reverse()) {
        const overviewRow = add('data-overview-candidate', screening, candidate.id); overviewRows.push(overviewRow);
        const control = add('data-combined-inspection-select', overviewRow, candidate.id, 'input'); control.disabled = true;
        controls.set(candidate.id, control);
        swatches.set(candidate.id, add('data-combined-inspection-swatch', overviewRow, candidate.id));
        const detail = add('data-combined-inspection-candidate', root, candidate.id);
        detail.textContent = candidate.name; details.set(candidate.id, detail);
    }
    const empty = add('data-combined-inspection-empty'); empty.hidden = true;
    const matrix = add('data-combined-matrix'); matrix.textContent = 'Complete matrix retained';
    const sourcePanel = add('data-combined-source'); sourcePanel.textContent = 'Shared sources retained';
    const charts = {};
    function chart(kind, inspected) {
        const outer = inspected ? add('data-combined-inspection-chart', root, kind) : add('data-unfiltered-chart', root, kind);
        const chartStatus = add('data-combined-inspection-chart-status', outer);
        const plot = add('data-design-plot', outer);
        const target = add('data-design-plot-target', plot); target.hidden = true; target.id = 'plot-' + kind;
        const spec = add('data-design-plot-spec', plot); spec.textContent = JSON.stringify(figures[kind] || figure(kind));
        const fallback = add('data-design-plot-fallback', plot); const svg = fallback.append(new Element('svg'));
        svg.textContent = 'ALL_CANDIDATE_SVG';
        const plotStatus = add('data-design-plot-status', plot);
        return {outer, plot, target, encoded: spec, fallback, plotStatus, status: chartStatus};
    }
    charts.recovery = chart('recovery', true); charts.ivivc = chart('ivivc', true);
    charts.performance = chart('performance', false);
    const recoveryKeys = new Map();
    for (const candidate of data.candidates) {
        // Templates emit rows only for partial or unavailable outcomes.
        if (!['design-1', 'design-3'].includes(candidate.id)) continue;
        const row = add('data-combined-inspection-candidate', root, candidate.id, 'p');
        const swatch = add('data-combined-inspection-swatch', row, candidate.id, 'span');
        swatch.hidden = true;
        const label = row.append(new Element('strong')); label.textContent = candidate.name;
        recoveryKeys.set(candidate.id, {row, swatch, label});
    }
    for (const side of ['in_vitro', 'in_vivo']) {
        const outer = add('data-combined-inspection-timeline', root, side);
        const encoded = add('data-combined-timeline-data', outer);
        encoded.textContent = JSON.stringify(timelineInspection(side, data));
        const chartStatus = add('data-combined-inspection-chart-status', outer);
        const plot = add('data-design-plot', outer);
        const target = add('data-design-plot-target', plot); target.hidden = true; target.id = 'timeline-' + side;
        const fallback = add('data-design-plot-fallback', plot);
        const table = fallback.append(new Element('table'));
        const fallbackRows = new Map();
        for (const schedule of JSON.parse(encoded.textContent).schedule_data.schedules) {
            const row = add('data-combined-inspection-candidate', table, schedule.id, 'tr');
            row.textContent = JSON.stringify(schedule.points);
            fallbackRows.set(schedule.id, row);
        }
        const plotStatus = add('data-design-plot-status', plot);
        charts[side] = {outer, plot, target, encoded, fallback, fallbackRows, plotStatus, status: chartStatus};
    }
    const calls = {draws: [], purges: [], resizes: [], fail, defer: null};
    const window = {fetch() { throw new Error('Inspection must not request a calculation.'); }};
    const context = {window, console: {warn() {}}, document: {createElement: tag => new Element(tag)},
        CustomEvent: class {constructor(type, options = {}) {this.type = type; Object.assign(this, options);}}};
    if (!missingRenderer) {
        const draw = (target, traces, layout) => {
            calls.draws.push({target, ...plain({data: traces, layout})});
            if (calls.defer && calls.defer.target === target) {const pending = calls.defer; calls.defer = null; return pending.promise;}
            return calls.fail ? Promise.reject(new Error('Rendering failed')) : Promise.resolve();
        };
        window.Plotly = {react: draw, newPlot: draw, purge: target => calls.purges.push(target),
            Plots: {resize: target => {calls.resizes.push(target); return Promise.resolve();}}};
        vm.runInNewContext(renderer, context);
    }
    if (!missingTimelineBuilder) vm.runInNewContext(timelineBuilder, context);
    vm.runInNewContext(source, context);
    const initialize = () => {window.DesignCombinedInspection.initialize(holder); window.DesignPlots?.initialize(holder);};
    initialize();
    return {holder, root, encoded, status, clear, screening, all, controls, details, swatches, overviewRows, empty,
        matrix, sourcePanel, charts, recoveryKeys, calls, window, initialize,
        selection: () => plain(window.DesignCombinedInspection.getSelection(root)),
        latest: kind => calls.draws.filter(call => call.target === charts[kind].target).at(-1),
        change(id, checked) {const control = controls.get(id); control.checked = checked; control.dispatchEvent({type: 'change', bubbles: true});},
        click(element) {element.dispatchEvent({type: 'click', bubbles: true});},
    };
}

const candidateIds = figure => [...new Set(figure.data.filter(trace => trace.meta?.role === 'candidate').map(trace => trace.meta.candidate_id))];
const schedules = figure => figure.data.filter(trace => trace.meta?.kind === 'schedule');
const scheduleIds = figure => schedules(figure).map(trace => trace.meta.schedule_id);

test('IVIVC medians and ranges share selection colors while the central relation remains independent', async () => {
    const ivivc = figure('recovery');
    const reference = ivivc.data.find(trace => trace.meta.role === 'reference');
    reference.meta.component = 'central_relation';
    const median = ivivc.data.find(trace => trace.meta.component === 'median' && trace.meta.candidate_id === 'design-0');
    median.error_y = {array: [.1, null, .2], arrayminus: [.1, null, .2], color: '#abcdef'};
    const original = JSON.stringify(ivivc), f = fixture(payload(), {figures: {ivivc}});
    await settle();
    const check = () => {
        const spec = f.latest('ivivc');
        for (const trace of spec.data.filter(trace => trace.meta.role === 'candidate')) {
            const color = f.selection().colors[trace.meta.candidate_id];
            assert.equal(trace.legendgroup, trace.meta.candidate_id);
            assert.equal(trace.line.color, color);
            if (trace.error_y) assert.equal(trace.error_y.color, color);
            if (trace.fill) {
                const rgb = [1, 3, 5].map(start => parseInt(color.slice(start, start + 2), 16)).join(',');
                assert.ok(trace.fillcolor.includes(rgb));
            }
        }
        assert.equal(spec.data.filter(trace => trace.meta.component === 'central_relation').length, 1);
        assert.equal(spec.layout.legend.groupclick, 'togglegroup');
    };
    check();
    f.change('design-1', true); await settle(); check();
    f.change('design-0', false); await settle(); check();
    assert.deepEqual(candidateIds(f.latest('ivivc')), ['design-1']);
    f.click(f.clear); await settle(); check();
    assert.deepEqual(candidateIds(f.latest('ivivc')), []);
    assert.equal(f.latest('recovery').data.length, 0);
    f.change('design-0', true); await settle(); check();
    assert.equal(JSON.stringify(ivivc), original);
    assert.equal(f.charts.ivivc.encoded.textContent, original);
});

test('direct inspection checkboxes preserve native values and leave the complete comparison unchanged', async () => {
    const data = payload(), before = JSON.stringify(data), f = fixture(data);
    const original = Object.fromEntries(Object.entries(f.charts).map(([key, chart]) => [key, chart.encoded.textContent]));
    await settle();
    assert.deepEqual(f.selection().selectedIds, ['design-0']);
    assert.deepEqual(candidateIds(f.latest('recovery')), ['design-0']);
    assert.ok([...f.controls.values()].every(control => !control.disabled));
    f.change('design-1', true); f.change('design-2', true);
    await settle();
    assert.deepEqual(candidateIds(f.latest('recovery')), ['design-0', 'design-1']);
    assert.deepEqual(candidateIds(f.latest('ivivc')), ['design-0', 'design-2']);
    for (const kind of ['recovery', 'ivivc']) for (const trace of f.latest(kind).data) {
        const retained = JSON.parse(original[kind]).data.find(row => row.meta?.candidate_id === trace.meta?.candidate_id &&
            row.meta?.role === trace.meta?.role && row.meta?.component === trace.meta?.component);
        assert.deepEqual(trace.x, retained.x); assert.deepEqual(trace.y, retained.y);
        if (trace.meta.role === 'candidate') assert.equal(trace.line.color, f.selection().colors[trace.meta.candidate_id]);
        else assert.deepEqual(trace.line, retained.line);
    }
    for (const side of ['in_vitro', 'in_vivo']) {
        assert.deepEqual(scheduleIds(f.latest(side)), f.selection().selectedIds);
        const saved = JSON.parse(original[side]).schedule_data;
        for (const trace of schedules(f.latest(side))) {
            const schedule = saved.schedules.find(row => row.id === trace.meta.schedule_id);
            assert.deepEqual(trace.x, [...saved.completed_points, ...schedule.points].map(point => point.time));
            assert.equal(trace.marker.color, f.selection().colors[schedule.id]);
        }
    }
    assert.notDeepEqual(schedules(f.latest('in_vitro'))[0].x, schedules(f.latest('in_vivo'))[0].x);
    assert.deepEqual([...f.details].filter(([, row]) => !row.hidden).map(([id]) => id).sort(), ['design-0', 'design-1', 'design-2']);
    assert.ok(f.overviewRows.every(row => !row.hidden));
    assert.equal(f.matrix.textContent, 'Complete matrix retained'); assert.equal(f.matrix.hidden, false);
    assert.equal(f.sourcePanel.hidden, false);
    assert.deepEqual(candidateIds(f.latest('performance')), ['design-0', 'design-2', 'design-4']);
    assert.equal(f.all.open, false);
    for (const [key, chart] of Object.entries(f.charts)) assert.equal(chart.encoded.textContent, original[key]);
    assert.equal(f.encoded.textContent, before); assert.equal(JSON.stringify(data), before);
});

test('selection is limited to five with stable retained colors, reusable slots, and an empty selection', async () => {
    const data = payload();
    data.candidates.push({...data.candidates[0], id: 'design-5', name: 'Sixth requested design'});
    const f = fixture(data); await settle();
    for (const id of ['design-1', 'design-2', 'design-3', 'design-4']) f.change(id, true);
    await settle();
    const before = f.selection();
    assert.deepEqual(before.selectedIds, ['design-0', 'design-1', 'design-2', 'design-3', 'design-4']);
    assert.equal(new Set(Object.values(before.colors)).size, 5);
    assert.equal(f.controls.get('design-3').checked, true);
    assert.equal(f.details.get('design-3').hidden, false);
    assert.equal(f.controls.get('design-5').disabled, true);
    for (const side of ['in_vitro', 'in_vivo']) {
        assert.deepEqual(scheduleIds(f.latest(side)), before.selectedIds);
        for (const trace of schedules(f.latest(side)))
            assert.equal(trace.marker.color, before.colors[trace.meta.schedule_id]);
    }
    f.change('design-5', true); await settle();
    assert.deepEqual(f.selection(), before); assert.equal(f.controls.get('design-5').checked, false);
    f.change('design-0', false); f.change('design-5', true); await settle();
    assert.deepEqual(f.selection().selectedIds, ['design-1', 'design-2', 'design-3', 'design-4', 'design-5']);
    for (const id of ['design-1', 'design-2', 'design-3', 'design-4']) assert.equal(f.selection().colors[id], before.colors[id]);
    assert.equal(f.selection().colors['design-5'], before.colors['design-0']);
    for (const side of ['in_vitro', 'in_vivo']) {
        assert.deepEqual(scheduleIds(f.latest(side)), f.selection().selectedIds);
        for (const trace of schedules(f.latest(side)))
            assert.equal(trace.marker.color, f.selection().colors[trace.meta.schedule_id]);
    }
    assert.deepEqual(f.latest('recovery').data.find(trace => trace.meta?.candidate_id === 'design-4').y, [0, 0, 0]);
    const afterReplacement = f.selection();
    f.click(f.clear); await settle();
    assert.deepEqual(f.selection().selectedIds, []);
    assert.ok([...f.controls.values()].every(control => !control.checked && !control.disabled));
    assert.ok([...f.details.values()].every(row => row.hidden));
    assert.equal(f.empty.hidden, false);
    for (const kind of ['recovery', 'ivivc', 'in_vitro', 'in_vivo']) assert.deepEqual(f.latest(kind).data, []);
    for (const id of [...afterReplacement.selectedIds].reverse()) f.change(id, true);
    await settle();
    assert.deepEqual(f.selection(), afterReplacement);
    assert.equal(f.empty.hidden, true);
    assert.equal(f.controls.get('design-0').disabled, true);
});

test('a failed first candidate stays selected and assessment failures do not hide other usable outcomes', async () => {
    const data = payload(); data.candidates.unshift(data.candidates.splice(3, 1)[0]);
    const f = fixture(data); await settle();
    assert.deepEqual(f.selection().selectedIds, ['design-3']);
    assert.equal(f.details.get('design-3').hidden, false);
    assert.deepEqual(candidateIds(f.latest('recovery')), []);
    assert.deepEqual(f.latest('recovery').data.map(trace => trace.meta.role), ['reference']);
    assert.ok(f.charts.recovery.status.textContent.length > 0);
    assert.deepEqual(f.latest('ivivc').data, []);
    assert.deepEqual(scheduleIds(f.latest('in_vitro')), ['design-3']);
    assert.deepEqual(scheduleIds(f.latest('in_vivo')), ['design-3']);
    assert.deepEqual(schedules(f.latest('in_vitro'))[0].x, [0, 0, .75]);
    assert.deepEqual(schedules(f.latest('in_vivo'))[0].x, []);
    assert.equal(f.latest('in_vivo').layout.yaxis.tickvals.length, 1);
    assert.ok(f.charts.in_vivo.status.textContent.length > 0);
    f.change('design-2', true); await settle();
    assert.deepEqual(candidateIds(f.latest('recovery')), []);
    assert.deepEqual(candidateIds(f.latest('ivivc')), ['design-2']);
    f.change('design-1', true); await settle();
    assert.deepEqual(candidateIds(f.latest('recovery')), ['design-1']);
    assert.deepEqual(candidateIds(f.latest('ivivc')), ['design-2']);
    assert.ok(f.selection().selectedIds.includes('design-3'));
});

test('external recovery availability notices follow selection and colors for incomplete outcomes', async () => {
    const data = payload(), f = fixture(data); await settle();
    const check = () => {
        const selected = f.selection();
        for (const candidate of data.candidates) {
            if (!['design-1', 'design-3'].includes(candidate.id)) {
                assert.equal(f.recoveryKeys.has(candidate.id), false);
                continue;
            }
            const {row, swatch, label} = f.recoveryKeys.get(candidate.id);
            assert.equal(row.hidden, !selected.selectedIds.includes(candidate.id));
            assert.equal(swatch.hidden, row.hidden);
            assert.equal(label.textContent, candidate.name);
            if (!row.hidden) {
                const color = selected.colors[candidate.id];
                assert.equal(swatch.style.getPropertyValue('--schedule-color'), color);
                assert.equal(f.swatches.get(candidate.id).style.getPropertyValue('--schedule-color'), color);
                for (const trace of f.latest('recovery').data.filter(trace => trace.meta?.candidate_id === candidate.id))
                    assert.equal(trace.line.color, color);
            }
        }
    };
    check();
    f.change('design-1', true); f.change('design-3', true); await settle(); check();
    assert.equal(f.recoveryKeys.get('design-3').row.hidden, false);
    assert.ok(!candidateIds(f.latest('recovery')).includes('design-3'));
    f.change('design-0', false); await settle(); check();
    f.click(f.clear); await settle(); check();
    f.change('design-4', true); f.change('design-0', true); await settle(); check();
});

test('missing or failed plotting keeps selected details available without restoring an all-candidate plot', async () => {
    for (const options of [{missingRenderer: true}, {fail: true}, {missingTimelineBuilder: true}]) {
        const f = fixture(payload(), options); await settle();
        f.change('design-1', true); await settle();
        const failed = options.missingTimelineBuilder ? ['in_vitro', 'in_vivo'] :
            ['recovery', 'ivivc', 'in_vitro', 'in_vivo'];
        for (const kind of failed) {
            const chart = f.charts[kind];
            if (chart.fallbackRows) {
                assert.deepEqual([...chart.fallbackRows].filter(([, row]) => !row.hidden).map(([id]) => id),
                    f.selection().selectedIds);
                const retained = JSON.parse(chart.encoded.textContent).schedule_data.schedules;
                for (const [id, row] of chart.fallbackRows)
                    assert.deepEqual(JSON.parse(row.textContent), retained.find(schedule => schedule.id === id).points);
            } else assert.equal(chart.fallback.children.length, 0);
            assert.equal(chart.fallback.textContent.includes('ALL_CANDIDATE_SVG'), false);
            assert.ok(chart.fallback.textContent.length > 0);
            assert.equal(chart.target.hidden, true); assert.equal(chart.fallback.hidden, false);
        }
        assert.equal(f.charts.performance.fallback.textContent, 'ALL_CANDIDATE_SVG');
        assert.equal(f.details.get('design-1').hidden, false);
        assert.equal(f.details.get('design-4').hidden, true);
        assert.equal(f.recoveryKeys.get('design-1').row.hidden, false);
        assert.equal(f.recoveryKeys.has('design-4'), false);
        assert.equal(f.recoveryKeys.get('design-1').swatch.style.getPropertyValue('--schedule-color'),
            f.selection().colors['design-1']);
        assert.equal(JSON.parse(f.encoded.textContent).candidates.length, 5);
    }
});

test('obsolete renders and disposed selections cannot replace current or replacement results', async () => {
    const f = fixture(); await settle();
    let reject;
    f.calls.defer = {target: f.charts.in_vivo.target, promise: new Promise((resolve, failure) => {reject = failure;})};
    f.change('design-1', true); await settle();
    f.change('design-2', true);
    reject(new Error('Superseded render')); await settle(); await settle();
    assert.deepEqual(candidateIds(f.latest('recovery')), ['design-0', 'design-1']);
    assert.equal(f.charts.recovery.fallback.hidden, true);
    assert.deepEqual(scheduleIds(f.latest('in_vivo')), ['design-0', 'design-1', 'design-2']);
    assert.equal(f.charts.in_vivo.fallback.hidden, true);

    f.calls.defer = {target: f.charts.recovery.target, promise: new Promise((resolve, failure) => {reject = failure;})};
    f.change('design-0', false); await settle();
    f.window.DesignCombinedInspection.dispose(f.holder);
    f.window.DesignPlots.purge(f.holder);
    for (const side of ['in_vitro', 'in_vivo']) assert.ok(f.calls.purges.includes(f.charts[side].target));
    const drawCount = f.calls.draws.length;
    f.change('design-4', true); await settle();
    assert.equal(f.calls.draws.length, drawCount);
    const replacement = payload(); replacement.candidates.unshift(replacement.candidates.pop());
    f.encoded.textContent = JSON.stringify(replacement);
    f.initialize();
    reject(new Error('Detached result render')); await settle(); await settle();
    assert.deepEqual(f.selection().selectedIds, ['design-4']);
    assert.deepEqual(candidateIds(f.latest('recovery')), ['design-4']);
    assert.deepEqual(f.latest('recovery').data.find(trace => trace.meta?.candidate_id === 'design-4').y, [0, 0, 0]);
    assert.equal(f.charts.recovery.fallback.hidden, true);
    for (const side of ['in_vitro', 'in_vivo']) {
        assert.deepEqual(scheduleIds(f.latest(side)), ['design-4']);
        assert.equal(f.charts[side].fallback.hidden, true);
    }
});

test('long selected design names wrap safely and grow the legend without shrinking the plot', async () => {
    const data = payload();
    data.candidates.forEach((candidate, index) => {
        candidate.name = 'Systematic [in vitro N=' + (index + 3) + ', n=1; in vivo N=4, n=1] <tag>';
    });
    const recovery = figure('recovery');
    recovery.layout.title.text = 'In vitro recovery · Double Exponential (Normalized)';
    const saved = JSON.stringify(recovery);
    const f = fixture(data, {figures: {recovery}}); await settle();
    const initial = f.latest('recovery');
    const target = f.charts.recovery.target;
    assert.equal(target.style.height, initial.layout.height + 'px');
    f.change('design-1', true); f.change('design-4', true); await settle();
    const expanded = f.latest('recovery');
    assert.ok(expanded.layout.height > initial.layout.height);
    assert.equal(target.style.height, expanded.layout.height + 'px');
    const plotHeight = layout => layout.height - layout.margin.t - layout.margin.b;
    assert.equal(plotHeight(expanded.layout), plotHeight(initial.layout));
    assert.ok(plotHeight(expanded.layout) >= 250);
    assert.match(expanded.layout.title.text, /<br>Double Exponential/);
    for (const trace of expanded.data.filter(trace => trace.meta?.role === 'candidate' && trace.showlegend !== false)) {
        assert.match(trace.name, /<br>/);
        assert.match(trace.name, /&lt;tag&gt;/);
        assert.doesNotMatch(trace.name, /<tag>/);
        assert.deepEqual(trace.x, recovery.data.find(item => item.meta?.candidate_id === trace.meta.candidate_id).x);
    }
    const draws = f.calls.draws.length;
    for (const width of [320, 1200, 480, 1200]) {
        target.clientWidth = width;
        f.window.DesignPlots.resize(f.charts.recovery.plot); await settle();
        assert.equal(target.style.height, expanded.layout.height + 'px');
        assert.ok(!target.style.width, 'The height contract must leave the width responsive.');
    }
    assert.equal(f.calls.draws.length, draws, 'Width changes must preserve the plot and its legend state.');
    f.change('design-1', false); f.change('design-4', false); await settle();
    assert.equal(f.latest('recovery').layout.height, initial.layout.height);
    assert.equal(target.style.height, initial.layout.height + 'px');
    assert.equal(JSON.stringify(recovery), saved);
});

test('range components share selection colors and legend groups while UIDs remain safe and distinct', async () => {
    const data = payload(), recovery = figure('recovery');
    const ids = new Map(data.candidates.map((candidate, index) => [candidate.id, 'systematic:' + index + '.<tag>']));
    data.candidates.forEach(candidate => {candidate.id = ids.get(candidate.id);});
    recovery.data.forEach(trace => {
        if (trace.meta?.role === 'candidate') trace.meta.candidate_id = ids.get(trace.meta.candidate_id);
    });
    const saved = JSON.stringify(recovery);
    const f = fixture(data, {figures: {recovery}}); await settle();
    f.change(data.candidates[1].id, true); await settle();
    const before = f.latest('recovery');
    assert.equal(before.layout.legend.groupclick, 'togglegroup');
    assert.equal(before.layout.legend.uirevision, before.layout.uirevision);
    assert.match(f.charts.recovery.status.textContent, /^2 of 2 selected designs/);
    const allUids = before.data.map(trace => trace.uid);
    assert.equal(new Set(allUids).size, allUids.length);
    assert.ok(allUids.every(uid => /^[A-Za-z0-9_-]+$/.test(uid)));
    for (const id of f.selection().selectedIds) {
        const traces = before.data.filter(trace => trace.meta?.candidate_id === id);
        assert.equal(traces.length, 3);
        assert.equal(traces.filter(trace => trace.showlegend !== false).length, 1);
        assert.ok(traces.every(trace => trace.legendgroup === id));
        const color = f.selection().colors[id];
        const rgb = [1, 3, 5].map(start => parseInt(color.slice(start, start + 2), 16)).join(',');
        const filled = traces.find(trace => trace.fill === 'tonexty');
        assert.equal(filled.fillcolor, 'rgba(' + rgb + ',0.13)');
        assert.equal(traces[0].meta.component, 'range_lower');
        assert.equal(traces[1].meta.component, 'range_upper');
        assert.ok(traces.every(trace => trace.line.color === color));
    }
    const reference = before.data.find(trace => trace.meta?.role === 'reference');
    assert.ok(!f.selection().selectedIds.includes(reference.legendgroup));
    // Removing the first design must neither orphan a band nor renumber the
    // surviving design's traces; adding it back must leave the saved spec intact.
    const surviving = before.data.filter(trace => trace.meta?.candidate_id === data.candidates[1].id);
    f.change(data.candidates[0].id, false); await settle();
    assert.deepEqual(f.latest('recovery').data.filter(trace => trace.meta?.role === 'candidate'), surviving);
    f.change(data.candidates[0].id, true); await settle();
    assert.deepEqual(f.latest('recovery').data, before.data);
    assert.equal(JSON.stringify(recovery), saved);
    assert.equal(f.charts.recovery.encoded.textContent, saved);
});
