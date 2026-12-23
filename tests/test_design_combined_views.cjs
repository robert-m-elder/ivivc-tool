'use strict';
const assert = require('node:assert/strict');
const test = require('node:test');
const {assessments, matrix, jointMatrix, matrixShade, performance, visibleCandidates, groupCandidates, sortCandidates} = require('../static/js/design-combined-views.js');

const sides = ['in_vitro', 'in_vivo'];
const metric = 'recovery.in_vivo.integrated_rmse';
const clone = value => JSON.parse(JSON.stringify(value));
function freeze(value) {
    if (value && typeof value === 'object') { Object.values(value).forEach(freeze); Object.freeze(value); }
    return value;
}
function overview(mode = 'matched', times = [3, 4, 5], reps = [1, 2, 3], active = sides) {
    const pairs = times.flatMap(number_of_times => reps.map(replicates => ({number_of_times, replicates})));
    const allocations = mode === 'independent' && active.length === 2 ?
        pairs.flatMap(a => pairs.map(b => ({in_vitro: a, in_vivo: b}))) :
        pairs.map(pair => Object.fromEntries(active.map(side => [side,
            sides.includes(mode) && side !== mode ? {number_of_times: 6, replicates: 2} : pair])));
    return {
        environments: sides.map(side => ({key: side, label: side === 'in_vivo' ? 'In vivo' : 'In vitro'})),
        metrics: [{key: metric, label: 'In vivo recovery — Median integrated RMSE', short_label: 'Median integrated RMSE',
            axis_label: 'Median IRMSE', quantity_label: 'In vivo response', denominator: 'studies'}],
        specifications: [{origin: 'systematic', sweep_id: 'systematic',
            time_options: Object.fromEntries(active.map(side => [side, sides.includes(mode) && side !== mode ? [6] : times])),
            replicate_options: Object.fromEntries(active.map(side => [side, sides.includes(mode) && side !== mode ? [2] : reps]))}],
        candidates: allocations.map((allocation, index) => ({
            id: 's-' + index, name: 'Systematic ' + index, origin: 'systematic', sweep_id: 'systematic',
            sweep_mode: mode, simulated: true, status: 'Simulated', allocation,
            effort: Object.fromEntries(sides.map(side => [side, allocation[side] ? {
                additional: allocation[side].number_of_times, replicates: allocation[side].replicates,
                measurements: allocation[side].number_of_times * allocation[side].replicates,
            } : {additional: 0, measurements: 0, replicates: null}])),
            metrics: {[metric]: {value: (index + 1) / 100, count: 8, total: 10}},
        })),
    };
}
function named(id = 'named-0', changes = {}) {
    return {id, name: 'Named design', specification_index: 0, specification_name: 'Named design',
        origin: 'named', simulated: true, status: 'Simulated',
        allocation: {in_vivo: {number_of_times: null, replicates: 4}},
        effort: {in_vitro: {additional: 0, measurements: 0, replicates: null},
            in_vivo: {additional: 2, measurements: 12, replicates: 4}},
        metrics: {[metric]: {value: .25, count: 6, total: 10}}, ...changes};
}
function plottedIds(result) { return result.specification.data.flatMap(trace => trace.meta.candidate_ids); }

function equivalentRecoveryPayload() {
    const data = overview('independent', [3, 7], [1, 4]);
    for (const candidate of data.candidates) {
        const pair = candidate.allocation.in_vivo;
        candidate.schedules = {in_vivo: {times: Array.from({length: pair.number_of_times}, (_, i) => i * 2),
            observation_model: {kind: 'constant_sd', value: .05, replicates_per_time: pair.replicates}}};
        candidate.metrics[metric] = {value: 1 / (pair.number_of_times * pair.replicates), count: 8, total: 10};
    }
    return data;
}

test('single-environment matrices include every companion allocation and group only known equivalent schedules and results', () => {
    const data = equivalentRecoveryPayload(); freeze(data);
    const before = JSON.stringify(data), assessment = assessments(data)[0];
    const view = matrix(data, {environment: 'in_vivo', companion: '7:4', singleEnvironment: true});
    assert.equal(view.candidates.length, 16); assert.deepEqual(view.companions, []);
    assert.equal(view.companionSide, null); assert.equal(view.companion, null);
    for (const row of view.rows) for (const cell of row.cells) {
        const groups = groupCandidates(data, cell.candidates, {assessment, environment: 'in_vivo'});
        assert.equal(groups.length, 1); assert.equal(groups[0].comparison_ids.length, 4);
        assert.equal(groups[0].metrics[metric], cell.candidates[0].metrics[metric]);
        assert.deepEqual(groups[0].comparison_ids, cell.candidates.map(candidate => candidate.id));
    }
    assert.equal(JSON.stringify(data), before);
});

test('count equality cannot merge distinct times, measurement assumptions, effort, or assessment availability', () => {
    for (const change of [
        candidate => { delete candidate.schedules; },
        candidate => { candidate.schedules.in_vivo.times[1] += .1; },
        candidate => { candidate.schedules.in_vivo.observation_model.value = .2; },
        candidate => { candidate.effort.in_vivo.measurements += 1; },
        candidate => { candidate.metrics[metric].count = 0; },
        candidate => { candidate.metrics[metric].status = 'beyond_horizon'; },
        candidate => { candidate.simulated = false; },
    ]) {
        const data = equivalentRecoveryPayload(); change(data.candidates[0]); freeze(data);
        const groups = groupCandidates(data, data.candidates, {assessment: assessments(data)[0], environment: 'in_vivo'});
        assert.equal(groups.length, 5);
        assert.equal(groups[0].id, data.candidates[0].id);
        assert.equal(groups[0].comparison_ids, undefined);
    }
});

test('grouping compares all outcomes in the chosen assessment while retaining other assessments and named identities', () => {
    const data = equivalentRecoveryPayload(), other = 'recovery.in_vivo.other';
    data.metrics.push({...data.metrics[0], key: other});
    for (const [index, candidate] of data.candidates.entries()) {
        candidate.metrics[other] = {value: .5, count: 8, total: 10};
        candidate.ivivc_fits = {count: index, total: 20};
    }
    const assessment = assessments(data)[0];
    assert.equal(groupCandidates(data, data.candidates, {assessment, environment: 'in_vivo'}).length, 4);
    data.candidates[0].metrics[other].value = .6;
    assert.equal(groupCandidates(data, data.candidates, {assessment, environment: 'in_vivo'}).length, 5);
    const first = {...clone(data.candidates[0]), id: 'named-a', origin: 'named', specification_index: 0};
    const second = {...clone(first), id: 'named-b', specification_index: 1};
    data.candidates.push(first, second); freeze(data);
    const groups = groupCandidates(data, data.candidates, {assessment, environment: 'in_vivo'});
    assert.equal(groups.length, 7);
    assert.equal(groups.at(-2), first); assert.equal(groups.at(-1), second);
});

test('selected plot scopes group only selected members and keep representative values, counts, and matching IDs', () => {
    const data = equivalentRecoveryPayload(), assessment = assessments(data)[0]; freeze(data);
    const selectedIds = ['s-0', 's-4', 's-15'];
    const view = matrix(data, {environment: 'in_vivo', singleEnvironment: true});
    const result = performance(data, {environment: 'in_vivo', metric, scope: 'selected', selectedIds, matrix: view, assessment});
    assert.equal(result.candidateCount, 3); assert.equal(result.requestedCount, 2); assert.equal(result.availableCount, 2);
    const trace = result.specification.data[0];
    assert.deepEqual(trace.meta.candidate_groups, [['s-0', 's-4'], ['s-15']]);
    assert.deepEqual(trace.y, [1 / 3, 1 / 28]);
    assert.deepEqual(trace.customdata[0].slice(0, 2), [8, 10]);
    assert.match(trace.customdata[0][5], /D01, D05/);
    assert.equal(trace.mode, 'markers');
    const all = performance(data, {environment: 'in_vivo', metric, scope: 'all', matrix: view, assessment});
    assert.equal(all.requestedCount, 4); assert.ok(all.specification.data.every(trace => trace.mode === 'lines+markers'));
});

test('joint outputs and older payloads retain every candidate rather than assuming schedule equivalence', () => {
    const data = equivalentRecoveryPayload(); freeze(data);
    assert.equal(groupCandidates(data, data.candidates, {assessment: {environments: ['in_vitro', 'in_vivo']}, environment: 'in_vivo'}).length, 16);
    const legacy = overview('independent', [3, 7], [1, 4]); freeze(legacy);
    assert.equal(groupCandidates(legacy, legacy.candidates, {assessment: assessments(legacy)[0], environment: 'in_vivo'}).length, 16);
});

test('joint matrices sort allocation pairs numerically and retain rectangular independent sweeps without named designs', () => {
    const data = overview('independent', [7, 3], [4, 1]);
    data.candidates = data.candidates.filter(candidate => {
        const pair = candidate.allocation.in_vitro;
        return pair.number_of_times === 3 && pair.replicates === 1 || pair.number_of_times === 7 && pair.replicates === 4;
    }).reverse();
    data.candidates.push(named(), {...clone(data.candidates[0]), id: 'other-sweep', sweep_id: 'other'});
    freeze(data);
    const before = JSON.stringify(data), view = jointMatrix(data, {metric});
    assert.equal(view.available, true);
    assert.deepEqual(view.rowPairs.map(pair => pair.key), ['3:1', '7:4']);
    assert.deepEqual(view.columnPairs.map(pair => pair.key), ['3:1', '3:4', '7:1', '7:4']);
    assert.equal(view.candidates.length, 8);
    for (const row of view.rows) for (const cell of row.cells) {
        assert.equal(cell.candidates.length, 1);
        const candidate = cell.candidates[0];
        assert.equal(data.candidates.find(item => item.id === candidate.id), candidate);
        assert.deepEqual(candidate.allocation.in_vitro,
            {number_of_times: row.pair.number_of_times, replicates: row.pair.replicates});
        assert.deepEqual(candidate.allocation.in_vivo,
            {number_of_times: cell.pair.number_of_times, replicates: cell.pair.replicates});
    }
    assert.equal(JSON.stringify(data), before);
});

test('joint grids distinguish unrequested cells from failed, censored, nonfinite, and missing outcomes', () => {
    const data = overview('independent', [3, 5, 7], [1]);
    const [zero, failed, beyond, nan, , infinite, missing, noCount, valid] = data.candidates;
    zero.metrics[metric].value = 0;
    failed.simulated = false; failed.effort = {}; failed.metrics[metric].value = -100;
    beyond.metrics[metric] = {value: 100, count: 2, total: 3, status: 'beyond_horizon'};
    nan.metrics[metric].value = NaN; infinite.metrics[metric].value = Infinity;
    delete missing.metrics[metric]; noCount.metrics[metric].count = 0;
    valid.metrics[metric].value = 1.5;
    data.candidates.splice(4, 1);
    freeze(data);
    const view = jointMatrix(data, {metric});
    assert.deepEqual(view.scale, {minimum: 0, maximum: 1.5});
    assert.equal(view.rows.length, 3); assert.equal(view.columnPairs.length, 3);
    assert.deepEqual(view.rows[1].cells[1].candidates, []);
    assert.equal(view.rows[0].cells[1].candidates[0], failed);
    assert.equal(view.rows[0].cells[2].candidates[0], beyond);
    const unavailable = clone(data);
    unavailable.candidates.forEach(candidate => { candidate.simulated = false; });
    assert.deepEqual(jointMatrix(unavailable, {metric}).scale, {minimum: null, maximum: null});
});

test('joint matrices preserve duplicate candidates separately and apply only to two-environment independent sweeps', () => {
    const data = overview('independent', [3], [1]);
    const original = data.candidates[0], duplicate = clone(original);
    duplicate.id = 'duplicate'; duplicate.metrics[metric].value = 99;
    data.candidates.push(duplicate); freeze(data);
    const view = jointMatrix(data, {metric});
    assert.deepEqual(view.rows[0].cells[0].candidates, [original, duplicate]);
    assert.deepEqual(view.scale, {minimum: .01, maximum: 99});
    for (const mode of ['matched', 'in_vitro', 'in_vivo']) assert.equal(jointMatrix(overview(mode)).available, false);
    const single = overview('independent', [3], [1], ['in_vivo']);
    assert.equal(jointMatrix(single).available, false);
    single.candidates = [named()];
    assert.equal(jointMatrix(single).available, false);
    assert.equal(jointMatrix({}).available, false);
});

test('matrix shading handles true zero, constant scales, nonfinite values, and large ranges without a preferred direction', () => {
    const scale = {minimum: 0, maximum: 5};
    assert.equal(matrixShade(0, scale), '#f5f9fc');
    assert.equal(matrixShade(5, scale), '#91bed0');
    assert.match(matrixShade(2.5, scale), /^#[0-9a-f]{6}$/);
    assert.equal(matrixShade(0, {minimum: 0, maximum: 0}), matrixShade(10, {minimum: 10, maximum: 10}));
    for (const value of [null, undefined, NaN, Infinity, -Infinity]) assert.equal(matrixShade(value, scale), null);
    assert.equal(matrixShade(0, {minimum: null, maximum: null}), null);
    const large = {minimum: -Number.MAX_VALUE, maximum: Number.MAX_VALUE};
    assert.equal(matrixShade(large.minimum, large), '#f5f9fc');
    assert.equal(matrixShade(large.maximum, large), '#91bed0');
    assert.match(matrixShade(0, large), /^#[0-9a-f]{6}$/);
});

test('shared candidate scopes keep named designs with the slice and selected designs across companion slices', () => {
    const data = overview('independent', [3, 7], [1, 4]);
    const failed = data.candidates[1];
    failed.simulated = false; failed.effort = {};
    failed.metrics[metric] = {value: null, count: 0, total: 0};
    data.candidates.push(named());
    freeze(data);
    const view = matrix(data, {environment: 'in_vivo', companion: '3:1'});
    const ids = options => visibleCandidates(data, {matrix: view, ...options}).map(item => item.id);
    assert.deepEqual(ids({scope: 'slice'}), ['s-0', 's-1', 's-2', 's-3', 'named-0']);
    assert.equal(ids({scope: 'all'}).length, 17);
    const selectedIds = ['s-15', 's-1', 'named-0', 'no-such-design'];
    assert.deepEqual(ids({scope: 'selected', selectedIds}), ['s-1', 's-15', 'named-0']);
    const plot = performance(data, {environment: 'in_vivo', metric, scope: 'selected', selectedIds, matrix: view});
    assert.equal(plot.requestedCount, 3); assert.equal(plot.availableCount, 2);
    assert.deepEqual(plottedIds(plot), ['s-15', 'named-0']);
    assert.ok(plot.specification.data.every(trace => trace.mode === 'markers'));
    assert.deepEqual(visibleCandidates(data, {scope: 'selected'}), []);
    const empty = performance(data, {scope: 'selected'});
    assert.equal(empty.requestedCount, 0); assert.deepEqual(empty.specification.data, []);
    assert.ok(empty.specification.empty_message);
});

test('candidate metric sorting uses raw values, preserves ties, and leaves missing or censored outcomes last both ways', () => {
    const data = overview();
    data.candidates = ['high', 'zero', 'tie', 'nan', 'infinite', 'missing', 'no-count', 'not-simulated', 'beyond']
        .map(id => named(id));
    const values = [1.00000002, 0, 1.00000002, NaN, Infinity, null, -5, -10, .1];
    data.candidates.forEach((candidate, index) => {
        candidate.metrics[metric] = {value: values[index], display: 'rounded', count: 2, total: 3};
    });
    data.candidates[6].metrics[metric].count = 0;
    data.candidates[7].simulated = false;
    data.candidates[8].metrics[metric].status = 'beyond_horizon';
    freeze(data);
    const reversed = Object.freeze([...data.candidates].reverse());
    const ids = sort => sortCandidates(data, reversed, {sort, metric}).map(item => item.id);
    const unavailable = ['nan', 'infinite', 'missing', 'no-count', 'not-simulated', 'beyond'];
    assert.deepEqual(ids('metric-asc'), ['zero', 'high', 'tie', ...unavailable]);
    assert.deepEqual(ids('metric-desc'), ['high', 'tie', 'zero', ...unavailable]);
    assert.deepEqual(ids('input'), data.candidates.map(item => item.id));
    assert.equal(reversed[0].id, 'beyond');
});

test('count sorts use actual effort, requested fallback, and unknown counts without inventing retained replication', () => {
    for (const side of sides) {
        const data = overview();
        const rows = [
            ['a', 7, 1], ['b', 3, 4], ['c', 3, 1], ['requested', null, null],
            ['retained', 0, null], ['unknown', null, null],
        ];
        data.candidates = rows.map(([id, additional, replicates]) => named(id, {
            effort: {[side]: additional === null ? null : {additional, replicates}},
            allocation: {[side]: {number_of_times: id === 'requested' ? 4 : null,
                replicates: id === 'requested' ? 2 : 1}},
        }));
        freeze(data);
        const ids = sort => sortCandidates(data, data.candidates, {sort}).map(item => item.id);
        assert.deepEqual(ids(side + '-times'), ['retained', 'c', 'b', 'requested', 'a', 'unknown']);
        assert.deepEqual(ids(side + '-replicates'), ['c', 'a', 'unknown', 'requested', 'b', 'retained']);
    }
});

test('new-measurement sorts use actual counts, preserve ties, and keep unknown effort last in both directions', () => {
    for (const side of sides) {
        const data = overview();
        data.candidates = [
            named('repeated', {effort: {[side]: {additional: 3, replicates: 2, measurements: 8}}}),
            named('seven', {effort: {[side]: {additional: 7, replicates: 1, measurements: 7}}}),
            named('six', {effort: {[side]: {additional: 3, replicates: 2, measurements: 6}}}),
            named('tie', {effort: {[side]: {additional: 4, replicates: 2, measurements: 8}}}),
            named('retained', {effort: {[side]: {additional: 0, replicates: null, measurements: 0}}}),
            named('requested', {effort: {[side]: null}, allocation: {[side]: {number_of_times: 1, replicates: 1}}}),
            ...[undefined, null, NaN, Infinity, -1, 1.5, '9'].map((measurements, index) =>
                named('unknown-' + index, {effort: {[side]: {additional: 10, replicates: 3, measurements}}})),
        ];
        freeze(data);
        const reversed = Object.freeze([...data.candidates].reverse());
        const ids = direction => sortCandidates(data, reversed, {sort: side + '-measurements-' + direction}).map(candidate => candidate.id);
        const unknown = ['requested', ...Array.from({length: 7}, (_, i) => 'unknown-' + i)];
        assert.deepEqual(ids('asc'), ['retained', 'six', 'seven', 'repeated', 'tie', ...unknown]);
        assert.deepEqual(ids('desc'), ['repeated', 'tie', 'seven', 'six', 'retained', ...unknown]);
        assert.deepEqual(sortCandidates(data, reversed, {sort: 'input'}).map(candidate => candidate.id), data.candidates.map(candidate => candidate.id));
        assert.equal(data.candidates[0].effort[side].measurements, 8);
    }
});

test('trace UIDs are selector-safe, unique, and stable across axes and scopes without changing group keys', () => {
    const data = overview('independent', [3, 4], [1, 2]);
    const schedules = [named(), ...['Plan:early', 'Plan-early', 'Plan_early', 'Δόση💊:早い'].map((name, index) =>
        named('fallback-' + index, {specification_index: undefined,
            specification_name: index === 3 ? undefined : name, name}))];
    data.candidates.push(...schedules);
    freeze(data);
    const view = matrix(data), seen = new Map();
    for (const axis of ['additional', 'replicates', 'measurements']) for (const scope of ['slice', 'all']) {
        const traces = performance(data, {environment: 'in_vivo', metric, axis, scope, matrix: view}).specification.data;
        assert.equal(new Set(traces.map(trace => trace.uid)).size, traces.length);
        for (const trace of traces) {
            assert.match(trace.uid, /^[A-Za-z0-9_-]+$/);
            if (seen.has(trace.legendgroup)) assert.equal(trace.uid, seen.get(trace.legendgroup));
            else {
                assert.ok(![...seen.values()].includes(trace.uid));
                seen.set(trace.legendgroup, trace.uid);
            }
        }
        for (const candidate of schedules) {
            const trace = traces.find(item => item.meta.candidate_ids.includes(candidate.id));
            assert.equal(trace.legendgroup, 'named:' +
                (candidate.specification_index ?? candidate.specification_name ?? candidate.name));
        }
    }
});

test('matched grids use requested joint counts, sort irregular choices, and keep named schedules separate', () => {
    const data = overview('matched', [7, 3, 5], [4, 1, 2]);
    data.candidates.push(named());
    freeze(data);
    const before = JSON.stringify(data), view = matrix(data);
    assert.equal(view.available, true);
    assert.equal(view.environment, 'in_vivo');
    assert.deepEqual(view.rowValues, [3, 5, 7]);
    assert.deepEqual(view.columnValues, [1, 2, 4]);
    assert.equal(view.candidates.length, 9);
    assert.equal(view.companions.length, 0);
    for (const row of view.rows) for (const cell of row.cells) {
        assert.equal(cell.candidates.length, 1);
        for (const side of sides) assert.deepEqual(cell.candidates[0].allocation[side], {
            number_of_times: row.number_of_times, replicates: cell.replicates,
        });
    }
    const plot = performance(data, {environment: 'in_vivo', metric, matrix: view});
    assert.equal(plot.requestedCount, 10);
    assert.equal(plot.availableCount, 10);
    assert.equal(plot.specification.data.length, 4);
    assert.equal(plot.specification.data.at(-1).mode, 'markers');
    assert.equal(JSON.stringify(data), before);
});

test('independent grids fix both companion counts, preserve all 81 designs, and bound plot legends', () => {
    const data = overview('independent');
    data.candidates.push(named());
    const initial = matrix(data), selected = matrix(data, {environment: 'in_vivo', companion: '5:3'});
    assert.equal(initial.companions.length, 9);
    assert.equal(initial.companion, '3:1');
    assert.equal(selected.candidates.length, 9);
    assert.equal(selected.companionSide, 'in_vitro');
    assert.ok(selected.candidates.every(candidate => candidate.allocation.in_vitro.number_of_times === 5 &&
        candidate.allocation.in_vitro.replicates === 3));
    const opposite = matrix(data, {environment: 'in_vitro', companion: '4:2'});
    assert.equal(opposite.candidates.length, 9);
    assert.ok(opposite.candidates.every(candidate => candidate.allocation.in_vivo.number_of_times === 4 &&
        candidate.allocation.in_vivo.replicates === 2));
    assert.equal(matrix(data, {companion: '99:99'}).companion, '3:1');
    const sliced = performance(data, {environment: 'in_vivo', metric, matrix: selected});
    assert.equal(sliced.requestedCount, 10);
    assert.deepEqual(new Set(plottedIds(sliced)), new Set([...selected.candidates.map(item => item.id), 'named-0']));
    const all = performance(data, {environment: 'in_vivo', metric, scope: 'all', matrix: selected});
    assert.equal(all.requestedCount, 82);
    assert.equal(all.availableCount, 82);
    assert.equal(all.specification.data.length, 2);
    assert.ok(all.specification.data.every(trace => trace.mode === 'markers'));
    assert.equal(data.candidates.length, 82);
});

test('explicit outcome environments can inspect a held allocation without inventing historical replication', () => {
    for (const side of sides) {
        const other = sides.find(item => item !== side), data = overview(side);
        const view = matrix(data, {environment: other});
        assert.equal(view.environment, other);
        assert.equal(view.companionSide, side);
        assert.equal(view.companions.length, 9);
        assert.equal(view.candidates.length, 1);
        const held = performance(data, {environment: other, metric, matrix: view});
        assert.equal(held.specification.data.length, 1);
        assert.equal(held.specification.data[0].mode, 'lines+markers');
        assert.deepEqual([...new Set(held.specification.data[0].x)], [6]);
        const fixedCompanion = matrix(overview(side, [3, 4, 5], [1, 2, 3], [side]));
        assert.equal(fixedCompanion.environments.length, 1);
        assert.equal(fixedCompanion.companionSide, null);
        assert.equal(fixedCompanion.candidates.length, 9);
        assert.equal(matrix(overview(side, [3], [1], [side]), {environment: other}).available, false);
    }
    const data = overview();
    data.candidates = [named()];
    assert.equal(matrix(data).available, false);
    for (const [axis, expected] of [['additional', 2], ['replicates', 4], ['measurements', 12]]) {
        const plot = performance(data, {environment: 'in_vivo', metric, axis});
        assert.deepEqual(plot.specification.data[0].x, [expected]);
    }
    const fixed = performance(data, {environment: 'in_vitro', metric, axis: 'replicates'});
    assert.equal(fixed.requestedCount, 1);
    assert.equal(fixed.availableCount, 0);
    assert.deepEqual(fixed.specification.data, []);
    assert.ok(fixed.specification.empty_message);
    assert.deepEqual(performance(data, {environment: 'in_vitro', metric, axis: 'additional'})
        .specification.data[0].x, [0]);
});

test('failed or missing calculations remain matrix cells and line gaps while true zero is available', () => {
    const data = overview('matched', [3, 4, 5], [1]);
    data.candidates[0].metrics[metric].value = 0;
    const failed = data.candidates[1];
    failed.simulated = false; failed.status = 'Not simulated'; failed.effort = {in_vitro: null, in_vivo: null};
    failed.metrics[metric] = {value: null, count: 0, total: 0};
    failed.problems = [{side: 'In vivo', status: 'infeasible', message: 'Unavailable schedule'}];
    let view = matrix(data);
    assert.equal(view.rows[1].cells[0].candidates[0], failed);
    let plot = performance(data, {environment: 'in_vivo', metric, matrix: view});
    assert.equal(plot.availableCount, 2);
    assert.equal(plot.requestedCount, 3);
    assert.deepEqual(plot.specification.data[0].x, [3, 4, 5]);
    assert.deepEqual(plot.specification.data[0].y, [0, null, .03]);
    assert.equal(plot.specification.data[0].connectgaps, false);
    assert.deepEqual(plot.specification.data[0].customdata.map(row => row.slice(0, 2)), [[8, 10], [0, 0], [8, 10]]);
    assert.deepEqual(plot.specification.data[0].meta.candidate_ids, ['s-0', 's-1', 's-2']);
    assert.deepEqual(plottedIds(performance(data, {environment: 'in_vivo', metric, scope: 'all', matrix: view})), ['s-0', 's-2']);
    data.candidates[2].metrics[metric] = {value: 0, count: 0, total: 10};
    plot = performance(data, {environment: 'in_vivo', metric, matrix: view});
    assert.deepEqual(plot.specification.data[0].y, [0, null, null]);
    data.candidates.splice(1, 1);
    view = matrix(data);
    assert.deepEqual(view.rowValues, [3, 4, 5]);
    assert.deepEqual(view.rows[1].cells[0].candidates, []);
});

test('duplicate coordinates retain separate candidates and never average or connect ambiguous points', () => {
    const data = overview('matched', [3, 4], [1]);
    const duplicate = clone(data.candidates[0]);
    duplicate.id = 'duplicate'; duplicate.name = 'Alternative allocation'; duplicate.metrics[metric].value = 99;
    data.candidates.push(duplicate);
    const view = matrix(data), cell = view.rows[0].cells[0];
    assert.deepEqual(cell.candidates.map(candidate => candidate.id), ['s-0', 'duplicate']);
    const plot = performance(data, {environment: 'in_vivo', metric, matrix: view});
    assert.equal(plot.specification.data[0].mode, 'markers');
    assert.deepEqual(plot.specification.data[0].y, [.01, .02, 99]);
    assert.deepEqual(plottedIds(plot), ['s-0', 's-1', 'duplicate']);
});

test('replicate axes group by time count, long lists stay compact, and user text cannot become plot markup', () => {
    const data = overview();
    const attack = '<img src=x onerror="alert(1)">';
    data.candidates.push(named('named-1', {name: attack, specification_name: attack}));
    data.metrics[0].label = attack;
    freeze(data);
    const before = JSON.stringify(data), view = matrix(data);
    const plot = performance(data, {environment: 'in_vivo', metric, axis: 'replicates', matrix: view});
    for (const trace of plot.specification.data.slice(0, 3)) {
        assert.deepEqual(trace.x, [1, 2, 3]);
        assert.equal(trace.mode, 'lines+markers');
        const members = trace.meta.candidate_ids.map(id => data.candidates.find(candidate => candidate.id === id));
        assert.equal(new Set(members.map(candidate => candidate.allocation.in_vivo.number_of_times)).size, 1);
    }
    const namedTrace = plot.specification.data.at(-1);
    assert.ok(!namedTrace.name.includes('<img'));
    assert.ok(!namedTrace.customdata[0][2].includes('<img'));
    assert.ok(!plot.specification.layout.title.text.includes('<img'));
    assert.equal(namedTrace.customdata[0][3], 'named-1');
    assert.equal(JSON.stringify(data), before);
    const many = overview('matched', [3], Array.from({length: 100}, (_, index) => index + 1));
    const compact = performance(many, {environment: 'in_vivo', metric, matrix: matrix(many)});
    assert.equal(compact.availableCount, 100);
    assert.equal(compact.specification.data.length, 1);
    assert.equal(compact.specification.data[0].mode, 'markers');
});

test('performance count domains follow actual effort, preserve missing outcomes, and use integer ticks', () => {
    const data = overview('matched', [4, 5, 6], [2, 3]);
    data.candidates.push(named('manual', {allocation: {in_vivo: {number_of_times: 99, replicates: 99}}}));
    // The named design retains actual effort of two additional times, four
    // replicates, and twelve measurements; its requested labels never replace it.
    const view = matrix(data);
    for (const [axis, minimum, maximum] of [['additional', 2, 6], ['replicates', 2, 4], ['measurements', 8, 18]]) {
        const result = performance(data, {environment: 'in_vivo', metric, axis, matrix: view});
        const xaxis = result.specification.layout.xaxis, [lower, upper] = xaxis.range;
        assert.ok(lower > 0 && lower < minimum && upper > maximum);
        assert.equal(Number.isInteger(xaxis.dtick), true);
        assert.ok(xaxis.dtick >= 1);
        assert.notEqual(xaxis.rangemode, 'tozero');
        assert.ok(result.specification.data.every(trace => trace.x.every(value => value >= minimum && value <= maximum)));
    }
    const otherMetric = 'missing.outcome';
    data.metrics.push({...data.metrics[0], key: otherMetric});
    for (const candidate of data.candidates) candidate.metrics[otherMetric] = {value: null, count: 0, total: 10};
    const current = performance(data, {environment: 'in_vivo', metric, matrix: view});
    const missing = performance(data, {environment: 'in_vivo', metric: otherMetric, matrix: view});
    assert.deepEqual(missing.specification.data, []);
    assert.ok(missing.specification.empty_message);
    assert.deepEqual(missing.specification.layout.xaxis.range, current.specification.layout.xaxis.range);
});

test('performance domains recompute for the displayed slice, axis, environment, and all-candidate scope', () => {
    const data = overview('independent', [3, 7], [1, 4]);
    const view = matrix(data, {environment: 'in_vivo', companion: '7:4'});
    const options = {environment: 'in_vitro', metric, matrix: view};
    const sliced = performance(data, options).specification.layout.xaxis;
    assert.ok(sliced.range[0] > 3 && sliced.range[0] < 7 && sliced.range[1] > 7);
    const all = performance(data, {...options, scope: 'all'}).specification.layout.xaxis;
    assert.ok(all.range[0] > 0 && all.range[0] < 3 && all.range[1] > 7);
    const opposite = performance(data, {...options, environment: 'in_vivo'}).specification.layout.xaxis;
    assert.deepEqual(opposite.range, all.range);
    const replicates = performance(data, {...options, axis: 'replicates'}).specification.layout.xaxis;
    assert.ok(replicates.range[0] < 4 && replicates.range[1] > 4 && replicates.range[0] > 1);
    const measurements = performance(data, {...options, axis: 'measurements'}).specification.layout.xaxis;
    assert.ok(measurements.range[0] < 28 && measurements.range[1] > 28 && measurements.range[0] > 7);
});

test('count domains handle single and zero allocations, large integer counts, and absent coordinates', () => {
    const data = overview();
    data.candidates = [named()];
    let result = performance(data, {environment: 'in_vivo', metric});
    assert.ok(result.specification.layout.xaxis.range[0] < 2 && result.specification.layout.xaxis.range[1] > 2);
    result = performance(data, {environment: 'in_vitro', metric});
    assert.deepEqual(result.specification.data[0].x, [0]);
    assert.ok(result.specification.layout.xaxis.range[0] < 0 && result.specification.layout.xaxis.range[1] > 0);
    assert.ok(result.specification.layout.xaxis.range[0] > -result.specification.layout.xaxis.dtick);
    result = performance(data, {environment: 'in_vitro', metric, axis: 'replicates'});
    assert.deepEqual(result.specification.data, []);
    assert.equal(result.specification.layout.xaxis.range, undefined);
    const large = overview('matched', [1, 1000], [1]);
    result = performance(large, {environment: 'in_vivo', metric});
    assert.ok(result.specification.layout.xaxis.range[0] > 0);
    assert.ok(Number.isInteger(result.specification.layout.xaxis.dtick) && result.specification.layout.xaxis.dtick > 1);
    for (const candidate of data.candidates) candidate.effort.in_vivo.additional = Infinity;
    result = performance(data, {environment: 'in_vivo', metric});
    assert.deepEqual(result.specification.data, []);
    assert.equal(result.specification.layout.xaxis.range, undefined);
    data.candidates = [];
    result = performance(data, {environment: 'in_vivo', metric});
    assert.equal(result.specification.layout.xaxis.range, undefined);
});

test('concise axis labels retain full outcome, units, and denominator in plot descriptions and hover', () => {
    const data = overview();
    const measure = data.metrics[0];
    measure.axis_label = 'Concise <axis>';
    measure.quantity_label = 'Analyzed response (mg/L)';
    const result = performance(data, {environment: 'in_vivo', metric});
    assert.equal(result.yLabel, measure.axis_label);
    assert.equal(result.specification.layout.yaxis.title.text, 'Concise &lt;axis&gt;');
    assert.ok(result.valueLabel.includes(measure.label));
    assert.ok(result.valueLabel.includes(measure.quantity_label));
    assert.equal(result.specification.layout.title.text, 'Concise &lt;axis&gt;');
    for (const trace of result.specification.data) {
        assert.ok(trace.hovertemplate.includes(measure.label));
        assert.ok(trace.hovertemplate.includes(measure.quantity_label));
        assert.ok(trace.hovertemplate.includes(measure.denominator));
        assert.ok(!trace.hovertemplate.includes('<axis>'));
    }
    delete measure.axis_label;
    assert.equal(performance(data, {environment: 'in_vivo', metric}).yLabel, measure.short_label);
    delete measure.short_label;
    assert.equal(performance(data, {environment: 'in_vivo', metric}).yLabel, measure.label);
});
