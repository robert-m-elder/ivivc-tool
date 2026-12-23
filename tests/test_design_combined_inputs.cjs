'use strict';

const assert = require('node:assert/strict');
const test = require('node:test');
const {countOptions, expandSweep, buildWorkload} = require('../static/js/design-combined-inputs.js');

function sweep(changes = {}) {
    return {enabled: true, mode: 'matched', sides: ['in_vitro', 'in_vivo'],
        shared: {number_of_times: '3,4,5', replicates: '1,2,3'},
        environments: {
            in_vitro: {number_of_times: '3,4,5', replicates: '1,2,3'},
            in_vivo: {number_of_times: '4,6,8', replicates: '1,2,3'},
        }, ...changes};
}

test('matched and independent counts preserve allocation order and exact backend identities', () => {
    const input = sweep({shared: {number_of_times: '5,3,4', replicates: '2 1 3'}});
    const before = JSON.stringify(input), matched = expandSweep(input);
    assert.equal(matched.count, 9);
    assert.deepEqual(matched.generatedSides, ['in_vitro', 'in_vivo']);
    assert.deepEqual(matched.variants.map(row => row.shared_coordinates),
        [5, 3, 4].flatMap(number_of_times => [2, 1, 3].map(replicates => ({number_of_times, replicates}))));
    assert.equal(matched.variants[0].variant_id, 's_matched_vitro5x2_vivo5x2');
    assert.equal(matched.variants[0].name, 'Systematic [in vitro N=5, n=2; in vivo N=5, n=2]');
    for (const row of matched.variants) assert.deepEqual(row.allocation.in_vitro, row.allocation.in_vivo);
    assert.deepEqual(new Set(expandSweep(sweep()).variants.map(row => row.variant_id)),
        new Set(matched.variants.map(row => row.variant_id)));
    assert.equal(JSON.stringify(input), before);
    for (const [replicates, expected] of [['1,2', 36], ['1,2,3', 81]]) {
        const independent = sweep({mode: 'independent', shared: {number_of_times: 'unused invalid'}});
        for (const side of independent.sides) independent.environments[side].replicates = replicates;
        const result = expandSweep(independent);
        assert.equal(result.count, expected);
        assert.equal(new Set(result.variants.map(row => row.variant_id)).size, expected);
        assert.equal(result.variants[0].variant_id, 's_independent_vitro3x1_vivo4x1');
        assert.equal(result.variants[0].shared_coordinates, null);
        assert.deepEqual(result.variants.at(-1).allocation.in_vivo, {number_of_times: 8, replicates: expected === 36 ? 2 : 3});
    }
});

test('one-environment sweeps require a single future companion allocation and ignore fixed controls', () => {
    for (const [side, other] of [['in_vitro', 'in_vivo'], ['in_vivo', 'in_vitro']]) {
        const input = sweep({mode: side});
        input.environments[side] = {number_of_times: 'unused invalid'};
        input.environments[other] = {number_of_times: '7', replicates: '4'};
        const result = expandSweep(input);
        assert.equal(result.count, 9);
        for (const row of result.variants) assert.deepEqual(row.allocation[other], {number_of_times: 7, replicates: 4});
        input.environments[other].replicates = '2,4';
        assert.equal(expandSweep(input).field, 'combined_sweep_' + other + '_replicates');
        input.sides = [side];
        assert.equal(expandSweep(input).count, 9);
        assert.deepEqual(Object.keys(expandSweep(input).variants[0].allocation), [side]);
        input.sides = [other];
        assert.equal(expandSweep(input).field, 'combined_sweep_mode');
    }
});

test('invalid active lists and oversized sweeps are rejected before expansion without reading inactive fields', () => {
    assert.deepEqual(countOptions('3.0, 1e0 +2'), [3, 1, 2]);
    for (const value of ['', '0', '1.5', '1,1.0', '1_0', '0x10', 'NaN', 'Infinity', '21', '100']) {
        assert.equal(countOptions(value), null, value);
    }
    assert.equal(countOptions('1,2,3', {maxChoices: 2}), null);
    assert.equal(expandSweep(sweep({shared: {number_of_times: '31', replicates: '1'}})).field, 'combined_sweep_number_of_times');
    const ten = Array.from({length: 10}, (_, index) => index + 1).join(',');
    const input = sweep({shared: {number_of_times: ten, replicates: ten}});
    assert.equal(expandSweep(input).variants.length, 100);
    const over = expandSweep(input, 99);
    assert.equal(over.valid, false);
    assert.equal(over.count, 100);
    assert.deepEqual(over.variants, []);
    assert.equal(expandSweep({enabled: false, mode: 'invalid', sides: []}).count, 0);
    assert.equal(expandSweep(sweep({mode: 'invalid'})).field, 'combined_sweep_mode');
    assert.equal(expandSweep(sweep({sides: []})).field, 'combined_sweep_mode');
    assert.equal(expandSweep(sweep({sides: ['in_vivo']})).count, 9);
});

test('allocation boundaries are inclusive across matched, independent, and held count fields', () => {
    for (const mode of ['matched', 'independent', 'in_vitro', 'in_vivo']) {
        const input = sweep({mode, shared: {number_of_times: '1,30', replicates: '1,20'},
            environments: {in_vitro: {number_of_times: '30', replicates: '20'},
                in_vivo: {number_of_times: '30', replicates: '20'}}});
        const result = expandSweep(input);
        assert.equal(result.valid, true, mode);
        assert.equal(result.count, mode === 'independent' ? 1 : 4, mode);
        for (const side of input.sides) {
            assert.equal(Math.max(...result.variants.map(row => row.allocation[side].number_of_times)), 30);
            assert.equal(Math.max(...result.variants.map(row => row.allocation[side].replicates)), 20);
        }
        for (const key of ['number_of_times', 'replicates']) {
            const maximum = key === 'number_of_times' ? 30 : 20;
            const invalid = JSON.parse(JSON.stringify(input));
            const field = mode === 'matched' ? invalid.shared : invalid.environments[mode === 'independent' ? 'in_vitro' :
                mode === 'in_vitro' ? 'in_vivo' : 'in_vitro'];
            field[key] = String(maximum + 1);
            const failure = expandSweep(invalid);
            assert.equal(failure.valid, false);
            assert.ok(failure.field.endsWith(key)); assert.match(failure.error, new RegExp('1 to ' + maximum));
        }
    }
    const allTimes = Array.from({length: 30}, (_, index) => index + 1).join(',');
    const allReplicates = Array.from({length: 20}, (_, index) => index + 1).join(',');
    assert.equal(expandSweep(sweep({shared: {number_of_times: allTimes, replicates: '1'}})).count, 30);
    assert.equal(expandSweep(sweep({shared: {number_of_times: '1', replicates: allReplicates}})).count, 20);
    const oversized = expandSweep(sweep({shared: {number_of_times: allTimes, replicates: allReplicates}}));
    assert.equal(oversized.valid, false); assert.equal(oversized.count, 600);
    assert.equal(oversized.field, 'combined-candidates'); assert.deepEqual(oversized.variants, []);
});

test('work totals distinguish recovery and IVIVC and leave unknown target point totals unknown', () => {
    const input = {candidateCount: 81, simulations: '100', assessIVIVC: false, intervalDraws: 'inactive invalid'};
    const before = JSON.stringify(input), recovery = buildWorkload(input);
    assert.equal(recovery.valid, true);
    assert.equal(recovery.candidateSimulations, 8100);
    assert.equal(recovery.propagationDraws, 0);
    assert.equal(recovery.pointDraws, 0);
    assert.equal(JSON.stringify(input), before);
    const ivivc = buildWorkload({...input, simulations: 12, assessIVIVC: true, intervalDraws: 100, evaluationPoints: null});
    assert.equal(ivivc.valid, true);
    assert.equal(ivivc.candidateSimulations, 972);
    assert.equal(ivivc.propagationDraws, 97200);
    assert.equal(ivivc.pointDraws, null);
    assert.equal(buildWorkload({...input, assessIVIVC: true, intervalDraws: 100}).valid, true);
    assert.equal(buildWorkload({...input, simulations: '1e2'}).candidateSimulations, null);
    assert.equal(buildWorkload({...input, simulations: ''}).candidateSimulations, null);
});

test('candidate, simulation, draw, and point budgets apply independently and honor supplied limits', () => {
    const input = {candidateCount: 100, simulations: 200, assessIVIVC: true, intervalDraws: 500, evaluationPoints: 10};
    const boundary = buildWorkload(input);
    assert.equal(boundary.valid, true);
    assert.equal(boundary.candidateSimulations, 20000);
    assert.equal(boundary.propagationDraws, 10000000);
    assert.equal(boundary.pointDraws, 100000000);
    assert.equal(buildWorkload({...input, candidateCount: 101}).issues[0].code, 'candidate_limit');
    assert.equal(buildWorkload(input, {ivivc_candidate_simulations: 19999}).issues[0].code, 'simulation_limit');
    assert.equal(buildWorkload(input, {ivivc_propagation_draws: 9999999}).issues[0].code, 'propagation_limit');
    assert.equal(buildWorkload({...input, evaluationPoints: 11}).issues[0].code, 'point_limit');
    assert.equal(buildWorkload({...input, simulations: 201}).issues[0].code, 'simulations');
    assert.equal(buildWorkload({...input, intervalDraws: 501}).issues[0].code, 'draws');
    assert.equal(buildWorkload({...input, candidateCount: 0}).issues[0].field, 'combined-candidates');
    const restricted = buildWorkload({...input, candidateCount: 37}, {candidates: 36, ivivc_point_draws: 1000});
    assert.deepEqual(restricted.issues.map(issue => issue.code), ['candidate_limit', 'point_limit']);
    assert.equal(restricted.limits.candidates, 36);
});
