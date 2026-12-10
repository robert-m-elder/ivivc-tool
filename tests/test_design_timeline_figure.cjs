'use strict';

const assert = require('node:assert/strict');
const test = require('node:test');
const figure = require('../static/js/design-timeline-figure.js');

function point(time, options = {}) {
    return {time, completed: false, baseline: false, timing_baseline: false, user_fixed: false,
        latest_before: [], contributes_to: [], deadline_eligibility: [], completed_rows: 0, new_replicates: 3, ...options};
}

function fixture() {
    return {schema_version: 1, reference: {time: [0, 10]}, schedule_data: {
        baseline_time: .5, latest_completed_time: 2, first_opportunity_time: 0,
        evaluation_time_range: [0, 10], future_policy: 'gap_fill', requirements: [
            {kind: 'window', label: 'Early window', lower: 0, upper: 4, minimum_count: 2, count_scope: 'all', status: 'available'},
            {kind: 'latest_before', label: 'Latest by six', lower: 2, upper: 6, status: 'available'},
            {kind: 'window', label: 'Beyond horizon', lower: 1, upper: null, status: 'beyond_horizon'},
        ], schedules: [
            {id: 'schedule-0', name: 'Suggested · 4 times', points: [point(0, {completed: true, completed_rows: 2}), point(1), point(4, {user_fixed: true, latest_before: ['Latest by six'], contributes_to: ['Early window', 'Other window']}), point(9)]},
            {id: 'schedule-1', name: 'Evenly spaced · 3 times', points: [point(0, {completed: true}), point(5, {user_fixed: true}), point(10)]},
            {id: 'schedule-2', name: 'Manual · comparison', points: [point(0, {completed: true}), point(2), point(8)]},
            {id: 'schedule-3', name: 'Manual · fourth', points: [point(0), point(2), point(7)]},
        ],
    }};
}

const schedules = spec => spec.data.filter(trace => trace.meta.kind === 'schedule');

test('selected schedules stack in original order on one shared numeric time axis', () => {
    const value = figure.build(fixture(), ['schedule-2', 'schedule-0']);
    const lines = schedules(value);
    assert.equal(lines.length, 2);
    assert.deepEqual(lines.map(line => line.meta.schedule_id), ['schedule-0', 'schedule-2']);
    assert.deepEqual(lines[0].y, [0, 0, 0, 0]);
    assert.deepEqual(lines[1].y, [1, 1, 1]);
    assert.equal(value.layout.xaxis2, undefined);
    assert.deepEqual(value.layout.yaxis.tickvals, [0, 1]);
});

test('marker symbols distinguish actual retained roles', () => {
    const value = figure.build(fixture(), ['schedule-0', 'schedule-1'], {'schedule-0': '#123456', 'schedule-1': '#abcdef'});
    const [first, second] = schedules(value);
    assert.deepEqual(first.marker.symbol, ['circle-open', 'circle', 'diamond', 'circle']);
    assert.deepEqual(second.marker.symbol, ['circle-open', 'square', 'circle']);
});

test('overlapping fixed, latest-before and window roles all remain in hover text', () => {
    const point = schedules(figure.build(fixture(), ['schedule-0']))[0].text[2];
    assert.match(point, /Fixed by the user/);
    assert.match(point, /Selected by latest-before rule: Latest by six/);
    assert.match(point, /Contributes to window: Early window/);
    assert.match(point, /Contributes to window: Other window/);
    assert.match(point, /Planned independent replicates: 3/);
});

test('unsampled baseline is a guide and does not add a sampling point', () => {
    const value = figure.build(fixture(), ['schedule-0']);
    const baseline = value.layout.shapes.find(shape => shape.name === 'milestone-baseline');
    assert.equal(baseline.x0, .5);
    assert.equal(baseline.x1, .5);
    assert.equal(baseline.yref, 'paper');
    assert.equal(schedules(value)[0].x.includes(.5), false);
    assert.match(value.data.find(trace => trace.meta.guide === 'milestone-baseline').hovertemplate, /no observation is added/);
});

test('resolved windows and deadlines retain exact bounds while unresolved bounds are not drawn', () => {
    const value = figure.build(fixture(), ['schedule-0']);
    const window = value.layout.shapes.find(shape => shape.name === 'window-0');
    const deadline = value.layout.shapes.find(shape => shape.name === 'deadline-1');
    assert.deepEqual([window.x0, window.x1], [0, 4]);
    assert.deepEqual([deadline.x0, deadline.x1], [6, 6]);
    assert.equal(value.layout.shapes.some(shape => shape.name === 'window-2'), false);
    assert.match(value.data.find(trace => trace.meta.kind === 'window').hovertemplate, /Required window: \(0, 4\]/);
});

test('gap filling keeps earlier new times and latest completion on the shared axis', () => {
    const value = figure.build(fixture(), ['schedule-0']);
    assert.equal(schedules(value)[0].x.includes(1), true);
    assert.ok(value.layout.xaxis.range[0] <= 0);
    assert.ok(value.layout.xaxis.range[1] >= 10);
    const latest = value.data.find(trace => trace.meta.guide === 'latest-completed');
    assert.match(latest.hovertemplate, /Gap filling may include new earlier times/);
    assert.deepEqual(latest.x, [2, 2]);
});

test('coincident baseline and latest completion use one combined guide', () => {
    const data = fixture();
    data.schedule_data.baseline_time = 2;
    const value = figure.build(data, ['schedule-0']);
    assert.equal(value.layout.shapes.filter(shape => ['milestone-baseline', 'latest-completed'].includes(shape.name)).length, 1);
    assert.match(value.data.find(trace => trace.meta.guide === 'milestone-baseline').hovertemplate, /Also the latest completed time/);
});

test('hostile labels are escaped in ticks, names, and hover content', () => {
    const data = fixture();
    data.schedule_data.schedules[0].name = '<b>Source & schedule</b>';
    data.schedule_data.schedules[0].points[2].latest_before = ['<img src=x>'];
    data.schedule_data.requirements[0].label = '<a href="x">window</a>';
    const value = figure.build(data, ['schedule-0']);
    const first = schedules(value)[0];
    assert.equal(first.name, '&lt;b&gt;Source &amp; schedule&lt;/b&gt;');
    assert.match(first.text[2], /&lt;img src=x&gt;/);
    assert.match(value.data.find(trace => trace.meta.kind === 'window').hovertemplate, /&lt;a href=&quot;x&quot;&gt;/);
    assert.equal(JSON.stringify(value).includes('<img'), false);
    assert.equal(value.layout.yaxis.ticktext[0].includes('<b>'), false);
});

test('no selection is empty, unknown IDs are ignored, duplicate IDs collapse and selection is capped at three', () => {
    const data = fixture();
    assert.equal(figure.build(data, []), null);
    assert.equal(figure.build(data, ['unknown']), null);
    assert.equal(figure.build(null, []), null);
    assert.equal(figure.build(data, ['schedule-0', 'schedule-0']).layout.yaxis.tickvals.length, 1);
    assert.equal(schedules(figure.build(data, ['schedule-0', 'schedule-1', 'schedule-2', 'schedule-3'])).length, 3);
});

test('building a timeline does not mutate inspection data or selection', () => {
    const data = fixture(), ids = ['schedule-1', 'schedule-0'];
    const before = JSON.stringify(data), selected = JSON.stringify(ids);
    const first = figure.build(data, ids);
    assert.equal(JSON.stringify(data), before);
    assert.equal(JSON.stringify(ids), selected);
    assert.deepEqual(first, figure.build(data, ids));
    assert.equal(JSON.stringify(first).includes('Infinity'), false);
});

test('configured timelines retain five requested rows, native coordinates, colors and unavailable rows', () => {
    const data = fixture();
    data.schedule_data.schedules.push(
        {id: 'schedule-4', name: 'Unavailable candidate', status: 'Schedule unavailable',
            message: 'No feasible <sampling> schedule', available: false, simulated: false, points: []},
        {id: 'schedule-5', name: 'Sixth candidate', points: [point(3), point(8)]});
    const ids = data.schedule_data.schedules.map(schedule => schedule.id).reverse();
    const colors = {'schedule-0': '#123456', 'schedule-1': '#234567', 'schedule-2': '#345678',
        'schedule-3': '#456789', 'schedule-4': '#56789a'};
    const options = {maximum: 5, timeLabel: 'In vitro time', title: 'In vitro schedules',
        revision: 'combined-timeline-in_vitro'};
    const before = JSON.stringify(data);
    const value = figure.build(data, ids, colors, options);
    const lines = schedules(value);
    assert.deepEqual(lines.map(line => line.meta.schedule_id), data.schedule_data.schedules.slice(0, 5).map(row => row.id));
    assert.deepEqual(lines.map(line => line.x), data.schedule_data.schedules.slice(0, 5).map(row => row.points.map(point => point.time)));
    assert.deepEqual(lines.map(line => line.marker.color), Object.values(colors));
    assert.deepEqual(value.layout.yaxis.tickvals, [0, 1, 2, 3, 4]);
    assert.equal(value.layout.xaxis.title.text, options.timeLabel);
    assert.equal(value.layout.title.text, options.title);
    assert.equal(value.layout.uirevision, options.revision);
    assert.ok(lines.every(line => line.hovertemplate.includes(options.timeLabel)));
    const unavailable = value.layout.annotations.find(item => item.y === 4);
    assert.ok(unavailable);
    assert.equal(unavailable.xref, 'paper');
    assert.ok(unavailable.hovertext.includes('No feasible &lt;sampling&gt; schedule'));
    assert.deepEqual(lines[4].x, []);
    assert.deepEqual(lines[4].y, []);
    assert.equal(JSON.stringify(data), before);
    assert.equal(schedules(figure.build(data, ids)).length, 3);
});

test('repeated retained times keep separate new markers and supplied counts without moving time', () => {
    const data = fixture();
    const schedule = data.schedule_data.schedules[0];
    schedule.simulated = false;
    schedule.available = true;
    schedule.status = 'Excluded because another environment is unavailable';
    schedule.message = 'These explicit times remain specified.';
    data.schedule_data.completed_points = [
        point(2, {completed: true, completed_rows: 2, completed_units: 12}),
        point(3, {completed: true, completed_rows: 2, completed_units: null}),
    ];
    schedule.points = [
        point(2, {new_replicates: 4}),
        point(4, {new_replicates: 6}),
    ];
    data.schedule_data.schedules[1].points = [];
    const before = JSON.stringify(data);
    const value = figure.build(data, [schedule.id, 'schedule-1'], {}, {maximum: 5});
    const [line, retainedOnly] = schedules(value);
    assert.deepEqual(line.x, [2, 3, 2, 4]);
    assert.notEqual(line.y[0], line.y[2]);
    assert.equal((line.y[0] + line.y[2]) / 2, 0);
    assert.deepEqual([line.y[1], line.y[3]], [0, 0]);
    assert.deepEqual(line.marker.symbol, ['circle-open', 'circle-open', 'circle', 'circle']);
    assert.deepEqual(line.text[0].match(/\d+/g), ['2', '12']);
    assert.deepEqual(line.text[1].match(/\d+/g), ['2']);
    assert.deepEqual(line.text[2].match(/\d+/g), ['4']);
    assert.ok(line.text.every(text => text.includes(schedule.status) && text.includes(schedule.message)));
    assert.deepEqual(retainedOnly.x, [2, 3]);
    assert.deepEqual(retainedOnly.y, [1, 1]);
    assert.equal(value.layout.annotations.length, 0);
    assert.equal(JSON.stringify(data), before);
});
