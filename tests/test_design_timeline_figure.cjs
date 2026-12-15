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

function rowRequirements() {
    return {schema_version: 1, schedule_data: {requirements: [], completed_points: [], schedules: [
        {id: 'generated', name: 'Generated <design>', status: 'available', baseline_time: .5,
            points: [point(1.25), point(7.123456789)], timing_requirements: [
                {kind: 'window', label: 'Coverage <window>', lower: .125, upper: 40.123456789,
                    minimum_count: 3, achieved_count: 2, count_scope: 'all', status: 'unmet', message: 'One more time is needed.'},
                {kind: 'latest_before', label: 'Latest <deadline>', upper: 8., deadline: 7.5,
                    latest_selected: true, selected_time: 7.123456789, status: 'satisfied'},
            ]},
        {id: 'manual', name: 'Unconstrained manual', points: [point(2), point(6)], timing_requirements: []},
        {id: 'unavailable', name: 'Unavailable requested schedule', status: 'infeasible', points: [], timing_requirements: [
            {kind: 'window', label: 'Known bounds', lower: 3.25, upper: 9.875, minimum_count: 2,
                achieved_count: null, status: 'not_evaluated', message: 'No schedule timing evaluation is available.'},
            {kind: 'window', label: 'Unresolved milestone', lower: 2., upper: null, status: 'beyond_horizon'},
            {kind: 'latest_before', label: 'Unresolved deadline', upper: null, status: 'unavailable'},
            {kind: 'latest_before', label: 'Eligibility only', upper: 9., latest_selected: false, selected_time: 8.},
        ]},
    ]}};
}

test('schedule-specific windows and deadlines stay on their own row beside unconstrained manual times', () => {
    const data = rowRequirements(), before = JSON.stringify(data);
    const spec = figure.build(data, ['manual', 'generated'], {}, {maximum: 5});
    const window = spec.layout.shapes.find(shape => shape.name === 'schedule-0-window-0');
    const deadline = spec.layout.shapes.find(shape => shape.name === 'schedule-0-deadline-1');
    assert.equal(window.yref, 'y');
    assert.deepEqual([window.x0, window.x1], [.125, 40.123456789]);
    assert.ok(window.y0 > -.5 && window.y0 < 0 && window.y1 > 0 && window.y1 < .5);
    assert.deepEqual([deadline.x0, deadline.x1, deadline.y0, deadline.y1], [7.5, 7.5, window.y0, window.y1]);
    assert.ok(spec.layout.xaxis.range[1] > 40.123456789);
    assert.equal(spec.layout.shapes.some(shape => shape.name.startsWith('schedule-1-window-') ||
        shape.name.startsWith('schedule-1-deadline-')), false);
    const hover = spec.data.find(trace => trace.meta.kind === 'window').hovertemplate;
    assert.match(hover, /Generated &lt;design&gt;/);
    assert.match(hover, /Coverage &lt;window&gt;/);
    assert.match(hover, /Required window: \(0.125, 40.123456789\]/);
    assert.match(hover, /Minimum distinct times: 3/);
    assert.match(hover, /Qualifying distinct times: 2/);
    assert.match(hover, /Completed and new qualifying times/);
    assert.match(hover, /unmet/);
    assert.match(spec.data.find(trace => trace.meta.guide === 'schedule-0-deadline-1').hovertemplate,
        /Certified latest-before selection: 7.123456789/);
    assert.deepEqual(schedules(spec).map(trace => trace.x), [[1.25, 7.123456789], [2, 6]]);
    const baseline = spec.layout.shapes.find(shape => shape.name === 'schedule-0-milestone-baseline');
    assert.deepEqual([baseline.x0, baseline.y0, baseline.y1], [.5, window.y0, window.y1]);
    assert.equal(schedules(spec)[0].x.includes(.5), false);
    assert.equal(JSON.stringify(data), before);
});

test('unavailable schedules retain known rule bounds without inventing counts, selected times, or unresolved bounds', () => {
    const spec = figure.build(rowRequirements(), ['manual', 'unavailable']);
    const window = spec.layout.shapes.find(shape => shape.name === 'schedule-1-window-0');
    assert.deepEqual([window.x0, window.x1], [3.25, 9.875]);
    assert.ok(window.y0 > .5 && window.y0 < 1 && window.y1 > 1 && window.y1 < 1.5);
    assert.equal(spec.layout.shapes.some(shape => /window-1|deadline-2/.test(shape.name)), false);
    const hover = spec.data.find(trace => trace.meta.kind === 'window').hovertemplate;
    assert.match(hover, /not evaluated/);
    assert.doesNotMatch(hover, /Qualifying distinct times/);
    const deadline = spec.data.find(trace => trace.meta.guide === 'schedule-1-deadline-3');
    assert.match(deadline.hovertemplate, /not automatically a certified/);
    assert.doesNotMatch(deadline.hovertemplate, /Certified latest-before selection:/);
    assert.deepEqual(schedules(spec)[1].x, []);
    assert.equal(spec.layout.annotations[0].y, 1);
    assert.equal(spec.data.some(trace => trace.x.includes(null)), false);
});

test('changing selected rows moves their timing overlays and drops unselected bounds without changing retained data', () => {
    const data = rowRequirements(), before = JSON.stringify(data);
    const both = figure.build(data, ['unavailable', 'generated']);
    const only = figure.build(data, ['unavailable']);
    assert.deepEqual(both.layout.yaxis.tickvals, [0, 1]);
    const moved = only.layout.shapes.find(shape => shape.name === 'schedule-0-window-0');
    assert.deepEqual([moved.x0, moved.x1], [3.25, 9.875]);
    assert.ok(moved.y0 > -.5 && moved.y0 < 0 && moved.y1 > 0 && moved.y1 < .5);
    assert.ok(only.layout.xaxis.range[1] < 40.123456789);
    assert.ok(only.data.every(trace => trace.meta.schedule_id === 'unavailable'));
    assert.equal(only.layout.shapes.some(shape => shape.name.includes('milestone-baseline')), false);
    assert.deepEqual(schedules(only)[0].x, []);
    assert.equal(JSON.stringify(data), before);
});

test('per-schedule retained timing roles reach hover while original coordinates and counts stay fixed', () => {
    const data = rowRequirements();
    data.schedule_data.completed_points = [
        point(0, {completed: true, completed_rows: 1, completed_units: 3}),
        point(2, {completed: true, completed_rows: 2, completed_units: null}),
    ];
    const [generated, manual] = data.schedule_data.schedules;
    generated.baseline_time = 0;
    generated.completed_points = data.schedule_data.completed_points.map((item, index) => ({...item,
        baseline: index === 0, timing_baseline: index === 0,
        contributes_to: index === 1 ? ['Coverage <window>'] : []}));
    generated.points = [point(2), point(7.123456789)];
    manual.completed_points = data.schedule_data.completed_points.map(item => ({...item}));
    const before = JSON.stringify(data);
    const [first, second] = schedules(figure.build(data, ['generated', 'manual']));
    assert.deepEqual(first.x, [0, 2, 2, 7.123456789]);
    assert.deepEqual(second.x, [0, 2, 2, 6]);
    assert.match(first.text[0], /milestone response baseline/);
    assert.match(first.text[0], /Fixed timing baseline/);
    assert.match(first.text[1], /Contributes to window: Coverage &lt;window&gt;/);
    assert.doesNotMatch(second.text[0] + second.text[1], /baseline|Contributes to window/);
    for (const line of [first, second]) {
        assert.match(line.text[0], /Retained completed rows at this time: 1/);
        assert.match(line.text[0], /Reported independent units at this retained time: 3/);
        assert.match(line.text[1], /Retained completed rows at this time: 2/);
        assert.match(line.text[1], /Independent unit count at this retained time was not supplied/);
        assert.deepEqual(line.marker.symbol.slice(0, 2), ['circle-open', 'circle-open']);
    }
    assert.equal(JSON.stringify(data), before);
});
