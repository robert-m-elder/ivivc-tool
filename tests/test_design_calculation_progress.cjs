'use strict';

const assert = require('node:assert/strict');
const test = require('node:test');
const progress = require('../static/js/design-calculation-progress.js');

const preparing = {type: 'progress', stage: 'preparing', completed: 0, total: null};
const simulating = {type: 'progress', stage: 'simulating', completed: 1, total: 2,
    candidate_index: 1, candidate_count: 1, assessment: 'ivivc', assessment_completed: 1, assessment_total: 2};
const result = {type: 'result', ok: true, html: '<section>Résumé — α</section>'};
const encode = event => JSON.stringify(event) + '\n';
function response(events, {bytes = false, newline = true} = {}) {
    let text = events.map(encode).join('');
    if (!newline) text = text.trimEnd();
    const data = new TextEncoder().encode(text);
    return new Response(new ReadableStream({start(controller) {
        if (bytes) for (const byte of data) controller.enqueue(Uint8Array.of(byte));
        else controller.enqueue(data);
        controller.close();
    }}), {headers: {'content-type': progress.mimetype + '; charset=utf-8'}});
}

test('stream support and ordinary JSON fallback include validation errors', async () => {
    assert.equal(progress.supported(), true);
    for (const ok of [true, false]) {
        const payload = {ok, errors: [{field_id: 'n_simulations', message: 'Choose a count.'}]};
        assert.deepEqual(await progress.read(Response.json(payload, {status: ok ? 200 : 400})), payload);
    }
});

test('split UTF-8 characters, split lines, multiple lines, CRLF and an unterminated final line', async () => {
    for (const bytes of [true, false]) for (const newline of [true, false]) {
        const seen = [];
        assert.deepEqual(await progress.read(response([preparing, simulating, result], {bytes, newline}),
            event => seen.push(event)), result);
        assert.deepEqual(seen, [preparing, simulating]);
    }
    const buffered = {headers: {get: () => progress.mimetype},
        text: async () => '\r\n' + encode(result).replaceAll('\n', '\r\n')};
    assert.deepEqual(await progress.read(buffered), result);
});

test('reports progress while a response is still open and waits for its final result', async () => {
    let controller, finished = false;
    const seen = [];
    const body = new ReadableStream({start(value) { controller = value; }});
    const reading = progress.read(new Response(body, {headers: {'content-type': progress.mimetype}}),
        event => seen.push(event)).then(value => { finished = true; return value; });
    controller.enqueue(new TextEncoder().encode(encode(preparing) + encode(simulating)));
    await new Promise(setImmediate);
    assert.equal(finished, false);
    assert.deepEqual(seen, [preparing, simulating]);
    controller.enqueue(new TextEncoder().encode(encode({...simulating, completed: 2, assessment_completed: 2}) +
        encode({type: 'progress', stage: 'summarizing', completed: 2, total: 2})));
    await new Promise(setImmediate);
    assert.equal(finished, false);
    controller.enqueue(new TextEncoder().encode(encode(result)));
    controller.close();
    assert.deepEqual(await reading, result);
});

test('heartbeats are silent and a terminal calculation failure is returned to the normal error UI', async () => {
    const failure = {type: 'result', ok: false, errors: [{field_id: 'combined-candidates', message: 'No valid candidates.'}]};
    const seen = [];
    assert.deepEqual(await progress.read(response([{type: 'heartbeat'}, preparing, failure]),
        event => seen.push(event)), failure);
    assert.deepEqual(seen, [preparing]);
});

for (const [name, events] of [
    ['missing result', [preparing]],
    ['unknown event', [{type: 'other'}]],
    ['negative count', [{...simulating, completed: -1}, result]],
    ['excess count', [{...simulating, completed: 3}, result]],
    ['fractional count', [{...simulating, completed: .5}, result]],
    ['regression', [simulating, {...simulating, completed: 0}, result]],
    ['changed total', [simulating, {...simulating, total: 3}, result]],
    ['unknown assessment', [{...simulating, assessment: '<script>'}, result]],
    ['invalid design', [{...simulating, candidate_index: 2}, result]],
    ['invalid assessment count', [{...simulating, assessment_completed: 3}, result]],
    ['invalid skipped count', [{...simulating, skipped: 1, requested_total: 2}, result]],
    ['duplicate result', [result, result]],
    ['progress after result', [result, simulating]],
    ['invalid terminal result', [{type: 'result', ok: 'true'}]],
]) test('rejects ' + name, async () => {
    await assert.rejects(progress.read(response(events)));
});

test('malformed data and connection errors reject without returning partial results', async () => {
    for (const text of ['{"type":', encode(preparing) + 'invalid\n']) {
        await assert.rejects(progress.read(new Response(text, {headers: {'content-type': progress.mimetype}})));
    }
    const broken = new ReadableStream({start(controller) { controller.error(new Error('lost connection')); }});
    await assert.rejects(progress.read(new Response(broken, {headers: {'content-type': progress.mimetype}})), /lost connection/);
});

test('invalid streams cancel their reader and release its lock', async () => {
    let cancelled = false;
    const body = new ReadableStream({
        start(controller) { controller.enqueue(new TextEncoder().encode('invalid\n')); },
        cancel() { cancelled = true; },
    });
    await assert.rejects(progress.read(new Response(body, {headers: {'content-type': progress.mimetype}})));
    assert.equal(cancelled, true);
    assert.equal(body.locked, false);
});

test('messages distinguish preparation, assessments, summarization and skipped schedules', () => {
    assert.match(progress.message(preparing), /Preparing source curves/);
    assert.equal(progress.message(simulating), 'Processed 1 / 2 candidate-study simulations · Design 1 / 1 · IVIVC assessment: 1 / 2');
    assert.match(progress.message({...simulating, total: 8100, completed: 1000}), /1,000 \/ 8,100/);
    const zero = {type: 'progress', stage: 'summarizing', completed: 0, total: 0,
        requested_total: 4, skipped: 4};
    assert.match(progress.message(zero), /Processed 0 \/ 0.*Summarizing results.*4 skipped \(unavailable schedules\)/);
});
