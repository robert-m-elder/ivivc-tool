/* Read request-scoped calculation updates without changing the submitted draft. */
(function (root, factory) {
    'use strict';
    const api = factory();
    if (typeof module === 'object' && module.exports) module.exports = api;
    if (root) root.DesignCalculationProgress = api;
})(typeof window === 'undefined' ? null : window, function () {
    'use strict';

    const mimetype = 'application/x-ndjson';
    const integer = value => Number.isSafeInteger(value) && value >= 0;
    const number = value => value.toLocaleString('en-US');
    const assessments = {
        observations: 'Generating study observations', in_vitro: 'In vitro curve recovery',
        in_vivo: 'In vivo curve recovery', ivivc: 'IVIVC assessment',
    };

    function supported() {
        return typeof TextDecoder === 'function' && typeof ReadableStream === 'function';
    }

    function message(event) {
        if (event.total === null) return 'Preparing source curves and candidate schedules…';
        let text = 'Processed ' + number(event.completed) + ' / ' + number(event.total) +
            ' candidate-study simulations';
        if (event.stage === 'preparing') text += ' · Preparing assessments…';
        if (event.stage === 'summarizing') text += ' · Summarizing results…';
        if (event.stage === 'simulating') {
            text += ' · Design ' + number(event.candidate_index) + ' / ' + number(event.candidate_count);
            text += ' · ' + assessments[event.assessment];
            if (event.assessment !== 'observations') {
                text += ': ' + number(event.assessment_completed) + ' / ' + number(event.assessment_total);
            }
        }
        if (event.skipped) text += ' · ' + number(event.skipped) + ' skipped (unavailable schedules)';
        return text;
    }

    async function read(response, onProgress = () => {}) {
        const contentType = response.headers?.get?.('content-type') || '';
        if (contentType.split(';')[0].trim().toLowerCase() !== mimetype) return response.json();
        let buffer = '', result = null, completed = 0, total = null;
        function line(value) {
            if (!value.trim()) return;
            const event = JSON.parse(value);
            if (!event || typeof event !== 'object' || Array.isArray(event)) throw new Error('Invalid calculation event.');
            if (event.type === 'heartbeat') return;
            if (result !== null) throw new Error('Calculation event after result.');
            if (event.type === 'result' && typeof event.ok === 'boolean') {
                result = event;
                return;
            }
            if (event.type !== 'progress' || !['preparing', 'simulating', 'summarizing'].includes(event.stage) ||
                    !integer(event.completed) || (event.total !== null && !integer(event.total)) ||
                    (event.total === null ? event.completed !== 0 || total !== null : event.completed > event.total) ||
                    event.completed < completed || (total !== null && event.total !== total)) {
                throw new Error('Invalid calculation progress.');
            }
            if (event.stage === 'simulating' && (!integer(event.candidate_index) || event.candidate_index < 1 ||
                    !integer(event.candidate_count) || event.candidate_index > event.candidate_count ||
                    !Object.hasOwn(assessments, event.assessment) || !integer(event.assessment_completed) ||
                    !integer(event.assessment_total) || event.assessment_completed > event.assessment_total)) {
                throw new Error('Invalid assessment progress.');
            }
            if (event.skipped !== undefined && (!integer(event.skipped) || !integer(event.requested_total) ||
                    event.total === null || event.total + event.skipped !== event.requested_total)) {
                throw new Error('Invalid skipped simulation count.');
            }
            completed = event.completed;
            total = event.total;
            onProgress(event);
        }
        function append(text, final = false) {
            buffer += text;
            let end;
            while ((end = buffer.indexOf('\n')) >= 0) {
                line(buffer.slice(0, end));
                buffer = buffer.slice(end + 1);
            }
            if (final && buffer.trim()) line(buffer);
        }
        if (response.body?.getReader) {
            const reader = response.body.getReader();
            const decoder = new TextDecoder('utf-8', {fatal: true});
            try {
                while (true) {
                    const chunk = await reader.read();
                    if (chunk.done) break;
                    append(decoder.decode(chunk.value, {stream: true}));
                }
                append(decoder.decode(), true);
                if (result === null) throw new Error('Calculation stream ended before its result.');
            } catch (error) {
                try { await reader.cancel(); } catch (_) { /* Keep the original read error. */ }
                throw error;
            } finally {
                reader.releaseLock();
            }
        } else {
            // A buffering intermediary can still return the same final payload.
            append(await response.text(), true);
        }
        if (result === null) throw new Error('Calculation stream ended before its result.');
        return result;
    }

    return {supported, read, message, mimetype};
});
