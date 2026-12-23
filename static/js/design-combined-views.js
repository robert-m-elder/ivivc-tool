/* Arrange existing Combined results for display; never fit or simulate here. */
(function (root, factory) {
    'use strict';
    const api = factory();
    if (typeof module === 'object' && module.exports) module.exports = api;
    if (root) root.DesignCombinedViews = api;
})(typeof window === 'undefined' ? null : window, function () {
    'use strict';

    const finite = value => typeof value === 'number' && Number.isFinite(value);
    const count = value => Number.isInteger(value) && value > 0;
    const array = value => Array.isArray(value) ? value : [];
    const sorted = values => [...new Set(values.filter(count))].sort((a, b) => a - b);
    const escape = value => String(value ?? '').replace(/[&<>"']/g, character =>
        ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[character]));
    const colors = ['#296a83', '#a75328', '#557a46', '#8458a4', '#a32f48', '#487f77'];
    const allocation = (candidate, side) => candidate.allocation?.[side];
    const pairKey = pair => pair.number_of_times + ':' + pair.replicates;
    const pairLabel = pair => 'N = ' + pair.number_of_times + ', n = ' + pair.replicates;

    function intervalAvailability(value) {
        const points = value?.interval_points, studies = value?.complete_studies;
        if (!points) return {complete: true, description: ''};
        return {
            complete: points.total > 0 && points.count === points.total,
            description: points.count + ' / ' + points.total + ' interval points' +
                (studies ? '; ' + (studies.count ?? '—') + ' / ' + studies.total + ' studies with all widths' : ''),
        };
    }

    function outcomeLabel(overview, metric) {
        const key = metric.group || '';
        const environment = array(overview.environments).find(item =>
            key === 'recovery.' + item.key || key.startsWith('recovery.' + item.key + '.'));
        const group = array(overview.groups).find(item => item.key === key);
        const context = metric.comparison_label || environment?.label || group?.label;
        const label = metric.axis_label || metric.short_label || metric.label;
        return context ? context + ' · ' + label : label;
    }

    function traceUid(key) {
        // Plotly inserts UIDs into CSS selectors when cleaning up old traces.
        // Encoding preserves distinct keys even when names contain punctuation.
        return 'combined-' + Array.from(key, character => character.codePointAt(0).toString(16)).join('-');
    }

    function assessments(overview) {
        // Older result records lack dependency metadata. Recovery still has an
        // unambiguous environment; other legacy outputs retain both choices.
        const rows = new Map();
        for (const metric of array(overview.metrics)) {
            const recovery = /^recovery\.(in_vitro|in_vivo)/.exec(metric.key);
            const key = metric.assessment_key || (recovery ? 'recovery.' + recovery[1] :
                metric.group || metric.key.split('.').slice(0, 2).join('.'));
            const supplied = array(overview.assessments).find(item => item.key === key);
            const group = array(overview.groups).find(item => item.key === key);
            if (!rows.has(key)) rows.set(key, {key,
                label: supplied?.label || group?.label || (recovery ?
                    (recovery[1] === 'in_vitro' ? 'In vitro' : 'In vivo') + ' curve recovery' :
                    key === 'ivivc.prediction' ? 'Independent target predictions' : 'IVIVC relationship'),
                environments: supplied?.environments || (recovery ? [recovery[1]] : ['in_vitro', 'in_vivo']),
                description: supplied?.description || '', metric_keys: []});
            rows.get(key).metric_keys.push(metric.key);
        }
        return [...rows.values()];
    }

    function matrix(overview, {environment, companion, singleEnvironment = false} = {}) {
        const empty = {available: false, mode: null, environment: null, environments: [],
            companionSide: null, companions: [], companion: null, candidates: [],
            rowValues: [], columnValues: [], rows: [], label: '', context: ''};
        const systematic = array(overview.candidates).filter(candidate => candidate.origin === 'systematic');
        if (!systematic.length) return empty;
        const first = systematic[0], mode = first.sweep_mode;
        const candidates = systematic.filter(candidate => candidate.sweep_id === first.sweep_id &&
            candidate.sweep_mode === mode);
        const environments = array(overview.environments).filter(item => candidates.some(candidate => {
            const pair = allocation(candidate, item.key);
            return pair && count(pair.number_of_times) && count(pair.replicates);
        }));
        if (!environments.length) return empty;
        if (environment && !environments.some(item => item.key === environment)) return empty;
        const preferred = environment || (['in_vitro', 'in_vivo'].includes(mode) ? mode : null);
        const shown = environments.find(item => item.key === preferred) ||
            environments.find(item => item.key === 'in_vivo') || environments[0];
        const other = singleEnvironment ? null : environments.find(item => item.key !== shown.key);
        const companions = [];
        let selected = candidates, companionValue = null;
        if (mode !== 'matched' && other) {
            const options = new Map();
            candidates.forEach(candidate => {
                const pair = allocation(candidate, other.key);
                if (pair && count(pair.number_of_times) && count(pair.replicates))
                    options.set(pairKey(pair), {key: pairKey(pair), label: pairLabel(pair)});
            });
            companions.push(...options.values());
            companionValue = companions.find(item => item.key === companion)?.key || companions[0]?.key || null;
            selected = candidates.filter(candidate => {
                const pair = allocation(candidate, other.key);
                return pair && pairKey(pair) === companionValue;
            });
        }
        const specification = array(overview.specifications).find(item => item.origin === 'systematic' &&
            item.sweep_id === first.sweep_id);
        const rowValues = sorted([...array(specification?.time_options?.[shown.key]),
            ...candidates.map(candidate => allocation(candidate, shown.key)?.number_of_times)]);
        const columnValues = sorted([...array(specification?.replicate_options?.[shown.key]),
            ...candidates.map(candidate => allocation(candidate, shown.key)?.replicates)]);
        const rows = rowValues.map(number_of_times => ({number_of_times,
            cells: columnValues.map(replicates => ({replicates, candidates: selected.filter(candidate => {
                const pair = allocation(candidate, shown.key);
                return pair?.number_of_times === number_of_times && pair.replicates === replicates;
            })}))}));
        let label = shown.label + ' new distinct times and replicates';
        let context = 'Each cell identifies a requested systematic candidate.';
        if (singleEnvironment) {
            context = 'All companion allocations are included; counts describe ' + shown.label.toLowerCase() + ' schedules.';
        } else if (mode === 'matched' && environments.length > 1) {
            label = 'Both environments — matched counts';
            context = 'Both environments use these count pairs; their actual generated times may differ.';
        } else if (other) {
            const pair = allocation(selected[0] || first, other.key);
            context = other.label + ' held at ' + (pair ? pairLabel(pair) : 'the selected allocation') + '.';
        }
        return {available: true, mode, environment: shown.key, environments, singleEnvironment,
            companionSide: other?.key || null, companions, companion: companionValue,
            candidates: selected, rowValues, columnValues, rows, label, context};
    }

    function jointMatrix(overview, {metric} = {}) {
        const empty = {available: false, candidates: [], rowPairs: [], columnPairs: [], rows: [],
            scale: {minimum: null, maximum: null}};
        const first = array(overview.candidates).find(candidate => candidate.origin === 'systematic');
        if (first?.sweep_mode !== 'independent' || !['in_vitro', 'in_vivo'].every(side =>
            array(overview.environments).some(environment => environment.key === side))) return empty;
        const validPair = pair => pair && count(pair.number_of_times) && count(pair.replicates);
        const candidates = array(overview.candidates).filter(candidate => candidate.origin === 'systematic' &&
            candidate.sweep_id === first.sweep_id && candidate.sweep_mode === first.sweep_mode &&
            validPair(allocation(candidate, 'in_vitro')) && validPair(allocation(candidate, 'in_vivo')));
        if (!candidates.length) return empty;
        const pairs = side => [...new Map(candidates.map(candidate => {
            const pair = allocation(candidate, side);
            return [pairKey(pair), {key: pairKey(pair), label: pairLabel(pair),
                number_of_times: pair.number_of_times, replicates: pair.replicates}];
        })).values()].sort((a, b) => a.number_of_times - b.number_of_times || a.replicates - b.replicates);
        const rowPairs = pairs('in_vitro'), columnPairs = pairs('in_vivo'), cells = new Map();
        candidates.forEach(candidate => {
            const key = pairKey(allocation(candidate, 'in_vitro')) + '|' + pairKey(allocation(candidate, 'in_vivo'));
            if (!cells.has(key)) cells.set(key, []);
            cells.get(key).push(candidate);
        });
        // Coordinates come from requested allocations, including failed schedules.
        // Each joint candidate retains its own metric; never pool across a cell.
        const rows = rowPairs.map(pair => ({pair, cells: columnPairs.map(column => ({pair: column,
            candidates: cells.get(pair.key + '|' + column.key) || []}))}));
        const values = candidates.filter(candidate => candidate.simulated &&
            candidate.metrics?.[metric]?.status !== 'beyond_horizon' && candidate.metrics?.[metric]?.count > 0)
            .map(candidate => candidate.metrics[metric].value).filter(finite);
        return {available: true, candidates, rowPairs, columnPairs, rows,
            scale: {minimum: values.length ? Math.min(...values) : null,
                maximum: values.length ? Math.max(...values) : null}};
    }

    function matrixShade(value, {minimum, maximum} = {}) {
        if (![value, minimum, maximum].every(finite)) return null;
        const span = maximum - minimum;
        const ratio = span === 0 ? .5 : finite(span) ? (value - minimum) / span :
            (value / 2 - minimum / 2) / (maximum / 2 - minimum / 2);
        const position = Math.max(0, Math.min(1, ratio));
        const start = [245, 249, 252], end = [145, 190, 208];
        return '#' + start.map((channel, index) => Math.round(channel + (end[index] - channel) * position)
            .toString(16).padStart(2, '0')).join('');
    }

    function point(candidate, environment, metric, axis) {
        let x = candidate.effort?.[environment]?.[axis];
        // Requested counts locate unavailable generated designs in a line gap;
        // they never supply an observed/simulated outcome or actual effort.
        if (!candidate.simulated && candidate.origin === 'systematic') {
            const pair = allocation(candidate, environment);
            x = axis === 'additional' ? pair?.number_of_times : axis === 'replicates' ?
                pair?.replicates : pair && pair.number_of_times * pair.replicates;
        }
        const value = candidate.metrics?.[metric];
        const y = candidate.simulated && finite(value?.value) && value.count > 0 ? value.value : null;
        return {candidate, x: finite(x) ? x : null, y,
            custom: [value?.count || 0, value?.total || 0, escape(candidate.display_id ? candidate.display_id + ' · ' + candidate.name : candidate.name),
                candidate.id, escape(candidate.status || (candidate.simulated ? 'Simulated' : 'Not simulated'))]};
    }

    function countAxis(points) {
        // Keep a scope's known counts visible even when its selected outcome
        // is missing. Failed calculations must not crop the requested range.
        const coordinates = points.map(point => point.x).filter(finite);
        if (!coordinates.length) return {};
        const first = Math.min(...coordinates), last = Math.max(...coordinates);
        const span = last - first, padding = Math.max(.5, span * .05);
        const target = Math.max(1, span / 7), magnitude = 10 ** Math.floor(Math.log10(target));
        const step = [1, 2, 5, 10].find(value => value * magnitude >= target) * magnitude;
        return {
            range: [first > 0 ? Math.max(.5, first - padding) : first - padding,
                last + padding],
            tickmode: 'linear', tick0: 0, dtick: step,
        };
    }

    function visibleCandidates(overview, {scope = 'slice', matrix: view, selectedIds = []} = {}) {
        const selected = new Set(selectedIds);
        const slice = new Set(array(view?.candidates).map(candidate => candidate.id));
        return array(overview.candidates).filter(candidate => scope === 'selected' ? selected.has(candidate.id) :
            scope !== 'slice' || !view?.available || candidate.origin !== 'systematic' || slice.has(candidate.id));
    }

    function groupCandidates(overview, candidates, {assessment, environment} = {}) {
        if (assessment?.environments?.length !== 1 || assessment.environments[0] !== environment) return [...candidates];
        const groups = new Map();
        for (const candidate of candidates) {
            const schedule = candidate.schedules?.[environment];
            // Counts alone cannot establish equivalence: actual times and the
            // measurement model must be known, and all reported outcomes agree.
            const known = candidate.simulated && Array.isArray(schedule?.times) &&
                schedule.times.every(finite) && Object.hasOwn(schedule, 'observation_model');
            const specification = candidate.origin === 'systematic' ? ['systematic', candidate.sweep_id] :
                ['named', candidate.specification_index ?? candidate.specification_name ?? candidate.id];
            const key = known ? JSON.stringify([specification, schedule, candidate.effort?.[environment],
                assessment.metric_keys.map(key => [key, candidate.metrics[key] ?? null]),
                assessment.key.startsWith('ivivc.') ? candidate.ivivc_fits : null]) : 'candidate:' + candidate.id;
            if (!groups.has(key)) groups.set(key, []);
            groups.get(key).push(candidate);
        }
        const labels = new Map(array(overview.candidates).map((candidate, index) =>
            [candidate.id, candidate.display_id || 'D' + String(index + 1).padStart(2, '0')]));
        return [...groups.values()].map(members => members.length === 1 ? members[0] : {...members[0],
            comparison_ids: members.map(candidate => candidate.id),
            comparison_labels: members.map(candidate => labels.get(candidate.id))});
    }

    function countPair(candidate, environment) {
        const effort = candidate.effort?.[environment], requested = allocation(candidate, environment);
        return effort ? {number_of_times: effort.additional, replicates: effort.replicates} :
            {number_of_times: requested?.number_of_times ?? null, replicates: requested?.replicates ?? null};
    }

    function sortCandidates(overview, candidates, {sort = 'input', metric} = {}) {
        const indices = new Map(array(overview.candidates).map((candidate, index) => [candidate.id, index]));
        const compare = (a, b, descending = false) => {
            if (!finite(a) || !finite(b)) return finite(a) ? -1 : finite(b) ? 1 : 0;
            return (a - b) * (descending ? -1 : 1);
        };
        const value = candidate => {
            const item = candidate.metrics?.[metric];
            return candidate.simulated && item?.status !== 'beyond_horizon' && item?.count > 0 && finite(item.value) ? item.value : null;
        };
        return [...candidates].sort((first, second) => {
            let result = 0;
            if (sort === 'metric-asc' || sort === 'metric-desc') result = compare(value(first), value(second), sort === 'metric-desc');
            const match = /^(in_vitro|in_vivo)-(times|replicates)$/.exec(sort);
            if (match) {
                const a = countPair(first, match[1]), b = countPair(second, match[1]);
                const primary = match[2] === 'times' ? 'number_of_times' : 'replicates';
                const secondary = primary === 'replicates' ? 'number_of_times' : 'replicates';
                result = compare(a[primary], b[primary]) || compare(a[secondary], b[secondary]);
            }
            const measurements = /^(in_vitro|in_vivo)-measurements-(asc|desc)$/.exec(sort);
            if (measurements) {
                const actual = candidate => {
                    const count = candidate.effort?.[measurements[1]]?.measurements;
                    return Number.isInteger(count) && count >= 0 ? count : null;
                };
                result = compare(actual(first), actual(second), measurements[2] === 'desc');
            }
            return result || indices.get(first.id) - indices.get(second.id);
        });
    }

    function performance(overview, {environment, metric, axis = 'additional', scope = 'slice', matrix: view, selectedIds = [], assessment} = {}) {
        const shown = array(overview.environments).find(item => item.key === environment) ||
            overview.environments?.[0] || {key: '', label: 'Environment'};
        const measure = array(overview.metrics).find(item => item.key === metric) ||
            overview.metrics?.[0] || {key: '', label: 'Outcome', denominator: 'calculations'};
        if (!['additional', 'replicates', 'measurements'].includes(axis)) axis = 'additional';
        const names = {additional: 'new distinct times (N)', replicates: 'replicates per proposed time (n)',
            measurements: 'new measurements'};
        const xLabel = shown.label + ' ' + names[axis];
        const yLabel = measure.axis_label || measure.short_label || measure.label;
        const valueLabel = measure.label +
            (measure.quantity_label ? ' (' + measure.quantity_label + ')' : '');
        const slice = view?.available && (scope === 'slice' || view.singleEnvironment && scope === 'all');
        const requested = visibleCandidates(overview, {scope, matrix: view, selectedIds});
        const candidates = groupCandidates(overview, requested, {assessment, environment: shown.key});
        const points = candidates.map(candidate => point(candidate, shown.key, measure.key, axis));
        const availableCount = points.filter(item => finite(item.x) && finite(item.y)).length;
        const fixedKey = axis === 'replicates' ? 'number_of_times' : 'replicates';
        const fixedValues = new Set(candidates.filter(candidate => candidate.origin === 'systematic')
            .map(candidate => allocation(candidate, shown.key)?.[fixedKey]).filter(count));
        // A held companion has no meaningful horizontal sweep. Also keep very
        // long replicate lists from producing dozens of one-point legend rows.
        const lines = slice && (view.environment === shown.key || view.mode === 'matched') && fixedValues.size <= 12;
        const groups = new Map();
        points.forEach(item => {
            const candidate = item.candidate, systematic = candidate.origin === 'systematic';
            item.custom.push(escape(candidate.comparison_labels ? 'Matching joint designs: ' + candidate.comparison_labels.join(', ') : ''));
            item.custom.push(escape(intervalAvailability(candidate.metrics?.[measure.key]).description));
            const fixed = allocation(candidate, shown.key)?.[fixedKey];
            const connected = systematic && lines && count(fixed);
            const key = systematic ? 'systematic' + (connected ? ':' + fixed : '') :
                'named:' + (candidate.specification_index ?? candidate.specification_name ?? candidate.name);
            const label = systematic ? 'Systematic' + (connected ? ': ' +
                (axis === 'replicates' ? 'N = ' : 'n = ') + fixed : ' sweep') :
                candidate.specification_name || candidate.name;
            if (!groups.has(key)) groups.set(key, {key, label, connected, points: []});
            groups.get(key).points.push(item);
        });
        const data = [];
        for (const group of groups.values()) {
            let rows = group.points.filter(item => finite(item.x));
            const connected = group.connected && new Set(rows.map(item => item.x)).size === rows.length;
            if (connected) rows = [...rows].sort((a, b) => a.x - b.x);
            else rows = rows.filter(item => finite(item.y));
            if (!rows.some(item => finite(item.y))) continue;
            const color = colors[data.length % colors.length];
            data.push({type: 'scatter', mode: connected ? 'lines+markers' : 'markers',
                name: escape(group.label), uid: traceUid(group.key), legendgroup: group.key, connectgaps: false,
                x: rows.map(item => item.x), y: rows.map(item => item.y),
                line: {color, width: 2}, marker: {color, size: 9,
                    symbol: group.key.startsWith('named:') ? 'diamond' : 'circle'},
                customdata: rows.map(item => item.custom),
                meta: {candidate_ids: rows.map(item => item.candidate.id),
                    candidate_groups: rows.map(item => item.candidate.comparison_ids || [item.candidate.id])},
                hovertemplate: '%{customdata[2]}<br>' + escape(xLabel) + ': %{x:.6g}<br>' +
                    escape(valueLabel) + ': %{y:.6g}<br>Available: %{customdata[0]} / %{customdata[1]} ' +
                    escape(measure.denominator) + '<br>%{customdata[4]}<br>%{customdata[5]}' +
                    (rows.some(item => item.custom[6]) ? '<br>%{customdata[6]}' : '') + '<extra>%{fullData.name}</extra>',
            });
        }
        const key = ['combined-performance', shown.key, measure.key, axis, scope,
            view?.environment || '', view?.companion || ''].join('-');
        const specification = {data, render_key: key, layout: {
            title: {text: escape(outcomeLabel(overview, measure)), x: 0, xref: 'container', xanchor: 'left',
                y: 1, yref: 'container', yanchor: 'top', pad: {t: 12, l: 12}},
            xaxis: {title: {text: escape(xLabel), standoff: 12}, ...countAxis(points),
                showgrid: false, zeroline: false, automargin: true},
            yaxis: {title: {text: escape(yLabel), standoff: 12}, rangemode: 'tozero',
                gridcolor: '#e5ebef', zeroline: false, automargin: true},
            font: {family: 'Arial, sans-serif', color: '#20313d'},
            paper_bgcolor: 'white', plot_bgcolor: 'white', height: 480,
            margin: {l: 80, r: 25, t: 80, b: 120},
            legend: {orientation: 'h', x: 0, y: -.25, groupclick: 'togglegroup'},
            hovermode: 'closest', uirevision: key,
        }};
        if (!availableCount) {
            specification.empty_message = 'No available values for this selection. Change the candidate filter or inspect availability in the table.';
            specification.layout.annotations = [{xref: 'paper', yref: 'paper', x: .5, y: .5,
                text: 'No available values for this selection.', showarrow: false}];
        }
        return {specification, xLabel, yLabel, valueLabel, availableCount, requestedCount: candidates.length, candidateCount: requested.length};
    }

    return Object.freeze({assessments, matrix, jointMatrix, matrixShade, performance, outcomeLabel, visibleCandidates, groupCandidates, countPair, sortCandidates, intervalAvailability});
});
