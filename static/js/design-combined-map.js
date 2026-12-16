/* Render intended Combined paths from the live overview's read-only description. */
(function (root, factory) {
    'use strict';
    const api = factory();
    if (typeof module === 'object' && module.exports) module.exports = api;
    if (root) root.DesignCombinedMap = api;
})(typeof window === 'undefined' ? null : window, function () {
    'use strict';

    const rendered = new WeakMap();
    const states = {planned: 'Planned', needs_input: 'Needs input or review', unavailable: 'Unavailable'};
    const node = (key, title, summary, extra = {}) => ({key, title, summary, state: 'planned', lines: [], models: [], steps: [], references: [], ...extra});
    const models = (record, predicate) => record.models.filter(row => predicate(row.role));
    const inputNotes = record => record.inputs.flatMap(row => !row.filename ? [row.role + ': select a file.'] :
        row.needsMapping ? [row.role + ': load columns and check the mapping.'] : []);

    function reference(path) {
        if (path.source === 'none') return null;
        const record = path.reference, steps = [];
        const summaries = {file: 'Fit a separate measured source', existing: 'Fit retained observations',
            ivivc: 'IVIVC predictions and fitted reference', scaling: 'Empirical time scaling'};
        const step = (title, rows = []) => steps.push({title, models: rows});
        if (path.source === 'ivivc') {
            step('Reference-building in vitro/in vivo calibration data and target in vitro data');
            step('Apply the reference-building IVIVC', models(record, role => role.startsWith('Generating-reference')));
            step('Fit the in vivo reference model to the prediction trajectories',
                models(record, role => role === 'In vivo fitted generating-reference model'));
        } else if (path.source === 'scaling') {
            step('In vitro source data');
            step('Fit the in vitro source model', record.models);
            step('Apply the supplied in vivo/in vitro time-scale ratios and weights');
        } else if (['file', 'existing'].includes(path.source)) {
            step(path.source === 'existing' ? 'Retained observations' : 'Separate measured source data');
            step('Fit the source model', record.models);
        }
        if (path.reweight) step('Update the separate reference trajectory weights once using retained observations');
        step('Assumed ' + path.label.toLowerCase() + ' reference trajectories');
        const lines = [...record.lines, ...inputNotes(record),
            'Reference curves describe assumptions; they do not add study measurements.'];
        if (path.referenceApproach === 'approach3') lines.push(
            'One deterministic IVIVC prediction; calibration and interpolation uncertainty are not quantified.');
        return node('reference-' + path.side, path.label + ' expected behavior',
            summaries[path.source] || 'Choose a reference source',
            {lines, steps, state: summaries[path.source] ? 'planned' : 'needs_input'});
    }

    function describe(overview) {
        if (!overview) return null;
        const parts = Object.fromEntries(overview.sections.map(part => [part.key, part]));
        const flow = overview.flow;
        const future = flow.sides.filter(path => path.proposed);
        const references = new Map(flow.sides.map(path => [path.side, reference(path)]));
        const retained = flow.sides.filter(path => path.retained).map(path => node('retained-' + path.side,
            path.label + ' retained observations', 'Keep recorded responses and precision fixed',
            {lines: [...path.retained.lines, ...inputNotes(path.retained),
                ...(path.mode === 'fixed' ? path.variability.lines : [])]}));
        const variabilityLines = new Set(flow.sides.flatMap(path => path.variability.lines));
        const allocations = node('allocations', 'Candidate allocations', future.length ?
            'Entered schedules, generated times, and replicate choices' : 'Retained-only allocations',
            {lines: [...parts.compared_designs.lines.filter(line => !variabilityLines.has(line)), ...flow.allocations],
                models: parts.compared_designs.models});
        const simulation = future.length ? node('simulation', 'Simulate proposed measurements',
            'New measurements in ' + future.map(path => path.label.toLowerCase()).join(' and '),
            {lines: [...future.flatMap(path => [...path.variability.lines, ...inputNotes(path.variability)]),
                'Candidate replicate counts apply to proposed measurements only; retained observations will not be resimulated.']}) : null;
        const observations = node('observations', 'Study observations', future.length ?
            (retained.length ? 'Retained observations plus proposed simulated additions' : 'Proposed simulated observations') :
            'Retained observations only; no new measurement simulation',
            {lines: [flow.preprocessing, 'Selected assessments will share the same observations within each study.'].filter(Boolean)});
        const available = flow.sides.filter(path => references.get(path.side));
        const truth = node('truth', 'Assumed truth for assessment', available.length ?
            'Planned reference: ' + available.map(path => path.label.toLowerCase()).join(' and ') : 'No generating reference',
            {state: available.length ? 'planned' : 'unavailable',
                lines: ['Fitting will use study observations; reference curves supply assumed truth for outcome evaluation.',
                    ...flow.sides.filter(path => path.source === 'none').map(path => path.label +
                        ': errors and coverage requiring generating truth will be unavailable.')],
                references: flow.sides.filter(path => !path.proposed && references.get(path.side)).map(path => references.get(path.side))});
        const analyses = flow.sides.filter(path => path.recovery).map(path => ({kind: 'recovery',
            fit: node('recovery-' + path.side, 'Recover the ' + path.label.toLowerCase() + ' curve',
                path.recovery.models.map(row => row.label).join('; ') || 'Choose a recovery model', {models: path.recovery.models}),
            outputs: [node('recovery-output-' + path.side, path.label + ' recovery outcomes',
                'Curve summaries' + (flow.endpoints.length ? ' and ' + flow.endpoints.join(', ') : ''),
                {lines: [references.get(path.side) ? 'Compare recovered curves with each study\'s assumed generating trajectory.' :
                    'Curve errors will be unavailable without a generating reference.',
                    ...(flow.endpoints.length ? ['Timing errors require finite true and recovered endpoint crossings.'] : []),
                    'Outcome availability and fit failures will be reported after calculation.']})]}));
        if (flow.ivivc) {
            const fit = node('assessed-ivivc', 'Fit the assessed IVIVC', flow.ivivc.lines[0],
                {models: flow.ivivc.models, lines: [...flow.ivivc.lines.slice(1),
                    'Calibrate using each study\'s observations, separately from any reference-building IVIVC.']});
            const outputs = [];
            if (flow.relationship) outputs.push(node('relationship-output', 'IVIVC relationship', 'Relationship precision and variation across studies',
                {lines: [...flow.relationship.lines, 'Error and coverage require generating truth.']}));
            if (flow.target) outputs.push(node('target-output', 'Independent target predictions',
                'Fitted IVIVC plus independent target in vitro data',
                {lines: [...flow.target.lines, ...inputNotes(flow.target),
                    'Use the same independent assessment target across candidate designs.',
                    'Report prediction precision, error where truth is available, and calculation availability.'],
                steps: [{title: 'Independent assessment target in vitro data', models: []},
                    {title: 'Predict using this study\'s assessed IVIVC', models: []}]}));
            analyses.push({kind: 'ivivc', fit, outputs});
        }
        return {phase: 'draft', active: Boolean(flow.sides.length), proposed: Boolean(future.length),
            references: future.map(path => references.get(path.side)).filter(Boolean), retained, allocations,
            simulation, observations, truth, analyses,
            results: node('results', 'Results to calculate', parts.calculated_results.lines[0],
                {lines: [...parts.calculated_results.lines.slice(1), 'Outcomes remain separate; no overall ranking is assigned.']}),
            notes: overview.notes};
    }

    function update(root, overview, document) {
        const host = root.querySelector('[data-combined-setup-map]');
        if (!host) return null;
        const map = describe(overview);
        host.hidden = !map;
        if (!map) return null;
        const target = host.querySelector('[data-combined-setup-map-body]');
        if (!target) { host.hidden = true; return null; }
        const state = rendered.get(host) || {open: new Map()};
        const signature = JSON.stringify(map);
        if (state.signature === signature) return map;
        for (const stage of target.querySelectorAll('[data-calculation-map-node]')) state.open.set(stage.dataset.calculationMapNode, stage.open);
        const focused = document.activeElement;
        const focusKey = target.contains(focused) && focused.tagName === 'SUMMARY' ?
            focused.parentElement.dataset.calculationMapNode : null;
        const summaries = new Map();
        const element = (tag, text, className) => {
            const item = document.createElement(tag);
            if (text) item.textContent = text;
            if (className) item.setAttribute('class', className);
            return item;
        };
        function modelList(rows) {
            const list = element('ul', '', 'design-overview-models');
            for (const row of rows) list.append(element('li', row.role + ': ' + row.label));
            return list;
        }
        function stage(item) {
            const detail = element('details', '', 'design-calculation-node');
            detail.dataset.calculationMapNode = item.key;
            detail.dataset.calculationMapState = item.state;
            detail.open = state.open.get(item.key) || false;
            const summary = element('summary');
            summary.append(element('span', item.title, 'design-calculation-node-title'),
                element('span', ' ' + states[item.state], 'design-calculation-node-state'),
                element('span', item.summary, 'design-calculation-node-summary'));
            const body = element('div', '', 'design-calculation-node-body');
            for (const line of item.lines) body.append(element('p', line));
            if (item.models.length) body.append(modelList(item.models));
            if (item.steps.length) {
                const steps = element('ol', '', 'design-calculation-path');
                for (const step of item.steps) {
                    const row = element('li', step.title);
                    if (step.models.length) row.append(modelList(step.models));
                    steps.append(row);
                }
                body.append(steps);
            }
            for (const reference of item.references) body.append(stage(reference));
            detail.append(summary, body);
            summaries.set(item.key, summary);
            return detail;
        }
        function connector(label) {
            const item = element('div', '', 'design-calculation-connector');
            const arrow = element('span'); arrow.setAttribute('aria-hidden', 'true');
            item.append(arrow, element('p', label, 'design-help'));
            return item;
        }
        function lane(title) {
            const item = element('section', '', 'design-calculation-lane');
            if (title) item.append(element('h4', title));
            return item;
        }
        const graph = element('div', '', 'design-calculation-map');
        graph.dataset.calculationMapPhase = map.phase;
        if (map.notes.length) graph.append(stage(node('input-notes', 'Input and workload notes',
            map.notes.length + (map.notes.length === 1 ? ' note to review' : ' notes to review'),
            {state: 'needs_input', lines: map.notes})));
        if (!map.active) graph.append(stage(node('setup', 'Choose assessments',
            'Select curve recovery or an IVIVC assessment to show its paths.', {state: 'needs_input'})));
        else {
            const inputs = element('div', '', 'design-calculation-map-inputs');
            if (map.proposed) {
                const proposed = lane('Proposed measurements');
                for (const reference of map.references) proposed.append(stage(reference));
                proposed.append(connector('Reference and sampling assumptions'), stage(map.allocations),
                    connector('Proposed times, replicates, and future variability'), stage(map.simulation),
                    connector('Proposed study observations'));
                inputs.append(proposed);
            }
            if (map.retained.length) {
                const retained = lane('Retained measurements');
                for (const record of map.retained) retained.append(stage(record));
                retained.append(connector('Unchanged study observations'));
                inputs.append(retained);
            }
            graph.append(inputs);
            if (!map.proposed) graph.append(stage(map.allocations));
            const observations = element('div', '', 'design-calculation-map-inputs');
            observations.append(stage(map.observations), stage(map.truth));
            graph.append(observations, connector('Fit study observations; compare with assumed truth where available'));
            const analyses = element('div', '', 'design-calculation-map-analyses');
            for (const branch of map.analyses) {
                const analysis = lane(); analysis.dataset.calculationMapAnalysis = branch.kind;
                analysis.append(stage(branch.fit));
                if (branch.outputs.length) {
                    analysis.append(connector('Selected outputs'));
                    const outputs = element('div', '', 'design-calculation-map-analyses');
                    for (const output of branch.outputs) outputs.append(stage(output));
                    analysis.append(outputs);
                }
                analyses.append(analysis);
            }
            graph.append(analyses, connector('Separate outcomes and their availability counts'), stage(map.results));
        }
        target.replaceChildren(graph);
        if (focusKey) (summaries.get(focusKey) || host.querySelector('summary')).focus({preventScroll: true});
        state.signature = signature;
        rendered.set(host, state);
        return map;
    }

    return Object.freeze({describe, update});
});
