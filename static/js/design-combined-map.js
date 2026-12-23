/* Render intended Combined paths from the live overview's read-only description. */
(function (root, factory) {
    'use strict';
    const api = factory(root && root.DesignCombinedOverview);
    if (typeof module === 'object' && module.exports) module.exports = api;
    if (root) root.DesignCombinedMap = api;
})(typeof window === 'undefined' ? null : window, function (guidance) {
    'use strict';

    const rendered = new WeakMap();
    const states = {planned: 'Planned', needs_input: 'Needs input or review', unavailable: 'Unavailable'};
    const node = (key, title, summary, extra = {}) => ({key, title, summary, state: 'planned', lines: [], entries: [], steps: [], references: [], ...extra});
    const action = (key, links) => ({key, text: '', links, issues: []});
    const uniqueIssues = issues => [...new Map(issues.map(issue => [issue.id, issue])).values()];
    function markAttention(item) {
        item.issues = uniqueIssues(item.entries.flatMap(entry => entry.issues));
        item.attention = uniqueIssues([...item.issues, ...item.references.flatMap(markAttention)]);
        return item.attention;
    }

    function reference(path) {
        if (path.source === 'none') return null;
        const record = path.reference, steps = [];
        const summaries = {file: 'Fit a separate measured source', existing: 'Fit retained observations',
            ivivc: 'IVIVC predictions and fitted reference', scaling: 'Empirical time scaling'};
        const step = title => steps.push({title});
        if (path.source === 'ivivc') {
            step('Reference-building in vitro/in vivo calibration data and target in vitro data');
            step('Apply the reference-building IVIVC');
            step('Fit the in vivo reference model to the prediction trajectories');
        } else if (path.source === 'scaling') {
            step('In vitro source data');
            step('Fit the in vitro source model');
            step('Apply the supplied in vivo/in vitro time-scale ratios and weights');
        } else if (['file', 'existing'].includes(path.source)) {
            step(path.source === 'existing' ? 'Retained observations' : 'Separate measured source data');
            step('Fit the source model');
        }
        if (path.reweight) step('Update the separate reference trajectory weights once using retained observations');
        step('Assumed ' + path.label.toLowerCase() + ' reference trajectories');
        const lines = ['Reference curves describe assumptions; they do not add study measurements.'];
        if (path.referenceApproach === 'approach3') lines.push(
            'One deterministic IVIVC prediction; calibration and interpolation uncertainty are not quantified.');
        return node('reference-' + path.side, path.label + ' expected behavior',
            summaries[path.source] || 'Choose a reference source',
            {lines, steps, entries: record.entries, state: summaries[path.source] ? 'planned' : 'needs_input'});
    }

    function describe(overview) {
        if (!overview) return null;
        const parts = Object.fromEntries(overview.sections.map(part => [part.key, part]));
        const flow = overview.flow;
        const setup = node('setup', flow.sides.length ? 'Selected assessments' : 'Choose assessments', parts.purpose.lines[0],
            {entries: parts.purpose.entries, state: flow.sides.length ? 'planned' : 'needs_input'});
        const assessmentLinks = parts.purpose.entries.find(entry => entry.key === 'assessments').links;
        const future = flow.sides.filter(path => path.proposed);
        const references = new Map(flow.sides.map(path => [path.side, reference(path)]));
        const retained = flow.sides.filter(path => path.retained).map(path => node('retained-' + path.side,
            path.label + ' retained observations', 'Keep recorded responses and precision fixed',
            {entries: [...path.retained.entries, ...(!path.proposed ? path.variability.entries : [])]}));
        const variabilityEntries = new Set(flow.sides.flatMap(path => path.variability.entries.map(entry => entry.key)));
        const allocations = node('allocations', 'Candidate allocations',
            parts.compared_designs.entries.find(entry => entry.key === 'requested')?.text || (future.length ?
                'Entered schedules, generated times, and replicate choices' : 'Retained-only allocations'),
            {entries: parts.compared_designs.entries.filter(entry => !variabilityEntries.has(entry.key)), lines: flow.allocations});
        const simulation = future.length ? node('simulation', 'Simulate proposed measurements',
            'New measurements in ' + future.map(path => path.label.toLowerCase()).join(' and '),
            {entries: future.flatMap(path => path.variability.entries),
                lines: ['Candidate replicate counts apply to proposed measurements only; retained observations will not be resimulated.']}) : null;
        const observations = node('observations', 'Study observations', future.length ?
            (retained.length ? 'Retained observations plus proposed simulated additions' : 'Proposed simulated observations') :
            'Retained observations only; no new measurement simulation',
            {entries: parts.expected_behavior.entries.filter(entry => entry.key === 'preprocessing'),
                lines: ['Selected assessments will share the same observations within each study.']});
        const available = flow.sides.filter(path => references.get(path.side));
        const truth = node('truth', 'Assumed truth for assessment', available.length ?
            'Planned reference: ' + available.map(path => path.label.toLowerCase()).join(' and ') : 'No generating reference',
            {state: available.length ? 'planned' : 'unavailable',
                lines: ['Fitting will use study observations; reference curves supply assumed truth for outcome evaluation.'],
                entries: flow.sides.filter(path => path.source === 'none').flatMap(path => path.reference.entries),
                references: flow.sides.filter(path => !path.proposed && references.get(path.side)).map(path => references.get(path.side))});
        const analyses = flow.sides.filter(path => path.recovery).map(path => ({kind: 'recovery',
            fit: node('recovery-' + path.side, 'Recover the ' + path.label.toLowerCase() + ' curve',
                path.recovery.models.map(row => row.label).join('; ') || 'Choose a recovery model', {entries: path.recovery.entries}),
            outputs: [node('recovery-output-' + path.side, path.label + ' recovery outcomes',
                'Curve summaries' + (flow.endpoints.length ? ' and ' + flow.endpoints.join(', ') : ''),
                {entries: [...parts.calculated_results.entries.filter(entry => entry.key === 'endpoints'),
                    ...parts.compared_designs.entries.filter(entry => entry.key === 'baseline:' + path.side && flow.endpoints.length)
                        .map(entry => action('baseline', entry.links))],
                lines: [references.get(path.side) ? 'Compare recovered curves with each study\'s assumed generating trajectory.' :
                    'Curve errors will be unavailable without a generating reference.',
                    ...(flow.endpoints.length ? ['Timing errors require finite true and recovered endpoint crossings.'] : []),
                    'Outcome availability and fit failures will be reported after calculation.']})]}));
        if (flow.ivivc) {
            const fit = node('assessed-ivivc', 'Fit the assessed IVIVC', flow.ivivc.lines[0],
                {entries: flow.ivivc.entries, lines: ['Calibrate using each study\'s observations, separately from any reference-building IVIVC.']});
            const outputs = [];
            if (flow.relationship) outputs.push(node('relationship-output', 'IVIVC relationship', 'Relationship precision and variation across studies',
                {entries: [...flow.relationship.entries, action('outputs', assessmentLinks)],
                    lines: ['Error and coverage require generating truth.']}));
            if (flow.target) outputs.push(node('target-output', 'Independent target predictions',
                'Fitted IVIVC plus independent target in vitro data',
                {entries: [...flow.target.entries, action('outputs', assessmentLinks)],
                lines: ['Use the same independent assessment target across candidate designs.',
                    'Report prediction precision, error where truth is available, and calculation availability.'],
                steps: [{title: 'Independent assessment target in vitro data'},
                    {title: 'Predict using this study\'s assessed IVIVC'}]}));
            analyses.push({kind: 'ivivc', fit, outputs});
        }
        const results = node('results', 'Results to calculate', parts.calculated_results.lines[0],
            {entries: parts.calculated_results.entries.filter(entry => entry.key !== 'endpoints'),
                lines: ['Outcomes remain separate; no overall ranking is assigned.']});
        const review = overview.issues.length ? node('input-notes', 'Input and workload notes',
            overview.issues.length + (overview.issues.length === 1 ? ' item to review' : ' items to review'),
            {state: 'needs_input', entries: overview.issues.map(issue =>
                ({key: issue.id, text: '', links: [], issues: [issue]}))}) : null;
        const map = {phase: 'draft', active: Boolean(flow.sides.length), proposed: Boolean(future.length), setup,
            references: future.map(path => references.get(path.side)).filter(Boolean), retained, allocations,
            simulation, observations, truth, analyses, results, review, issues: overview.issues};
        // Only nested disclosures inherit attention; downstream stages keep
        // their own issue ownership. Shared issue IDs count once per box.
        [setup, ...map.references, ...retained, allocations, simulation, observations, truth,
            ...analyses.flatMap(branch => [branch.fit, ...branch.outputs]), results, review].filter(Boolean).forEach(markAttention);
        return map;
    }

    function update(root, overview, document) {
        const host = root.querySelector('[data-combined-setup-map]');
        if (!host) return null;
        const map = describe(overview);
        host.hidden = !map;
        if (!map) return null;
        if (!guidance?.renderEntries) { host.hidden = true; return null; }
        const target = host.querySelector('[data-combined-setup-map-body]');
        if (!target) { host.hidden = true; return null; }
        const badge = host.querySelector('[data-combined-setup-map-count]');
        if (badge) { badge.hidden = !map.issues.length; badge.textContent = map.issues.length ? map.issues.length + ' to review' : ''; }
        const state = rendered.get(host) || {open: new Map()};
        const signature = JSON.stringify(map);
        if (state.signature === signature) return map;
        for (const stage of target.querySelectorAll('[data-calculation-map-node]')) state.open.set(stage.dataset.calculationMapNode, stage.open);
        const focused = document.activeElement;
        const focusKey = target.contains(focused) && focused.tagName === 'SUMMARY' ?
            focused.parentElement.dataset.calculationMapNode : null;
        const linkKey = target.contains(focused) && focused.dataset?.setupKey;
        const focusStage = target.contains(focused) && focused.closest('[data-calculation-map-node]')?.dataset.calculationMapNode;
        const summaries = new Map();
        const links = new Map();
        const element = (tag, text, className) => {
            const item = document.createElement(tag);
            if (text) item.textContent = text;
            if (className) item.setAttribute('class', className);
            return item;
        };
        function stage(item) {
            const detail = element('details', '', 'design-calculation-node');
            detail.dataset.calculationMapNode = item.key;
            detail.dataset.calculationMapState = item.state;
            detail.dataset.calculationMapAttention = String(Boolean(item.attention.length));
            detail.dataset.calculationMapIssueCount = String(item.attention.length);
            detail.open = state.open.get(item.key) || false;
            const summary = element('summary');
            summary.append(element('span', item.title, 'design-calculation-node-title'),
                element('span', item.state === 'needs_input' && item.attention.length ? '' : ' ' + states[item.state], 'design-calculation-node-state'));
            if (item.attention.length) {
                const attention = element('span', item.issues.length ? ' Needs input or review (' + item.attention.length + ')' :
                    ' Contains ' + item.attention.length + (item.attention.length === 1 ? ' item to review' : ' items to review'),
                'design-calculation-node-attention');
                attention.dataset.calculationMapAttentionLabel = '';
                summary.append(attention);
            }
            summary.append(element('span', item.summary, 'design-calculation-node-summary'));
            const body = element('div', '', 'design-calculation-node-body');
            body.append(...guidance.renderEntries(item.entries, document, 'map:' + item.key, links));
            for (const line of item.lines) body.append(element('p', line));
            if (item.steps.length) {
                const steps = element('ol', '', 'design-calculation-path');
                for (const step of item.steps) {
                    steps.append(element('li', step.title));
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
        if (map.review) graph.append(stage(map.review));
        graph.append(stage(map.setup));
        if (map.active) {
            graph.append(connector('Planned data and measurement paths'));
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
        if (linkKey) (links.get(linkKey) || summaries.get(focusStage) || host.querySelector('summary')).focus({preventScroll: true});
        else if (focusKey) (summaries.get(focusKey) || host.querySelector('summary')).focus({preventScroll: true});
        state.signature = signature;
        rendered.set(host, state);
        return map;
    }

    return Object.freeze({describe, update});
});
