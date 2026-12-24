/* Read active Combined inputs for a prospective explanation; never calculate or edit them. */
(function (root, factory) {
    'use strict';
    const api = factory();
    if (typeof module === 'object' && module.exports) module.exports = api;
    if (root) root.DesignCombinedOverview = api;
})(typeof window === 'undefined' ? null : window, function () {
    'use strict';

    const sides = ['in_vitro', 'in_vivo'];
    const labels = {in_vitro: 'In vitro', in_vivo: 'In vivo'};
    const modes = {prospective: 'New study', additions: 'Add to retained observations', fixed: 'Retained observations only'};
    const sweepLabels = {matched: 'Matched counts', independent: 'Independent counts',
        in_vitro: 'Vary in vitro counts only', in_vivo: 'Vary in vivo counts only'};
    const keys = ['purpose', 'expected_behavior', 'retained_measurements', 'compared_designs', 'study_analysis', 'calculated_results'];
    const rendered = new WeakMap();
    const join = values => values.length < 2 ? values.join('') : values.slice(0, -1).join(', ') + ' and ' + values.at(-1);
    const choices = values => [...new Set(values.map(String))].join(', ');
    const record = () => ({lines: [], models: [], inputs: [], entries: []});
    const append = (target, source) => {
        for (const key of ['lines', 'models', 'inputs', 'entries']) target[key].push(...source[key]);
    };

    function createLink(destination, key, document, links) {
        const item = document.createElement('a');
        item.textContent = destination.label;
        item.setAttribute('href', '#' + destination.target);
        item.setAttribute('aria-label', destination.label + (destination.context ? ' — ' + destination.context : ''));
        item.dataset.combinedSetupLink = '';
        item.dataset.setupTarget = destination.target;
        item.dataset.setupFallback = destination.fallback;
        item.dataset.setupSection = destination.section;
        item.dataset.setupKey = key;
        links.set(key, item);
        return item;
    }

    // Both live views display the same entries and editing destinations.
    function renderEntries(entries, document, prefix, links = new Map()) {
        const issueLabels = {file: 'Missing file', missing: 'Missing input', mapping: 'Check mapping', invalid: 'Check value'};
        const nodes = [];
        let list = null;
        for (const entry of entries) {
            if (entry.kind === 'model' && !list) {
                list = document.createElement('ul'); list.setAttribute('class', 'design-overview-models'); nodes.push(list);
            } else if (entry.kind !== 'model') list = null;
            const node = document.createElement(entry.kind === 'model' ? 'li' : 'p');
            const key = prefix + ':' + entry.key;
            node.dataset.combinedSetupEntry = key;
            const text = document.createElement('span'); text.textContent = entry.text; node.append(text);
            const actions = document.createElement('span'); actions.setAttribute('class', 'design-setup-links');
            entry.links.forEach((destination, index) => actions.append(createLink(destination, key + ':' + index, document, links)));
            node.append(actions);
            for (const issue of entry.issues) {
                const detail = document.createElement('span'); detail.setAttribute('class', 'design-setup-entry-issue');
                const attention = document.createElement('span');
                attention.setAttribute('class', 'design-setup-attention'); attention.dataset.setupIssue = issue.id;
                attention.textContent = issueLabels[issue.kind] + ': ' + issue.message;
                detail.append(attention, createLink(issue, key + ':issue:' + issue.id, document, links));
                node.append(detail);
            }
            if (list) list.append(node); else nodes.push(node);
        }
        return nodes;
    }

    function describe(root, counts, document) {
        const selectedFields = new Map();
        function field(id) {
            if (selectedFields.has(id)) return selectedFields.get(id);
            const node = document.getElementById(id);
            selectedFields.set(id, null);
            if (!node || node.disabled || !root.contains(node)) return null;
            for (let parent = node; parent && parent !== root; parent = parent.parentElement) {
                if (parent.hidden && parent.id !== 'design-inputs') return null;
            }
            selectedFields.set(id, node);
            return node;
        }
        const value = id => String(field(id)?.value ?? '').trim();
        const checked = id => Boolean(field(id)?.checked);
        const label = id => {
            const node = field(id);
            return Array.from(node?.querySelectorAll('option') || [])
                .find(option => option.value === node.value)?.textContent.trim() || value(id);
        };
        // The enabled task selector is form metadata inside a hidden toolbar.
        // Its visibility does not determine whether Combined inputs are active.
        const task = document.getElementById('task');
        if (!task || task.disabled || !root.contains(task) || task.value !== 'combined') return null;

        const parts = Object.fromEntries(keys.map(key => [key, {key, ...record()}]));
        const problems = new Map();
        const homes = ['combined-assessment-heading', 'combined-data-heading', 'combined-measurements-heading',
            'combined-candidates-heading', 'design-calculation-heading'];
        function home(id) {
            for (let parent = document.getElementById(id); parent && parent !== root; parent = parent.parentElement) {
                const heading = parent.getAttribute('aria-labelledby');
                if (homes.includes(heading)) return heading;
            }
            if (id.startsWith('combined_reference_')) return homes[1];
            if (/^(n_simulations|reference_draws|random_seed|combined_interval_draws|combined_random_initialization|combined_random_starts)$/.test(id)) return homes[4];
            if (/candidate|sweep|first_time|last_time|time_step|fixed_times|excluded_times|future_policy|include_zero|timing/.test(id)) return homes[3];
            if (/observation|minimum_sd|sd-profile/.test(id)) return homes[2];
            if (/recover|combined-assessments|^combined_(approach|method|model|ivivc_|relationship|assess_target|evaluation_times|response_levels|interpolation)/.test(id)) return homes[0];
            return homes[1];
        }
        const link = (target, label, context = '', fallback = home(target)) =>
            ({target, label, context, fallback, section: home(target)});
        function problem(kind, target, message, code = kind, fallback = home(target)) {
            for (const prior of problems.values()) if (prior.target === target) {
                if (kind === 'invalid' && prior.kind === 'missing') return;
                if (kind === 'missing' && prior.kind === 'invalid') problems.delete(prior.id);
            }
            const id = target + ':' + code;
            if (!problems.has(id)) problems.set(id, {id, kind, message, ...link(target, 'Review setting', message, fallback)});
        }
        function line(section, key, text, links = [], related = [], prepend = false) {
            const entry = {key, text, links, related: [...links.map(item => item.target), ...related], issues: []};
            section.lines[prepend ? 'unshift' : 'push'](text);
            section.entries[prepend ? 'unshift' : 'push'](entry);
            return entry;
        }
        const need = (id, description) => {
            const text = value(id);
            if (!text) problem('missing', id, 'Enter ' + description + '.');
            return text || 'not supplied';
        };
        function model(section, role, id) {
            const selected = value(id);
            if (!selected) problem('missing', id, 'Select the ' + role.toLowerCase() + '.');
            else section.models.push({role, model_name: selected, label: label(id)});
            section.entries.push({key: 'model:' + id, text: role + ': ' + (selected ? label(id) : 'not selected'),
                kind: 'model', links: [link(id, selected ? 'Change model' : 'Choose model', role)], related: [id], issues: []});
        }
        function dataset(section, id, role) {
            const input = field(id), file = input?.files?.[0];
            const description = {role, filename: file?.name || null, needsMapping: false};
            section.inputs.push(description);
            const entry = line(section, 'file:' + id, role + ': ' + (file ? file.name + ' (selected).' : 'not selected.'),
                [link(id, file ? 'Change file' : 'Choose file', role)]);
            if (!file) { problem('file', id, 'Select ' + role.toLowerCase() + '.'); return; }
            const container = input.closest('[data-design-dataset]');
            const selects = Array.from(container?.querySelectorAll('select') || []).filter(node => field(node.id));
            const columns = selects.filter(node => /__(time_column|response_column|ratio_column|sd_column)$/.test(node.id));
            const missing = columns.filter(node => !node.value);
            let mapping = missing[0] || selects[0];
            if (container && !container.querySelector('[data-column-fields]')) {
                description.needsMapping = true;
                const target = mapping?.id || id;
                problem('mapping', target, 'Load columns and check the mapping for ' + role.toLowerCase() + '.', 'columns', id);
                entry.related.push(target);
            } else if (missing.length) {
                description.needsMapping = true;
                for (const column of missing) {
                    const caption = {time_column: 'time column', response_column: 'response column',
                        ratio_column: 'ratio column', sd_column: 'SD column'}[column.id.split('__').at(-1)];
                    problem('mapping', column.id, 'Complete the column mapping for ' + role.toLowerCase() +
                        ': select the ' + caption + '.', 'column', id);
                    entry.related.push(column.id);
                }
            }
            entry.links.push(link(mapping?.id || id, 'Review mapping', role, id));
        }
        function ivivc(section, reference) {
            const prefix = reference ? 'combined_reference_' : 'combined_';
            const infix = reference ? 'ivivc_' : '';
            const role = reference ? 'Generating-reference IVIVC' : 'Assessed IVIVC';
            const approach = value(prefix + infix + 'approach');
            line(section, 'ivivc:' + prefix, role + ': ' + (label(prefix + infix + 'approach') || 'choose approach') +
                '; prediction method: ' + (approach ? label(prefix + infix + 'method') || 'choose method' : 'choose an approach first') + '.',
                [link(prefix + infix + 'approach', 'Change approach', role),
                    ...(approach ? [link(prefix + infix + 'method', 'Change method', role)] : [])]);
            if (!approach) problem('missing', prefix + infix + 'approach', 'Select the ' + role.toLowerCase() + ' approach.');
            if (approach && !value(prefix + infix + 'method')) problem('missing', prefix + infix + 'method', 'Select the ' + role.toLowerCase() + ' prediction method.');
            if (approach === 'approach2') {
                for (const side of sides) model(section, role + ' — ' + labels[side].toLowerCase() + ' model',
                    prefix + 'ivivc_' + side + '_model');
            } else if (approach === 'approach1') model(section, role + ' — time-mapping model', prefix + infix + 'model');
            if (approach === 'approach1') {
                const id = prefix + infix + 'interpolation';
                line(section, 'interpolation', 'Calibration interpolation: ' + (value(id) ? label(id) : 'not selected') + '.',
                    [link(id, 'Change interpolation', role)]);
                if (!value(id)) problem('missing', id, 'Select the ' + role.toLowerCase() + ' interpolation scheme.');
            }
        }

        const assessIVIVC = checked('combined_ivivc');
        const active = sides.filter(side => assessIVIVC || checked('combined_recover_' + side));
        const flow = {sides: [], allocations: [], ivivc: null, relationship: null, target: null, endpoints: [], preprocessing: ''};
        const named = Array.from(root.querySelectorAll('[data-combined-candidate]')).filter(row =>
            row.dataset.combinedActive === 'true' && field('combined_candidate_' + row.dataset.combinedCandidate + '_name'));
        const sweep = checked('combined_sweep_enabled') && active.some(side => value('combined_' + side + '_mode') !== 'fixed');
        const generated = side => value('combined_' + side + '_mode') !== 'fixed' && (sweep || named.some(row =>
            value('combined_candidate_' + row.dataset.combinedCandidate + '_' + side + '_kind') === 'generated'));
        const manual = side => named.filter(row =>
            value('combined_candidate_' + row.dataset.combinedCandidate + '_' + side + '_kind') === 'manual');
        const proposed = side => generated(side) || manual(side).some(row =>
            value('combined_candidate_' + row.dataset.combinedCandidate + '_' + side + '_times'));
        const outcomes = active.filter(side => checked('combined_recover_' + side)).map(side => labels[side].toLowerCase() + ' curve recovery');
        if (assessIVIVC && checked('combined_relationship')) outcomes.push('the IVIVC relationship');
        if (assessIVIVC && checked('combined_assess_target')) outcomes.push('independent target predictions');
        line(parts.purpose, 'assessments', outcomes.length ? 'Plan to assess ' + join(outcomes) + '.' :
            'Choose curve recovery or an IVIVC output to assess.', [link('combined-assessments', 'Edit assessments')], ['combined_relationship']);
        if (!active.length) problem('missing', 'combined-assessments', 'Select curve recovery or an IVIVC assessment.');
        if (assessIVIVC && !checked('combined_relationship') && !checked('combined_assess_target'))
            problem('missing', 'combined_relationship', 'Select an IVIVC output to assess.');

        for (const side of active) {
            const title = labels[side], prefix = 'combined_' + side + '_';
            const mode = value(prefix + 'mode'), source = value(prefix + 'source');
            const retained = ['additions', 'fixed'].includes(mode), reference = record();
            const path = {side, label: title, mode, source, reference, retained: retained ? record() : null,
                proposed: mode === 'prospective' || (mode !== 'fixed' && proposed(side)),
                reweight: value(prefix + 'reference_update') === 'reweight_prior',
                referenceApproach: source === 'ivivc' ? value('combined_reference_ivivc_approach') : '',
                recovery: checked('combined_recover_' + side) ? record() : null, variability: record()};
            flow.sides.push(path);
            if (source === 'file') {
                line(reference, 'source:' + side, title + ': fit a separate measured source to construct the assumed reference.',
                    [link(prefix + 'source', 'Change source', title)]);
                dataset(reference, 'combined-' + side.replaceAll('_', '-') + '-source-file', title + ' measured source data');
                model(reference, title + ' source model', prefix + 'model');
            } else if (source === 'existing') {
                line(reference, 'source:' + side, title + ': fit the retained observations to construct the assumed reference, without a separate weight update.',
                    [link(prefix + 'source', 'Change source', title)]);
                model(reference, title + ' source model', prefix + 'model');
            } else if (source === 'none') {
                line(reference, 'source:' + side, title + ': no generating reference; errors and coverage requiring assumed truth will be unavailable.',
                    [link(prefix + 'source', 'Change source', title)]);
            } else if (source === 'ivivc') {
                line(reference, 'source:' + side, 'In vivo: predict trajectories from the reference-building IVIVC and target in vitro data, then fit the in vivo reference model.',
                    [link(prefix + 'source', 'Change source', title)]);
                dataset(reference, 'combined-reference-calibration-file', 'Reference-building IVIVC calibration data');
                dataset(reference, 'combined-reference-target-file', 'Reference-building target in vitro data');
                ivivc(reference, true);
                model(reference, 'In vivo fitted generating-reference model', prefix + 'model');
            } else if (source === 'scaling') {
                line(reference, 'source:' + side, 'In vivo: scale fitted in vitro behavior using supplied in vivo/in vitro time-scale ratios.',
                    [link(prefix + 'source', 'Change source', title)]);
                dataset(reference, 'combined-scaling-source-file', 'Time-scaling in vitro source data');
                dataset(reference, 'combined-time-scale-file', 'Empirical time-scale ratios');
                model(reference, 'In vitro time-scaling source model', 'combined_reference_scaling_model');
            } else {
                line(reference, 'source:' + side, title + ': reference source not selected.', [link(prefix + 'source', 'Choose source', title)]);
                problem('missing', prefix + 'source', 'Choose the ' + title.toLowerCase() + ' reference source.');
            }
            if (field(prefix + 'reference_update')) {
                line(reference, 'update:' + side, title + (value(prefix + 'reference_update') === 'reweight_prior' ?
                    ': retained observations will update the separate prior trajectory weights once.' : ': keep the separate prior trajectory weights unchanged.'),
                    [link(prefix + 'reference_update', 'Change update', title)]);
            }
            const permission = source === 'scaling' ? 'combined_reference_scaling_allow_extrapolation' : prefix + 'allow_extrapolation';
            if (field(permission)) line(reference, 'extrapolation:' + side, title + ': fitted ' + (source === 'ivivc' ? 'reference' : 'source') +
                ' extrapolation ' + (checked(permission) ? 'allowed; actual use will be checked.' : 'not allowed.'),
                [link(permission, 'Change extrapolation', title)]);
            append(parts.expected_behavior, reference);
            if (retained) {
                dataset(path.retained, 'combined-existing-' + side.replaceAll('_', '-') + '-file', title + ' retained observations');
                line(path.retained, 'precision:' + side, title + ': retain the responses and precision on the analyzed scale; new replicates will not change historical precision.',
                    field(prefix + 'historical_error') ? [link(prefix + 'historical_error', 'Change precision assumption', title)] : []);
                if (value(prefix + 'historical_error') === 'future_model') line(path.retained, 'fallback:' + side,
                    title + ': use the selected variability model only where historical precision is missing; supplied SD/SEM takes precedence.',
                    [link(prefix + 'historical_error', 'Change precision assumption', title)]);
                append(parts.retained_measurements, path.retained);
            } else line(parts.retained_measurements, 'retained:' + side, title + ': no retained observations in this new study.',
                [link(prefix + 'mode', 'Change study mode', title)]);

            const allocations = counts?.sweep?.valid ? counts.sweep.variants.map(row => row.allocation[side]).filter(Boolean) : [];
            const sizes = allocations.map(row => row.number_of_times), replicates = allocations.map(row => row.replicates);
            let entered = false;
            for (const row of named) {
                const index = row.dataset.combinedCandidate, current = 'combined_candidate_' + index + '_' + side + '_';
                const kind = value(current + 'kind'), times = kind === 'manual' ? value(current + 'times') : '';
                if (kind === 'generated' || times) flow.allocations.push(title + ' — ' +
                    (value('combined_candidate_' + index + '_name') || 'Unnamed design') + ': ' +
                    (kind === 'generated' ? 'request N = ' + (value(current + 'number_of_times') || 'not supplied') + ' generated times' :
                        'entered times = ' + times) + '; proposed replicates per time = ' + (value(current + 'replicates') || 'not supplied') + '.');
                if (kind === 'generated') sizes.push(need(current + 'number_of_times', title.toLowerCase() + ' generated time count'));
                if (kind === 'manual') {
                    entered = entered || Boolean(times);
                    if (!times && mode === 'prospective') problem('missing', current + 'times', 'Enter ' + title.toLowerCase() + ' sampling times or select generation.');
                }
                if (kind === 'generated' || times) for (const variant of counts?.named?.get(index) || []) {
                    if (variant[side] !== undefined) replicates.push(variant[side]);
                }
            }
            const allocation = [modes[mode] || 'choose study mode'];
            if (mode !== 'fixed') {
                if (sizes.length) allocation.push('requested generated N = ' + choices(sizes));
                if (entered) allocation.push('entered schedules');
                if (replicates.length) allocation.push('n = ' + choices(replicates) + ' independent replicates per proposed time');
                if (!proposed(side) && mode === 'additions') allocation.push('no proposed measurements');
            }
            const allocationFields = named.flatMap(row => ['times', 'number_of_times', 'replicates', 'name'].map(suffix =>
                'combined_candidate_' + row.dataset.combinedCandidate + (suffix === 'name' ? '_name' : '_' + side + '_' + suffix)));
            line(parts.compared_designs, 'allocation:' + side, title + ': ' + allocation.join('; ') + '.',
                [link(prefix + 'mode', 'Change study mode', title), link('combined-candidates-heading', 'Edit candidates', title)], allocationFields);
            if (generated(side)) model(parts.compared_designs, title + ' schedule-generation model', prefix + 'recovery_model');
            if (field(prefix + 'last_time')) {
                const first = value(prefix + 'first_time_mode') === 'latest_completed' ? 'latest retained time' : need(prefix + 'first_time', title.toLowerCase() + ' first opportunity');
                line(parts.compared_designs, 'opportunities:' + side, title + ' opportunity range: ' + first + ' to ' +
                    need(prefix + 'last_time', title.toLowerCase() + ' last opportunity') + '; step ' +
                    need(prefix + 'time_step', title.toLowerCase() + ' opportunity step') + '.',
                    [link(value(prefix + 'first_time_mode') === 'latest_completed' ? prefix + 'first_time_mode' : prefix + 'first_time', 'Change start', title),
                        link(prefix + 'last_time', 'Change end', title), link(prefix + 'time_step', 'Change step', title)]);
                const timing = Array.from(root.querySelectorAll('[data-timing-editor]')).find(editor =>
                    editor.dataset.timingTask === 'combined' && editor.dataset.timingSide === side);
                const requirements = Array.from(timing?.querySelectorAll('[data-timing-row]') || []).filter(row => row.dataset.timingActive === 'true').length;
                if (timing) line(parts.compared_designs, 'timing:' + side, title + ': ' + requirements + ' timing requirement(s) entered; checks await preview or calculation.',
                    [link(timing.id, 'Edit timing requirements', title)]);
            }
            if (field(prefix + 'future_policy')) line(parts.compared_designs, 'policy:' + side, title + ' additions: ' +
                (value(prefix + 'future_policy') === 'gap_fill' ? 'earlier unmeasured times allowed.' : 'future times only.'),
                [link(prefix + 'future_policy', 'Change addition policy', title)]);
            for (const [name, caption] of [['fixed_times', 'required proposed times'], ['excluded_times', 'unavailable proposed times']]) {
                if (field(prefix + name)) line(parts.compared_designs, name + ':' + side, title + ' ' + caption + ': ' + (value(prefix + name) || 'none') + '.',
                    [link(prefix + name, 'Edit ' + caption, title)]);
            }
            const endpointsSelected = checked('combined_recovery_t50') || checked('combined_recovery_t90') || value('combined_recovery_tx_custom');
            if (field(prefix + 'baseline_time') && (field(prefix + 'last_time') ||
                    (checked('combined_recover_' + side) && endpointsSelected))) line(parts.compared_designs, 'baseline:' + side, title + ' milestone baseline: ' +
                need(prefix + 'baseline_time', title.toLowerCase() + ' milestone baseline') + '; this does not add a measurement.',
                [link(prefix + 'baseline_time', 'Change baseline', title)]);
            if (field(prefix + 'include_zero')) line(parts.compared_designs, 'zero:' + side, title + ': ' +
                (value(prefix + 'include_zero') === 'on' ? 'prefer time zero when feasible, within N.' : 'let generation choose whether to include zero.'),
                [link(prefix + 'include_zero', 'Change time-zero policy', title)]);
            const noise = value(prefix + 'observation_kind');
            if (noise) {
                const role = mode === 'fixed' ? 'historical-precision fallback' : 'future individual variability';
                let description = title + ' ' + role + ': ';
                if (noise === 'time_profile_sd') {
                    description += 'time-dependent individual SD.';
                    dataset(path.variability, 'combined-' + side.replaceAll('_', '-') + '-sd-profile-file', title + ' individual-SD profile');
                } else {
                    description += (noise === 'constant_cv' ? 'CV (fraction) = ' : 'SD = ') +
                        need(prefix + 'observation_value', title.toLowerCase() + ' variability');
                    if (noise === 'constant_cv') description += '; minimum SD = ' + need(prefix + 'minimum_sd', title.toLowerCase() + ' minimum SD');
                    description += '.';
                }
                line(path.variability, 'variability:' + side, description,
                    [link(prefix + 'observation_kind', 'Change variability', title),
                        ...['observation_value', 'minimum_sd'].filter(name => field(prefix + name)).map(name =>
                            link(prefix + name, name === 'minimum_sd' ? 'Change SD floor' : 'Change value', title))]);
                append(parts.compared_designs, path.variability);
            }
            if (path.recovery) {
                model(path.recovery, title + ' recovery model', prefix + 'recovery_model');
                append(parts.study_analysis, path.recovery);
            }
        }
        if (active.length && active.every(side => value('combined_' + side + '_mode') === 'fixed' ||
                (value('combined_' + side + '_mode') === 'additions' && !proposed(side)))) {
            line(parts.purpose, 'fixed', 'No new measurements are proposed; assessments will reuse the retained observations unchanged.');
        } else if (active.length) line(parts.study_analysis, 'observations', 'Only proposed measurements will be simulated; selected assessments will share the same study observations.');
        if (active.some(generated)) line(parts.compared_designs, 'generation',
            'Generated N counts new distinct times, including a proposed zero when present; retained times are separate. Generation uses a local curve-recovery criterion.');
        if (active.length && value('combined_normalization')) {
            flow.preprocessing = 'Selected response preprocessing: ' + label('combined_normalization') +
                (checked('combined_one_minus') ? '; then one minus response.' : '.');
            line(parts.expected_behavior, 'preprocessing', flow.preprocessing,
                [link('combined_normalization', 'Change normalization'), link('combined_one_minus', 'Change response reversal')]);
        }
        if (active.includes('in_vivo') && ['ivivc', 'scaling'].includes(value('combined_in_vivo_source'))) {
            const range = 'Requested in vivo reference range: ' + need('combined_reference_first_time', 'reference start time') +
                ' to ' + need('combined_reference_last_time', 'reference end time') + '.';
            const reference = flow.sides.find(path => path.side === 'in_vivo').reference;
            const entry = line(reference, 'reference-range', range,
                [link('combined_reference_first_time', 'Change reference start'), link('combined_reference_last_time', 'Change reference end')]);
            parts.expected_behavior.lines.push(range);
            parts.expected_behavior.entries.push(entry);
        }
        if (assessIVIVC) {
            flow.ivivc = record();
            ivivc(flow.ivivc, false);
            const random = checked('combined_random_initialization');
            const initializationLinks = [link('combined_random_initialization', 'Change initialization')];
            let initialization = 'Model-derived starts only';
            if (random) {
                const count = need('combined_random_starts', 'the additional random-start count');
                const valid = /^[+-]?\d+$/.test(count) && Number.isSafeInteger(Number(count)) &&
                    Number(count) >= 1 && Number(count) <= 200;
                if (count !== 'not supplied' && !valid) problem('invalid', 'combined_random_starts',
                    'Use 1 to 200 whole additional random starts.', 'random-starts');
                initialization = valid ? 'Model-derived starts plus ' + Number(count) +
                    ' additional random starts per fitted model' : 'Review the additional random-start count';
                initializationLinks.push(link('combined_random_starts', 'Change random-start count'));
            }
            line(flow.ivivc, 'initialization', 'IVIVC initialization: ' + initialization + '.', initializationLinks);
            append(parts.study_analysis, flow.ivivc);
            if (checked('combined_relationship')) {
                flow.relationship = record();
                for (const [name, caption] of [['evaluation_times', 'Relationship evaluation times'], ['response_levels', 'Relationship response levels']]) {
                    if (field('combined_' + name)) line(flow.relationship, name,
                        caption + ': ' + need('combined_' + name, caption.toLowerCase()) + '.',
                        [link('combined_' + name, 'Edit ' + caption.toLowerCase())]);
                }
                append(parts.study_analysis, flow.relationship);
            }
            if (checked('combined_assess_target')) {
                flow.target = record();
                dataset(flow.target, 'combined-target-file', 'Independent assessment target in vitro data');
                append(parts.study_analysis, flow.target);
            }
        }
        if (active.length) {
            const workload = counts?.workload;
            const simulations = need('n_simulations', 'simulated studies per design');
            const invalidStudies = workload?.issues.some(issue => issue.field === 'n_simulations');
            const limit = workload?.limits?.candidate_simulations;
            const total = workload?.candidateSimulations;
            const work = Number.isFinite(total) ? ' ' + total.toLocaleString() + ' candidate-study simulations requested' +
                (Number.isFinite(limit) ? ' (limit ' + limit.toLocaleString() + ')' : '') + '.' : '';
            line(parts.calculated_results, 'workload', counts?.known ? counts.count + ' candidate designs requested; ' +
                (invalidStudies || simulations === 'not supplied' ? 'review the simulated-study count.' :
                    simulations + ' simulated studies per assessed design.') + work : 'Candidate count is unresolved.',
                [link('n_simulations', 'Change study count'), link('combined-candidates-heading', 'Edit count choices')]);
            if (counts?.known) line(parts.compared_designs, 'requested', counts.count + ' candidates requested: ' + counts.sweep.count + ' systematic; ' +
                (counts.count - counts.sweep.count) + ' from named designs' +
                (Number.isFinite(workload?.limits?.candidates) ? '; maximum ' + workload.limits.candidates : '') + '.',
                [link('combined-candidates-heading', 'Edit candidates'), link('combined-named-designs', 'Edit named designs')], ['combined-candidates'], true);
            if (sweep) line(parts.compared_designs, 'sweep', 'Systematic sweep: ' + (sweepLabels[value('combined_sweep_mode')] || 'choose count mode') + '.',
                [link('combined_sweep_mode', 'Change sweep mode'), link('combined_sweep_enabled', 'Change sweep inclusion')],
                ['combined_sweep_number_of_times', 'combined_sweep_replicates', ...active.flatMap(side =>
                    ['combined_sweep_' + side + '_number_of_times', 'combined_sweep_' + side + '_replicates'])]);
            for (const issue of [...(counts?.issues || []), ...(workload?.issues || [])]) {
                const target = issue.field_id || issue.field || 'combined-candidates-heading';
                const named = /^combined_candidate_\d+_name$/.test(target);
                problem('invalid', target, (named ? (value(target) || 'Unnamed design') + ': ' : '') + issue.message, issue.code || 'counts');
            }
            if (active.some(side => checked('combined_recover_' + side))) {
                const endpoints = [];
                if (checked('combined_recovery_t50')) endpoints.push('T50');
                if (checked('combined_recovery_t90')) endpoints.push('T90');
                if (value('combined_recovery_tx_custom')) endpoints.push('custom Tx: ' + value('combined_recovery_tx_custom'));
                flow.endpoints = endpoints;
                line(parts.calculated_results, 'endpoints', 'Recovery endpoints: ' + (endpoints.join(', ') || 'none selected') + '.',
                    [link('combined-recovery-endpoints-heading', 'Edit endpoints')]);
            }
            const options = [['reference_draws', 'Parameter draws', 'Change parameter draws'],
                ['combined_interval_draws', 'IVIVC draws', 'Change IVIVC draws'], ['random_seed', 'Random seed', 'Change random seed']]
                .filter(([id]) => field(id));
            line(parts.calculated_results, 'calculation-options', options.map(([id, caption]) => caption + ': ' +
                need(id, caption.toLowerCase())).join('; ') + '.', options.map(([id, , text]) => link(id, text)),
                ['combined_interval_draws']);
        }
        line(parts.calculated_results, 'availability', active.some(generated) ?
            'Generated times, fitting success, and outcome availability will be checked during preview or calculation.' :
            'Data interpretation, fitting success, and outcome availability will be checked during calculation.');
        // Resolve issue ownership through setting identities, never displayed wording.
        const mapped = new Set(Object.values(parts).flatMap(part => part.entries.flatMap(entry => entry.related)));
        const sections = ['purpose', 'expected_behavior', 'compared_designs', 'compared_designs', 'calculated_results'];
        for (const issue of problems.values()) if (!mapped.has(issue.target)) {
            line(parts[sections[homes.indexOf(issue.section)] || 'purpose'], 'review:' + issue.id, issue.message,
                [link(issue.target, 'Review setting', issue.message, issue.fallback)]);
        }
        for (const part of Object.values(parts)) for (const entry of part.entries) {
            entry.issues = [...problems.values()].filter(issue => entry.related.includes(issue.target));
        }
        const issues = [...problems.values()];
        return {sections: keys.map(key => parts[key]), notes: issues.map(issue => issue.message), issues, flow};
    }

    function update(root, counts, document) {
        const host = root.querySelector('[data-combined-setup-overview]');
        if (!host) return null;
        const overview = describe(root, counts, document);
        host.hidden = !overview;
        if (!overview) return null;
        const signature = JSON.stringify(overview);
        if (rendered.get(host) === signature) return overview;
        const focused = document.activeElement;
        const focusKey = host.contains(focused) && focused.dataset?.setupKey;
        const links = new Map();
        for (const section of overview.sections) {
            const target = host.querySelector('[data-combined-setup-section="' + section.key + '"]');
            if (!target) continue;
            target.replaceChildren(...renderEntries(section.entries, document, section.key, links));
        }
        const count = overview.issues.length;
        const badge = host.querySelector('[data-combined-setup-count]');
        if (badge) { badge.hidden = !count; badge.textContent = count ? count + ' to review' : ''; }
        const status = host.querySelector('[data-combined-setup-status]');
        const message = count ? count + (count === 1 ? ' item needs' : ' items need') +
            ' input or review. Details are marked beside the relevant settings.' :
            'This describes the current choices. Data interpretation and calculation feasibility still require checking.';
        if (status && status.textContent !== message) status.textContent = message;
        const checklist = host.querySelector('[data-combined-setup-issues]');
        const issueList = host.querySelector('[data-combined-setup-issue-list]');
        if (checklist && issueList) {
            checklist.hidden = !count;
            issueList.replaceChildren(...overview.issues.map(issue => {
                const item = document.createElement('li');
                item.append(createLink({...issue, label: issue.message, context: ''}, 'checklist:' + issue.id, document, links));
                return item;
            }));
        }
        if (focusKey) (links.get(focusKey) || host.querySelector('summary'))?.focus({preventScroll: true});
        rendered.set(host, signature);
        return overview;
    }

    return Object.freeze({describe, update, renderEntries});
});
