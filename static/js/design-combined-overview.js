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
    const record = () => ({lines: [], models: [], inputs: []});
    const append = (target, source) => {
        for (const key of ['lines', 'models', 'inputs']) target[key].push(...source[key]);
    };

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
        if (value('task') !== 'combined') return null;

        const parts = Object.fromEntries(keys.map(key => [key, {key, ...record()}]));
        const notes = [];
        const need = (id, description) => {
            const text = value(id);
            if (!text) notes.push('Enter ' + description + '.');
            return text || 'not supplied';
        };
        function model(section, role, id) {
            if (!value(id)) { notes.push('Select the ' + role.toLowerCase() + '.'); return; }
            section.models.push({role, model_name: value(id), label: label(id)});
        }
        function dataset(section, id, role) {
            const input = field(id), file = input?.files?.[0];
            const description = {role, filename: file?.name || null, needsMapping: false};
            section.inputs.push(description);
            if (!file) { notes.push('Select ' + role.toLowerCase() + '.'); return; }
            section.lines.push(role + ': ' + file.name + ' (selected).');
            const container = input.closest('[data-design-dataset]');
            if (container && !container.querySelector('[data-column-fields]')) {
                description.needsMapping = true;
                notes.push('Load columns and check the mapping for ' + role.toLowerCase() + '.');
            } else if (container && Array.from(container.querySelectorAll('select')).some(node =>
                field(node.id) && /__(time_column|response_column|ratio_column|sd_column)$/.test(node.id) && !node.value)) {
                description.needsMapping = true;
                notes.push('Complete the column mapping for ' + role.toLowerCase() + '.');
            }
        }
        function ivivc(section, reference) {
            const prefix = reference ? 'combined_reference_' : 'combined_';
            const infix = reference ? 'ivivc_' : '';
            const role = reference ? 'Generating-reference IVIVC' : 'Assessed IVIVC';
            const approach = value(prefix + infix + 'approach');
            section.lines.push(role + ': ' + (label(prefix + infix + 'approach') || 'choose approach') +
                '; prediction method: ' + (label(prefix + infix + 'method') || 'choose method') + '.');
            if (!approach || !value(prefix + infix + 'method')) notes.push('Select the ' + role.toLowerCase() + ' approach and method.');
            if (approach === 'approach2') {
                for (const side of sides) model(section, role + ' — ' + labels[side].toLowerCase() + ' model',
                    prefix + 'ivivc_' + side + '_model');
            } else if (approach === 'approach1') model(section, role + ' — time-mapping model', prefix + infix + 'model');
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
        parts.purpose.lines.push(outcomes.length ? 'Plan to assess ' + join(outcomes) + '.' : 'Choose curve recovery or an IVIVC output to assess.');
        if (!active.length) notes.push('Select curve recovery or an IVIVC assessment.');
        if (assessIVIVC && !checked('combined_relationship') && !checked('combined_assess_target')) notes.push('Select an IVIVC output to assess.');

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
                reference.lines.push(title + ': fit a separate measured source to construct the assumed reference.');
                dataset(reference, 'combined-' + side.replaceAll('_', '-') + '-source-file', title + ' measured source data');
                model(reference, title + ' source model', prefix + 'model');
            } else if (source === 'existing') {
                reference.lines.push(title + ': fit the retained observations to construct the assumed reference, without a separate weight update.');
                model(reference, title + ' source model', prefix + 'model');
            } else if (source === 'none') {
                reference.lines.push(title + ': no generating reference; errors and coverage requiring assumed truth will be unavailable.');
            } else if (source === 'ivivc') {
                reference.lines.push('In vivo: predict trajectories from the reference-building IVIVC and target in vitro data, then fit the in vivo reference model.');
                dataset(reference, 'combined-reference-calibration-file', 'Reference-building IVIVC calibration data');
                dataset(reference, 'combined-reference-target-file', 'Reference-building target in vitro data');
                ivivc(reference, true);
                model(reference, 'In vivo fitted generating-reference model', prefix + 'model');
            } else if (source === 'scaling') {
                reference.lines.push('In vivo: scale fitted in vitro behavior using supplied in vivo/in vitro time-scale ratios.');
                dataset(reference, 'combined-scaling-source-file', 'Time-scaling in vitro source data');
                dataset(reference, 'combined-time-scale-file', 'Empirical time-scale ratios');
                model(reference, 'In vitro time-scaling source model', 'combined_reference_scaling_model');
            } else notes.push('Choose the ' + title.toLowerCase() + ' reference source.');
            if (value(prefix + 'reference_update') === 'reweight_prior') {
                reference.lines.push(title + ': retained observations will update the separate prior trajectory weights once.');
            }
            const permission = source === 'scaling' ? 'combined_reference_scaling_allow_extrapolation' : prefix + 'allow_extrapolation';
            if (field(permission)) reference.lines.push(title + ': fitted ' + (source === 'ivivc' ? 'reference' : 'source') +
                ' extrapolation ' + (checked(permission) ? 'allowed; actual use will be checked.' : 'not allowed.'));
            append(parts.expected_behavior, reference);
            if (retained) {
                dataset(path.retained, 'combined-existing-' + side.replaceAll('_', '-') + '-file', title + ' retained observations');
                path.retained.lines.push(title + ': retain the responses and precision on the analyzed scale; new replicates will not change historical precision.');
                if (value(prefix + 'historical_error') === 'future_model') path.retained.lines.push(
                    title + ': use the selected variability model only where historical precision is missing; supplied SD/SEM takes precedence.');
                append(parts.retained_measurements, path.retained);
            } else parts.retained_measurements.lines.push(title + ': no retained observations in this new study.');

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
                    if (!times && mode === 'prospective') notes.push('Enter ' + title.toLowerCase() + ' sampling times or select generation.');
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
            parts.compared_designs.lines.push(title + ': ' + allocation.join('; ') + '.');
            if (generated(side)) model(parts.compared_designs, title + ' schedule-generation model', prefix + 'recovery_model');
            if (field(prefix + 'last_time')) {
                const first = value(prefix + 'first_time_mode') === 'latest_completed' ? 'latest retained time' : need(prefix + 'first_time', title.toLowerCase() + ' first opportunity');
                parts.compared_designs.lines.push(title + ' opportunity range: ' + first + ' to ' +
                    need(prefix + 'last_time', title.toLowerCase() + ' last opportunity') + '; step ' +
                    need(prefix + 'time_step', title.toLowerCase() + ' opportunity step') + '.');
                const timing = Array.from(root.querySelectorAll('[data-timing-editor]')).find(editor =>
                    editor.dataset.timingTask === 'combined' && editor.dataset.timingSide === side);
                const requirements = Array.from(timing?.querySelectorAll('[data-timing-row]') || []).filter(row => row.dataset.timingActive === 'true').length;
                if (requirements) parts.compared_designs.lines.push(title + ': ' + requirements + ' timing requirement(s) entered; checks await preview or calculation.');
            }
            if (field(prefix + 'future_policy')) parts.compared_designs.lines.push(title + ' additions: ' +
                (value(prefix + 'future_policy') === 'gap_fill' ? 'earlier unmeasured times allowed.' : 'future times only.'));
            for (const [name, caption] of [['fixed_times', 'required proposed times'], ['excluded_times', 'unavailable proposed times']]) {
                if (value(prefix + name)) parts.compared_designs.lines.push(title + ' ' + caption + ': ' + value(prefix + name) + '.');
            }
            const endpointsSelected = checked('combined_recovery_t50') || checked('combined_recovery_t90') || value('combined_recovery_tx_custom');
            if (field(prefix + 'baseline_time') && (field(prefix + 'last_time') ||
                    (checked('combined_recover_' + side) && endpointsSelected))) parts.compared_designs.lines.push(title + ' milestone baseline: ' +
                need(prefix + 'baseline_time', title.toLowerCase() + ' milestone baseline') + '; this does not add a measurement.');
            if (field(prefix + 'include_zero')) parts.compared_designs.lines.push(title + ': ' +
                (value(prefix + 'include_zero') === 'on' ? 'prefer time zero when feasible, within N.' : 'let generation choose whether to include zero.'));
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
                path.variability.lines.push(description);
                append(parts.compared_designs, path.variability);
            }
            if (path.recovery) {
                model(path.recovery, title + ' recovery model', prefix + 'recovery_model');
                append(parts.study_analysis, path.recovery);
            }
        }
        if (active.length && active.every(side => value('combined_' + side + '_mode') === 'fixed' ||
                (value('combined_' + side + '_mode') === 'additions' && !proposed(side)))) {
            parts.purpose.lines.push('No new measurements are proposed; assessments will reuse the retained observations unchanged.');
        } else if (active.length) parts.study_analysis.lines.push('Only proposed measurements will be simulated; selected assessments will share the same study observations.');
        if (active.some(generated)) parts.compared_designs.lines.push(
            'Generated N counts new distinct times, including a proposed zero when present; retained times are separate. Generation uses a local curve-recovery criterion.');
        if (active.length && value('combined_normalization')) {
            flow.preprocessing = 'Selected response preprocessing: ' + label('combined_normalization') +
                (checked('combined_one_minus') ? '; then one minus response.' : '.');
            parts.expected_behavior.lines.push(flow.preprocessing);
        }
        if (active.includes('in_vivo') && ['ivivc', 'scaling'].includes(value('combined_in_vivo_source'))) {
            const range = 'Requested in vivo reference range: ' + need('combined_reference_first_time', 'reference start time') +
                ' to ' + need('combined_reference_last_time', 'reference end time') + '.';
            parts.expected_behavior.lines.push(range);
            flow.sides.find(path => path.side === 'in_vivo').reference.lines.push(range);
        }
        if (assessIVIVC) {
            flow.ivivc = record();
            ivivc(flow.ivivc, false);
            if (value('combined_approach') === 'approach1') flow.ivivc.lines.push(
                'Calibration interpolation: ' + label('combined_interpolation') + '.');
            append(parts.study_analysis, flow.ivivc);
            if (checked('combined_relationship')) {
                flow.relationship = record();
                for (const [name, caption] of [['evaluation_times', 'Relationship evaluation times'], ['response_levels', 'Relationship response levels']]) {
                    if (field('combined_' + name)) flow.relationship.lines.push(caption + ': ' + need('combined_' + name, caption.toLowerCase()) + '.');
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
            parts.calculated_results.lines.push(counts?.known ? counts.count + ' candidate designs requested; ' +
                (invalidStudies || simulations === 'not supplied' ? 'review the simulated-study count.' :
                    simulations + ' simulated studies per assessed design.') : 'Candidate count is unresolved.');
            if (counts?.known) parts.compared_designs.lines.unshift('Requested allocations: ' + counts.sweep.count + ' systematic; ' +
                (counts.count - counts.sweep.count) + ' from named designs.');
            if (sweep) parts.compared_designs.lines.unshift('Systematic sweep: ' + (sweepLabels[value('combined_sweep_mode')] || 'choose count mode') + '.');
            for (const issue of [...(counts?.issues || []), ...(workload?.issues || [])]) notes.push(issue.message);
            if (workload?.candidateSimulations !== null && workload?.candidateSimulations !== undefined) {
                parts.calculated_results.lines.push('Requested candidate-study simulations: ' + workload.candidateSimulations + '.');
            }
            if (active.some(side => checked('combined_recover_' + side))) {
                const endpoints = [];
                if (checked('combined_recovery_t50')) endpoints.push('T50');
                if (checked('combined_recovery_t90')) endpoints.push('T90');
                if (value('combined_recovery_tx_custom')) endpoints.push('custom Tx: ' + value('combined_recovery_tx_custom'));
                flow.endpoints = endpoints;
                parts.calculated_results.lines.push('Recovery endpoints: ' + (endpoints.join(', ') || 'none selected') + '.');
            }
        }
        parts.calculated_results.lines.push(active.some(generated) ?
            'Generated times, fitting success, and outcome availability will be checked during preview or calculation.' :
            'Data interpretation, fitting success, and outcome availability will be checked during calculation.');
        return {sections: keys.map(key => parts[key]), notes: [...new Set(notes)], flow};
    }

    function update(root, counts, document) {
        const host = root.querySelector('[data-combined-setup-overview]');
        if (!host) return null;
        const overview = describe(root, counts, document);
        host.hidden = !overview;
        if (!overview) return null;
        const signature = JSON.stringify(overview);
        if (rendered.get(host) === signature) return overview;
        for (const section of overview.sections) {
            const target = host.querySelector('[data-combined-setup-section="' + section.key + '"]');
            if (!target) continue;
            const nodes = section.lines.map(line => {
                const node = document.createElement('p'); node.textContent = line; return node;
            });
            if (section.models.length) {
                const list = document.createElement('ul');
                list.setAttribute('class', 'design-overview-models');
                for (const model of section.models) {
                    const node = document.createElement('li'); node.textContent = model.role + ': ' + model.label; list.append(node);
                }
                nodes.push(list);
            }
            target.replaceChildren(...nodes);
        }
        const status = host.querySelector('[data-combined-setup-status]');
        const message = overview.notes.length ? 'Needs input or review: ' + overview.notes.join(' ') :
            'This describes the current choices. Data interpretation and calculation feasibility still require checking.';
        if (status && status.textContent !== message) status.textContent = message;
        rendered.set(host, signature);
        return overview;
    }

    return Object.freeze({describe, update});
});
