/* Study-design requests complete synchronously; state lives in this browser page. */
(() => {
    'use strict';

    function initialize() {
        const root = document.getElementById('design-workspace');
        if (!root || root.dataset.ready === 'true') return;

        const form = document.getElementById('design-setup-form');
        const task = document.getElementById('task');
        const source = document.getElementById('reference_source');
        const inputs = document.getElementById('design-inputs');
        const results = document.getElementById('design-results');
        const content = document.getElementById('design-results-content');
        const summary = document.getElementById('design-errors');
        const requestStatus = document.getElementById('design-request-status');
        const comparisonStatus = document.getElementById('design-comparison-status');
        const operationFeedback = document.getElementById('design-operation-feedback');
        const operationText = document.getElementById('design-operation-text');
        const navigation = document.getElementById('design-section-navigation');
        const navigationTask = document.getElementById('design-navigation-task');
        const navigationFeedback = document.getElementById('design-navigation-feedback');
        const sectionLinks = root.querySelector('[data-design-section-links]');
        const sectionControls = root.querySelector('.design-section-navigation-controls');
        const sectionSelect = document.getElementById('design-section-select');
        const sectionButtons = Array.from(root.querySelectorAll('[data-design-section]'));
        const calculate = document.getElementById('calculate-comparison');
        const completed = document.getElementById('has_completed');
        const measuredMode = document.getElementById('measured_adaptive_mode');
        const firstMode = document.getElementById('first_time_mode');
        const timingEditors = Array.from(root.querySelectorAll('[data-timing-editor]')).map(editor => ({
            element: editor, prefix: editor.dataset.timingPrefix || 'timing_',
            task: editor.dataset.timingTask || 'study', side: editor.dataset.timingSide,
            rows: Array.from(editor.querySelectorAll('[data-timing-row]')),
        }));
        const observationKind = document.getElementById('observation_kind');
        const ivivcChoices = new Map();
        const calibrationEnvironment = document.getElementById('varied_environment');
        const calibrationCandidates = Array.from(root.querySelectorAll('[data-calibration-candidate]'));
        const assessmentChoices = new Map();
        const combinedRecovery = {
            in_vitro: document.getElementById('combined_recover_in_vitro'),
            in_vivo: document.getElementById('combined_recover_in_vivo'),
        };
        const combinedIVIVC = document.getElementById('combined_ivivc');
        const combinedCandidates = Array.from(root.querySelectorAll('[data-combined-candidate]'));
        const combinedCandidateLimit = Number(root.querySelector('[data-combined-candidates]')?.dataset.maxCandidates) || 100;
        const combinedSweep = document.getElementById('combined_sweep_enabled');
        const combinedSweepMode = document.getElementById('combined_sweep_mode');
        const combinedInputModel = window.DesignCombinedInputs;
        const combinedAllocationLimits = combinedInputModel?.allocationLimits || {number_of_times: 30, replicates: 20};
        const combinedSweepChoices = new Map();
        let combinedLimits = {};
        try { combinedLimits = JSON.parse(document.getElementById('combined-workload-limits')?.textContent || '{}'); }
        catch (error) { /* The server still validates every numerical limit. */ }
        const combinedSourceChoices = new Map();
        const files = new WeakMap();
        let nextFile = 0;
        let pending = false;
        let calculatedSignature = null;
        let calculatedTask = null;
        let generating = false;
        const generationPreviews = [
            {task: 'calibration', prefix: 'cal_candidate_', hooks: 'calibration',
                candidates: calibrationCandidates, available: calibrationAvailable, varies: calibrationVaries},
            {task: 'combined', prefix: 'combined_candidate_', hooks: 'combined',
                candidates: combinedCandidates, available: combinedAvailable, varies: combinedSideVaries},
        ].map(preview => ({...preview,
            button: document.getElementById('generate-' + preview.task + '-candidates'),
            status: document.getElementById(preview.task + '-generation-status'),
            content: document.getElementById(preview.task + '-generation-content'),
            toggle: document.getElementById('toggle-' + preview.task + '-generation-preview'),
            signature: null, schedules: [], visible: false, notice: '', busy: false,
        })).filter(preview => preview.button && preview.content);
        let activeView = 'inputs';
        let activeSection = null;
        // Explicit edits and navigation should keep their focus even if the
        // user later returns the form values to the submitted signature.
        let draftRevision = 0;
        let navigationRevision = 0;
        const operations = new Map();
        const taskLabels = {study: 'Study planning', calibration: 'Calibration sampling', combined: 'Combined study design'};
        const comparisonPrefixes = {study: 'planning', calibration: 'calibration', combined: 'combined'};
        const comparisonSections = {
            study: [
                ['context', 'Summary'], ['settings', 'Settings used'], ['result', 'Interpretation details'], ['reference-result', 'Reference'],
                ['performance', 'Performance'], ['schedule-inspection', 'Schedules'], ['exact-times', 'Exact times'],
                ['recovery', 'Recovery'], ['endpoint', 'Endpoints'],
            ],
            calibration: [
                ['context', 'Summary'], ['settings', 'Settings used'], ['result', 'Interpretation details'], ['source', 'Expected behavior'],
                ['design-results', 'Designs'], ['exact-times', 'Exact times'], ['recovery', 'Recovery'], ['relationship', 'IVIVC'],
                ['prediction', 'Targets'], ['failures', 'Details'],
            ],
            combined: [
                ['context', 'Summary'], ['summary', 'Settings used'], ['sources', 'References'],
                ['comparison', 'Comparison'], ['schedules', 'Schedules'], ['exact-times', 'Exact times'],
                ['sampling-details', 'Sampling details'], ['recovery', 'Recovery'],
                ['ivivc', 'IVIVC'], ['ivivc-details', 'IVIVC fit details'],
                ['supporting', 'Supporting information'],
                ['outcomes', 'All outcomes'], ['assumptions', 'Interpretation details'],
            ],
        };
        if (sectionLinks) Object.entries(comparisonSections).forEach(([kind, sections]) => {
            sections.forEach(([key, label]) => {
                const button = document.createElement('button');
                button.setAttribute('type', 'button');
                button.dataset.designSection = comparisonPrefixes[kind] + '-' + key + '-heading';
                button.dataset.sectionTask = kind;
                button.dataset.sectionView = 'results';
                button.textContent = label;
                button.hidden = true;
                sectionLinks.append(button);
                sectionButtons.push(button);
            });
        });

        function setOperation(key, active, message) {
            if (active) operations.set(key, message);
            else operations.delete(key);
            if (operationFeedback) operationFeedback.hidden = operations.size === 0;
            if (operationText) {
                const primary = operations.get('calculation') || operations.get('generation') || operations.values().next().value;
                operationText.textContent = primary ? primary + (operations.size > 1 ?
                    ' (' + (operations.size - 1) + ' other request' + (operations.size > 2 ? 's' : '') + ' running.)' : '') : '';
            }
            measureChrome();
        }

        root.addEventListener('design-request-activity', event => {
            const activity = event.detail || {};
            if (typeof activity.key !== 'string' || !activity.key.startsWith('import:')) return;
            if (activity.active === true) {
                requestStatus.textContent = '';
                requestStatus.dataset.state = 'busy';
            }
            setOperation(activity.key, activity.active === true,
                typeof activity.message === 'string' ? activity.message : 'Preparing data.');
        });

        function measureChrome() {
            if (requestStatus) requestStatus.hidden = !requestStatus.textContent ||
                ['success', 'busy'].includes(requestStatus.dataset.state);
            if (navigationFeedback) navigationFeedback.hidden =
                (!operationFeedback || operationFeedback.hidden) && (!requestStatus || requestStatus.hidden);
            if (!navigation) return;
            navigation.dataset.compact = 'false';
            if (sectionLinks && sectionControls && !sectionControls.hidden) {
                const style = typeof window.getComputedStyle === 'function' ? window.getComputedStyle(sectionControls) : null;
                const padding = style ? (parseFloat(style.paddingLeft) || 0) + (parseFloat(style.paddingRight) || 0) : 0;
                const available = sectionControls.clientWidth - padding, required = sectionLinks.scrollWidth;
                navigation.dataset.compact = String(required > 0 && required > available);
            }
            if (root.style && typeof root.style.setProperty === 'function' &&
                    typeof navigation.getBoundingClientRect === 'function') {
                const height = navigation.getBoundingClientRect().height;
                if (height > 0) root.style.setProperty('--design-navigation-height', Math.ceil(height) + 'px');
            }
        }

        function focusTarget(target) {
            if (!target) return;
            measureChrome();
            if (target.getAttribute('tabindex') === null && /^(H[1-6]|SECTION)$/.test(target.tagName)) {
                target.setAttribute('tabindex', '-1');
            }
            if (target.tagName === 'DETAILS') target.open = true;
            for (let ancestor = target.parentElement; ancestor && ancestor !== root; ancestor = ancestor.parentElement) {
                if (ancestor.tagName === 'DETAILS') ancestor.open = true;
            }
            target.focus({preventScroll: true});
            if (typeof target.scrollIntoView === 'function') target.scrollIntoView({block: 'start', behavior: 'auto'});
        }

        function syncNavigation() {
            const contextTask = activeView === 'results' && calculatedTask ? calculatedTask : task.value;
            if (navigationTask) {
                navigationTask.hidden = contextTask === 'combined';
                navigationTask.textContent = taskLabels[contextTask] || contextTask;
                navigationTask.title = activeView === 'results' && calculatedTask ?
                    'Showing the ' + taskLabels[calculatedTask].toLowerCase() + ' comparison.' +
                    (calculatedTask !== task.value ? ' Current inputs select ' + taskLabels[task.value].toLowerCase() + '.' : '') :
                    'Selected analysis: ' + taskLabels[task.value] + '.';
            }
            const resultTargets = new Set(Array.from(content.querySelectorAll('[id]'), target => target.id));
            const visible = [];
            sectionButtons.forEach(button => {
                const view = button.dataset.sectionView || 'inputs';
                button.hidden = view !== activeView ||
                    !['all', contextTask].includes(button.dataset.sectionTask || 'all') ||
                    (view === 'results' && (!calculatedTask || !resultTargets.has(button.dataset.designSection)));
                button.setAttribute('aria-current', !button.hidden && button.dataset.designSection === activeSection ? 'location' : 'false');
                if (!button.hidden) visible.push(button);
            });
            if (sectionControls) sectionControls.hidden = visible.length === 0;
            if (sectionSelect) {
                const placeholder = document.createElement('option');
                placeholder.value = '';
                placeholder.textContent = 'Jump to section';
                const options = visible.map(button => {
                    const option = document.createElement('option');
                    option.value = button.dataset.designSection;
                    option.textContent = button.textContent;
                    return option;
                });
                sectionSelect.replaceChildren(placeholder, ...options);
                sectionSelect.disabled = !visible.length;
                sectionSelect.value = visible.some(button => button.dataset.designSection === activeSection) ? activeSection : '';
            }
            measureChrome();
        }

        function noteInputChange() {
            draftRevision++;
            updateDraftStatus();
        }

        function planningAvailable() {
            return task.value === 'study' && ['measured', 'ivivc', 'scaling'].includes(source.value);
        }

        function calibrationAvailable() {
            return task.value === 'calibration' && calibrationEnvironment &&
                ['in_vitro', 'in_vivo', 'both'].includes(calibrationEnvironment.value);
        }

        function combinedAvailable() {
            return task.value === 'combined' && (Boolean(combinedIVIVC && combinedIVIVC.checked) ||
                Object.values(combinedRecovery).some(field => field && field.checked));
        }

        function calculationAvailable() {
            return planningAvailable() || calibrationAvailable() || combinedAvailable();
        }

        function generatedSides(preview, index) {
            if (preview.task === 'combined' && String(index) === '-1') {
                const sweep = combinedSweepSpecification();
                return sweep.valid ? sweep.generatedSides : [];
            }
            const candidate = preview.candidates.find(row =>
                row.getAttribute('data-' + preview.hooks + '-candidate') === String(index));
            if (!candidate || candidate.getAttribute('data-' + preview.hooks + '-active') !== 'true') return [];
            return ['in_vitro', 'in_vivo'].filter(side => {
                const kind = document.getElementById(preview.prefix + index + '_' + side + '_kind');
                return preview.varies(side) && kind && !kind.disabled && kind.value === 'generated';
            });
        }

        function replicateChoices(value) {
            const entries = String(value).trim().split(/[\s,]+/);
            const numeric = /^[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?$/;
            if (!entries.length || entries.length > 6 || entries.some(entry => !numeric.test(entry))) return null;
            const values = entries.map(Number);
            return values.every(value => Number.isInteger(value) && value >= 1 && value <= combinedAllocationLimits.replicates) &&
                new Set(values).size === values.length ? values : null;
        }

        function combinedReplicateVariants(index) {
            const prefix = 'combined_candidate_' + index + '_';
            const sides = ['in_vitro', 'in_vivo'].filter(combinedSideVaries);
            const choices = sides.map(side => replicateChoices(document.getElementById(prefix + side + '_replicates')?.value || ''));
            if (choices.some(values => values === null)) return null;
            if (sides.some((side, position) => choices[position].length > 1 &&
                    document.getElementById('combined_' + side + '_mode')?.value === 'additions' &&
                    document.getElementById(prefix + side + '_kind')?.value === 'manual' &&
                    !String(document.getElementById(prefix + side + '_times')?.value || '').trim())) return null;
            if (!sides.length) return [{}];
            const policy = document.getElementById(prefix + 'replicate_combinations')?.value || 'corresponding';
            if (sides.length === 2 && choices.every(values => values.length > 1) && policy === 'all') {
                return choices[0].flatMap(first => choices[1].map(second => ({[sides[0]]: first, [sides[1]]: second})));
            }
            const count = Math.max(...choices.map(values => values.length));
            if (choices.some(values => values.length !== 1 && values.length !== count)) return null;
            return Array.from({length: count}, (_, position) => Object.fromEntries(
                sides.map((side, axis) => [side, choices[axis][choices[axis].length === 1 ? 0 : position]])));
        }

        function generatedIdentity(preview, row) {
            return String(preview.task === 'combined' && row.variant_id !== undefined ? row.variant_id : row.candidate_index);
        }

        function copyableSchedules(preview, identity) {
            const schedules = preview.schedules.filter(row => generatedIdentity(preview, row) === String(identity));
            const requested = schedules.length ? generatedSides(preview, schedules[0].candidate_index) : [];
            return requested.length && schedules.length === requested.length &&
                requested.every(side => schedules.some(row => row.side === side)) ? schedules : [];
        }

        function unusedCombinedCandidate() {
            return combinedCandidates.find(row => row.dataset.combinedActive !== 'true');
        }

        function sweepCopyProblem() {
            if (!unusedCombinedCandidate()) return 'All six specifications are in use. Remove one before adding an editable copy; the original sweep will remain included.';
            const state = combinedCandidateCounts();
            if (!state.valid) return 'Resolve the count choices before adding an editable copy.';
            if (state.count >= combinedCandidateLimit) {
                return 'The ' + combinedCandidateLimit + '-candidate limit is reached. Reduce the current combinations before adding an editable copy; the original sweep will remain included.';
            }
            return '';
        }

        function validateCombinedVariant(row) {
            if (String(row.candidate_index) === '-1') {
                const sweep = combinedSweepSpecification();
                const expected = sweep.valid && sweep.variants.find(variant => variant.variant_id === row.variant_id);
                const equal = (actual, wanted) => actual && typeof actual === 'object' && !Array.isArray(actual) &&
                    Object.keys(actual).length === Object.keys(wanted).length && Object.keys(wanted).every(key =>
                        typeof wanted[key] === 'object' ? equal(actual[key], wanted[key]) : actual[key] === wanted[key]);
                if (!expected || row.origin !== 'systematic' || row.candidate_name !== expected.name ||
                        row.sweep_mode !== expected.sweep_mode || row.is_sweep !== expected.is_sweep ||
                        !equal(row.replicate_counts, expected.replicate_counts) || !equal(row.allocation, expected.allocation) ||
                        (expected.shared_coordinates === null ? row.shared_coordinates !== null :
                            !equal(row.shared_coordinates, expected.shared_coordinates)) ||
                        row.times.length !== expected.allocation[row.side]?.number_of_times) {
                    throw new Error('Unrequested systematic allocation.');
                }
                return expected.variant_id;
            }
            if (row.origin !== undefined && row.origin !== 'named') throw new Error('Invalid candidate origin.');
            const variants = combinedReplicateVariants(row.candidate_index);
            const metadata = ['variant_id', 'candidate_name', 'replicate_counts', 'is_sweep'];
            if (metadata.every(key => row[key] === undefined)) {
                if (!variants || variants.length !== 1) throw new Error('Replicate sweep metadata is missing.');
                return 'legacy';
            }
            const counts = row.replicate_counts;
            if (!variants || typeof row.variant_id !== 'string' || !row.variant_id.trim() ||
                    typeof row.candidate_name !== 'string' || !row.candidate_name.trim() ||
                    row.is_sweep !== (variants.length > 1) || !counts || typeof counts !== 'object' || Array.isArray(counts)) {
                throw new Error('Invalid replicate variant.');
            }
            const sides = ['in_vitro', 'in_vivo'].filter(combinedSideVaries);
            if (Object.keys(counts).length !== sides.length || !variants.some(variant =>
                    sides.every(side => Number.isInteger(counts[side]) && counts[side] === variant[side]))) {
                throw new Error('Unrequested replicate combination.');
            }
            return JSON.stringify([row.candidate_index, row.candidate_name, row.is_sweep, ...sides.map(side => counts[side])]);
        }

        function syncButtons() {
            if (calculate) {
                calculate.disabled = pending || generating || !calculationAvailable();
                calculate.textContent = pending ? 'Calculating…' : calculatedSignature === null ? 'Calculate' : 'Recalculate';
                calculate.title = (calculatedSignature === null ? 'Calculate' : 'Recalculate') +
                    ' using the current ' + (taskLabels[task.value] || task.value).toLowerCase() + ' inputs.';
            }
            generationPreviews.forEach(preview => {
                const requested = (preview.task === 'combined' && generatedSides(preview, -1).length > 0) || preview.candidates.some(row =>
                    generatedSides(preview, row.getAttribute('data-' + preview.hooks + '-candidate')).length);
                preview.button.disabled = pending || generating || !preview.available() || !requested;
                preview.content.querySelectorAll('[data-copy-generated-candidate]').forEach(button => {
                    const schedules = copyableSchedules(preview, button.dataset.copyGeneratedCandidate);
                    const copyProblem = preview.task === 'combined' &&
                        (schedules[0]?.is_sweep || schedules[0]?.origin === 'systematic') ? sweepCopyProblem() : '';
                    button.disabled = pending || generating || !preview.available() || preview.signature === null ||
                        signature() !== preview.signature || !schedules.length || Boolean(copyProblem);
                    if (preview.task === 'combined') button.title = copyProblem;
                });
                preview.content.hidden = preview.signature === null || !preview.visible;
                if (preview.toggle) {
                    preview.toggle.hidden = preview.signature === null;
                    preview.toggle.disabled = pending || generating || !preview.available();
                    preview.toggle.textContent = preview.visible ? 'Hide preview' : 'Show preview';
                    preview.toggle.setAttribute('aria-expanded', String(preview.visible));
                }
            });
        }

        function updateGenerationStatus() {
            generationPreviews.forEach(preview => {
                if (!preview.status) return;
                if (preview.busy) {
                    preview.status.textContent = 'Generating curve-recovery schedules. This request runs to completion without ' +
                        (preview.task === 'combined' ? 'study simulations or recovery and IVIVC assessments.' : 'calibration simulations.');
                } else if (preview.signature !== null) {
                    preview.status.textContent = signature() === preview.signature ?
                        (preview.schedules.length ?
                            'Generated schedules match these inputs. Review the times, then copy a candidate to edit it or calculate the comparison.' :
                            'Generation diagnostics match these inputs. No complete generated candidate is available to copy; review the reported constraints.') :
                        'Inputs changed. The preview retains its original settings; generate again before copying a candidate.';
                    if (preview.notice) preview.status.textContent += ' ' + preview.notice;
                } else {
                    preview.status.textContent = preview.notice || (preview.task === 'combined' ?
                        'Enable a count sweep or choose generated times in a named design to preview schedules.' :
                        'Choose “Generate a curve-recovery schedule” for at least one environment to preview its times before comparison.');
                }
            });
            syncButtons();
        }

        function setActive(container, active) {
            container.hidden = !active;
            container.querySelectorAll('input, select, textarea').forEach(field => {
                field.disabled = !active;
            });
        }

        function filterOptions(select, allowed, preferred) {
            const options = Array.from(select.querySelectorAll('option'));
            options.forEach(option => {
                // Explicit blank choices stay selectable; filtering must not
                // choose a model or method for the user.
                option.hidden = option.value !== '' && !allowed(option);
                option.disabled = option.hidden;
            });
            const valid = options.filter(option => !option.disabled);
            const choice = [preferred, select.value].find(value => valid.some(option => option.value === value));
            select.value = choice ?? (valid.length ? valid[0].value : '');
        }

        function syncIVIVC(available, prefix = '', hooks = 'ivivc') {
            const ivivcApproach = document.getElementById(prefix + 'ivivc_approach');
            const ivivcModel = document.getElementById(prefix + 'ivivc_model');
            const ivivcMethod = document.getElementById(prefix + 'ivivc_method');
            const interpolation = document.getElementById(prefix + 'ivivc_interpolation');
            if (!ivivcApproach || !ivivcModel || !ivivcMethod) return;
            const explicit = ivivcApproach.getAttribute('data-explicit-analysis-choice') !== null;
            if (!ivivcChoices.has(prefix)) {
                const state = {previous: null, choices: new Map(), implicitInterpolation: false};
                ivivcChoices.set(prefix, state);
                if (explicit && interpolation) interpolation.addEventListener('change', () => {
                    state.implicitInterpolation = false;
                });
            }
            const state = ivivcChoices.get(prefix);
            const approach = ivivcApproach.value;
            if (state.previous && state.previous !== approach) {
                state.choices.set(state.previous, {model: ivivcModel.value, method: ivivcMethod.value});
            }
            const remembered = state.previous !== approach && state.choices.get(approach);
            if (approach === 'approach1') {
                filterOptions(ivivcModel, option =>
                    (option.getAttribute('data-' + hooks + '-approaches') || '').split(/\s+/).includes(approach),
                remembered && remembered.model);
            }
            filterOptions(ivivcMethod, option =>
                option.getAttribute('data-' + hooks + '-method-approach') === approach, remembered && remembered.method);
            if (explicit) {
                ivivcMethod.disabled = !available || !approach;
                if (interpolation) {
                    interpolation.required = approach === 'approach1';
                    if (approach === 'approach1' && state.implicitInterpolation && interpolation.value === 'default') {
                        interpolation.value = '';
                        state.implicitInterpolation = false;
                    }
                    // Approach 3 retains its existing default; it must not
                    // become an implicit Approach 1 choice after switching.
                    if (approach === 'approach3' && !interpolation.value) {
                        interpolation.value = 'default';
                        state.implicitInterpolation = true;
                    }
                }
            }
            root.querySelectorAll('[data-' + hooks + '-model-fields]').forEach(group => {
                setActive(group, available && approach === 'approach1');
            });
            root.querySelectorAll('[data-' + hooks + '-pair-fields]').forEach(group => {
                setActive(group, available && approach === 'approach2');
            });
            root.querySelectorAll('[data-' + hooks + '-interpolation-fields]').forEach(group => {
                setActive(group, available && ['approach1', 'approach3'].includes(approach));
            });
            state.previous = approach;
        }

        function syncAdaptive(available) {
            const adaptive = available && Boolean(completed && completed.checked);
            const refit = adaptive && source.value === 'measured' &&
                (!measuredMode || measuredMode.value === 'refit_completed');
            root.querySelectorAll('[data-adaptive-controls]').forEach(group => {
                setActive(group, adaptive);
            });
            root.querySelectorAll('[data-measured-adaptive-options]').forEach(group => {
                setActive(group, adaptive && source.value === 'measured');
            });
            root.querySelectorAll('[data-measured-prior]').forEach(group => {
                setActive(group, available && source.value === 'measured' && !refit);
                const legend = group.querySelector('legend');
                if (legend) {
                    if (!legend.dataset.referenceLabel) legend.dataset.referenceLabel = legend.textContent;
                    legend.textContent = adaptive ? group.dataset.separatePriorLabel : legend.dataset.referenceLabel;
                }
                group.querySelectorAll('[data-separate-prior-help]').forEach(note => {
                    note.hidden = !(adaptive && source.value === 'measured' && !refit);
                });
            });
            root.querySelectorAll('[data-completed-dataset]').forEach(group => {
                setActive(group, adaptive);
            });
            root.querySelectorAll('[data-first-specified]').forEach(group => {
                setActive(group, available && !(adaptive && firstMode && firstMode.value === 'latest_completed'));
            });
            root.querySelectorAll('[data-completed-scale-help]').forEach(note => {
                note.textContent = refit ?
                    'Enter completed responses and SD/SEM on their original scale. The selected preprocessing is applied once, and the same analyzed observations remain fixed during simulated-study refitting.' :
                    'Enter completed responses and SD/SEM already on the analyzed reference response scale. Do not normalize a partial completed dataset using its own initial value or extrema. These observations update the separate prior once.';
            });
        }

        function timingAvailable(editor) {
            return editor.task === 'combined' ?
                combinedAvailable() && combinedConstraintsEnabled(editor.side) : planningAvailable();
        }

        function syncTiming() {
            timingEditors.forEach(editor => {
                const available = timingAvailable(editor);
                editor.rows.forEach(row => {
                    const enabled = available && row.dataset.timingActive === 'true';
                    setActive(row, enabled);
                    const prefix = editor.prefix + row.dataset.timingRow + '_';
                    row.querySelectorAll('[data-timing-mode]').forEach(group => {
                        const mode = document.getElementById(prefix + group.dataset.timingBound + '_mode');
                        setActive(group, enabled && mode && mode.value === group.dataset.timingMode);
                    });
                    const kind = document.getElementById(prefix + 'kind');
                    row.querySelectorAll('[data-timing-window-fields]').forEach(group => {
                        setActive(group, enabled && kind && kind.value === 'window');
                    });
                    row.querySelectorAll('[data-remove-timing]').forEach(button => {
                        button.disabled = !enabled;
                    });
                });
                editor.element.querySelectorAll('[data-add-timing]').forEach(button => {
                    button.disabled = !available || !editor.rows.some(row => row.dataset.timingActive !== 'true');
                });
            });
        }

        function calibrationVaries(side) {
            return calibrationEnvironment &&
                (calibrationEnvironment.value === 'both' || calibrationEnvironment.value === side);
        }

        function syncVariabilityLabels(prefix) {
            const kind = document.getElementById(prefix + 'observation_kind');
            const label = document.getElementById(prefix + 'observation_value-label');
            const help = document.getElementById(prefix + 'observation_value-help');
            const cv = kind && kind.value === 'constant_cv';
            if (label) label.textContent = cv ? 'CV (fraction)' : 'Individual SD';
            if (help) help.textContent = cv ? '0.05 means 5%.' : 'On the analyzed response scale.';
        }

        function syncAssessment(available, prefix, hooks) {
            const field = suffix => document.getElementById(prefix + '_' + suffix);
            const approachField = field('approach'), model = field('model'), method = field('method');
            const relationshipField = field('relationship'), target = field('assess_target');
            const groups = suffix => root.querySelectorAll('[data-' + hooks + '-' + suffix + ']');
            if (approachField && model && method) {
                if (!assessmentChoices.has(prefix)) assessmentChoices.set(prefix, {previous: null, choices: new Map()});
                const state = assessmentChoices.get(prefix);
                const approach = approachField.value;
                if (state.previous && state.previous !== approach) {
                    state.choices.set(state.previous, {model: model.value, method: method.value});
                }
                const remembered = state.previous !== approach && state.choices.get(approach);
                if (approach === 'approach1') {
                    filterOptions(model, option =>
                        (option.getAttribute('data-' + hooks + '-approaches') || '').split(/\s+/).includes(approach),
                    remembered && remembered.model);
                }
                filterOptions(method, option =>
                    option.getAttribute('data-' + hooks + '-method-approach') === approach, remembered && remembered.method);
                if (approachField.getAttribute('data-explicit-analysis-choice') !== null) method.disabled = !available || !approach;
                groups('model-fields').forEach(group => setActive(group, available && approach === 'approach1'));
                groups('pair-fields').forEach(group => setActive(group, available && approach === 'approach2'));
                groups('interpolation').forEach(group => setActive(group, available && approach === 'approach1'));
                const relationship = available && relationshipField && relationshipField.checked;
                groups('relationship').forEach(group => setActive(group, relationship));
                groups('evaluation').forEach(group => {
                    const kind = group.getAttribute('data-' + hooks + '-evaluation');
                    setActive(group, relationship && (kind === 'time' ?
                        ['time_mapping', 'value_ratio'].includes(method.value) :
                        kind === 'response' && method.value === 'observed_response_inverse'));
                });
                state.previous = approach;
            }
            groups('target').forEach(group => setActive(group, available && target && target.checked));
        }

        function syncCalibration(available) {
            for (const side of ['in_vitro', 'in_vivo']) {
                const varied = calibrationVaries(side);
                const mode = document.getElementById('cal_' + side + '_mode');
                const sourceMode = document.getElementById('cal_' + side + '_source');
                const observation = document.getElementById('cal_' + side + '_observation_kind');
                syncVariabilityLabels('cal_' + side + '_');
                const existing = !varied || Boolean(mode && mode.value === 'additions');
                if (sourceMode) {
                    filterOptions(sourceMode, option => option.value === 'file' ||
                        (option.value === 'existing' && existing) ||
                        (option.value === 'none' && !varied));
                }
                for (const [attribute, shown] of [
                    ['data-calibration-mode', varied],
                    ['data-calibration-existing', existing],
                    ['data-calibration-source-file', sourceMode && sourceMode.value === 'file'],
                    ['data-calibration-source-controls', sourceMode && sourceMode.value !== 'none'],
                    ['data-calibration-future', varied],
                    ['data-calibration-historical', varied && existing],
                ]) {
                    root.querySelectorAll('[' + attribute + '="' + side + '"]').forEach(group => {
                        setActive(group, available && shown);
                    });
                }
                root.querySelectorAll('[data-calibration-observation-side="' + side + '"]').forEach(group => {
                    const kinds = (group.dataset.calibrationObservationKinds || '').split(/\s+/);
                    setActive(group, available && varied && observation && kinds.includes(observation.value));
                });
            }
            syncAssessment(available, 'cal', 'calibration');
            syncCandidateRows(calibrationCandidates, available, 'calibration', 'cal_candidate_', calibrationVaries);
        }

        function syncCandidateRows(candidates, available, hooks, prefix, varies) {
            const active = row => row.getAttribute('data-' + hooks + '-active') === 'true';
            const activeCount = candidates.filter(active).length;
            candidates.forEach(row => {
                const enabled = available && active(row);
                setActive(row, enabled);
                for (const side of ['in_vitro', 'in_vivo']) {
                    const sideEnabled = enabled && varies(side);
                    row.querySelectorAll('[data-' + hooks + '-candidate-side="' + side + '"]').forEach(group => {
                        setActive(group, sideEnabled);
                    });
                    const kind = document.getElementById(prefix + row.getAttribute('data-' + hooks + '-candidate') + '_' + side + '_kind');
                    row.querySelectorAll('[data-' + hooks + '-schedule-side="' + side + '"]').forEach(group => {
                        setActive(group, sideEnabled && kind && kind.value === group.getAttribute('data-' + hooks + '-schedule-kind'));
                    });
                }
                row.querySelectorAll('[data-remove-' + hooks + '-candidate]').forEach(button => {
                    button.disabled = !enabled || (activeCount === 1 && !(hooks === 'combined' && combinedSweep));
                });
            });
            root.querySelectorAll('[data-add-' + hooks + '-candidate]').forEach(button => {
                button.disabled = !available || activeCount >= candidates.length;
            });
        }

        function combinedSideActive(side) {
            return Boolean(combinedRecovery[side] && combinedRecovery[side].checked) ||
                Boolean(combinedIVIVC && combinedIVIVC.checked);
        }

        function combinedSideVaries(side) {
            const mode = document.getElementById('combined_' + side + '_mode');
            return combinedSideActive(side) && mode && ['prospective', 'additions'].includes(mode.value);
        }

        function combinedSweepSpecification() {
            const value = id => document.getElementById(id)?.value || '';
            const sides = ['in_vitro', 'in_vivo'].filter(combinedSideVaries);
            const enabled = combinedAvailable() && Boolean(combinedSweep?.checked) && sides.length > 0;
            if (!combinedInputModel) return {valid: !enabled, count: enabled ? null : 0,
                field: 'combined-candidates', error: 'Reload the page to load the count-sweep controls.', variants: [], generatedSides: []};
            const counts = prefix => ({number_of_times: value(prefix + 'number_of_times'), replicates: value(prefix + 'replicates')});
            return combinedInputModel.expandSweep({enabled, mode: combinedSweepMode?.value || 'matched', sides,
                shared: counts('combined_sweep_'), environments: Object.fromEntries(sides.map(side =>
                    [side, counts('combined_sweep_' + side + '_')]))}, combinedCandidateLimit);
        }

        function syncCombinedSweep(available) {
            if (!combinedSweep) return;
            const sides = ['in_vitro', 'in_vivo'].filter(combinedSideVaries);
            const enabled = available && sides.length > 0 && combinedSweep.checked;
            const mode = combinedSweepMode.value;
            combinedSweep.disabled = !available || !sides.length;
            root.querySelectorAll('[data-combined-sweep-controls]').forEach(group => setActive(group, enabled));
            root.querySelectorAll('[data-combined-sweep-shared]').forEach(group => setActive(group, enabled && mode !== 'independent'));
            root.querySelectorAll('[data-combined-sweep-unavailable]').forEach(note => { note.hidden = !available || sides.length > 0; });
            for (const side of ['in_vitro', 'in_vivo']) {
                const prefix = 'combined_sweep_' + side + '_';
                const fields = ['number_of_times', 'replicates'].map(suffix => document.getElementById(prefix + suffix));
                if (fields.some(field => !field)) continue;
                if (!combinedSweepChoices.has(side)) combinedSweepChoices.set(side, {
                    purpose: null, independent: fields.map(field => field.value), held: ['3', '3'],
                });
                const choices = combinedSweepChoices.get(side);
                const purpose = sides.includes(side) ? (mode === 'independent' ? 'independent' :
                    ['in_vitro', 'in_vivo'].includes(mode) && mode !== side ? 'held' : null) : null;
                if (choices.purpose !== purpose) {
                    if (choices.purpose) choices[choices.purpose] = fields.map(field => field.value);
                    if (purpose) fields.forEach((field, index) => { field.value = choices[purpose][index]; });
                    choices.purpose = purpose;
                }
                root.querySelectorAll('[data-combined-sweep-side="' + side + '"]').forEach(group => setActive(group, enabled && Boolean(purpose)));
                root.querySelectorAll('[data-combined-sweep-side-label="' + side + '"]').forEach(label => {
                    const title = side === 'in_vitro' ? 'In vitro' : 'In vivo';
                    label.textContent = purpose === 'held' ? title + ' — constant future allocation' : title + ' count choices';
                });
            }
        }

        function combinedCandidateCounts(generationOnly = false) {
            const sweep = combinedSweepSpecification();
            const issues = sweep.valid ? [] : [{field_id: sweep.field, message: sweep.error}];
            let count = sweep.count || 0;
            const named = new Map();
            combinedCandidates.filter(row => row.dataset.combinedActive === 'true').forEach(row => {
                const index = row.dataset.combinedCandidate;
                const prefix = 'combined_candidate_' + index + '_';
                for (const side of ['in_vitro', 'in_vivo'].filter(combinedSideVaries)) {
                    const replicates = document.getElementById(prefix + side + '_replicates');
                    if (!replicateChoices(replicates?.value || '')) issues.push({field_id: prefix + side + '_replicates',
                        message: 'Use one count or up to six distinct whole replicate choices from 1 to ' + combinedAllocationLimits.replicates + '.'});
                    const kind = document.getElementById(prefix + side + '_kind');
                    const times = document.getElementById(prefix + side + '_number_of_times');
                    if (kind?.value === 'generated' && combinedInputModel?.countOptions &&
                            !combinedInputModel.countOptions(times?.value || '', {maximum: combinedAllocationLimits.number_of_times, maxChoices: 1})) {
                        issues.push({field_id: prefix + side + '_number_of_times',
                            message: 'Use a whole new-distinct-time count from 1 to ' + combinedAllocationLimits.number_of_times + '.'});
                    }
                    const manual = document.getElementById(prefix + side + '_times');
                    if (!generationOnly && kind?.value === 'manual' && String(manual?.value || '').split(',').filter(value => value.trim()).length > combinedAllocationLimits.number_of_times) {
                        issues.push({field_id: prefix + side + '_times',
                            message: 'Use at most ' + combinedAllocationLimits.number_of_times + ' proposed times.'});
                    }
                }
                const variants = combinedReplicateVariants(index);
                named.set(index, variants);
                if (variants) count += variants.length;
                else if (!issues.some(issue => issue.field_id.startsWith(prefix))) issues.push({field_id: prefix + 'name',
                    message: 'Check the replicate choices and combination rule for this named design.'});
            });
            if (count > combinedCandidateLimit && sweep.valid) issues.push({field_id: 'combined-candidates',
                message: 'Use at most ' + combinedCandidateLimit + ' candidates across the sweep and named designs.'});
            if (!count && !issues.length) issues.push({field_id: 'combined-candidates',
                message: 'Enable a count sweep or add a named design.'});
            const known = sweep.count !== null && Array.from(named.values()).every(variants => variants !== null);
            return {valid: !issues.length, known, count, sweep, named, issues};
        }

        function combinedWorkload(state) {
            if (!combinedInputModel || !state.known || !state.count) return null;
            const value = id => document.getElementById(id)?.value || '';
            const ivivc = Boolean(combinedIVIVC?.checked);
            const method = value('combined_method');
            let points = method === 'tau_ratio' ? 1 : 0;
            if (ivivc && document.getElementById('combined_relationship')?.checked && method !== 'tau_ratio') {
                const entries = value(method === 'observed_response_inverse' ? 'combined_response_levels' : 'combined_evaluation_times').split(',').map(entry => entry.trim());
                const numbers = entries.map(Number);
                points = entries.every(entry => entry !== '' && /^[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?$/.test(entry)) &&
                    numbers.every(number => Number.isFinite(number) && (method === 'observed_response_inverse' || number >= 0)) &&
                    new Set(numbers).size === entries.length && entries.length <= 100 ? entries.length : null;
            }
            if (ivivc && document.getElementById('combined_assess_target')?.checked) points = null;
            return combinedInputModel.buildWorkload({candidateCount: state.count, simulations: value('n_simulations'),
                assessIVIVC: ivivc, intervalDraws: value('combined_interval_draws'), evaluationPoints: points},
                {...combinedLimits, candidates: combinedCandidateLimit});
        }

        function combinedInputErrors(generationOnly = false) {
            if (!combinedAvailable()) return [];
            const messages = {approach: 'Choose an IVIVC approach.', method: 'Choose a prediction method.',
                interpolation: 'Choose an Approach 1 interpolation scheme.'};
            const choices = Array.from(root.querySelectorAll('[data-explicit-analysis-choice]')).filter(field => {
                if (field.disabled || !field.required || field.value) return false;
                if (!generationOnly) return true;
                return field.id.startsWith('combined_reference_') && combinedHasGenerated('in_vivo');
            }).map(field => ({field_id: field.id, message: messages[field.dataset.explicitAnalysisChoice]}));
            // Named-only requests from earlier pages keep their server validation.
            if (!combinedSweep) return choices;
            const state = combinedCandidateCounts(generationOnly);
            if (!state.valid || generationOnly) return [...choices, ...state.issues];
            return [...choices, ...(combinedWorkload(state)?.issues || [])
                .map(issue => ({field_id: issue.field, message: issue.message}))];
        }

        function updateCombinedWorkload(state) {
            const enabled = combinedAvailable();
            const workload = enabled ? combinedWorkload(state) : null;
            const ivivc = enabled && Boolean(combinedIVIVC?.checked);
            const limits = {...combinedInputModel?.workloadLimits, ...combinedLimits};
            const simulationLimit = ivivc ? limits.ivivc_candidate_simulations : limits.recovery_candidate_simulations;
            const format = value => value.toLocaleString();
            const text = (element, value) => { if (element.textContent !== value) element.textContent = value; };
            const studies = workload?.candidateSimulations;
            const drawParts = [];
            if (ivivc && workload) {
                if (workload.propagationDraws !== null) drawParts.push(format(workload.propagationDraws) + ' IVIVC propagation draws');
                if (workload.pointDraws !== null) drawParts.push(format(workload.pointDraws) + ' evaluated point draws');
            }
            root.querySelectorAll('[data-combined-workload-total]').forEach(summary => {
                summary.dataset.candidateCount = enabled && state.known ? state.count : '';
                summary.dataset.candidateSimulations = studies ?? '';
                text(summary, !enabled ? 'Choose an assessment to estimate calculation size.' :
                    (state.known ? format(state.count) + (state.count === 1 ? ' candidate' : ' candidates') : 'Candidate count unresolved') +
                    ' · ' + (studies === null || studies === undefined ? 'Simulation count unresolved' : format(studies) + ' candidate-study simulations'));
            });
            root.querySelectorAll('[data-combined-workload-breakdown]').forEach(summary => {
                text(summary, enabled && state.known ? format(state.sweep.count) + ' systematic · ' +
                    format(state.count - state.sweep.count) + ' named · Maximum ' + format(combinedCandidateLimit) + ' candidates in total.' : '');
            });
            root.querySelectorAll('[data-combined-workload-draws]').forEach(summary => {
                text(summary, drawParts.join(' · ')); summary.hidden = !drawParts.length;
            });
            root.querySelectorAll('[data-combined-workload-limits]').forEach(summary => {
                const parts = [];
                if (Number.isFinite(simulationLimit)) parts.push(format(simulationLimit) + ' candidate-study simulations');
                if (ivivc && Number.isFinite(limits.ivivc_propagation_draws)) parts.push(format(limits.ivivc_propagation_draws) + ' IVIVC propagation draws');
                if (ivivc && Number.isFinite(limits.ivivc_point_draws)) parts.push(format(limits.ivivc_point_draws) + ' evaluated point draws');
                text(summary, parts.length ? 'Request limits: ' + parts.join(' · ') + '.' : '');
            });
            root.querySelectorAll('[data-combined-workload-sampling]').forEach(link => {
                link.hidden = !combinedSideVaries(link.dataset.combinedWorkloadSampling);
            });
            root.querySelectorAll('[data-combined-workload-ivivc]').forEach(link => { link.hidden = !ivivc; });
            root.querySelectorAll('[data-combined-workload-summary]').forEach(summary => {
                summary.dataset.candidateSimulations = workload?.candidateSimulations ?? '';
                summary.dataset.propagationDraws = workload?.propagationDraws ?? '';
                summary.dataset.pointDraws = workload?.pointDraws ?? '';
                if (!workload) { text(summary, enabled ? 'Resolve the candidate counts to estimate the requested work.' : 'Choose an assessment to estimate calculation size.'); return; }
                text(summary, [studies === null ? 'Enter a valid simulated-study count.' :
                    format(studies) + ' candidate-study simulations', ...drawParts].join(' · '));
            });
            const problems = enabled ? state.issues.map(issue => issue.message).concat((workload?.issues || [])
                .filter(issue => !state.issues.some(item => item.field_id === issue.field)).map(issue => issue.message)) : [];
            const unknownPoints = ivivc && workload?.pointDraws === null;
            const noteText = problems.length ? problems.join(' ') : unknownPoints ?
                'The complete point-draw total is checked during calculation, including imported target observations. Settings are not reduced automatically.' :
                'Counts describe requested work, not a runtime estimate. Reference preparation and schedule generation also take time.';
            root.querySelectorAll('[data-combined-workload-attention]').forEach(note => {
                note.hidden = !problems.length && !unknownPoints;
                note.dataset.state = problems.length ? 'error' : 'pending';
                text(note, note.hidden ? '' : noteText);
            });
            root.querySelectorAll('[data-combined-workload-note]').forEach(note => {
                note.dataset.state = !state.valid || (workload && !workload.valid) ? 'error' : 'ready';
                text(note, enabled ? noteText : 'Choose an assessment to estimate calculation size.');
            });
            return workload;
        }

        function combinedHasGenerated(side) {
            return combinedSideVaries(side) && (Boolean(combinedSweep?.checked) || combinedCandidates.some(row => {
                const kind = document.getElementById('combined_candidate_' + row.dataset.combinedCandidate + '_' + side + '_kind');
                return row.dataset.combinedActive === 'true' && kind && kind.value === 'generated';
            }));
        }

        function combinedConstraintsEnabled(side) {
            const constraints = document.getElementById('combined_' + side + '_constraints');
            return combinedSideVaries(side) && (combinedHasGenerated(side) || Boolean(constraints && constraints.checked));
        }

        function syncCombinedReplicates() {
            const state = combinedCandidateCounts();
            const sides = ['in_vitro', 'in_vivo'].filter(combinedSideVaries);
            combinedCandidates.forEach(row => {
                const enabled = combinedAvailable() && row.dataset.combinedActive === 'true';
                const index = row.dataset.combinedCandidate;
                const bothLists = sides.length === 2 && sides.every(side =>
                    String(document.getElementById('combined_candidate_' + index + '_' + side + '_replicates')?.value || '').trim().split(/[\s,]+/).length > 1);
                row.querySelectorAll('[data-combined-replicate-combinations]').forEach(group => setActive(group, enabled && bothLists));
                if (!enabled) return;
                const variants = state.named.get(index);
                row.querySelectorAll('[data-combined-replicate-summary]').forEach(summary => {
                    summary.dataset.expandedCount = variants ? String(variants.length) : '';
                    if (!variants) {
                        summary.textContent = 'Check replicate counts and pairing: use distinct integer choices, matching list lengths for pairing, and one count when no new measurements are proposed.';
                    } else if (variants.length > combinedCandidateLimit) {
                        summary.textContent = variants.length + ' candidates exceed the ' + combinedCandidateLimit + '-candidate limit. Reduce replicate choices or pair entries in order.';
                    } else {
                        const policy = document.getElementById('combined_candidate_' + index + '_replicate_combinations')?.value;
                        summary.textContent = variants.length + ' candidate' + (variants.length === 1 ? '' : 's') +
                            (sides.length ? (policy === 'all' && bothLists ? '; all replicate combinations.' : '; counts paired in order, reusing a single count.') : '; retained observations only.');
                    }
                });
            });
            root.querySelectorAll('[data-combined-expansion-summary]').forEach(summary => {
                summary.dataset.expandedCount = state.known ? String(state.count) : '';
                summary.textContent = state.valid ? state.count + ' candidates: ' + state.sweep.count + ' systematic and ' +
                    (state.count - state.sweep.count) + ' named. Maximum ' + combinedCandidateLimit + ' in total.' :
                    state.issues.map(issue => issue.message).join(' ');
            });
            root.querySelectorAll('[data-combined-sweep-summary]').forEach(summary => {
                summary.dataset.expandedCount = state.sweep.count ?? '';
                summary.textContent = state.sweep.valid ? state.sweep.count + ' generated candidates. Each environment uses its own sampling opportunities and timing requirements.' : state.sweep.error;
            });
            const workload = updateCombinedWorkload(state);
            return {...state, workload};
        }

        function syncCombined(available) {
            root.querySelectorAll('[data-combined-candidates]').forEach(group => setActive(group, available));
            const endpoints = available && Object.values(combinedRecovery).some(field => field && field.checked);
            root.querySelectorAll('[data-combined-recovery-endpoints]').forEach(group => setActive(group, endpoints));
            syncCombinedSweep(available);
            for (const side of ['in_vitro', 'in_vivo']) {
                const selected = available && combinedSideActive(side);
                const prefix = 'combined_' + side + '_';
                const mode = document.getElementById(prefix + 'mode');
                const sourceMode = document.getElementById(prefix + 'source');
                const observation = document.getElementById(prefix + 'observation_kind');
                const referenceUpdate = document.getElementById(prefix + 'reference_update');
                const historicalError = document.getElementById(prefix + 'historical_error');
                const retained = mode && ['additions', 'fixed'].includes(mode.value);
                const fixed = mode && mode.value === 'fixed';
                const varied = available && combinedSideVaries(side);
                const generated = available && combinedHasGenerated(side);
                const constrained = available && combinedConstraintsEnabled(side);
                const recovery = available && Boolean(combinedRecovery[side] && combinedRecovery[side].checked);
                syncVariabilityLabels(prefix);
                if (sourceMode && mode) {
                    if (!combinedSourceChoices.has(side)) combinedSourceChoices.set(side, {previous: null, choices: new Map()});
                    const state = combinedSourceChoices.get(side);
                    if (state.previous && state.previous !== mode.value) state.choices.set(state.previous, sourceMode.value);
                    const remembered = state.previous !== mode.value && state.choices.get(mode.value);
                    filterOptions(sourceMode, option => option.value === 'file' ||
                        (side === 'in_vivo' && ['ivivc', 'scaling'].includes(option.value)) ||
                        (option.value === 'existing' && retained) || (option.value === 'none' && fixed), remembered);
                    state.previous = mode.value;
                }
                const derived = side === 'in_vivo' && sourceMode && ['ivivc', 'scaling'].includes(sourceMode.value);
                const fittedIVIVC = side === 'in_vivo' && sourceMode && sourceMode.value === 'ivivc';
                const separate = sourceMode && (sourceMode.value === 'file' || derived);
                const canUpdate = selected && retained && separate;
                const updating = canUpdate && referenceUpdate && referenceUpdate.value === 'reweight_prior';
                const fallbackOnly = fixed && updating && historicalError && historicalError.value === 'future_model';
                const needsVariability = varied || fallbackOnly;
                // Enable broad groups first; the narrower choices below own
                // each descendant's final visibility and submission state.
                for (const [attribute, shown] of [
                    ['data-combined-side', selected],
                    ['data-combined-recovery', available && ((combinedRecovery[side] && combinedRecovery[side].checked) || generated)],
                    ['data-combined-existing', selected && retained],
                    ['data-combined-source-file', selected && sourceMode && sourceMode.value === 'file'],
                    ['data-combined-source-controls', selected && sourceMode &&
                        (['file', 'existing'].includes(sourceMode.value) || fittedIVIVC)],
                    ['data-combined-reference-update', canUpdate],
                    ['data-combined-future', needsVariability],
                    ['data-combined-historical', selected && retained && (!fixed || updating)],
                    ['data-combined-fallback-only', fallbackOnly],
                    ['data-combined-fixed', selected && fixed],
                    ['data-combined-sampling-side', varied || recovery],
                    ['data-combined-manual-constraints', varied],
                    ['data-combined-sampling-controls', constrained],
                    ['data-combined-zero-time', generated && mode && mode.value === 'prospective'],
                    ['data-combined-time-options', constrained || recovery],
                    ['data-combined-time-inclusion', constrained],
                    ['data-combined-retained-sampling', constrained && retained],
                ]) {
                    root.querySelectorAll('[' + attribute + '="' + side + '"]').forEach(group => setActive(group, shown));
                }
                const modelLabel = document.getElementById(prefix + 'model-label');
                if (modelLabel) modelLabel.textContent = fittedIVIVC ? 'In vivo reference model' : 'Source model';
                const extrapolationLabel = document.getElementById(prefix + 'allow_extrapolation-label');
                if (extrapolationLabel) extrapolationLabel.textContent = fittedIVIVC ?
                    'Allow fitted reference extrapolation' : 'Allow fitted source extrapolation';
                const extrapolationHelp = document.getElementById(prefix + 'allow_extrapolation-help');
                if (extrapolationHelp) extrapolationHelp.textContent = fittedIVIVC ?
                    'Enable only when extending the fitted in vivo reference beyond the original IVIVC prediction times is a reasonable planning assumption. This extends the reference model; the IVIVC prediction method is unchanged.' :
                    'Enable only when extending the fitted source beyond its observed times is a reasonable planning assumption.';
                if (side === 'in_vivo') root.querySelectorAll('[data-combined-ivivc-reference-model-help]')
                    .forEach(note => { note.hidden = !selected || !fittedIVIVC; });
                const constraints = document.getElementById(prefix + 'constraints');
                if (constraints) constraints.disabled = !varied;
                const firstMode = document.getElementById(prefix + 'first_time_mode');
                root.querySelectorAll('[data-combined-first-specified="' + side + '"]').forEach(group => {
                    setActive(group, constrained && !(retained && firstMode && firstMode.value === 'latest_completed'));
                });
                root.querySelectorAll('[data-combined-observation-side="' + side + '"]').forEach(group => {
                    const kinds = (group.dataset.combinedObservationKinds || '').split(/\s+/);
                    setActive(group, needsVariability && observation && kinds.includes(observation.value));
                });
                root.querySelectorAll('[data-combined-future="' + side + '"]').forEach(group => {
                    const legend = group.querySelector('legend');
                    if (legend) legend.textContent = (fallbackOnly ? 'Historical precision fallback for ' : 'Future ') +
                        side.replaceAll('_', ' ') + (fallbackOnly ? '' : ' measurements');
                });
                root.querySelectorAll('[data-combined-retained-scale="' + side + '"]').forEach(note => {
                    note.textContent = derived ?
                        'Enter retained responses and SD/SEM already on the analyzed reference response scale. Do not normalize a partial retained dataset again using its own initial value or extrema.' :
                        sourceMode && sourceMode.value === 'file' ?
                            'Enter retained responses and SD/SEM on their original scale. The selected preprocessing uses the same fixed constants for the measured source and retained observations.' :
                            'Enter retained responses and SD/SEM on their original scale. Preprocessing is applied once to these observations.';
                });
            }
            const vivoSource = document.getElementById('combined_in_vivo_source');
            const vivoSelected = available && combinedSideActive('in_vivo');
            for (const attribute of ['data-combined-reference-source', 'data-combined-reference-options']) {
                root.querySelectorAll('[' + attribute + ']').forEach(group => {
                    setActive(group, vivoSelected && vivoSource && group.getAttribute(attribute) === vivoSource.value);
                });
            }
            root.querySelectorAll('[data-combined-reference-range]').forEach(group => {
                setActive(group, vivoSelected && vivoSource && ['ivivc', 'scaling'].includes(vivoSource.value));
            });
            syncIVIVC(vivoSelected && vivoSource && vivoSource.value === 'ivivc',
                'combined_reference_', 'combined-reference-ivivc');
            const ivivc = available && combinedIVIVC && combinedIVIVC.checked;
            root.querySelectorAll('[data-combined-ivivc-controls], [data-combined-ivivc-advanced]').forEach(group => setActive(group, ivivc));
            syncAssessment(ivivc, 'combined', 'combined');
            const randomInitialization = document.getElementById('combined_random_initialization');
            root.querySelectorAll('[data-combined-random-starts]').forEach(group =>
                setActive(group, ivivc && Boolean(randomInitialization?.checked)));
            syncCandidateRows(combinedCandidates, available, 'combined', 'combined_candidate_', combinedSideVaries);
            syncCombinedReplicates();
        }

        function syncInputs() {
            root.querySelectorAll('[data-design-task]').forEach(group => {
                setActive(group, group.dataset.designTask === task.value);
            });
            root.querySelectorAll('[data-reference-source]').forEach(group => {
                setActive(group, task.value === 'study' && group.dataset.referenceSource === source.value);
            });
            const available = planningAvailable();
            root.querySelectorAll('[data-planning-controls]').forEach(group => {
                group.querySelectorAll('input, select, textarea').forEach(field => {
                    field.disabled = !available;
                });
            });
            root.querySelectorAll('[data-reference-options]').forEach(group => {
                setActive(group, available && group.dataset.referenceOptions === source.value);
            });
            syncIVIVC(available && source.value === 'ivivc');
            syncAdaptive(available);
            syncCalibration(calibrationAvailable());
            syncCombined(combinedAvailable());
            syncVariabilityLabels('');
            root.querySelectorAll('[data-observation-kind]').forEach(group => {
                const kinds = group.dataset.observationKind.split(/\s+/);
                setActive(group, available && observationKind && kinds.includes(observationKind.value));
            });
            root.querySelectorAll('[data-planning-availability]').forEach(note => {
                note.textContent = task.value === 'combined' ?
                    (combinedAvailable() ?
                        'Ready to assess candidate designs with the selected recovery and IVIVC outcomes reported separately.' :
                        'Select curve recovery for an environment or an IVIVC assessment to calculate a combined comparison.') : calibrationAvailable() ?
                    'Ready to compare calibration sampling candidates through the selected IVIVC workflow.' : available ?
                    (completed && completed.checked ?
                        'Ready to assess additional sampling using completed observations and the selected reference source.' :
                        'Ready to calculate a prospective study using the selected reference source.') :
                    'Select a supported analysis task.';
            });
            syncTiming();
            syncButtons();
            syncNavigation();
            root.dispatchEvent(new CustomEvent('design-visibility-updated'));
        }

        function signature(data = new FormData(form)) {
            return JSON.stringify(Array.from(data.entries(), ([key, value]) => [key,
                typeof value === 'string' ? value : (() => {
                    if (!value.name) return null;
                    if (!files.has(value)) files.set(value, ++nextFile);
                    return [value.name, value.size, value.lastModified, files.get(value)];
                })(),
            ]));
        }

        function showView(view) {
            activeView = view;
            if (view !== 'inputs') activeSection = null;
            inputs.hidden = view !== 'inputs';
            results.hidden = view !== 'results';
            root.querySelectorAll('[data-design-view]').forEach(button => {
                button.setAttribute('aria-pressed', String(button.dataset.designView === view));
            });
            if (view === 'results') plotAction('resize', results);
            syncNavigation();
        }

        function plotAction(action, container) {
            // Plot loading/rendering is independent of a successful calculation.
            // The renderer retains the static figure if the CDN is unavailable.
            try {
                if (typeof window !== 'undefined' && window.DesignPlots &&
                        typeof window.DesignPlots[action] === 'function') {
                    const rendering = window.DesignPlots[action](container);
                    if (rendering && typeof rendering.catch === 'function') rendering.catch(() => {});
                }
            } catch (error) {
                // Keep numerical results and their static plots available.
            }
        }

        function inspectionAction(action, container) {
            if (typeof window === 'undefined') return;
            // Comparison displays subscribe before the schedule controller
            // emits its initial selection, retaining the same result colors.
            for (const api of [window.DesignModelEquations, window.DesignPerformanceInspection,
                    window.DesignRecoveryInspection, window.DesignScheduleInspection,
                    window.DesignCalibrationOutputs, window.DesignCalibrationRecovery,
                    window.DesignCombinedComparison, window.DesignCombinedInspection]) {
                try {
                    if (api && typeof api[action] === 'function') {
                        const rendering = api[action](container);
                        if (rendering && typeof rendering.catch === 'function') rendering.catch(() => {});
                    }
                } catch (error) { /* Display controls cannot invalidate a successful calculation. */ }
            }
        }

        function updateDraftStatus() {
            const combinedCounts = syncCombinedReplicates();
            refreshStartingPoints();
            let description = null;
            try { description = window.DesignCombinedOverview?.update(root, combinedCounts, document); }
            catch (error) {
                // An optional explanation cannot block input editing or calculations.
                const overview = root.querySelector('[data-combined-setup-overview]');
                if (overview) overview.hidden = true;
            }
            try { window.DesignCombinedMap?.update(root, description, document); }
            catch (error) {
                const map = root.querySelector('[data-combined-setup-map]');
                if (map) map.hidden = true;
            }
            updateSamplingSummaries();
            updateCalculationSummaries();
            updateGenerationStatus();
            syncNavigation();
            if (calculatedSignature !== null) {
                const current = signature() === calculatedSignature;
                if (comparisonStatus) {
                    comparisonStatus.dataset.state = current ? 'current' : 'stale';
                    comparisonStatus.textContent = current ? 'Current' : 'Inputs changed';
                    comparisonStatus.title = current ? 'The comparison matches the current inputs.' :
                        'The comparison retains its original inputs and settings. Recalculate to assess the current choices.';
                }
                measureChrome();
                return;
            }
            if (comparisonStatus) {
                comparisonStatus.dataset.state = 'none';
                comparisonStatus.textContent = 'No comparison';
                comparisonStatus.title = 'Configure the inputs, then choose Calculate.';
            }
            measureChrome();
        }

        function refreshStartingPoints() {
            try { window.DesignCombinedStartingPoints?.refresh(root, document); }
            catch (error) {
                const panel = root.querySelector('[data-combined-starting-points]');
                if (panel) panel.hidden = true;
            }
        }

        function updateSamplingSummaries() {
            const value = id => {
                const field = document.getElementById(id);
                return field ? String(field.value).trim() : '';
            };
            const short = text => text.length > 45 ? text.slice(0, 42) + '…' : text;
            const even = document.getElementById('include_even');
            const manual = value('manual_schedules').split(/\r?\n/).filter(line => line.trim()).length;
            const studyTiming = timingEditors.find(editor => editor.task === 'study');
            const count = studyTiming ? studyTiming.rows.filter(row => row.dataset.timingActive === 'true').length : 0;
            const summaries = {
                alternatives: 'Evenly spaced: ' + (even && even.checked ? 'on' : 'off') + ' · Manual schedules: ' + manual,
                timing: count + ' requirement' + (count === 1 ? '' : 's'),
                advanced: 'Fixed times: ' + short(value('fixed_times') || 'none') +
                    ' · Milestone baseline: ' + short(value('baseline_time') || 'not specified') +
                    ' · Excluded times: ' + short(value('excluded_times') || 'none'),
            };
            root.querySelectorAll('[data-sampling-summary]').forEach(summary => {
                summary.textContent = summaries[summary.dataset.samplingSummary] || '';
            });
            root.querySelectorAll('[data-combined-time-summary]').forEach(summary => {
                const prefix = 'combined_' + summary.dataset.combinedTimeSummary + '_';
                const active = (name, empty) => {
                    const field = document.getElementById(prefix + name);
                    return !field || field.disabled ? 'not applied' : short(value(prefix + name) || empty);
                };
                summary.textContent = 'Required: ' + active('fixed_times', 'none') +
                    ' · Unavailable: ' + active('excluded_times', 'none') +
                    ' · Milestone baseline: ' + active('baseline_time', 'not specified');
            });
            timingEditors.forEach(editor => {
                const count = editor.rows.filter(row => row.dataset.timingActive === 'true').length;
                editor.element.querySelectorAll('[data-timing-summary]').forEach(summary => {
                    summary.textContent = count + ' requirement' + (count === 1 ? '' : 's');
                });
            });
        }

        function updateCalculationSummaries() {
            const field = id => document.getElementById(id);
            const value = id => String(field(id)?.value || '').trim();
            const short = text => text.length > 45 ? text.slice(0, 42) + '…' : text;
            const endpointSummary = prefix => {
                const endpoints = [];
                for (const [name, label] of [['recovery_t50', 'T50'], ['recovery_t90', 'T90']]) {
                    if (field(prefix + name)?.checked) endpoints.push(label);
                }
                if (value(prefix + 'recovery_tx_custom')) endpoints.push('Custom Tx: ' +
                    short(value(prefix + 'recovery_tx_custom')));
                if (value(prefix + 'recovery_absolute_thresholds')) endpoints.push('Absolute ' +
                    (value(prefix + 'recovery_absolute_direction') === 'increasing' ? '≥ ' : '≤ ') +
                    short(value(prefix + 'recovery_absolute_thresholds')));
                return endpoints.join(' · ') || 'None selected';
            };
            const advanced = ['Parameter draws: ' + (value('reference_draws') || 'not specified')];
            if (task.value === 'calibration') advanced.push('IVIVC uncertainty draws: ' +
                (value('cal_interval_draws') || 'not specified'));
            if (task.value === 'combined' && combinedIVIVC && combinedIVIVC.checked) {
                advanced.push('IVIVC uncertainty draws: ' + (value('combined_interval_draws') || 'not specified'));
                advanced.push(field('combined_random_initialization')?.checked ?
                    'Additional random starts: ' + (value('combined_random_starts') || 'not specified') :
                    'IVIVC starts: model-derived only');
            }
            advanced.push('Simulated studies: ' + (value('n_simulations') || 'not specified'),
                'Seed: ' + (value('random_seed') || 'not specified'));
            const summaries = {endpoints: endpointSummary(''), 'combined-endpoints': endpointSummary('combined_'),
                advanced: advanced.join(' · ')};
            root.querySelectorAll('[data-calculation-summary]').forEach(summary => {
                summary.textContent = summaries[summary.dataset.calculationSummary] || '';
            });
        }

        function clearErrors() {
            summary.replaceChildren();
            summary.hidden = true;
            root.querySelectorAll('[data-error-for]').forEach(container => {
                container.replaceChildren();
                container.hidden = true;
                const field = document.getElementById(container.dataset.errorFor);
                if (!field) return;
                field.setAttribute('aria-invalid', 'false');
                const describedBy = (field.getAttribute('aria-describedby') || '').split(/\s+/)
                    .filter(id => id && id !== container.id).join(' ');
                field.setAttribute('aria-describedby', describedBy);
            });
        }

        function showErrors(errors, context = {}) {
            clearErrors();
            const heading = document.createElement('h2');
            heading.textContent = context.heading || 'The request could not be completed';
            const list = document.createElement('ul');
            const fieldMessages = new Map();
            errors.forEach(error => {
                const item = document.createElement('li');
                const field = error.field_id && document.getElementById(error.field_id);
                if (field && !field.disabled) {
                    const link = document.createElement('a');
                    link.href = '#' + field.id;
                    link.textContent = error.message;
                    link.addEventListener('click', event => {
                        event.preventDefault();
                        showView('inputs');
                        let inactive = field.disabled || field.hidden || document.getElementById(field.id) !== field;
                        for (let ancestor = field.parentElement; ancestor && ancestor !== root; ancestor = ancestor.parentElement) {
                            if (ancestor.hidden) inactive = true;
                        }
                        if (inactive) {
                            requestStatus.textContent = 'That setting is no longer active. Check the current inputs again.';
                            requestStatus.dataset.state = 'notice';
                            focusTarget(summary);
                            return;
                        }
                        focusTarget(field);
                    });
                    item.append(link);
                    field.setAttribute('aria-invalid', 'true');
                    if (!fieldMessages.has(error.field_id)) fieldMessages.set(error.field_id, []);
                    fieldMessages.get(error.field_id).push(error.message);
                } else {
                    item.textContent = error.message;
                }
                list.append(item);
            });
            root.querySelectorAll('[data-error-for]').forEach(container => {
                const messages = fieldMessages.get(container.dataset.errorFor);
                if (!messages) return;
                container.textContent = messages.join(' ');
                container.hidden = false;
                const field = document.getElementById(container.dataset.errorFor);
                const ids = new Set((field.getAttribute('aria-describedby') || '').split(/\s+/).filter(Boolean));
                ids.add(container.id);
                field.setAttribute('aria-describedby', Array.from(ids).join(' '));
            });
            summary.append(heading, list);
            summary.hidden = false;
            showView('inputs');
            focusTarget(summary);
            requestStatus.textContent = context.status || 'Request failed. Earlier displayed results remain available.';
            requestStatus.dataset.state = 'error';
        }

        root.addEventListener('design-input-errors', event => {
            const context = event.detail || {};
            if (!Array.isArray(context.errors)) return;
            if (context.errors.length) showErrors(context.errors, context);
            else clearErrors();
        });
        root.addEventListener('design-inputs-updated', noteInputChange);

        root.querySelectorAll('[data-design-view]').forEach(button => {
            button.addEventListener('click', () => {
                navigationRevision++;
                activeSection = null;
                showView(button.dataset.designView);
                focusTarget(document.getElementById(button.dataset.designView === 'inputs' ?
                    'design-inputs-heading' : 'design-results-heading') ||
                    (button.dataset.designView === 'inputs' ? inputs : results));
            });
        });
        function navigateSection(button) {
            if (button.hidden || button.disabled) return;
            const target = document.getElementById(button.dataset.designSection);
            if (!target) return;
            navigationRevision++;
            showView(button.dataset.sectionView || 'inputs');
            activeSection = button.dataset.designSection;
            syncNavigation();
            focusTarget(target);
        }
        sectionButtons.forEach(button => button.addEventListener('click', () => navigateSection(button)));
        if (sectionSelect) sectionSelect.addEventListener('change', () => {
            const button = sectionButtons.find(candidate => !candidate.hidden &&
                candidate.dataset.designSection === sectionSelect.value);
            if (button) navigateSection(button);
        });
        root.addEventListener('click', event => {
            const link = event.target.closest('[data-combined-setup-link]');
            if (!link || !(link.closest('[data-combined-setup-overview]') || link.closest('[data-combined-setup-map]') ||
                    link.closest('[data-combined-workload-overview]')) || task.value !== 'combined') return;
            event.preventDefault();
            const active = id => {
                const target = document.getElementById(id);
                if (!target || !root.contains(target) || target.disabled) return null;
                for (let node = target; node && node !== root; node = node.parentElement) {
                    if (node.hidden && node !== inputs) return null;
                }
                return target;
            };
            const target = active(link.dataset.setupTarget) || active(link.dataset.setupFallback) || active(link.dataset.setupSection);
            if (!target) return;
            navigationRevision++;
            showView('inputs');
            activeSection = link.dataset.setupSection;
            syncNavigation();
            if (target.getAttribute('tabindex') === null && !/^(INPUT|SELECT|TEXTAREA|BUTTON|A|SUMMARY)$/.test(target.tagName)) {
                target.setAttribute('tabindex', '-1');
            }
            focusTarget(target);
        });
        content.addEventListener('click', event => {
            const link = event.target.closest('[data-design-result-link]');
            if (!link) return;
            const href = link.getAttribute('href');
            if (!href?.startsWith('#')) return;
            const target = document.getElementById(href.slice(1));
            if (!target || !content.contains(target)) return;
            event.preventDefault();
            navigationRevision++;
            focusTarget(target);
        });
        root.addEventListener('click', event => {
            const add = event.target.closest('[data-add-timing]');
            const remove = event.target.closest('[data-remove-timing]');
            if ((!add && !remove) || (add && add.disabled) || (remove && remove.disabled)) return;
            const editor = timingEditors.find(item => item.element === (add || remove).closest('[data-timing-editor]'));
            if (!editor || !timingAvailable(editor)) return;
            event.preventDefault();
            const row = add ? editor.rows.find(item => item.dataset.timingActive !== 'true') :
                editor.rows.find(item => item.dataset.timingRow === remove.dataset.removeTiming);
            if (!row) return;
            row.dataset.timingActive = add ? 'true' : 'false';
            syncInputs();
            noteInputChange();
            if (add) focusTarget(document.getElementById(editor.prefix + row.dataset.timingRow + '_kind'));
        });
        root.addEventListener('click', event => {
            const add = event.target.closest('[data-add-calibration-candidate]');
            const remove = event.target.closest('[data-remove-calibration-candidate]');
            if ((!add && !remove) || !calibrationAvailable() || (remove && remove.disabled)) return;
            event.preventDefault();
            const row = add ? calibrationCandidates.find(item => item.dataset.calibrationActive !== 'true') :
                calibrationCandidates.find(item => item.dataset.calibrationCandidate === remove.dataset.removeCalibrationCandidate);
            if (!row) return;
            row.dataset.calibrationActive = add ? 'true' : 'false';
            syncInputs();
            noteInputChange();
            if (add) focusTarget(document.getElementById('cal_candidate_' + row.dataset.calibrationCandidate + '_name'));
        });
        root.addEventListener('click', event => {
            const add = event.target.closest('[data-add-combined-candidate]');
            const remove = event.target.closest('[data-remove-combined-candidate]');
            if ((!add && !remove) || !combinedAvailable() || (remove && remove.disabled)) return;
            event.preventDefault();
            const row = add ? combinedCandidates.find(item => item.dataset.combinedActive !== 'true') :
                combinedCandidates.find(item => item.dataset.combinedCandidate === remove.dataset.removeCombinedCandidate);
            if (!row) return;
            row.dataset.combinedActive = add ? 'true' : 'false';
            if (add && document.getElementById('combined-named-designs')) document.getElementById('combined-named-designs').open = true;
            syncInputs();
            noteInputChange();
            if (add) focusTarget(document.getElementById('combined_candidate_' + row.dataset.combinedCandidate + '_name'));
        });
        root.addEventListener('click', event => {
            const button = event.target.closest('[data-copy-generated-candidate]');
            const preview = button && generationPreviews.find(item => item.content.contains(button));
            if (!preview || button.disabled || pending || generating || !preview.available() ||
                    preview.signature === null || signature() !== preview.signature) return;
            event.preventDefault();
            const schedules = copyableSchedules(preview, button.dataset.copyGeneratedCandidate);
            if (!schedules.length) return;
            let index = String(schedules[0].candidate_index);
            const systematic = preview.task === 'combined' && schedules[0].origin === 'systematic';
            const swept = preview.task === 'combined' && (schedules[0].is_sweep || systematic);
            if (swept) {
                if (sweepCopyProblem()) return;
                const original = combinedCandidates.find(row => row.dataset.combinedCandidate === index);
                const added = unusedCombinedCandidate();
                if ((!systematic && !original) || !added) return;
                const oldPrefix = preview.prefix + index + '_';
                index = added.dataset.combinedCandidate;
                const newPrefix = preview.prefix + index + '_';
                if (original) original.querySelectorAll('input, select, textarea').forEach(field => {
                    if (!field.name.startsWith(oldPrefix)) return;
                    const target = document.getElementById(newPrefix + field.name.slice(oldPrefix.length));
                    if (target) target.value = field.value;
                });
                const usedNames = new Set(combinedCandidates.filter(row => row.dataset.combinedActive === 'true')
                    .map(row => String(document.getElementById(preview.prefix + row.dataset.combinedCandidate + '_name').value).trim()));
                const parentName = systematic ? schedules[0].candidate_name : String(document.getElementById(oldPrefix + 'name').value).trim();
                let counter = 1, name;
                do {
                    const suffix = ' — copy ' + counter++;
                    name = Array.from(parentName).slice(0, 80 - suffix.length).join('') + suffix;
                } while (usedNames.has(name));
                document.getElementById(newPrefix + 'name').value = name;
                document.getElementById(newPrefix + 'replicate_combinations').value = 'corresponding';
                added.dataset.combinedActive = 'true';
                if (document.getElementById('combined-named-designs')) document.getElementById('combined-named-designs').open = true;
            }
            if (preview.task === 'combined' && schedules[0].replicate_counts) {
                for (const [side, count] of Object.entries(schedules[0].replicate_counts)) {
                    document.getElementById(preview.prefix + index + '_' + side + '_replicates').value = String(count);
                }
            }
            for (const schedule of schedules) {
                const prefix = preview.prefix + index + '_' + schedule.side + '_';
                document.getElementById(prefix + 'times').value = schedule.times.join(', ');
                document.getElementById(prefix + 'kind').value = 'manual';
                if (preview.task === 'combined') {
                    const constraints = document.getElementById('combined_' + schedule.side + '_constraints');
                    if (constraints) constraints.checked = true;
                }
            }
            syncInputs();
            preview.notice = (swept ? 'Added an editable candidate with this variant\'s replicate counts. The original sweep remains included. ' :
                'Copied times are now explicitly specified and can be edited. ') +
                (preview.task === 'combined' ? 'Their sampling constraints remain active. ' : '') + 'Calculate to assess them.';
            noteInputChange();
            focusTarget(document.getElementById(preview.prefix + index + '_' + schedules[0].side + '_times'));
        });
        generationPreviews.forEach(preview => {
            if (preview.toggle) preview.toggle.addEventListener('click', event => {
                event.preventDefault();
                if (preview.toggle.disabled || preview.signature === null) return;
                navigationRevision++;
                preview.visible = !preview.visible;
                syncButtons();
            });
            preview.button.addEventListener('click', async event => {
                event.preventDefault();
                if (preview.button.disabled || pending || generating || !preview.available()) return;
                const errors = preview.task === 'combined' ? combinedInputErrors(true) : [];
                if (errors.length) {
                    showErrors(errors, {heading: 'Check the candidate count choices before generating schedules.'});
                    return;
                }
                const data = new FormData(form);
                const submittedSignature = signature(data);
                const submittedRevision = draftRevision;
                const submittedNavigation = navigationRevision;
                generating = true;
                preview.busy = true;
                preview.notice = '';
                clearErrors();
                form.setAttribute('aria-busy', 'true');
                requestStatus.textContent = '';
                requestStatus.dataset.state = 'busy';
                setOperation('generation', true, 'Generating candidate times…');
                updateGenerationStatus();
                try {
                    const response = await fetch(preview.button.dataset.generationUrl, {
                        method: 'POST', body: data, headers: {'Accept': 'application/json'},
                    });
                    const payload = await response.json();
                    if (signature() !== submittedSignature) {
                        preview.notice = 'Inputs changed during generation; the submitted preview was not applied. Generate again for the current choices.';
                        requestStatus.textContent = preview.notice;
                        requestStatus.dataset.state = 'notice';
                        return;
                    }
                    if (!response.ok || payload.ok !== true) {
                        preview.notice = 'Generation failed. Earlier generated schedules and comparison results remain available.';
                        showErrors(Array.isArray(payload.errors) && payload.errors.length ? payload.errors :
                            [{message: 'Schedule generation could not be completed. Check the inputs and try again.'}], {
                                heading: 'Candidate schedules could not be generated', status: preview.notice,
                            });
                        return;
                    }
                    if (typeof payload.html !== 'string' || !Array.isArray(payload.schedules)) {
                        throw new Error('Invalid generation response.');
                    }
                    const returned = new Map();
                    for (const row of payload.schedules) {
                        if (!row || !['in_vitro', 'in_vivo'].includes(row.side) ||
                                !Array.isArray(row.times) || !row.times.length ||
                                row.times.some(time => typeof time !== 'number' || !Number.isFinite(time) || time < 0) ||
                                new Set(row.times).size !== row.times.length ||
                                !generatedSides(preview, row.candidate_index).includes(row.side)) {
                            throw new Error('Invalid generation response.');
                        }
                        const identity = generatedIdentity(preview, row);
                        const metadata = preview.task === 'combined' ? validateCombinedVariant(row) : 'legacy';
                        if (!returned.has(identity)) returned.set(identity, {
                            index: String(row.candidate_index), sides: new Set(), metadata,
                        });
                        const variant = returned.get(identity);
                        if (variant.index !== String(row.candidate_index) || variant.metadata !== metadata || variant.sides.has(row.side)) {
                            throw new Error('Inconsistent generated variant.');
                        }
                        variant.sides.add(row.side);
                    }
                    for (const variant of returned.values()) {
                        if (generatedSides(preview, variant.index).some(side => !variant.sides.has(side))) {
                            throw new Error('Incomplete generated candidate.');
                        }
                    }
                    // Server-rendered escaped markup stays separate from saved comparison results.
                    // Empty schedules retain diagnostics when no complete candidate can be copied.
                    preview.content.innerHTML = payload.html;
                    preview.schedules = payload.schedules;
                    preview.signature = submittedSignature;
                    preview.visible = true;
                    syncButtons();
                    requestStatus.textContent = payload.schedules.length ?
                        'Candidate schedules generated. Review the times before calculating a comparison.' :
                        'Generation diagnostics available. Review the constraints; no complete generated candidate is available to copy.';
                    requestStatus.dataset.state = 'success';
                    if (draftRevision === submittedRevision && navigationRevision === submittedNavigation) {
                        showView('inputs');
                        focusTarget(preview.content);
                    }
                } catch (error) {
                    preview.notice = signature() !== submittedSignature ?
                        'Inputs changed during generation; generate again for the current choices.' :
                        'Generation could not be completed. Check the connection and try again. Earlier previews and comparisons remain available.';
                    if (signature() === submittedSignature) showErrors([{message: preview.notice}], {
                        heading: 'Candidate schedules could not be generated', status: preview.notice,
                    });
                    else {
                        requestStatus.textContent = preview.notice;
                        requestStatus.dataset.state = 'notice';
                    }
                } finally {
                    generating = false;
                    preview.busy = false;
                    setOperation('generation', false);
                    form.setAttribute('aria-busy', 'false');
                    updateGenerationStatus();
                }
            });
        });
        task.addEventListener('change', () => {
            syncInputs();
            clearErrors();
            showView('inputs');
            // The task selector is associated with the form from above the
            // navigation bar, so its edits do not bubble through the form.
            noteInputChange();
        });
        source.addEventListener('change', syncInputs);
        root.addEventListener('click', event => {
            const button = event.target.closest('[data-apply-combined-starting-point]');
            if (!button || button.disabled || task.value !== 'combined') return;
            event.preventDefault();
            if (window.DesignCombinedStartingPoints?.apply(root, document, syncInputs)) {
                clearErrors();
                noteInputChange();
            }
        });
        form.addEventListener('input', event => {
            if (event.target.closest('[data-combined-starting-points]')) refreshStartingPoints();
            else noteInputChange();
        });
        form.addEventListener('change', event => {
            if (event.target.closest('[data-combined-starting-points]')) { refreshStartingPoints(); return; }
            syncInputs(); noteInputChange();
        });

        form.addEventListener('submit', async event => {
            event.preventDefault();
            if (pending || generating) return;
            // Native Enter submission may omit a submitter. The form has one
            // calculation action, shared by keyboard and button submission.
            if (event.submitter && event.submitter !== calculate) return;
            const comparisonName = {study: 'study', calibration: 'calibration', combined: 'combined study'}[task.value] || 'study';
            const context = {
                heading: 'The ' + comparisonName + ' comparison could not be completed',
                status: 'Calculation failed. Earlier displayed results remain available.',
            };
            if (!calculationAvailable()) {
                showErrors([task.value === 'combined' ? {
                    field_id: 'combined-assessments',
                    message: 'Choose curve recovery for an environment or an IVIVC assessment.',
                } : {message: 'Choose a supported analysis task.'}], context);
                return;
            }
            const errors = combinedInputErrors();
            if (errors.length) {
                showErrors(errors, context);
                return;
            }
            const data = new FormData(form);
            const submittedTask = task.value;
            const submittedSignature = signature(data);
            const submittedRevision = draftRevision;
            const submittedNavigation = navigationRevision;
            pending = true;
            syncButtons();
            form.setAttribute('aria-busy', 'true');
            clearErrors();
            requestStatus.textContent = '';
            requestStatus.dataset.state = 'busy';
            setOperation('calculation', true, 'Calculating ' + comparisonName + ' comparison…');
            try {
                const progress = window.DesignCalculationProgress;
                const liveProgress = submittedTask === 'combined' && progress?.supported();
                // Read the explicit attribute so named controls cannot shadow
                // the URL through HTMLFormElement's named-property lookup.
                const response = await fetch(form.getAttribute('action'), {
                    method: 'POST', body: data,
                    headers: {'Accept': liveProgress ? progress.mimetype + ', application/json' : 'application/json'},
                });
                const payload = liveProgress ? await progress.read(response, event => {
                    setOperation('calculation', true, progress.message(event));
                }) : await response.json();
                if (!response.ok || payload.ok !== true) {
                    showErrors(signature() !== submittedSignature ? [{
                        message: 'Submitted settings could not be calculated. Inputs changed during the request; check the current choices again.',
                    }] : Array.isArray(payload.errors) && payload.errors.length ? payload.errors :
                        [{message: 'The request could not be completed. Try again.'}], context);
                    return;
                }
                if (typeof payload.html !== 'string') throw new Error('Missing response HTML.');
                // Only this app's server-rendered, escaped template is inserted here.
                inspectionAction('dispose', content);
                plotAction('purge', content);
                content.innerHTML = payload.html;
                inspectionAction('initialize', content);
                plotAction('initialize', content);
                calculatedSignature = submittedSignature;
                calculatedTask = submittedTask;
                updateDraftStatus();
                const unchanged = signature() === submittedSignature;
                requestStatus.textContent = unchanged ?
                    comparisonName[0].toUpperCase() + comparisonName.slice(1) + ' comparison calculated.' :
                    'Submitted ' + comparisonName + ' comparison calculated. Inputs changed during the request; calculate again to assess the current choices.';
                requestStatus.dataset.state = 'success';
                if (unchanged && draftRevision === submittedRevision && navigationRevision === submittedNavigation) {
                    showView('results');
                    focusTarget(document.getElementById('design-results-heading') || content);
                }
            } catch (error) {
                showErrors([{message: 'The request could not be completed. Check the connection and try again.'}], context);
            } finally {
                pending = false;
                setOperation('calculation', false);
                syncButtons();
                form.setAttribute('aria-busy', 'false');
            }
        });

        syncInputs();
        showView('inputs');
        updateDraftStatus();
        syncButtons();
        measureChrome();
        if (typeof window !== 'undefined') {
            if (typeof window.ResizeObserver === 'function') {
                const observer = new window.ResizeObserver(measureChrome);
                if (navigation) observer.observe(navigation);
            }
            if (typeof window.addEventListener === 'function') window.addEventListener('resize', measureChrome);
        }
        root.dataset.ready = 'true';
    }

    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', initialize, {once: true});
    } else {
        initialize();
    }
})();
