/* Once-applied workflow choices; the ordinary Combined form remains authoritative. */
(function (root, factory) {
    'use strict';
    const api = factory();
    if (typeof module === 'object' && module.exports) module.exports = api;
    if (root) root.DesignCombinedStartingPoints = api;
})(typeof window === 'undefined' ? null : window, function () {
    'use strict';

    const recovery = {combined_recover_in_vitro: false, combined_recover_in_vivo: true, combined_ivivc: false};
    const systematic = {combined_sweep_enabled: true, combined_sweep_mode: 'matched'};
    const presets = [
        {id: 'new-in-vivo', label: 'Plan an in vivo study',
            description: 'Assess in vivo curve recovery for a new study using a systematic comparison of time-point and replicate counts.',
            fields: {...recovery, ...systematic, combined_in_vivo_mode: 'prospective'}},
        {id: 'extend-in-vivo', label: 'Add measurements to an ongoing study',
            description: 'Retain completed in vivo observations and compare additional sampling times and replicate counts. Review how the retained data should inform expected behavior.',
            fields: {...recovery, ...systematic, combined_in_vivo_mode: 'additions'}},
        {id: 'calibration', label: 'Compare IVIVC calibration plans',
            description: 'Assess the IVIVC relationship using new in vivo calibration measurements and retained in vitro observations. Independent target assessment starts off. Adjust either study mode afterward if needed.',
            fields: {...systematic, combined_recover_in_vitro: false, combined_recover_in_vivo: false,
                combined_ivivc: true, combined_relationship: true, combined_assess_target: false,
                combined_in_vitro_mode: 'fixed', combined_in_vivo_mode: 'prospective'}},
        {id: 'balance-effort', label: 'Balance in vitro and in vivo effort',
            description: 'Assess curve recovery for new studies in both environments using independent time-point and replicate-count grids. IVIVC assessment can be added afterward.',
            fields: {...recovery, combined_recover_in_vitro: true, combined_in_vitro_mode: 'prospective',
                combined_in_vivo_mode: 'prospective', combined_sweep_enabled: true, combined_sweep_mode: 'independent'}},
        {id: 'retained-only', label: 'Assess existing measurements',
            description: 'Assess retained in vivo observations without new measurements. Set both environments to retained-only and turn off the systematic sweep. Enable a named baseline row if none is active; further assessments can be added afterward.',
            fields: {...recovery, combined_in_vitro_mode: 'fixed', combined_in_vivo_mode: 'fixed',
                combined_sweep_enabled: false}, baseline: true},
    ];
    const states = new WeakMap();

    function elements(root, document) {
        const panel = root.querySelector('[data-combined-starting-points]');
        if (!panel) return null;
        const node = id => {
            const field = document.getElementById(id);
            return field && root.contains(field) ? field : null;
        };
        const select = node('combined-starting-point');
        const button = panel.querySelector('[data-apply-combined-starting-point]');
        const description = panel.querySelector('[data-combined-starting-point-description]');
        const status = panel.querySelector('[data-combined-starting-point-status]');
        if (!select || !button || !description || !status) return null;
        let state = states.get(panel);
        if (!state) {
            for (const preset of presets) {
                const option = document.createElement('option');
                option.value = preset.id; option.textContent = preset.label; select.append(option);
            }
            state = {applied: null}; states.set(panel, state);
        }
        return {panel, node, select, button, description, status, state};
    }

    const rows = root => Array.from(root.querySelectorAll('[data-combined-candidate]'));
    function fingerprint(root, ui, preset) {
        const values = Object.entries(preset.fields).map(([id, value]) => {
            const field = ui.node(id);
            return [id, !field ? null : typeof value === 'boolean' ? Boolean(field.checked) : field.value];
        });
        if (preset.baseline) values.push(['named_baseline', rows(root).some(row => row.dataset.combinedActive === 'true')]);
        return JSON.stringify(values);
    }

    function refresh(root, document) {
        const ui = elements(root, document);
        if (!ui) return;
        const active = ui.node('task')?.value === 'combined';
        ui.panel.hidden = !active;
        if (!active) return;
        const preset = presets.find(item => item.id === ui.select.value);
        const supported = preset && Object.keys(preset.fields).every(id => ui.node(id)) &&
            (!preset.baseline || rows(root).length > 0);
        ui.button.disabled = !supported;
        const description = preset ? preset.description + (supported ? '' : ' The required controls are unavailable on this page.') :
            'Choose a starting point to preview its changes, then select Apply starting point.';
        if (ui.description.textContent !== description) ui.description.textContent = description;
        const applied = ui.state.applied;
        const status = !applied ? 'Current setup: Custom; no starting point applied.' :
            fingerprint(root, ui, applied.preset) === applied.fingerprint ? 'Current setup: ' + applied.preset.label + '.' :
                'Current setup: Customized from ' + applied.preset.label + '.';
        if (ui.status.textContent !== status) ui.status.textContent = status;
    }

    function apply(root, document, synchronize) {
        const ui = elements(root, document);
        if (!ui || ui.node('task')?.value !== 'combined' || typeof synchronize !== 'function') return false;
        const preset = presets.find(item => item.id === ui.select.value);
        const candidates = rows(root);
        // Check the whole target set before changing any field. Disabled
        // controls are included because this operation can activate them.
        if (!preset || !Object.keys(preset.fields).every(id => ui.node(id)) ||
                (preset.baseline && !candidates.length)) return false;
        for (const [id, value] of Object.entries(preset.fields)) {
            const field = ui.node(id);
            if (typeof value === 'boolean') field.checked = value;
            else field.value = value;
        }
        if (preset.baseline && !candidates.some(row => row.dataset.combinedActive === 'true')) {
            candidates[0].dataset.combinedActive = 'true';
        }
        synchronize();
        ui.state.applied = {preset, fingerprint: fingerprint(root, ui, preset)};
        refresh(root, document);
        return true;
    }

    return Object.freeze({refresh, apply});
});
