/* Run the real uncertainty-input controls without browser dependencies. */
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const source = fs.readFileSync(path.join(__dirname, '../static/js/uncertainty-inputs.js'), 'utf8');
function fixture() {
    const elements = {}, events = {}, groups = [];
    function control(id, value = '') {
        const item = {id, value, disabled: false, required: false, message: '',
            setCustomValidity(message) { this.message = message; }};
        elements[id] = item;
        return item;
    }
    function row(field, controls) {
        return {hidden: false, getAttribute: () => field, querySelectorAll: () => controls};
    }
    for (const prefix of ['in_vitro', 'in_vivo', 'prediction']) {
        control(prefix + '_uncertainty_mode', 'none');
        const rows = [row('kind', [control(prefix + '_response_kind', 'individual')]),
            row('constant', [control(prefix + '_uncertainty_value')]),
            row('column', [control(prefix + '_uncertainty_column')]),
            row('count_source', [control(prefix + '_replicate_source', 'none')]),
            row('count_value', [control(prefix + '_replicate_value')]),
            row('counts', [control(prefix + '_replicate_column')])];
        groups.push({getAttribute: () => prefix, querySelectorAll: () => rows, querySelector: () => null});
    }
    const future = control('future_uncertainty_mode', 'none');
    const options = {prediction: {}, calibration: {}};
    future.querySelector = selector => options[selector.includes('prediction') ? 'prediction' : 'calibration'];
    const futureRows = [row('kind', [control('future_response_kind', 'individual')]),
        row('value', [control('future_uncertainty_value')]),
        row('minimum', [control('future_minimum_sd', '.001')]),
        row('count', [control('future_replicate_count')])];
    elements['future-uncertainty-group'] = {querySelectorAll: () => futureRows};
    control('uncertainty_independence_confirmed');
    elements['uncertainty-independence-row'] = {hidden: false};
    elements['uncertainty-options'] = {open: false};
    elements.prediction_file = {files: [{}]};
    const state = {approaches: [{value: 'approach2'}], logResponse: false};
    const form = {
        querySelectorAll: selector => selector === '[data-uncertainty-prefix]' ? groups : state.approaches,
        querySelector: () => state.logResponse ? {} : null,
        addEventListener(name, handler) { events[name] = handler; },
    };
    elements['upload-form'] = form;
    const context = {document: {readyState: 'complete', getElementById: id => elements[id]},
        window: {addEventListener() {}}};
    vm.runInNewContext(source, context);
    return {elements, options, state, futureRows, update: events.change, submit: events.submit};
}
let cases = 0;
function check(name, run) {
    run(fixture());
    cases += 1;
}

check('default state preserves optional input behavior', h => {
    assert.equal(h.elements.uncertainty_independence_confirmed.disabled, true);
    assert.equal(h.elements.uncertainty_independence_confirmed.required, false);
    assert.equal(h.elements.future_uncertainty_value.disabled, true);
    assert.ok(h.futureRows.every(item => item.hidden));
    assert.equal(h.options.prediction.disabled, true);
    assert.equal(h.options.calibration.disabled, true);
});
check('future constant alone requires confirmation and both constant controls', h => {
    h.elements.future_uncertainty_mode.value = 'constant';
    h.elements.future_uncertainty_value.value = '.03';
    h.update();
    assert.ok(h.futureRows.slice(0, 2).every(item => !item.hidden));
    assert.ok(h.futureRows.slice(2).every(item => item.hidden));
    assert.equal(h.elements.future_uncertainty_value.required, true);
    assert.equal(h.elements.future_response_kind.disabled, false);
    assert.equal(h.elements.uncertainty_independence_confirmed.required, true);
    assert.equal(h.elements.uncertainty_independence_confirmed.disabled, false);
    assert.equal(h.elements.future_uncertainty_mode.message, '');
});
for (const value of ['0', '-.03', 'Infinity']) {
    check('invalid future SD/SEM ' + value, h => {
        h.elements.future_uncertainty_mode.value = 'constant';
        h.elements.future_uncertainty_value.value = value;
        h.update();
        assert.match(h.elements.future_uncertainty_value.message, /greater than zero/);
    });
}
check('future measurements require a prediction dataset', h => {
    h.elements.future_uncertainty_mode.value = 'constant';
    h.elements.prediction_file.files = [];
    h.update();
    assert.match(h.elements.future_uncertainty_mode.message, /Upload a prediction dataset/);
});
check('future-only requests require Approach 2 alone', h => {
    h.elements.future_uncertainty_mode.value = 'constant';
    h.state.approaches = [{value: 'approach1'}, {value: 'approach2'}];
    h.update();
    assert.match(h.elements.future_uncertainty_mode.message, /Approach 2 alone/);
});
check('future-only requests reject log-response scaling', h => {
    h.elements.future_uncertainty_mode.value = 'constant';
    h.state.logResponse = true;
    h.update();
    assert.match(h.elements.future_uncertainty_mode.message, /Log10 response/);
});
for (const [mode, prefix] of [['prediction', 'prediction'], ['calibration', 'in_vivo']]) {
    check(mode + ' reuse requires its source uncertainty', h => {
        h.elements.future_uncertainty_mode.value = mode;
        h.update();
        assert.equal(h.options[mode].disabled, true);
        assert.match(h.elements.future_uncertainty_mode.message, /before reusing/);
        h.elements[prefix + '_uncertainty_mode'].value = 'constant';
        h.elements[prefix + '_uncertainty_value'].value = '.02';
        h.update();
        assert.equal(h.options[mode].disabled, false);
        assert.equal(h.elements.future_uncertainty_mode.message, '');
        assert.equal(h.elements.future_response_kind.disabled, true);
        assert.equal(h.elements.future_uncertainty_value.required, false);
    });
}
check('turning future variability off clears stale validity', h => {
    h.elements.future_uncertainty_mode.value = 'constant';
    h.elements.future_uncertainty_value.value = '-1';
    h.update();
    h.elements.future_uncertainty_mode.value = 'none';
    h.update();
    assert.equal(h.elements.future_uncertainty_value.message, '');
    assert.equal(h.elements.future_uncertainty_value.disabled, true);
    assert.equal(h.elements.uncertainty_independence_confirmed.required, false);
});
check('existing column and mean controls remain active without future variability', h => {
    h.elements.prediction_uncertainty_mode.value = 'column';
    h.elements.prediction_response_kind.value = 'mean';
    h.elements.prediction_replicate_source.value = 'column';
    h.update();
    assert.equal(h.elements.prediction_uncertainty_column.required, true);
    assert.equal(h.elements.prediction_replicate_column.disabled, false);
    assert.equal(h.elements.prediction_replicate_column.required, true);
    assert.equal(h.elements.uncertainty_independence_confirmed.required, true);
    assert.equal(h.elements.future_uncertainty_mode.message, '');
});
check('mean CV requires counts and keeps entered values across interpretation changes', h => {
    h.elements.in_vitro_uncertainty_mode.value = 'constant';
    h.elements.in_vitro_response_kind.value = 'mean_cv';
    h.elements.in_vitro_uncertainty_value.value = '.1';
    h.update();
    assert.equal(h.elements.in_vitro_replicate_source.value, 'constant');
    assert.equal(h.elements.in_vitro_replicate_value.required, true);
    assert.equal(h.elements.in_vitro_replicate_column.disabled, true);
    h.elements.in_vitro_replicate_value.value = '4';
    h.elements.in_vitro_response_kind.value = 'individual_cv';
    h.update();
    assert.equal(h.elements.in_vitro_replicate_value.disabled, true);
    assert.equal(h.elements.in_vitro_uncertainty_value.value, '.1');
    h.elements.in_vitro_response_kind.value = 'mean_sd';
    h.update();
    assert.equal(h.elements.in_vitro_replicate_value.value, '4');
    assert.equal(h.elements.in_vitro_replicate_value.disabled, false);
});
check('future CV requires a floor and mean count but retains inactive values', h => {
    h.elements.future_uncertainty_mode.value = 'cv';
    h.elements.future_uncertainty_value.value = '.1';
    h.update();
    assert.equal(h.elements.future_minimum_sd.disabled, false);
    assert.equal(h.elements.future_minimum_sd.required, true);
    assert.equal(h.elements.future_replicate_count.disabled, true);
    h.elements.future_response_kind.value = 'mean';
    h.update();
    assert.equal(h.elements.future_replicate_count.required, true);
    h.elements.future_replicate_count.value = '9';
    h.elements.future_uncertainty_mode.value = 'constant';
    h.update();
    assert.equal(h.elements.future_minimum_sd.disabled, true);
    assert.equal(h.elements.future_replicate_count.disabled, true);
    h.elements.future_uncertainty_mode.value = 'cv';
    h.update();
    assert.equal(h.elements.future_replicate_count.value, '9');
    assert.equal(h.elements.future_uncertainty_value.value, '.1');
});
check('future CV validates nonnegative inputs and positive integer mean counts', h => {
    h.elements.future_uncertainty_mode.value = 'cv';
    h.elements.future_response_kind.value = 'mean';
    h.elements.future_uncertainty_value.value = '-.1';
    h.elements.future_replicate_count.value = '2.5';
    h.update();
    assert.notEqual(h.elements.future_uncertainty_value.message, '');
    assert.notEqual(h.elements.future_replicate_count.message, '');
    h.elements.future_uncertainty_value.value = '0';
    h.elements.future_replicate_count.value = '4';
    h.update();
    assert.equal(h.elements.future_uncertainty_value.message, '');
    assert.equal(h.elements.future_replicate_count.message, '');
    h.elements.future_minimum_sd.value = '0';
    h.update();
    assert.notEqual(h.elements.future_uncertainty_value.message, '');
    h.elements.future_uncertainty_mode.value = 'none';
    h.update();
    assert.equal(h.elements.future_uncertainty_value.message, '');
    assert.equal(h.elements.future_replicate_count.disabled, true);
});
check('submit refresh opens uncertainty details when future inputs are active', h => {
    h.elements.future_uncertainty_mode.value = 'constant';
    h.submit();
    assert.equal(h.elements['uncertainty-options'].open, true);
});
console.log(`PASS ${cases} future-input control cases`);
