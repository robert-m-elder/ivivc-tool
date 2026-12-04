/* Selection and controller checks use the actual editor functions, without a browser dependency. */
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const source = fs.readFileSync(path.join(__dirname, '../static/js/index.js'), 'utf8');
const editor = source.slice(source.indexOf('function updateApproachModelState('),
                            source.indexOf('function updateCrossValidationSettingState('));
const context = vm.createContext({});
vm.runInContext(editor, context);
const labels = {exponential: 'Exponential', exponential_normalized: 'Exponential (Normalized)',
                stretched_exponential: 'Stretched Exponential'};
const row = (vitro, vivo) => ({in_vitro_model: vitro, in_vivo_model: vivo});
const summarize = (checked, rows, enabled = true) =>
    JSON.parse(JSON.stringify(context.summarizeApproach2Pairs(checked, rows, labels, enabled)));

let state = summarize(['approach2:exponential', 'approach1:linear'], []);
assert.deepEqual(state.pairs.map(pair => pair.key), ['approach2:exponential']);
state = summarize([], [row('exponential', 'stretched_exponential')]);
assert.deepEqual(state.pairs.map(pair => pair.key), ['approach2:exponential|stretched_exponential']);
assert.equal(state.errors.length, 0); // Additional rows alone are a valid Approach 2 selection.
state = summarize(['approach2:exponential'], [row('exponential', 'exponential'),
    row('exponential', 'stretched_exponential'), row('stretched_exponential', 'exponential'),
    row('exponential', 'stretched_exponential'), row('exponential_normalized', 'exponential')]);
assert.deepEqual(state.pairs.map(pair => pair.key), [
    'approach2:exponential', 'approach2:exponential|stretched_exponential',
    'approach2:stretched_exponential|exponential', 'approach2:exponential_normalized|exponential',
]);
assert.equal(state.additional, 3);
assert.equal(state.duplicates, 2);
assert.equal(state.errors.length, 0);
assert.equal(state.rowStates[0].message, 'This pair is already selected and will be evaluated once.');
state = summarize([], [row('', ''), row('exponential', ''), row('unknown', 'exponential')]);
assert.equal(state.attention, 3);
assert.deepEqual(state.errors.map(error => error.targetId), [
    'approach2-pair-1-in-vitro', 'approach2-pair-1-in-vivo',
    'approach2-pair-2-in-vivo', 'approach2-pair-3-in-vitro',
]);
assert(state.errors[3].message.includes('"unknown" is unavailable'));
state = summarize(['approach2:exponential'], [row('', ''), row('unknown', 'exponential')], false);
assert.deepEqual(state.pairs, []);
assert.deepEqual(state.errors, []);

// A small DOM fixture exercises the controller, cloning, labels, focus and disabled controls.
// It intentionally does not claim layout, native keyboard or real FormData verification.
let activeElement;
function node() {
    return {attrs: {}, dataset: {}, children: [], hidden: false, disabled: false,
        setAttribute(name, value) { this.attrs[name] = String(value); },
        getAttribute(name) { return this.attrs[name] ?? null; },
        hasAttribute(name) { return Object.hasOwn(this.attrs, name); },
        removeAttribute(name) { delete this.attrs[name]; },
        appendChild(child) { this.children.push(child); },
        replaceChildren() { this.children = []; },
        addEventListener(name, callback) { (this.events ||= {})[name] = callback; },
        focus() { activeElement = this; }};
}
const optionNodes = Object.entries(labels).map(([value, label]) => {
    const option = node();
    option.value = value;
    option.setAttribute('data-model-label', label);
    return option;
});
const container = node(), details = node(), addButton = node(), preview = node(), previewTable = node();
preview.closest = () => previewTable;
const approach2 = Object.assign(node(), {value: 'approach2', checked: true});
const checkbox = Object.assign(node(), {value: 'approach2:exponential', checked: true});
const approach1Checkbox = Object.assign(node(), {value: 'approach1:linear', checked: true});
const checkboxes = [checkbox, approach1Checkbox];
function makeRow(vitro = '', vivo = '') {
    const item = node(), heading = node(), message = node(), remove = node();
    const controls = ['in_vitro', 'in_vivo'].map((environment, index) => {
        const control = Object.assign(node(), {value: [vitro, vivo][index],
            id: 'approach2-pair-template-' + environment.replace('_', '-')});
        control.dataset.pairEnvironment = environment;
        control.querySelectorAll = () => optionNodes;
        return control;
    });
    const controlLabels = controls.map(control => ({htmlFor: control.id}));
    item.controls = controls;
    item.controlLabels = controlLabels;
    item.message = message;
    item.removeButton = remove;
    item.querySelector = selector => {
        if (selector === '[data-pair-heading]') return heading;
        if (selector === '[data-pair-message]') return message;
        if (selector === '[data-remove-model-pair]') return remove;
        if (selector.startsWith('label[for=')) return controlLabels.find(label => selector.includes('"' + label.htmlFor + '"'));
        if (selector === '[data-pair-environment]') return controls[0];
        return controls.find(control => selector.includes('"' + control.dataset.pairEnvironment + '"'));
    };
    item.querySelectorAll = selector => selector === '.field-error' ? [] : controls;
    item.remove = () => { container.children.splice(container.children.indexOf(item), 1); };
    item.cloneNode = () => makeRow();
    remove.closest = selector => selector === '[data-model-pair-row]' ? item : remove;
    return item;
}
const templateRow = makeRow();
const template = {content: {querySelector: selector => selector === '[data-model-pair-row]'
    ? templateRow : templateRow.controls[0]}};
const elements = {'approach2-pair-template': template, 'approach2-pair-rows': container,
    'approach2-additional-pairs': details, 'add-approach2-pair': addButton,
    'approach2-pair-count': node(), 'approach2-pair-preview': preview,
    'approach2-pair-preview-status': node(), 'approach2-models': node()};
context.document = {
    getElementById: id => elements[id],
    querySelector: () => approach2,
    querySelectorAll: selector => selector.includes('[data-model-pair-row]') ? container.children
        : selector.includes(':checked') ? checkboxes.filter(control => control.checked) : checkboxes,
    createElement: node,
};
context.announceFormStatus = () => {};
function wrap(element) {
    return {
        val: () => element.value,
        prop(name, value) { if (value === undefined) return element[name]; element[name] = value; return this; },
        attr(name, value) { element.setAttribute(name, value); return this; },
        closest() { return {toggleClass() {}}; },
    };
}
context.$ = selector => typeof selector === 'object' ? wrap(selector)
    : selector === 'input[name="models"]' ? {each(callback) { checkboxes.forEach(control => callback.call(control)); }}
    : wrap(elements[selector.slice(1)]);

context.initializeApproach2PairEditor();
assert.equal(preview.children[0].dataset.pairKey, 'approach2:exponential');
addButton.events.click();
assert.equal(container.children.length, 1);
let first = container.children[0];
assert.equal(first.controls[0].id, 'approach2-pair-1-in-vitro');
assert.equal(first.controlLabels[1].htmlFor, first.controls[1].id);
assert.equal(activeElement, first.controls[0]);
assert.equal(details.open, true);
first.controls[0].value = 'exponential';
first.controls[1].value = 'stretched_exponential';
container.events.change();
assert.equal(preview.children.length, 2);
details.open = false;
container.events.change();
assert.equal(details.open, false); // Updating the preview does not force the editor open.
assert.equal(first.controls[1].value, 'stretched_exponential');
addButton.events.click();
const second = container.children[1];
assert.equal(second.controls[0].id, 'approach2-pair-2-in-vitro');
second.controls[0].value = 'exponential';
second.controls[1].value = 'stretched_exponential';
container.events.change();
assert.equal(preview.children.length, 2);
assert(second.message.textContent.includes('evaluated once'));

approach2.checked = false;
context.updateApproachModelState(wrap(approach2));
assert.equal(checkbox.checked, true);
assert.equal(checkbox.disabled, true);
assert(container.children.every(item => item.controls.every(control => control.disabled)));
assert.equal(addButton.disabled, true);
assert.equal(preview.children.length, 0);
assert.equal(first.controls[1].value, 'stretched_exponential');
assert.deepEqual(checkboxes.filter(control => control.checked && !control.disabled).map(control => control.value),
                 ['approach1:linear']);
approach2.checked = true;
context.updateApproachModelState(wrap(approach2));
assert.equal(checkbox.checked, true);
assert.equal(checkbox.disabled, false);
assert.equal(first.controls[1].disabled, false);
assert.equal(preview.children.length, 2);

function errorSummary(targets) {
    const summary = node();
    summary.items = targets.map(target => {
        const link = node();
        link.setAttribute('href', target);
        link.closest = () => ({remove() { summary.items.splice(summary.items.indexOf(link), 1); }});
        return link;
    });
    summary.querySelectorAll = () => summary.items.slice();
    summary.querySelector = () => summary.items[0];
    return summary;
}
// Removing row 1 renumbers row 2: its old error link must not target a missing/wrong field.
const summary = errorSummary(['#approach2-pair-2-in-vivo', '#file']);
elements['form-error-summary'] = summary;
container.events.click({target: first.removeButton});
assert.deepEqual(summary.items.map(link => link.getAttribute('href')), ['#file']);
assert.equal(summary.hidden, false);
assert.equal(container.children.length, 1);
assert.equal(activeElement, second.controls[0]);
assert.equal(second.controls[0].id, 'approach2-pair-1-in-vitro');
assert.equal(second.controlLabels[0].htmlFor, second.controls[0].id);
assert.equal(second.message.id, 'approach2-pair-1-message');
elements['form-error-summary'] = errorSummary(['#approach2-models']);
checkbox.events.change();
assert.equal(elements['form-error-summary'].hidden, true);
context.removeApproach2Pair(second);
assert.equal(activeElement, addButton);
assert.equal(container.children.length, 0);
assert.equal(preview.children.length, 1);

// Exercise the real submit validator: each enabled parametric approach needs its own selection.
vm.runInContext(source.slice(source.indexOf('function collectFormErrors('),
                             source.indexOf('$(document).ready(')), context);
let selectedApproaches = ['approach2'];
const priorJQuery = context.$;
context.$ = selector => {
    if (selector === 'input[name="approaches"]:checked') {
        return {map(callback) { return {get() { return selectedApproaches.map(value => callback.call({value})); }}; }};
    }
    if (selector === 'input[name="models"]:checked:not(:disabled)') {
        return {filter(callback) { return checkboxes.filter(control =>
            control.checked && !control.disabled && callback.call(control)); }};
    }
    if (selector === 'input[name="metrics"]:checked') return {length: 1};
    if (selector === '#file' || selector === '#prediction_file') return [{files: []}];
    return priorJQuery(selector);
};
checkbox.checked = false;
approach1Checkbox.checked = false;
context.addApproach2Pair();
const onlyPair = container.children[0];
onlyPair.controls[0].value = 'exponential';
onlyPair.controls[1].value = 'stretched_exponential';
assert.equal(context.collectFormErrors({elements: []}).length, 0);
selectedApproaches = ['approach1', 'approach2'];
assert.equal(context.collectFormErrors({elements: []})[0].targetId, 'approach1-models');
approach1Checkbox.checked = true;
assert.equal(context.collectFormErrors({elements: []}).length, 0);
context.removeApproach2Pair(onlyPair);
assert.equal(context.collectFormErrors({elements: []})[0].targetId, 'approach2-models');
context.addApproach2Pair();
assert.deepEqual(Array.from(context.collectFormErrors({elements: []}), error => error.targetId),
                 ['approach2-pair-1-in-vitro', 'approach2-pair-1-in-vivo']);
approach2.checked = false;
selectedApproaches = ['approach3'];
assert.equal(context.collectFormErrors({elements: []}).length, 0);
console.log('PASS pair identity, row controls/focus, inactive state and per-approach submission validation');
