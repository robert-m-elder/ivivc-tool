'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');
const source = fs.readFileSync(path.join(__dirname, '../static/js/design-model-equations.js'), 'utf8');
const settle = () => new Promise(resolve => setImmediate(resolve));

function fixture({missing = false, convert, startup} = {}) {
    class Element {
        constructor(attributes = {}, text = '') {
            this.nodeType = 1; this.attributes = attributes; this.children = [];
            this.parentElement = null; this.listeners = {}; this.hidden = false; this._text = text;
        }
        get id() { return this.attributes.id || ''; }
        get isConnected() {
            for (let node = this; node; node = node.parentElement) if (node === root) return true;
            return false;
        }
        get textContent() { return this._text + this.children.map(child => child.textContent).join(''); }
        set textContent(value) {
            this.children.forEach(child => { child.parentElement = null; });
            this._text = String(value); this.children = [];
        }
        get innerHTML() { throw new Error('Equation text must not be interpreted as HTML.'); }
        set innerHTML(value) { throw new Error('Equation text must not be interpreted as HTML.'); }
        matches(selector) { return Object.hasOwn(this.attributes, selector.slice(1, -1)); }
        appendChild(child) { child.parentElement = this; this.children.push(child); return child; }
        replaceChildren(...children) { this.textContent = ''; children.forEach(child => this.appendChild(child)); }
        replaceWith(element) {
            const parent = this.parentElement;
            if (!parent) return;
            parent.children[parent.children.indexOf(this)] = element;
            element.parentElement = parent; this.parentElement = null;
        }
        remove() {
            const parent = this.parentElement;
            if (parent) parent.children.splice(parent.children.indexOf(this), 1);
            this.parentElement = null;
        }
        querySelectorAll(selector) {
            return this.children.flatMap(child => [...(child.matches(selector) ? [child] : []), ...child.querySelectorAll(selector)]);
        }
        addEventListener(type, listener) { (this.listeners[type] ||= new Set()).add(listener); }
        removeEventListener(type, listener) { this.listeners[type]?.delete(listener); }
        load() { for (const listener of this.listeners.load || []) listener({target: this}); }
    }
    const root = new Element(), head = root.appendChild(new Element());
    const body = root.appendChild(new Element());
    const script = head.appendChild(new Element({id: 'design-mathjax-script'}));
    const block = body.appendChild(new Element({'data-design-model-equations': ''}));
    const equation = block.appendChild(new Element({'data-design-model-equation': ''}, 'y = a e^{b x}'));
    equation.hidden = true;
    const fallback = block.appendChild(new Element({'data-design-model-fallback': ''}, 'y = a * exp(b * x)'));
    const calls = [];
    const mathjax = {
        startup: startup ? {promise: startup} : {},
        tex2chtmlPromise(tex, options) {
            calls.push({tex, options});
            return convert ? convert(tex, options, Element) : Promise.resolve(new Element({}, 'formatted ' + tex));
        },
        chtmlStylesheet: () => new Element({id: 'MJX-CHTML-styles'}, 'styles'),
    };
    const window = missing ? {} : {MathJax: mathjax};
    const document = {head, getElementById: id => root.querySelectorAll('[id]').find(node => node.id === id) || null};
    vm.runInNewContext(source, {window, document});
    return {root, body, block, equation, fallback, script, document, window, mathjax, calls, Element,
        api: window.DesignModelEquations,
        addEquation(tex = 'y = m x + c') {
            const element = block.appendChild(new Element({'data-design-model-equation': ''}, tex));
            element.hidden = true; return element;
        },
        addBlock(tex = 'y = m x + c') {
            const added = body.appendChild(new Element({'data-design-model-equations': ''}));
            const element = added.appendChild(new Element({'data-design-model-equation': ''}, tex));
            element.hidden = true;
            const fallback = added.appendChild(new Element({'data-design-model-fallback': ''}, 'readable equation'));
            return {block: added, equation: element, fallback};
        },
    };
}

test('equations render once from raw TeX while names and definitions remain a safe fallback', async () => {
    const f = fixture();
    await Promise.all([f.api.initialize(f.root), f.api.initialize(f.block)]);
    assert.equal(f.calls.length, 1);
    assert.equal(f.calls[0].tex, 'y = a e^{b x}');
    assert.equal(f.calls[0].options.display, true);
    assert.equal(f.equation.hidden, false); assert.equal(f.fallback.hidden, true);
    assert.equal(f.equation.textContent, 'formatted y = a e^{b x}');
    assert.equal(f.document.getElementById('MJX-CHTML-styles').textContent, 'styles');
    assert.equal(f.script.listeners.load.size, 0);
});

test('a blocked library preserves readable definitions and a later load renders the same result', async () => {
    const f = fixture({missing: true});
    await f.api.initialize(f.root);
    assert.equal(f.calls.length, 0); assert.equal(f.equation.hidden, true); assert.equal(f.fallback.hidden, false);
    assert.equal(f.fallback.textContent, 'y = a * exp(b * x)');
    f.window.MathJax = f.mathjax;
    f.script.load(); await settle();
    assert.equal(f.calls.length, 1);
    assert.equal(f.equation.hidden, false); assert.equal(f.fallback.hidden, true);
    assert.equal(f.script.listeners.load.size, 0);
});

test('rendering waits for MathJax startup and refreshes shared symbol styles for replacement results', async () => {
    let ready;
    const f = fixture({startup: new Promise(resolve => { ready = resolve; })});
    const pending = f.api.initialize(f.root);
    await settle(); assert.equal(f.calls.length, 0);
    ready(); await pending;
    const firstStyle = f.document.getElementById('MJX-CHTML-styles');
    const added = f.addBlock('y = \\sqrt{x}');
    await f.api.initialize(added.block);
    assert.equal(f.calls.length, 2);
    assert.notEqual(f.document.getElementById('MJX-CHTML-styles'), firstStyle);
    assert.equal(f.root.querySelectorAll('[id]').filter(node => node.id === 'MJX-CHTML-styles').length, 1);
});

test('a failed equation keeps the entire block readable and cannot poison subsequent rendering', async () => {
    const f = fixture({convert: (tex, options, Element) => tex.includes('bad') ? Promise.reject(new Error('bad expression')) :
        Promise.resolve(new Element({}, 'formatted ' + tex))});
    const second = f.addEquation('bad expression');
    await f.api.initialize(f.root);
    assert.equal(f.equation.hidden, true); assert.equal(second.hidden, true);
    assert.equal(f.fallback.hidden, false);
    assert.equal(f.equation.textContent, 'y = a e^{b x}', 'Partial conversion must not mutate the saved expression.');
    const replacement = f.addBlock('y = x');
    await f.api.initialize(replacement.block);
    assert.equal(replacement.equation.hidden, false);
    assert.equal(replacement.fallback.hidden, true);
});

test('disposed in-flight conversions cannot mutate replacement results and conversions remain serialized', async () => {
    let finish;
    let active = 0, maximum = 0;
    const f = fixture({convert: (tex, options, Element) => {
        active++; maximum = Math.max(maximum, active);
        if (!finish) return new Promise(resolve => {finish = () => {active--; resolve(new Element({}, 'obsolete'));};});
        active--; return Promise.resolve(new Element({}, 'current ' + tex));
    }});
    const first = f.api.initialize(f.block); await settle();
    f.api.dispose(f.block);
    const replacement = f.addBlock('y = 2 x');
    const second = f.api.initialize(replacement.block);
    assert.equal(f.equation.hidden, true); assert.equal(f.fallback.hidden, false);
    finish(); await Promise.all([first, second]);
    assert.equal(f.equation.textContent, 'y = a e^{b x}');
    assert.equal(f.equation.hidden, true);
    assert.equal(replacement.equation.textContent, 'current y = 2 x');
    assert.equal(maximum, 1);
    assert.equal(f.script.listeners.load.size, 0);
});

test('disposal restores raw definitions for intentional reuse and ignores later library events', async () => {
    const f = fixture({missing: true});
    await f.api.initialize(f.block); f.api.dispose(f.block);
    assert.equal(f.script.listeners.load.size, 0);
    f.window.MathJax = f.mathjax; f.script.load(); await settle();
    assert.equal(f.calls.length, 0);
    await f.api.initialize(f.block);
    assert.equal(f.calls.length, 1); assert.equal(f.equation.hidden, false);
    f.api.dispose(f.block);
    assert.equal(f.equation.textContent, 'y = a e^{b x}');
    await f.api.initialize(f.block);
    assert.equal(f.calls.length, 2);
    assert.equal(f.calls[1].tex, 'y = a e^{b x}');
});

test('removed blocks and unavailable conversion APIs leave fallback data intact', async () => {
    let finish;
    const f = fixture({convert: (tex, options, Element) => new Promise(resolve => {finish = () => resolve(new Element({}, 'late'));})});
    const pending = f.api.initialize(f.block); await settle();
    f.block.remove(); finish(); await pending;
    assert.equal(f.equation.hidden, true); assert.equal(f.fallback.hidden, false);
    const missing = fixture(); delete missing.mathjax.tex2chtmlPromise;
    await missing.api.initialize(missing.block);
    assert.equal(missing.equation.hidden, true); assert.equal(missing.fallback.hidden, false);
    assert.equal(missing.calls.length, 0);
    await missing.api.initialize(null); missing.api.dispose(null);
});
