/* Mixed-pair filenames travel through the real browser export functions. */
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const source = fs.readFileSync(path.join(__dirname, '../static/js/results.js'), 'utf8');
function extract(start, end) {
    const first = source.indexOf(start);
    const last = source.indexOf(end, first);
    assert(first >= 0 && last > first);
    return source.slice(first, last);
}
const labels = { 'data-report-label': 'In vitro: Exponential · In vivo: Stretched Exponential',
                 'data-report-filename': 'a2-report-value-ratio-vitro-exponential-vivo-stretched-ex-0123456789abcdef' };
const payloads = [];
const errors = [];
const button = { find() { return {text(value) { return value === undefined ? 'Download' : this; }}; },
                 prop() { return this; }, attr() { return this; }, removeAttr() { return this; } };
const context = {
    document: {getElementById() { return {getAttribute(name) { return labels[name] || null; }}; }},
    setActiveFinalReport() { return Promise.resolve(); },
    exportReportPlotImages() { return Promise.resolve({total: 0, exported: 0}); },
    collectReportSections() { return [{type: 'paragraph', text: 'Complete selected pair content'}]; },
    showResultsAlert(message) { if (message) errors.push(message); },
    announceResultsStatus() {},
    filenameFromContentDisposition() { return null; }, downloadBlob() {},
    fetch(url, options) {
        assert.equal(url, '/download_word_report');
        payloads.push(JSON.parse(options.body));
        return Promise.resolve({ok: true, headers: {get() { return null; }}, blob() { return Promise.resolve('document'); }});
    }
};
vm.createContext(context);
vm.runInContext(extract('function plotDataFilename(', 'function responseDownloadFilename('), context);
vm.runInContext(extract('function downloadSelectedWordReport(', '// Final model/report selector'), context);

assert.equal(context.plotDataFilename('Exponential Approach 2 fitting plot', 'legacy-target'),
             'exponential-approach-2-fitting-plot');
assert.equal(context.plotDataFilename('Long pair caption', 'pair-target', labels['data-report-filename']),
             labels['data-report-filename']);

// DataTables may insert a container between the table and its mixed-pair
// wrapper. Export controls must inherit the nearest explicit identity and use
// the full caption for accessible Excel metadata, not its shortened filename.
let summaryButtons;
const summaryExcelCalls = [];
function query(element, attrs) {
    if (typeof element === 'string') element = {attrs: attrs || {}};
    element = element || {attrs: {}};
    const textResult = value => ({first() { return this; }, text() { return value || ''; }});
    return {
        attr(name, value) {
            if (arguments.length > 1) { element.attrs[name] = value; return this; }
            return (element.attrs || {})[name];
        },
        closest(selector) {
            const name = selector.slice(1, -1);
            for (let current = element; current; current = current.parent) {
                if (Object.hasOwn(current.attrs || {}, name)) return query(current);
            }
            return query();
        },
        find() { return textResult(element.caption); },
        prevAll() { return textResult(element.heading); },
        DataTable() { return element.api; },
        appendTo() { return this; }, off() { return this; }, on() { return this; }
    };
}
query.fn = {DataTable: {isDataTable() { return true; }}};
const summaryContext = {
    $: query,
    DataTable: {Buttons: function(api, options) {
        summaryButtons = options.buttons;
        this.container = () => ({attrs: {}});
    }},
    downloadAccessibleExcel(...args) { summaryExcelCalls.push(args); },
    plotDataFilename: context.plotDataFilename
};
vm.createContext(summaryContext);
vm.runInContext(extract('function tableContextLabel(', 'function plotDataFilename('), summaryContext);
function checkSummaryExport(attrs, parent, caption, heading, expectedContext, expectedFilename) {
    const table = {attrs, parent, caption, heading,
                   api: {table() { return {container() { return {attrs: {}}; }}; }}};
    summaryContext.initializeSummaryTableDownloads(table);
    assert.equal(summaryButtons[1].filename, expectedFilename);
    assert.equal(summaryButtons[1].attr['aria-label'], 'Download ' + expectedContext + ' as CSV');
    summaryButtons[2].action(null, table.api, 'excel-button');
    const excel = summaryExcelCalls.at(-1);
    assert.equal(excel[1], expectedContext);
    assert.equal(excel[2], expectedFilename);
}
const outer = {attrs: {'data-table-context': 'Wrong outer context', 'data-export-filename': 'wrong-outer'}};
const pairContext = labels['data-report-label'] + ' — In vivo goodness of fit';
const pairFilename = 'a2-goodness-of-fit-in-vitro-exponential-vivo-stretched-ex-1123456789abcdef';
const pairWrapper = {attrs: {'data-table-context': pairContext, 'data-export-filename': pairFilename}, parent: outer};
checkSummaryExport({}, {attrs: {}, parent: pairWrapper}, '', 'Goodness of Fit', pairContext, pairFilename);
checkSummaryExport({'data-table-context': 'Explicit table context', 'data-export-filename': 'explicit-table'},
                   pairWrapper, '', '', 'Explicit table context', 'explicit-table');
checkSummaryExport({}, null, 'Legacy caption', 'Legacy heading', 'Legacy caption', 'legacy-caption');
checkSummaryExport({}, null, '', 'Goodness of Fit', 'Goodness of Fit', 'goodness-of-fit');

(async function() {
    context.downloadSelectedWordReport('final-1', button);
    await new Promise(resolve => setImmediate(resolve));
    assert.equal(payloads[0].report_filename, labels['data-report-filename']);
    assert.equal(payloads[0].report_label, labels['data-report-label']);
    assert.equal(payloads[0].sections[0].text, 'Complete selected pair content');
    delete labels['data-report-filename'];
    labels['data-report-label'] = 'Approach 2 - Exponential';
    context.downloadSelectedWordReport('final-2', button);
    await new Promise(resolve => setImmediate(resolve));
    assert(!Object.hasOwn(payloads[1], 'report_filename'));
    assert.equal(payloads[1].report_label, labels['data-report-label']);
    assert.deepEqual(errors, []);
    console.log('PASS mixed summary/report export identity and unchanged legacy naming/payload');
})().catch(error => { console.error(error); process.exitCode = 1; });
