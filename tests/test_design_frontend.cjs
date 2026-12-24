"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const source = fs.readFileSync(path.join(__dirname, "../static/js/design.js"), "utf8");
const combinedInputsSource = fs.readFileSync(path.join(__dirname, "../static/js/design-combined-inputs.js"), "utf8");
const combinedOverviewSource = fs.readFileSync(path.join(__dirname, "../static/js/design-combined-overview.js"), "utf8");
const combinedMapSource = fs.readFileSync(path.join(__dirname, "../static/js/design-combined-map.js"), "utf8");
const startingPointsSource = fs.readFileSync(path.join(__dirname, "../static/js/design-combined-starting-points.js"), "utf8");
const calculationProgressSource = fs.readFileSync(path.join(__dirname, "../static/js/design-calculation-progress.js"), "utf8");

// Minimal DOM for the behavior used by this frontend. No browser or extra
// JavaScript dependency is needed to exercise its request/state handling.
function fixture({planning = false, calibration = false, combined = false, sweeps = false, plots, inspection, recovery, performance, calibrationRecovery, calibrationOutputs, equations, overview, calculationMap, startingPoints,
                  mountPrefix = "", initialTask = "study", blankCombinedModels = false, blankCombinedChoices = false, hiddenTask = combined, liveProgress = true} = {}) {
    const document = {readyState: "complete", activeElement: null, scrolls: []};
    const dataAttribute = key => "data-" + key.replace(/[A-Z]/g, letter => "-" + letter.toLowerCase());

    class Element {
        constructor(tag, attributes = {}) {
            this.tagName = tag.toUpperCase();
            this.attributes = {...attributes};
            this.children = [];
            this.parentElement = null;
            this.listeners = {};
            this.files = [];
            this.value = attributes.value || "";
            this.open = false;
            this._text = "";
            this._html = "";
            this.dataset = new Proxy({}, {
                get: (_, key) => this.attributes[dataAttribute(key)],
                set: (_, key, value) => { this.attributes[dataAttribute(key)] = String(value); return true; },
            });
        }
        get id() { return this.attributes.id || ""; }
        get name() { return this.attributes.name || ""; }
        get disabled() { return this.attributes.disabled !== undefined; }
        set disabled(value) { if (value) this.attributes.disabled = ""; else delete this.attributes.disabled; }
        get hidden() { return this.attributes.hidden !== undefined; }
        set hidden(value) { if (value) this.attributes.hidden = ""; else delete this.attributes.hidden; }
        get textContent() { return this._text + this.children.map(child => child.textContent).join(""); }
        set textContent(value) { this._text = String(value); this._html = ""; this.children = []; }
        get innerHTML() { return this._html; }
        set innerHTML(value) {
            this._html = String(value); this._text = ""; this.children = [];
            // Comparison navigation needs real heading nodes from inserted fragments.
            for (const match of this._html.matchAll(/<(h[1-6])\b[^>]*\bid="([^"]+)"[^>]*>([\s\S]*?)<\/h[1-6]>/g)) {
                const heading = new Element(match[1], {id: match[2]});
                heading.textContent = match[3].replace(/<[^>]*>/g, "");
                this.append(heading);
            }
        }
        append(...children) { children.forEach(child => { child.parentElement = this; this.children.push(child); }); }
        replaceChildren(...children) { this._text = ""; this._html = ""; this.children = []; this.append(...children); }
        setAttribute(name, value) { this.attributes[name] = String(value); }
        getAttribute(name) { return this.attributes[name] ?? null; }
        contains(node) { for (; node; node = node.parentElement) if (node === this) return true; return false; }
        removeAttribute(name) { delete this.attributes[name]; }
        addEventListener(type, listener) { (this.listeners[type] ||= []).push(listener); }
        dispatchEvent(event) {
            if (!event.target) event.target = this;
            const ancestors = [];
            for (let node = this; node; node = event.bubbles ? node.parentElement : null) ancestors.push(node);
            for (const node of ancestors) for (const listener of node.listeners[event.type] || []) listener(event);
            return true;
        }
        focus(options) { document.activeElement = this; this.focusOptions = options; }
        scrollIntoView(options) { document.scrolls.push({node: this, options}); }
        matches(selector) {
            if (selector.startsWith(".")) return (this.attributes.class || "").split(/\s+/).includes(selector.slice(1));
            const attribute = /^\[([^=\]]+)(?:="([^"]*)")?\]$/.exec(selector);
            if (attribute) return this.attributes[attribute[1]] !== undefined &&
                (attribute[2] === undefined || this.attributes[attribute[1]] === attribute[2]);
            return this.tagName.toLowerCase() === selector;
        }
        querySelectorAll(selector) {
            const selectors = selector.split(",").map(part => part.trim());
            const found = [];
            const visit = node => node.children.forEach(child => {
                if (selectors.some(part => child.matches(part))) found.push(child);
                visit(child);
            });
            visit(this);
            return found;
        }
        querySelector(selector) { return this.querySelectorAll(selector)[0] || null; }
        closest(selector) {
            for (let node = this; node; node = node.parentElement) if (node.matches(selector)) return node;
            return null;
        }
    }

    const element = (tag, attributes, parent) => {
        const node = new Element(tag, attributes);
        if (parent) parent.append(node);
        return node;
    };
    function timingEditor(parent, {prefix = "timing_", id = "timing-requirements", task = "study", side = ""} = {}) {
        const panel = element("details", {id, tabindex: "-1", "data-timing-editor": "",
            "data-timing-prefix": prefix, "data-timing-task": task, "data-timing-side": side}, parent);
        const title = element("summary", {}, panel);
        const summary = element("span", {"data-timing-summary": "",
            ...(task === "study" ? {"data-sampling-summary": "timing"} : {})}, title);
        element("p", {id: id + "-error", "data-error-for": id, hidden: ""}, panel);
        const add = element("button", {type: "button", "data-add-timing": ""}, panel);
        const rows = [];
        for (let index = 0; index < 8; index++) {
            const current = prefix + index + "_";
            const row = element("fieldset", {"data-timing-row": String(index), "data-timing-active": "false", hidden: ""}, panel);
            const kind = element("select", {id: current + "kind", name: current + "kind", value: "window"}, row);
            const label = element("input", {id: current + "label", name: current + "label", value: "Requirement " + (index + 1)}, row);
            const bounds = {};
            for (const bound of ["lower", "upper"]) {
                const mode = element("select", {id: current + bound + "_mode", name: current + bound + "_mode", value: "numeric"}, row);
                const numeric = element("div", {"data-timing-bound": bound, "data-timing-mode": "numeric"}, row);
                const time = element("input", {id: current + bound + "_time", name: current + bound + "_time", value: bound === "lower" ? "0" : "12"}, numeric);
                const milestone = element("div", {"data-timing-bound": bound, "data-timing-mode": "milestone"}, row);
                const fraction = element("input", {id: current + bound + "_fraction", name: current + bound + "_fraction", value: bound === "lower" ? ".5" : ".9"}, milestone);
                const quantile = element("input", {id: current + bound + "_quantile", name: current + bound + "_quantile", value: ".25"}, milestone);
                element("p", {id: quantile.id + "-error", "data-error-for": quantile.id, hidden: ""}, milestone);
                bounds[bound] = {mode, time, fraction, quantile};
            }
            const windowFields = element("div", {"data-timing-window-fields": ""}, row);
            const count = element("input", {id: current + "minimum_count", name: current + "minimum_count", value: "1"}, windowFields);
            const scope = element("select", {id: current + "count_scope", name: current + "count_scope", value: "new"}, windowFields);
            const remove = element("button", {type: "button", "data-remove-timing": String(index)}, row);
            rows.push({row, kind, label, bounds, count, scope, remove});
        }
        return {panel, summary, add, rows};
    }
    const root = element("main", {id: "design-workspace"});
    const navigation = element("nav", {id: "design-section-navigation"}, root);
    const taskLabel = element("span", {id: "design-navigation-task"}, navigation);
    const inputsButton = element("button", {"data-design-view": "inputs"}, navigation);
    const resultsButton = element("button", {"data-design-view": "results"}, navigation);
    const sectionControls = element("div", {class: "design-section-navigation-controls"}, navigation);
    const sectionLinks = element("div", {id: "design-section-buttons", "data-design-section-links": ""}, sectionControls);
    const studySection = element("button", {"data-design-section": "study-sampling-heading", "data-section-task": "study"}, sectionLinks);
    studySection.textContent = "Sampling";
    const calibrationSection = element("button", {"data-design-section": "calibration-candidates-heading", "data-section-task": "calibration"}, sectionLinks);
    calibrationSection.textContent = "Candidates";
    const combinedSection = combined ? element("button", {"data-design-section": "combined-candidates-heading", "data-section-task": "combined"}, sectionLinks) : null;
    if (combinedSection) combinedSection.textContent = "Combined candidates";
    const commonSection = element("button", {"data-design-section": "design-calculation-heading", "data-section-task": "all"}, sectionLinks);
    commonSection.textContent = "Calculation";
    const sectionSelect = element("select", {id: "design-section-select"}, sectionControls);
    const comparisonStatus = element("p", {id: "design-comparison-status", "data-state": "none"}, navigation);
    const navigationFeedback = element("div", {id: "design-navigation-feedback"}, navigation);
    const operationFeedback = element("p", {id: "design-operation-feedback", hidden: ""}, navigationFeedback);
    const operationText = element("span", {id: "design-operation-text"}, operationFeedback);
    const form = element("form", {id: "design-setup-form", action: mountPrefix + "/calculate"}, root);
    form.action = form.getAttribute("action");
    const taskOwner = hiddenTask ? element('div', {class: 'design-toolbar', hidden: ''}, root) : form;
    const task = element("select", {id: "task", name: "task", value: initialTask, "aria-describedby": "task-help",
        ...(hiddenTask ? {form: form.id} : {})}, taskOwner);
    const inputs = element("section", {id: "design-inputs"}, form);
    const summary = element("section", {id: "design-errors", hidden: ""}, inputs);
    const studyGroup = element("div", {"data-design-task": "study"}, inputs);
    const studyHeading = element("h3", {id: "study-sampling-heading", tabindex: "-1"}, studyGroup);
    const sourceField = element("select", {id: "reference_source", name: "reference_source", value: "measured"}, studyGroup);
    const sourceGroups = {};
    const fileInputs = {};
    for (const mode of ["measured", "ivivc", "scaling"]) {
        sourceGroups[mode] = element("div", {"data-reference-source": mode}, studyGroup);
        const uploadGroup = planning && mode === "measured" ? element("div", {"data-measured-prior": ""}, sourceGroups[mode]) : sourceGroups[mode];
        const dataset = planning && mode === "measured" ? element("fieldset", {}, uploadGroup) : uploadGroup;
        if (planning && mode === "measured") {
            uploadGroup.dataset.separatePriorLabel = "Separate prior fixture";
            element("legend", {}, dataset).textContent = "Reference fixture";
            element("p", {"data-separate-prior-help": "", hidden: ""}, uploadGroup);
        }
        fileInputs[mode] = element("input", {id: mode + "-file", name: mode + "_file", type: "file"}, dataset);
    }
    const calibrationGroup = element("div", {"data-design-task": "calibration"}, inputs);
    const calibrationHeading = element("h3", {id: "calibration-candidates-heading", tabindex: "-1"}, calibrationGroup);
    const environment = element("select", {id: "varied_environment", name: "varied_environment", value: "in_vivo"}, calibrationGroup);
    const calibrationFile = element("input", {id: "calibration-file", name: "calibration_file", type: "file"}, calibrationGroup);
    const calculationHeading = element("h3", {id: "design-calculation-heading", tabindex: "-1"}, inputs);
    const outerDetails = element("details", {}, inputs);
    const details = element("details", {}, outerDetails);
    const simulations = element("input", {id: "n_simulations", name: "n_simulations", type: "number", value: "100", "aria-describedby": "n-simulations-help"}, details);
    const seed = element("input", {id: "random_seed", name: "random_seed", type: "number", value: "12345", "aria-describedby": "random-seed-help"}, details);
    const calculate = element("button", {id: "calculate-comparison", form: "design-setup-form", type: "submit", disabled: ""}, navigation);
    let completed, planningGroup, observationKind, observationValue, minimumSd, profileFile;
    let availability, ivivcGroup, scalingGroup, ivivcApproach, ivivcModel, ivivcMethod, ivivcPair;
    let interpolation, scalingModel, extrapolation, ivivcTarget, ratioFile;
    let measuredMode, completedError, completedFile, completedScaleHelp, firstMode, firstTime, futurePolicy, addTiming;
    let alternativesDetails, timingDetails, advancedTimeDetails, includeEven, manualSchedules;
    let fixedTimes, baselineTime, excludedTimes, alternativeSummary, timingSummary, advancedSummary, studyEndpoints;
    const timingRows = [];
    if (planning) {
        completed = element("input", {id: "has_completed", name: "has_completed", type: "checkbox", value: "on"}, studyGroup);
        completed.checked = false;
        const completedGroup = element("div", {"data-completed-dataset": "", hidden: ""}, studyGroup);
        completedFile = element("input", {id: "completed-target-file", name: "completed_target_file", type: "file"}, completedGroup);
        const measuredModeGroup = element("div", {"data-measured-adaptive-options": "", hidden: ""}, studyGroup);
        measuredMode = element("select", {id: "measured_adaptive_mode", name: "measured_adaptive_mode", value: "refit_completed"}, measuredModeGroup);
        const adaptiveGroup = element("div", {"data-adaptive-controls": "", hidden: ""}, studyGroup);
        completedError = element("select", {id: "completed_error_mode", name: "completed_error_mode", value: "supplied"}, adaptiveGroup);
        completedScaleHelp = element("p", {"data-completed-scale-help": ""}, adaptiveGroup);
        planningGroup = element("div", {"data-planning-controls": ""}, studyGroup);
        const samplingAdaptive = element("div", {"data-adaptive-controls": "", hidden: ""}, planningGroup);
        firstMode = element("select", {id: "first_time_mode", name: "first_time_mode", value: "specified"}, samplingAdaptive);
        futurePolicy = element("select", {id: "future_policy", name: "future_policy", value: "future_only"}, samplingAdaptive);
        const specified = element("div", {"data-first-specified": ""}, planningGroup);
        firstTime = element("input", {id: "first_time", name: "first_time", value: "0"}, specified);
        alternativesDetails = element("details", {id: "sampling-alternatives"}, planningGroup);
        const alternativesTitle = element("summary", {}, alternativesDetails);
        alternativeSummary = element("span", {"data-sampling-summary": "alternatives"}, alternativesTitle);
        includeEven = element("input", {id: "include_even", name: "include_even", type: "checkbox", value: "on"}, alternativesDetails);
        includeEven.checked = true;
        manualSchedules = element("textarea", {id: "manual_schedules", name: "manual_schedules"}, alternativesDetails);
        const timing = timingEditor(planningGroup);
        timingDetails = timing.panel;
        timingSummary = timing.summary;
        addTiming = timing.add;
        timingRows.push(...timing.rows);
        advancedTimeDetails = element("details", {id: "sampling-time-options"}, planningGroup);
        const advancedTitle = element("summary", {}, advancedTimeDetails);
        advancedSummary = element("span", {"data-sampling-summary": "advanced"}, advancedTitle);
        fixedTimes = element("input", {id: "fixed_times", name: "fixed_times", value: "0"}, advancedTimeDetails);
        baselineTime = element("input", {id: "baseline_time", name: "baseline_time", value: "0"}, advancedTimeDetails);
        excludedTimes = element("input", {id: "excluded_times", name: "excluded_times", value: ""}, advancedTimeDetails);
        const endpointPanel = element("details", {}, planningGroup);
        const endpointHeading = element("summary", {}, endpointPanel);
        studyEndpoints = {
            panel: endpointPanel,
            summary: element("span", {"data-calculation-summary": "endpoints"}, endpointHeading),
            t50: element("input", {id: "recovery_t50", name: "recovery_t50", type: "checkbox", value: "on"}, endpointPanel),
            t90: element("input", {id: "recovery_t90", name: "recovery_t90", type: "checkbox", value: "on"}, endpointPanel),
            custom: element("input", {id: "recovery_tx_custom", name: "recovery_tx_custom", value: ""}, endpointPanel),
            absolute: element("input", {id: "recovery_absolute_thresholds", name: "recovery_absolute_thresholds", value: ""}, endpointPanel),
            direction: element("select", {id: "recovery_absolute_direction", name: "recovery_absolute_direction", value: "decreasing"}, endpointPanel),
        };
        studyEndpoints.t50.checked = studyEndpoints.t90.checked = true;
        element("p", {id: "fixed_times-error", "data-error-for": "fixed_times", hidden: ""}, advancedTimeDetails);
        ivivcGroup = element("div", {"data-reference-options": "ivivc"}, planningGroup);
        ivivcApproach = element("select", {id: "ivivc_approach", name: "ivivc_approach", value: "approach2"}, ivivcGroup);
        const modelGroup = element("div", {"data-ivivc-model-fields": ""}, ivivcGroup);
        ivivcModel = element("select", {id: "ivivc_model", name: "ivivc_model", value: "exponential"}, modelGroup);
        element("option", {value: "linear", "data-ivivc-approaches": "approach1"}, ivivcModel);
        element("option", {value: "exponential", "data-ivivc-approaches": "approach1 approach2"}, ivivcModel);
        element("option", {value: "normalized", "data-ivivc-approaches": "approach2"}, ivivcModel);
        ivivcPair = {};
        const pairGroup = element("div", {"data-ivivc-pair-fields": ""}, ivivcGroup);
        for (const side of ["in_vitro", "in_vivo"]) {
            const id = "ivivc_" + side + "_model";
            const select = ivivcPair[side] = element("select", {id, name: id, value: "exponential"}, pairGroup);
            for (const value of ["exponential", "exponential_normalized", "stretched_exponential"]) {
                element("option", {value}, select);
            }
            element("p", {id: id + "-error", "data-error-for": id, hidden: ""}, pairGroup);
        }
        ivivcMethod = element("select", {id: "ivivc_method", name: "ivivc_method", value: "value_ratio"}, ivivcGroup);
        for (const [approach, methods] of [["approach1", ["time_mapping"]], ["approach2", ["value_ratio", "tau_ratio", "observed_response_inverse"]], ["approach3", ["value_scaling", "time_scaling"]]]) {
            for (const method of methods) element("option", {value: method, "data-ivivc-method-approach": approach}, ivivcMethod);
        }
        const interpolationGroup = element("div", {"data-ivivc-interpolation-fields": ""}, ivivcGroup);
        interpolation = element("select", {id: "ivivc_interpolation", name: "ivivc_interpolation", value: "default"}, interpolationGroup);
        scalingGroup = element("div", {"data-reference-options": "scaling"}, planningGroup);
        scalingModel = element("select", {id: "scaling_model", name: "scaling_model", value: "exponential"}, scalingGroup);
        extrapolation = element("input", {id: "scaling_allow_extrapolation", name: "scaling_allow_extrapolation", type: "checkbox", value: "on"}, scalingGroup);
        extrapolation.checked = false;
        ivivcTarget = element("input", {name: "prediction_file", type: "file"}, sourceGroups.ivivc);
        ratioFile = element("input", {name: "time_scale_file", type: "file"}, sourceGroups.scaling);
        observationKind = element("select", {id: "observation_kind", name: "observation_kind", value: "constant_sd"}, planningGroup);
        const constant = element("div", {"data-observation-kind": "constant_sd constant_cv"}, planningGroup);
        element("label", {id: "observation_value-label", for: "observation_value"}, constant);
        element("p", {id: "observation_value-help"}, constant);
        observationValue = element("input", {id: "observation_value", name: "observation_value", value: ".05"}, constant);
        const cv = element("div", {"data-observation-kind": "constant_cv"}, planningGroup);
        minimumSd = element("input", {id: "minimum_sd", name: "minimum_sd", value: ".001"}, cv);
        const profile = element("div", {"data-observation-kind": "time_profile_sd"}, planningGroup);
        profileFile = element("input", {id: "profile-file", name: "profile_file", type: "file"}, profile);
        availability = element("p", {"data-planning-availability": ""}, inputs);
    }
    let calibrationControls = null;
    if (calibration) {
        const cal = calibrationControls = {sides: {}, candidates: []};
        function field(id, value, parent, tag = "input", type) {
            return element(tag, {id, name: id, value, ...(type ? {type} : {})}, parent);
        }
        for (const side of ["in_vitro", "in_vivo"]) {
            const container = element("section", {"data-calibration-side": side}, calibrationGroup);
            const modeGroup = element("div", {"data-calibration-mode": side}, container);
            const mode = field("cal_" + side + "_mode", "prospective", modeGroup, "select");
            const existingGroup = element("div", {"data-calibration-existing": side}, container);
            const existing = field("existing_" + side + "_file", "", existingGroup, "input", "file");
            const source = field("cal_" + side + "_source", "existing", container, "select");
            for (const value of ["existing", "file", "none"]) element("option", {value}, source);
            const sourceGroup = element("div", {"data-calibration-source-file": side}, container);
            const sourceFile = field("cal_" + side + "_source_file", "", sourceGroup, "input", "file");
            const sourceControls = element("div", {"data-calibration-source-controls": side}, container);
            const model = field("cal_" + side + "_model", "exponential", sourceControls, "select");
            const first = field("cal_" + side + "_first_time", "0", sourceControls);
            const future = element("div", {"data-calibration-future": side}, container);
            const observation = field("cal_" + side + "_observation_kind", "constant_sd", future, "select");
            const constant = element("div", {"data-calibration-observation-side": side,
                "data-calibration-observation-kinds": "constant_sd constant_cv"}, future);
            element("label", {id: "cal_" + side + "_observation_value-label", for: "cal_" + side + "_observation_value"}, constant);
            element("p", {id: "cal_" + side + "_observation_value-help"}, constant);
            const value = field("cal_" + side + "_observation_value", ".05", constant);
            const cv = element("div", {"data-calibration-observation-side": side,
                "data-calibration-observation-kinds": "constant_cv"}, future);
            const minimum = field("cal_" + side + "_minimum_sd", ".001", cv);
            const profileGroup = element("div", {"data-calibration-observation-side": side,
                "data-calibration-observation-kinds": "time_profile_sd"}, future);
            const profile = field("calibration_" + side + "_sd_profile_file", "", profileGroup, "input", "file");
            const historyGroup = element("div", {"data-calibration-historical": side}, container);
            const history = field("cal_" + side + "_historical_error", "supplied", historyGroup, "select");
            cal.sides[side] = {container, mode, existing, source, sourceFile, model, first,
                observation, value, minimum, profile, history};
        }
        cal.approach = field("cal_approach", "approach2", calibrationGroup, "select");
        const modelGroup = element("div", {"data-calibration-model-fields": ""}, calibrationGroup);
        cal.model = field("cal_model", "exponential", modelGroup, "select");
        for (const [value, approaches] of [["linear", "approach1"], ["exponential", "approach1 approach2"], ["normalized", "approach2"]]) {
            element("option", {value, "data-calibration-approaches": approaches}, cal.model);
        }
        cal.pair = {};
        const pairGroup = element("div", {"data-calibration-pair-fields": ""}, calibrationGroup);
        for (const side of ["in_vitro", "in_vivo"]) {
            const id = "cal_ivivc_" + side + "_model";
            const select = cal.pair[side] = field(id, "exponential", pairGroup, "select");
            for (const value of ["exponential", "exponential_normalized", "stretched_exponential"]) {
                element("option", {value}, select);
            }
            element("p", {id: id + "-error", "data-error-for": id, hidden: ""}, pairGroup);
        }
        cal.method = field("cal_method", "value_ratio", calibrationGroup, "select");
        for (const [approach, methods] of [["approach1", ["time_mapping"]], ["approach2", ["value_ratio", "tau_ratio", "observed_response_inverse"]]]) {
            for (const method of methods) element("option", {value: method, "data-calibration-method-approach": approach}, cal.method);
        }
        const interpolationGroup = element("div", {"data-calibration-interpolation": ""}, calibrationGroup);
        cal.interpolation = field("cal_interpolation", "default", interpolationGroup, "select");
        cal.relationship = field("cal_relationship", "on", calibrationGroup, "input", "checkbox");
        cal.relationship.checked = true;
        const relationshipGroup = element("div", {"data-calibration-relationship": ""}, calibrationGroup);
        const evaluationGroup = element("div", {"data-calibration-evaluation": "time"}, relationshipGroup);
        cal.times = field("cal_evaluation_times", "0,2,4", evaluationGroup);
        const responseGroup = element("div", {"data-calibration-evaluation": "response"}, relationshipGroup);
        cal.levels = field("cal_response_levels", ".9,.5,.1", responseGroup);
        cal.target = field("cal_assess_target", "on", calibrationGroup, "input", "checkbox");
        cal.target.checked = false;
        const targetGroup = element("div", {"data-calibration-target": ""}, calibrationGroup);
        cal.targetFile = field("cal_target_file", "", targetGroup, "input", "file");
        cal.intervalDraws = field("cal_interval_draws", "100", calibrationGroup);
        cal.referenceDraws = field("reference_draws", "100", details);
        cal.add = element("button", {type: "button", "data-add-calibration-candidate": ""}, calibrationGroup);
        cal.generate = element("button", {id: "generate-calibration-candidates", type: "button",
            "data-generation-url": "/generate-candidates"}, calibrationGroup);
        cal.generationToggle = element("button", {id: "toggle-calibration-generation-preview", type: "button",
            "aria-controls": "calibration-generation-content", "aria-expanded": "false", hidden: ""}, calibrationGroup);
        cal.generationStatus = element("p", {id: "calibration-generation-status"}, calibrationGroup);
        cal.generationContent = element("div", {id: "calibration-generation-content"}, calibrationGroup);
        cal.copyButton = index => element("button", {type: "button",
            "data-copy-generated-candidate": String(index)}, cal.generationContent);
        for (let index = 0; index < 6; index++) {
            const prefix = "cal_candidate_" + index + "_";
            const row = element("fieldset", {"data-calibration-candidate": String(index),
                "data-calibration-active": String(index === 0)}, calibrationGroup);
            const name = field(prefix + "name", "Design " + (index + 1), row);
            element("p", {id: name.id + "-error", "data-error-for": name.id, hidden: ""}, row);
            const sides = {};
            for (const side of ["in_vitro", "in_vivo"]) {
                const container = element("div", {"data-calibration-candidate-side": side}, row);
                const kind = field(prefix + side + "_kind", "manual", container, "select");
                const manual = element("div", {"data-calibration-schedule-side": side,
                    "data-calibration-schedule-kind": "manual"}, container);
                const times = field(prefix + side + "_times", "0,4,12", manual);
                const generated = element("div", {"data-calibration-schedule-side": side,
                    "data-calibration-schedule-kind": "generated"}, container);
                const count = field(prefix + side + "_number_of_times", "3", generated);
                const replicates = field(prefix + side + "_replicates", "3", container);
                sides[side] = {kind, times, count, replicates};
            }
            const remove = element("button", {type: "button", "data-remove-calibration-candidate": String(index)}, row);
            cal.candidates.push({row, name, sides, remove});
        }
    }
    let combinedControls = null;
    if (combined) {
        const group = element("div", {"data-design-task": "combined"}, inputs);
        const controls = combinedControls = {group, sides: {}, recovery: {}, candidates: []};
        const starting = controls.startingPoints = {panel: element("section", {"data-combined-starting-points": "", hidden: ""}, group)};
        starting.choice = element("select", {id: "combined-starting-point"}, starting.panel);
        const placeholder = element("option", {value: ""}, starting.choice); placeholder.textContent = "Choose a starting point";
        starting.apply = element("button", {type: "button", "data-apply-combined-starting-point": "", disabled: ""}, starting.panel);
        starting.description = element("p", {"data-combined-starting-point-description": ""}, starting.panel);
        starting.status = element("p", {"data-combined-starting-point-status": "", role: "status", "aria-live": "polite"}, starting.panel);
        const workload = controls.workload = {panel: element('section', {'data-combined-workload-overview': ''}, group), links: {}, sampling: {}};
        for (const key of ['total', 'breakdown', 'draws', 'limits', 'attention']) {
            workload[key] = element('p', {['data-combined-workload-' + key]: ''}, workload.panel);
        }
        const workloadLink = (key, target, section = 'combined-candidates-heading', extra = {}) => {
            const link = element('a', {href: '#' + target, 'data-combined-setup-link': '', 'data-setup-target': target,
                'data-setup-fallback': section, 'data-setup-section': section, ...extra}, workload.panel);
            workload.links[key] = link; return link;
        };
        workloadLink('counts', 'combined_sweep_enabled');
        workloadLink('named', 'combined-named-designs');
        workloadLink('studies', 'n_simulations', 'design-calculation-heading');
        workloadLink('draws', 'combined_interval_draws', 'design-calculation-heading', {'data-combined-workload-ivivc': ''});
        for (const side of ['in_vitro', 'in_vivo']) workload.sampling[side] = workloadLink(side,
            'combined-' + side + '-sampling-opportunities', 'combined-candidates-heading', {'data-combined-workload-sampling': side});
        const overview = controls.overview = {panel: element("details", {"data-combined-setup-overview": "", hidden: ""}, group), sections: {}};
        overview.panel.open = true;
        overview.heading = element("summary", {id: "combined-setup-overview-heading"}, overview.panel);
        overview.count = element("span", {"data-combined-setup-count": "", hidden: ""}, overview.heading);
        for (const key of ['purpose', 'expected_behavior', 'retained_measurements', 'compared_designs', 'study_analysis', 'calculated_results']) {
            overview.sections[key] = element("dd", {"data-combined-setup-section": key}, overview.panel);
        }
        overview.status = element("p", {"data-combined-setup-status": "", role: "status", "aria-live": "polite"}, overview.panel);
        overview.issues = element("details", {"data-combined-setup-issues": "", hidden: ""}, overview.panel);
        element("summary", {}, overview.issues).textContent = "Items to review";
        overview.issueList = element("ul", {"data-combined-setup-issue-list": ""}, overview.issues);
        const map = controls.map = {panel: element("details", {"data-combined-setup-map": "", hidden: ""}, group)};
        map.heading = element("summary", {id: "combined-setup-map-heading"}, map.panel);
        map.count = element("span", {"data-combined-setup-map-count": "", hidden: ""}, map.heading);
        map.body = element("div", {"data-combined-setup-map-body": ""}, map.panel);
        const field = (id, value, parent, tag = "input", type, name = id) =>
            element(tag, {id, name, value, ...(type ? {type} : {})}, parent);
        controls.heading = element("h3", {id: "combined-candidates-heading", tabindex: "-1"}, group);
        controls.dataHeading = element("h3", {id: "combined-data-heading", tabindex: "-1"}, group);
        controls.measurementsHeading = element("h3", {id: "combined-measurements-heading", tabindex: "-1"}, group);
        controls.assessments = element("fieldset", {id: "combined-assessments", tabindex: "-1"}, group);
        for (const side of ["in_vitro", "in_vivo"]) {
            const recovery = controls.recovery[side] = field("combined_recover_" + side, "on", group, "input", "checkbox");
            recovery.checked = side === "in_vivo";
        }
        const endpoints = controls.endpoints = {panel: element("details", {"data-combined-recovery-endpoints": ""}, group)};
        const endpointHeading = element("summary", {}, endpoints.panel);
        endpoints.summary = element("span", {"data-calculation-summary": "combined-endpoints"}, endpointHeading);
        endpoints.present = field("combined_recovery_endpoints_present", "1", endpoints.panel, "input", "hidden");
        endpoints.t50 = field("combined_recovery_t50", "on", endpoints.panel, "input", "checkbox");
        endpoints.t90 = field("combined_recovery_t90", "on", endpoints.panel, "input", "checkbox");
        endpoints.t50.checked = endpoints.t90.checked = true;
        endpoints.custom = field("combined_recovery_tx_custom", "", endpoints.panel);
        controls.ivivc = field("combined_ivivc", "on", group, "input", "checkbox");
        controls.ivivc.checked = false;
        controls.normalization = field("combined_normalization", "none", group, "select");
        controls.oneMinus = field("combined_one_minus", "on", group, "input", "checkbox");
        controls.oneMinus.checked = false;
        for (const side of ["in_vitro", "in_vivo"]) {
            const prefix = "combined_" + side + "_";
            const role = "combined-" + side.replaceAll("_", "-");
            const container = element("section", {"data-combined-side": side}, group);
            const mode = field(prefix + "mode", "prospective", container, "select");
            const existingGroup = element("div", {"data-combined-existing": side}, container);
            const existing = field("combined-existing-" + side.replaceAll("_", "-") + "-file", "", existingGroup, "input", "file", "combined_existing_" + side);
            const scaleHelp = element("p", {"data-combined-retained-scale": side}, existingGroup);
            const source = field(prefix + "source", "file", container, "select");
            for (const value of ["file", ...(side === "in_vivo" ? ["ivivc", "scaling"] : []), "existing", "none"]) element("option", {value}, source);
            const sourceGroup = element("div", {"data-combined-source-file": side}, container);
            const sourceFile = field(role + "-source-file", "", sourceGroup, "input", "file", prefix + "source_file");
            const sourceControls = element("div", {"data-combined-source-controls": side}, container);
            const modelLabel = element("label", {id: prefix + "model-label", for: prefix + "model"}, sourceControls);
            const model = field(prefix + "model", "exponential", sourceControls, "select");
            const extrapolationOwner = element("label", {for: prefix + "allow_extrapolation"}, sourceControls);
            const extrapolation = field(prefix + "allow_extrapolation", "on", extrapolationOwner, "input", "checkbox");
            const extrapolationLabel = element("span", {id: prefix + "allow_extrapolation-label"}, extrapolationOwner);
            const extrapolationHelp = element("p", {id: prefix + "allow_extrapolation-help"}, sourceControls);
            if (side === "in_vivo") element("p", {"data-combined-ivivc-reference-model-help": "", hidden: ""}, sourceControls);
            extrapolation.checked = false;
            const updateGroup = element("div", {"data-combined-reference-update": side}, container);
            const update = field(prefix + "reference_update", "none", updateGroup, "select");
            const recoveryGroup = element("div", {"data-combined-recovery": side}, group);
            const recoveryModel = field(prefix + "recovery_model", "exponential", recoveryGroup, "select");
            const future = element("div", {"data-combined-future": side}, group);
            const observation = field(prefix + "observation_kind", "constant_sd", future, "select");
            const constant = element("div", {"data-combined-observation-side": side,
                "data-combined-observation-kinds": "constant_sd constant_cv"}, future);
            element("label", {id: prefix + "observation_value-label", for: prefix + "observation_value"}, constant);
            element("p", {id: prefix + "observation_value-help"}, constant);
            const value = field(prefix + "observation_value", ".05", constant);
            const cv = element("div", {"data-combined-observation-side": side,
                "data-combined-observation-kinds": "constant_cv"}, future);
            const minimum = field(prefix + "minimum_sd", ".001", cv);
            const profileGroup = element("div", {"data-combined-observation-side": side,
                "data-combined-observation-kinds": "time_profile_sd"}, future);
            const profile = field(role + "-sd-profile-file", "", profileGroup, "input", "file", prefix + "profile");
            const historyGroup = element("div", {"data-combined-historical": side}, group);
            const history = field(prefix + "historical_error", "supplied", historyGroup, "select");
            const samplingPanel = element("fieldset", {id: 'combined-' + side + '-sampling-opportunities',
                tabindex: '-1', "data-combined-sampling-side": side}, group);
            const manualConstraints = element("div", {"data-combined-manual-constraints": side}, samplingPanel);
            const constraints = field(prefix + "constraints", "on", manualConstraints, "input", "checkbox");
            constraints.checked = false;
            const samplingControls = element("div", {"data-combined-sampling-controls": side}, samplingPanel);
            const retainedSampling = element("div", {"data-combined-retained-sampling": side}, samplingControls);
            const firstMode = field(prefix + "first_time_mode", "specified", retainedSampling, "select");
            const futurePolicy = field(prefix + "future_policy", "future_only", retainedSampling, "select");
            const specified = element("div", {"data-combined-first-specified": side}, samplingControls);
            const first = field(prefix + "first_time", "0", specified);
            const last = field(prefix + "last_time", "52", samplingControls);
            const step = field(prefix + "time_step", "2", samplingControls);
            const zeroTimeGroup = element("div", {"data-combined-zero-time": side}, samplingControls);
            const includeZero = field(prefix + "include_zero", "on", zeroTimeGroup, "select");
            for (const value of ["on", "off"]) element("option", {value}, includeZero);
            const timeOptions = element("details", {"data-combined-time-options": side}, samplingPanel);
            const timeOptionsHeading = element("summary", {}, timeOptions);
            const timeSummary = element("span", {"data-combined-time-summary": side}, timeOptionsHeading);
            const timeInclusion = element("div", {"data-combined-time-inclusion": side}, timeOptions);
            const fixed = field(prefix + "fixed_times", "", timeInclusion);
            const excluded = field(prefix + "excluded_times", "", timeInclusion);
            const baseline = field(prefix + "baseline_time", "0", timeOptions);
            const timing = timingEditor(samplingControls, {prefix: prefix + "timing_",
                id: "combined-" + side + "-timing-requirements", task: "combined", side});
            const sampling = {panel: samplingPanel, controls: samplingControls, constraints,
                firstMode, first, last, step, fixed, excluded, baseline, timeOptions, timeSummary, futurePolicy, timing,
                zeroTimeGroup, includeZero};
            controls.sides[side] = {container, mode, existing, source, sourceFile, model, modelLabel, scaleHelp, update,
                extrapolation, extrapolationLabel, extrapolationHelp, recoveryModel, observation, value, minimum, profile, history, sampling};
        }
        const reference = controls.reference = {groups: {}, pair: {}};
        const vivoContainer = controls.sides.in_vivo.container;
        for (const kind of ["ivivc", "scaling"]) {
            reference.groups[kind] = element("div", {"data-combined-reference-source": kind}, vivoContainer);
        }
        for (const [key, role, name, kind] of [
            ["calibrationFile", "combined-reference-calibration-file", "combined_reference_calibration_file", "ivivc"],
            ["targetFile", "combined-reference-target-file", "combined_reference_target_file", "ivivc"],
            ["scalingFile", "combined-scaling-source-file", "combined_scaling_source_file", "scaling"],
            ["ratioFile", "combined-time-scale-file", "combined_time_scale_file", "scaling"],
        ]) reference[key] = field(role, "", reference.groups[kind], "input", "file", name);
        const referenceOptions = element("div", {"data-combined-reference-options": "ivivc"}, vivoContainer);
        reference.approach = field("combined_reference_ivivc_approach", "approach2", referenceOptions, "select");
        const referenceModel = element("div", {"data-combined-reference-ivivc-model-fields": ""}, referenceOptions);
        reference.model = field("combined_reference_ivivc_model", "exponential", referenceModel, "select");
        for (const [value, approaches] of [["linear", "approach1"], ["exponential", "approach1 approach2"], ["normalized", "approach2"]]) {
            element("option", {value, "data-combined-reference-ivivc-approaches": approaches}, reference.model);
        }
        const referencePair = element("div", {"data-combined-reference-ivivc-pair-fields": ""}, referenceOptions);
        for (const side of ["in_vitro", "in_vivo"]) {
            const select = reference.pair[side] = field("combined_reference_ivivc_" + side + "_model", "exponential", referencePair, "select");
            for (const value of ["exponential", "exponential_normalized", "stretched_exponential"]) element("option", {value}, select);
        }
        reference.method = field("combined_reference_ivivc_method", "value_ratio", referenceOptions, "select");
        for (const [approach, methods] of [["approach1", ["time_mapping"]], ["approach2", ["value_ratio", "tau_ratio", "observed_response_inverse"]], ["approach3", ["value_scaling", "time_scaling"]]]) {
            for (const method of methods) element("option", {value: method, "data-combined-reference-ivivc-method-approach": approach}, reference.method);
        }
        const referenceInterpolation = element("div", {"data-combined-reference-ivivc-interpolation-fields": ""}, referenceOptions);
        reference.interpolation = field("combined_reference_ivivc_interpolation", "default", referenceInterpolation, "select");
        const scalingOptions = element("div", {"data-combined-reference-options": "scaling"}, vivoContainer);
        reference.scalingModel = field("combined_reference_scaling_model", "exponential", scalingOptions, "select");
        reference.extrapolation = field("combined_reference_scaling_allow_extrapolation", "on", scalingOptions, "input", "checkbox");
        reference.extrapolation.checked = false;
        const range = element("div", {"data-combined-reference-range": ""}, vivoContainer);
        reference.first = field("combined_reference_first_time", "0", range);
        reference.last = field("combined_reference_last_time", "52", range);
        const assessment = element("div", {"data-combined-ivivc-controls": ""}, group);
        controls.approach = field("combined_approach", "approach2", assessment, "select");
        const modelGroup = element("div", {"data-combined-model-fields": ""}, assessment);
        controls.model = field("combined_model", "linear", modelGroup, "select");
        for (const [value, approaches] of [["linear", "approach1"], ["exponential", "approach1 approach2"]]) {
            element("option", {value, "data-combined-approaches": approaches}, controls.model);
        }
        controls.pair = {};
        const pairGroup = element("div", {"data-combined-pair-fields": ""}, assessment);
        for (const side of ["in_vitro", "in_vivo"]) {
            const id = "combined_ivivc_" + side + "_model";
            const select = controls.pair[side] = field(id, "exponential", pairGroup, "select");
            for (const value of ["exponential", "exponential_normalized", "stretched_exponential"]) element("option", {value}, select);
            element("p", {id: id + "-error", "data-error-for": id, hidden: ""}, pairGroup);
        }
        controls.method = field("combined_method", "value_ratio", assessment, "select");
        for (const [approach, methods] of [["approach1", ["time_mapping"]], ["approach2", ["value_ratio", "tau_ratio", "observed_response_inverse"]]]) {
            for (const method of methods) element("option", {value: method, "data-combined-method-approach": approach}, controls.method);
        }
        const interpolationGroup = element("div", {"data-combined-interpolation": ""}, assessment);
        controls.interpolation = field("combined_interpolation", "default", interpolationGroup, "select");
        for (const owner of [controls, reference]) {
            const approaches = owner === controls ? ['approach1', 'approach2'] : ['approach1', 'approach2', 'approach3'];
            for (const value of approaches) element('option', {value}, owner.approach);
            for (const value of ['default', 'alternative', 'none']) element('option', {value}, owner.interpolation);
            for (const key of ['approach', 'method', 'interpolation']) {
                const select = owner[key], placeholder = element('option', {value: ''});
                placeholder.parentElement = select; select.children.unshift(placeholder);
                select.setAttribute('data-explicit-analysis-choice', key); select.required = true;
                if (blankCombinedChoices) select.value = '';
                element('p', {id: select.id + '-error', 'data-error-for': select.id, hidden: ''}, select.parentElement);
            }
        }
        controls.relationship = field("combined_relationship", "on", assessment, "input", "checkbox");
        controls.relationship.checked = true;
        const relationshipGroup = element("div", {"data-combined-relationship": ""}, assessment);
        const timeGroup = element("div", {"data-combined-evaluation": "time"}, relationshipGroup);
        controls.times = field("combined_evaluation_times", "0,2,4", timeGroup);
        const responseGroup = element("div", {"data-combined-evaluation": "response"}, relationshipGroup);
        controls.levels = field("combined_response_levels", ".9,.5,.1", responseGroup);
        controls.target = field("combined_assess_target", "on", assessment, "input", "checkbox");
        controls.target.checked = false;
        const targetGroup = element("div", {"data-combined-target": ""}, assessment);
        controls.targetFile = field("combined-target-file", "", targetGroup, "input", "file", "combined_prediction");
        const ivivcAdvanced = element("div", {"data-combined-ivivc-advanced": ""}, group);
        controls.intervalDraws = field("combined_interval_draws", "8", ivivcAdvanced);
        controls.randomInitialization = field('combined_random_initialization', 'on', ivivcAdvanced, 'input', 'checkbox');
        controls.randomInitialization.checked = false;
        controls.randomStartsGroup = element('div', {'data-combined-random-starts': '', hidden: ''}, ivivcAdvanced);
        controls.randomStarts = field('combined_random_starts', '25', controls.randomStartsGroup, 'input', 'number');
        element('p', {id: 'combined_random_starts-error', 'data-error-for': 'combined_random_starts', hidden: ''}, controls.randomStartsGroup);
        controls.referenceDraws = calibrationControls ? calibrationControls.referenceDraws : field("reference_draws", "4", details);
        const candidatesGroup = element("fieldset", {id: "combined-candidates", "data-combined-candidates": "", "data-max-candidates": "100"}, group);
        if (sweeps) {
            const limits = element("script", {id: "combined-workload-limits", type: "application/json"}, root);
            limits.textContent = JSON.stringify({candidates: 100, recovery_candidate_simulations: 20000,
                ivivc_candidate_simulations: 20000, ivivc_propagation_draws: 10000000,
                ivivc_point_draws: 100000000});
            const sweep = controls.sweep = {sides: {}};
            sweep.enabled = field("combined_sweep_enabled", "on", candidatesGroup, "input", "checkbox");
            sweep.enabled.checked = true;
            const sweepControls = element("div", {"data-combined-sweep-controls": ""}, candidatesGroup);
            sweep.mode = field("combined_sweep_mode", "matched", sweepControls, "select");
            for (const mode of ["matched", "in_vitro", "in_vivo", "independent"]) element("option", {value: mode}, sweep.mode);
            for (const [key, suffix, value] of [["times", "number_of_times", "3, 4, 5"],
                                               ["replicates", "replicates", "1, 2, 3"]]) {
                const shared = element("div", {"data-combined-sweep-shared": ""}, sweepControls);
                sweep[key] = field("combined_sweep_" + suffix, value, shared);
            }
            for (const side of ["in_vitro", "in_vivo"]) {
                const row = element("fieldset", {"data-combined-sweep-side": side}, sweepControls);
                const label = element("legend", {"data-combined-sweep-side-label": side}, row);
                const times = field("combined_sweep_" + side + "_number_of_times", "3, 4, 5", row);
                const replicates = field("combined_sweep_" + side + "_replicates", "1, 2, 3", row);
                sweep.sides[side] = {row, label, times, replicates};
            }
            sweep.unavailable = element("p", {"data-combined-sweep-unavailable": ""}, candidatesGroup);
            sweep.summary = element("p", {"data-combined-sweep-summary": ""}, candidatesGroup);
            controls.namedDetails = element("details", {id: "combined-named-designs", "data-combined-named-designs": ""}, candidatesGroup);
            const namedSummary = element("summary", {}, controls.namedDetails);
            controls.namedSummary = element("span", {"data-combined-named-summary": ""}, namedSummary);
        }
        const namedParent = controls.namedDetails || candidatesGroup;
        controls.add = element("button", {type: "button", "data-add-combined-candidate": ""}, namedParent);
        for (let index = 0; index < 6; index++) {
            const prefix = "combined_candidate_" + index + "_";
            const row = element("fieldset", {"data-combined-candidate": String(index),
                "data-combined-active": String(index === 0 && !sweeps)}, namedParent);
            const name = field(prefix + "name", "Design " + (index + 1), row);
            element("p", {id: name.id + "-error", "data-error-for": name.id, hidden: ""}, row);
            const sides = {};
            for (const side of ["in_vitro", "in_vivo"]) {
                const container = element("div", {"data-combined-candidate-side": side}, row);
                const kind = field(prefix + side + "_kind", "manual", container, "select");
                const manual = element("div", {"data-combined-schedule-side": side,
                    "data-combined-schedule-kind": "manual"}, container);
                const times = field(prefix + side + "_times", "0,4,8", manual);
                const generated = element("div", {"data-combined-schedule-side": side,
                    "data-combined-schedule-kind": "generated"}, container);
                const count = field(prefix + side + "_number_of_times", "3", generated);
                const replicates = field(prefix + side + "_replicates", "3", container);
                sides[side] = {kind, times, count, replicates};
            }
            const combinationsGroup = element("div", {"data-combined-replicate-combinations": ""}, row);
            const combinations = field(prefix + "replicate_combinations", "corresponding", combinationsGroup, "select");
            element("option", {value: "corresponding"}, combinations);
            element("option", {value: "all"}, combinations);
            const replicateSummary = element("p", {"data-combined-replicate-summary": ""}, row);
            const remove = element("button", {type: "button", "data-remove-combined-candidate": String(index)}, row);
            controls.candidates.push({row, name, sides, combinations, replicateSummary, remove});
        }
        controls.expansionSummary = element("p", {"data-combined-expansion-summary": ""}, candidatesGroup);
        if (sweeps) {
            controls.workloadSummary = element("p", {"data-combined-workload-summary": ""}, candidatesGroup);
            controls.workloadNote = element("p", {"data-combined-workload-note": ""}, candidatesGroup);
        }
        controls.generate = element("button", {id: "generate-combined-candidates", type: "button",
            "data-generation-url": mountPrefix + "/generate-candidates"}, group);
        controls.generationToggle = element("button", {id: "toggle-combined-generation-preview", type: "button",
            "aria-controls": "combined-generation-content", "aria-expanded": "false", hidden: ""}, group);
        controls.generationStatus = element("p", {id: "combined-generation-status"}, group);
        controls.generationContent = element("div", {id: "combined-generation-content"}, group);
        controls.copyButton = index => element("button", {type: "button",
            "data-copy-generated-candidate": String(index)}, controls.generationContent);
    }
    const errors = {};
    for (const field of [task, sourceField, environment, simulations, seed]) {
        errors[field.id] = element("p", {id: field.id + "-error", "data-error-for": field.id, hidden: ""}, inputs);
    }
    const requestStatus = element("p", {id: "design-request-status"}, navigationFeedback);
    const results = element("section", {id: "design-results", hidden: ""}, root);
    const resultsHeading = element("h2", {id: "design-results-heading", tabindex: "-1"}, results);
    const content = element("div", {id: "design-results-content"}, results);
    content.innerHTML = "<p>No comparison yet.</p>";

    document.getElementById = id => root.id === id ? root :
        root.querySelectorAll("[id]").find(node => node.id === id) || null;
    document.createElement = tag => element(tag, {});
    if (blankCombinedModels) {
        for (const select of form.querySelectorAll('select').filter(node =>
            node.name.startsWith('combined_') && node.name.endsWith('_model'))) {
            const placeholder = element('option', {value: ''});
            placeholder.parentElement = select;
            select.children.unshift(placeholder);
            select.value = '';
        }
    }
    const requests = [];

    class SubmittedFormData {
        constructor(submittedForm) {
            this.items = [];
            const fields = [...submittedForm.querySelectorAll("input, select, textarea"),
                ...root.querySelectorAll('[form]').filter(field => field.getAttribute('form') === submittedForm.id &&
                    !submittedForm.contains(field))];
            for (const field of fields) {
                if (field.disabled || !field.name) continue;
                if (["checkbox", "radio"].includes(field.getAttribute("type")) && !field.checked) continue;
                if (field.getAttribute("type") === "file") {
                    this.items.push([field.name, field.files[0] || {name: "", size: 0, lastModified: 0}]);
                } else this.items.push([field.name, field.value]);
            }
        }
        entries() { return this.items[Symbol.iterator](); }
    }

    const context = vm.createContext({
        document,
        window: {DesignPlots: plots, DesignScheduleInspection: inspection, DesignRecoveryInspection: recovery,
                 DesignPerformanceInspection: performance,
                 DesignCalibrationRecovery: calibrationRecovery,
                 DesignCalibrationOutputs: calibrationOutputs, DesignModelEquations: equations},
        FormData: SubmittedFormData,
        TextDecoder: liveProgress ? TextDecoder : undefined,
        ReadableStream: liveProgress ? ReadableStream : undefined,
        CustomEvent: class {
            constructor(type, options = {}) { this.type = type; Object.assign(this, options); }
        },
        fetch(url, options) {
            return new Promise((resolve, reject) => requests.push({url, options, resolve, reject}));
        },
    });
    vm.runInContext(combinedInputsSource, context, {filename: "design-combined-inputs.js"});
    vm.runInContext(combinedOverviewSource, context, {filename: "design-combined-overview.js"});
    vm.runInContext(combinedMapSource, context, {filename: "design-combined-map.js"});
    vm.runInContext(startingPointsSource, context, {filename: "design-combined-starting-points.js"});
    vm.runInContext(calculationProgressSource, context, {filename: "design-calculation-progress.js"});
    if (overview !== undefined) context.window.DesignCombinedOverview = overview;
    if (calculationMap !== undefined) context.window.DesignCombinedMap = calculationMap;
    if (startingPoints !== undefined) context.window.DesignCombinedStartingPoints = startingPoints;
    vm.runInContext(source, context, {filename: "design.js"});

    async function emit(node, type, extra = {}) {
        const event = {type, target: node, defaultPrevented: false, preventDefault() { this.defaultPrevented = true; }, ...extra};
        const ancestors = [];
        for (let parent = node; parent; parent = parent.parentElement) ancestors.push(parent);
        const pending = [];
        for (const parent of ancestors) for (const listener of parent.listeners[type] || []) pending.push(listener(event));
        await Promise.all(pending);
        return event;
    }

    async function successfulCalculation(html = "<section>Calculated original settings</section>") {
        const response = emit(form, "submit", {submitter: calculate});
        requests.at(-1).resolve({ok: true, json: async () => ({ok: true, html})});
        await response;
    }

    return {root, form, task, sourceField, sourceGroups, fileInputs, calibrationGroup, environment,
        calibrationFile, details, simulations, seed, inputs, results, content, summary,
        requestStatus, errors, requests, document, inputsButton, resultsButton, emit,
        navigation, studySection, calibrationSection, combinedSection, commonSection, studyHeading, calibrationHeading,
        calculationHeading, outerDetails, comparisonStatus, taskLabel, sectionSelect, sectionLinks, sectionControls, operationFeedback, operationText, resultsHeading,
        calculate, completed, planningGroup, observationKind, observationValue, minimumSd, profileFile,
        availability, successfulCalculation, submitted: () => new Map(new SubmittedFormData(form).entries()),
        ivivcGroup, scalingGroup, ivivcApproach, ivivcModel, ivivcMethod, ivivcPair,
        interpolation, scalingModel, extrapolation, ivivcTarget, ratioFile,
        measuredMode, completedError, completedFile, completedScaleHelp, firstMode, firstTime, futurePolicy, addTiming, timingRows,
        alternativesDetails, timingDetails, advancedTimeDetails, includeEven, manualSchedules,
        fixedTimes, baselineTime, excludedTimes, alternativeSummary, timingSummary, advancedSummary, studyEndpoints,
        calibration: calibrationControls, combined: combinedControls};
}

function calculationStream() {
    let controller;
    const response = new Response(new ReadableStream({start(value) { controller = value; }}),
        {headers: {'content-type': 'application/x-ndjson'}});
    return {response,
        send(event) { controller.enqueue(new TextEncoder().encode(JSON.stringify(event) + '\n')); },
        close() { controller.close(); },
        fail() { controller.error(new Error('connection lost')); },
    };
}

const calculationTick = () => new Promise(setImmediate);
const calculationUpdate = {type: 'progress', stage: 'simulating', completed: 1, total: 4,
    candidate_index: 1, candidate_count: 2, assessment: 'in_vivo', assessment_completed: 1, assessment_total: 2};

test('Combined initialization defaults to model starts and submits random counts only when enabled', async () => {
    const page = fixture({combined: true, initialTask: 'combined'}), controls = page.combined;
    assert.equal(controls.randomInitialization.disabled, true);
    assert.equal(controls.randomStarts.disabled, true);
    controls.ivivc.checked = true; await page.emit(controls.ivivc, 'change');
    assert.equal(controls.randomInitialization.disabled, false);
    assert.equal(controls.randomInitialization.checked, false);
    assert.equal(controls.randomStarts.disabled, true);
    assert.equal(controls.randomStartsGroup.hidden, true);
    assert.equal(page.submitted().has('combined_random_initialization'), false);
    assert.equal(page.submitted().has('combined_random_starts'), false);
    assert.match(controls.overview.sections.study_analysis.textContent, /IVIVC initialization: Model-derived starts only/);
    controls.randomInitialization.checked = true; await page.emit(controls.randomInitialization, 'change');
    assert.equal(controls.randomStarts.disabled, false);
    assert.equal(controls.randomStartsGroup.hidden, false);
    assert.equal(page.submitted().get('combined_random_initialization'), 'on');
    assert.equal(page.submitted().get('combined_random_starts'), '25');
    controls.randomStarts.value = '7'; await page.emit(controls.randomStarts, 'input');
    assert.match(controls.overview.sections.study_analysis.textContent, /7 additional random starts per fitted model/);
    assert.ok(setupLink(page, 'combined_random_initialization'));
    assert.equal(setupLink(page, 'combined_random_starts').dataset.setupSection, 'design-calculation-heading');
    assert.equal(page.requests.length, 0);
});

test('random-start choices survive assessment, approach and task switches without submitting inactive values', async () => {
    const page = fixture({combined: true, initialTask: 'combined'}), controls = page.combined;
    controls.ivivc.checked = true; controls.randomInitialization.checked = true;
    controls.randomStarts.value = '9'; await page.emit(controls.ivivc, 'change');
    controls.approach.value = 'approach1'; controls.method.value = 'time_mapping';
    await page.emit(controls.approach, 'change');
    assert.equal(page.submitted().get('combined_random_starts'), '9');
    controls.ivivc.checked = false; await page.emit(controls.ivivc, 'change');
    assert.equal(page.submitted().has('combined_random_starts'), false);
    assert.equal(page.submitted().has('combined_random_initialization'), false);
    assert.equal(controls.randomInitialization.checked, true);
    controls.ivivc.checked = true; await page.emit(controls.ivivc, 'change');
    assert.equal(page.submitted().get('combined_random_starts'), '9');
    page.task.value = 'study'; await page.emit(page.task, 'change');
    assert.equal(page.submitted().has('combined_random_starts'), false);
    page.task.value = 'combined'; await page.emit(page.task, 'change');
    assert.equal(page.submitted().get('combined_random_starts'), '9');
    controls.randomInitialization.checked = false; controls.randomStarts.value = 'inactive invalid';
    await page.emit(controls.randomInitialization, 'change');
    assert.equal(page.submitted().has('combined_random_starts'), false);
    assert.match(controls.overview.sections.study_analysis.textContent, /Model-derived starts only/);
    assert.doesNotMatch(controls.overview.issueList.textContent, /random starts/);
});

test('active invalid random counts receive attention in the IVIVC setup and map entries', async () => {
    const page = fixture({combined: true, initialTask: 'combined'}), controls = page.combined;
    controls.ivivc.checked = true; controls.randomInitialization.checked = true;
    controls.randomStarts.value = '201'; await page.emit(controls.ivivc, 'change');
    assert.match(controls.overview.sections.study_analysis.textContent, /Review the additional random-start count/);
    const issue = setupIssues(page, 'study_analysis').find(item => item.textContent.includes('1 to 200'));
    assert.ok(issue);
    assert.ok(controls.map.body.textContent.includes('1 to 200'));
    controls.randomStarts.value = '25'; await page.emit(controls.randomStarts, 'input');
    assert.doesNotMatch(controls.overview.issueList.textContent, /1 to 200/);
    assert.doesNotMatch(controls.map.body.textContent, /1 to 200/);
    assert.match(controls.map.body.textContent, /25 additional random starts per fitted model/);
    controls.randomStarts.value = ''; await page.emit(controls.randomStarts, 'input');
    assert.match(controls.overview.issueList.textContent, /Enter the additional random-start count/);
    controls.randomInitialization.checked = false; await page.emit(controls.randomInitialization, 'change');
    assert.doesNotMatch(controls.overview.issueList.textContent, /random-start count/);
});

test('Combined streams real counters at mounted URLs and keeps results until the terminal payload', async () => {
    const page = fixture({combined: true, initialTask: 'combined', mountPrefix: '/tools/design'});
    await page.successfulCalculation('<p>Earlier result</p>');
    await page.emit(page.inputsButton, 'click');
    const submitted = page.emit(page.form, 'submit');
    const stream = calculationStream();
    assert.equal(page.requests.at(-1).url, '/tools/design/calculate');
    assert.equal(page.requests.at(-1).options.headers.Accept, 'application/x-ndjson, application/json');
    page.requests.at(-1).resolve(stream.response);
    stream.send({type: 'progress', stage: 'preparing', completed: 0, total: null});
    await calculationTick();
    assert.match(page.operationText.textContent, /Preparing source curves/);
    stream.send(calculationUpdate); await calculationTick();
    assert.match(page.operationText.textContent, /Processed 1 \/ 4.*Design 1 \/ 2.*In vivo curve recovery/);
    assert.equal(page.content.innerHTML, '<p>Earlier result</p>');
    assert.equal(page.operationFeedback.hidden, false);
    assert.equal(page.form.getAttribute('aria-busy'), 'true');
    stream.send({type: 'progress', stage: 'summarizing', completed: 4, total: 4}); await calculationTick();
    assert.match(page.operationText.textContent, /Summarizing results/);
    assert.equal(page.content.innerHTML, '<p>Earlier result</p>');
    stream.send({type: 'result', ok: true, html: '<p>New result</p>'}); stream.close();
    await submitted;
    assert.equal(page.content.innerHTML, '<p>New result</p>');
    assert.equal(page.results.hidden, false);
    assert.equal(page.operationFeedback.hidden, true);
    assert.equal(page.form.getAttribute('aria-busy'), 'false');
});

test('progress leaves input freshness, submitted settings and manual navigation under user control', async () => {
    for (const edit of [false, true]) {
        const page = fixture({combined: true, initialTask: 'combined'});
        await page.successfulCalculation('<p>Earlier result</p>');
        await page.emit(page.inputsButton, 'click');
        const submitted = page.emit(page.form, 'submit');
        const request = page.requests.at(-1), originalSeed = new Map(request.options.body.entries()).get('random_seed');
        const stream = calculationStream(); request.resolve(stream.response);
        if (edit) {
            page.seed.value = '777'; await page.emit(page.seed, 'input');
        } else {
            await page.emit(page.resultsButton, 'click');
            await page.emit(page.inputsButton, 'click');
        }
        const focus = page.document.activeElement, scrolls = page.document.scrolls.length;
        stream.send(calculationUpdate); await calculationTick();
        assert.equal(page.inputs.hidden, false);
        assert.equal(page.document.activeElement, focus);
        assert.equal(page.document.scrolls.length, scrolls);
        assert.equal(new Map(request.options.body.entries()).get('random_seed'), originalSeed);
        stream.send({type: 'result', ok: true, html: '<p>Submitted settings result</p>'}); stream.close();
        await submitted;
        assert.equal(page.inputs.hidden, false);
        if (edit) assert.match(page.requestStatus.textContent, /Inputs changed/);
        else assert.match(page.requestStatus.textContent, /calculated/);
    }
});

test('stream failures and calculation errors retain previous results and clear only calculation activity', async () => {
    for (const failure of ['connection', 'truncated', 'terminal']) {
        const page = fixture({combined: true, initialTask: 'combined'});
        await page.successfulCalculation('<p>Earlier result</p>');
        const submitted = page.emit(page.form, 'submit');
        const stream = calculationStream(); page.requests.at(-1).resolve(stream.response);
        await page.emit(page.root, 'design-request-activity', {detail: {
            key: 'import:other-file', active: true, message: 'Reading another file…',
        }});
        stream.send(calculationUpdate); await calculationTick();
        assert.match(page.operationText.textContent, /1 other request/);
        if (failure === 'connection') stream.fail();
        else {
            if (failure === 'terminal') stream.send({type: 'result', ok: false,
                errors: [{field_id: 'combined-candidates', message: 'Candidate calculation failed.'}]});
            stream.close();
        }
        await submitted;
        assert.equal(page.content.innerHTML, '<p>Earlier result</p>');
        assert.equal(page.operationFeedback.hidden, false);
        assert.equal(page.operationText.textContent, 'Reading another file…');
        assert.equal(page.form.getAttribute('aria-busy'), 'false');
        assert.match(page.requestStatus.textContent, /Earlier displayed results remain available/);
        await page.emit(page.root, 'design-request-activity', {detail: {key: 'import:other-file', active: false}});
        assert.equal(page.operationFeedback.hidden, true);
    }
});

test('Combined uses the JSON calculation fallback when streaming APIs are unavailable', async () => {
    const page = fixture({combined: true, initialTask: 'combined', liveProgress: false});
    await page.successfulCalculation('<p>JSON result</p>');
    assert.equal(page.requests.at(-1).options.headers.Accept, 'application/json');
    assert.equal(page.content.innerHTML, '<p>JSON result</p>');
});

test('explicit Calculate and implicit Enter submit only calculations at standalone and mounted URLs', async () => {
    for (const mountPrefix of ['', '/tools/design']) {
        const page = fixture({planning: true, mountPrefix});
        const file = {name: 'reference.csv', size: 42, lastModified: 123};
        page.fileInputs.measured.files = [file];
        // Preserve attribute-based routing even if a future named control
        // shadows a native form property again.
        page.form.action = {tagName: 'BUTTON'};
        assert.equal(page.calculate.getAttribute('name'), null);
        assert.equal(page.calculate.getAttribute('formaction'), null);
        await page.successfulCalculation('<p>First comparison</p>');
        assert.equal(page.requests.at(-1).url, mountPrefix + '/calculate');
        assert.equal(typeof page.requests.at(-1).url, 'string');
        assert.equal(page.comparisonStatus.dataset.state, 'current');
        assert.equal(page.fileInputs.measured.files[0], file);
        await page.emit(page.inputsButton, 'click');
        const implicit = page.emit(page.form, 'submit');
        assert.equal(page.requests.at(-1).url, mountPrefix + '/calculate');
        page.requests.at(-1).resolve({ok: true, json: async () => ({ok: true, html: '<p>Replacement comparison</p>'})});
        await implicit;
        assert.equal(page.content.innerHTML, '<p>Replacement comparison</p>');
        assert.equal(page.document.activeElement, page.resultsHeading);
        assert.equal(page.fileInputs.measured.files[0], file);
        assert.equal(page.calculate.textContent, 'Recalculate');
    }
});

test("task and reference changes enable only active inputs without fetching", async () => {
    const page = fixture();
    assert.equal(page.root.dataset.ready, "true");
    assert.equal(page.calculate.disabled, false);
    assert.equal(page.inputs.hidden, false);
    assert.equal(page.results.hidden, true);
    assert.equal(page.fileInputs.measured.disabled, false);
    assert.equal(page.fileInputs.ivivc.disabled, true);
    assert.equal(page.fileInputs.scaling.disabled, true);
    assert.equal(page.environment.disabled, true);

    page.sourceField.value = "scaling";
    await page.emit(page.sourceField, "change");
    assert.equal(page.sourceGroups.scaling.hidden, false);
    assert.equal(page.fileInputs.scaling.disabled, false);
    assert.equal(page.fileInputs.measured.disabled, true);

    page.task.value = "calibration";
    await page.emit(page.task, "change");
    assert.equal(page.environment.disabled, false);
    assert.equal(page.calibrationFile.disabled, false);
    assert.equal(page.sourceField.disabled, true);
    assert(Object.values(page.fileInputs).every(field => field.disabled));

    page.task.value = "study";
    await page.emit(page.task, "change");
    assert.equal(page.fileInputs.scaling.disabled, false);
    assert.equal(page.calibrationFile.disabled, true);
    page.seed.value = "999";
    await page.emit(page.seed, "input");
    assert.equal(page.requests.length, 0);
});

test("successful calculation replaces only results and preserves selected File objects", async () => {
    const page = fixture();
    const file = {name: "measurements.csv", size: 42, lastModified: 123};
    const fileInput = page.fileInputs.measured;
    fileInput.files = [file];
    const response = page.emit(page.form, "submit");
    assert.equal(page.requests.length, 1);
    assert.equal(page.requests[0].url, "/calculate");
    assert.equal(page.requests[0].options.method, "POST");
    assert.equal(page.requests[0].options.headers.Accept, "application/json");
    assert.equal(Array.from(page.requests[0].options.body.entries()).find(([name]) => name === "measured_file")[1], file);

    page.requests[0].resolve({ok: true, json: async () => ({ok: true, html: "<section>Measured comparison</section>"})});
    await response;
    assert.equal(page.content.innerHTML, "<section>Measured comparison</section>");
    assert.equal(page.document.getElementById("design-setup-form"), page.form);
    assert.equal(page.document.getElementById("measured-file"), fileInput);
    assert.equal(fileInput.files[0], file);
    assert.equal(page.results.hidden, false);
    assert.equal(page.inputs.hidden, true);
    assert.equal(page.document.activeElement, page.resultsHeading);
    assert.match(page.comparisonStatus.textContent, /^Current$/);

    await page.emit(page.inputsButton, "click");
    page.simulations.value = "120";
    await page.emit(page.simulations, "input");
    assert.match(page.comparisonStatus.textContent, /Inputs changed/);
    assert.equal(page.content.innerHTML, "<section>Measured comparison</section>");
    assert.equal(page.requests.length, 1);
    page.simulations.value = "100";
    await page.emit(page.simulations, "input");
    assert.match(page.comparisonStatus.textContent, /^Current$/);
});

test("server validation links errors, opens advanced fields, and retains earlier results", async () => {
    const page = fixture();
    await page.successfulCalculation();
    const previous = page.content.innerHTML;
    await page.emit(page.inputsButton, "click");
    page.seed.value = "invalid";
    const failed = page.emit(page.form, "submit");
    page.requests.at(-1).resolve({ok: false, json: async () => ({ok: false, errors: [
        {field_id: "random_seed", message: "Enter a whole-number seed."},
        {field_id: "random_seed", message: "The seed must be nonnegative."},
    ]})});
    await failed;
    assert.equal(page.content.innerHTML, previous);
    assert.equal(page.summary.hidden, false);
    assert.equal(page.document.activeElement, page.summary);
    assert.equal(page.seed.getAttribute("aria-invalid"), "true");
    assert.equal(page.errors.random_seed.hidden, false);
    assert.match(page.errors.random_seed.textContent, /whole-number.*nonnegative/);
    assert.match(page.seed.getAttribute("aria-describedby"), /random-seed-help/);
    assert.equal(page.seed.getAttribute("aria-describedby").split(/\s+/).filter(id => id === "random_seed-error").length, 1);
    assert.equal(page.inputs.hidden, false);
    const link = page.summary.querySelectorAll("a")[0];
    const clicked = await page.emit(link, "click");
    assert.equal(clicked.defaultPrevented, true);
    assert.equal(page.details.open, true);
    assert.equal(page.document.activeElement, page.seed);

    page.seed.value = "12345";
    await page.successfulCalculation("<section>Corrected comparison</section>");
    assert.equal(page.summary.hidden, true);
    assert.equal(page.seed.getAttribute("aria-invalid"), "false");
    assert.equal(page.errors.random_seed.hidden, true);
    assert.equal(page.seed.getAttribute("aria-describedby"), "random-seed-help");
});

test("network and malformed-response failures preserve existing content and release the form", async () => {
    for (const failure of ["network", "invalid-json", "missing-html"]) {
        const page = fixture();
        await page.successfulCalculation("<section>Retained comparison</section>");
        const request = page.emit(page.form, "submit");
        if (failure === "network") page.requests.at(-1).reject(new Error("offline"));
        if (failure === "invalid-json") page.requests.at(-1).resolve({ok: false, json: async () => { throw new Error("not JSON"); }});
        if (failure === "missing-html") page.requests.at(-1).resolve({ok: true, json: async () => ({ok: true})});
        await request;
        assert.equal(page.content.innerHTML, "<section>Retained comparison</section>");
        assert.equal(page.calculate.disabled, false);
        assert.equal(page.form.getAttribute("aria-busy"), "false");
        assert.equal(page.summary.hidden, false);
        assert.match(page.summary.textContent, /connection/);
        await page.emit(page.resultsButton, "click");
        assert.equal(page.results.hidden, false);
    }
});

test("only one calculation request runs at a time and busy state is restored", async () => {
    const page = fixture();
    const first = page.emit(page.form, "submit");
    assert.equal(page.calculate.disabled, true);
    assert.equal(page.form.getAttribute("aria-busy"), "true");
    await page.emit(page.form, "submit");
    assert.equal(page.requests.length, 1);
    page.requests[0].resolve({ok: true, json: async () => ({ok: true, html: "<p>First comparison</p>"})});
    await first;
    assert.equal(page.calculate.disabled, false);
    assert.equal(page.form.getAttribute("aria-busy"), "false");
    await page.successfulCalculation("<p>Second comparison</p>");
    assert.equal(page.requests.length, 2);
    assert.equal(page.content.innerHTML, "<p>Second comparison</p>");
});

test("editing while a request runs retains captured settings and leaves current inputs visible", async () => {
    const page = fixture();
    const pending = page.emit(page.form, "submit");
    assert.equal(Array.from(page.requests[0].options.body.entries()).find(([name]) => name === "random_seed")[1], "12345");
    page.seed.value = "999";
    await page.emit(page.seed, "input");
    page.requests[0].resolve({ok: true, json: async () => ({ok: true, html: "<section>Submitted random seed: 12345</section>"})});
    await pending;
    assert.equal(page.seed.value, "999");
    assert.equal(page.content.innerHTML, "<section>Submitted random seed: 12345</section>");
    assert.equal(page.inputs.hidden, false);
    assert.equal(page.results.hidden, true);
    assert.match(page.requestStatus.textContent, /Inputs changed during the request/);
    assert.match(page.comparisonStatus.textContent, /^Inputs changed$/);
    await page.emit(page.resultsButton, "click");
    assert.equal(page.content.innerHTML, "<section>Submitted random seed: 12345</section>");
});

test("failed submitted settings do not mark changed or inactive fields as invalid", async () => {
    const page = fixture();
    await page.successfulCalculation("<section>Retained comparison</section>");
    const pending = page.emit(page.form, "submit");
    page.task.value = "calibration";
    await page.emit(page.task, "change");
    page.requests.at(-1).resolve({ok: false, json: async () => ({ok: false, errors: [
        {field_id: "reference_source", message: "Invalid submitted reference source."},
    ]})});
    await pending;
    assert.equal(page.content.innerHTML, "<section>Retained comparison</section>");
    assert.equal(page.task.value, "calibration");
    assert.equal(page.sourceField.disabled, true);
    assert.notEqual(page.sourceField.getAttribute("aria-invalid"), "true");
    assert.equal(page.summary.querySelectorAll("a").length, 0);
    assert.match(page.summary.textContent, /Inputs changed during the request/);
    assert.equal(page.inputs.hidden, false);
});

test("calculation posts the mounted form to its own endpoint and preserves selected files", async () => {
    const page = fixture({planning: true});
    const file = {name: "reference.csv", size: 42, lastModified: 123};
    page.fileInputs.measured.files = [file];
    assert.equal(page.calculate.disabled, false);
    const pending = page.emit(page.form, "submit", {submitter: page.calculate});
    assert.equal(page.requests[0].url, "/calculate");
    assert.equal(page.requests[0].options.method, "POST");
    assert.equal(Array.from(page.requests[0].options.body.entries()).find(([name]) => name === "measured_file")[1], file);
    assert.equal(page.calculate.disabled, true);
    await page.emit(page.form, "submit");
    assert.equal(page.requests.length, 1);
    page.requests[0].resolve({ok: true, json: async () => ({ok: true, html: "<section>Curve recovery</section>"})});
    await pending;
    assert.equal(page.content.innerHTML, "<section>Curve recovery</section>");
    assert.equal(page.fileInputs.measured.files[0], file);
    assert.equal(page.results.hidden, false);
    assert.equal(page.document.activeElement, page.resultsHeading);
    assert.match(page.comparisonStatus.textContent, /^Current$/);
    assert.equal(page.calculate.disabled, false);
});

test('non-calculation submitters cannot replace or recertify an earlier comparison', async () => {
    const page = fixture({planning: true});
    await page.successfulCalculation('<section>Simulation seed 12345</section>');
    await page.emit(page.inputsButton, 'click');
    page.seed.value = '999';
    await page.emit(page.seed, 'change');
    const requests = page.requests.length;
    const ignored = await page.emit(page.form, 'submit', {submitter: page.addTiming});
    assert.equal(ignored.defaultPrevented, true);
    assert.equal(page.requests.length, requests);
    assert.equal(page.content.innerHTML, '<section>Simulation seed 12345</section>');
    assert.equal(page.comparisonStatus.dataset.state, 'stale');
    assert.match(page.comparisonStatus.textContent, /^Inputs changed$/);
});

test("successful calculations dispose the previous plot and initialize the inserted result", async () => {
    const calls = [];
    const plots = {
        purge(node) { calls.push(['purge', node, node.innerHTML]); },
        initialize(node) { calls.push(['initialize', node, node.innerHTML]); },
        resize(node) { calls.push(['resize', node, node.hidden]); },
    };
    const page = fixture({planning: true, plots});
    const file = {name: 'reference.csv', size: 12, lastModified: 1};
    page.fileInputs.measured.files = [file];
    const previous = page.content.innerHTML;
    await page.successfulCalculation('<section>Interactive reference</section>');
    assert.deepEqual(calls.map(call => call[0]), ['purge', 'initialize', 'resize']);
    assert.equal(calls[0][1], page.content);
    assert.equal(calls[0][2], previous);
    assert.equal(calls[1][2], '<section>Interactive reference</section>');
    assert.equal(calls[2][1], page.results);
    assert.equal(calls[2][2], false, 'Resize must happen after the result view becomes visible.');
    assert.equal(page.fileInputs.measured.files[0], file);
    assert.equal(page.requests.length, 1);
});

test("failed calculations retain the previous rendered plot without disposing it", async () => {
    const calls = [];
    const plots = Object.fromEntries(['purge', 'initialize', 'resize'].map(action =>
        [action, () => calls.push(action)]));
    const page = fixture({planning: true, plots});
    await page.successfulCalculation('<section>Keep this figure</section>');
    calls.length = 0;
    const pending = page.emit(page.form, 'submit', {submitter: page.calculate});
    page.requests.at(-1).resolve({ok: false, json: async () => ({ok: false,
        errors: [{field_id: 'random_seed', message: 'Check the seed.'}]})});
    await pending;
    assert.deepEqual(calls, []);
    assert.equal(page.content.innerHTML, '<section>Keep this figure</section>');
});

test("schedule inspection is disposed before replacement and initialized before plots", async () => {
    const calls = [];
    const inspection = Object.fromEntries(['dispose', 'initialize'].map(action =>
        [action, node => calls.push(['inspection-' + action, node.innerHTML])]));
    const plots = Object.fromEntries(['purge', 'initialize', 'resize'].map(action =>
        [action, node => calls.push(['plots-' + action, node.innerHTML])]));
    const page = fixture({planning: true, plots, inspection});
    const previous = page.content.innerHTML;
    await page.successfulCalculation('<section>Schedules and timelines</section>');
    assert.deepEqual(calls.map(call => call[0]), [
        'inspection-dispose', 'plots-purge', 'inspection-initialize', 'plots-initialize', 'plots-resize',
    ]);
    assert.equal(calls[0][1], previous);
    assert.equal(calls[2][1], '<section>Schedules and timelines</section>');
    calls.length = 0;
    await page.emit(page.inputsButton, 'click');
    await page.emit(page.resultsButton, 'click');
    assert.deepEqual(calls.map(call => call[0]), ['plots-resize']);
    const pending = page.emit(page.form, 'submit', {submitter: page.calculate});
    page.requests.at(-1).resolve({ok: false, json: async () => ({ok: false,
        errors: [{field_id: 'random_seed', message: 'Check the seed.'}]})});
    await pending;
    assert.deepEqual(calls.map(call => call[0]), ['plots-resize']);
});

test("an inspection initialization failure preserves the successful calculated result", async () => {
    const page = fixture({planning: true, inspection: {
        dispose() { throw new Error('Old inspection cleanup failed.'); },
        initialize() { throw new Error('Inspection display unavailable.'); },
    }});
    await page.successfulCalculation('<section>Retained numerical results</section>');
    assert.equal(page.content.innerHTML, '<section>Retained numerical results</section>');
    assert.equal(page.summary.hidden, true);
    assert.match(page.requestStatus.textContent, /comparison calculated/);
});

test("comparison displays subscribe before shared schedule selection and survive failed requests", async () => {
    const calls = [];
    const controller = prefix => Object.fromEntries(['dispose', 'initialize'].map(action =>
        [action, () => calls.push(prefix + '-' + action)]));
    const plots = Object.fromEntries(['purge', 'initialize', 'resize'].map(action =>
        [action, () => calls.push('plots-' + action)]));
    const page = fixture({planning: true, plots, inspection: controller('schedules'),
        recovery: controller('recovery'), performance: controller('performance'),
        calibrationRecovery: controller('calibration'), calibrationOutputs: controller('outputs')});
    await page.successfulCalculation('<section>Shared timeline and recovery display</section>');
    assert.deepEqual(calls, ['performance-dispose', 'recovery-dispose', 'schedules-dispose', 'outputs-dispose', 'calibration-dispose', 'plots-purge',
        'performance-initialize', 'recovery-initialize', 'schedules-initialize', 'outputs-initialize', 'calibration-initialize', 'plots-initialize', 'plots-resize']);
    calls.length = 0;
    const pending = page.emit(page.form, 'submit', {submitter: page.calculate});
    page.requests.at(-1).resolve({ok: false, json: async () => ({ok: false,
        errors: [{field_id: 'random_seed', message: 'Check the seed.'}]})});
    await pending;
    assert.deepEqual(calls, []);
    assert.equal(page.content.innerHTML, '<section>Shared timeline and recovery display</section>');
});

test("a failed recovery controller cannot prevent schedule inspection or successful results", async () => {
    const calls = [];
    const page = fixture({planning: true,
        recovery: {dispose() { throw new Error('Recovery cleanup unavailable.'); },
            initialize() { throw new Error('Recovery unavailable.'); }},
        inspection: {dispose() { calls.push('dispose'); }, initialize() { calls.push('initialize'); }},
    });
    await page.successfulCalculation('<section>Numerical recovery summaries</section>');
    assert.deepEqual(calls, ['dispose', 'initialize']);
    assert.equal(page.summary.hidden, true);
    assert.match(page.requestStatus.textContent, /comparison calculated/);
});

test("workspace navigation preserves plots and resizes without a new calculation", async () => {
    const calls = [];
    const plots = Object.fromEntries(['purge', 'initialize', 'resize'].map(action =>
        [action, () => calls.push(action)]));
    const page = fixture({planning: true, plots});
    await page.successfulCalculation('<section>Numerical plot</section>');
    calls.length = 0;
    assert.equal(page.content.innerHTML, '<section>Numerical plot</section>');
    const status = page.comparisonStatus.textContent;
    const requests = page.requests.length;
    calls.length = 0;
    await page.emit(page.inputsButton, 'click');
    await page.emit(page.resultsButton, 'click');
    assert.deepEqual(calls, ['resize']);
    assert.equal(page.requests.length, requests);
    assert.equal(page.comparisonStatus.textContent, status);
});

test("plot initialization errors cannot turn successful calculations into failed requests", async () => {
    for (const asynchronous of [false, true]) {
        const page = fixture({planning: true, plots: {
            purge() { throw new Error('Old plot cleanup failed.'); },
            initialize() {
                if (asynchronous) return Promise.reject(new Error('Plot unavailable.'));
                throw new Error('Plot unavailable.');
            },
            resize() { throw new Error('Plot unavailable.'); },
        }});
        await page.successfulCalculation('<section>Numerical result and static figure</section>');
        assert.equal(page.content.innerHTML, '<section>Numerical result and static figure</section>');
        assert.equal(page.results.hidden, false);
        assert.equal(page.summary.hidden, true);
        assert.equal(page.calculate.disabled, false);
        assert.match(page.comparisonStatus.textContent, /^Current$/);
        assert.match(page.requestStatus.textContent, /comparison calculated/);
    }
});

test("calculation availability follows source and completed-study choices without running requests", async () => {
    const page = fixture({planning: true});
    for (const mode of ["ivivc", "scaling"]) {
        page.sourceField.value = mode;
        await page.emit(page.sourceField, "change");
        assert.equal(page.calculate.disabled, false);
        assert.equal(page.observationKind.disabled, false);
        assert.match(page.availability.textContent, /selected reference source/);
    }
    page.sourceField.value = "measured";
    await page.emit(page.sourceField, "change");
    assert.equal(page.calculate.disabled, false);
    page.completed.checked = true;
    await page.emit(page.completed, "change");
    assert.equal(page.calculate.disabled, false);
    assert.equal(page.observationValue.disabled, false);
    assert.equal(page.completedFile.disabled, false);
    assert.equal(page.fileInputs.measured.disabled, true);
    assert.equal(page.requests.length, 0);
    assert.match(page.availability.textContent, /additional sampling/);
    page.completed.checked = false;
    await page.emit(page.completed, "change");
    assert.equal(page.calculate.disabled, false);
    page.task.value = "calibration";
    await page.emit(page.task, "change");
    assert.equal(page.calculate.disabled, false);
    assert.equal(page.observationValue.disabled, true);
    assert.equal(page.requests.length, 0);
});

test("only the selected future-error controls are submitted after repeated visibility updates", async () => {
    const page = fixture({planning: true});
    assert.equal(page.observationValue.disabled, false);
    assert.equal(page.minimumSd.disabled, true);
    assert.equal(page.profileFile.disabled, true);
    const label = page.document.getElementById("observation_value-label");
    assert.match(label.textContent, /SD/);
    page.observationValue.value = ".08";
    page.observationKind.value = "constant_cv";
    await page.emit(page.observationKind, "change");
    assert.match(label.textContent, /CV/);
    assert.equal(page.observationValue.value, ".08");
    assert.equal(page.observationValue.disabled, false);
    assert.equal(page.minimumSd.disabled, false);
    page.observationKind.value = "time_profile_sd";
    await page.emit(page.observationKind, "change");
    assert.equal(page.observationValue.disabled, true);
    assert.equal(page.minimumSd.disabled, true);
    assert.equal(page.profileFile.disabled, false);
    page.seed.value = "456";
    await page.emit(page.seed, "change");
    const pending = page.emit(page.form, "submit", {submitter: page.calculate});
    const names = Array.from(page.requests[0].options.body.entries()).map(([name]) => name);
    assert(names.includes("profile_file"));
    assert(!names.includes("observation_value"));
    assert(!names.includes("minimum_sd"));
    page.requests[0].resolve({ok: true, json: async () => ({ok: true, html: "<p>Profile calculation</p>"})});
    await pending;
});

test("a completed calculation retains submitted settings when the current draft changes", async () => {
    const page = fixture({planning: true});
    const pending = page.emit(page.form, "submit", {submitter: page.calculate});
    page.seed.value = "999";
    await page.emit(page.seed, "input");
    page.requests[0].resolve({ok: true, json: async () => ({ok: true, html: "<section>Seed 12345</section>"})});
    await pending;
    assert.equal(page.seed.value, "999");
    assert.equal(page.content.innerHTML, "<section>Seed 12345</section>");
    assert.equal(page.inputs.hidden, false);
    assert.match(page.comparisonStatus.textContent, /^Inputs changed$/);
    assert.match(page.requestStatus.textContent, /Inputs changed during the request/);
});

test("a same-name replacement File makes calculation output stale and prevents obsolete field errors", async () => {
    const page = fixture({planning: true});
    page.fileInputs.measured.files = [{name: "reference.csv", size: 42, lastModified: 123}];
    await page.successfulCalculation("<section>Original file results</section>");
    const pending = page.emit(page.form, "submit", {submitter: page.calculate});
    page.fileInputs.measured.files = [{name: "reference.csv", size: 42, lastModified: 123}];
    await page.emit(page.fileInputs.measured, "change");
    page.requests.at(-1).resolve({ok: false, json: async () => ({ok: false, errors: [
        {field_id: "random_seed", message: "An obsolete field error"},
    ]})});
    await pending;
    assert.equal(page.content.innerHTML, "<section>Original file results</section>");
    assert.match(page.comparisonStatus.textContent, /^Inputs changed$/);
    assert.notEqual(page.seed.getAttribute("aria-invalid"), "true");
    assert.equal(page.summary.querySelectorAll("a").length, 0);
    assert.match(page.summary.textContent, /Inputs changed during the request/);
    assert.equal(page.calculate.disabled, false);
});

test("failed recalculations retain the earlier numerical result", async () => {
    for (const failure of ["network", "invalid-json", "missing-html", "validation"]) {
        const page = fixture({planning: true});
        await page.successfulCalculation("<section>Earlier comparison</section>");
        const pending = page.emit(page.form, "submit", {submitter: page.calculate});
        const request = page.requests.at(-1);
        if (failure === "network") request.reject(new Error("offline"));
        if (failure === "invalid-json") request.resolve({ok: false, json: async () => { throw new Error("not JSON"); }});
        if (failure === "missing-html") request.resolve({ok: true, json: async () => ({ok: true})});
        if (failure === "validation") request.resolve({ok: false, json: async () => ({ok: false, errors: [{field_id: "random_seed", message: "Invalid seed"}]})});
        await pending;
        assert.equal(page.content.innerHTML, "<section>Earlier comparison</section>");
        assert.equal(page.form.getAttribute("aria-busy"), "false");
        assert.equal(page.calculate.disabled, false);
        assert.match(page.summary.textContent, /study comparison/);
    }
});

test("other reference sources keep shared planning controls active and submit only their own inputs", async () => {
    const page = fixture({planning: true});
    const target = {name: "target.csv", size: 20, lastModified: 1};
    const ratios = {name: "ratios.csv", size: 30, lastModified: 2};
    page.ivivcTarget.files = [target];
    page.ratioFile.files = [ratios];
    page.sourceField.value = "ivivc";
    await page.emit(page.sourceField, "change");
    assert.equal(page.ivivcGroup.hidden, false);
    assert.equal(page.scalingGroup.hidden, true);
    assert.equal(page.ivivcApproach.disabled, false);
    assert.equal(page.scalingModel.disabled, true);
    assert.equal(page.observationKind.disabled, false);
    let pending = page.emit(page.form, "submit", {submitter: page.calculate});
    let values = new Map(page.requests.at(-1).options.body.entries());
    assert.equal(values.get("prediction_file"), target);
    assert(!values.has("measured_file"));
    assert(!values.has("time_scale_file"));
    assert(!values.has("scaling_model"));
    page.requests.at(-1).resolve({ok: true, json: async () => ({ok: true, html: "<p>IVIVC comparison</p>"})});
    await pending;
    page.sourceField.value = "scaling";
    await page.emit(page.sourceField, "change");
    assert.equal(page.ivivcApproach.disabled, true);
    assert.equal(page.scalingModel.disabled, false);
    assert.equal(page.extrapolation.checked, false);
    pending = page.emit(page.form, "submit", {submitter: page.calculate});
    values = new Map(page.requests.at(-1).options.body.entries());
    assert.equal(values.get("time_scale_file"), ratios);
    assert(!values.has("prediction_file"));
    assert(!values.has("ivivc_approach"));
    assert(!values.has("scaling_allow_extrapolation"));
    page.requests.at(-1).resolve({ok: true, json: async () => ({ok: true, html: "<p>Scaled comparison</p>"})});
    await pending;
    assert.equal(page.ivivcTarget.files[0], target);
    assert.equal(page.ratioFile.files[0], ratios);
});

test("IVIVC approach changes filter compatible choices and retain each approach's selections", async () => {
    const page = fixture({planning: true});
    page.sourceField.value = "ivivc";
    await page.emit(page.sourceField, "change");
    assert.equal(page.interpolation.disabled, true);
    page.ivivcPair.in_vitro.value = "exponential_normalized";
    page.ivivcPair.in_vivo.value = "stretched_exponential";
    page.ivivcMethod.value = "tau_ratio";
    await page.emit(page.ivivcMethod, "change");
    page.ivivcApproach.value = "approach1";
    await page.emit(page.ivivcApproach, "change");
    assert.equal(page.ivivcModel.value, "exponential");
    assert.equal(page.ivivcMethod.value, "time_mapping");
    assert.equal(page.interpolation.disabled, false);
    assert(page.ivivcMethod.querySelectorAll("option").filter(option => !option.disabled)
        .every(option => option.dataset.ivivcMethodApproach === "approach1"));
    assert.equal(page.ivivcModel.disabled, false);
    assert.equal(page.ivivcPair.in_vitro.disabled, true);
    page.ivivcModel.value = "linear";
    page.ivivcApproach.value = "approach3";
    await page.emit(page.ivivcApproach, "change");
    assert.equal(page.ivivcModel.disabled, true);
    assert.equal(page.ivivcMethod.value, "value_scaling");
    assert.equal(page.interpolation.disabled, false);
    page.ivivcMethod.value = "time_scaling";
    page.ivivcApproach.value = "approach2";
    await page.emit(page.ivivcApproach, "change");
    assert.equal(page.ivivcPair.in_vitro.value, "exponential_normalized");
    assert.equal(page.ivivcPair.in_vivo.value, "stretched_exponential");
    assert.equal(page.ivivcMethod.value, "tau_ratio");
    assert.equal(page.ivivcModel.disabled, true);
    assert.equal(page.ivivcPair.in_vivo.disabled, false);
    assert.equal(page.interpolation.disabled, true);
    page.ivivcApproach.value = "approach3";
    await page.emit(page.ivivcApproach, "change");
    assert.equal(page.ivivcMethod.value, "time_scaling");
    assert.equal(page.ivivcPair.in_vitro.disabled, true);
    assert.equal(page.ivivcPair.in_vivo.disabled, true);
    page.ivivcApproach.value = "approach1";
    await page.emit(page.ivivcApproach, "change");
    assert.equal(page.ivivcModel.value, "linear");
    assert.equal(page.requests.length, 0);
});

test("Approach 3 excludes a model and Approach 2 excludes interpolation from calculation", async () => {
    const page = fixture({planning: true});
    page.sourceField.value = "ivivc";
    page.ivivcApproach.value = "approach3";
    await page.emit(page.sourceField, "change");
    let pending = page.emit(page.form, "submit", {submitter: page.calculate});
    let values = new Map(page.requests.at(-1).options.body.entries());
    assert.equal(values.get("ivivc_method"), "value_scaling");
    assert.equal(values.get("ivivc_interpolation"), "default");
    assert(!values.has("ivivc_model"));
    assert(!values.has("ivivc_in_vitro_model"));
    assert(!values.has("ivivc_in_vivo_model"));
    page.requests.at(-1).resolve({ok: true, json: async () => ({ok: true, html: "<p>Deterministic reference</p>"})});
    await pending;
    page.ivivcApproach.value = "approach2";
    await page.emit(page.ivivcApproach, "change");
    pending = page.emit(page.form, "submit", {submitter: page.calculate});
    values = new Map(page.requests.at(-1).options.body.entries());
    assert.equal(values.get("ivivc_in_vitro_model"), "exponential");
    assert.equal(values.get("ivivc_in_vivo_model"), "exponential");
    assert(!values.has("ivivc_model"));
    assert.equal(values.get("ivivc_method"), "value_ratio");
    assert(!values.has("ivivc_interpolation"));
    page.requests.at(-1).resolve({ok: true, json: async () => ({ok: true, html: "<p>Weighted reference</p>"})});
    await pending;
    page.ivivcApproach.value = "approach1";
    await page.emit(page.ivivcApproach, "change");
    page.ivivcModel.value = "linear";
    await page.emit(page.ivivcModel, "change");
    await page.successfulCalculation();
    values = new Map(page.requests.at(-1).options.body.entries());
    assert.equal(values.get("ivivc_model"), "linear");
    assert(!values.has("ivivc_in_vitro_model"));
    assert(!values.has("ivivc_in_vivo_model"));
});

test("changing reference source during calculation keeps its successful output labeled with original inputs", async () => {
    const page = fixture({planning: true});
    page.sourceField.value = "ivivc";
    await page.emit(page.sourceField, "change");
    const pending = page.emit(page.form, "submit", {submitter: page.calculate});
    page.sourceField.value = "scaling";
    await page.emit(page.sourceField, "change");
    page.requests.at(-1).resolve({ok: true, json: async () => ({ok: true, html: "<p>Submitted IVIVC reference</p>"})});
    await pending;
    assert.equal(page.content.innerHTML, "<p>Submitted IVIVC reference</p>");
    assert.equal(page.sourceField.value, "scaling");
    assert.equal(page.scalingModel.disabled, false);
    assert.equal(page.inputs.hidden, false);
    assert.match(page.comparisonStatus.textContent, /^Inputs changed$/);
    assert.equal(page.calculate.disabled, false);
    assert.equal(page.requests.length, 1);
});

test("adaptive measured modes retain files and submit the correct reference role", async () => {
    const page = fixture({planning: true});
    const prior = {name: "prior.csv", size: 123, lastModified: 1};
    const completed = {name: "completed.csv", size: 90, lastModified: 2};
    const priorGroup = page.root.querySelector("[data-measured-prior]");
    const legend = priorGroup.querySelector("legend");
    const originalLabel = legend.textContent;
    const priorHelp = priorGroup.querySelector("[data-separate-prior-help]");
    const completedGroup = page.root.querySelector("[data-completed-dataset]");
    assert.equal(priorGroup.hidden, false);
    assert.equal(priorHelp.hidden, true);
    assert.equal(completedGroup.hidden, true);
    page.fileInputs.measured.files = [prior];
    page.completedFile.files = [completed];
    page.completed.checked = true;
    await page.emit(page.completed, "change");
    assert.equal(page.measuredMode.disabled, false);
    assert.equal(page.completedError.disabled, false);
    assert.equal(page.measuredMode.value, "refit_completed");
    assert.equal(priorGroup.hidden, true);
    assert.equal(priorHelp.hidden, true);
    assert.equal(page.fileInputs.measured.disabled, true);
    assert.equal(completedGroup.hidden, false);
    assert.match(page.completedScaleHelp.textContent, /original scale/);
    let pending = page.emit(page.form, "submit", {submitter: page.calculate});
    let values = new Map(page.requests.at(-1).options.body.entries());
    assert.equal(values.get("measured_adaptive_mode"), "refit_completed");
    assert.equal(values.get("completed_target_file"), completed);
    assert(!values.has("measured_file"));
    assert.equal(values.get("completed_error_mode"), "supplied");
    page.requests.at(-1).resolve({ok: true, json: async () => ({ok: true, html: "<p>Refit completed observations</p>"})});
    await pending;
    page.measuredMode.value = "reweight_prior";
    page.completedError.value = "future_model";
    await page.emit(page.measuredMode, "change");
    assert.match(page.completedScaleHelp.textContent, /already on the analyzed/);
    assert.equal(priorGroup.hidden, false);
    assert.equal(priorHelp.hidden, false);
    assert.equal(legend.textContent, priorGroup.dataset.separatePriorLabel);
    assert.equal(page.fileInputs.measured.disabled, false);
    assert.equal(completedGroup.hidden, false);
    assert.equal(page.fileInputs.measured.files[0], prior);
    assert.equal(page.completedFile.files[0], completed);
    pending = page.emit(page.form, "submit", {submitter: page.calculate});
    values = new Map(page.requests.at(-1).options.body.entries());
    assert.equal(values.get("measured_file"), prior);
    assert.equal(values.get("completed_target_file"), completed);
    assert.equal(values.get("completed_error_mode"), "future_model");
    page.requests.at(-1).resolve({ok: true, json: async () => ({ok: true, html: "<p>Updated prior</p>"})});
    await pending;
    for (const alternative of ["ivivc", "scaling"]) {
        page.sourceField.value = alternative;
        await page.emit(page.sourceField, "change");
        assert.equal(priorGroup.hidden, true);
        assert.equal(priorHelp.hidden, true);
        assert.equal(page.fileInputs.measured.disabled, true);
        assert.equal(page.measuredMode.disabled, true);
        assert.equal(completedGroup.hidden, false);
        page.sourceField.value = "measured";
        await page.emit(page.sourceField, "change");
        assert.equal(page.measuredMode.value, "reweight_prior");
        assert.equal(legend.textContent, priorGroup.dataset.separatePriorLabel);
        assert.equal(priorHelp.hidden, false);
        assert.equal(page.fileInputs.measured.files[0], prior);
        assert.equal(page.completedFile.files[0], completed);
    }
    page.completed.checked = false;
    await page.emit(page.completed, "change");
    assert.equal(priorGroup.hidden, false);
    assert.equal(legend.textContent, originalLabel);
    assert.equal(priorHelp.hidden, true);
    assert.equal(completedGroup.hidden, true);
    assert.equal(page.fileInputs.measured.disabled, false);
    assert.equal(page.completedFile.disabled, true);
    assert.equal(page.measuredMode.disabled, true);
    assert.equal(page.completedError.disabled, true);
});

test("latest-completed grid starts and gap-filling policy are explicit without changing stored times", async () => {
    const page = fixture({planning: true});
    page.completed.checked = true;
    page.firstTime.value = "3";
    page.firstMode.value = "latest_completed";
    page.futurePolicy.value = "gap_fill";
    await page.emit(page.completed, "change");
    assert.equal(page.firstTime.disabled, true);
    const pending = page.emit(page.form, "submit", {submitter: page.calculate});
    const values = new Map(page.requests.at(-1).options.body.entries());
    assert.equal(values.get("first_time_mode"), "latest_completed");
    assert.equal(values.get("future_policy"), "gap_fill");
    assert(!values.has("first_time"));
    page.requests.at(-1).resolve({ok: false, json: async () => ({ok: false, errors: [{message: "Check sampling choices."}]})});
    await pending;
    page.firstMode.value = "specified";
    await page.emit(page.firstMode, "change");
    assert.equal(page.firstTime.disabled, false);
    assert.equal(page.firstTime.value, "3");
    page.sourceField.value = "ivivc";
    await page.emit(page.sourceField, "change");
    assert.equal(page.measuredMode.disabled, true);
    assert.equal(page.completedError.disabled, false);
    assert.match(page.completedScaleHelp.textContent, /update the separate prior once/);
});

test("timing editor submits active numeric or milestone controls and removes rows without losing their settings", async () => {
    const page = fixture({planning: true});
    assert(page.timingRows.every(item => item.row.hidden && item.kind.disabled));
    await page.emit(page.addTiming, "click");
    const first = page.timingRows[0], second = page.timingRows[1];
    assert.equal(first.row.hidden, false);
    assert.equal(page.document.activeElement, first.kind);
    first.bounds.upper.mode.value = "milestone";
    first.bounds.upper.fraction.value = ".5";
    first.bounds.upper.quantile.value = ".25";
    await page.emit(first.bounds.upper.mode, "change");
    await page.emit(page.addTiming, "click");
    second.kind.value = "latest_before";
    second.bounds.upper.time.value = "20";
    await page.emit(second.kind, "change");
    const pending = page.emit(page.form, "submit", {submitter: page.calculate});
    const values = new Map(page.requests.at(-1).options.body.entries());
    assert.equal(values.get("timing_0_kind"), "window");
    assert.equal(values.get("timing_0_upper_fraction"), ".5");
    assert.equal(values.get("timing_0_upper_quantile"), ".25");
    assert(!values.has("timing_0_upper_time"));
    assert.equal(values.get("timing_1_kind"), "latest_before");
    assert.equal(values.get("timing_1_upper_time"), "20");
    assert(!values.has("timing_1_minimum_count"));
    assert(!values.has("timing_1_count_scope"));
    assert(!values.has("timing_2_kind"));
    page.requests.at(-1).resolve({ok: true, json: async () => ({ok: true, html: "<p>Timing comparison</p>"})});
    await pending;
    await page.emit(first.remove, "click");
    assert.equal(first.kind.disabled, true);
    assert.equal(second.kind.disabled, false);
    assert.match(page.comparisonStatus.textContent, /Inputs changed/);
    await page.emit(page.addTiming, "click");
    assert.equal(first.bounds.upper.mode.value, "milestone");
    assert.equal(first.bounds.upper.quantile.value, ".25");
    assert.equal(first.bounds.upper.time.disabled, true);
});

test("timing slots remain bounded and inactive requirements stay disabled across task changes", async () => {
    const page = fixture({planning: true});
    for (let index = 0; index < 8; index++) await page.emit(page.addTiming, "click");
    assert.equal(page.addTiming.disabled, true);
    assert.equal(page.timingRows.filter(item => !item.row.hidden).length, 8);
    await page.emit(page.timingRows[3].remove, "click");
    assert.equal(page.addTiming.disabled, false);
    page.task.value = "calibration";
    await page.emit(page.task, "change");
    assert(page.timingRows.every(item => item.kind.disabled));
    assert.equal(page.addTiming.disabled, true);
    page.task.value = "study";
    await page.emit(page.task, "change");
    assert.equal(page.timingRows[0].kind.disabled, false);
    assert.equal(page.timingRows[3].kind.disabled, true);
    assert.equal(page.requests.length, 0);
});

test("timing validation targets current controls and ignores obsolete errors after removal", async () => {
    const page = fixture({planning: true});
    await page.successfulCalculation();
    const previous = page.content.innerHTML;
    await page.emit(page.addTiming, "click");
    const row = page.timingRows[0];
    row.bounds.upper.mode.value = "milestone";
    row.bounds.upper.quantile.value = "2";
    await page.emit(row.bounds.upper.mode, "change");
    let pending = page.emit(page.form, "submit", {submitter: page.calculate});
    page.requests.at(-1).resolve({ok: false, json: async () => ({ok: false, errors: [
        {field_id: "timing_0_upper_quantile", message: "Use a quantile between zero and one."},
    ]})});
    await pending;
    assert.equal(row.bounds.upper.quantile.getAttribute("aria-invalid"), "true");
    assert.equal(page.content.innerHTML, previous);
    pending = page.emit(page.form, "submit", {submitter: page.calculate});
    await page.emit(row.remove, "click");
    page.requests.at(-1).resolve({ok: false, json: async () => ({ok: false, errors: [
        {field_id: "timing_0_upper_quantile", message: "Obsolete error."},
    ]})});
    await pending;
    assert.notEqual(row.bounds.upper.quantile.getAttribute("aria-invalid"), "true");
    assert(!page.summary.textContent.includes("Obsolete error."));
    assert.equal(page.content.innerHTML, previous);
});

test("calibration comparison enables only the varied environments and their active source roles", async () => {
    const page = fixture({planning: true, calibration: true});
    const cal = page.calibration, vitro = cal.sides.in_vitro, vivo = cal.sides.in_vivo;
    assert.equal(cal.approach.disabled, true);
    page.task.value = "calibration";
    await page.emit(page.task, "change");
    assert.equal(page.calculate.disabled, false);
    assert.equal(page.observationValue.disabled, true);
    assert.equal(page.sourceField.disabled, true);
    assert.equal(cal.referenceDraws.disabled, false);
    assert.equal(vitro.mode.disabled, true);
    assert.equal(vitro.existing.disabled, false);
    assert.equal(vitro.source.value, "existing");
    assert.equal(vitro.sourceFile.disabled, true);
    assert.equal(vitro.value.disabled, true);
    assert.equal(vivo.mode.disabled, false);
    assert.equal(vivo.existing.disabled, true);
    assert.equal(vivo.source.value, "file");
    assert.equal(vivo.sourceFile.disabled, false);
    assert.equal(vivo.value.disabled, false);
    assert.equal(vivo.history.disabled, true);
    assert.equal(cal.candidates[0].sides.in_vitro.replicates.disabled, true);
    assert.equal(cal.candidates[0].sides.in_vivo.replicates.disabled, false);
    vivo.mode.value = "additions";
    vivo.source.value = "existing";
    await page.emit(vivo.mode, "change");
    assert.equal(vivo.existing.disabled, false);
    assert.equal(vivo.history.disabled, false);
    assert.equal(vivo.sourceFile.disabled, true);
    vivo.source.value = "none";
    await page.emit(vivo.source, "change");
    assert.notEqual(vivo.source.value, "none");
    vitro.source.value = "none";
    await page.emit(vitro.source, "change");
    assert.equal(vitro.model.disabled, true);
    assert.equal(vitro.first.disabled, true);
    assert.equal(vitro.existing.disabled, false);
    assert.equal(page.requests.length, 0);
});

test("calibration measurement models exclude inactive fields and preserve selected files", async () => {
    const page = fixture({planning: true, calibration: true});
    const cal = page.calibration, vitro = cal.sides.in_vitro, vivo = cal.sides.in_vivo;
    const historical = {name: "historical.csv", size: 30, lastModified: 1};
    const source = {name: "expected.csv", size: 40, lastModified: 2};
    const profile = {name: "precision.csv", size: 15, lastModified: 3};
    vivo.existing.files = [historical];
    vivo.sourceFile.files = [source];
    vivo.profile.files = [profile];
    page.task.value = "calibration";
    page.environment.value = "both";
    await page.emit(page.task, "change");
    vivo.mode.value = "additions";
    vivo.observation.value = "time_profile_sd";
    vitro.observation.value = "constant_cv";
    await page.emit(vivo.observation, "change");
    assert.equal(vivo.profile.disabled, false);
    assert.equal(vivo.value.disabled, true);
    assert.equal(vivo.minimum.disabled, true);
    assert.equal(vitro.minimum.disabled, false);
    assert.match(page.document.getElementById("cal_in_vitro_observation_value-label").textContent, /CV/);
    assert.match(page.document.getElementById("cal_in_vivo_observation_value-label").textContent, /SD/);
    let pending = page.emit(page.form, "submit", {submitter: page.calculate});
    let values = new Map(page.requests.at(-1).options.body.entries());
    assert.equal(values.get(vivo.existing.name), historical);
    assert.equal(values.get(vivo.sourceFile.name), source);
    assert.equal(values.get(vivo.profile.name), profile);
    assert(!values.has(vivo.value.name));
    assert(!values.has(vivo.minimum.name));
    assert.equal(values.get(vitro.minimum.name), ".001");
    assert(!values.has("observation_kind"));
    page.requests.at(-1).resolve({ok: true, json: async () => ({ok: true, html: "<p>Calibration uncertainty</p>"})});
    await pending;
    page.environment.value = "in_vitro";
    await page.emit(page.environment, "change");
    assert.equal(vivo.profile.disabled, true);
    assert.equal(vivo.value.disabled, true);
    assert.equal(vivo.existing.disabled, false);
    assert.equal(vivo.profile.files[0], profile);
    assert.equal(vivo.sourceFile.files[0], source);
    assert.equal(vivo.existing.files[0], historical);
});

test("calibration approach and target choices submit compatible assessment controls", async () => {
    const page = fixture({planning: true, calibration: true});
    const cal = page.calibration;
    page.task.value = "calibration";
    await page.emit(page.task, "change");
    assert.equal(cal.times.disabled, false);
    assert.equal(cal.levels.disabled, true);
    assert.equal(cal.interpolation.disabled, true);
    assert.equal(cal.targetFile.disabled, true);
    cal.pair.in_vitro.value = "exponential_normalized";
    cal.pair.in_vivo.value = "stretched_exponential";
    cal.method.value = "observed_response_inverse";
    cal.target.checked = true;
    await page.emit(cal.method, "change");
    assert.equal(cal.times.disabled, true);
    assert.equal(cal.levels.disabled, false);
    assert.equal(cal.targetFile.disabled, false);
    cal.approach.value = "approach1";
    await page.emit(cal.approach, "change");
    assert.equal(cal.method.value, "time_mapping");
    assert.equal(cal.model.value, "exponential");
    assert.equal(cal.model.disabled, false);
    assert.equal(cal.pair.in_vitro.disabled, true);
    cal.model.value = "linear";
    assert.equal(cal.interpolation.disabled, false);
    assert.equal(cal.times.disabled, false);
    assert.equal(cal.levels.disabled, true);
    cal.approach.value = "approach2";
    await page.emit(cal.approach, "change");
    assert.equal(cal.model.disabled, true);
    assert.equal(cal.pair.in_vitro.disabled, false);
    assert.equal(cal.pair.in_vitro.value, "exponential_normalized");
    assert.equal(cal.pair.in_vivo.value, "stretched_exponential");
    assert.equal(cal.method.value, "observed_response_inverse");
    cal.method.value = "tau_ratio";
    await page.emit(cal.method, "change");
    assert.equal(cal.times.disabled, true);
    assert.equal(cal.levels.disabled, true);
    cal.relationship.checked = false;
    await page.emit(cal.relationship, "change");
    assert.equal(cal.targetFile.disabled, false);
    const pending = page.emit(page.form, "submit", {submitter: page.calculate});
    const names = new Map(page.requests.at(-1).options.body.entries());
    assert.equal(names.get("cal_method"), "tau_ratio");
    assert.equal(names.get("cal_ivivc_in_vitro_model"), "exponential_normalized");
    assert.equal(names.get("cal_ivivc_in_vivo_model"), "stretched_exponential");
    assert.equal(names.get("cal_in_vitro_model"), "exponential");
    assert.equal(names.get("cal_in_vivo_model"), "exponential");
    assert(!names.has("cal_model"));
    assert(!names.has("cal_relationship"));
    assert(!names.has("cal_evaluation_times"));
    assert(!names.has("cal_response_levels"));
    assert(!names.has("cal_interpolation"));
    page.requests.at(-1).resolve({ok: true, json: async () => ({ok: true, html: "<p>Target prediction comparison</p>"})});
    await pending;
});

test("calibration candidates retain manual or generated choices while inactive rows stay excluded", async () => {
    const page = fixture({planning: true, calibration: true});
    const cal = page.calibration;
    page.task.value = "calibration";
    await page.emit(page.task, "change");
    assert.equal(cal.candidates[0].remove.disabled, true);
    assert.equal(cal.candidates[1].name.disabled, true);
    await page.emit(cal.add, "click");
    const row = cal.candidates[1], side = row.sides.in_vivo;
    assert.equal(page.document.activeElement, row.name);
    row.name.value = "Generated later times";
    side.kind.value = "generated";
    side.count.value = "7";
    side.times.value = "2,5,8";
    await page.emit(side.kind, "change");
    assert.equal(side.times.disabled, true);
    assert.equal(side.count.disabled, false);
    assert.equal(row.sides.in_vitro.kind.disabled, true);
    await page.emit(row.remove, "click");
    assert.equal(row.name.disabled, true);
    assert.equal(side.count.disabled, true);
    await page.emit(cal.add, "click");
    assert.equal(row.name.value, "Generated later times");
    assert.equal(side.kind.value, "generated");
    assert.equal(side.count.value, "7");
    for (let index = 2; index < 6; index++) await page.emit(cal.add, "click");
    assert.equal(cal.add.disabled, true);
    assert.equal(cal.candidates.filter(item => !item.row.hidden).length, 6);
    const pending = page.emit(page.form, "submit", {submitter: page.calculate});
    const values = new Map(page.requests.at(-1).options.body.entries());
    assert.equal(values.get("cal_candidate_1_in_vivo_number_of_times"), "7");
    assert(!values.has("cal_candidate_1_in_vivo_times"));
    assert(!values.has("cal_candidate_1_in_vitro_times"));
    assert(!values.has("cal_candidate_6_name"));
    page.requests.at(-1).resolve({ok: true, json: async () => ({ok: true, html: "<p>Six candidates</p>"})});
    await pending;
    await page.emit(row.remove, "click");
    assert.match(page.comparisonStatus.textContent, /Inputs changed/);
});

test("calibration errors retain earlier results and do not mark removed candidates invalid", async () => {
    const page = fixture({planning: true, calibration: true});
    const cal = page.calibration;
    page.task.value = "calibration";
    await page.emit(page.task, "change");
    await page.emit(cal.add, "click");
    await page.successfulCalculation("<p>Existing calibration result</p>");
    let pending = page.emit(page.form, "submit", {submitter: page.calculate});
    assert.equal(page.calculate.disabled, true);
    await page.emit(cal.candidates[1].remove, "click");
    page.requests.at(-1).resolve({ok: false, json: async () => ({ok: false, errors: [
        {field_id: "cal_candidate_1_name", message: "Obsolete candidate name error"},
    ]})});
    await pending;
    assert.equal(page.content.innerHTML, "<p>Existing calibration result</p>");
    assert.notEqual(cal.candidates[1].name.getAttribute("aria-invalid"), "true");
    assert(!page.summary.textContent.includes("Obsolete candidate name error"));
    pending = page.emit(page.form, "submit", {submitter: page.calculate});
    page.requests.at(-1).reject(new Error("Request failed"));
    await pending;
    assert.equal(page.content.innerHTML, "<p>Existing calibration result</p>");
    assert.equal(page.calculate.disabled, false);
});

test("a calibration request preserves submitted results when the user returns to study planning", async () => {
    const page = fixture({planning: true, calibration: true});
    const cal = page.calibration;
    const expected = {name: "expected.csv", size: 20, lastModified: 1};
    cal.sides.in_vivo.sourceFile.files = [expected];
    page.task.value = "calibration";
    await page.emit(page.task, "change");
    const pending = page.emit(page.form, "submit", {submitter: page.calculate});
    assert.equal(page.requests.at(-1).url, "/calculate");
    assert.equal(new Map(page.requests.at(-1).options.body.entries()).get("task"), "calibration");
    page.task.value = "study";
    await page.emit(page.task, "change");
    page.requests.at(-1).resolve({ok: true, json: async () => ({ok: true, html: "<p>Submitted calibration candidates</p>"})});
    await pending;
    assert.equal(page.content.innerHTML, "<p>Submitted calibration candidates</p>");
    assert.equal(page.inputs.hidden, false);
    assert.equal(page.observationValue.disabled, false);
    assert.equal(cal.candidates[0].name.disabled, true);
    assert.equal(cal.sides.in_vivo.sourceFile.files[0], expected);
    assert.match(page.comparisonStatus.textContent, /^Inputs changed$/);
    assert.match(page.requestStatus.textContent, /Submitted calibration comparison/);
});

async function generationPage({both = false} = {}) {
    const page = fixture({planning: true, calibration: true});
    page.task.value = 'calibration';
    page.environment.value = both ? 'both' : 'in_vivo';
    await page.emit(page.task, 'change');
    const sides = both ? ['in_vitro', 'in_vivo'] : ['in_vivo'];
    for (const side of sides) page.calibration.candidates[0].sides[side].kind.value = 'generated';
    await page.emit(page.calibration.candidates[0].sides.in_vivo.kind, 'change');
    return page;
}

function generationPayload(schedules = [{candidate_index: 0, side: 'in_vivo', times: [0, 6, 12]}]) {
    return {ok: true, html: '<section>Generated proposed times and source assumptions</section>', schedules};
}

async function successfulGeneration(page, payload = generationPayload()) {
    const pending = page.emit(page.calibration.generate, 'click');
    page.requests.at(-1).resolve({ok: true, json: async () => payload});
    await pending;
    return page.calibration.copyButton(0);
}

test('generation is enabled only for active generated environments', async () => {
    const page = fixture({planning: true, calibration: true});
    const cal = page.calibration;
    assert.equal(cal.generate.disabled, true);
    page.task.value = 'calibration';
    await page.emit(page.task, 'change');
    assert.equal(cal.generate.disabled, true);
    cal.candidates[0].sides.in_vitro.kind.value = 'generated';
    await page.emit(cal.candidates[0].sides.in_vitro.kind, 'change');
    assert.equal(cal.generate.disabled, true);
    cal.candidates[0].sides.in_vivo.kind.value = 'generated';
    await page.emit(cal.candidates[0].sides.in_vivo.kind, 'change');
    assert.equal(cal.generate.disabled, false);
    assert.equal(page.requests.length, 0);
});

test('generation previews without modifying candidates, files, or the saved comparison', async () => {
    const page = await generationPage();
    const cal = page.calibration;
    assert.equal(cal.generationToggle.hidden, true);
    assert.equal(cal.generationContent.hidden, true);
    const file = {name: 'expected.csv', size: 40, lastModified: 2};
    cal.sides.in_vivo.sourceFile.files = [file];
    await page.successfulCalculation('<p>Original comparison remains</p>');
    await page.emit(page.inputsButton, 'click');
    const pending = page.emit(cal.generate, 'click');
    assert.equal(page.requests.at(-1).url, '/generate-candidates');
    assert.equal(new Map(page.requests.at(-1).options.body.entries()).get('cal_in_vivo_source_file'), file);
    assert.equal(page.calculate.disabled, true);
    assert.equal(cal.generate.disabled, true);
    assert.match(cal.generationStatus.textContent, /without calibration simulations/);
    const count = page.requests.length;
    await page.emit(page.form, 'submit', {submitter: page.calculate});
    assert.equal(page.requests.length, count);
    page.requests.at(-1).resolve({ok: true, json: async () => generationPayload()});
    await pending;
    assert.equal(page.content.innerHTML, '<p>Original comparison remains</p>');
    assert.match(cal.generationContent.innerHTML, /Generated proposed times/);
    assert.match(cal.generationStatus.textContent, /match these inputs/);
    assert.equal(cal.candidates[0].sides.in_vivo.kind.value, 'generated');
    assert.equal(cal.candidates[0].sides.in_vivo.times.value, '0,4,12');
    assert.equal(cal.sides.in_vivo.sourceFile.files[0], file);
    assert.equal(page.calculate.disabled, false);
    assert.equal(page.document.activeElement, cal.generationContent);
    assert.equal(cal.generationToggle.hidden, false);
    assert.equal(cal.generationToggle.textContent, 'Hide preview');
    assert.equal(cal.generationToggle.getAttribute('aria-expanded'), 'true');
    const preview = cal.generationContent.innerHTML;
    const requests = page.requests.length;
    await page.emit(cal.generationToggle, 'click');
    assert.equal(cal.generationContent.hidden, true);
    assert.equal(cal.generationToggle.textContent, 'Show preview');
    assert.equal(cal.generationToggle.getAttribute('aria-expanded'), 'false');
    await page.emit(cal.generationToggle, 'click');
    assert.equal(cal.generationContent.hidden, false);
    assert.equal(cal.generationContent.innerHTML, preview);
    assert.equal(page.requests.length, requests);
    assert.equal(page.content.innerHTML, '<p>Original comparison remains</p>');
    assert.match(page.comparisonStatus.textContent, /current/i);
});

test('copying a candidate makes only its generated sides editable and marks the comparison stale', async () => {
    const page = await generationPage({both: true});
    const cal = page.calibration;
    await page.emit(cal.add, 'click');
    const second = cal.candidates[1];
    second.sides.in_vivo.times.value = '2, 8';
    await page.emit(second.sides.in_vivo.times, 'input');
    await page.successfulCalculation('<p>Comparison before copying</p>');
    const copy = await successfulGeneration(page, generationPayload([
        {candidate_index: 0, side: 'in_vitro', times: [0, 3, 12]},
        {candidate_index: 0, side: 'in_vivo', times: [1, 5, 10]},
    ]));
    await page.emit(copy, 'click');
    assert.equal(cal.candidates[0].sides.in_vitro.times.value, '0, 3, 12');
    assert.equal(cal.candidates[0].sides.in_vivo.times.value, '1, 5, 10');
    assert.equal(cal.candidates[0].sides.in_vitro.kind.value, 'manual');
    assert.equal(cal.candidates[0].sides.in_vivo.kind.value, 'manual');
    assert.equal(cal.candidates[0].sides.in_vivo.times.disabled, false);
    assert.equal(second.sides.in_vivo.times.value, '2, 8');
    assert.equal(cal.candidates[0].sides.in_vivo.replicates.value, '3');
    assert.match(cal.generationStatus.textContent, /explicitly specified/);
    assert.match(page.comparisonStatus.textContent, /Inputs changed/);
    assert.equal(page.content.innerHTML, '<p>Comparison before copying</p>');
    assert.equal(copy.disabled, true);
});

test('generation preview becomes stale when a same-name same-size file is replaced', async () => {
    const page = await generationPage();
    const cal = page.calibration;
    const file = {name: 'expected.csv', size: 40, lastModified: 2};
    cal.sides.in_vivo.sourceFile.files = [file];
    const copy = await successfulGeneration(page);
    cal.sides.in_vivo.sourceFile.files = [{...file}];
    await page.emit(cal.sides.in_vivo.sourceFile, 'change');
    assert.equal(copy.disabled, true);
    assert.match(cal.generationStatus.textContent, /Inputs changed/);
    await page.emit(copy, 'click');
    assert.equal(cal.candidates[0].sides.in_vivo.kind.value, 'generated');
    cal.sides.in_vivo.sourceFile.files = [file];
    await page.emit(cal.sides.in_vivo.sourceFile, 'change');
    assert.equal(copy.disabled, false);
});

test('failed generation retains both earlier preview and comparison and restores actions', async () => {
    const page = await generationPage();
    const cal = page.calibration;
    await page.successfulCalculation('<p>Saved comparison</p>');
    await successfulGeneration(page);
    const preview = cal.generationContent.innerHTML;
    await page.emit(cal.generationToggle, 'click');
    let pending = page.emit(cal.generate, 'click');
    assert.equal(cal.generationToggle.disabled, true);
    page.requests.at(-1).resolve({ok: false, json: async () => ({ok: false, errors: [
        {field_id: 'cal_candidate_0_in_vivo_number_of_times', message: 'Too many new times.'},
    ]})});
    await pending;
    assert.equal(cal.generationContent.innerHTML, preview);
    assert.equal(page.content.innerHTML, '<p>Saved comparison</p>');
    assert.match(page.summary.textContent, /Too many new times/);
    assert.equal(page.calculate.disabled, false);
    assert.equal(cal.generate.disabled, false);
    assert.equal(cal.generationContent.hidden, true);
    assert.equal(cal.generationToggle.disabled, false);
    pending = page.emit(cal.generate, 'click');
    page.requests.at(-1).reject(new Error('Connection lost'));
    await pending;
    assert.equal(cal.generationContent.innerHTML, preview);
    assert.equal(page.content.innerHTML, '<p>Saved comparison</p>');
    assert.match(cal.generationStatus.textContent, /Check the connection/);
    assert.equal(cal.generationContent.hidden, true);
});

test('superseded generated times and field errors cannot replace the current draft or preview', async () => {
    const page = await generationPage();
    const cal = page.calibration;
    await successfulGeneration(page);
    const previous = cal.generationContent.innerHTML;
    let pending = page.emit(cal.generate, 'click');
    cal.candidates[0].sides.in_vivo.count.value = '4';
    await page.emit(cal.candidates[0].sides.in_vivo.count, 'input');
    page.requests.at(-1).resolve({ok: true, json: async () => ({...generationPayload(), html: '<p>Obsolete four times</p>'})});
    await pending;
    assert.equal(cal.generationContent.innerHTML, previous);
    assert.match(cal.generationStatus.textContent, /not applied/);
    assert.equal(cal.candidates[0].sides.in_vivo.kind.value, 'generated');
    pending = page.emit(cal.generate, 'click');
    await page.emit(cal.add, 'click');
    page.requests.at(-1).resolve({ok: false, json: async () => ({ok: false, errors: [
        {field_id: 'cal_candidate_0_name', message: 'Obsolete server error'},
    ]})});
    await pending;
    assert.equal(cal.generationContent.innerHTML, previous);
    assert(!page.summary.textContent.includes('Obsolete server error'));
    assert.notEqual(cal.candidates[0].name.getAttribute('aria-invalid'), 'true');
});

test('changing task during generation cannot apply or copy an obsolete calibration preview', async () => {
    const page = await generationPage();
    const cal = page.calibration;
    const pending = page.emit(cal.generate, 'click');
    page.task.value = 'study';
    await page.emit(page.task, 'change');
    page.requests.at(-1).resolve({ok: true, json: async () => generationPayload()});
    await pending;
    assert.equal(cal.generationContent.innerHTML, '');
    assert.equal(cal.generate.disabled, true);
    assert.equal(page.inputs.hidden, false);
    assert.equal(page.calculate.disabled, false);
});

test('persistent comparison status follows calculated inputs and keeps recalculation available in either view', async () => {
    const page = fixture({planning: true});
    assert.equal(page.calculate.getAttribute('form'), page.form.id);
    assert.equal(page.comparisonStatus.dataset.state, 'none');
    await page.successfulCalculation();
    assert.equal(page.comparisonStatus.dataset.state, 'current');
    assert.equal(page.calculate.disabled, false);
    assert.equal(page.results.hidden, false);
    await page.emit(page.inputsButton, 'click');
    page.seed.value = '999';
    await page.emit(page.seed, 'input');
    assert.equal(page.comparisonStatus.dataset.state, 'stale');
    await page.emit(page.resultsButton, 'click');
    assert.equal(page.comparisonStatus.dataset.state, 'stale', 'Viewing results must not certify an earlier numerical comparison.');
    page.seed.value = '12345';
    await page.emit(page.seed, 'input');
    assert.equal(page.comparisonStatus.dataset.state, 'current');
    assert.equal(page.calculate.disabled, false);
});

test('section navigation follows the active task and focuses headings without calculating', async () => {
    const page = fixture({planning: true, calibration: true});
    assert.equal(page.studySection.hidden, false);
    assert.equal(page.calibrationSection.hidden, true);
    assert.equal(page.commonSection.hidden, false);
    await page.emit(page.studySection, 'click');
    assert.equal(page.inputs.hidden, false);
    assert.equal(page.document.activeElement, page.studyHeading);
    assert.equal(page.document.scrolls.at(-1).node, page.studyHeading);
    await page.emit(page.resultsButton, 'click');
    assert.equal(page.results.hidden, false);
    assert.equal(page.studySection.hidden, true);
    assert.equal(page.commonSection.hidden, true);
    assert.equal(page.document.activeElement, page.resultsHeading);
    await page.emit(page.inputsButton, 'click');
    page.task.value = 'calibration';
    await page.emit(page.task, 'change');
    assert.equal(page.studySection.hidden, true);
    assert.equal(page.calibrationSection.hidden, false);
    await page.emit(page.calibrationSection, 'click');
    assert.equal(page.document.activeElement, page.calibrationHeading);
    assert.equal(page.document.scrolls.at(-1).node, page.calibrationHeading);
    assert.equal(page.requests.length, 0);
});

test('comparison navigation follows retained results, omits missing outputs, and supports the section picker', async () => {
    const page = fixture({planning: true, calibration: true});
    await page.successfulCalculation([
        '<h3 id="planning-context-heading">Inputs and interpretation</h3>',
        '<h3 id="planning-settings-heading">Inputs</h3>',
        '<h3 id="planning-result-heading">Interpretation</h3>',
        '<h3 id="planning-performance-heading">Performance</h3>',
        '<h3 id="planning-recovery-heading">Recovery</h3>',
    ].join(''));
    const visible = () => page.sectionLinks.querySelectorAll('[data-design-section]').filter(button => !button.hidden);
    assert.deepEqual(visible().map(button => button.dataset.designSection), [
        'planning-context-heading', 'planning-settings-heading', 'planning-result-heading', 'planning-performance-heading', 'planning-recovery-heading',
    ]);
    const requests = page.requests.length;
    await page.emit(visible().find(button => button.dataset.designSection === 'planning-performance-heading'), 'click');
    assert.equal(page.document.activeElement.id, 'planning-performance-heading');
    assert.equal(page.document.activeElement.getAttribute('tabindex'), '-1');
    page.sectionSelect.value = 'planning-settings-heading';
    await page.emit(page.sectionSelect, 'change');
    assert.equal(page.document.activeElement.id, 'planning-settings-heading');
    assert.equal(page.requests.length, requests);
    await page.emit(page.inputsButton, 'click');
    page.task.value = 'calibration';
    await page.emit(page.task, 'change');
    await page.emit(page.resultsButton, 'click');
    assert.equal(page.comparisonStatus.dataset.state, 'stale');
    assert.ok(visible().every(button => button.dataset.designSection.startsWith('planning-')));
    assert.ok(!page.sectionSelect.querySelectorAll('option').some(option => option.value === 'planning-endpoint-heading'));
    assert.equal(page.requests.length, requests);
});

test('calculation feedback remains visible while the request runs and clears on every outcome', async () => {
    for (const outcome of ['success', 'validation', 'network', 'malformed']) {
        const page = fixture({planning: true});
        const pending = page.emit(page.form, 'submit', {submitter: page.calculate});
        assert.equal(page.operationFeedback.hidden, false);
        assert.match(page.operationText.textContent, /calculat/i);
        assert.equal(page.calculate.disabled, true);
        const request = page.requests.at(-1);
        if (outcome === 'success') request.resolve({ok: true, json: async () => ({ok: true, html: '<p>Calculated</p>'})});
        if (outcome === 'validation') request.resolve({ok: false, json: async () => ({ok: false, errors: [{field_id: 'random_seed', message: 'Check the seed.'}]})});
        if (outcome === 'network') request.reject(new Error('offline'));
        if (outcome === 'malformed') request.resolve({ok: true, json: async () => ({ok: true})});
        await pending;
        assert.equal(page.operationFeedback.hidden, true, outcome);
        assert.equal(page.form.getAttribute('aria-busy'), 'false', outcome);
        assert.equal(page.calculate.disabled, false, outcome);
        if (outcome === 'success') {
            assert.equal(page.document.activeElement, page.resultsHeading);
            assert.equal(page.document.scrolls.at(-1).node, page.resultsHeading);
        } else {
            assert.equal(page.document.activeElement, page.summary);
            assert.equal(page.document.scrolls.at(-1).node, page.summary);
        }
    }
});

test('generation feedback does not certify a numerical comparison', async () => {
    const page = await generationPage();
    assert.equal(page.comparisonStatus.dataset.state, 'none');
    const generation = page.emit(page.calibration.generate, 'click');
    assert.equal(page.operationFeedback.hidden, false);
    assert.match(page.operationText.textContent, /generat/i);
    page.requests.at(-1).reject(new Error('offline'));
    await generation;
    assert.equal(page.operationFeedback.hidden, true);
    assert.equal(page.calculate.disabled, false);
    assert.equal(page.comparisonStatus.dataset.state, 'none');
});

test('concurrent import activity and calculations keep the spinner until every request settles', async () => {
    for (const calculationFirst of [false, true]) {
        const page = fixture({planning: true});
        const activity = (key, active, message) => page.root.dispatchEvent({
            type: 'design-request-activity', detail: {key, active, message},
        });
        activity('import:first', true, 'Reading file columns.');
        activity('import:second', true, 'Preparing data preview.');
        assert.equal(page.operationFeedback.hidden, false);
        activity('import:first', false);
        assert.equal(page.operationFeedback.hidden, false);
        assert.match(page.operationText.textContent, /preview/i);
        const calculation = page.emit(page.form, 'submit', {submitter: page.calculate});
        if (!calculationFirst) activity('import:second', false);
        assert.equal(page.operationFeedback.hidden, false);
        assert.match(page.operationText.textContent, /calculat/i);
        page.requests.at(-1).resolve({ok: true, json: async () => ({ok: true, html: '<p>Calculated</p>'})});
        await calculation;
        if (calculationFirst) {
            assert.equal(page.operationFeedback.hidden, false);
            assert.match(page.operationText.textContent, /preview/i);
            activity('import:second', false);
        }
        assert.equal(page.operationFeedback.hidden, true);
    }
});

test('a completed calculation preserves an editor and scroll position when inputs were changed or changed back', async () => {
    for (const undo of [false, true]) {
        const page = fixture({planning: true});
        page.seed.focus();
        const pending = page.emit(page.form, 'submit', {submitter: page.calculate});
        page.seed.value = '999';
        await page.emit(page.seed, 'input');
        if (undo) {
            page.seed.value = '12345';
            await page.emit(page.seed, 'input');
        }
        const before = page.document.scrolls.length;
        page.requests.at(-1).resolve({ok: true, json: async () => ({ok: true, html: '<p>Submitted settings</p>'})});
        await pending;
        assert.equal(page.inputs.hidden, false);
        assert.equal(page.document.activeElement, page.seed);
        assert.equal(page.document.scrolls.length, before);
        assert.equal(page.comparisonStatus.dataset.state, undo ? 'current' : 'stale');
    }
});

test('manual navigation during calculation is retained after unchanged inputs finish', async () => {
    const page = fixture({planning: true});
    const pending = page.emit(page.form, 'submit', {submitter: page.calculate});
    await page.emit(page.commonSection, 'click');
    const before = page.document.scrolls.length;
    assert.equal(page.document.activeElement, page.calculationHeading);
    page.requests.at(-1).resolve({ok: true, json: async () => ({ok: true, html: '<p>Calculated</p>'})});
    await pending;
    assert.equal(page.inputs.hidden, false);
    assert.equal(page.document.activeElement, page.calculationHeading);
    assert.equal(page.document.scrolls.length, before);
    assert.equal(page.comparisonStatus.dataset.state, 'current');
});

test('validation from comparisons returns to the summary and error links reveal every enclosing details panel', async () => {
    const page = fixture({planning: true});
    await page.successfulCalculation();
    assert.equal(page.inputs.hidden, true);
    await page.emit(page.inputsButton, 'click');
    page.seed.value = 'invalid';
    await page.emit(page.seed, 'input');
    await page.emit(page.resultsButton, 'click');
    const pending = page.emit(page.form, 'submit', {submitter: page.calculate});
    page.requests.at(-1).resolve({ok: false, json: async () => ({ok: false, errors: [
        {field_id: 'random_seed', message: 'Enter a whole-number seed.'},
    ]})});
    await pending;
    assert.equal(page.inputs.hidden, false);
    assert.equal(page.document.activeElement, page.summary);
    assert.equal(page.document.scrolls.at(-1).node, page.summary);
    await page.emit(page.summary.querySelectorAll('a')[0], 'click');
    assert.equal(page.outerDetails.open, true);
    assert.equal(page.details.open, true);
    assert.equal(page.document.activeElement, page.seed);
    assert.equal(page.document.scrolls.at(-1).node, page.seed);
    assert.equal(page.comparisonStatus.dataset.state, 'stale');
});

test('an old validation link cannot focus a setting made inactive by a reference-source change', async () => {
    const page = fixture({planning: true});
    page.sourceField.value = 'ivivc';
    await page.emit(page.sourceField, 'change');
    assert.equal(page.ivivcPair.in_vivo.disabled, false);
    const pending = page.emit(page.form, 'submit', {submitter: page.calculate});
    page.requests.at(-1).resolve({ok: false, json: async () => ({ok: false, errors: [
        {field_id: 'ivivc_in_vivo_model', message: 'Check the in vivo calibration model.'},
    ]})});
    await pending;
    const link = page.summary.querySelectorAll('a')[0];
    assert(link);
    page.sourceField.value = 'measured';
    page.sourceField.focus();
    await page.emit(page.sourceField, 'change');
    assert.equal(page.ivivcPair.in_vivo.disabled, true);
    await page.emit(link, 'click');
    assert.equal(page.inputs.hidden, false);
    assert.equal(page.document.activeElement, page.summary);
    assert.equal(page.document.scrolls.at(-1).node, page.summary);
    assert.match(page.requestStatus.textContent, /no longer active/i);
});

test('closed sampling options keep their existing defaults enabled and included in a calculation', async () => {
    const page = fixture({planning: true});
    for (const section of [page.alternativesDetails, page.timingDetails, page.advancedTimeDetails]) {
        assert.equal(section.open, false);
    }
    for (const field of [page.fixedTimes, page.baselineTime, page.excludedTimes, page.includeEven, page.manualSchedules]) {
        assert.equal(field.disabled, false, field.id);
    }
    assert.equal(page.firstMode.value, 'specified');
    assert.equal(page.firstMode.disabled, true, 'An ongoing-study choice is inactive for a new study.');
    const pending = page.emit(page.form, 'submit', {submitter: page.calculate});
    const values = new Map(page.requests.at(-1).options.body.entries());
    assert.equal(values.get('fixed_times'), '0');
    assert.equal(values.get('baseline_time'), '0');
    assert.equal(values.get('excluded_times'), '');
    assert.equal(values.get('include_even'), 'on');
    assert.equal(values.get('manual_schedules'), '');
    assert.equal(values.get('first_time'), '0');
    assert(!values.has('first_time_mode'));
    assert(!values.has('future_policy'));
    page.requests.at(-1).resolve({ok: true, json: async () => ({ok: true, html: '<p>Default comparison</p>'})});
    await pending;
});

test('custom sampling choices survive closed panels and task or reference switches', async () => {
    const page = fixture({planning: true, calibration: true});
    page.advancedTimeDetails.open = true;
    for (const [field, value] of [[page.fixedTimes, '0, 8'], [page.baselineTime, '2'], [page.excludedTimes, '6, 10']]) {
        field.value = value;
        await page.emit(field, 'input');
    }
    page.completed.checked = true;
    await page.emit(page.completed, 'change');
    page.firstMode.value = 'latest_completed';
    await page.emit(page.firstMode, 'change');
    page.futurePolicy.value = 'gap_fill';
    await page.emit(page.futurePolicy, 'change');
    page.alternativesDetails.open = true;
    page.includeEven.checked = false;
    await page.emit(page.includeEven, 'change');
    page.manualSchedules.value = 'Selected: 0, 4, 8';
    await page.emit(page.manualSchedules, 'input');
    page.alternativesDetails.open = page.advancedTimeDetails.open = false;
    page.task.value = 'calibration';
    await page.emit(page.task, 'change');
    assert.equal(page.fixedTimes.disabled, true);
    page.task.value = 'study';
    await page.emit(page.task, 'change');
    page.sourceField.value = 'ivivc';
    await page.emit(page.sourceField, 'change');
    page.sourceField.value = 'measured';
    await page.emit(page.sourceField, 'change');
    assert.equal(page.alternativesDetails.open, false);
    assert.equal(page.advancedTimeDetails.open, false);
    assert.equal(page.fixedTimes.disabled, false);
    const pending = page.emit(page.form, 'submit', {submitter: page.calculate});
    const values = new Map(page.requests.at(-1).options.body.entries());
    assert.equal(values.get('fixed_times'), '0, 8');
    assert.equal(values.get('baseline_time'), '2');
    assert.equal(values.get('excluded_times'), '6, 10');
    assert.equal(values.get('manual_schedules'), 'Selected: 0, 4, 8');
    assert(!values.has('include_even'));
    assert.equal(values.get('first_time_mode'), 'latest_completed');
    assert.equal(values.get('future_policy'), 'gap_fill');
    assert(!values.has('first_time'));
    page.requests.at(-1).resolve({ok: true, json: async () => ({ok: true, html: '<p>Custom comparison</p>'})});
    await pending;
});

test('sampling summaries follow edited settings and timing rows without changing the entered values', async () => {
    const page = fixture({planning: true});
    assert.match(page.advancedSummary.textContent, /Fixed times: 0.*Milestone baseline: 0.*Excluded times: none/);
    assert.match(page.alternativeSummary.textContent, /Evenly spaced: on.*Manual schedules: 0/);
    assert.equal(page.timingSummary.textContent, '0 requirements');
    for (const [field, value] of [[page.fixedTimes, '0, 8'], [page.baselineTime, '2'], [page.excludedTimes, '6, 10']]) {
        field.value = value;
        await page.emit(field, 'input');
    }
    page.includeEven.checked = false;
    await page.emit(page.includeEven, 'change');
    page.manualSchedules.value = 'Early: 0, 4, 8\n\nLate: 0, 12, 20';
    await page.emit(page.manualSchedules, 'input');
    await page.emit(page.addTiming, 'click');
    assert.equal(page.timingSummary.textContent, '1 requirement');
    await page.emit(page.addTiming, 'click');
    assert.equal(page.timingSummary.textContent, '2 requirements');
    await page.emit(page.timingRows[0].remove, 'click');
    assert.equal(page.timingSummary.textContent, '1 requirement');
    assert.match(page.advancedSummary.textContent, /Fixed times: 0, 8.*Milestone baseline: 2.*Excluded times: 6, 10/);
    assert.match(page.alternativeSummary.textContent, /Evenly spaced: off.*Manual schedules: 2/);
    assert.equal(page.fixedTimes.value, '0, 8');
    assert.equal(page.baselineTime.value, '2');
    assert.equal(page.excludedTimes.value, '6, 10');
    assert.equal(page.manualSchedules.value, 'Early: 0, 4, 8\n\nLate: 0, 12, 20');
    const inclusionSummary = page.advancedSummary.textContent;
    page.completed.checked = true;
    await page.emit(page.completed, 'change');
    page.futurePolicy.value = 'gap_fill';
    await page.emit(page.futurePolicy, 'change');
    assert.equal(page.advancedSummary.textContent, inclusionSummary);
    assert.equal(page.requests.length, 0);
});

test('opening or closing sampling panels preserves a current comparison and active timing values', async () => {
    const page = fixture({planning: true});
    await page.emit(page.addTiming, 'click');
    const timing = page.timingRows[0];
    timing.bounds.upper.time.value = '18';
    await page.emit(timing.bounds.upper.time, 'input');
    page.timingDetails.open = false;
    const pending = page.emit(page.form, 'submit', {submitter: page.calculate});
    const values = new Map(page.requests.at(-1).options.body.entries());
    assert.equal(values.get('timing_0_upper_time'), '18');
    assert.equal(timing.bounds.upper.time.disabled, false);
    page.requests.at(-1).resolve({ok: true, json: async () => ({ok: true, html: '<p>Timing comparison</p>'})});
    await pending;
    await page.emit(page.inputsButton, 'click');
    const status = page.comparisonStatus.textContent;
    for (const panel of [page.alternativesDetails, page.timingDetails, page.advancedTimeDetails]) {
        panel.open = true;
        await page.emit(panel, 'toggle');
        panel.open = false;
        await page.emit(panel, 'toggle');
    }
    assert.equal(page.comparisonStatus.dataset.state, 'current');
    assert.equal(page.comparisonStatus.textContent, status);
    assert.equal(page.calculate.textContent, 'Recalculate');
    assert.equal(timing.bounds.upper.time.value, '18');
    assert.equal(timing.bounds.upper.time.disabled, false);
    assert.equal(page.requests.length, 1);
});

test('validation links reveal advanced controls, the timing panel itself, and nested timing fields', async () => {
    for (const target of ['fixed_times', 'timing-requirements', 'timing_0_upper_quantile']) {
        const page = fixture({planning: true});
        if (target.startsWith('timing_')) {
            await page.emit(page.addTiming, 'click');
            page.timingRows[0].bounds.upper.mode.value = 'milestone';
            await page.emit(page.timingRows[0].bounds.upper.mode, 'change');
            page.timingDetails.open = false;
        }
        const pending = page.emit(page.form, 'submit', {submitter: page.calculate});
        page.requests.at(-1).resolve({ok: false, json: async () => ({ok: false, errors: [
            {field_id: target, message: 'Check this sampling choice.'},
        ]})});
        await pending;
        assert.equal(page.document.activeElement, page.summary);
        const panel = target === 'fixed_times' ? page.advancedTimeDetails : page.timingDetails;
        assert.equal(panel.open, false);
        await page.emit(page.summary.querySelectorAll('a')[0], 'click');
        assert.equal(panel.open, true, target);
        assert.equal(page.document.activeElement.id, target);
        assert.equal(page.document.scrolls.at(-1).node.id, target);
    }
});


test("model pairs survive source and task switches independently and mark changed results stale", async () => {
    const page = fixture({planning: true, calibration: true});
    page.sourceField.value = "ivivc";
    await page.emit(page.sourceField, "change");
    page.ivivcPair.in_vitro.value = "exponential_normalized";
    page.ivivcPair.in_vivo.value = "stretched_exponential";
    await page.emit(page.ivivcPair.in_vivo, "change");
    await page.successfulCalculation();
    assert.equal(page.comparisonStatus.dataset.state, "current");
    page.ivivcPair.in_vivo.value = "exponential";
    await page.emit(page.ivivcPair.in_vivo, "change");
    assert.equal(page.comparisonStatus.dataset.state, "stale");
    page.sourceField.value = "scaling";
    await page.emit(page.sourceField, "change");
    assert.equal(page.ivivcPair.in_vitro.disabled, true);
    page.task.value = "calibration";
    await page.emit(page.task, "change");
    const cal = page.calibration;
    assert.equal(cal.pair.in_vitro.value, "exponential");
    assert.equal(cal.pair.in_vivo.value, "exponential");
    cal.pair.in_vitro.value = "stretched_exponential";
    await page.emit(cal.pair.in_vitro, "change");
    await page.successfulCalculation();
    const submitted = new Map(page.requests.at(-1).options.body.entries());
    assert(!submitted.has("ivivc_in_vitro_model"));
    assert(!submitted.has("ivivc_in_vivo_model"));
    cal.approach.value = "approach1";
    await page.emit(cal.approach, "change");
    cal.model.value = "linear";
    await page.emit(cal.model, "change");
    await page.successfulCalculation();
    const mapping = new Map(page.requests.at(-1).options.body.entries());
    assert.equal(mapping.get("cal_model"), "linear");
    assert(!mapping.has("cal_ivivc_in_vitro_model"));
    assert(!mapping.has("cal_ivivc_in_vivo_model"));
    page.task.value = "study";
    await page.emit(page.task, "change");
    assert.equal(cal.pair.in_vivo.disabled, true);
    page.sourceField.value = "ivivc";
    await page.emit(page.sourceField, "change");
    assert.equal(page.ivivcPair.in_vitro.value, "exponential_normalized");
    assert.equal(page.ivivcPair.in_vivo.value, "exponential");
    page.task.value = "calibration";
    await page.emit(page.task, "change");
    cal.approach.value = "approach2";
    await page.emit(cal.approach, "change");
    assert.equal(cal.pair.in_vitro.value, "stretched_exponential");
    assert.equal(cal.pair.in_vivo.value, "exponential");
});

test("pair validation links target the active environment control without changing its companion", async () => {
    const page = fixture({calibration: true});
    page.task.value = "calibration";
    await page.emit(page.task, "change");
    const cal = page.calibration;
    cal.pair.in_vitro.value = "exponential_normalized";
    cal.pair.in_vivo.value = "stretched_exponential";
    await page.emit(cal.pair.in_vivo, "change");
    const pending = page.emit(page.form, "submit", {submitter: page.calculate});
    page.requests.at(-1).resolve({ok: false, json: async () => ({ok: false, errors: [
        {field_id: "cal_ivivc_in_vivo_model", message: "Check the selected model."},
    ]})});
    await pending;
    assert.equal(cal.pair.in_vivo.getAttribute("aria-invalid"), "true");
    assert.notEqual(cal.pair.in_vitro.getAttribute("aria-invalid"), "true");
    await page.emit(page.summary.querySelectorAll("a")[0], "click");
    assert.equal(page.document.activeElement, cal.pair.in_vivo);
    assert.equal(cal.pair.in_vitro.value, "exponential_normalized");
    assert.equal(page.requests.length, 1);
});

test("combined task submits only selected assessments and retains files and values across tasks", async () => {
    const page = fixture({planning: true, calibration: true, combined: true, mountPrefix: "/tools/design"});
    const controls = page.combined;
    const vivo = controls.sides.in_vivo;
    const selectedFile = {name: "expected-vivo.csv", size: 42, lastModified: 8};
    vivo.sourceFile.files = [selectedFile];
    controls.candidates[0].name.value = "Retained draft";
    assert.equal(vivo.mode.disabled, true);
    page.task.value = "combined";
    await page.emit(page.task, "change");
    assert.equal(page.calculate.disabled, false);
    assert.equal(vivo.mode.disabled, false);
    assert.equal(vivo.recoveryModel.disabled, false);
    assert.equal(controls.sides.in_vitro.mode.disabled, true);
    assert.equal(controls.approach.disabled, true);
    assert.equal(controls.intervalDraws.disabled, true);
    assert.equal(page.sourceField.disabled, true);
    assert.equal(page.calibration.approach.disabled, true);
    await page.successfulCalculation();
    const entries = Array.from(page.requests.at(-1).options.body.entries());
    assert.equal(page.requests.at(-1).url, "/tools/design/calculate");
    assert(entries.some(([name, value]) => name === "combined_in_vivo_source" && value === "file"));
    assert(entries.some(([name, value]) => name === "combined_in_vivo_source_file" && value === selectedFile));
    assert(entries.some(([name, value]) => name === "combined_recover_in_vivo" && value === "on"));
    assert(!entries.some(([name]) => name === "combined_recover_in_vitro" || name === "combined_ivivc"));
    assert(!entries.some(([name]) => name.startsWith("combined_in_vitro_") || name.startsWith("cal_")));
    assert(!entries.some(([name]) => name === "reference_source" || name === "combined_interval_draws"));
    page.task.value = "calibration";
    await page.emit(page.task, "change");
    assert.equal(vivo.mode.disabled, true);
    page.task.value = "combined";
    await page.emit(page.task, "change");
    assert.equal(controls.candidates[0].name.value, "Retained draft");
    assert.equal(vivo.sourceFile.files[0], selectedFile);
    controls.recovery.in_vivo.checked = false;
    await page.emit(controls.recovery.in_vivo, "change");
    assert.equal(page.calculate.disabled, true);
    assert.equal(controls.recovery.in_vivo.disabled, false);
    assert.equal(controls.ivivc.disabled, false);
    controls.recovery.in_vitro.checked = true;
    await page.emit(controls.recovery.in_vitro, "change");
    assert.equal(page.calculate.disabled, false);
    assert.equal(controls.sides.in_vitro.mode.disabled, false);
    assert.equal(vivo.mode.disabled, true);
    assert.equal(page.requests.length, 1);
});

test("combined endpoint summaries follow their own choices without changing ordinary endpoints or form values", async () => {
    const page = fixture({planning: true, combined: true});
    const ordinary = page.studyEndpoints, combined = page.combined.endpoints;
    assert.equal(ordinary.summary.textContent, "T50 · T90");
    ordinary.t50.checked = false;
    ordinary.custom.value = "20";
    ordinary.absolute.value = ".2";
    ordinary.direction.value = "increasing";
    await page.emit(ordinary.custom, "input");
    assert.match(ordinary.summary.textContent, /T90.*Custom Tx: 20.*Absolute ≥ .2/);
    page.task.value = "combined";
    await page.emit(page.task, "change");
    assert.equal(combined.summary.textContent, "T50 · T90");
    combined.t50.checked = combined.t90.checked = false;
    combined.custom.value = "25, 75";
    await page.emit(combined.custom, "input");
    assert.equal(combined.summary.textContent, "Custom Tx: 25, 75");
    combined.custom.value = "";
    await page.emit(combined.custom, "input");
    assert.equal(combined.summary.textContent, "None selected");
    const longValue = Array.from({length: 19}, (_, index) => index + 1).join(", ");
    combined.custom.value = longValue;
    await page.emit(combined.custom, "input");
    assert(combined.summary.textContent.includes("…"));
    assert(!combined.summary.textContent.includes(longValue));
    assert.equal(combined.custom.value, longValue);
    const submitted = [...page.submitted()];
    combined.panel.open = true;
    await page.emit(combined.panel, "toggle");
    combined.panel.open = false;
    await page.emit(combined.panel, "toggle");
    assert.deepEqual([...page.submitted()], submitted);
    page.task.value = "study";
    await page.emit(page.task, "change");
    assert.match(ordinary.summary.textContent, /T90.*Custom Tx: 20.*Absolute ≥ .2/);
    page.task.value = "combined";
    await page.emit(page.task, "change");
    assert.equal(combined.custom.value, longValue);
    assert(!combined.t50.checked && !combined.t90.checked);
    assert.equal(page.requests.length, 0);
});

test("combined time summaries distinguish active constraints from saved values in each environment", async () => {
    const page = fixture({planning: true, combined: true});
    const controls = page.combined;
    page.task.value = "combined";
    await page.emit(page.task, "change");
    const vivo = controls.sides.in_vivo.sampling, vitro = controls.sides.in_vitro.sampling;
    assert.match(vivo.timeSummary.textContent, /Required: not applied.*Unavailable: not applied.*Milestone baseline: 0/);
    controls.recovery.in_vitro.checked = true;
    for (const side of ["in_vitro", "in_vivo"]) {
        controls.candidates[0].sides[side].kind.value = "generated";
        await page.emit(controls.candidates[0].sides[side].kind, "change");
    }
    for (const [field, value] of [[vivo.fixed, "0, 8"], [vivo.excluded, "6, 10"], [vivo.baseline, "2"],
                                  [vitro.fixed, "1"], [vitro.excluded, "3"], [vitro.baseline, "1"]]) {
        field.value = value;
        await page.emit(field, "input");
    }
    assert.match(vivo.timeSummary.textContent, /Required: 0, 8.*Unavailable: 6, 10.*Milestone baseline: 2/);
    assert.match(vitro.timeSummary.textContent, /Required: 1.*Unavailable: 3.*Milestone baseline: 1/);
    const advancedText = vivo.timeSummary.textContent;
    vivo.includeZero.value = "off";
    await page.emit(vivo.includeZero, "change");
    assert.equal(vivo.timeSummary.textContent, advancedText);
    const manualTimes = controls.candidates[0].sides.in_vivo.times.value;
    controls.candidates[0].sides.in_vivo.kind.value = "manual";
    await page.emit(controls.candidates[0].sides.in_vivo.kind, "change");
    assert.match(vivo.timeSummary.textContent, /Required: not applied.*Unavailable: not applied.*Milestone baseline: 2/);
    assert.equal(vivo.fixed.value, "0, 8");
    assert.equal(vivo.excluded.value, "6, 10");
    assert(!page.submitted().has("combined_in_vivo_fixed_times"));
    assert(!page.submitted().has("combined_in_vivo_excluded_times"));
    assert.equal(page.submitted().get("combined_in_vivo_baseline_time"), "2");
    assert.equal(controls.candidates[0].sides.in_vivo.times.value, manualTimes);
    vivo.constraints.checked = true;
    await page.emit(vivo.constraints, "change");
    assert.equal(vivo.timeSummary.textContent, advancedText);
    controls.sides.in_vivo.mode.value = "fixed";
    await page.emit(controls.sides.in_vivo.mode, "change");
    assert.match(vivo.timeSummary.textContent, /Required: not applied.*Unavailable: not applied.*Milestone baseline: 2/);
    assert(!vivo.baseline.disabled);
    page.task.value = "study";
    await page.emit(page.task, "change");
    page.task.value = "combined";
    await page.emit(page.task, "change");
    assert.match(vivo.timeSummary.textContent, /Required: not applied.*Unavailable: not applied.*Milestone baseline: 2/);
    assert.equal(vivo.fixed.value, "0, 8");
    assert.equal(vivo.excluded.value, "6, 10");
    assert.equal(vivo.baseline.value, "2");
    assert.equal(page.requests.length, 0);
});

test("combined endpoint choices and each recovery baseline survive task and assessment switches", async () => {
    const page = fixture({planning: true, combined: true});
    const controls = page.combined, endpoints = controls.endpoints;
    const vivo = controls.sides.in_vivo.sampling, vitro = controls.sides.in_vitro.sampling;
    assert.equal(endpoints.panel.hidden, true);
    assert.equal(endpoints.custom.disabled, true);
    page.task.value = "combined";
    await page.emit(page.task, "change");
    assert.equal(endpoints.panel.hidden, false);
    assert.equal(vivo.baseline.disabled, false);
    assert.equal(vivo.last.disabled, true);
    assert.equal(vivo.fixed.disabled, true);
    assert.equal(vitro.baseline.disabled, true);
    vivo.baseline.value = "2";
    endpoints.custom.value = "25, 75";
    endpoints.t50.checked = false;
    controls.recovery.in_vitro.checked = true;
    controls.sides.in_vitro.mode.value = "fixed";
    await page.emit(controls.sides.in_vitro.mode, "change");
    assert.equal(vitro.panel.hidden, false);
    assert.equal(vitro.timeOptions.hidden, false);
    assert.equal(vitro.baseline.disabled, false);
    assert.equal(vitro.constraints.disabled, true);
    assert.equal(vitro.fixed.disabled, true);
    vitro.baseline.value = "1";
    let values = page.submitted();
    assert.equal(values.get("combined_recovery_endpoints_present"), "1");
    assert.equal(values.get("combined_recovery_tx_custom"), "25, 75");
    assert(!values.has("combined_recovery_t50"));
    assert.equal(values.get("combined_recovery_t90"), "on");
    assert.equal(values.get("combined_in_vivo_baseline_time"), "2");
    assert.equal(values.get("combined_in_vitro_baseline_time"), "1");
    assert(!values.has("combined_in_vitro_fixed_times"));
    controls.recovery.in_vitro.checked = controls.recovery.in_vivo.checked = false;
    controls.ivivc.checked = true;
    await page.emit(controls.ivivc, "change");
    assert.equal(endpoints.panel.hidden, true);
    assert.equal(endpoints.custom.disabled, true);
    assert.equal(vitro.panel.hidden, true);
    assert.equal(vivo.baseline.disabled, true);
    assert(!page.submitted().has("combined_recovery_endpoints_present"));
    page.task.value = "study";
    await page.emit(page.task, "change");
    page.task.value = "combined";
    controls.recovery.in_vivo.checked = true;
    await page.emit(page.task, "change");
    values = page.submitted();
    assert.equal(values.get("combined_recovery_tx_custom"), "25, 75");
    assert.equal(values.get("combined_in_vivo_baseline_time"), "2");
    assert.equal(endpoints.t50.checked, false);
    assert.equal(page.requests.length, 0);
});

test("combined data modes and future-error choices submit only applicable data roles", async () => {
    const page = fixture({combined: true});
    page.task.value = "combined";
    await page.emit(page.task, "change");
    const controls = page.combined, vivo = controls.sides.in_vivo;
    const history = {name: "history.csv", size: 50, lastModified: 1};
    const sourceFile = {name: "source.csv", size: 60, lastModified: 2};
    const profileFile = {name: "sd-profile.csv", size: 20, lastModified: 3};
    vivo.existing.files = [history];
    vivo.sourceFile.files = [sourceFile];
    vivo.profile.files = [profileFile];
    assert.equal(vivo.existing.disabled, true);
    assert.equal(vivo.source.querySelectorAll("option").find(option => option.value === "existing").disabled, true);
    vivo.mode.value = "additions";
    await page.emit(vivo.mode, "change");
    vivo.source.value = "existing";
    await page.emit(vivo.source, "change");
    assert.equal(vivo.existing.disabled, false);
    assert.equal(vivo.sourceFile.disabled, true);
    assert.equal(vivo.history.disabled, false);
    vivo.observation.value = "constant_cv";
    await page.emit(vivo.observation, "change");
    assert.equal(vivo.value.disabled, false);
    assert.equal(vivo.minimum.disabled, false);
    assert.equal(vivo.profile.disabled, true);
    vivo.observation.value = "time_profile_sd";
    await page.emit(vivo.observation, "change");
    await page.successfulCalculation();
    let entries = Array.from(page.requests.at(-1).options.body.entries());
    assert(entries.some(([name, value]) => name === "combined_existing_in_vivo" && value === history));
    assert(entries.some(([name, value]) => name === "combined_in_vivo_profile" && value === profileFile));
    assert(!entries.some(([name]) => name === "combined_in_vivo_source_file"));
    assert(!entries.some(([name]) => name === "combined_in_vivo_observation_value" || name === "combined_in_vivo_minimum_sd"));
    vivo.mode.value = "fixed";
    await page.emit(vivo.mode, "change");
    vivo.source.value = "none";
    await page.emit(vivo.source, "change");
    assert.equal(vivo.existing.disabled, false);
    assert.equal(vivo.model.disabled, true);
    assert.equal(vivo.recoveryModel.disabled, false);
    assert.equal(vivo.observation.disabled, true);
    assert.equal(vivo.history.disabled, true);
    assert.equal(controls.candidates[0].sides.in_vivo.times.disabled, true);
    await page.successfulCalculation();
    entries = Array.from(page.requests.at(-1).options.body.entries());
    assert(!entries.some(([name]) => name === "combined_in_vivo_profile" || name === "combined_candidate_0_in_vivo_replicates"));
    assert(entries.some(([name, value]) => name === "combined_existing_in_vivo" && value === history));
    vivo.mode.value = "prospective";
    await page.emit(vivo.mode, "change");
    assert.equal(vivo.source.value, "file");
    assert.equal(vivo.sourceFile.files[0], sourceFile);
    assert.equal(vivo.profile.files[0], profileFile);
    assert.equal(vivo.observation.value, "time_profile_sd");
    assert.equal(vivo.existing.disabled, true);
});

test('Combined assessment choices start blank, guide the user, and preserve explicit choices across approaches', async () => {
    const page = fixture({combined: true, sweeps: true, blankCombinedChoices: true});
    const controls = page.combined;
    page.task.value = 'combined'; await page.emit(page.task, 'change');
    const starting = controls.startingPoints;
    starting.choice.value = 'calibration'; await page.emit(starting.choice, 'change'); await page.emit(starting.apply, 'click');
    assert.equal(controls.ivivc.checked, true);
    assert.equal(controls.approach.value, ''); assert.equal(controls.method.value, ''); assert.equal(controls.interpolation.value, '');
    assert.equal(controls.method.disabled, true); assert.equal(controls.interpolation.disabled, true);
    assert.equal(controls.pair.in_vitro.disabled, true); assert.equal(controls.model.disabled, true);
    assert.equal(mapAttention(page, 'assessed-ivivc'), true);
    assert.ok(setupLink(page, controls.approach.id, controls.overview.panel));
    assert.equal(setupLink(page, controls.method.id, controls.overview.panel), undefined);
    await page.emit(page.form, 'submit'); assert.equal(page.requests.length, 0);
    assert.equal(controls.approach.getAttribute('aria-invalid'), 'true');
    controls.approach.value = 'approach2'; await page.emit(controls.approach, 'change');
    assert.equal(controls.method.value, ''); assert.equal(controls.method.disabled, false);
    assert.equal(controls.pair.in_vitro.disabled, false); assert.equal(controls.times.disabled, true);
    await page.emit(page.form, 'submit'); assert.equal(page.requests.length, 0);
    assert.equal(controls.method.getAttribute('aria-invalid'), 'true');
    controls.method.value = 'observed_response_inverse'; await page.emit(controls.method, 'change');
    assert.equal(controls.levels.disabled, false); assert.equal(controls.times.disabled, true);
    await page.successfulCalculation();
    assert.equal(page.submitted().get('combined_method'), 'observed_response_inverse');
    assert.equal(page.submitted().has('combined_interpolation'), false);
    controls.approach.value = 'approach1'; await page.emit(controls.approach, 'change');
    assert.equal(controls.method.value, ''); assert.equal(controls.interpolation.value, '');
    assert.equal(controls.interpolation.disabled, false); assert.equal(controls.times.disabled, true);
    const interpolationLink = mapLink(page, 'combined_interpolation', 'assessed-ivivc');
    assert.ok(interpolationLink); await page.emit(interpolationLink, 'click');
    assert.equal(page.document.activeElement, controls.interpolation);
    controls.method.value = 'time_mapping'; await page.emit(controls.method, 'change');
    await page.emit(page.form, 'submit'); assert.equal(page.requests.length, 1);
    assert.equal(controls.interpolation.getAttribute('aria-invalid'), 'true');
    controls.interpolation.value = 'none'; await page.emit(controls.interpolation, 'change');
    assert.equal(controls.times.disabled, false);
    await page.successfulCalculation();
    assert.equal(page.submitted().get('combined_interpolation'), 'none');
    controls.approach.value = 'approach2'; await page.emit(controls.approach, 'change');
    assert.equal(controls.method.value, 'observed_response_inverse'); assert.equal(controls.interpolation.disabled, true);
    controls.approach.value = ''; await page.emit(controls.approach, 'change');
    assert.equal(controls.method.value, ''); assert.equal(controls.method.disabled, true);
    controls.approach.value = 'approach1'; await page.emit(controls.approach, 'change');
    assert.equal(controls.method.value, 'time_mapping'); assert.equal(controls.interpolation.value, 'none');
});

test('Combined reference choices stay independent and an implicit Approach 3 interpolation does not choose for Approach 1', async () => {
    const page = fixture({planning: true, combined: true, blankCombinedChoices: true});
    const controls = page.combined, reference = controls.reference;
    controls.sides.in_vivo.source.value = 'ivivc'; page.task.value = 'combined'; await page.emit(page.task, 'change');
    assert.equal(reference.approach.value, ''); assert.equal(reference.method.disabled, true); assert.equal(reference.interpolation.disabled, true);
    assert.equal(mapAttention(page, 'reference-in_vivo'), true);
    await page.emit(page.form, 'submit'); assert.equal(page.requests.length, 0);
    assert.equal(reference.approach.getAttribute('aria-invalid'), 'true');
    reference.approach.value = 'approach3'; await page.emit(reference.approach, 'change');
    assert.equal(reference.method.value, ''); assert.equal(reference.interpolation.value, 'default');
    assert.equal(reference.interpolation.required, false);
    reference.method.value = 'value_scaling'; await page.emit(reference.method, 'change');
    reference.approach.value = 'approach1'; await page.emit(reference.approach, 'change');
    assert.equal(reference.method.value, ''); assert.equal(reference.interpolation.value, '');
    assert.equal(reference.interpolation.required, true);
    assert.ok(mapLink(page, reference.interpolation.id, 'reference-in_vivo'));
    reference.method.value = 'time_mapping'; await page.emit(reference.method, 'change');
    await page.emit(page.form, 'submit'); assert.equal(page.requests.length, 0);
    assert.equal(reference.interpolation.getAttribute('aria-invalid'), 'true');
    reference.interpolation.value = 'alternative'; await page.emit(reference.interpolation, 'change');
    await page.successfulCalculation();
    assert.equal(page.submitted().get('combined_reference_ivivc_interpolation'), 'alternative');
    assert.equal(page.submitted().has('combined_approach'), false);
    reference.approach.value = 'approach2'; await page.emit(reference.approach, 'change');
    assert.equal(reference.method.value, ''); assert.equal(reference.interpolation.disabled, true);
    reference.method.value = 'tau_ratio'; await page.emit(reference.method, 'change');
    reference.approach.value = 'approach1'; await page.emit(reference.approach, 'change');
    assert.equal(reference.method.value, 'time_mapping'); assert.equal(reference.interpolation.value, 'alternative');
    controls.sides.in_vivo.source.value = 'file'; await page.emit(controls.sides.in_vivo.source, 'change');
    controls.sides.in_vivo.source.value = 'ivivc'; await page.emit(controls.sides.in_vivo.source, 'change');
    page.task.value = 'study'; await page.emit(page.task, 'change');
    page.task.value = 'combined'; await page.emit(page.task, 'change');
    assert.equal(reference.method.value, 'time_mapping'); assert.equal(reference.interpolation.value, 'alternative');
    assert.equal(controls.approach.value, ''); assert.equal(controls.method.value, '');
    reference.approach.value = 'approach3'; await page.emit(reference.approach, 'change');
    assert.equal(reference.method.value, 'value_scaling'); assert.equal(reference.interpolation.value, 'alternative');
    reference.interpolation.value = ''; await page.emit(reference.interpolation, 'change');
    assert.equal(reference.interpolation.value, 'default');
    reference.interpolation.value = 'none'; await page.emit(reference.interpolation, 'change');
    reference.interpolation.value = 'default'; await page.emit(reference.interpolation, 'change');
    reference.approach.value = 'approach1'; await page.emit(reference.approach, 'change');
    assert.equal(reference.interpolation.value, 'default'); // A user's explicit default is compatible.
});

test('Combined preview validates reference-building choices only for the environments it generates', async () => {
    const page = fixture({combined: true, sweeps: true, blankCombinedChoices: true});
    const controls = page.combined;
    controls.ivivc.checked = true; page.task.value = 'combined'; await page.emit(page.task, 'change');
    let pending = page.emit(controls.generate, 'click'); assert.equal(page.requests.length, 1);
    page.requests.at(-1).resolve({ok: true, json: async () => generationPayload([])}); await pending;
    assert.equal(controls.approach.value, ''); assert.equal(controls.method.value, '');
    controls.sides.in_vivo.source.value = 'ivivc'; await page.emit(controls.sides.in_vivo.source, 'change');
    await page.emit(controls.generate, 'click'); assert.equal(page.requests.length, 1);
    assert.equal(controls.reference.approach.getAttribute('aria-invalid'), 'true');
    controls.reference.approach.value = 'approach2'; await page.emit(controls.reference.approach, 'change');
    controls.reference.method.value = 'value_ratio'; await page.emit(controls.reference.method, 'change');
    pending = page.emit(controls.generate, 'click'); assert.equal(page.requests.length, 2);
    page.requests.at(-1).resolve({ok: true, json: async () => generationPayload([])}); await pending;
    controls.reference.approach.value = ''; controls.reference.method.value = '';
    controls.sweep.enabled.checked = false; controls.recovery.in_vitro.checked = true;
    controls.sides.in_vitro.mode.value = 'prospective'; await page.emit(controls.sweep.enabled, 'change');
    await page.emit(controls.add, 'click');
    controls.candidates[0].sides.in_vitro.kind.value = 'generated';
    controls.candidates[0].sides.in_vivo.kind.value = 'manual';
    await page.emit(controls.candidates[0].sides.in_vitro.kind, 'change');
    pending = page.emit(controls.generate, 'click'); assert.equal(page.requests.length, 3);
    page.requests.at(-1).resolve({ok: true, json: async () => generationPayload([])}); await pending;
    assert.equal(controls.reference.approach.value, '');
});

test("combined optional IVIVC activates both datasets while keeping recovery models and target choices independent", async () => {
    const page = fixture({combined: true});
    page.task.value = "combined";
    await page.emit(page.task, "change");
    const controls = page.combined;
    const targetFile = {name: "target.csv", size: 32, lastModified: 4};
    controls.targetFile.files = [targetFile];
    controls.ivivc.checked = true;
    await page.emit(controls.ivivc, "change");
    assert.equal(controls.sides.in_vitro.mode.disabled, false);
    assert.equal(controls.sides.in_vitro.recoveryModel.disabled, true);
    assert.equal(controls.sides.in_vivo.recoveryModel.disabled, false);
    assert.equal(controls.pair.in_vitro.disabled, false);
    assert.equal(controls.pair.in_vivo.disabled, false);
    assert.equal(controls.model.disabled, true);
    assert.equal(controls.interpolation.disabled, true);
    controls.pair.in_vitro.value = "exponential_normalized";
    controls.pair.in_vivo.value = "stretched_exponential";
    controls.sides.in_vivo.recoveryModel.value = "linear";
    await page.emit(controls.pair.in_vivo, "change");
    controls.method.value = "observed_response_inverse";
    await page.emit(controls.method, "change");
    assert.equal(controls.times.disabled, true);
    assert.equal(controls.levels.disabled, false);
    assert.equal(controls.targetFile.disabled, true);
    controls.target.checked = true;
    await page.emit(controls.target, "change");
    await page.successfulCalculation();
    let entries = Array.from(page.requests.at(-1).options.body.entries());
    const submitted = new Map(entries.filter(([, value]) => typeof value === "string"));
    assert.equal(submitted.get("combined_ivivc_in_vitro_model"), "exponential_normalized");
    assert.equal(submitted.get("combined_ivivc_in_vivo_model"), "stretched_exponential");
    assert.equal(submitted.get("combined_in_vivo_recovery_model"), "linear");
    assert(!submitted.has("combined_in_vitro_recovery_model"));
    assert(!submitted.has("combined_model"));
    assert(!submitted.has("combined_evaluation_times"));
    assert(entries.some(([name, value]) => name === "combined_prediction" && value === targetFile));
    controls.approach.value = "approach1";
    await page.emit(controls.approach, "change");
    assert.equal(controls.method.value, "");
    controls.method.value = 'time_mapping'; await page.emit(controls.method, 'change');
    assert.equal(controls.model.disabled, false);
    assert.equal(controls.interpolation.disabled, false);
    assert.equal(controls.pair.in_vitro.disabled, true);
    assert.equal(controls.times.disabled, false);
    assert.equal(controls.levels.disabled, true);
    controls.approach.value = "approach2";
    await page.emit(controls.approach, "change");
    assert.equal(controls.pair.in_vitro.value, "exponential_normalized");
    assert.equal(controls.pair.in_vivo.value, "stretched_exponential");
    assert.equal(controls.sides.in_vivo.recoveryModel.value, "linear");
    controls.ivivc.checked = false;
    await page.emit(controls.ivivc, "change");
    await page.successfulCalculation();
    entries = Array.from(page.requests.at(-1).options.body.entries());
    assert(!entries.some(([name]) => name === "combined_prediction" || name === "combined_interval_draws"));
    assert(!entries.some(([name]) => name.startsWith("combined_ivivc_") || name.startsWith("combined_in_vitro_")));
    assert.equal(controls.targetFile.files[0], targetFile);
});

test("combined candidate add and remove keep entered schedules while excluding inactive rows", async () => {
    const page = fixture({combined: true});
    page.task.value = "combined";
    await page.emit(page.task, "change");
    const controls = page.combined;
    assert.equal(controls.candidates[0].remove.disabled, true);
    await page.emit(controls.add, "click");
    const added = controls.candidates[1];
    assert.equal(page.document.activeElement, added.name);
    added.name.value = "Repeat and add";
    added.sides.in_vivo.times.value = "4,12";
    added.sides.in_vivo.replicates.value = "5";
    await page.emit(added.sides.in_vivo.times, "change");
    await page.successfulCalculation();
    let submitted = new Map(page.requests.at(-1).options.body.entries());
    assert.equal(submitted.get("combined_candidate_1_name"), "Repeat and add");
    assert.equal(submitted.get("combined_candidate_1_in_vivo_times"), "4,12");
    assert.equal(submitted.get("combined_candidate_1_in_vivo_replicates"), "5");
    assert(!submitted.has("combined_candidate_1_in_vitro_times"));
    await page.emit(added.remove, "click");
    assert.equal(added.name.disabled, true);
    assert.equal(page.comparisonStatus.dataset.state, "stale");
    await page.successfulCalculation();
    submitted = new Map(page.requests.at(-1).options.body.entries());
    assert(!submitted.has("combined_candidate_1_name"));
    await page.emit(controls.add, "click");
    assert.equal(added.name.value, "Repeat and add");
    assert.equal(added.sides.in_vivo.times.value, "4,12");
    for (let index = 2; index < 6; index++) await page.emit(controls.add, "click");
    assert.equal(controls.add.disabled, true);
    assert.equal(controls.candidates.filter(candidate => !candidate.name.disabled).length, 6);
    await page.emit(controls.candidates[5].remove, "click");
    assert.equal(controls.add.disabled, false);
});

test("combined comparison navigation follows retained results and edits never trigger a calculation", async () => {
    const page = fixture({combined: true});
    page.task.value = "combined";
    await page.emit(page.task, "change");
    assert.equal(page.taskLabel.hidden, true);
    const html = '<h2 id="combined-summary-heading">Summary</h2>' +
        '<h2 id="combined-sources-heading">References</h2>' +
        '<h2 id="combined-schedules-heading">Schedules</h2>' +
        '<h2 id="combined-recovery-heading">Recovery</h2>';
    await page.successfulCalculation(html);
    assert.equal(page.taskLabel.hidden, true);
    const visible = () => page.sectionLinks.querySelectorAll("button").filter(button => !button.hidden);
    assert.deepEqual(visible().map(button => button.dataset.designSection),
        ["combined-summary-heading", "combined-sources-heading", "combined-schedules-heading", "combined-recovery-heading"]);
    assert(!visible().some(button => button.dataset.designSection === "combined-ivivc-heading"));
    page.sectionSelect.value = "combined-sources-heading";
    await page.emit(page.sectionSelect, "change");
    assert.equal(page.document.activeElement.id, "combined-sources-heading");
    page.task.value = "study";
    await page.emit(page.task, "change");
    await page.emit(page.resultsButton, "click");
    assert.equal(page.taskLabel.hidden, true);
    assert(visible().every(button => button.dataset.sectionTask === "combined"));
    page.sectionSelect.value = "combined-recovery-heading";
    await page.emit(page.sectionSelect, "change");
    assert.equal(page.document.activeElement.id, "combined-recovery-heading");
    assert.equal(page.comparisonStatus.dataset.state, "stale");
    page.task.value = "combined";
    await page.emit(page.task, "change");
    await page.emit(page.inputsButton, "click");
    page.combined.candidates[0].sides.in_vivo.replicates.value = "7";
    await page.emit(page.combined.candidates[0].sides.in_vivo.replicates, "input");
    assert.equal(page.content.innerHTML, html);
    assert.equal(page.comparisonStatus.dataset.state, "stale");
    assert.equal(page.requests.length, 1);
});

test("combined derived sources submit only active generating inputs independently of IVIVC assessment", async () => {
    const page = fixture({planning: true, calibration: true, combined: true});
    const controls = page.combined, vivo = controls.sides.in_vivo, reference = controls.reference;
    const uploads = {};
    for (const key of ["calibrationFile", "targetFile", "scalingFile", "ratioFile"]) {
        uploads[key] = {name: key + ".csv", size: 40, lastModified: 1};
        reference[key].files = [uploads[key]];
    }
    const assessmentTarget = {name: "independent-target.csv", size: 50, lastModified: 2};
    controls.targetFile.files = [assessmentTarget];
    page.task.value = "combined";
    await page.emit(page.task, "change");
    vivo.source.value = "ivivc";
    await page.emit(vivo.source, "change");
    reference.pair.in_vitro.value = "exponential_normalized";
    reference.pair.in_vivo.value = "stretched_exponential";
    reference.method.value = "tau_ratio";
    reference.last.value = "60";
    assert.equal(controls.sides.in_vitro.source.disabled, true);
    assert.equal(controls.targetFile.disabled, true);
    assert.equal(reference.groups.scaling.hidden, true);
    assert.equal(vivo.model.disabled, false);
    assert.equal(vivo.sourceFile.disabled, true);
    assert.equal(vivo.update.disabled, true);
    await page.successfulCalculation();
    let submitted = new Map(page.requests.at(-1).options.body.entries());
    assert.equal(submitted.get("combined_reference_calibration_file"), uploads.calibrationFile);
    assert.equal(submitted.get("combined_reference_target_file"), uploads.targetFile);
    assert.equal(submitted.get("combined_reference_ivivc_in_vitro_model"), "exponential_normalized");
    assert.equal(submitted.get("combined_reference_ivivc_in_vivo_model"), "stretched_exponential");
    assert.equal(submitted.get("combined_reference_ivivc_method"), "tau_ratio");
    assert.equal(submitted.get("combined_reference_first_time"), "0");
    assert.equal(submitted.get("combined_reference_last_time"), "60");
    assert.equal(submitted.get("combined_in_vivo_model"), "exponential");
    for (const name of ["combined_in_vivo_source_file", "combined_in_vivo_allow_extrapolation",
        "combined_reference_ivivc_model", "combined_reference_ivivc_interpolation", "combined_in_vivo_reference_update",
        "combined_scaling_source_file", "combined_time_scale_file", "combined_prediction", "ivivc_approach"]) assert(!submitted.has(name), name);

    controls.ivivc.checked = true;
    controls.target.checked = true;
    await page.emit(controls.ivivc, "change");
    controls.pair.in_vivo.value = "exponential_normalized";
    await page.successfulCalculation();
    submitted = new Map(page.requests.at(-1).options.body.entries());
    assert.equal(submitted.get("combined_prediction"), assessmentTarget);
    assert.equal(submitted.get("combined_reference_target_file"), uploads.targetFile);
    assert.equal(submitted.get("combined_ivivc_in_vivo_model"), "exponential_normalized");
    assert.equal(submitted.get("combined_reference_ivivc_in_vivo_model"), "stretched_exponential");

    vivo.source.value = "scaling";
    reference.scalingModel.value = "linear";
    reference.extrapolation.checked = true;
    await page.emit(vivo.source, "change");
    await page.successfulCalculation();
    submitted = new Map(page.requests.at(-1).options.body.entries());
    assert.equal(submitted.get("combined_scaling_source_file"), uploads.scalingFile);
    assert.equal(submitted.get("combined_time_scale_file"), uploads.ratioFile);
    assert.equal(submitted.get("combined_reference_scaling_model"), "linear");
    assert.equal(submitted.get("combined_reference_scaling_allow_extrapolation"), "on");
    assert.equal(submitted.get("combined_reference_last_time"), "60");
    assert.equal(submitted.get("combined_prediction"), assessmentTarget);
    assert(!Array.from(submitted.keys()).some(name => name.startsWith("combined_reference_ivivc_")));
    assert(!submitted.has("combined_reference_calibration_file"));
    assert(!submitted.has("combined_reference_target_file"));
    assert.equal(reference.groups.ivivc.hidden, true);
    assert.equal(reference.targetFile.files[0], uploads.targetFile);

    vivo.source.value = "file";
    await page.emit(vivo.source, "change");
    await page.successfulCalculation();
    submitted = new Map(page.requests.at(-1).options.body.entries());
    assert(!Array.from(submitted.keys()).some(name => name.startsWith("combined_reference_")));
    assert(!submitted.has("combined_scaling_source_file"));
    assert(!submitted.has("combined_time_scale_file"));
    assert.equal(reference.last.value, "60");
});

test("combined IVIVC reference model and extrapolation stay active only for their source and preserve choices", async () => {
    const page = fixture({planning: true, combined: true});
    const controls = page.combined, vivo = controls.sides.in_vivo;
    const candidate = controls.candidates[0];
    page.task.value = "combined";
    vivo.source.value = "ivivc";
    await page.emit(page.task, "change");
    assert.equal(vivo.model.disabled, false);
    assert.equal(vivo.extrapolation.disabled, false);
    assert.equal(vivo.extrapolation.checked, false);
    assert.equal(vivo.modelLabel.textContent, "In vivo reference model");
    assert.equal(vivo.extrapolationLabel.textContent, "Allow fitted reference extrapolation");
    assert.equal(page.root.querySelector('[id="combined_in_vivo_allow_extrapolation"]'), vivo.extrapolation);
    assert.equal(page.root.querySelector('[data-combined-ivivc-reference-model-help]').hidden, false);
    vivo.model.value = "stretched_exponential";
    vivo.recoveryModel.value = "exponential";
    await page.successfulCalculation();
    let submitted = new Map(page.requests.at(-1).options.body.entries());
    assert.equal(submitted.get("combined_in_vivo_model"), "stretched_exponential");
    assert.equal(submitted.get("combined_in_vivo_recovery_model"), "exponential");
    assert(!submitted.has("combined_in_vivo_allow_extrapolation"));

    vivo.extrapolation.checked = true;
    await page.emit(vivo.extrapolation, "change");
    candidate.sides.in_vivo.kind.value = "generated";
    await page.emit(candidate.sides.in_vivo.kind, "change");
    const pending = page.emit(controls.generate, "click");
    submitted = new Map(page.requests.at(-1).options.body.entries());
    assert.equal(submitted.get("combined_in_vivo_model"), "stretched_exponential");
    assert.equal(submitted.get("combined_in_vivo_allow_extrapolation"), "on");
    page.requests.at(-1).resolve({ok: false, json: async () => ({ok: false, errors: [
        {field_id: "combined_in_vivo_model", message: "The reference model could not be fitted."},
    ]})});
    await pending;
    assert.equal(vivo.model.getAttribute("aria-invalid"), "true");
    assert.equal(page.document.activeElement, page.summary);

    vivo.source.value = "scaling";
    await page.emit(vivo.source, "change");
    assert.equal(vivo.model.disabled, true);
    assert.equal(vivo.extrapolation.disabled, true);
    assert.equal(controls.reference.scalingModel.disabled, false);
    await page.successfulCalculation();
    submitted = new Map(page.requests.at(-1).options.body.entries());
    assert(!submitted.has("combined_in_vivo_model"));
    assert(!submitted.has("combined_in_vivo_allow_extrapolation"));
    assert.equal(vivo.model.value, "stretched_exponential");
    assert.equal(vivo.extrapolation.checked, true);

    vivo.source.value = "ivivc";
    await page.emit(vivo.source, "change");
    page.task.value = "study";
    await page.emit(page.task, "change");
    assert.equal(vivo.model.disabled, true);
    page.task.value = "combined";
    await page.emit(page.task, "change");
    assert.equal(vivo.model.disabled, false);
    assert.equal(vivo.model.value, "stretched_exponential");
    assert.equal(vivo.extrapolation.checked, true);
    vivo.source.value = "file";
    await page.emit(vivo.source, "change");
    assert.equal(vivo.modelLabel.textContent, "Source model");
    assert.equal(vivo.extrapolationLabel.textContent, "Allow fitted source extrapolation");
});

test("combined generating approaches retain their choices across tasks without changing either IVIVC assessment", async () => {
    const page = fixture({planning: true, combined: true});
    page.sourceField.value = "ivivc";
    page.ivivcApproach.value = "approach1";
    await page.emit(page.sourceField, "change");
    page.ivivcModel.value = "linear";
    page.task.value = "combined";
    await page.emit(page.task, "change");
    const controls = page.combined, reference = controls.reference;
    controls.sides.in_vivo.source.value = "ivivc";
    controls.ivivc.checked = true;
    await page.emit(controls.ivivc, "change");
    reference.method.value = "tau_ratio";
    reference.pair.in_vitro.value = "exponential_normalized";
    reference.approach.value = "approach3";
    await page.emit(reference.approach, "change");
    reference.method.value = "time_scaling";
    reference.interpolation.value = "none";
    await page.successfulCalculation();
    let submitted = new Map(page.requests.at(-1).options.body.entries());
    assert.equal(submitted.get("combined_reference_ivivc_method"), "time_scaling");
    assert.equal(submitted.get("combined_reference_ivivc_interpolation"), "none");
    assert(!submitted.has("combined_reference_ivivc_model"));
    assert(!submitted.has("combined_reference_ivivc_in_vitro_model"));
    assert.equal(submitted.get("combined_approach"), "approach2");
    assert.equal(submitted.get("combined_method"), "value_ratio");
    assert.equal(submitted.get("combined_ivivc_in_vitro_model"), "exponential");

    reference.approach.value = "approach1";
    await page.emit(reference.approach, "change");
    reference.model.value = "linear";
    reference.method.value = 'time_mapping'; await page.emit(reference.method, 'change');
    await page.successfulCalculation();
    submitted = new Map(page.requests.at(-1).options.body.entries());
    assert.equal(submitted.get("combined_reference_ivivc_model"), "linear");
    assert.equal(submitted.get("combined_reference_ivivc_method"), "time_mapping");
    assert(!submitted.has("combined_reference_ivivc_in_vivo_model"));
    reference.approach.value = "approach2";
    await page.emit(reference.approach, "change");
    assert.equal(reference.method.value, "tau_ratio");
    assert.equal(reference.pair.in_vitro.value, "exponential_normalized");
    assert.equal(reference.interpolation.disabled, true);
    reference.approach.value = "approach3";
    await page.emit(reference.approach, "change");
    assert.equal(reference.method.value, "time_scaling");
    page.task.value = "study";
    await page.emit(page.task, "change");
    assert.equal(reference.method.disabled, true);
    assert.equal(reference.calibrationFile.disabled, true);
    assert.equal(page.ivivcModel.value, "linear");
    assert.equal(page.ivivcMethod.value, "time_mapping");
    await page.successfulCalculation();
    assert(!Array.from(page.requests.at(-1).options.body.entries()).some(([name]) => name.startsWith("combined_")));
    page.task.value = "combined";
    await page.emit(page.task, "change");
    assert.equal(reference.approach.value, "approach3");
    assert.equal(reference.method.value, "time_scaling");
    assert.equal(reference.method.disabled, false);
    assert.equal(controls.approach.value, "approach2");
});

test("combined retained updates require separate sources and fixed fallback never submits new measurements", async () => {
    for (const side of ["in_vitro", "in_vivo"]) {
        const page = fixture({combined: true});
        const controls = page.combined, current = controls.sides[side], prefix = "combined_" + side + "_";
        controls.recovery.in_vitro.checked = true;
        page.task.value = "combined";
        await page.emit(page.task, "change");
        current.mode.value = "additions";
        await page.emit(current.mode, "change");
        await page.successfulCalculation();
        let submitted = new Map(page.requests.at(-1).options.body.entries());
        assert.equal(submitted.get(prefix + "reference_update"), "none");
        current.update.value = "reweight_prior";
        await page.emit(current.update, "change");
        current.source.value = "existing";
        await page.emit(current.source, "change");
        await page.successfulCalculation();
        submitted = new Map(page.requests.at(-1).options.body.entries());
        assert.equal(submitted.get(prefix + "source"), "existing");
        assert.equal(current.update.disabled, true);
        assert(!submitted.has(prefix + "reference_update"));

        current.mode.value = "fixed";
        current.source.value = "file";
        await page.emit(current.mode, "change");
        assert.equal(current.update.value, "reweight_prior");
        assert.equal(current.update.disabled, false);
        assert.equal(current.history.disabled, false);
        assert.equal(current.observation.disabled, true);
        const schedule = controls.candidates[0].sides[side];
        assert.equal(schedule.times.disabled, true);
        assert.equal(schedule.replicates.disabled, true);
        current.history.value = "future_model";
        current.observation.value = "time_profile_sd";
        const profile = {name: side + "-historical-sd.csv", size: 20, lastModified: 3};
        current.profile.files = [profile];
        await page.emit(current.history, "change");
        await page.successfulCalculation();
        submitted = new Map(page.requests.at(-1).options.body.entries());
        assert.equal(submitted.get(prefix + "reference_update"), "reweight_prior");
        assert.equal(submitted.get(prefix + "historical_error"), "future_model");
        assert.equal(submitted.get(prefix + "profile"), profile);
        assert(!submitted.has(prefix + "observation_value"));
        assert(!submitted.has("combined_candidate_0_" + side + "_times"));
        assert(!submitted.has("combined_candidate_0_" + side + "_replicates"));

        current.update.value = "none";
        await page.emit(current.update, "change");
        await page.successfulCalculation();
        submitted = new Map(page.requests.at(-1).options.body.entries());
        assert.equal(submitted.get(prefix + "reference_update"), "none");
        for (const suffix of ["historical_error", "observation_kind", "profile"]) assert(!submitted.has(prefix + suffix));
        assert.equal(current.profile.files[0], profile);
        current.update.value = "reweight_prior";
        current.source.value = "none";
        await page.emit(current.source, "change");
        assert.equal(current.update.disabled, true);
        assert.equal(current.history.disabled, true);
        assert.equal(current.profile.disabled, true);
    }
});

test("combined source choices survive study modes while derived ranges and uploads stay inactive when unused", async () => {
    const page = fixture({combined: true});
    const controls = page.combined, vivo = controls.sides.in_vivo, reference = controls.reference;
    page.task.value = "combined";
    await page.emit(page.task, "change");
    vivo.source.value = "ivivc";
    await page.emit(vivo.source, "change");
    vivo.mode.value = "additions";
    await page.emit(vivo.mode, "change");
    vivo.source.value = "scaling";
    vivo.update.value = "reweight_prior";
    await page.emit(vivo.source, "change");
    assert.equal(vivo.update.disabled, false);
    assert.equal(reference.first.disabled, false);
    vivo.mode.value = "fixed";
    await page.emit(vivo.mode, "change");
    vivo.source.value = "none";
    await page.emit(vivo.source, "change");
    assert.equal(reference.first.disabled, true);
    assert.equal(reference.ratioFile.disabled, true);
    for (const [mode, source] of [["prospective", "ivivc"], ["additions", "scaling"], ["fixed", "none"]]) {
        vivo.mode.value = mode;
        await page.emit(vivo.mode, "change");
        assert.equal(vivo.source.value, source);
    }
    vivo.mode.value = "additions";
    await page.emit(vivo.mode, "change");
    controls.recovery.in_vivo.checked = false;
    controls.recovery.in_vitro.checked = true;
    await page.emit(controls.recovery.in_vivo, "change");
    assert.equal(reference.first.disabled, true);
    assert.equal(reference.ratioFile.disabled, true);
    assert.equal(reference.groups.scaling.hidden, true);
    await page.successfulCalculation();
    const submitted = new Map(page.requests.at(-1).options.body.entries());
    assert(!submitted.has("combined_in_vivo_reference_update"));
    assert(!submitted.has("combined_reference_first_time"));
    assert(!submitted.has("combined_time_scale_file"));
    assert.deepEqual(controls.sides.in_vitro.source.querySelectorAll("option").map(option => option.value), ["file", "existing", "none"]);
    controls.recovery.in_vivo.checked = true;
    await page.emit(controls.recovery.in_vivo, "change");
    assert.equal(vivo.source.value, "scaling");
    assert.equal(vivo.update.value, "reweight_prior");
    assert.equal(reference.ratioFile.disabled, false);
});

test("combined generated schedules activate only their environment rules and generation model across derived and fixed modes", async () => {
    const page = fixture({planning: true, calibration: true, combined: true});
    const controls = page.combined, vivo = controls.sides.in_vivo, sampling = vivo.sampling;
    const candidate = controls.candidates[0];
    controls.ivivc.checked = true;
    controls.recovery.in_vivo.checked = false;
    vivo.mode.value = "additions";
    vivo.source.value = "scaling";
    vivo.recoveryModel.value = "linear";
    controls.reference.scalingModel.value = "stretched_exponential";
    controls.pair.in_vivo.value = "exponential_normalized";
    candidate.sides.in_vivo.kind.value = "generated";
    candidate.sides.in_vivo.count.value = "4";
    sampling.firstMode.value = "latest_completed";
    sampling.first.value = "1";
    sampling.last.value = "60";
    page.task.value = "combined";
    await page.emit(page.task, "change");
    assert.equal(vivo.model.disabled, true);
    assert.equal(vivo.recoveryModel.disabled, false);
    assert.equal(controls.sides.in_vitro.recoveryModel.disabled, true);
    assert.equal(sampling.controls.hidden, false);
    assert.equal(sampling.constraints.disabled, false);
    assert.equal(sampling.first.disabled, true);
    assert.equal(sampling.last.disabled, false);
    assert.equal(controls.sides.in_vitro.sampling.controls.hidden, true);
    assert.equal(candidate.sides.in_vivo.times.disabled, true);
    assert.equal(candidate.sides.in_vivo.count.disabled, false);
    await page.emit(sampling.timing.add, "click");
    await page.successfulCalculation();
    const submitted = new Map(page.requests.at(-1).options.body.entries());
    assert.equal(submitted.get("combined_in_vivo_recovery_model"), "linear");
    assert.equal(submitted.get("combined_reference_scaling_model"), "stretched_exponential");
    assert.equal(submitted.get("combined_ivivc_in_vivo_model"), "exponential_normalized");
    assert.equal(submitted.get("combined_candidate_0_in_vivo_number_of_times"), "4");
    assert.equal(submitted.get("combined_in_vivo_first_time_mode"), "latest_completed");
    assert.equal(submitted.get("combined_in_vivo_last_time"), "60");
    assert.equal(submitted.get("combined_in_vivo_timing_0_kind"), "window");
    for (const name of ["combined_candidate_0_in_vivo_times", "combined_in_vivo_first_time",
        "combined_in_vitro_first_time", "combined_in_vitro_recovery_model", "cal_in_vivo_first_time", "timing_0_kind"]) {
        assert(!submitted.has(name), name);
    }
    vivo.mode.value = "fixed";
    await page.emit(vivo.mode, "change");
    assert.equal(sampling.panel.hidden, true);
    assert.equal(sampling.timing.rows[0].kind.disabled, true);
    assert.equal(candidate.sides.in_vivo.kind.disabled, true);
    assert.equal(vivo.recoveryModel.disabled, true);
    assert.equal(controls.generate.disabled, true);
    vivo.mode.value = "additions";
    await page.emit(vivo.mode, "change");
    assert.equal(vivo.source.value, "scaling");
    assert.equal(candidate.sides.in_vivo.kind.value, "generated");
    assert.equal(sampling.first.value, "1");
    assert.equal(sampling.firstMode.value, "latest_completed");
    assert.equal(sampling.timing.rows[0].kind.disabled, false);
});

test("generated new-study time-zero choices submit without rewriting explicit times and survive inactive modes", async () => {
    const page = fixture({planning: true, combined: true});
    const controls = page.combined, vivo = controls.sides.in_vivo, sampling = vivo.sampling;
    const candidate = controls.candidates[0].sides.in_vivo;
    candidate.times.value = "2, 6, 10";
    sampling.fixed.value = "0, 8";
    page.task.value = "combined";
    await page.emit(page.task, "change");
    assert.equal(sampling.zeroTimeGroup.hidden, true);
    assert.equal(sampling.includeZero.disabled, true);
    assert(!page.submitted().has("combined_in_vivo_include_zero"));
    candidate.kind.value = "generated";
    await page.emit(candidate.kind, "change");
    assert.equal(sampling.zeroTimeGroup.hidden, false);
    assert.equal(sampling.includeZero.disabled, false);
    assert.equal(page.submitted().get("combined_in_vivo_include_zero"), "on");
    assert.equal(candidate.times.value, "2, 6, 10");
    assert.equal(sampling.fixed.value, "0, 8");
    sampling.includeZero.value = "off";
    await page.emit(sampling.includeZero, "change");
    const pending = page.emit(controls.generate, "click");
    const submitted = new Map(page.requests.at(-1).options.body.entries());
    assert.equal(submitted.get("combined_in_vivo_include_zero"), "off");
    assert.equal(submitted.get("combined_in_vivo_fixed_times"), "0, 8");
    assert.equal(submitted.get("combined_candidate_0_in_vivo_number_of_times"), "3");
    assert(!submitted.has("combined_candidate_0_in_vivo_times"));
    page.requests.at(-1).resolve({ok: true, json: async () => generationPayload([
        {candidate_index: 0, side: "in_vivo", times: [0, 4, 8]},
    ])});
    await pending;
    for (const mode of ["additions", "fixed"]) {
        vivo.mode.value = mode;
        await page.emit(vivo.mode, "change");
        assert.equal(sampling.zeroTimeGroup.hidden, true);
        assert.equal(sampling.includeZero.disabled, true);
        assert(!page.submitted().has("combined_in_vivo_include_zero"));
    }
    vivo.mode.value = "prospective";
    await page.emit(vivo.mode, "change");
    assert.equal(page.submitted().get("combined_in_vivo_include_zero"), "off");
    candidate.kind.value = "manual";
    sampling.constraints.checked = true;
    await page.emit(candidate.kind, "change");
    assert.equal(sampling.includeZero.disabled, true);
    assert.equal(sampling.fixed.value, "0, 8");
    assert.equal(candidate.times.value, "2, 6, 10");
    page.task.value = "study";
    await page.emit(page.task, "change");
    page.task.value = "combined";
    candidate.kind.value = "generated";
    await page.emit(page.task, "change");
    assert.equal(page.submitted().get("combined_in_vivo_include_zero"), "off");
    assert.equal(sampling.fixed.value, "0, 8");
    assert.equal(candidate.times.value, "2, 6, 10");
    assert.equal(controls.sides.in_vitro.sampling.includeZero.disabled, true);
    assert.equal(page.requests.length, 1);
});

test("combined manual timing editors retain independent bounds and rows alongside legacy study timing", async () => {
    const page = fixture({planning: true, combined: true});
    await page.emit(page.addTiming, "click");
    page.timingRows[0].bounds.upper.time.value = "17";
    page.combined.recovery.in_vitro.checked = true;
    page.task.value = "combined";
    await page.emit(page.task, "change");
    const vitro = page.combined.sides.in_vitro.sampling, vivo = page.combined.sides.in_vivo.sampling;
    for (const sampling of [vitro, vivo]) {
        assert.equal(sampling.last.disabled, true);
        sampling.constraints.checked = true;
        await page.emit(sampling.constraints, "change");
        await page.emit(sampling.timing.add, "click");
        assert.equal(page.document.activeElement, sampling.timing.rows[0].kind);
    }
    vitro.timing.rows[0].bounds.upper.time.value = "5";
    const deadline = vivo.timing.rows[0];
    deadline.kind.value = "latest_before";
    deadline.bounds.upper.mode.value = "milestone";
    deadline.bounds.upper.quantile.value = ".7";
    await page.emit(deadline.kind, "change");
    await page.emit(vivo.timing.add, "click");
    assert.equal(vitro.timing.summary.textContent, "1 requirement");
    assert.equal(vivo.timing.summary.textContent, "2 requirements");
    assert.equal(page.timingSummary.textContent, "1 requirement");
    await page.successfulCalculation();
    const submitted = new Map(page.requests.at(-1).options.body.entries());
    assert.equal(submitted.get("combined_in_vitro_constraints"), "on");
    assert.equal(submitted.get("combined_in_vitro_timing_0_upper_time"), "5");
    assert.equal(submitted.get("combined_in_vivo_timing_0_upper_quantile"), ".7");
    for (const name of ["combined_in_vivo_timing_0_upper_time", "combined_in_vivo_timing_0_minimum_count",
        "combined_in_vivo_timing_0_count_scope", "combined_in_vivo_future_policy", "timing_0_kind"]) assert(!submitted.has(name), name);
    await page.emit(vitro.timing.rows[0].remove, "click");
    assert.equal(vitro.timing.rows[0].kind.disabled, true);
    assert.equal(deadline.kind.disabled, false);
    page.task.value = "study";
    await page.emit(page.task, "change");
    assert.equal(page.timingRows[0].bounds.upper.time.value, "17");
    assert.equal(page.timingRows[0].kind.disabled, false);
    assert.equal(deadline.kind.disabled, true);
    page.task.value = "combined";
    await page.emit(page.task, "change");
    assert.equal(deadline.bounds.upper.quantile.value, ".7");
    assert.equal(deadline.bounds.upper.time.disabled, true);
    assert.equal(vitro.timing.rows[0].kind.disabled, true);
    await page.emit(vitro.timing.add, "click");
    assert.equal(vitro.timing.rows[0].bounds.upper.time.value, "5");
    assert.equal(page.requests.length, 1);
});

test("combined preview copies complete generated candidates explicitly and keeps copied timing constraints active", async () => {
    const page = fixture({combined: true, mountPrefix: "/tools/design"});
    const controls = page.combined, candidate = controls.candidates[0];
    controls.ivivc.checked = true;
    for (const side of ["in_vitro", "in_vivo"]) candidate.sides[side].kind.value = "generated";
    page.task.value = "combined";
    await page.emit(page.task, "change");
    await page.emit(controls.add, "click");
    controls.candidates[1].sides.in_vivo.times.value = "2, 8, 10";
    controls.candidates[1].sides.in_vivo.kind.value = "generated";
    candidate.sides.in_vivo.replicates.value = "5";
    await page.emit(controls.sides.in_vivo.sampling.timing.add, "click");
    await page.successfulCalculation("<p>Previous combined comparison</p>");
    const pending = page.emit(controls.generate, "click");
    assert.equal(page.requests.at(-1).url, "/tools/design/generate-candidates");
    assert.equal(new Map(page.requests.at(-1).options.body.entries()).get("task"), "combined");
    assert.equal(page.calculate.disabled, true);
    page.requests.at(-1).resolve({ok: true, json: async () => generationPayload([
        {candidate_index: 0, side: "in_vitro", times: [0, 4, 10]},
        {candidate_index: 0, side: "in_vivo", times: [0, 6, 12]},
        {candidate_index: 1, side: "in_vivo", times: [0, 8, 12]},
    ])});
    await pending;
    assert.equal(candidate.sides.in_vivo.kind.value, "generated");
    assert.equal(candidate.sides.in_vivo.times.value, "0,4,8");
    assert.equal(page.content.innerHTML, "<p>Previous combined comparison</p>");
    const copy = controls.copyButton(0);
    await page.emit(copy, "click");
    assert.equal(candidate.sides.in_vitro.times.value, "0, 4, 10");
    assert.equal(candidate.sides.in_vivo.times.value, "0, 6, 12");
    assert.equal(candidate.sides.in_vivo.replicates.value, "5");
    assert.equal(controls.candidates[1].sides.in_vivo.times.value, "2, 8, 10");
    for (const side of ["in_vitro", "in_vivo"]) {
        assert.equal(candidate.sides[side].kind.value, "manual");
        assert.equal(candidate.sides[side].times.disabled, false);
        assert.equal(candidate.sides[side].count.disabled, true);
        assert.equal(controls.sides[side].sampling.constraints.checked, true);
        assert.equal(controls.sides[side].sampling.constraints.disabled, false);
        assert.equal(controls.sides[side].sampling.last.disabled, false);
    }
    assert.equal(controls.sides.in_vivo.sampling.timing.rows[0].kind.disabled, false);
    assert.equal(copy.disabled, true);
    assert.equal(page.comparisonStatus.dataset.state, "stale");
    assert.equal(page.document.activeElement, candidate.sides.in_vitro.times);
    assert.equal(controls.generate.disabled, false);
    assert.equal(controls.candidates[1].sides.in_vivo.kind.value, "generated");
    await page.successfulCalculation();
    const submitted = new Map(page.requests.at(-1).options.body.entries());
    assert.equal(submitted.get("combined_in_vivo_constraints"), "on");
    assert.equal(submitted.get("combined_candidate_0_in_vivo_times"), "0, 6, 12");
    assert.equal(submitted.get("combined_candidate_1_in_vivo_kind"), "generated");
    assert.equal(submitted.get("combined_in_vivo_timing_0_kind"), "window");
});

test("generation diagnostics may have no copyable schedules and task previews retain independent content", async () => {
    const page = fixture({planning: true, calibration: true, combined: true});
    const cal = page.calibration, combined = page.combined;
    page.task.value = "calibration";
    cal.candidates[0].sides.in_vivo.kind.value = "generated";
    await page.emit(page.task, "change");
    await successfulGeneration(page, {...generationPayload(), html: "<p>Calibration preview</p>"});
    await page.emit(cal.generationToggle, "click");
    combined.candidates[0].sides.in_vivo.kind.value = "generated";
    page.task.value = "combined";
    await page.emit(page.task, "change");
    let pending = page.emit(combined.generate, "click");
    page.requests.at(-1).resolve({ok: true, json: async () => ({ok: true,
        html: "<p>No feasible generated candidate</p>", schedules: []})});
    await pending;
    assert.equal(combined.generationContent.innerHTML, "<p>No feasible generated candidate</p>");
    assert.equal(combined.generationContent.hidden, false);
    assert.equal(page.summary.hidden, true);
    const unavailableCopy = combined.copyButton(0);
    await page.emit(unavailableCopy, "click");
    assert.equal(combined.candidates[0].sides.in_vivo.kind.value, "generated");
    pending = page.emit(combined.generate, "click");
    page.requests.at(-1).resolve({ok: true, json: async () => ({...generationPayload(), html: "<p>Combined preview</p>"})});
    await pending;
    assert.equal(cal.generationContent.innerHTML, "<p>Calibration preview</p>");
    page.task.value = "calibration";
    await page.emit(page.task, "change");
    assert.equal(cal.generationContent.hidden, true);
    await page.emit(cal.generationToggle, "click");
    assert.equal(cal.generationContent.hidden, false);
    const calCopy = cal.copyButton(0);
    await page.emit(calCopy, "click");
    assert.equal(cal.candidates[0].sides.in_vivo.kind.value, "manual");
    assert.equal(combined.candidates[0].sides.in_vivo.kind.value, "generated");
    assert.equal(combined.generationContent.innerHTML, "<p>Combined preview</p>");
});

test("combined incomplete or superseded generation cannot overwrite a retained preview or draft", async () => {
    const page = fixture({combined: true});
    const controls = page.combined, candidate = controls.candidates[0];
    controls.ivivc.checked = true;
    for (const side of ["in_vitro", "in_vivo"]) candidate.sides[side].kind.value = "generated";
    page.task.value = "combined";
    await page.emit(page.task, "change");
    let pending = page.emit(controls.generate, "click");
    page.requests.at(-1).resolve({ok: true, json: async () => generationPayload([
        {candidate_index: 0, side: "in_vitro", times: [0, 2, 4]},
        {candidate_index: 0, side: "in_vivo", times: [0, 4, 8]},
    ])});
    await pending;
    const previous = controls.generationContent.innerHTML;
    pending = page.emit(controls.generate, "click");
    page.requests.at(-1).resolve({ok: true, json: async () => ({...generationPayload(), html: "<p>Partial candidate</p>"})});
    await pending;
    assert.equal(controls.generationContent.innerHTML, previous);
    assert.equal(page.summary.hidden, false);
    pending = page.emit(controls.generate, "click");
    candidate.sides.in_vivo.count.value = "4";
    await page.emit(candidate.sides.in_vivo.count, "input");
    page.requests.at(-1).resolve({ok: false, json: async () => ({ok: false, errors: [
        {field_id: candidate.name.id, message: "Superseded generation error"},
    ]})});
    await pending;
    assert.equal(controls.generationContent.innerHTML, previous);
    assert(!page.summary.textContent.includes("Superseded generation error"));
    assert.notEqual(candidate.name.getAttribute("aria-invalid"), "true");
    const staleCopy = controls.copyButton(0);
    await page.emit(staleCopy, "click");
    assert.equal(candidate.sides.in_vivo.kind.value, "generated");
    assert.equal(candidate.sides.in_vivo.count.value, "4");
    assert.equal(controls.generate.disabled, false);
});

function combinedVariant(index, replicateCounts, times, {name = "Resolved variant", sweep = true, id} = {}) {
    const identity = id || "c" + index + Object.entries(replicateCounts).map(([side, count]) =>
        "_" + side.replace("in_", "") + count).join("");
    return Object.entries(times).map(([side, values]) => ({candidate_index: index,
        variant_id: identity, candidate_name: name, replicate_counts: replicateCounts,
        is_sweep: sweep, side, times: values}));
}

test("combined replicate choices preserve pairing policy while submitting only relevant axes", async () => {
    const page = fixture({combined: true});
    const controls = page.combined, candidate = controls.candidates[0];
    controls.ivivc.checked = true;
    candidate.sides.in_vitro.replicates.value = "2, 4";
    candidate.sides.in_vivo.replicates.value = "3, 6";
    page.task.value = "combined";
    await page.emit(page.task, "change");
    assert.equal(candidate.combinations.disabled, false);
    assert.equal(candidate.replicateSummary.dataset.expandedCount, "2");
    candidate.combinations.value = "all";
    await page.emit(candidate.combinations, "change");
    assert.equal(candidate.replicateSummary.dataset.expandedCount, "4");
    assert.equal(controls.expansionSummary.dataset.expandedCount, "4");
    assert.equal(page.requests.length, 0);
    await page.successfulCalculation();
    let submitted = new Map(page.requests.at(-1).options.body.entries());
    assert.equal(submitted.get("combined_candidate_0_replicate_combinations"), "all");
    assert.equal(submitted.get("combined_candidate_0_in_vitro_replicates"), "2, 4");
    assert.equal(submitted.get("combined_candidate_0_in_vivo_replicates"), "3, 6");

    candidate.sides.in_vitro.replicates.value = "2";
    await page.emit(candidate.sides.in_vitro.replicates, "input");
    assert.equal(candidate.combinations.disabled, true);
    assert.equal(candidate.replicateSummary.dataset.expandedCount, "2");
    await page.successfulCalculation();
    submitted = new Map(page.requests.at(-1).options.body.entries());
    assert(!submitted.has("combined_candidate_0_replicate_combinations"));
    candidate.sides.in_vitro.replicates.value = "2, 4";
    await page.emit(candidate.sides.in_vitro.replicates, "input");
    assert.equal(candidate.combinations.value, "all");
    assert.equal(candidate.combinations.disabled, false);
    controls.sides.in_vivo.mode.value = "fixed";
    await page.emit(controls.sides.in_vivo.mode, "change");
    assert.equal(candidate.combinations.disabled, true);
    assert.equal(candidate.replicateSummary.dataset.expandedCount, "2");
    await page.successfulCalculation();
    submitted = new Map(page.requests.at(-1).options.body.entries());
    assert(!submitted.has("combined_candidate_0_in_vivo_replicates"));
    assert.equal(candidate.sides.in_vivo.replicates.value, "3, 6");
});

test("copying a replicate variant adds a scalar candidate and preserves the original sweep and manual companion", async () => {
    const page = fixture({combined: true});
    const controls = page.combined, original = controls.candidates[0];
    controls.ivivc.checked = true;
    original.name.value = "A".repeat(80);
    original.sides.in_vitro.replicates.value = "3, 6";
    original.sides.in_vitro.times.value = "1, 2, 4";
    original.sides.in_vivo.replicates.value = "2, 4";
    original.sides.in_vivo.kind.value = "generated";
    page.task.value = "combined";
    await page.emit(page.task, "change");
    await page.emit(controls.add, "click");
    const suffix = " — copy 1";
    controls.candidates[1].name.value = original.name.value.slice(0, 80 - suffix.length) + suffix;
    await page.successfulCalculation("<p>Prior comparison</p>");
    const first = combinedVariant(0, {in_vitro: 3, in_vivo: 2}, {in_vivo: [0, 4]});
    const selected = combinedVariant(0, {in_vitro: 6, in_vivo: 4}, {in_vivo: [0, 8]});
    const pending = page.emit(controls.generate, "click");
    page.requests.at(-1).resolve({ok: true, json: async () => generationPayload([...first, ...selected])});
    await pending;
    const copy = controls.copyButton(selected[0].variant_id);
    await page.emit(copy, "click");
    const added = controls.candidates[2];
    assert.equal(added.row.dataset.combinedActive, "true");
    assert.equal(added.name.value.length, 80);
    assert.notEqual(added.name.value, controls.candidates[1].name.value);
    assert.notEqual(added.name.value, original.name.value);
    assert.equal(original.sides.in_vitro.replicates.value, "3, 6");
    assert.equal(original.sides.in_vivo.replicates.value, "2, 4");
    assert.equal(original.sides.in_vivo.kind.value, "generated");
    assert.equal(added.sides.in_vitro.replicates.value, "6");
    assert.equal(added.sides.in_vivo.replicates.value, "4");
    assert.equal(added.sides.in_vitro.times.value, "1, 2, 4");
    assert.equal(added.sides.in_vivo.times.value, "0, 8");
    assert.equal(added.sides.in_vitro.kind.value, "manual");
    assert.equal(added.sides.in_vivo.kind.value, "manual");
    assert.equal(added.combinations.disabled, true);
    assert.equal(controls.sides.in_vivo.sampling.constraints.checked, true);
    assert.equal(controls.sides.in_vitro.sampling.constraints.checked, false);
    assert.equal(page.comparisonStatus.dataset.state, "stale");
    assert.equal(page.content.innerHTML, "<p>Prior comparison</p>");
    assert.equal(page.document.activeElement, added.sides.in_vivo.times);
    assert.equal(copy.disabled, true);
    await page.successfulCalculation();
    const submitted = new Map(page.requests.at(-1).options.body.entries());
    assert.equal(submitted.get("combined_candidate_0_in_vivo_replicates"), "2, 4");
    assert.equal(submitted.get("combined_candidate_2_in_vivo_replicates"), "4");
    assert.equal(submitted.get("combined_candidate_2_in_vitro_times"), "1, 2, 4");
});

test("a sweep copy cannot replace a draft or exceed the row and expanded-candidate limits", async () => {
    const page = fixture({combined: true});
    const controls = page.combined, candidate = controls.candidates[0];
    candidate.sides.in_vivo.kind.value = "generated";
    candidate.sides.in_vivo.replicates.value = "3, 6";
    page.task.value = "combined";
    await page.emit(page.task, "change");
    for (let index = 1; index < 6; index++) await page.emit(controls.add, "click");
    const rows = combinedVariant(0, {in_vivo: 3}, {in_vivo: [0, 4, 8]});
    const pending = page.emit(controls.generate, "click");
    page.requests.at(-1).resolve({ok: true, json: async () => generationPayload(rows)});
    await pending;
    const copy = controls.copyButton(rows[0].variant_id);
    await page.emit(candidate.name, "change"); // Synchronize the newly inserted test button without changing values.
    assert.equal(copy.disabled, true);
    assert(copy.title.length > 0);
    const before = controls.candidates.map(row => [row.name.value, row.sides.in_vivo.times.value,
        row.sides.in_vivo.kind.value, row.sides.in_vivo.replicates.value]);
    await page.emit(copy, "click");
    assert.deepEqual(controls.candidates.map(row => [row.name.value, row.sides.in_vivo.times.value,
        row.sides.in_vivo.kind.value, row.sides.in_vivo.replicates.value]), before);

    const bounded = fixture({combined: true});
    const full = bounded.combined, sweep = full.candidates[0];
    full.ivivc.checked = true;
    sweep.sides.in_vivo.kind.value = "generated";
    for (const row of full.candidates.slice(0, 4)) {
        row.sides.in_vitro.replicates.value = "1,2,3,4,5";
        row.sides.in_vivo.replicates.value = "1,2,3,4,5";
        row.combinations.value = "all";
    }
    bounded.task.value = "combined";
    await bounded.emit(bounded.task, "change");
    for (let index = 1; index < 4; index++) await bounded.emit(full.add, "click");
    assert.equal(full.expansionSummary.dataset.expandedCount, "100");
    assert.equal(full.candidates[4].row.dataset.combinedActive, "false");
    const variant = combinedVariant(0, {in_vitro: 1, in_vivo: 1}, {in_vivo: [0, 4, 8]});
    const request = bounded.emit(full.generate, "click");
    bounded.requests.at(-1).resolve({ok: true, json: async () => generationPayload(variant)});
    await request;
    const blocked = full.copyButton(variant[0].variant_id);
    await bounded.emit(sweep.name, "change");
    assert.equal(blocked.disabled, true);
    assert(blocked.title.length > 0);
    await bounded.emit(blocked, "click");
    assert.equal(full.candidates[4].row.dataset.combinedActive, "false");
    assert.equal(sweep.sides.in_vivo.replicates.value, "1,2,3,4,5");
});

test("malformed or incomplete replicate variants retain the prior preview and cannot change the draft", async () => {
    const page = fixture({combined: true});
    const controls = page.combined, candidate = controls.candidates[0];
    controls.ivivc.checked = true;
    for (const side of ["in_vitro", "in_vivo"]) {
        candidate.sides[side].kind.value = "generated";
        candidate.sides[side].replicates.value = "3, 6";
    }
    page.task.value = "combined";
    await page.emit(page.task, "change");
    const first = combinedVariant(0, {in_vitro: 3, in_vivo: 3}, {in_vitro: [0, 2], in_vivo: [0, 4]});
    const second = combinedVariant(0, {in_vitro: 6, in_vivo: 6}, {in_vitro: [0, 3], in_vivo: [0, 6]});
    let pending = page.emit(controls.generate, "click");
    page.requests.at(-1).resolve({ok: true, json: async () => ({...generationPayload([...first, ...second]), html: "<p>Valid variants</p>"})});
    await pending;
    const mismatched = [first[0], {...second[1], variant_id: first[0].variant_id}];
    const crossed = combinedVariant(0, {in_vitro: 3, in_vivo: 6}, {in_vitro: [0, 2], in_vivo: [0, 4]});
    const legacy = first.map(({candidate_index, side, times}) => ({candidate_index, side, times}));
    for (const invalid of [[first[0]], mismatched, crossed, legacy]) {
        pending = page.emit(controls.generate, "click");
        page.requests.at(-1).resolve({ok: true, json: async () => ({...generationPayload(invalid), html: "<p>Invalid variants</p>"})});
        await pending;
        assert.equal(controls.generationContent.innerHTML, "<p>Valid variants</p>");
        assert.equal(candidate.sides.in_vivo.kind.value, "generated");
        assert.equal(candidate.sides.in_vivo.times.value, "0,4,8");
        assert.equal(candidate.sides.in_vivo.replicates.value, "3, 6");
    }
    // A prospective manual companion need not yet supply its schedule for a
    // generation-only request; its valid replicate axis still defines identity.
    candidate.sides.in_vitro.kind.value = "manual";
    candidate.sides.in_vitro.times.value = "";
    candidate.sides.in_vitro.replicates.value = "3.0 6e0";
    candidate.sides.in_vivo.replicates.value = "+3, 6";
    await page.emit(candidate.sides.in_vitro.kind, "change");
    assert.equal(candidate.combinations.disabled, false);
    assert.equal(candidate.replicateSummary.dataset.expandedCount, "2");
    const oneGeneratedSide = combinedVariant(0, {in_vitro: 3, in_vivo: 3}, {in_vivo: [0, 4]});
    pending = page.emit(controls.generate, "click");
    page.requests.at(-1).resolve({ok: true, json: async () => ({...generationPayload(oneGeneratedSide), html: "<p>Companion axis retained</p>"})});
    await pending;
    assert.equal(controls.generationContent.innerHTML, "<p>Companion axis retained</p>");
    controls.sides.in_vitro.mode.value = "additions";
    await page.emit(controls.sides.in_vitro.mode, "change");
    assert.equal(candidate.replicateSummary.dataset.expandedCount, "");
});

function systematicVariant(mode, allocation, times, {sweep = true} = {}) {
    const entries = ["in_vitro", "in_vivo"].filter(side => allocation[side]).map(side => [side, allocation[side]]);
    const identity = "s_" + mode + entries.map(([side, counts]) =>
        "_" + side.replace("in_", "") + counts.number_of_times + "x" + counts.replicates).join("");
    const name = "Systematic [" + entries.map(([side, counts]) =>
        side.replaceAll("_", " ") + " N=" + counts.number_of_times + ", n=" + counts.replicates).join("; ") + "]";
    return Object.entries(times).map(([side, values]) => ({candidate_index: -1,
        variant_id: identity, candidate_name: name, origin: "systematic", sweep_mode: mode,
        allocation, replicate_counts: Object.fromEntries(entries.map(([key, counts]) => [key, counts.replicates])),
        shared_coordinates: mode === "matched" ? entries[0][1] : null,
        is_sweep: sweep, side, times: values}));
}

test("systematic defaults submit one matched grid and exclude unused named specifications", async () => {
    const page = fixture({combined: true, sweeps: true});
    const controls = page.combined;
    controls.recovery.in_vitro.checked = true;
    page.task.value = "combined";
    await page.emit(page.task, "change");
    assert.equal(controls.expansionSummary.dataset.expandedCount, "9");
    assert.equal(controls.workloadSummary.dataset.candidateSimulations, "900");
    assert.equal(controls.generate.disabled, false);
    for (const side of ["in_vitro", "in_vivo"]) {
        assert.equal(controls.sides[side].sampling.first.disabled, false);
        assert.equal(controls.sides[side].sampling.includeZero.disabled, false);
        assert.equal(page.submitted().get("combined_" + side + "_include_zero"), "on");
        assert.equal(controls.sweep.sides[side].times.disabled, true);
    }
    await page.successfulCalculation();
    const submitted = new Map(page.requests.at(-1).options.body.entries());
    assert.equal(submitted.get("combined_sweep_enabled"), "on");
    assert.equal(submitted.get("combined_sweep_mode"), "matched");
    assert.equal(submitted.get("combined_sweep_number_of_times"), "3, 4, 5");
    assert.equal(submitted.get("combined_sweep_replicates"), "1, 2, 3");
    assert(!Array.from(submitted.keys()).some(key => key.startsWith("combined_candidate_")));
    assert(!submitted.has("combined_sweep_in_vitro_number_of_times"));
    assert(!submitted.has("combined_sweep_in_vivo_replicates"));
});

test("sweep modes retain independent and held allocations while excluding inactive fields", async () => {
    const page = fixture({combined: true, sweeps: true});
    const controls = page.combined, sweep = controls.sweep;
    controls.recovery.in_vitro.checked = true;
    sweep.times.value = "3, 7";
    sweep.replicates.value = "2, 5";
    page.task.value = "combined";
    await page.emit(page.task, "change");
    sweep.mode.value = "independent";
    await page.emit(sweep.mode, "change");
    assert.equal(controls.expansionSummary.dataset.expandedCount, "81");
    assert(!page.submitted().has("combined_sweep_number_of_times"));
    sweep.sides.in_vitro.times.value = "4, 8";
    sweep.sides.in_vitro.replicates.value = "2, 4";
    sweep.sides.in_vivo.times.value = "3, 6";
    sweep.sides.in_vivo.replicates.value = "1, 3";
    await page.emit(sweep.sides.in_vivo.replicates, "input");
    assert.equal(controls.expansionSummary.dataset.expandedCount, "16");
    sweep.mode.value = "in_vitro";
    await page.emit(sweep.mode, "change");
    assert.equal(controls.expansionSummary.dataset.expandedCount, "4");
    assert.equal(sweep.sides.in_vivo.times.value, "3");
    assert.equal(sweep.sides.in_vivo.replicates.value, "3");
    sweep.sides.in_vivo.times.value = "5";
    sweep.sides.in_vivo.replicates.value = "6";
    await page.emit(sweep.sides.in_vivo.replicates, "input");
    sweep.mode.value = "independent";
    await page.emit(sweep.mode, "change");
    assert.equal(sweep.sides.in_vitro.times.value, "4, 8");
    assert.equal(sweep.sides.in_vivo.times.value, "3, 6");
    assert.equal(sweep.sides.in_vivo.replicates.value, "1, 3");
    sweep.mode.value = "in_vitro";
    await page.emit(sweep.mode, "change");
    assert.equal(sweep.sides.in_vivo.times.value, "5");
    assert.equal(sweep.sides.in_vivo.replicates.value, "6");
    controls.sides.in_vivo.mode.value = "fixed";
    await page.emit(controls.sides.in_vivo.mode, "change");
    assert(!page.submitted().has("combined_sweep_in_vivo_number_of_times"));
    assert(!page.submitted().has("combined_sweep_in_vitro_number_of_times"));
    assert.equal(page.submitted().get("combined_sweep_number_of_times"), "3, 7");
    page.task.value = "study";
    await page.emit(page.task, "change");
    assert(!Array.from(page.submitted().keys()).some(key => key.startsWith("combined_sweep_")));
    page.task.value = "combined";
    controls.sides.in_vivo.mode.value = "prospective";
    await page.emit(page.task, "change");
    assert.equal(sweep.mode.value, "in_vitro");
    assert.equal(sweep.sides.in_vivo.times.value, "5");
    assert.equal(sweep.sides.in_vivo.replicates.value, "6");
    assert.equal(controls.expansionSummary.dataset.expandedCount, "4");
});

test("retained-only comparisons omit sweep fields and retain a named baseline when its section is collapsed", async () => {
    const page = fixture({combined: true, sweeps: true});
    const controls = page.combined;
    page.task.value = "combined";
    controls.sides.in_vivo.mode.value = "fixed";
    await page.emit(page.task, "change");
    assert(!Array.from(page.submitted().keys()).some(key => key.startsWith("combined_sweep_")));
    assert.equal(controls.generate.disabled, true);
    await page.emit(controls.add, "click");
    assert.equal(controls.namedDetails.open, true);
    const candidate = controls.candidates[0];
    candidate.name.value = "Retained baseline";
    await page.emit(candidate.name, "input");
    controls.namedDetails.open = false;
    await page.emit(controls.namedDetails, "toggle");
    assert.equal(controls.expansionSummary.dataset.expandedCount, "1");
    assert.equal(page.submitted().get("combined_candidate_0_name"), "Retained baseline");
    assert(!page.submitted().has("combined_candidate_0_in_vivo_times"));
    assert(!page.submitted().has("combined_sweep_enabled"));
    await page.successfulCalculation();
    controls.sides.in_vivo.mode.value = "prospective";
    await page.emit(controls.sides.in_vivo.mode, "change");
    assert.equal(controls.sweep.enabled.checked, true);
    assert.equal(controls.expansionSummary.dataset.expandedCount, "10");
    assert.equal(page.comparisonStatus.dataset.state, "stale");
});

test("copying a systematic allocation adds one manual named design and preserves its generating sweep", async () => {
    for (const multiple of [true, false]) {
        const replicateChoices = multiple ? "1, 2" : "2";
        const page = fixture({combined: true, sweeps: true});
        const controls = page.combined, sweep = controls.sweep;
        controls.recovery.in_vitro.checked = true;
        sweep.times.value = "3";
        sweep.replicates.value = replicateChoices;
        page.task.value = "combined";
        await page.emit(page.task, "change");
        await page.successfulCalculation("<p>Retained comparison</p>");
        const allocation = {in_vitro: {number_of_times: 3, replicates: 2},
                            in_vivo: {number_of_times: 3, replicates: 2}};
        const rows = systematicVariant("matched", allocation, {in_vitro: [0, 2, 4], in_vivo: [0, 4, 8]}, {sweep: multiple});
        const pending = page.emit(controls.generate, "click");
        page.requests.at(-1).resolve({ok: true, json: async () => generationPayload(rows)});
        await pending;
        const copy = controls.copyButton(rows[0].variant_id);
        await page.emit(copy, "click");
        const added = controls.candidates[0];
        assert.equal(added.row.dataset.combinedActive, "true");
        assert.equal(controls.namedDetails.open, true);
        assert.equal(sweep.enabled.checked, true);
        assert.equal(sweep.times.value, "3");
        assert.equal(sweep.replicates.value, replicateChoices);
        assert.equal(controls.expansionSummary.dataset.expandedCount, multiple ? "3" : "2");
        assert.equal(added.sides.in_vitro.times.value, "0, 2, 4");
        assert.equal(added.sides.in_vivo.times.value, "0, 4, 8");
        for (const side of ["in_vitro", "in_vivo"]) {
            assert.equal(added.sides[side].replicates.value, "2");
            assert.equal(added.sides[side].kind.value, "manual");
            assert.equal(controls.sides[side].sampling.constraints.checked, true);
        }
        assert.notEqual(added.name.value, rows[0].candidate_name);
        assert.equal(copy.disabled, true);
        assert.equal(page.content.innerHTML, "<p>Retained comparison</p>");
        assert.equal(page.comparisonStatus.dataset.state, "stale");
        await page.successfulCalculation();
        const submitted = new Map(page.requests.at(-1).options.body.entries());
        assert.equal(submitted.get("combined_sweep_replicates"), replicateChoices);
        assert.equal(submitted.get("combined_candidate_0_in_vivo_replicates"), "2");
    }
});

test("systematic and named candidates share the cap and an oversized request is stopped before fetching", async () => {
    const page = fixture({combined: true, sweeps: true});
    const controls = page.combined, sweep = controls.sweep;
    sweep.times.value = "1,2,3,4,5,6,7,8,9,10";
    sweep.replicates.value = "1,2,3,4,5,6,7,8,9,10";
    page.task.value = "combined";
    await page.emit(page.task, "change");
    assert.equal(controls.expansionSummary.dataset.expandedCount, "100");
    assert.equal(controls.workloadSummary.dataset.candidateSimulations, "10000");
    await page.emit(controls.add, "click");
    assert.equal(controls.expansionSummary.dataset.expandedCount, "101");
    await page.emit(page.form, "submit");
    assert.equal(page.requests.length, 0);
    assert.equal(page.summary.hidden, false);
    await page.emit(controls.generate, "click");
    assert.equal(page.requests.length, 0);
    await page.emit(controls.candidates[0].remove, "click");
    assert.equal(controls.expansionSummary.dataset.expandedCount, "100");
    sweep.enabled.checked = false;
    await page.emit(sweep.enabled, "change");
    await page.emit(page.form, "submit");
    assert.equal(page.requests.length, 0);
    assert.equal(page.summary.hidden, false);
});

test('prominent workload counts, active budgets, and editing links follow the current Combined inputs', async () => {
    const page = fixture({combined: true, sweeps: true});
    const controls = page.combined, size = controls.workload, sweep = controls.sweep;
    controls.recovery.in_vitro.checked = true;
    controls.ivivc.checked = true; controls.intervalDraws.value = '100'; sweep.mode.value = 'independent';
    page.task.value = 'combined'; await page.emit(page.task, 'change');
    assert.equal(size.panel.tagName, 'SECTION');
    assert.equal(size.total.textContent, '81 candidates · 8,100 candidate-study simulations');
    assert.match(size.breakdown.textContent, /81 systematic · 0 named · Maximum 100/);
    assert.match(size.limits.textContent, /20,000 candidate-study simulations.*10,000,000 IVIVC propagation draws.*100,000,000 evaluated point draws/);
    assert.match(size.draws.textContent, /810,000 IVIVC propagation draws/);
    assert.equal(size.attention.hidden, true);
    assert.equal(size.links.draws.hidden, false);
    assert.equal(size.sampling.in_vitro.hidden, false); assert.equal(size.sampling.in_vivo.hidden, false);
    assert.match(controls.overview.sections.compared_designs.textContent, /81 candidates requested/);
    assert.match(controls.overview.sections.calculated_results.textContent, /8,100 candidate-study simulations requested \(limit 20,000\)/);
    assert.match(liveMapStage(page, 'allocations').textContent, /81 candidates requested/);
    assert.match(liveMapStage(page, 'results').textContent, /8,100 candidate-study simulations requested/);
    controls.overview.panel.open = false; controls.map.panel.open = false;
    await page.emit(size.links.studies, 'click');
    assert.equal(page.document.activeElement, page.simulations); assert.equal(page.details.open, true);
    await page.emit(size.links.named, 'click');
    assert.equal(page.document.activeElement, controls.namedDetails); assert.equal(controls.namedDetails.open, true);
    await page.emit(size.sampling.in_vivo, 'click');
    assert.equal(page.document.activeElement.id, 'combined-in_vivo-sampling-opportunities');
    await page.emit(size.links.counts, 'click'); assert.equal(page.document.activeElement, sweep.enabled);
    controls.namedDetails.open = false; controls.overview.panel.open = false; controls.map.panel.open = false;
    page.simulations.value = '200'; await page.emit(page.simulations, 'input');
    assert.match(size.total.textContent, /16,200 candidate-study simulations/);
    assert.equal(controls.namedDetails.open, false); assert.equal(controls.overview.panel.open, false); assert.equal(controls.map.panel.open, false);
    sweep.sides.in_vivo.replicates.value = '';
    await page.emit(sweep.sides.in_vivo.replicates, 'input');
    assert.match(size.total.textContent, /Candidate count unresolved · Simulation count unresolved/);
    assert.equal(size.total.dataset.candidateSimulations, ''); assert.equal(size.draws.hidden, true);
    assert.equal(size.attention.hidden, false); assert.equal(size.attention.dataset.state, 'error');
    sweep.sides.in_vivo.replicates.value = '1,2,3'; controls.target.checked = true;
    await page.emit(controls.target, 'change');
    assert.match(size.total.textContent, /16,200 candidate-study simulations/);
    assert.equal(size.attention.dataset.state, 'pending'); assert.match(size.attention.textContent, /checked during calculation/);
    controls.ivivc.checked = false; controls.recovery.in_vitro.checked = false;
    await page.emit(controls.ivivc, 'change');
    assert.equal(size.draws.hidden, true); assert.equal(size.links.draws.hidden, true);
    assert.doesNotMatch(size.limits.textContent, /propagation draws/); assert.equal(size.sampling.in_vitro.hidden, true);
    controls.recovery.in_vivo.checked = false; await page.emit(controls.recovery.in_vivo, 'change');
    assert.match(size.total.textContent, /Choose an assessment/); assert.equal(size.total.dataset.candidateSimulations, '');
    assert.equal(page.requests.length, 0); assert.equal(page.simulations.value, '200'); assert.equal(controls.intervalDraws.value, '100');
});

test("workload guidance retains requested draws, marks unknown target work, and does not restrict generation", async () => {
    const page = fixture({combined: true, sweeps: true});
    const controls = page.combined, sweep = controls.sweep;
    controls.ivivc.checked = true;
    controls.intervalDraws.value = "100";
    sweep.mode.value = "independent";
    page.task.value = "combined";
    await page.emit(page.task, "change");
    assert.equal(controls.expansionSummary.dataset.expandedCount, "81");
    assert.equal(controls.workloadSummary.dataset.candidateSimulations, "8100");
    assert.equal(controls.workloadSummary.dataset.propagationDraws, "810000");
    await page.successfulCalculation();
    assert.equal(page.requests.length, 1);
    await page.emit(page.inputsButton, 'click');
    assert.equal(page.simulations.value, "100");
    assert.equal(controls.intervalDraws.value, "100");
    page.simulations.value = "10";
    await page.emit(page.simulations, "input");
    assert.equal(controls.workloadSummary.dataset.candidateSimulations, "810");
    assert.equal(controls.workloadSummary.dataset.propagationDraws, "81000");
    assert.equal(controls.workloadSummary.dataset.pointDraws, "243000");
    for (const invalid of ["1 2", "1,1", "-1,2"]) {
        controls.times.value = invalid;
        await page.emit(controls.times, "input");
        assert.equal(controls.workloadSummary.dataset.pointDraws, "");
        assert.equal(controls.times.value, invalid);
    }
    controls.times.value = "0,2,4";
    await page.emit(controls.times, "input");
    assert.equal(controls.workloadSummary.dataset.pointDraws, "243000");
    controls.target.checked = true;
    await page.emit(controls.target, "change");
    assert.equal(controls.workloadSummary.dataset.pointDraws, "");
    page.simulations.value = "unused invalid count";
    controls.intervalDraws.value = "unused invalid count";
    await page.emit(page.simulations, "input");
    const pending = page.emit(controls.generate, "click");
    assert.equal(page.requests.length, 2);
    page.requests.at(-1).resolve({ok: true, json: async () => generationPayload([])});
    await pending;
    assert.equal(controls.generationContent.hidden, false);
    assert.equal(page.simulations.value, "unused invalid count");
    assert.equal(controls.intervalDraws.value, "unused invalid count");
});

test("invalid systematic preview allocations and stale mode changes cannot replace or copy retained results", async () => {
    const page = fixture({combined: true, sweeps: true});
    const controls = page.combined;
    controls.recovery.in_vitro.checked = true;
    page.task.value = "combined";
    await page.emit(page.task, "change");
    const allocation = {in_vitro: {number_of_times: 3, replicates: 2},
                        in_vivo: {number_of_times: 3, replicates: 2}};
    const rows = systematicVariant("matched", allocation, {in_vitro: [0, 2, 4], in_vivo: [0, 4, 8]});
    let pending = page.emit(controls.generate, "click");
    page.requests.at(-1).resolve({ok: true, json: async () => ({...generationPayload(rows), html: "<p>Valid systematic preview</p>"})});
    await pending;
    const unrequested = systematicVariant("matched", {
        in_vitro: {number_of_times: 3, replicates: 99}, in_vivo: {number_of_times: 3, replicates: 99}},
        {in_vitro: [0, 2, 4], in_vivo: [0, 4, 8]});
    const inconsistent = [rows[0], {...rows[1], allocation: {...allocation,
        in_vivo: {number_of_times: 4, replicates: 2}}}];
    for (const invalid of [[...rows, rows[0]], [rows[0]], unrequested, inconsistent]) {
        pending = page.emit(controls.generate, "click");
        page.requests.at(-1).resolve({ok: true, json: async () => ({...generationPayload(invalid), html: "<p>Invalid replacement</p>"})});
        await pending;
        assert.equal(controls.generationContent.innerHTML, "<p>Valid systematic preview</p>");
        assert.equal(page.summary.hidden, false);
        assert(controls.candidates.every(candidate => candidate.row.dataset.combinedActive === "false"));
    }
    const copy = controls.copyButton(rows[0].variant_id);
    controls.sweep.mode.value = "independent";
    await page.emit(controls.sweep.mode, "change");
    await page.emit(copy, "click");
    assert.equal(copy.disabled, true);
    assert(controls.candidates.every(candidate => candidate.row.dataset.combinedActive === "false"));
    assert.equal(controls.generationContent.innerHTML, "<p>Valid systematic preview</p>");
});

test('supporting navigation and numerical fallback links open their own collapsed ancestors without requests', async () => {
    const page = fixture({combined: true});
    page.task.value = 'combined'; await page.emit(page.task, 'change');
    await page.successfulCalculation();
    const append = (parent, tag, attributes = {}) => {
        const node = page.document.createElement(tag);
        for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
        parent.append(node); return node;
    };
    // Use real parent relationships, including non-heading summary targets.
    page.content.replaceChildren();
    const appendix = append(page.content, 'details');
    append(appendix, 'summary', {id: 'combined-supporting-heading', tabindex: '-1'});
    const outcomes = append(appendix, 'details');
    const outcomeTarget = append(outcomes, 'summary', {id: 'combined-outcomes-heading', tabindex: '-1'});
    const sourceDetails = append(appendix, 'details');
    const sourceTarget = append(sourceDetails, 'h4', {id: 'combined-source-values', tabindex: '-1'});
    const link = append(page.content, 'a', {'data-design-result-link': '', href: '#combined-source-values'});
    const child = append(link, 'span');
    const oldStatus = page.comparisonStatus.textContent;
    await page.emit(page.resultsButton, 'click');
    page.sectionSelect.value = 'combined-outcomes-heading';
    await page.emit(page.sectionSelect, 'change');
    assert.equal(appendix.open, true); assert.equal(outcomes.open, true);
    assert.equal(sourceDetails.open, false);
    assert.equal(page.document.activeElement, outcomeTarget);
    appendix.open = outcomes.open = false;
    const event = await page.emit(child, 'click');
    assert.equal(event.defaultPrevented, true);
    assert.equal(appendix.open, true); assert.equal(sourceDetails.open, true);
    assert.equal(outcomes.open, false);
    assert.equal(page.document.activeElement, sourceTarget);
    assert.equal(page.comparisonStatus.textContent, oldStatus);
    assert.equal(page.requests.length, 1);
    link.setAttribute('href', '#no-such-result');
    assert.equal((await page.emit(link, 'click')).defaultPrevented, false);
    link.setAttribute('href', '#task');
    assert.equal((await page.emit(link, 'click')).defaultPrevented, false, 'Result links cannot target the input form.');
});

test('local numerical details open beside their plots without opening the appendix or changing selection', async () => {
    const page = fixture({combined: true});
    page.task.value = 'combined'; await page.emit(page.task, 'change');
    await page.successfulCalculation();
    const append = (parent, tag, attributes = {}) => {
        const node = page.document.createElement(tag);
        for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
        parent.append(node); return node;
    };
    page.content.replaceChildren();
    const selected = append(page.content, 'input', {type: 'checkbox', 'data-combined-inspection-select': 'candidate-0'});
    selected.checked = true;
    append(page.content, 'h3', {id: 'combined-schedules-heading', tabindex: '-1'});
    const sampling = append(page.content, 'details');
    const samplingTarget = append(sampling, 'summary', {id: 'combined-sampling-details-heading'});
    append(page.content, 'h3', {id: 'combined-recovery-heading', tabindex: '-1'});
    const recovery = append(page.content, 'details');
    const recoveryTarget = append(recovery, 'summary', {id: 'combined-recovery-in_vivo-details-heading'});
    append(page.content, 'h3', {id: 'combined-ivivc-heading', tabindex: '-1'});
    const fitting = append(page.content, 'details');
    const fittingTarget = append(fitting, 'summary', {id: 'combined-ivivc-details-heading'});
    const appendix = append(page.content, 'details');
    append(appendix, 'summary', {id: 'combined-supporting-heading'});
    const link = append(page.content, 'a', {'data-design-result-link': '', href: '#combined-recovery-in_vivo-details-heading'});
    const status = page.comparisonStatus.textContent;
    await page.emit(page.resultsButton, 'click');
    const visible = page.sectionLinks.querySelectorAll('button').filter(button => !button.hidden);
    assert.deepEqual(visible.map(button => button.dataset.designSection), [
        'combined-schedules-heading', 'combined-sampling-details-heading', 'combined-recovery-heading',
        'combined-ivivc-heading', 'combined-ivivc-details-heading', 'combined-supporting-heading',
    ]);
    page.sectionSelect.value = 'combined-sampling-details-heading';
    await page.emit(page.sectionSelect, 'change');
    assert.equal(sampling.open, true);
    assert.equal(page.document.activeElement, samplingTarget);
    await page.emit(link, 'click');
    assert.equal(recovery.open, true);
    assert.equal(page.document.activeElement, recoveryTarget);
    page.sectionSelect.value = 'combined-ivivc-details-heading';
    await page.emit(page.sectionSelect, 'change');
    assert.equal(fitting.open, true);
    assert.equal(page.document.activeElement, fittingTarget);
    assert.equal(appendix.open, false);
    assert.equal(selected.checked, true);
    assert.equal(page.comparisonStatus.textContent, status);
    assert.equal(page.requests.length, 1);
});

test('optional equation startup cannot delay successful results or leave rejected rendering unhandled', async () => {
    const calls = [];
    let reject;
    const page = fixture({planning: true,
        equations: {
            dispose(container) {calls.push(['equations-dispose', container]);},
            initialize(container) {
                calls.push(['equations-initialize', container]);
                return new Promise((resolve, failure) => {reject = failure;});
            },
        },
        plots: Object.fromEntries(['purge', 'initialize', 'resize'].map(action =>
            [action, container => {calls.push(['plots-' + action, container]);}])),
    });
    await page.successfulCalculation('<section>Calculated model definitions and numerical results</section>');
    assert.equal(page.form.getAttribute('aria-busy'), 'false');
    assert.equal(page.summary.hidden, true);
    assert.deepEqual(calls.slice(0, 4).map(([action]) => action),
        ['equations-dispose', 'plots-purge', 'equations-initialize', 'plots-initialize']);
    assert.ok(calls.slice(0, 4).every(([, container]) => container === page.content));
    reject(new Error('Optional equation rendering failed'));
    await new Promise(resolve => setImmediate(resolve));
    assert.equal(page.summary.hidden, true);
    assert.equal(page.content.innerHTML, '<section>Calculated model definitions and numerical results</section>');
    assert.equal(page.requests.length, 1);
});

test('every task can navigate from its concise summary into closed complete settings and interpretation', async () => {
    for (const task of ['study', 'calibration', 'combined']) {
        const page = fixture({planning: true, calibration: true, combined: true});
        page.task.value = task; await page.emit(page.task, 'change');
        await page.successfulCalculation();
        page.content.replaceChildren();
        const append = (parent, tag, id) => {
            const node = page.document.createElement(tag);
            if (id) node.setAttribute('id', id);
            parent.append(node); return node;
        };
        const prefix = task === 'study' ? 'planning' : task;
        const heading = append(page.content, 'h3', prefix + '-context-heading');
        const settings = append(page.content, 'details');
        const settingsHeading = append(settings, 'summary', task === 'combined' ? 'combined-summary-heading' : prefix + '-settings-heading');
        const interpretation = append(page.content, 'details');
        const interpretationHeading = append(interpretation, 'h4', task === 'combined' ? 'combined-assumptions-heading' : prefix + '-result-heading');
        await page.emit(page.resultsButton, 'click');
        const visible = page.sectionLinks.querySelectorAll('button').filter(button => !button.hidden);
        assert.ok(visible.some(button => button.dataset.designSection === heading.id));
        assert.ok(visible.some(button => button.dataset.designSection === settingsHeading.id));
        const count = page.requests.length;
        page.sectionSelect.value = settingsHeading.id; await page.emit(page.sectionSelect, 'change');
        assert.equal(settings.open, true);
        assert.equal(interpretation.open, false);
        assert.equal(page.document.activeElement, settingsHeading);
        settings.open = false;
        page.sectionSelect.value = interpretationHeading.id; await page.emit(page.sectionSelect, 'change');
        assert.equal(interpretation.open, true);
        assert.equal(settings.open, false);
        assert.equal(page.document.activeElement, interpretationHeading);
        assert.equal(page.requests.length, count);
    }
});

test('live Combined overview describes active inputs and shared counts without requests or form changes', async () => {
    const page = fixture({planning: true, combined: true, sweeps: true});
    const panel = page.combined.overview;
    assert.equal(panel.panel.hidden, true);
    page.task.value = 'combined'; await page.emit(page.task, 'change');
    assert.equal(panel.panel.hidden, false);
    assert.equal(Object.keys(panel.sections).length, 6);
    assert.match(panel.sections.purpose.textContent, /in vivo curve recovery/);
    assert.doesNotMatch(panel.panel.textContent, /In vitro source model|Assessed IVIVC/);
    assert.match(panel.sections.calculated_results.textContent, /9 candidate designs requested/);
    assert.match(panel.sections.calculated_results.textContent, /checked during preview or calculation/);
    assert.match(panel.sections.expected_behavior.textContent, /Select in vivo measured source data/);
    const before = Array.from(page.submitted().entries());
    page.root.dispatchEvent({type: 'design-inputs-updated'});
    assert.deepEqual(Array.from(page.submitted().entries()), before);
    assert.equal(page.requests.length, 0);
    page.task.value = 'study'; await page.emit(page.task, 'change');
    assert.equal(panel.panel.hidden, true);
});

test('live overview preserves selected files, disclosure state, focus, and registered display names', async () => {
    const page = fixture({combined: true});
    page.task.value = 'combined'; await page.emit(page.task, 'change');
    const vivo = page.combined.sides.in_vivo, panel = page.combined.overview;
    const option = page.document.createElement('option');
    option.value = 'exponential'; option.textContent = 'Exponential display name'; vivo.model.append(option);
    const file = {name: '<source>&.csv', size: 77, lastModified: 4};
    vivo.sourceFile.files = [file];
    panel.panel.open = false;
    vivo.value.focus();
    await page.emit(vivo.sourceFile, 'change');
    assert.match(panel.sections.expected_behavior.textContent, /Exponential display name/);
    assert.ok(panel.sections.expected_behavior.textContent.includes(file.name));
    assert.equal(panel.sections.expected_behavior.querySelector('source'), null);
    assert.equal(vivo.sourceFile.files[0], file);
    assert.equal(page.document.activeElement, vivo.value);
    assert.equal(panel.panel.open, false);
    assert.equal(page.requests.length, 0);
    assert.equal(page.submitted().get('combined_in_vivo_source_file'), file);
});

test('live overview keeps reference IVIVC, fitted reference, recovery, assessed IVIVC, and target roles separate', async () => {
    const page = fixture({combined: true});
    const controls = page.combined, vivo = controls.sides.in_vivo, vitro = controls.sides.in_vitro;
    page.task.value = 'combined'; controls.ivivc.checked = true; controls.target.checked = true;
    vivo.mode.value = 'additions'; vivo.source.value = 'ivivc'; vitro.mode.value = 'fixed'; vitro.source.value = 'none';
    controls.reference.pair.in_vitro.value = 'exponential_normalized';
    vivo.model.value = 'exponential'; vivo.recoveryModel.value = 'linear';
    controls.pair.in_vivo.value = 'stretched_exponential';
    controls.reference.targetFile.files = [{name: 'reference-target.csv'}];
    controls.targetFile.files = [{name: 'assessment-target.csv'}];
    await page.emit(page.task, 'change');
    const parts = controls.overview.sections;
    assert.match(parts.expected_behavior.textContent, /Generating-reference IVIVC — in vitro model: exponential_normalized/);
    assert.match(parts.expected_behavior.textContent, /In vivo fitted generating-reference model: exponential/);
    assert.match(parts.expected_behavior.textContent, /reference-target.csv/);
    assert.doesNotMatch(parts.expected_behavior.textContent, /assessment-target.csv|Assessed IVIVC/);
    assert.match(parts.study_analysis.textContent, /In vivo recovery model: linear/);
    assert.match(parts.study_analysis.textContent, /Assessed IVIVC — in vivo model: stretched_exponential/);
    assert.match(parts.study_analysis.textContent, /assessment-target.csv/);
    assert.doesNotMatch(parts.study_analysis.textContent, /reference-target.csv/);
    assert.match(parts.compared_designs.textContent, /In vitro: Retained observations only/);
    assert.match(parts.retained_measurements.textContent, /responses and precision on the analyzed scale/);
    assert.equal(page.requests.length, 0);
});

test('fixed-only overview ignores dormant future allocation but describes an explicit historical-precision fallback', async () => {
    const page = fixture({combined: true});
    page.task.value = 'combined';
    const controls = page.combined, vivo = controls.sides.in_vivo;
    vivo.mode.value = 'fixed'; vivo.source.value = 'none';
    vivo.value.value = 'unused future error'; vivo.recoveryModel.value = 'linear';
    await page.emit(page.task, 'change');
    const parts = controls.overview.sections;
    assert.match(parts.purpose.textContent, /No new measurements are proposed/);
    assert.match(parts.expected_behavior.textContent, /errors and coverage requiring assumed truth will be unavailable/);
    assert.doesNotMatch(parts.compared_designs.textContent, /future individual variability|n =|unused future error/);
    assert.match(parts.study_analysis.textContent, /In vivo recovery model: linear/);
    vivo.source.value = 'scaling'; vivo.update.value = 'reweight_prior'; vivo.history.value = 'future_model';
    vivo.observation.value = 'constant_cv'; vivo.value.value = '.1';
    await page.emit(vivo.source, 'change');
    assert.match(parts.compared_designs.textContent, /historical-precision fallback: CV/);
    assert.doesNotMatch(parts.compared_designs.textContent, /future individual variability|n =/);
    assert.match(parts.expected_behavior.textContent, /prior trajectory weights once/);
    assert.match(parts.retained_measurements.textContent, /supplied SD\/SEM takes precedence/);
    assert.match(parts.purpose.textContent, /No new measurements are proposed/);
    assert.equal(page.requests.length, 0);
});

test('empty additions remain a retained baseline while incomplete new studies require sampling inputs', async () => {
    const page = fixture({combined: true});
    const controls = page.combined, vivo = controls.sides.in_vivo;
    page.task.value = 'combined'; vivo.mode.value = 'additions'; vivo.source.value = 'existing';
    controls.candidates[0].sides.in_vivo.times.value = '';
    await page.emit(page.task, 'change');
    assert.match(controls.overview.sections.purpose.textContent, /No new measurements are proposed/);
    assert.match(controls.overview.sections.compared_designs.textContent, /no proposed measurements/);
    assert.doesNotMatch(controls.overview.sections.compared_designs.textContent, /n =/);
    vivo.mode.value = 'prospective'; await page.emit(vivo.mode, 'change');
    assert.doesNotMatch(controls.overview.sections.purpose.textContent, /No new measurements are proposed/);
    assert.match(controls.overview.sections.compared_designs.textContent, /Enter in vivo sampling times or select generation/);
    assert.equal(page.requests.length, 0);
});

test('live independent counts, named designs, endpoints, and invalid workloads follow existing helpers', async () => {
    const page = fixture({combined: true, sweeps: true});
    const controls = page.combined;
    page.task.value = 'combined'; controls.recovery.in_vitro.checked = true;
    controls.sweep.mode.value = 'independent'; await page.emit(page.task, 'change');
    controls.sweep.sides.in_vitro.times.value = '2,4'; controls.sweep.sides.in_vitro.replicates.value = '1';
    controls.sweep.sides.in_vivo.times.value = '3'; controls.sweep.sides.in_vivo.replicates.value = '2,3';
    await page.emit(controls.sweep.sides.in_vivo.replicates, 'input');
    const parts = controls.overview.sections;
    assert.match(parts.compared_designs.textContent, /Independent counts/);
    assert.match(parts.compared_designs.textContent, /In vitro: New study; requested generated N = 2, 4; n = 1 /);
    assert.match(parts.compared_designs.textContent, /In vivo: New study; requested generated N = 3; n = 2, 3 /);
    assert.match(parts.calculated_results.textContent, /4 candidate designs requested/);
    await page.emit(controls.add, 'click');
    assert.match(parts.calculated_results.textContent, new RegExp(controls.expansionSummary.dataset.expandedCount + ' candidate designs requested'));
    controls.candidates[0].sides.in_vitro.kind.value = 'generated'; controls.candidates[0].sides.in_vitro.count.value = '2';
    await page.emit(controls.candidates[0].sides.in_vitro.kind, 'change');
    assert.doesNotMatch(parts.compared_designs.textContent, /generated N = 2, 4, 2/);
    controls.endpoints.t50.checked = controls.endpoints.t90.checked = false; controls.endpoints.custom.value = '75';
    await page.emit(controls.endpoints.custom, 'input');
    assert.match(parts.calculated_results.textContent, /Recovery endpoints: custom Tx: 75/);
    assert.doesNotMatch(parts.calculated_results.textContent, /T50|T90/);
    controls.sweep.sides.in_vitro.replicates.value = ''; await page.emit(controls.sweep.sides.in_vitro.replicates, 'input');
    assert.match(parts.calculated_results.textContent, /Candidate count is unresolved/);
    assert.match(controls.overview.sections.compared_designs.textContent, /whole counts/);
    controls.sweep.sides.in_vitro.replicates.value = '1'; page.simulations.value = '1e2';
    await page.emit(page.simulations, 'input');
    assert.match(parts.calculated_results.textContent, /review the simulated-study count/);
    assert.match(controls.overview.sections.calculated_results.textContent, /whole simulated studies/);
    assert.equal(page.requests.length, 0);
});

test('live file descriptions track current mapping availability without borrowing stale preview data', async () => {
    const page = fixture({combined: true});
    page.task.value = 'combined'; await page.emit(page.task, 'change');
    const input = page.combined.sides.in_vivo.sourceFile, parent = input.parentElement;
    const dataset = page.document.createElement('fieldset'); dataset.setAttribute('data-design-dataset', input.id);
    parent.children.splice(parent.children.indexOf(input), 1); parent.append(dataset); dataset.append(input);
    const columns = page.document.createElement('div'); columns.setAttribute('data-column-fields', '');
    const time = page.document.createElement('select'); time.setAttribute('id', input.id + '__course__time_column');
    dataset.append(time);
    input.files = [{name: 'source.csv', size: 1, lastModified: 1}];
    await page.emit(input, 'change');
    assert.match(page.combined.overview.sections.expected_behavior.textContent, /Load columns and check the mapping/);
    dataset.append(columns);
    page.root.dispatchEvent({type: 'design-inputs-updated'});
    assert.match(page.combined.overview.sections.expected_behavior.textContent, /Complete the column mapping/);
    time.value = 'Time'; page.root.dispatchEvent({type: 'design-inputs-updated'});
    assert.doesNotMatch(page.combined.overview.sections.expected_behavior.textContent, /column mapping/);
    const preview = page.document.createElement('div'); preview.textContent = 'Stale preview: 999 rows from another file'; dataset.append(preview);
    dataset.children.splice(dataset.children.indexOf(columns), 1);
    input.files = [{name: 'source.csv', size: 2, lastModified: 2}]; await page.emit(input, 'change');
    assert.match(page.combined.overview.sections.expected_behavior.textContent, /Load columns and check the mapping/);
    assert.doesNotMatch(page.combined.overview.panel.textContent, /999|another file|Stale preview/);
    assert.equal(page.requests.length, 0);
});

test('live draft edits during calculation leave the completed overview and submitted settings frozen', async () => {
    const page = fixture({combined: true, sweeps: true});
    page.task.value = 'combined'; await page.emit(page.task, 'change');
    const original = page.simulations.value;
    const pending = page.emit(page.form, 'submit', {submitter: page.calculate});
    const submitted = new Map(page.requests[0].options.body.entries());
    page.simulations.value = '7'; await page.emit(page.simulations, 'input');
    assert.match(page.combined.overview.sections.calculated_results.textContent, /7 simulated studies/);
    assert.equal(submitted.get('n_simulations'), original);
    const completed = '<section>Calculation used for these results: original settings</section>';
    page.requests[0].resolve({ok: true, json: async () => ({ok: true, html: completed})}); await pending;
    assert.equal(page.content.innerHTML, completed);
    assert.equal(page.comparisonStatus.dataset.state, 'stale');
    const vivo = page.combined.sides.in_vivo;
    vivo.recoveryModel.value = 'linear'; await page.emit(vivo.recoveryModel, 'change');
    assert.match(page.combined.overview.sections.study_analysis.textContent, /In vivo recovery model: linear/);
    assert.equal(page.content.innerHTML, completed);
    assert.equal(page.requests.length, 1);
});

test('missing or failing optional setup explanations cannot block calculations', async () => {
    for (const overview of [null, {update() { throw new Error('Optional explanation failed'); }}]) {
        const page = fixture({combined: true, overview});
        page.task.value = 'combined'; await page.emit(page.task, 'change');
        assert.equal(page.combined.overview.panel.hidden, true);
        assert.equal(page.combined.map.panel.hidden, true);
        await page.successfulCalculation();
        assert.equal(page.requests.length, 1);
        assert.equal(page.summary.hidden, true);
        assert.equal(page.comparisonStatus.dataset.state, 'current');
    }
});

test('live generation-only models and deterministic reference IVIVC do not acquire unselected fitting roles', async () => {
    const page = fixture({combined: true, sweeps: true});
    const controls = page.combined;
    page.task.value = 'combined'; controls.recovery.in_vivo.checked = false; controls.ivivc.checked = true;
    controls.sides.in_vivo.recoveryModel.value = 'linear';
    await page.emit(page.task, 'change');
    const parts = controls.overview.sections;
    assert.match(parts.compared_designs.textContent, /In vivo schedule-generation model: linear/);
    assert.doesNotMatch(parts.study_analysis.textContent, /recovery model/);
    assert.doesNotMatch(parts.purpose.textContent, /curve recovery/);
    assert.doesNotMatch(parts.calculated_results.textContent, /Recovery endpoints/);
    controls.sides.in_vivo.source.value = 'ivivc'; controls.reference.approach.value = 'approach3';
    await page.emit(controls.sides.in_vivo.source, 'change');
    assert.match(parts.expected_behavior.textContent, /Generating-reference IVIVC: approach3/);
    assert.match(parts.expected_behavior.textContent, /In vivo fitted generating-reference model/);
    assert.doesNotMatch(parts.expected_behavior.textContent, /Generating-reference IVIVC — .* model/);
    assert.doesNotMatch(controls.overview.sections.expected_behavior.textContent, /generating-reference ivivc — .* model/);
    assert.equal(page.requests.length, 0);
});

test('live time policies and profile variability use active sampling controls without inventing observations', async () => {
    const page = fixture({combined: true});
    const controls = page.combined, vivo = controls.sides.in_vivo, sampling = vivo.sampling;
    page.task.value = 'combined'; vivo.mode.value = 'additions'; vivo.source.value = 'existing';
    controls.candidates[0].sides.in_vivo.kind.value = 'generated';
    sampling.futurePolicy.value = 'gap_fill'; sampling.firstMode.value = 'latest_completed';
    sampling.fixed.value = '4'; sampling.excluded.value = '6'; sampling.baseline.value = '2';
    vivo.observation.value = 'time_profile_sd'; vivo.profile.files = [{name: 'future-profile.csv'}];
    vivo.value.value = 'inactive error';
    await page.emit(page.task, 'change');
    const text = controls.overview.sections.compared_designs.textContent;
    assert.match(text, /opportunity range: latest retained time/);
    assert.match(text, /earlier unmeasured times allowed/);
    assert.match(text, /required proposed times: 4/);
    assert.match(text, /unavailable proposed times: 6/);
    assert.match(text, /milestone baseline: 2; this does not add a measurement/);
    assert.match(text, /future individual variability: time-dependent individual SD/);
    assert.match(text, /future-profile.csv/);
    assert.doesNotMatch(text, /inactive error|prefer time zero/);
    sampling.futurePolicy.value = 'future_only'; await page.emit(sampling.futurePolicy, 'change');
    assert.match(controls.overview.sections.compared_designs.textContent, /future times only/);
    assert.equal(page.requests.length, 0);
});

test('live overview excludes unused baseline settings and replicate counts from zero-addition designs', async () => {
    const page = fixture({combined: true});
    const controls = page.combined, vivo = controls.sides.in_vivo;
    page.task.value = 'combined'; vivo.mode.value = 'additions'; vivo.source.value = 'existing';
    controls.candidates[0].sides.in_vivo.times.value = ''; controls.candidates[0].sides.in_vivo.replicates.value = '99';
    controls.endpoints.t50.checked = controls.endpoints.t90.checked = false; vivo.sampling.baseline.value = '';
    await page.emit(page.task, 'change');
    await page.emit(controls.add, 'click');
    const parts = controls.overview.sections;
    assert.match(parts.compared_designs.textContent, /n = 3 independent replicates/);
    assert.doesNotMatch(parts.compared_designs.textContent, /99|milestone baseline/);
    assert.doesNotMatch(controls.overview.sections.compared_designs.textContent, /milestone baseline/);
    assert.doesNotMatch(parts.calculated_results.textContent, /Generated times/);
    controls.endpoints.t50.checked = true; vivo.sampling.baseline.value = '4';
    await page.emit(controls.endpoints.t50, 'change');
    assert.match(parts.compared_designs.textContent, /milestone baseline: 4/);
    assert.equal(page.requests.length, 0);
});

const setupLink = (page, target, owner = page.combined.overview.panel) =>
    owner.querySelectorAll('[data-combined-setup-link]').find(link => link.dataset.setupTarget === target);
const setupIssues = (page, section) => page.combined.overview.sections[section].querySelectorAll('[data-setup-issue]');

test('setup attention appears beside missing files and models, with a deduplicated compact summary', async () => {
    const page = fixture({combined: true});
    page.task.value = 'combined'; await page.emit(page.task, 'change');
    const overview = page.combined.overview;
    assert.match(overview.sections.expected_behavior.textContent, /measured source data: not selected/);
    assert.equal(setupIssues(page, 'expected_behavior').length, 1);
    assert.equal(setupIssues(page, 'retained_measurements').length, 0);
    assert.match(overview.count.textContent, /1 to review/);
    assert.match(overview.status.textContent, /1 item needs/);
    assert.doesNotMatch(overview.status.textContent, /Select in vivo/);
    assert.equal(overview.issueList.children.length, 1);
    page.combined.sides.in_vivo.sourceFile.files = [{name: 'source.csv'}];
    page.combined.candidates[0].sides.in_vivo.kind.value = 'generated';
    await page.emit(page.combined.candidates[0].sides.in_vivo.kind, 'change');
    page.combined.sides.in_vivo.recoveryModel.value = '';
    await page.emit(page.combined.sides.in_vivo.recoveryModel, 'input');
    assert.match(overview.sections.study_analysis.textContent, /recovery model: not selected/);
    const generation = setupIssues(page, 'compared_designs'), recovery = setupIssues(page, 'study_analysis');
    assert.equal(generation.length, 1); assert.equal(recovery.length, 1);
    assert.equal(generation[0].dataset.setupIssue, recovery[0].dataset.setupIssue);
    assert.equal(overview.issueList.children.length, 1);
    assert.match(overview.count.textContent, /1 to review/);
    assert.equal(overview.sections.study_analysis.querySelectorAll('.design-setup-attention').length, 1);
    assert.equal(overview.sections.study_analysis.getAttribute('class'), null);
});

test('setup links edit complete settings and missing numeric inputs without rewriting form values', async () => {
    const page = fixture({combined: true});
    page.task.value = 'combined'; await page.emit(page.task, 'change');
    const vivo = page.combined.sides.in_vivo;
    vivo.value.value = ''; await page.emit(vivo.value, 'input');
    const [issue] = setupIssues(page, 'compared_designs');
    assert.match(issue.textContent, /Enter in vivo variability/);
    assert.equal(setupIssues(page, 'expected_behavior').length, 1); // Independent missing source.
    for (const target of ['combined_in_vivo_source', 'combined_in_vivo_model', 'combined_in_vivo_recovery_model',
        'combined_normalization', 'combined_in_vivo_mode', 'n_simulations', 'random_seed']) {
        const link = setupLink(page, target);
        assert.ok(link, target); assert.equal(link.tagName, 'A');
        assert.equal(link.getAttribute('href'), '#' + target);
        assert.ok(link.getAttribute('aria-label'));
    }
    const before = Array.from(page.submitted().entries());
    const jump = setupLink(page, 'combined_in_vivo_observation_value');
    const clicked = await page.emit(jump, 'click');
    assert.equal(clicked.defaultPrevented, true);
    assert.equal(page.document.activeElement, vivo.value);
    assert.deepEqual(Array.from(page.submitted().entries()), before);
    assert.equal(page.requests.length, 0);
});

test('setup mapping issues link to exact current columns and fall back to their file when mapping is replaced', async () => {
    const page = fixture({combined: true});
    const input = page.combined.sides.in_vivo.sourceFile, parent = input.parentElement;
    const dataset = page.document.createElement('fieldset'); dataset.setAttribute('data-design-dataset', input.id);
    parent.children.splice(parent.children.indexOf(input), 1); parent.append(dataset); dataset.append(input);
    const panel = page.document.createElement('details'); dataset.append(panel); panel.open = false;
    const columns = page.document.createElement('div'); columns.setAttribute('data-column-fields', ''); panel.append(columns);
    const time = page.document.createElement('select'); time.setAttribute('id', input.id + '__course__time_column'); columns.append(time);
    const response = page.document.createElement('select'); response.setAttribute('id', input.id + '__course__response_column'); columns.append(response);
    input.files = [{name: '<source>&.csv'}]; page.task.value = 'combined'; await page.emit(page.task, 'change');
    assert.equal(setupIssues(page, 'expected_behavior').length, 2);
    assert.match(page.combined.overview.sections.expected_behavior.textContent, /select the time column/);
    const link = setupLink(page, response.id, page.combined.overview.issueList);
    assert.ok(link); await page.emit(link, 'click');
    assert.equal(page.document.activeElement, response); assert.equal(panel.open, true);
    columns.children.splice(columns.children.indexOf(response), 1); response.parentElement = null;
    await page.emit(link, 'click');
    assert.equal(page.document.activeElement, input);
    assert.equal(input.files[0].name, '<source>&.csv');
    time.value = 'Time'; page.root.dispatchEvent({type: 'design-inputs-updated'});
    assert.equal(setupIssues(page, 'expected_behavior').length, 0);
    assert.equal(page.combined.overview.panel.querySelector('source'), null);
    assert.equal(page.requests.length, 0);
});

test('setup count and workload attention belongs to candidate and calculation entries with direct links', async () => {
    const page = fixture({combined: true, sweeps: true});
    page.task.value = 'combined'; await page.emit(page.task, 'change');
    const sweep = page.combined.sweep;
    sweep.replicates.value = '';
    await page.emit(sweep.replicates, 'input');
    assert.match(page.combined.overview.sections.compared_designs.textContent, /whole counts/);
    assert.ok(setupIssues(page, 'compared_designs').length);
    assert.equal(setupIssues(page, 'calculated_results').length, 0);
    const countLink = setupLink(page, sweep.replicates.id, page.combined.overview.issueList);
    assert.ok(countLink); await page.emit(countLink, 'click');
    assert.equal(page.document.activeElement, sweep.replicates);
    sweep.replicates.value = '1'; page.simulations.value = '1e2';
    await page.emit(page.simulations, 'input');
    assert.equal(setupIssues(page, 'compared_designs').length, 0);
    assert.match(page.combined.overview.sections.calculated_results.textContent, /whole simulated studies/);
    const simulationLink = setupLink(page, 'n_simulations', page.combined.overview.issueList);
    await page.emit(simulationLink, 'click');
    assert.equal(page.document.activeElement, page.simulations); assert.equal(page.details.open, true);
    page.simulations.value = ''; await page.emit(page.simulations, 'input');
    assert.equal(setupIssues(page, 'calculated_results').length, 1); // Missing and invalid describe the same input.
    assert.match(setupIssues(page, 'calculated_results')[0].textContent, /Missing input/);
});

test('intentional no-reference and empty-addition setups do not acquire missing-input attention', async () => {
    const page = fixture({combined: true});
    const vivo = page.combined.sides.in_vivo;
    page.task.value = 'combined'; vivo.mode.value = 'fixed'; vivo.source.value = 'none';
    vivo.existing.files = [{name: 'retained.csv'}];
    await page.emit(page.task, 'change');
    assert.match(page.combined.overview.sections.expected_behavior.textContent, /no generating reference/);
    assert.equal(setupIssues(page, 'expected_behavior').length, 0);
    assert.equal(page.combined.overview.issueList.children.length, 0);
    assert.equal(page.combined.overview.count.hidden, true);
    assert.equal(page.combined.overview.issues.hidden, true);
    assert.doesNotMatch(page.combined.overview.status.textContent, /ready|feasible/i);
    vivo.mode.value = 'additions'; vivo.source.value = 'existing';
    page.combined.candidates[0].sides.in_vivo.times.value = '';
    await page.emit(vivo.mode, 'change');
    assert.equal(setupIssues(page, 'compared_designs').length, 0);
    assert.equal(page.combined.overview.issueList.children.length, 0);
});

test('setup links open nested disclosures and preserve user navigation during an in-flight calculation', async () => {
    const page = fixture({combined: true});
    page.task.value = 'combined'; await page.emit(page.task, 'change');
    const vivo = page.combined.sides.in_vivo;
    const parent = page.document.createElement('details');
    vivo.sampling.timeOptions.parentElement.append(parent);
    const oldParent = vivo.sampling.timeOptions.parentElement;
    oldParent.children.splice(oldParent.children.indexOf(vivo.sampling.timeOptions), 1);
    parent.append(vivo.sampling.timeOptions); parent.open = vivo.sampling.timeOptions.open = false;
    page.root.dispatchEvent({type: 'design-inputs-updated'});
    const pending = page.emit(page.form, 'submit', {submitter: page.calculate});
    const before = Array.from(page.submitted().entries());
    const link = setupLink(page, vivo.sampling.baseline.id);
    assert.ok(link); await page.emit(link, 'click');
    assert.equal(parent.open, true); assert.equal(vivo.sampling.timeOptions.open, true);
    assert.equal(page.document.activeElement, vivo.sampling.baseline);
    page.requests[0].resolve({ok: true, json: async () => ({ok: true, html: '<p>Completed from original settings</p>'})});
    await pending;
    assert.equal(page.inputs.hidden, false); assert.equal(page.comparisonStatus.dataset.state, 'current');
    assert.equal(page.document.activeElement, vivo.sampling.baseline);
    assert.deepEqual(Array.from(page.submitted().entries()), before);
    assert.equal(page.requests.length, 1);
});

test('setup links preserve files, disclosure choices and focus across refreshes and resolution of issues', async () => {
    const page = fixture({combined: true});
    page.task.value = 'combined'; await page.emit(page.task, 'change');
    const overview = page.combined.overview, vivo = page.combined.sides.in_vivo;
    const link = setupLink(page, vivo.model.id); link.focus(); overview.issues.open = true;
    vivo.value.value = '.2'; page.root.dispatchEvent({type: 'design-inputs-updated'});
    assert.equal(page.document.activeElement, setupLink(page, vivo.model.id));
    assert.equal(overview.issues.open, true);
    overview.panel.open = false;
    const file = {name: 'source.csv', size: 4, lastModified: 1}; vivo.sourceFile.files = [file];
    vivo.value.focus(); await page.emit(vivo.sourceFile, 'change');
    assert.equal(overview.panel.open, false); assert.equal(page.document.activeElement, vivo.value);
    assert.equal(vivo.sourceFile.files[0], file); assert.equal(overview.issueList.children.length, 0);
    assert.equal(overview.issues.hidden, true); assert.equal(overview.issues.open, true);
    vivo.value.value = ''; await page.emit(vivo.value, 'input');
    assert.equal(overview.issues.hidden, false); assert.equal(overview.issues.open, true);
    assert.equal(page.requests.length, 0);
});

test('setup navigation falls back safely when a destination becomes inactive and never changes modes', async () => {
    const page = fixture({combined: true});
    page.task.value = 'combined'; await page.emit(page.task, 'change');
    const vivo = page.combined.sides.in_vivo;
    const link = setupLink(page, vivo.model.id);
    vivo.model.disabled = true;
    const before = Array.from(page.submitted().entries());
    await page.emit(link, 'click');
    assert.equal(page.document.activeElement, page.combined.dataHeading);
    assert.equal(vivo.model.disabled, true); assert.equal(vivo.mode.value, 'prospective');
    assert.deepEqual(Array.from(page.submitted().entries()), before);
    assert.equal(page.requests.length, 0);
});

const liveMapStage = (page, key) => page.combined.map.body.querySelector('[data-calculation-map-node="' + key + '"]');

test('live calculation map describes planned paths locally without changing submitted inputs', async () => {
    const page = fixture({planning: true, combined: true, sweeps: true});
    const map = page.combined.map;
    assert.equal(map.panel.hidden, true);
    page.task.value = 'combined'; await page.emit(page.task, 'change');
    const before = Array.from(page.submitted().entries());
    assert.equal(map.panel.hidden, false); assert.equal(map.panel.open, false);
    assert.equal(map.body.querySelector('[data-calculation-map-phase]').dataset.calculationMapPhase, 'draft');
    assert.match(liveMapStage(page, 'results').textContent, /9 candidate designs requested/);
    assert.match(liveMapStage(page, 'reference-in_vivo').textContent, /Separate measured source data/);
    assert.match(liveMapStage(page, 'simulation').textContent, /SD = .05/);
    assert.ok(liveMapStage(page, 'recovery-in_vivo'));
    assert.equal(liveMapStage(page, 'recovery-in_vitro'), null);
    assert.equal(liveMapStage(page, 'assessed-ivivc'), null);
    assert.ok(map.body.querySelectorAll('[data-calculation-map-node]').every(node =>
        ['planned', 'needs_input'].includes(node.dataset.calculationMapState)));
    page.root.dispatchEvent({type: 'design-inputs-updated'});
    assert.deepEqual(Array.from(page.submitted().entries()), before);
    assert.equal(page.requests.length, 0);
    page.task.value = 'study'; await page.emit(page.task, 'change');
    assert.equal(map.panel.hidden, true);
});

test('live map keeps reference IVIVC, fitted reference, recovery, assessed IVIVC and both targets distinct', async () => {
    const page = fixture({combined: true});
    const controls = page.combined, vivo = controls.sides.in_vivo;
    page.task.value = 'combined'; controls.ivivc.checked = true; controls.target.checked = true;
    controls.sides.in_vitro.mode.value = 'fixed'; controls.sides.in_vitro.source.value = 'none';
    vivo.mode.value = 'additions'; vivo.source.value = 'ivivc'; vivo.update.value = 'reweight_prior';
    vivo.model.value = 'exponential'; vivo.recoveryModel.value = 'linear';
    controls.reference.pair.in_vitro.value = 'exponential_normalized';
    controls.pair.in_vivo.value = 'stretched_exponential';
    controls.reference.targetFile.files = [{name: 'reference-target.csv'}];
    controls.targetFile.files = [{name: 'assessment-target.csv'}];
    await page.emit(page.task, 'change');
    const reference = liveMapStage(page, 'reference-in_vivo').textContent;
    assert.match(reference, /Generating-reference IVIVC — in vitro model: exponential_normalized/);
    assert.match(reference, /In vivo fitted generating-reference model: exponential/);
    assert.match(reference, /reference-target.csv/); assert.doesNotMatch(reference, /assessment-target.csv/);
    assert.match(reference, /weights once/);
    assert.match(liveMapStage(page, 'recovery-in_vivo').textContent, /In vivo recovery model: linear/);
    assert.match(liveMapStage(page, 'assessed-ivivc').textContent, /Assessed IVIVC — in vivo model: stretched_exponential/);
    assert.match(liveMapStage(page, 'target-output').textContent, /assessment-target.csv/);
    assert.doesNotMatch(liveMapStage(page, 'target-output').textContent, /reference-target.csv/);
    assert.ok(liveMapStage(page, 'relationship-output'));
    assert.match(liveMapStage(page, 'retained-in_vivo').textContent, /new replicates will not change historical precision/);
    assert.match(liveMapStage(page, 'truth').textContent, /In vitro:.*errors and coverage .* unavailable/);
    const keys = controls.map.body.querySelectorAll('[data-calculation-map-node]').map(node => node.dataset.calculationMapNode);
    assert.equal(keys.length, new Set(keys).size);
    assert.equal(page.requests.length, 0);
});

test('fixed and empty-addition live maps omit simulation and distinguish missing truth from a fitted retained reference', async () => {
    const page = fixture({combined: true});
    const vivo = page.combined.sides.in_vivo;
    page.task.value = 'combined'; vivo.mode.value = 'fixed'; vivo.source.value = 'none';
    vivo.value.value = 'dormant future variability';
    await page.emit(page.task, 'change');
    assert.equal(liveMapStage(page, 'simulation'), null);
    assert.ok(liveMapStage(page, 'retained-in_vivo'));
    assert.equal(liveMapStage(page, 'truth').dataset.calculationMapState, 'unavailable');
    assert.equal(liveMapStage(page, 'truth').dataset.calculationMapAttention, 'false');
    assert.equal(liveMapStage(page, 'recovery-output-in_vivo').dataset.calculationMapAttention, 'false');
    assert.match(liveMapStage(page, 'recovery-output-in_vivo').textContent, /Curve errors will be unavailable/);
    assert.doesNotMatch(page.combined.map.body.textContent, /dormant future variability/);
    vivo.mode.value = 'additions'; vivo.source.value = 'existing';
    page.combined.candidates[0].sides.in_vivo.times.value = '';
    await page.emit(vivo.mode, 'change');
    assert.equal(liveMapStage(page, 'simulation'), null);
    assert.ok(liveMapStage(page, 'reference-in_vivo'));
    assert.equal(liveMapStage(page, 'truth').dataset.calculationMapState, 'planned');
    assert.match(liveMapStage(page, 'observations').textContent, /Retained observations only/);
    vivo.mode.value = 'prospective'; await page.emit(vivo.mode, 'change');
    assert.ok(liveMapStage(page, 'simulation')); // The incomplete new study still proposes simulation.
    assert.match(liveMapStage(page, 'input-notes').textContent, /sampling times or select generation/);
});

test('fixed empirical live references keep historical variability out of a simulation path', async () => {
    const page = fixture({combined: true});
    const controls = page.combined, vivo = controls.sides.in_vivo;
    page.task.value = 'combined'; vivo.mode.value = 'fixed'; vivo.source.value = 'scaling';
    vivo.update.value = 'reweight_prior'; vivo.history.value = 'future_model';
    vivo.observation.value = 'constant_cv'; vivo.value.value = '.1';
    controls.reference.scalingFile.files = [{name: 'vitro.csv'}];
    controls.reference.ratioFile.files = [{name: 'ratios.csv'}];
    await page.emit(page.task, 'change');
    assert.equal(liveMapStage(page, 'simulation'), null);
    const reference = liveMapStage(page, 'reference-in_vivo').textContent;
    assert.match(reference, /In vitro time-scaling source model/);
    assert.match(reference, /ratios.csv/); assert.match(reference, /weights once/);
    assert.match(liveMapStage(page, 'retained-in_vivo').textContent, /historical-precision fallback: CV/);
    assert.doesNotMatch(liveMapStage(page, 'allocations').textContent, /future individual variability|n =/);
});

test('generation-only models and deterministic reference paths do not acquire recovery assessments', async () => {
    const page = fixture({combined: true, sweeps: true});
    const controls = page.combined;
    page.task.value = 'combined'; controls.recovery.in_vivo.checked = false; controls.ivivc.checked = true;
    controls.approach.value = 'approach1'; controls.model.value = 'linear';
    controls.relationship.checked = false; controls.target.checked = true;
    controls.sides.in_vivo.source.value = 'ivivc'; controls.sides.in_vivo.recoveryModel.value = 'linear';
    controls.reference.approach.value = 'approach3';
    await page.emit(page.task, 'change');
    assert.match(liveMapStage(page, 'allocations').textContent, /In vivo schedule-generation model: linear/);
    assert.match(liveMapStage(page, 'assessed-ivivc').textContent, /Assessed IVIVC — time-mapping model: linear/);
    assert.equal(liveMapStage(page, 'recovery-in_vivo'), null);
    assert.equal(liveMapStage(page, 'relationship-output'), null);
    assert.ok(liveMapStage(page, 'target-output'));
    assert.doesNotMatch(liveMapStage(page, 'results').textContent, /T50|T90/);
    const reference = liveMapStage(page, 'reference-in_vivo').textContent;
    assert.match(reference, /deterministic IVIVC prediction/);
    assert.match(reference, /In vivo fitted generating-reference model/);
    assert.doesNotMatch(reference, /Generating-reference IVIVC — .* model/);
});

test('live map follows independent counts, timing, profile inputs and endpoints using current controls', async () => {
    const page = fixture({combined: true, sweeps: true});
    const controls = page.combined, vivo = controls.sides.in_vivo;
    page.task.value = 'combined'; controls.recovery.in_vitro.checked = true;
    controls.sweep.mode.value = 'independent';
    await page.emit(page.task, 'change');
    controls.sweep.sides.in_vitro.times.value = '2,4'; controls.sweep.sides.in_vitro.replicates.value = '1';
    controls.sweep.sides.in_vivo.times.value = '3'; controls.sweep.sides.in_vivo.replicates.value = '2,3';
    vivo.observation.value = 'time_profile_sd'; vivo.profile.files = [{name: 'profile.csv'}];
    vivo.sampling.fixed.value = '4'; vivo.sampling.excluded.value = '6';
    controls.endpoints.t50.checked = controls.endpoints.t90.checked = false; controls.endpoints.custom.value = '75';
    await page.emit(vivo.profile, 'change');
    assert.match(liveMapStage(page, 'allocations').textContent, /Independent counts/);
    assert.match(liveMapStage(page, 'allocations').textContent, /required proposed times: 4/);
    assert.match(liveMapStage(page, 'allocations').textContent, /unavailable proposed times: 6/);
    assert.match(liveMapStage(page, 'simulation').textContent, /profile.csv/);
    for (const side of ['in_vitro', 'in_vivo']) {
        assert.match(liveMapStage(page, 'recovery-output-' + side).textContent, /custom Tx: 75/);
        assert.doesNotMatch(liveMapStage(page, 'recovery-output-' + side).textContent, /T50|T90/);
    }
    assert.match(liveMapStage(page, 'results').textContent, /4 candidate designs requested/);
    controls.sweep.sides.in_vitro.replicates.value = '';
    await page.emit(controls.sweep.sides.in_vitro.replicates, 'input');
    assert.match(liveMapStage(page, 'results').textContent, /Candidate count is unresolved/);
    assert.match(liveMapStage(page, 'input-notes').textContent, /whole counts/);
    assert.equal(page.requests.length, 0);
});

test('live map preserves disclosures, current focus, files and escaped text across updates and task switches', async () => {
    const page = fixture({combined: true});
    const vivo = page.combined.sides.in_vivo, map = page.combined.map;
    const file = {name: '<source>&.csv', size: 1, lastModified: 1}; vivo.sourceFile.files = [file];
    const option = page.document.createElement('option'); option.value = 'exponential'; option.textContent = '<model-label>';
    vivo.model.append(option);
    page.task.value = 'combined'; await page.emit(page.task, 'change');
    map.panel.open = true;
    liveMapStage(page, 'reference-in_vivo').open = true;
    liveMapStage(page, 'reference-in_vivo').querySelector('summary').focus();
    vivo.value.value = '.2'; page.root.dispatchEvent({type: 'design-inputs-updated'});
    assert.equal(liveMapStage(page, 'reference-in_vivo').open, true);
    assert.equal(page.document.activeElement, liveMapStage(page, 'reference-in_vivo').querySelector('summary'));
    assert.ok(map.body.textContent.includes(file.name)); assert.ok(map.body.textContent.includes('<model-label>'));
    assert.equal(map.body.querySelector('source'), null); assert.equal(map.body.querySelector('model-label'), null);
    const current = map.body.children[0]; page.root.dispatchEvent({type: 'design-inputs-updated'});
    assert.equal(map.body.children[0], current); // Unchanged descriptions do not redraw.
    vivo.value.focus(); vivo.value.value = '.3'; await page.emit(vivo.value, 'input');
    assert.equal(page.document.activeElement, vivo.value); assert.equal(vivo.sourceFile.files[0], file);
    const candidate = page.combined.candidates[0];
    candidate.name.value = '<design>'; candidate.sides.in_vivo.times.value = '0,5,11';
    await page.emit(candidate.sides.in_vivo.times, 'input');
    assert.match(liveMapStage(page, 'allocations').textContent, /<design>: entered times = 0,5,11/);
    assert.equal(map.body.querySelector('design'), null);
    assert.equal(map.panel.open, true); assert.equal(liveMapStage(page, 'reference-in_vivo').open, true);
    page.task.value = 'study'; await page.emit(page.task, 'change');
    page.task.value = 'combined'; await page.emit(page.task, 'change');
    assert.equal(map.panel.open, true); assert.equal(liveMapStage(page, 'reference-in_vivo').open, true);
    const fit = liveMapStage(page, 'recovery-in_vivo'); fit.open = true; fit.querySelector('summary').focus();
    page.combined.recovery.in_vivo.checked = false; page.root.dispatchEvent({type: 'design-inputs-updated'});
    assert.equal(page.document.activeElement, map.heading);
    page.combined.recovery.in_vivo.checked = true; page.root.dispatchEvent({type: 'design-inputs-updated'});
    assert.equal(liveMapStage(page, 'recovery-in_vivo').open, true);
    assert.equal(page.requests.length, 0);
});

test('live map uses current files and mapping notes without interpreting stale previews', async () => {
    const page = fixture({combined: true});
    const input = page.combined.sides.in_vivo.sourceFile, parent = input.parentElement;
    const dataset = page.document.createElement('fieldset'); dataset.setAttribute('data-design-dataset', input.id);
    parent.children.splice(parent.children.indexOf(input), 1); parent.append(dataset); dataset.append(input);
    const preview = page.document.createElement('div'); preview.textContent = 'Stale preview: 999 rows'; dataset.append(preview);
    input.files = [{name: 'current.csv'}]; page.task.value = 'combined'; await page.emit(page.task, 'change');
    assert.match(liveMapStage(page, 'reference-in_vivo').textContent, /current.csv/);
    assert.match(liveMapStage(page, 'reference-in_vivo').textContent, /load columns and check the mapping/i);
    const columns = page.document.createElement('div'); columns.setAttribute('data-column-fields', ''); dataset.append(columns);
    page.root.dispatchEvent({type: 'design-inputs-updated'});
    assert.doesNotMatch(liveMapStage(page, 'reference-in_vivo').textContent, /load columns and check the mapping/i);
    input.files = []; await page.emit(input, 'change');
    assert.match(liveMapStage(page, 'reference-in_vivo').textContent, /Missing file/);
    assert.doesNotMatch(page.combined.map.body.textContent, /current.csv|Stale preview|999/);
    assert.equal(page.requests.length, 0);
});

test('live map updates through guided starting points and assessment changes', async () => {
    const page = fixture({combined: true, sweeps: true});
    page.task.value = 'combined'; await page.emit(page.task, 'change');
    await chooseStartingPoint(page, 'retained-only');
    assert.equal(liveMapStage(page, 'simulation'), null);
    assert.ok(liveMapStage(page, 'retained-in_vivo'));
    await chooseStartingPoint(page, 'calibration');
    assert.ok(liveMapStage(page, 'simulation')); assert.ok(liveMapStage(page, 'assessed-ivivc'));
    assert.equal(liveMapStage(page, 'recovery-in_vivo'), null);
    page.combined.ivivc.checked = false; await page.emit(page.combined.ivivc, 'change');
    assert.ok(liveMapStage(page, 'setup'));
    assert.equal(liveMapStage(page, 'simulation'), null);
    assert.equal(liveMapStage(page, 'assessed-ivivc'), null);
    assert.equal(page.requests.length, 0);
});

test('live map edits during calculation keep submitted settings and completed maps frozen', async () => {
    const page = fixture({combined: true});
    page.task.value = 'combined'; await page.emit(page.task, 'change');
    const original = page.simulations.value;
    const pending = page.emit(page.form, 'submit', {submitter: page.calculate});
    const submitted = new Map(page.requests[0].options.body.entries());
    page.simulations.value = '7'; await page.emit(page.simulations, 'input');
    assert.match(liveMapStage(page, 'results').textContent, /7 simulated studies/);
    assert.equal(submitted.get('n_simulations'), original);
    const completed = '<details data-combined-calculation-map>Original completed map</details>';
    page.requests[0].resolve({ok: true, json: async () => ({ok: true, html: completed})}); await pending;
    assert.equal(page.content.innerHTML, completed); assert.equal(page.comparisonStatus.dataset.state, 'stale');
    page.inputs.hidden = true;
    page.combined.sides.in_vivo.recoveryModel.value = 'linear';
    await page.emit(page.combined.sides.in_vivo.recoveryModel, 'change');
    assert.match(liveMapStage(page, 'recovery-in_vivo').textContent, /linear/);
    assert.equal(page.content.innerHTML, completed); assert.equal(page.requests.length, 1);
});

test('missing or failing optional live maps cannot block editing or calculation', async () => {
    for (const calculationMap of [null, {update() { throw new Error('Optional map unavailable'); }}]) {
        const page = fixture({combined: true, calculationMap});
        page.task.value = 'combined'; await page.emit(page.task, 'change');
        assert.equal(page.combined.map.panel.hidden, true);
        assert.equal(page.combined.overview.panel.hidden, false);
        await page.successfulCalculation();
        assert.equal(page.requests.length, 1); assert.equal(page.comparisonStatus.dataset.state, 'current');
    }
});

const mapLink = (page, target, stage) => setupLink(page, target,
    stage ? liveMapStage(page, stage) : page.combined.map.body);
const mapDirectIssues = (page, key) => {
    const stage = liveMapStage(page, key);
    return stage.querySelectorAll('[data-setup-issue]').filter(item => item.closest('[data-calculation-map-node]') === stage);
};
const mapAttention = (page, key) => liveMapStage(page, key).dataset.calculationMapAttention === 'true';

test('map attention marks the owning step and inline issue while dependent stages remain unmarked', async () => {
    const page = fixture({combined: true});
    page.task.value = 'combined'; await page.emit(page.task, 'change');
    const map = page.combined.map;
    assert.equal(map.panel.open, false); assert.equal(liveMapStage(page, 'reference-in_vivo').open, false);
    assert.equal(mapAttention(page, 'reference-in_vivo'), true);
    assert.match(liveMapStage(page, 'reference-in_vivo').querySelector('summary').textContent, /Needs input or review/);
    assert.match(mapDirectIssues(page, 'reference-in_vivo')[0].textContent, /Missing file/);
    assert.equal(map.count.textContent, page.combined.overview.count.textContent);
    for (const key of ['allocations', 'simulation', 'observations', 'truth', 'recovery-in_vivo', 'recovery-output-in_vivo', 'results']) {
        assert.equal(mapAttention(page, key), false, key);
    }
    const before = Array.from(page.submitted().entries());
    const fileLink = mapLink(page, page.combined.sides.in_vivo.sourceFile.id, 'reference-in_vivo');
    assert.equal(fileLink.tagName, 'A'); await page.emit(fileLink, 'click');
    assert.equal(page.document.activeElement, page.combined.sides.in_vivo.sourceFile);
    assert.deepEqual(Array.from(page.submitted().entries()), before);
    page.combined.sides.in_vivo.sourceFile.files = [{name: 'source.csv'}];
    await page.emit(page.combined.sides.in_vivo.sourceFile, 'change');
    assert.equal(mapAttention(page, 'reference-in_vivo'), false);
    assert.equal(map.count.hidden, true); assert.equal(liveMapStage(page, 'input-notes'), null);
    assert.equal(page.requests.length, 0);
});

test('nested reference issues mark their collapsed parent with a deduplicated contained count', async () => {
    const page = fixture({combined: true});
    const vivo = page.combined.sides.in_vivo;
    page.task.value = 'combined'; vivo.mode.value = 'fixed'; vivo.source.value = 'file';
    vivo.existing.files = [{name: 'retained.csv'}]; await page.emit(page.task, 'change');
    assert.equal(liveMapStage(page, 'simulation'), null);
    assert.equal(mapAttention(page, 'truth'), true); assert.equal(mapAttention(page, 'reference-in_vivo'), true);
    assert.equal(liveMapStage(page, 'truth').open, false);
    assert.match(liveMapStage(page, 'truth').querySelector('summary').textContent, /Contains 1 item to review/);
    assert.equal(mapDirectIssues(page, 'truth').length, 0);
    assert.equal(liveMapStage(page, 'truth').dataset.calculationMapIssueCount, '1');
    liveMapStage(page, 'truth').open = liveMapStage(page, 'reference-in_vivo').open = true;
    vivo.sourceFile.files = [{name: 'reference.csv'}]; await page.emit(vivo.sourceFile, 'change');
    assert.equal(mapAttention(page, 'truth'), false); assert.equal(mapAttention(page, 'reference-in_vivo'), false);
    assert.equal(liveMapStage(page, 'truth').open, true); assert.equal(liveMapStage(page, 'reference-in_vivo').open, true);
    assert.equal(page.combined.map.count.hidden, true);
});

test('a missing model shared by generation and recovery counts once overall and keeps both editing roles', async () => {
    const page = fixture({combined: true});
    const controls = page.combined, vivo = controls.sides.in_vivo;
    page.task.value = 'combined'; vivo.sourceFile.files = [{name: 'source.csv'}];
    controls.candidates[0].sides.in_vivo.kind.value = 'generated'; await page.emit(page.task, 'change');
    vivo.recoveryModel.value = ''; await page.emit(vivo.recoveryModel, 'input');
    assert.equal(mapAttention(page, 'allocations'), true); assert.equal(mapAttention(page, 'recovery-in_vivo'), true);
    const generation = mapDirectIssues(page, 'allocations'), recovery = mapDirectIssues(page, 'recovery-in_vivo');
    assert.equal(generation.length, 1); assert.equal(recovery.length, 1);
    assert.equal(generation[0].dataset.setupIssue, recovery[0].dataset.setupIssue);
    assert.equal(controls.map.count.textContent, '1 to review');
    assert.ok(mapLink(page, vivo.recoveryModel.id, 'allocations'));
    assert.ok(mapLink(page, vivo.recoveryModel.id, 'recovery-in_vivo'));
    vivo.recoveryModel.value = 'linear'; await page.emit(vivo.recoveryModel, 'input');
    assert.equal(mapAttention(page, 'allocations'), false); assert.equal(mapAttention(page, 'recovery-in_vivo'), false);
    assert.equal(controls.map.count.hidden, true);
});

test('profile issues stay with future simulation or fixed historical precision as the workflow changes', async () => {
    const page = fixture({combined: true});
    const vivo = page.combined.sides.in_vivo;
    page.task.value = 'combined'; vivo.sourceFile.files = [{name: 'source.csv'}];
    vivo.observation.value = 'time_profile_sd'; await page.emit(page.task, 'change');
    assert.equal(mapAttention(page, 'simulation'), true); assert.equal(mapAttention(page, 'allocations'), false);
    assert.ok(mapLink(page, vivo.profile.id, 'simulation'));
    vivo.mode.value = 'fixed'; vivo.update.value = 'reweight_prior'; vivo.history.value = 'future_model';
    vivo.existing.files = [{name: 'retained.csv'}]; await page.emit(vivo.mode, 'change');
    assert.equal(liveMapStage(page, 'simulation'), null);
    assert.equal(mapAttention(page, 'retained-in_vivo'), true);
    assert.equal(mapAttention(page, 'reference-in_vivo'), false);
    assert.equal(mapAttention(page, 'recovery-output-in_vivo'), false);
    assert.ok(mapLink(page, vivo.profile.id, 'retained-in_vivo'));
    assert.equal(page.requests.length, 0);
});

test('candidate and workload issues mark their local map stages and link to their actual controls', async () => {
    const page = fixture({combined: true, sweeps: true});
    page.task.value = 'combined'; await page.emit(page.task, 'change');
    const sweep = page.combined.sweep;
    sweep.replicates.value = ''; await page.emit(sweep.replicates, 'input');
    assert.equal(mapAttention(page, 'allocations'), true); assert.equal(mapAttention(page, 'results'), false);
    const link = mapLink(page, sweep.replicates.id, 'allocations'); assert.ok(link);
    await page.emit(link, 'click'); assert.equal(page.document.activeElement, sweep.replicates);
    sweep.replicates.value = '1'; page.simulations.value = '1e2'; await page.emit(page.simulations, 'input');
    assert.equal(mapAttention(page, 'allocations'), false); assert.equal(mapAttention(page, 'results'), true);
    assert.match(mapDirectIssues(page, 'results')[0].textContent, /Check value/);
    await page.emit(mapLink(page, 'n_simulations', 'results'), 'click');
    assert.equal(page.document.activeElement, page.simulations); assert.equal(page.details.open, true);
    assert.equal(page.requests.length, 0);
});

test('reference-building and independent targets have separate map attention and model destinations', async () => {
    const page = fixture({combined: true});
    const controls = page.combined, vivo = controls.sides.in_vivo, vitro = controls.sides.in_vitro;
    page.task.value = 'combined'; controls.ivivc.checked = true; controls.target.checked = true;
    vitro.mode.value = 'fixed'; vitro.source.value = 'none'; vitro.existing.files = [{name: 'retained.csv'}];
    vivo.source.value = 'ivivc'; controls.reference.calibrationFile.files = [{name: 'calibration.csv'}];
    controls.targetFile.files = [{name: 'assessment-target.csv'}]; await page.emit(page.task, 'change');
    assert.equal(mapAttention(page, 'reference-in_vivo'), true); assert.equal(mapAttention(page, 'target-output'), false);
    assert.equal(mapAttention(page, 'assessed-ivivc'), false);
    assert.ok(mapLink(page, controls.reference.targetFile.id, 'reference-in_vivo'));
    assert.ok(mapLink(page, controls.reference.pair.in_vivo.id, 'reference-in_vivo'));
    assert.ok(mapLink(page, controls.pair.in_vivo.id, 'assessed-ivivc'));
    controls.reference.targetFile.files = [{name: 'reference-target.csv'}]; controls.targetFile.files = [];
    await page.emit(controls.targetFile, 'change');
    assert.equal(mapAttention(page, 'reference-in_vivo'), false); assert.equal(mapAttention(page, 'target-output'), true);
    assert.equal(mapAttention(page, 'assessed-ivivc'), false);
    assert.ok(mapLink(page, controls.targetFile.id, 'target-output'));
    assert.equal(controls.map.count.textContent, '1 to review');
});

test('map links preserve input values and focus when a pending calculation returns', async () => {
    const page = fixture({combined: true});
    page.task.value = 'combined'; await page.emit(page.task, 'change');
    const vivo = page.combined.sides.in_vivo, map = page.combined.map;
    map.panel.open = liveMapStage(page, 'recovery-output-in_vivo').open = true;
    vivo.sampling.timeOptions.open = false;
    const before = Array.from(page.submitted().entries());
    const pending = page.emit(page.form, 'submit', {submitter: page.calculate});
    const link = mapLink(page, vivo.sampling.baseline.id, 'recovery-output-in_vivo');
    assert.ok(link); assert.ok(link.getAttribute('aria-label'));
    const clicked = await page.emit(link, 'click'); assert.equal(clicked.defaultPrevented, true);
    assert.equal(vivo.sampling.timeOptions.open, true); assert.equal(page.document.activeElement, vivo.sampling.baseline);
    const completed = '<details data-combined-calculation-map>Original completed calculation</details>';
    page.requests[0].resolve({ok: true, json: async () => ({ok: true, html: completed})}); await pending;
    assert.equal(page.inputs.hidden, false); assert.equal(page.comparisonStatus.dataset.state, 'current');
    assert.equal(page.document.activeElement, vivo.sampling.baseline);
    assert.deepEqual(Array.from(page.submitted().entries()), before);
    assert.equal(page.content.innerHTML, completed); assert.equal(page.requests.length, 1);
    assert.equal(map.panel.open, true); assert.equal(liveMapStage(page, 'recovery-output-in_vivo').open, true);
});

test('map mapping links resolve current controls and fall back safely after replacement', async () => {
    const page = fixture({combined: true});
    const input = page.combined.sides.in_vivo.sourceFile, parent = input.parentElement;
    const dataset = page.document.createElement('fieldset'); dataset.setAttribute('data-design-dataset', input.id);
    parent.children.splice(parent.children.indexOf(input), 1); parent.append(dataset); dataset.append(input);
    const panel = page.document.createElement('details'); dataset.append(panel);
    const columns = page.document.createElement('div'); columns.setAttribute('data-column-fields', ''); panel.append(columns);
    const time = page.document.createElement('select'); time.setAttribute('id', input.id + '__course__time_column'); columns.append(time);
    input.files = [{name: '<source>&.csv'}]; page.task.value = 'combined'; await page.emit(page.task, 'change');
    const link = mapLink(page, time.id, 'reference-in_vivo'); assert.ok(link);
    assert.match(mapDirectIssues(page, 'reference-in_vivo')[0].textContent, /Check mapping/);
    await page.emit(link, 'click'); assert.equal(page.document.activeElement, time); assert.equal(panel.open, true);
    columns.children.splice(columns.children.indexOf(time), 1); time.parentElement = null;
    await page.emit(link, 'click'); assert.equal(page.document.activeElement, input);
    assert.equal(input.files[0].name, '<source>&.csv');
    assert.equal(page.combined.map.body.querySelector('source'), null); assert.equal(page.requests.length, 0);
});

test('map refreshes preserve editing-link focus and expansion without opening newly flagged stages', async () => {
    const page = fixture({combined: true});
    page.task.value = 'combined'; await page.emit(page.task, 'change');
    const vivo = page.combined.sides.in_vivo, map = page.combined.map;
    map.panel.open = liveMapStage(page, 'reference-in_vivo').open = true;
    mapLink(page, vivo.model.id, 'reference-in_vivo').focus();
    vivo.value.value = '.2'; page.root.dispatchEvent({type: 'design-inputs-updated'});
    assert.equal(page.document.activeElement, mapLink(page, vivo.model.id, 'reference-in_vivo'));
    assert.equal(liveMapStage(page, 'reference-in_vivo').open, true);
    const graph = map.body.children[0]; page.root.dispatchEvent({type: 'design-inputs-updated'});
    assert.equal(map.body.children[0], graph);
    vivo.value.value = ''; page.root.dispatchEvent({type: 'design-inputs-updated'});
    assert.equal(mapAttention(page, 'simulation'), true); assert.equal(liveMapStage(page, 'simulation').open, false);
    liveMapStage(page, 'simulation').open = true;
    const fix = liveMapStage(page, 'simulation').querySelectorAll('[data-combined-setup-link]').find(link =>
        link.dataset.setupKey.includes(':issue:'));
    fix.focus(); vivo.value.value = '.1'; page.root.dispatchEvent({type: 'design-inputs-updated'});
    assert.equal(page.document.activeElement, liveMapStage(page, 'simulation').querySelector('summary'));
    assert.equal(liveMapStage(page, 'simulation').open, true); assert.equal(map.panel.open, true);
    assert.equal(mapAttention(page, 'simulation'), false); assert.equal(page.requests.length, 0);
});

test('map issue ownership survives serialization and describing the map leaves its input records unchanged', async () => {
    const page = fixture({combined: true, sweeps: true});
    page.task.value = 'combined'; page.combined.sides.in_vivo.observation.value = 'time_profile_sd';
    await page.emit(page.task, 'change');
    const description = require('../static/js/design-combined-overview.js').describe(page.root, null, page.document);
    const before = JSON.stringify(description), values = Array.from(page.submitted().entries());
    const describe = require('../static/js/design-combined-map.js').describe;
    const original = describe(description), copied = describe(JSON.parse(before));
    assert.ok(JSON.stringify(original) === JSON.stringify(copied), 'Issue ownership uses stable entry identities.');
    assert.equal(JSON.stringify(description), before);
    assert.deepEqual(Array.from(page.submitted().entries()), values);
    assert.ok(original.simulation.attention.some(issue => issue.target.endsWith('sd-profile-file')));
    assert.equal(original.allocations.attention.length, 0);
    assert.equal(page.requests.length, 0);
});

async function chooseStartingPoint(page, id, apply = true) {
    const controls = page.combined.startingPoints;
    controls.choice.value = id;
    await page.emit(controls.choice, 'input');
    await page.emit(controls.choice, 'change');
    if (apply) await page.emit(controls.apply, 'click');
}

test('starting-point previews are display-only and do not replace a current calculation', async () => {
    const page = fixture({combined: true, sweeps: true});
    page.task.value = 'combined'; await page.emit(page.task, 'change');
    const controls = page.combined.startingPoints;
    assert.equal(controls.panel.hidden, false);
    assert.equal(controls.apply.disabled, true);
    assert.equal(controls.choice.querySelectorAll('option').length, 6);
    await page.successfulCalculation('<section>Original completed calculation</section>');
    await page.emit(page.inputsButton, 'click');
    const before = Array.from(page.submitted().entries());
    await chooseStartingPoint(page, 'balance-effort', false);
    assert.match(controls.description.textContent, /independent time-point and replicate-count grids/);
    assert.match(controls.status.textContent, /no starting point applied/);
    assert.equal(controls.apply.disabled, false);
    assert.deepEqual(Array.from(page.submitted().entries()), before);
    assert.equal(page.comparisonStatus.dataset.state, 'current');
    assert.equal(page.content.innerHTML, '<section>Original completed calculation</section>');
    assert.equal(page.requests.length, 1);
    await chooseStartingPoint(page, '', false);
    assert.equal(controls.apply.disabled, true);
});

test('all five starting points populate their stated workflow through the ordinary Combined controls', async () => {
    for (const [id, vivoMode, vitroMode, recovery, ivivc, sweep] of [
        ['new-in-vivo', 'prospective', null, [false, true], false, 'matched'],
        ['extend-in-vivo', 'additions', null, [false, true], false, 'matched'],
        ['calibration', 'prospective', 'fixed', [false, false], true, 'matched'],
        ['balance-effort', 'prospective', 'prospective', [true, true], false, 'independent'],
        ['retained-only', 'fixed', 'fixed', [false, true], false, null],
    ]) {
        const page = fixture({combined: true, sweeps: true});
        page.task.value = 'combined'; await page.emit(page.task, 'change');
        await chooseStartingPoint(page, id);
        const combined = page.combined, data = page.submitted();
        assert.equal(combined.sides.in_vivo.mode.value, vivoMode, id);
        if (vitroMode) assert.equal(combined.sides.in_vitro.mode.value, vitroMode, id);
        assert.deepEqual(['in_vitro', 'in_vivo'].map(side => combined.recovery[side].checked), recovery, id);
        assert.equal(combined.ivivc.checked, ivivc, id);
        assert.equal(combined.sweep.enabled.checked, Boolean(sweep), id);
        if (sweep) assert.equal(data.get('combined_sweep_mode'), sweep, id);
        assert.doesNotMatch(combined.startingPoints.status.textContent, /Customized|no starting point applied/, id);
        if (id === 'calibration') {
            assert.equal(data.get('combined_relationship'), 'on');
            assert.equal(data.has('combined_assess_target'), false);
            assert.equal(combined.sides.in_vitro.existing.disabled, false);
        }
        if (id === 'retained-only') {
            assert.equal(data.has('combined_sweep_enabled'), false);
            assert.equal(data.has('combined_candidate_0_name'), true);
            assert.equal(data.has('combined_candidate_0_in_vivo_times'), false);
            assert.match(combined.overview.sections.purpose.textContent, /No new measurements are proposed/);
        }
        assert.equal(page.requests.length, 0);
    }
});

test('starting-point labels follow controlled choices while scientific edits stay authoritative', async () => {
    const page = fixture({planning: true, combined: true, sweeps: true});
    page.task.value = 'combined'; await page.emit(page.task, 'change');
    await chooseStartingPoint(page, 'new-in-vivo');
    const vivo = page.combined.sides.in_vivo, status = page.combined.startingPoints.status;
    vivo.value.value = '.08'; await page.emit(vivo.value, 'input');
    vivo.model.value = 'linear'; await page.emit(vivo.model, 'change');
    assert.equal(status.textContent, 'Current setup: Plan an in vivo study.');
    vivo.mode.value = 'additions'; await page.emit(vivo.mode, 'change');
    assert.match(status.textContent, /Customized from Plan an in vivo study/);
    await chooseStartingPoint(page, 'balance-effort', false);
    assert.match(status.textContent, /Customized from Plan an in vivo study/);
    assert.equal(vivo.mode.value, 'additions');
    vivo.mode.value = 'prospective'; await page.emit(vivo.mode, 'change');
    assert.equal(status.textContent, 'Current setup: Plan an in vivo study.');
    assert.equal(page.combined.startingPoints.choice.value, 'balance-effort');
    page.task.value = 'study'; await page.emit(page.task, 'change');
    assert.equal(page.combined.startingPoints.panel.hidden, true);
    page.task.value = 'combined'; await page.emit(page.task, 'change');
    assert.equal(status.textContent, 'Current setup: Plan an in vivo study.');
    assert.equal(vivo.model.value, 'linear');
});

test('applying a starting point preserves files, compatible references, model choices, noise, and named designs', async () => {
    const page = fixture({combined: true, sweeps: true});
    page.task.value = 'combined'; await page.emit(page.task, 'change');
    const controls = page.combined, vivo = controls.sides.in_vivo;
    vivo.source.value = 'ivivc'; vivo.model.value = 'linear'; vivo.observation.value = 'constant_cv';
    vivo.value.value = '.12'; vivo.minimum.value = '.007'; vivo.extrapolation.checked = true;
    controls.reference.pair.in_vitro.value = 'exponential_normalized';
    controls.pair.in_vivo.value = 'stretched_exponential';
    page.simulations.value = '19'; controls.referenceDraws.value = '47'; controls.normalization.value = 'initial_value';
    const calibration = {name: 'source-pair.csv', size: 9, lastModified: 1};
    const target = {name: 'reference-target.csv', size: 6, lastModified: 2};
    const retained = {name: 'retained.csv', size: 4, lastModified: 3};
    controls.reference.calibrationFile.files = [calibration]; controls.reference.targetFile.files = [target]; vivo.existing.files = [retained];
    await page.emit(vivo.source, 'change'); await page.emit(controls.add, 'click');
    const named = controls.candidates[0];
    named.name.value = 'My entered design'; named.sides.in_vivo.times.value = '0,3,9'; named.sides.in_vivo.replicates.value = '2,4';
    await page.emit(named.name, 'input');
    named.name.focus(); controls.overview.panel.open = false;
    await chooseStartingPoint(page, 'extend-in-vivo');
    assert.equal(vivo.source.value, 'ivivc'); assert.equal(vivo.model.value, 'linear');
    assert.equal(vivo.observation.value, 'constant_cv'); assert.equal(vivo.value.value, '.12'); assert.equal(vivo.minimum.value, '.007');
    assert.equal(vivo.extrapolation.checked, true);
    assert.equal(controls.reference.calibrationFile.files[0], calibration);
    assert.equal(controls.reference.targetFile.files[0], target); assert.equal(vivo.existing.files[0], retained);
    assert.equal(controls.reference.pair.in_vitro.value, 'exponential_normalized');
    assert.equal(controls.pair.in_vivo.value, 'stretched_exponential');
    assert.equal(page.simulations.value, '19'); assert.equal(controls.referenceDraws.value, '47');
    assert.equal(controls.normalization.value, 'initial_value');
    assert.equal(named.row.dataset.combinedActive, 'true'); assert.equal(named.name.value, 'My entered design');
    assert.equal(named.sides.in_vivo.times.value, '0,3,9'); assert.equal(named.sides.in_vivo.replicates.value, '2,4');
    assert.equal(controls.overview.panel.open, false); assert.equal(page.document.activeElement, named.name);
    assert.equal(page.requests.length, 0);
});

test('starting-point switches retain independent and matched count entries through existing caches', async () => {
    const page = fixture({combined: true, sweeps: true});
    page.task.value = 'combined'; await page.emit(page.task, 'change');
    await chooseStartingPoint(page, 'balance-effort');
    const sweep = page.combined.sweep;
    sweep.sides.in_vitro.times.value = '3,5'; sweep.sides.in_vitro.replicates.value = '2';
    sweep.sides.in_vivo.times.value = '4'; sweep.sides.in_vivo.replicates.value = '1,3';
    await page.emit(sweep.sides.in_vivo.replicates, 'input');
    await chooseStartingPoint(page, 'new-in-vivo');
    sweep.times.value = '3,4'; sweep.replicates.value = '1,2'; await page.emit(sweep.times, 'input');
    await chooseStartingPoint(page, 'balance-effort');
    assert.equal(sweep.sides.in_vitro.times.value, '3,5'); assert.equal(sweep.sides.in_vitro.replicates.value, '2');
    assert.equal(sweep.sides.in_vivo.times.value, '4'); assert.equal(sweep.sides.in_vivo.replicates.value, '1,3');
    assert.equal(sweep.times.value, '3,4'); assert.equal(sweep.replicates.value, '1,2');
    assert.match(page.combined.overview.sections.calculated_results.textContent, /4 candidate designs requested/);
    assert.equal(page.requests.length, 0);
});

test('retained-only starting point reuses stored named data and tracks an available baseline', async () => {
    const page = fixture({combined: true, sweeps: true});
    page.task.value = 'combined'; await page.emit(page.task, 'change');
    const controls = page.combined;
    await page.emit(controls.add, 'click');
    const stored = controls.candidates[0];
    stored.name.value = 'Retained analysis'; stored.sides.in_vivo.times.value = '2,9'; stored.sides.in_vivo.replicates.value = '4';
    await page.emit(stored.remove, 'click');
    assert.equal(stored.row.dataset.combinedActive, 'false');
    await chooseStartingPoint(page, 'retained-only');
    assert.equal(stored.row.dataset.combinedActive, 'true'); assert.equal(stored.name.value, 'Retained analysis');
    assert.equal(stored.sides.in_vivo.times.value, '2,9'); assert.equal(stored.sides.in_vivo.replicates.value, '4');
    assert.equal(page.submitted().has('combined_candidate_0_in_vivo_times'), false);
    assert.match(controls.overview.sections.calculated_results.textContent, /1 candidate designs requested/);
    await page.emit(controls.add, 'click');
    const second = controls.candidates[1]; second.name.value = 'Another retained label';
    await chooseStartingPoint(page, 'retained-only');
    assert.equal(second.row.dataset.combinedActive, 'true'); assert.equal(second.name.value, 'Another retained label');
    await page.emit(second.remove, 'click'); await page.emit(stored.remove, 'click');
    assert.match(controls.startingPoints.status.textContent, /Customized from Assess existing measurements/);
    await page.emit(controls.add, 'click');
    assert.equal(controls.startingPoints.status.textContent, 'Current setup: Assess existing measurements.');
    assert.equal(page.requests.length, 0);
});

test('applying a starting point during calculation preserves its submitted inputs and completed result', async () => {
    const page = fixture({combined: true, sweeps: true});
    page.task.value = 'combined'; await page.emit(page.task, 'change');
    const pending = page.emit(page.form, 'submit', {submitter: page.calculate});
    const submitted = new Map(page.requests[0].options.body.entries());
    await chooseStartingPoint(page, 'extend-in-vivo');
    assert.equal(submitted.get('combined_in_vivo_mode'), 'prospective');
    assert.equal(page.submitted().get('combined_in_vivo_mode'), 'additions');
    const completed = '<section>Original completed overview</section>';
    page.requests[0].resolve({ok: true, json: async () => ({ok: true, html: completed})}); await pending;
    assert.equal(page.content.innerHTML, completed); assert.equal(page.comparisonStatus.dataset.state, 'stale');
    assert.match(page.combined.startingPoints.status.textContent, /Add measurements to an ongoing study/);
    await page.emit(page.form, 'submit', {submitter: page.combined.startingPoints.apply});
    assert.equal(page.requests.length, 1);
});

test('previewing a starting point during calculation does not count as a draft edit', async () => {
    const page = fixture({combined: true, sweeps: true});
    page.task.value = 'combined'; await page.emit(page.task, 'change');
    const pending = page.emit(page.form, 'submit', {submitter: page.calculate});
    await chooseStartingPoint(page, 'balance-effort', false);
    page.requests[0].resolve({ok: true, json: async () => ({ok: true, html: '<section>Current result</section>'})}); await pending;
    assert.equal(page.comparisonStatus.dataset.state, 'current');
    assert.equal(page.results.hidden, false); assert.equal(page.inputs.hidden, true);
    assert.equal(page.combined.recovery.in_vitro.checked, false);
    assert.equal(page.requests.length, 1);
});

test('unsupported or unavailable starting-point controls cannot partially change a working form', async () => {
    const page = fixture({combined: true, sweeps: true});
    page.task.value = 'combined'; await page.emit(page.task, 'change');
    const before = Array.from(page.submitted().entries());
    await chooseStartingPoint(page, 'unknown-starting-point');
    assert.equal(page.combined.startingPoints.apply.disabled, true);
    assert.deepEqual(Array.from(page.submitted().entries()), before);
    page.combined.sweep.mode.setAttribute('id', 'unavailable-sweep-mode');
    await chooseStartingPoint(page, 'balance-effort');
    assert.equal(page.combined.startingPoints.apply.disabled, true);
    assert.match(page.combined.startingPoints.description.textContent, /required controls are unavailable/);
    assert.equal(page.combined.recovery.in_vitro.checked, false);
    const ordinary = fixture({combined: true, startingPoints: null});
    ordinary.task.value = 'combined'; await ordinary.emit(ordinary.task, 'change');
    assert.equal(ordinary.combined.startingPoints.panel.hidden, true);
    await ordinary.successfulCalculation(); assert.equal(ordinary.summary.hidden, true);
});

test('Combined starts active with missing model attention and submits blank choices without substitution', async () => {
    const page = fixture({combined: true, initialTask: 'combined', blankCombinedModels: true});
    const controls = page.combined, vivo = controls.sides.in_vivo;
    assert.equal(page.task.value, 'combined'); assert.equal(page.task.disabled, false);
    assert.equal(page.calibrationGroup.hidden, true);
    assert.equal(controls.overview.panel.hidden, false);
    assert.equal(page.combinedSection.hidden, false); assert.equal(page.studySection.hidden, true);
    assert.match(controls.overview.sections.expected_behavior.textContent, /source model: not selected/);
    assert.match(controls.overview.sections.study_analysis.textContent, /recovery model: not selected/);
    assert.match(controls.overview.count.textContent, /3 to review/);
    vivo.value.value = '.07'; await page.emit(vivo.value, 'input');
    assert.equal(vivo.model.value, ''); assert.equal(vivo.recoveryModel.value, '');
    const submitted = page.submitted();
    assert.equal(submitted.get('task'), 'combined');
    assert.equal(submitted.get('combined_in_vivo_model'), '');
    assert.equal(submitted.get('combined_in_vivo_recovery_model'), '');
    for (const id of ['combined_in_vitro_model', 'combined_model', 'combined_reference_scaling_model',
        'combined_ivivc_in_vitro_model', 'combined_reference_ivivc_in_vivo_model']) assert(!submitted.has(id));
    const pending = page.emit(page.form, 'submit', {submitter: page.calculate});
    page.requests.at(-1).resolve({ok: false, json: async () => ({ok: false, errors: [
        {field_id: vivo.model.id, message: 'Choose a registered generating-curve model.'},
    ]})});
    await pending;
    assert.equal(vivo.model.value, ''); assert.equal(vivo.model.getAttribute('aria-invalid'), 'true');
    assert.equal(page.inputs.hidden, false);
    assert.equal(page.requests.length, 1);
});

test('Combined IVIVC approaches retain blank and explicit models with explicit method choices', async () => {
    const page = fixture({combined: true, initialTask: 'combined', blankCombinedModels: true});
    const controls = page.combined, reference = controls.reference;
    controls.ivivc.checked = true;
    controls.sides.in_vivo.source.value = 'ivivc';
    await page.emit(controls.ivivc, 'change');
    for (const workflow of [controls, reference]) {
        assert.equal(workflow.approach.value, 'approach2');
        assert.equal(workflow.method.value, 'value_ratio');
        assert.equal(workflow.pair.in_vitro.value, ''); assert.equal(workflow.pair.in_vivo.value, '');
        workflow.approach.value = 'approach1'; await page.emit(workflow.approach, 'change');
        assert.equal(workflow.model.value, ''); assert.equal(workflow.model.disabled, false);
        const blank = workflow.model.querySelectorAll('option').find(option => option.value === '');
        assert.equal(blank.hidden, false); assert.equal(blank.disabled, false);
        assert.equal(workflow.method.value, '');
        workflow.method.value = 'time_mapping'; await page.emit(workflow.method, 'change');
        workflow.model.value = 'linear'; await page.emit(workflow.model, 'change');
        workflow.approach.value = 'approach2'; await page.emit(workflow.approach, 'change');
        assert.equal(workflow.model.disabled, true); assert.equal(workflow.method.value, 'value_ratio');
        workflow.pair.in_vitro.value = 'exponential_normalized';
        workflow.pair.in_vivo.value = 'stretched_exponential';
        workflow.method.value = 'tau_ratio'; await page.emit(workflow.method, 'change');
        workflow.approach.value = 'approach1'; await page.emit(workflow.approach, 'change');
        assert.equal(workflow.model.value, 'linear');
        workflow.model.value = ''; await page.emit(workflow.model, 'change');
        workflow.approach.value = 'approach2'; await page.emit(workflow.approach, 'change');
        assert.equal(workflow.method.value, 'tau_ratio');
        assert.equal(workflow.pair.in_vitro.value, 'exponential_normalized');
        assert.equal(workflow.pair.in_vivo.value, 'stretched_exponential');
        workflow.approach.value = 'approach1'; await page.emit(workflow.approach, 'change');
        assert.equal(workflow.model.value, '', 'Returning to an explicitly cleared model must keep it blank.');
    }
    reference.approach.value = 'approach3'; await page.emit(reference.approach, 'change');
    assert.equal(reference.model.disabled, true);
    assert.equal(reference.pair.in_vivo.disabled, true);
    assert.equal(controls.model.disabled, false);
    assert.equal(controls.model.value, ''); assert.equal(page.requests.length, 0);
});

test('Combined starting points and source switches preserve chosen models and leave other models blank', async () => {
    const page = fixture({combined: true, sweeps: true, initialTask: 'combined', blankCombinedModels: true});
    const controls = page.combined, vivo = controls.sides.in_vivo;
    vivo.model.value = 'stretched_exponential';
    controls.pair.in_vivo.value = 'exponential_normalized';
    await page.emit(vivo.model, 'change');
    const modelValues = () => page.form.querySelectorAll('select').filter(node =>
        node.name.startsWith('combined_') && node.name.endsWith('_model')).map(node => [node.name, node.value]);
    const before = modelValues();
    assert.equal(before.length, 11);
    for (const id of ['new-in-vivo', 'extend-in-vivo', 'calibration', 'balance-effort', 'retained-only']) {
        await chooseStartingPoint(page, id);
        assert.deepEqual(modelValues(), before, id);
    }
    for (const source of ['ivivc', 'scaling', 'existing', 'file']) {
        vivo.source.value = source; await page.emit(vivo.source, 'change');
        assert.deepEqual(modelValues(), before, source);
    }
    assert.equal(controls.reference.scalingModel.value, '');
    assert.equal(vivo.recoveryModel.value, ''); assert.equal(page.requests.length, 0);
});

test('Combined allocation limits accept 30/20 and block 31/21 before calculation or generation requests', async () => {
    for (const named of [false, true]) {
        const page = fixture({combined: true, sweeps: true, initialTask: 'combined'});
        const controls = page.combined;
        let prefix = 'combined_sweep_';
        if (named) {
            controls.sweep.enabled.checked = false;
            await page.emit(controls.sweep.enabled, 'change'); await page.emit(controls.add, 'click');
            prefix = 'combined_candidate_0_in_vivo_';
            const kind = page.document.getElementById(prefix + 'kind');
            kind.value = 'generated'; await page.emit(kind, 'change');
        }
        const times = page.document.getElementById(prefix + 'number_of_times');
        const replicates = page.document.getElementById(prefix + 'replicates');
        times.value = '30'; replicates.value = '20'; await page.emit(times, 'input');
        await page.successfulCalculation();
        const submitted = page.requests[0].options.body;
        assert.equal(new Map(submitted.entries()).get(times.name), '30');
        assert.equal(new Map(submitted.entries()).get(replicates.name), '20');
        assert.equal(controls.expansionSummary.dataset.expandedCount, '1');
        for (const [field, invalid, maximum] of [[times, '31', 30], [replicates, '21', 20]]) {
            times.value = '30'; replicates.value = '20'; field.value = invalid;
            await page.emit(field, 'input');
            await page.emit(page.form, 'submit', {submitter: page.calculate});
            assert.equal(page.requests.length, 1);
            assert.equal(field.getAttribute('aria-invalid'), 'true');
            assert.match(page.summary.textContent, new RegExp('1 to ' + maximum));
            await page.emit(controls.generate, 'click'); assert.equal(page.requests.length, 1);
            assert.equal(field.value, invalid, 'Invalid entries stay available for correction.');
        }
        times.value = '1'; replicates.value = '1'; await page.emit(times, 'input');
        await page.successfulCalculation(); assert.equal(page.requests.length, 2);
    }
});

test('Combined manual and fixed allocations ignore inactive generated counts and new-replicate fields', async () => {
    const page = fixture({combined: true, sweeps: true, initialTask: 'combined'});
    const controls = page.combined;
    controls.sweep.enabled.checked = false;
    await page.emit(controls.sweep.enabled, 'change'); await page.emit(controls.add, 'click');
    const prefix = 'combined_candidate_0_in_vivo_';
    const count = page.document.getElementById(prefix + 'number_of_times');
    const replicates = page.document.getElementById(prefix + 'replicates');
    count.value = '999'; replicates.value = '20'; await page.emit(replicates, 'input');
    await page.successfulCalculation();
    assert.equal(page.submitted().get(replicates.name), '20'); assert(!page.submitted().has(count.name));
    const manual = page.document.getElementById(prefix + 'times');
    manual.value = Array.from({length: 31}, (_, index) => index).join(',');
    await page.emit(manual, 'input'); await page.emit(page.form, 'submit', {submitter: page.calculate});
    assert.equal(page.requests.length, 1); assert.equal(manual.getAttribute('aria-invalid'), 'true');
    manual.value = Array.from({length: 30}, (_, index) => index).join(','); await page.emit(manual, 'input');
    await page.successfulCalculation(); assert.equal(page.requests.length, 2);
    assert.equal(page.submitted().get(manual.name), manual.value);
    replicates.value = '99'; controls.sides.in_vivo.mode.value = 'fixed';
    await page.emit(controls.sides.in_vivo.mode, 'change');
    await page.successfulCalculation();
    assert(!page.submitted().has(replicates.name)); assert(!page.submitted().has(count.name));
    assert.equal(replicates.value, '99'); assert.equal(page.requests.length, 3);
});

test('Combined generation ignores an oversized manual-only companion while calculation links its limit error', async () => {
    const page = fixture({combined: true, sweeps: true, initialTask: 'combined'});
    const controls = page.combined;
    controls.sweep.enabled.checked = false; controls.ivivc.checked = true;
    await page.emit(controls.sweep.enabled, 'change'); await page.emit(controls.add, 'click');
    const prefix = 'combined_candidate_0_';
    const kind = page.document.getElementById(prefix + 'in_vivo_kind');
    const manual = page.document.getElementById(prefix + 'in_vitro_times');
    kind.value = 'generated'; manual.value = Array.from({length: 31}, (_, index) => index).join(',');
    await page.emit(kind, 'change');
    const pending = page.emit(controls.generate, 'click');
    assert.equal(page.requests.length, 1);
    page.requests[0].resolve({ok: false, json: async () => ({ok: false,
        errors: [{message: 'Preview unavailable for this test.'}]})});
    await pending;
    await page.emit(page.form, 'submit', {submitter: page.calculate});
    assert.equal(page.requests.length, 1); assert.equal(manual.getAttribute('aria-invalid'), 'true');
    assert.match(page.summary.textContent, /at most 30 proposed times/);
});

test('hidden form-owned task keeps the live Combined setup and map visible and updating', async () => {
    const page = fixture({combined: true, sweeps: true, initialTask: 'combined',
        blankCombinedModels: true, hiddenTask: true});
    const controls = page.combined, vivo = controls.sides.in_vivo;
    assert.equal(page.task.parentElement.hidden, true); assert.equal(page.form.contains(page.task), false);
    assert.equal(page.task.disabled, false); assert.equal(page.submitted().get('task'), 'combined');
    assert.equal(controls.startingPoints.panel.hidden, false);
    assert.equal(controls.overview.panel.hidden, false);
    assert.equal(controls.map.panel.hidden, false); assert.ok(controls.map.body.children.length);
    assert.match(controls.overview.sections.study_analysis.textContent, /recovery model: not selected/);
    assert.match(controls.overview.count.textContent, /3 to review/);
    controls.map.panel.open = true;
    vivo.sourceFile.files = [{name: 'source.csv', size: 32, lastModified: 1}];
    vivo.model.value = 'exponential_normalized'; vivo.recoveryModel.value = 'linear';
    await page.emit(vivo.model, 'change');
    assert.match(controls.overview.sections.study_analysis.textContent, /recovery model: linear/);
    assert.match(controls.map.body.textContent, /linear/);
    assert.equal(controls.map.panel.open, true);
    assert.doesNotMatch(controls.overview.sections.expected_behavior.textContent,
        /Generating-reference IVIVC|In vitro source model/);
    assert.equal(page.requests.length, 0);
    await page.successfulCalculation();
    assert.equal(new Map(page.requests[0].options.body.entries()).get('task'), 'combined');
    vivo.recoveryModel.value = 'exponential_normalized'; await page.emit(vivo.recoveryModel, 'change');
    await page.emit(page.inputsButton, 'click');
    assert.equal(controls.overview.panel.hidden, false); assert.equal(controls.map.panel.hidden, false);
    assert.match(controls.map.body.textContent, /exponential_normalized/);
    assert.equal(page.comparisonStatus.dataset.state, 'stale'); assert.equal(page.requests.length, 1);
});
