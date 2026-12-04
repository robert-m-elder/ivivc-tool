'use strict';

function announceFormStatus(message) {
    if (window.IVIVCAccessibility) {
        window.IVIVCAccessibility.setLiveMessage('form-status', message);
    }
}

function populateSheetSelection(sheets, sheetSelectId, sheetSelectionId, storageKey, announce) {
    var sheetSelect = $(sheetSelectId);
    sheetSelect.empty();
    sheetSelect.append($('<option></option>').attr('value', '').text('Select a sheet...'));
    sheets.forEach(function(sheet) {
        sheetSelect.append($('<option></option>').attr('value', sheet).text(sheet));
    });

    var selection = $(sheetSelectionId);
    selection.prop('hidden', false).attr('aria-busy', 'false');

    var selectedSheet = sessionStorage.getItem(storageKey);
    if (!selectedSheet || sheets.indexOf(selectedSheet) === -1) {
        selectedSheet = sheets.length ? sheets[0] : '';
    }
    sheetSelect.val(selectedSheet);
    if (selectedSheet) {
        sessionStorage.setItem(storageKey, selectedSheet);
    } else {
        sessionStorage.removeItem(storageKey);
    }

    if (announce !== false) {
        var message = sheets.length + ' worksheet' + (sheets.length === 1 ? '' : 's') + ' available.';
        if (selectedSheet) {
            message += ' ' + selectedSheet + ' selected.';
        }
        announceFormStatus(message);
    }
}

function getFileExtension(file) {
    return file && file.name.indexOf('.') !== -1 ? file.name.split('.').pop().toLowerCase() : '';
}

function getFileFingerprint(file) {
    if (!file) {
        return '';
    }
    return [file.name, file.size, file.lastModified || 0].join('|');
}

function getStoredSheetRecord(storageKey) {
    var storedValue = sessionStorage.getItem(storageKey);
    if (!storedValue) {
        return null;
    }

    try {
        var parsed = JSON.parse(storedValue);
        if (Array.isArray(parsed)) {
            return {sheets: parsed, fingerprint: ''};
        }
        if (parsed && Array.isArray(parsed.sheets)) {
            return parsed;
        }
    } catch (error) {
        console.warn('Could not restore worksheet names from session storage:', error);
    }
    return null;
}

function hideSheetSelection(sheetSelectId, sheetSelectionId) {
    $(sheetSelectId).empty().append($('<option></option>').attr('value', '').text('Select a sheet...'));
    $(sheetSelectionId).prop('hidden', true).attr('aria-busy', 'false');
}

function clearSheetSelection(sheetSelectId, sheetSelectionId, sheetStorageKey, selectedSheetStorageKey) {
    hideSheetSelection(sheetSelectId, sheetSelectionId);
    sessionStorage.removeItem(sheetStorageKey);
    sessionStorage.removeItem(selectedSheetStorageKey);
}

function showClientErrors(errors) {
    var summary = $('#form-error-summary');
    summary.empty();

    if (!errors.length) {
        summary.prop('hidden', true);
        return;
    }

    var heading = $('<h2></h2>').text('There is a problem with the analysis settings');
    var list = $('<ul></ul>');
    var describedTargets = {};

    errors.forEach(function(error) {
        var item = $('<li></li>');
        if (error.targetId && document.getElementById(error.targetId)) {
            var target = document.getElementById(error.targetId);
            var details = target.closest('details');
            if (details) {
                details.open = true;
            }
            item.append($('<a></a>').attr('href', '#' + error.targetId).text(error.message));
            describedTargets[error.targetId] = true;
            var descriptions = (target.getAttribute('aria-describedby') || '').split(/\s+/).filter(Boolean);
            if (descriptions.indexOf('form-error-summary') === -1) {
                descriptions.push('form-error-summary');
            }
            $('#' + error.targetId).attr('aria-invalid', 'true').attr('aria-describedby', descriptions.join(' '));
        } else {
            item.text(error.message);
        }
        list.append(item);
    });

    summary.append(heading, list).prop('hidden', false);
    summary[0].focus();
}

function clearClientErrors() {
    $('#form-error-summary').prop('hidden', true).empty();
    $('.field-error').remove();
    $('#upload-form [aria-invalid="true"]').removeAttr('aria-invalid').each(function() {
        $(this).removeAttr('aria-describedby');
    });
}

function handleFileSelection(fileInputId, sheetSelectId, sheetSelectionId, sheetStorageKey, selectedSheetStorageKey, datasetLabel, resetStoredState) {
    var file = $(fileInputId)[0].files[0];
    if (!file) {
        clearSheetSelection(sheetSelectId, sheetSelectionId, sheetStorageKey, selectedSheetStorageKey);
        return;
    }

    var fileExtension = getFileExtension(file);
    if (fileExtension === 'csv') {
        clearSheetSelection(sheetSelectId, sheetSelectionId, sheetStorageKey, selectedSheetStorageKey);
        announceFormStatus(datasetLabel + ' CSV file selected. Worksheet selection is not needed.');
        return;
    }

    if (resetStoredState) {
        clearSheetSelection(sheetSelectId, sheetSelectionId, sheetStorageKey, selectedSheetStorageKey);
    }

    var selection = $(sheetSelectionId);
    selection.prop('hidden', false).attr('aria-busy', 'true');
    announceFormStatus('Loading worksheet names for the ' + datasetLabel.toLowerCase() + '.');

    var formData = new FormData();
    formData.append('file', file);
    $.ajax({
        url: '/get_sheets',
        type: 'POST',
        data: formData,
        processData: false,
        contentType: false,
        success: function(response) {
            sessionStorage.setItem(sheetStorageKey, JSON.stringify({
                sheets: response.sheets,
                fingerprint: getFileFingerprint(file)
            }));
            populateSheetSelection(response.sheets, sheetSelectId, sheetSelectionId, selectedSheetStorageKey, true);
        },
        error: function(xhr, status, error) {
            console.error('Error getting sheets for ' + fileInputId + ':', status, error);
            clearSheetSelection(sheetSelectId, sheetSelectionId, sheetStorageKey, selectedSheetStorageKey);
            showClientErrors([{
                message: 'Worksheet names could not be read from the selected ' + datasetLabel.toLowerCase() + '. Select a valid Excel file and try again.',
                targetId: fileInputId.replace('#', '')
            }]);
        }
    });
}

function clearFileInput(fileInputId, sheetSelectId, sheetSelectionId, sheetStorageKey, selectedSheetStorageKey, datasetLabel) {
    $(fileInputId)[0].value = '';
    clearSheetSelection(sheetSelectId, sheetSelectionId, sheetStorageKey, selectedSheetStorageKey);
    announceFormStatus(datasetLabel + ' selection cleared.');
}

function handleMainFileSelection() {
    handleFileSelection('#file', '#sheet', '#sheet-selection', 'sheetNames', 'selectedSheet', 'Fitting dataset', true);
}

function clearMainFile() {
    clearFileInput('#file', '#sheet', '#sheet-selection', 'sheetNames', 'selectedSheet', 'Fitting dataset');
}

function handlePredictionFileSelection() {
    handleFileSelection('#prediction_file', '#sheet2', '#sheet-selection2', 'predictionSheetNames', 'selectedPredictionSheet', 'Prediction dataset', true);
}

function clearPredictionFile() {
    clearFileInput('#prediction_file', '#sheet2', '#sheet-selection2', 'predictionSheetNames', 'selectedPredictionSheet', 'Prediction dataset');
}


function restoreFileSelection(fileInputId, sheetSelectId, sheetSelectionId, sheetStorageKey, selectedSheetStorageKey, datasetLabel) {
    var input = $(fileInputId)[0];
    var file = input && input.files ? input.files[0] : null;

    if (!file) {
        // Browsers may restore file inputs after DOM ready when navigating back.
        // Hide the selector for now but retain stored worksheet metadata for pageshow.
        hideSheetSelection(sheetSelectId, sheetSelectionId);
        return;
    }

    if (getFileExtension(file) === 'csv') {
        clearSheetSelection(sheetSelectId, sheetSelectionId, sheetStorageKey, selectedSheetStorageKey);
        return;
    }

    var storedRecord = getStoredSheetRecord(sheetStorageKey);
    var fingerprint = getFileFingerprint(file);
    var recordMatchesFile = storedRecord && (!storedRecord.fingerprint || storedRecord.fingerprint === fingerprint);

    if (recordMatchesFile && storedRecord.sheets.length) {
        populateSheetSelection(storedRecord.sheets, sheetSelectId, sheetSelectionId, selectedSheetStorageKey, false);
        return;
    }

    sessionStorage.removeItem(sheetStorageKey);
    sessionStorage.removeItem(selectedSheetStorageKey);

    if ($(sheetSelectionId).attr('aria-busy') !== 'true') {
        handleFileSelection(
            fileInputId,
            sheetSelectId,
            sheetSelectionId,
            sheetStorageKey,
            selectedSheetStorageKey,
            datasetLabel,
            false
        );
    }
}

function restoreFileSelections() {
    restoreFileSelection('#file', '#sheet', '#sheet-selection', 'sheetNames', 'selectedSheet', 'Fitting dataset');
    restoreFileSelection('#prediction_file', '#sheet2', '#sheet-selection2', 'predictionSheetNames', 'selectedPredictionSheet', 'Prediction dataset');
    $('#upload-form').removeAttr('aria-busy');
}

function updateApproachModelState(approachInput) {
    var approach = approachInput.val();
    var isChecked = approachInput.prop('checked');
    $('#' + approach + '-models').attr('aria-disabled', isChecked ? 'false' : 'true');

    $('input[name="models"]').each(function() {
        if ($(this).val().startsWith(approach + ':')) {
            $(this).prop('disabled', !isChecked);
            $(this).closest('label').toggleClass('checkbox-disabled', !isChecked);
            if (!isChecked && approach !== 'approach2') {
                $(this).prop('checked', false);
            }
        }
    });
    if (approach === 'approach2') {
        refreshApproach2Pairs();
    }
}

function summarizeApproach2Pairs(checkedModels, rows, labels, enabled) {
    // Checkbox selections precede additional rows; identity matches the server parser.
    var pairs = [], seen = Object.create(null), errors = [];
    var additional = 0, attention = 0, duplicates = 0;
    function addPair(vitro, vivo) {
        var key = 'approach2:' + vitro + (vitro === vivo ? '' : '|' + vivo);
        if (seen[key]) {
            return false;
        }
        seen[key] = true;
        pairs.push({key: key, in_vitro_model: vitro, in_vivo_model: vivo,
                    in_vitro_label: labels[vitro], in_vivo_label: labels[vivo]});
        return true;
    }
    checkedModels.forEach(function(value) {
        if (!value.startsWith('approach2:')) {
            return;
        }
        var names = value.slice('approach2:'.length).split('|');
        var vitro = names[0], vivo = names.length === 1 ? vitro : names[1];
        if (names.length <= 2 && Object.hasOwn(labels, vitro) && Object.hasOwn(labels, vivo)) {
            addPair(vitro, vivo);
        }
    });
    var rowStates = rows.map(function(row, index) {
        var rowErrors = [];
        ['in_vitro', 'in_vivo'].forEach(function(environment) {
            var value = row[environment + '_model'];
            var role = environment.replace('_', ' ');
            if (!value || !Object.hasOwn(labels, value)) {
                rowErrors.push({targetId: 'approach2-pair-' + (index + 1) + '-' + environment.replace('_', '-'),
                    message: 'Pair ' + (index + 1) + ': ' + (!value
                        ? 'choose an ' + role + ' model or remove the row.'
                        : 'choose an available ' + role + ' model; "' + value + '" is unavailable.')});
            }
        });
        if (rowErrors.length) {
            attention += 1;
            errors.push.apply(errors, rowErrors);
            return {errors: rowErrors, message: rowErrors.map(function(error) { return error.message; }).join(' ')};
        }
        var duplicate = !addPair(row.in_vitro_model, row.in_vivo_model);
        if (duplicate) {
            duplicates += 1;
        } else {
            additional += 1;
        }
        return {errors: [], duplicate: duplicate,
                message: duplicate ? 'This pair is already selected and will be evaluated once.' : ''};
    });
    return {pairs: enabled ? pairs : [], errors: enabled ? errors : [], rowStates: rowStates,
            additional: additional, attention: attention, duplicates: duplicates, enabled: enabled};
}

function approach2PairRows() {
    return Array.from(document.querySelectorAll('#approach2-pair-rows [data-model-pair-row]'));
}

function reindexApproach2PairRows() {
    approach2PairRows().forEach(function(row, index) {
        var number = index + 1;
        row.dataset.pairIndex = number;
        row.querySelector('[data-pair-heading]').textContent = 'Pair ' + number;
        row.querySelector('[data-remove-model-pair]').setAttribute('aria-label', 'Remove model pair ' + number);
        var message = row.querySelector('[data-pair-message]');
        message.id = 'approach2-pair-' + number + '-message';
        row.querySelectorAll('[data-pair-environment]').forEach(function(select) {
            var label = row.querySelector('label[for="' + select.id + '"]');
            select.id = 'approach2-pair-' + number + '-' + select.dataset.pairEnvironment.replace('_', '-');
            label.htmlFor = select.id;
            select.setAttribute('aria-describedby', message.id);
        });
        // These static messages refer to the previous submitted row numbers.
        row.querySelectorAll('.field-error').forEach(function(error) { error.remove(); });
    });
}

function refreshApproach2Pairs() {
    var template = document.getElementById('approach2-pair-template');
    if (!template) {
        return {pairs: [], errors: []};
    }
    var enabled = document.querySelector('input[name="approaches"][value="approach2"]').checked;
    var labels = Object.create(null);
    template.content.querySelector('[data-pair-environment]').querySelectorAll('option[value]').forEach(function(option) {
        if (option.value && !option.hasAttribute('data-invalid-model')) {
            labels[option.value] = option.getAttribute('data-model-label') || option.textContent;
        }
    });
    var rows = approach2PairRows();
    var selections = rows.map(function(row) {
        var result = {};
        row.querySelectorAll('[data-pair-environment]').forEach(function(select) {
            result[select.dataset.pairEnvironment + '_model'] = select.value;
            select.disabled = !enabled;
        });
        row.querySelector('[data-remove-model-pair]').disabled = !enabled;
        return result;
    });
    var checked = Array.from(document.querySelectorAll('input[name="models"]:checked')).map(function(input) { return input.value; });
    var state = summarizeApproach2Pairs(checked, selections, labels, enabled);
    rows.forEach(function(row, index) {
        var rowState = state.rowStates[index], message = row.querySelector('[data-pair-message]');
        message.textContent = rowState.message;
        message.hidden = !enabled || !rowState.message;
        row.querySelectorAll('[data-pair-environment]').forEach(function(select) {
            select.setAttribute('aria-describedby', message.id);
            if (enabled && rowState.errors.some(function(error) { return error.targetId === select.id; })) {
                select.setAttribute('aria-invalid', 'true');
            } else {
                select.removeAttribute('aria-invalid');
            }
        });
    });
    document.getElementById('add-approach2-pair').disabled = !enabled;
    var count = state.additional + ' additional pair' + (state.additional === 1 ? '' : 's');
    if (state.attention) {
        count += ' · ' + state.attention + ' row' + (state.attention === 1 ? ' needs' : 's need') + ' attention';
    }
    if (state.duplicates) {
        count += ' · ' + state.duplicates + ' duplicate row' + (state.duplicates === 1 ? '' : 's');
    }
    document.getElementById('approach2-pair-count').textContent = count + (enabled ? '' : ' · inactive');
    var preview = document.getElementById('approach2-pair-preview');
    preview.replaceChildren();
    state.pairs.forEach(function(pair) {
        var row = document.createElement('tr');
        row.dataset.pairKey = pair.key;
        ['in_vitro_label', 'in_vivo_label'].forEach(function(role) {
            var cell = document.createElement('td');
            cell.textContent = pair[role];
            row.appendChild(cell);
        });
        preview.appendChild(row);
    });
    preview.closest('table').hidden = !state.pairs.length;
    var status = !enabled ? 'Approach 2 is not included. Selections are retained for re-enabling it.'
        : state.pairs.length ? state.pairs.length + ' selected pair' + (state.pairs.length === 1 ? '' : 's') + '.'
        : 'No model pairs selected.';
    if (enabled && state.attention) {
        status += ' Complete or remove the rows that need attention before analysis.';
    }
    document.getElementById('approach2-pair-preview-status').textContent = status;
    return state;
}

function clearApproach2SelectionErrors() {
    // Row numbers can change after editing. Keep unrelated errors, but discard
    // stale selection links; the next submission validates the current rows.
    var summary = document.getElementById('form-error-summary');
    if (summary) {
        summary.querySelectorAll('a[href]').forEach(function(link) {
            var target = link.getAttribute('href');
            if (target.startsWith('#approach2-pair-') || target === '#approach2-models'
                    || target === '#approach2-additional-pairs') {
                link.closest('li').remove();
            }
        });
        if (!summary.querySelector('li')) {
            summary.replaceChildren();
            summary.hidden = true;
        }
    }
    var group = document.getElementById('approach2-models');
    group.removeAttribute('aria-invalid');
    var descriptions = (group.getAttribute('aria-describedby') || '').split(/\s+/).filter(function(id) {
        return id && id !== 'approach2-models-error' && id !== 'form-error-summary';
    });
    if (descriptions.length) {
        group.setAttribute('aria-describedby', descriptions.join(' '));
    } else {
        group.removeAttribute('aria-describedby');
    }
    var groupError = document.getElementById('approach2-models-error');
    if (groupError) {
        groupError.remove();
    }
}

function handleApproach2PairChange() {
    clearApproach2SelectionErrors();
    refreshApproach2Pairs();
}

function addApproach2Pair() {
    clearApproach2SelectionErrors();
    var template = document.getElementById('approach2-pair-template');
    var row = template.content.querySelector('[data-model-pair-row]').cloneNode(true);
    document.getElementById('approach2-pair-rows').appendChild(row);
    reindexApproach2PairRows();
    refreshApproach2Pairs();
    document.getElementById('approach2-additional-pairs').open = true;
    row.querySelector('[data-pair-environment="in_vitro"]').focus();
    announceFormStatus('Model pair ' + row.dataset.pairIndex + ' added. Choose its in vitro and in vivo models.');
}

function removeApproach2Pair(row) {
    clearApproach2SelectionErrors();
    var rows = approach2PairRows(), index = rows.indexOf(row);
    var nextRow = rows[index + 1] || rows[index - 1];
    row.remove();
    reindexApproach2PairRows();
    refreshApproach2Pairs();
    (nextRow ? nextRow.querySelector('[data-pair-environment="in_vitro"]')
             : document.getElementById('add-approach2-pair')).focus();
    announceFormStatus('Model pair ' + (index + 1) + ' removed.');
}

function initializeApproach2PairEditor() {
    var container = document.getElementById('approach2-pair-rows');
    if (!container) {
        return;
    }
    reindexApproach2PairRows();
    refreshApproach2Pairs();
    document.getElementById('add-approach2-pair').addEventListener('click', addApproach2Pair);
    container.addEventListener('click', function(event) {
        var button = event.target.closest('[data-remove-model-pair]');
        if (button) {
            removeApproach2Pair(button.closest('[data-model-pair-row]'));
        }
    });
    container.addEventListener('change', handleApproach2PairChange);
    document.querySelectorAll('input[name="models"]').forEach(function(input) {
        if (input.value.startsWith('approach2:')) {
            input.addEventListener('change', handleApproach2PairChange);
        }
    });
}

function updateCrossValidationSettingState(resetValues) {
    const scheme = $('#cv_scheme').val();
    const controls = {
        nSplits: $('#cv_n_splits'),
        nSplitsLabel: $('#cv_n_splits_label'),
        testSize: $('#cv_test_size'),
        randomState: $('#cv_random_state'),
        fitVariability: $('#include_cv_fit_variability_plot')
    };

    function setFieldState(field, enabled) {
        field.prop('disabled', !enabled);
        field.closest('.advanced-field').toggleClass('advanced-field-disabled', !enabled);
    }

    if (resetValues) {
        if (scheme === 'shuffle_split') {
            controls.nSplits.val('20');
            controls.testSize.val('0.25');
        } else if (scheme === 'leave_contiguous_block_out') {
            controls.nSplits.val('3');
            controls.testSize.val('0.25');
        }
    }

    const usesSplitsField = scheme === 'shuffle_split' || scheme === 'leave_contiguous_block_out';
    const usesTestSize = scheme === 'shuffle_split';
    const usesRandomState = scheme === 'shuffle_split';
    const splitLabels = {
        'shuffle_split': 'Splits',
        'leave_contiguous_block_out': 'Block size'
    };

    controls.nSplitsLabel.text(splitLabels[scheme] || 'Splits/block size');
    setFieldState(controls.nSplits, usesSplitsField);
    setFieldState(controls.testSize, usesTestSize);
    setFieldState(controls.randomState, usesRandomState);
    controls.fitVariability.prop('disabled', scheme === 'none');
    controls.fitVariability.closest('label').toggleClass('checkbox-disabled', scheme === 'none');
}

function collectFormErrors(form) {
    var errors = [];
    var seenTargets = {};

    Array.from(form.elements).forEach(function(control) {
        if (!control.disabled && typeof control.checkValidity === 'function' && !control.checkValidity()) {
            var targetId = control.id || '';
            if (!seenTargets[targetId]) {
                errors.push({message: control.validationMessage, targetId: targetId});
                seenTargets[targetId] = true;
            }
        }
    });

    var selectedApproaches = $('input[name="approaches"]:checked').map(function() { return this.value; }).get();
    if (selectedApproaches.length === 0) {
        errors.push({message: 'Select at least one analysis approach.', targetId: 'approaches-group'});
    }

    var pairState = refreshApproach2Pairs();
    errors.push.apply(errors, pairState.errors);
    selectedApproaches.filter(function(value) { return value !== 'approach3'; }).forEach(function(approach) {
        var hasModel = approach === 'approach2' ? pairState.pairs.length > 0
            : $('input[name="models"]:checked:not(:disabled)').filter(function() {
                return this.value.startsWith(approach + ':');
            }).length > 0;
        if (!hasModel && !(approach === 'approach2' && pairState.errors.length)) {
            errors.push({message: approach === 'approach2'
                ? 'Select at least one same-model checkbox or complete an additional model pair for Approach 2.'
                : 'Select at least one model for Approach 1.', targetId: approach + '-models'});
        }
    });

    if ($('input[name="metrics"]:checked').length === 0) {
        errors.push({message: 'Select at least one performance metric.', targetId: 'metrics-group'});
    }

    var fittingFile = $('#file')[0].files[0];
    if (fittingFile && ['xls', 'xlsx'].indexOf(getFileExtension(fittingFile)) !== -1 && !$('#sheet').val()) {
        errors.push({
            message: $('#sheet-selection').attr('aria-busy') === 'true'
                ? 'Wait for the fitting-dataset worksheet names to finish loading.'
                : 'Select a worksheet for the fitting dataset.',
            targetId: $('#sheet-selection').prop('hidden') ? 'file' : 'sheet'
        });
    }

    var predictionFile = $('#prediction_file')[0].files[0];
    if (predictionFile && ['xls', 'xlsx'].indexOf(getFileExtension(predictionFile)) !== -1 && !$('#sheet2').val()) {
        errors.push({
            message: $('#sheet-selection2').attr('aria-busy') === 'true'
                ? 'Wait for the prediction-dataset worksheet names to finish loading.'
                : 'Select a worksheet for the prediction dataset.',
            targetId: $('#sheet-selection2').prop('hidden') ? 'prediction_file' : 'sheet2'
        });
    }

    return errors;
}

$(document).ready(function() {
    restoreFileSelections();
    updateCrossValidationSettingState(false);
    $('#cv_scheme').on('change', function() {
        updateCrossValidationSettingState(true);
        announceFormStatus('Cross-validation controls updated for ' + $('#cv_scheme option:selected').text() + '.');
    });

    $('#file').on('change', handleMainFileSelection);
    $('#prediction_file').on('change', handlePredictionFileSelection);
    $('#sheet').on('change', function() {
        sessionStorage.setItem('selectedSheet', this.value);
    });
    $('#sheet2').on('change', function() {
        sessionStorage.setItem('selectedPredictionSheet', this.value);
    });

    $('.clear-file-btn').on('click', function() {
        var target = $(this).data('target');
        if (target === 'file') {
            clearMainFile();
        } else if (target === 'prediction_file') {
            clearPredictionFile();
        }
    });

    $('input[name="approaches"]').on('change', function() {
        if (this.value === 'approach2') {
            clearApproach2SelectionErrors();
        }
        updateApproachModelState($(this));
    }).each(function() {
        updateApproachModelState($(this));
    });
    initializeApproach2PairEditor();

    $('#upload-form').on('submit', function(event) {
        clearClientErrors();
        var errors = collectFormErrors(this);
        if (errors.length) {
            event.preventDefault();
            showClientErrors(errors);
            return;
        }

        if (!$('#sheet-selection').prop('hidden')) {
            sessionStorage.setItem('selectedSheet', $('#sheet').val());
        }
        if (!$('#sheet-selection2').prop('hidden')) {
            sessionStorage.setItem('selectedPredictionSheet', $('#sheet2').val());
        }
        $('#upload-form').attr('aria-busy', 'true');
        announceFormStatus('Analysis submitted. Results are loading.');
    });

    $(document).on('click', '#form-error-summary a', function() {
        var target = document.querySelector(this.getAttribute('href'));
        if (target) {
            var details = target.closest('details');
            if (details) {
                details.open = true;
            }
            window.setTimeout(function() { target.focus(); }, 0);
        }
    });

    if (!$('#form-error-summary').prop('hidden') && $('#form-error-summary').children().length) {
        $('#form-error-summary')[0].focus();
    }

    if (window.IVIVCAccessibility) {
        window.IVIVCAccessibility.initializeHelpModal({
            'data-help': 'data-help-content',
            'fitting-data-help': 'fitting-data-help-content',
            'prediction-data-help': 'prediction-data-help-content',
            'fitting-sheet-help': 'fitting-sheet-help-content',
            'prediction-sheet-help': 'prediction-sheet-help-content',
            'approaches-help': 'approaches-help-content',
            'approach1-help': 'approach1-help-content',
            'approach2-help': 'approach2-help-content',
            'approach3-help': 'approach3-help-content',
            'preprocessing-help': 'preprocessing-help-content',
            'normalization-help': 'normalization-help-content',
            'scaling-help': 'scaling-help-content',
            'interpolation-help': 'interpolation-help-content',
            'metrics-help': 'metrics-help-content',
            'advanced-analysis-help': 'advanced-analysis-help-content',
            'residual-diagnostics-help': 'residual-diagnostics-help-content',
            'cross-validation-help': 'cross-validation-help-content',
            'grid-search-help': 'grid-search-help-content',
            'r2-help': 'r2-help-content'
        });
    }
});

$(window).on('pageshow', function() {
    restoreFileSelections();
    $('input[name="approaches"]').each(function() { updateApproachModelState($(this)); });
});
