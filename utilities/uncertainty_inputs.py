"""Shared browser/CLI parsing of optional SD, SEM, or CV inputs."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ivivc_core import FutureCVUncertainty, ObservationUncertainty
from utilities.measurement_precision import resolve_measurement_precision


SOURCES = ('in_vitro', 'in_vivo', 'prediction')
LABELS = {'in_vitro': 'In vitro calibration', 'in_vivo': 'In vivo calibration',
          'prediction': 'Prediction input'}


def _mode(options, prefix):
    mode = options.get(prefix + '_uncertainty_mode', 'none') or 'none'
    if mode not in ('none', 'constant', 'column'):
        raise ValueError(f'{LABELS[prefix]}: choose none, constant, or column uncertainty.')
    return mode


def validate_uncertainty_options(options, selected_approaches, selected_scalings, *, has_prediction):
    """Validate the supported workflow before fitting; omitted inputs stay legacy."""
    modes = {source: _mode(options, source) for source in SOURCES}
    future, _ = future_uncertainty_from_options(options)
    active = any(mode != 'none' for mode in modes.values()) or future is not None
    if not active:
        return False
    if set(selected_approaches) != {'approach2'}:
        raise ValueError('Supplied uncertainty is available with Approach 2 only. Select Approach 2 on its own.')
    if 'log_y' in selected_scalings:
        raise ValueError('Log10 response scaling cannot be used with supplied SD/SEM. Remove log10 response scaling or omit uncertainty.')
    if modes['prediction'] != 'none' and not has_prediction:
        raise ValueError('Upload a prediction dataset to supply prediction-input uncertainty.')
    if future is not None:
        if not has_prediction:
            raise ValueError('Future measurement variability requires a prediction dataset.')
        if future == 'prediction' and modes['prediction'] == 'none':
            raise ValueError('Reusing prediction uncertainty requires supplied prediction SD/SEM.')
        if future == 'calibration' and modes['in_vivo'] == 'none':
            raise ValueError('Calibration reuse requires supplied in vivo SD/SEM.')
    confirmed = options.get('uncertainty_independence_confirmed', False)
    if confirmed is not True and str(confirmed).lower() not in ('on', 'true', '1', 'yes'):
        raise ValueError('Confirm that original measurement errors are independent across observations and times, that prediction measurements are independent of calibration, and that future measurements are independent of entered data.')
    return True


def future_uncertainty_from_options(options, preprocessing_metadata=None):
    """Parse future SD/SEM or CV assumptions in original in vivo response units.

    Reused source errors are already on analyzed scales and are resolved by the
    backend at prediction time. A constant follows the fixed in vivo calibration
    normalization references once, independently of the prediction-input scale.
    CV retains the inverse response map to evaluate each propagated draw.
    """
    mode = options.get('future_uncertainty_mode', 'none') or 'none'
    if mode == 'none':
        return None, None
    if mode in ('prediction', 'calibration'):
        return mode, {'mode': mode}
    if mode == 'cv':
        return _future_cv_from_options(options, preprocessing_metadata)
    if mode != 'constant':
        raise ValueError('Future uncertainty: choose none, constant, cv, prediction, or calibration.')
    kind = options.get('future_response_kind', 'individual')
    if kind not in ('individual', 'mean'):
        raise ValueError('Future uncertainty: choose individual measurements (SD) or reported means (SEM).')
    try:
        entered = options.get('future_uncertainty_value', '')
        if isinstance(entered, (bool, np.bool_)):
            raise ValueError('Boolean uncertainty is not a standard deviation.')
        entered = float(entered)
    except (TypeError, ValueError) as exc:
        raise ValueError('Future uncertainty: enter a positive absolute SD or SEM.') from exc
    if not np.isfinite(entered) or entered <= 0:
        raise ValueError('Future uncertainty: the constant SD or SEM must be finite and positive.')
    metadata = preprocessing_metadata or {}
    if 'log_y' in metadata.get('applied_scalings', ()):
        raise ValueError('Log10 response scaling cannot be used with future SD/SEM.')
    analyzed = entered
    with np.errstate(over='ignore', under='ignore', invalid='ignore', divide='ignore'):
        for record in metadata.get('normalization_records', ()):
            if record.get('dataset') != 'in_vivo' or not record.get('applied', True):
                continue
            operation = record['operation']
            if operation == 'one_minus':
                continue
            if operation == 'initial_value':
                divisor = record.get('reference')
            elif operation == 'min_max':
                minimum, maximum = record.get('minimum'), record.get('maximum')
                divisor = None if minimum is None or maximum is None else maximum - minimum
            else:
                raise ValueError('This normalization is unavailable with future SD/SEM.')
            if divisor is None or not np.isfinite(divisor) or divisor == 0 or (operation == 'min_max' and divisor < 0):
                raise ValueError('Future SD/SEM requires a finite, valid in vivo normalization reference.')
            analyzed /= abs(divisor)
    if not np.isfinite(analyzed) or analyzed <= 0:
        raise ValueError('Future SD/SEM is not finite and positive on the analyzed response scale.')
    supplied = ObservationUncertainty(analyzed, response_kind=kind, source='Future in vivo measurement: constant')
    return supplied, {
        'mode': mode, 'response_kind': kind,
        'uncertainty_kind': 'sd' if kind == 'individual' else 'sem',
        'entered_standard_uncertainty': entered,
        'analyzed_standard_uncertainty': analyzed,
        'normalization_constants_fixed': True,
    }


def _future_cv_from_options(options, preprocessing_metadata):
    """Keep CV in original units and supply the inverse fixed affine response map."""
    metadata = preprocessing_metadata or {}
    if 'log_y' in metadata.get('applied_scalings', ()):
        raise ValueError('Log10 response scaling cannot be used with future CV.')
    scale, offset = 1., 0.
    with np.errstate(over='ignore', invalid='ignore', under='ignore'):
        for record in metadata.get('normalization_records', ()):
            if record.get('dataset') != 'in_vivo' or not record.get('applied', True):
                continue
            operation = record['operation']
            if operation == 'one_minus':
                offset += scale
                scale = -scale
            elif operation == 'initial_value':
                reference = record.get('reference')
                if reference is None or not np.isfinite(reference) or reference == 0:
                    raise ValueError('Future CV requires a finite nonzero in vivo normalization reference.')
                scale *= reference
            elif operation == 'min_max':
                minimum, maximum = record.get('minimum'), record.get('maximum')
                if (minimum is None or maximum is None or not np.isfinite([minimum, maximum]).all()
                        or not maximum > minimum):
                    raise ValueError('Future CV requires valid in vivo min-max references.')
                offset += scale * minimum
                scale *= maximum - minimum
            else:
                raise ValueError('This normalization is unavailable with future CV.')
    kind = options.get('future_response_kind', 'individual')
    count = None
    if kind == 'mean':
        entered = options.get('future_replicate_count', '')
        if isinstance(entered, (bool, np.bool_)):
            raise ValueError('Future CV means require a positive integer independent count.')
        try:
            # Preserve integer strings exactly; accept equivalent numeric forms such as 9.0.
            text = str(entered).strip()
            count = int(text) if text.lstrip('+-').isdigit() else float(entered)
            if (count < 1 or count > np.iinfo(np.int64).max
                    or not np.isfinite(count) or count != int(count)):
                raise ValueError('Invalid independent count.')
            count = int(count)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError('Future CV means require a positive integer independent count.') from exc
    spec = FutureCVUncertainty(
        options.get('future_uncertainty_value', ''),
        minimum_sd=options.get('future_minimum_sd', .001), response_kind=kind,
        replicate_count=count, response_scale=scale, response_offset=offset)
    return spec, dict(mode='cv', **spec.to_metadata())


def _column(frame, name, label):
    names = [column for column in frame.columns if str(column).strip() == name.strip()]
    if not name or len(names) != 1:
        raise ValueError(f'{label}: enter one unambiguous existing column header.')
    # Preserve row alignment. Invalid retained values become validation errors
    # in core preprocessing; missing/padded response rows use the same mask.
    return pd.to_numeric(frame[names[0]], errors='coerce').to_numpy()


def uncertainty_from_options(frame, prefix, options):
    """Construct raw uncertainty; core preprocessing validates retained rows."""
    mode = _mode(options, prefix)
    if mode == 'none':
        return None, None
    label = LABELS[prefix]
    entered_kind = options.get(prefix + '_response_kind', 'individual')
    interpretations = {'individual': 'individual_sd', 'mean': 'mean_sem',
                       'individual_cv': 'individual_cv', 'mean_sd': 'mean_sd', 'mean_cv': 'mean_cv'}
    if entered_kind not in interpretations:
        raise ValueError(f'{label}: choose individual SD/CV, mean SD/CV with count, or mean SEM.')
    interpretation = interpretations[entered_kind]
    kind = 'mean' if interpretation.startswith('mean_') else 'individual'
    converted = entered_kind not in ('individual', 'mean')
    cv = interpretation.endswith('_cv')
    column = str(options.get(prefix + '_uncertainty_column', '') or '').strip()
    if mode == 'constant':
        try:
            entered = options.get(prefix + '_uncertainty_value', '')
            if isinstance(entered, (bool, np.bool_)):
                raise ValueError('Boolean uncertainty is not a standard deviation.')
            values = float(entered)
        except (TypeError, ValueError) as exc:
            raise ValueError(f'{label}: enter a positive SD, SEM, or CV fraction.') from exc
        if not np.isfinite(values) or values <= 0:
            raise ValueError(f'{label}: the constant SD, SEM, or CV fraction must be finite and positive.')
    else:
        values = _column(frame, column, label + ' uncertainty')
    count_column = str(options.get(prefix + '_replicate_column', '') or '').strip()
    count_source = options.get(prefix + '_replicate_source') or ('column' if count_column else 'none')
    counts = None
    if count_source == 'column':
        counts = _column(frame, count_column, label + ' replicate count')
    elif count_source == 'constant':
        entered_count = options.get(prefix + '_replicate_value', '')
        if isinstance(entered_count, (bool, np.bool_)):
            raise ValueError(f'{label}: replicate count must be a positive integer.')
        try:
            # Preserve exact integer counts where possible rather than rounding through float.
            text = str(entered_count).strip()
            counts = int(text) if text.lstrip('+-').isdigit() else float(entered_count)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f'{label}: enter a positive integer replicate count.') from exc
        if counts > np.iinfo(np.int64).max or counts < 1 or not np.isfinite(counts) or counts != int(counts):
            raise ValueError(f'{label}: replicate count must be a positive integer within the int64 range.')
        counts = int(counts)
    elif count_source != 'none':
        raise ValueError(f'{label}: choose no count, constant count, or count column.')
    if counts is not None and kind != 'mean':
        raise ValueError(f'{label}: replicate counts describe reported means only.')
    source = f'{label}: ' + (f'column {column}' if mode == 'column' else 'constant')
    if converted:
        source += f'; {interpretation} converted before preprocessing'
    raw_values = np.full(len(frame), values) if np.ndim(values) == 0 else np.asarray(values)
    standard_values = raw_values
    if converted:
        response_index = 3 if prefix == 'in_vivo' else 1
        if len(frame.columns) <= response_index:
            raise ValueError(f'{label}: the response column required for SD/CV conversion is missing.')
        response = pd.to_numeric(frame.iloc[:, response_index], errors='raise').to_numpy(dtype=float)
        time = pd.to_numeric(frame.iloc[:, response_index - 1], errors='raise').to_numpy(dtype=float)
        mask = ~pd.isna(response) & ~pd.isna(time)
        resolved = resolve_measurement_precision(response, values, interpretation, counts=counts,
                                                 row_mask=mask, source=source)
        standard_values = np.full(len(frame), np.nan)
        standard_values[mask] = resolved.sigma
        if resolved.input_form == 'constant':
            standard_values = np.full(len(frame), resolved.sigma[0]) if len(resolved.sigma) else standard_values
    supplied = ObservationUncertainty(standard_values if converted else values, response_kind=kind,
                                      replicate_counts=counts, source=source)
    record = {
        'mode': mode, 'response_kind': kind,
        'uncertainty_kind': 'sd' if kind == 'individual' else 'sem',
        'constant': float(values) if mode == 'constant' else None,
        'column': column if mode == 'column' else None,
        'replicate_column': count_column if count_source == 'column' else None,
        'standard_uncertainty': standard_values.tolist(),
        'replicate_counts': None if counts is None else (np.full(len(frame), counts) if np.ndim(counts) == 0 else counts).tolist(),
        'source_row_count': len(frame),
    }
    if converted or count_source == 'constant':
        record.update(input_interpretation=interpretation,
                      entered_uncertainty_kind='cv' if cv else 'sd' if interpretation == 'mean_sd' else record['uncertainty_kind'],
                      entered_uncertainty=raw_values.tolist(),
                      replicate_source=count_source, replicate_value=counts if count_source == 'constant' else None,
                      converted_before_preprocessing=converted)
    return supplied, record


def make_uncertainty_record(raw_record, course, preprocessing, source_name='in_vitro'):
    """Retain original and analyzed errors for reporting without rescaling twice."""
    if raw_record is None:
        return None
    if getattr(course, 'observation_uncertainty', None) is None:
        raise ValueError('Supplied uncertainty is missing from the analyzed time course.')
    record = dict(raw_record)
    record['analyzed'] = course.observation_uncertainty.to_metadata()
    source = preprocessing.sources.get(source_name)
    if source is None and len(preprocessing.sources) == 1:
        source = next(iter(preprocessing.sources.values()))
    if source is None:
        raise ValueError('Supplied uncertainty is missing its preprocessing source record.')
    record['retained_rows'] = source.retained_rows.tolist()
    record['raw_time'] = source.time.tolist()
    record['raw_response'] = source.value.tolist()
    record['source_row_count'] = len(source.value)
    return record
