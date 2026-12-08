"""Input conversion equivalence, original-scale semantics, and provenance."""
import json

import numpy as np
import pandas as pd
import pytest

from ivivc_core import ObservationUncertainty, prepare_time_course, fit_profile
from utilities.design_data import DataImportError, interpret_time_course
from utilities.uncertainty_inputs import uncertainty_from_options, make_uncertainty_record
from utilities.report_content import build_uncertainty_sections


@pytest.mark.parametrize('source', ['constant', 'column'])
@pytest.mark.parametrize('mode,web_kind,errors,expected', [
    ('individual_sd', 'individual', [10., 1.], [10., 1.]),
    ('individual_cv', 'individual_cv', [.1, .1], [10., 1.]),
    ('mean_sd', 'mean_sd', [10., 1.], [5., 1. / 3.]),
    ('mean_cv', 'mean_cv', [.1, .1], [5., 1. / 3.]),
    ('mean_sem', 'mean', [5., 1. / 3.], [5., 1. / 3.]),
])
def test_web_and_design_imports_resolve_the_same_absolute_precision(source, mode, web_kind, errors, expected):
    # Constant SD/SEM is deliberately different from pointwise errors.
    if source == 'constant':
        errors = [errors[0]] * 2
        expected = ([10., 10.] if mode == 'individual_sd' else [5., 10. / 3.] if mode == 'mean_sd'
                    else [5., 5.] if mode == 'mean_sem' else expected)
    frame = pd.DataFrame({'t': [0., 1.], 'y': [100., 10.], 'error': errors, 'n': [4, 9]})
    mean = mode.startswith('mean_')
    options = dict(time_column='t', response_column='y', uncertainty=mode,
                   error_source=source, error_column='error', error_value=errors[0],
                   count_source='column' if mean else 'none', count_column='n')
    design = interpret_time_course(frame, options)
    opts = {'in_vitro_uncertainty_mode': source, 'in_vitro_uncertainty_column': 'error',
            'in_vitro_uncertainty_value': errors[0], 'in_vitro_response_kind': web_kind,
            'in_vitro_replicate_column': 'n' if mean else ''}
    raw, record = uncertainty_from_options(frame, 'in_vitro', opts)
    prepared, _ = prepare_time_course(frame.t, frame.y, observation_uncertainty=raw)
    for uncertainty in (design.value.observation_uncertainty, prepared.observation_uncertainty):
        np.testing.assert_allclose(uncertainty.sigma, expected)
        assert uncertainty.uncertainty_kind == ('sem' if mean else 'sd')
    if mode.endswith('_cv'):
        assert design.rows[0]['Supplied CV (fraction)'] == .1
        assert record['entered_uncertainty'] == [.1, .1]
        np.testing.assert_allclose(record['standard_uncertainty'], expected)


def test_cv_conversion_is_before_normalization_reversal_and_row_removal():
    data = pd.DataFrame({'t': [0., 1., None, None], 'y': [100., 10., 0., None],
                         'cv': [.1, .2, None, None], 'n': [4, 1, None, None]})
    opts = {'prediction_uncertainty_mode': 'column', 'prediction_uncertainty_column': 'cv',
            'prediction_response_kind': 'mean_cv', 'prediction_replicate_column': 'n'}
    raw, record = uncertainty_from_options(data, 'prediction', opts)
    prepared, preprocessing = prepare_time_course(data.t, data.y,
        selected_normalizations=['initial_value', 'one_minus'], observation_uncertainty=raw)
    np.testing.assert_allclose(prepared.value, [0., .9])
    np.testing.assert_allclose(prepared.observation_uncertainty.sigma, [.05, .02])
    record = make_uncertainty_record(record, prepared, preprocessing, source_name='profile')
    assert record['retained_rows'] == [0, 1]
    assert record['entered_uncertainty'][:2] == [.1, .2]
    assert record['standard_uncertainty'][:2] == [5., 2.]
    # Also check min-max on the original nonzero responses, not their zero endpoint.
    normalized, _ = prepare_time_course(data.t, data.y,
        selected_normalizations=['min_max'], observation_uncertainty=raw)
    np.testing.assert_allclose(normalized.observation_uncertainty.sigma, np.array([5., 2.]) / 90.)


def test_both_calibration_environments_use_their_own_original_responses():
    frame = pd.DataFrame({'t1': [0., 1.], 'y1': [100., 10.], 't2': [0., 2.], 'y2': [20., 4.]})
    opts = {p + '_' + k: v for p in ['in_vitro', 'in_vivo'] for k, v in
            [('uncertainty_mode', 'constant'), ('uncertainty_value', .1),
             ('response_kind', 'mean_cv'), ('replicate_source', 'constant'), ('replicate_value', 4)]}
    for source, expected in [('in_vitro', [5., .5]), ('in_vivo', [1., .2])]:
        _, record = uncertainty_from_options(frame, source, opts)
        np.testing.assert_allclose(record['standard_uncertainty'], expected)
        assert record['replicate_counts'] == [4, 4]


@pytest.mark.parametrize('response,error,count', [
    (0., .1, 4), (10., 0., 4), (10., np.inf, 4), (10., .1, 0),
    (10., .1, 1.5), (10., .1, None), (1.e308, 10., 4), (1.e-300, 1.e-300, 4),
])
def test_invalid_cv_or_required_count_is_rejected_without_dropping_a_response(response, error, count):
    frame = pd.DataFrame({'t': [0.], 'y': [response]})
    options = dict(uncertainty='mean_cv', error_source='constant', error_value=error,
                   count_source='none' if count is None else 'constant', count_value=count)
    with pytest.raises(DataImportError):
        interpret_time_course(frame, options)
    web = {'in_vitro_uncertainty_mode': 'constant', 'in_vitro_response_kind': 'mean_cv',
           'in_vitro_uncertainty_value': error, 'in_vitro_replicate_source': options['count_source'],
           'in_vitro_replicate_value': count}
    with pytest.raises(ValueError):
        uncertainty_from_options(frame, 'in_vitro', web)


def test_cv_and_absolute_errors_give_identical_weighted_fit_and_covariance(fast_analysis_config):
    time = np.arange(1., 6.)
    response = np.array([1.1, 2., 2.8, 4.2, 5.1])
    frame = pd.DataFrame({'t': time, 'y': response})
    raw, _ = uncertainty_from_options(frame, 'in_vitro', {
        'in_vitro_uncertainty_mode': 'constant', 'in_vitro_uncertainty_value': .1,
        'in_vitro_response_kind': 'mean_cv', 'in_vitro_replicate_source': 'constant',
        'in_vitro_replicate_value': 4})
    fits = [fit_profile(time, response, model_name='linear_zero_intercept', selected_metrics=['rmse', 'aic'],
                        analysis_config=fast_analysis_config, observation_uncertainty=error)
            for error in (raw, ObservationUncertainty(.1 * response / 2., response_kind='mean', replicate_counts=4))]
    np.testing.assert_allclose(fits[0].parameter_vector, fits[1].parameter_vector)
    np.testing.assert_allclose(fits[0].covariance, fits[1].covariance)
    assert len(fits[0].response) == len(fits[1].response) == 5


def test_report_preserves_entered_cv_resolved_sem_and_analyzed_sem():
    frame = pd.DataFrame({'t': [0., 1.], 'y': [100., 10.]})
    raw, record = uncertainty_from_options(frame, 'in_vitro', {
        'in_vitro_uncertainty_mode': 'constant', 'in_vitro_uncertainty_value': .1,
        'in_vitro_response_kind': 'mean_cv', 'in_vitro_replicate_source': 'constant',
        'in_vitro_replicate_value': 4})
    course, preprocessing = prepare_time_course(frame.t, frame.y,
        selected_normalizations=['initial_value'], observation_uncertainty=raw)
    record = make_uncertainty_record(record, course, preprocessing, source_name='profile')
    sections = build_uncertainty_sections({'observation_uncertainty': {'in_vitro': record}})
    rows = next(s['rows'] for s in sections if s.get('title') == 'In vitro calibration uncertainty values')
    np.testing.assert_allclose([float(v) for v in rows[1][1:5]], [.1, 5., .05, 4])
    np.testing.assert_allclose([float(v) for v in rows[2][1:5]], [.1, .5, .005, 4])
    json.dumps(sections, allow_nan=False)
