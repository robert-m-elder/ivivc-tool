"""Design adapters preserve ordered IVIVC pairs without changing source models."""
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import pytest

from ivivc_core import (
    Approach2ModelPair, ResolvedObservationUncertainty, TimeCourse, fit_ivivc,
    get_model_spec, predict_in_vivo, prepare_ivivc_data,
)
from study_design_core import (
    CalibrationDesign, IVIVCAssessmentRequest, ObservationModel,
    ReferenceTrajectoryEnsemble, assess_ivivc_calibration, compare_calibration_designs,
    reference_from_ivivc,
)
from utilities.design_calibration import _settings, run_calibration_comparison
from utilities.design_calibration_recovery import build_calibration_recovery
from utilities.design_calibration_results import present_calibration_result
from utilities.design_model_selection import design_model_selection
from utilities.design_planning import PlanningInputError
from utilities.design_reference_sources import build_ivivc_reference


PAIR = Approach2ModelPair('exponential_normalized', 'stretched_exponential')
CONFIG = dict(cv_scheme='none', grid_search_num_points=3, grid_search_num_cores=1,
              grid_search_random_state=12345)
OPTIONS = dict(analysis_config=CONFIG, n_samples=12, random_state=19)
GRID = np.array([1., 2., 3.])


def course(model, *, time=None):
    time = np.arange(0., 9.) if time is None else np.asarray(time, dtype=float)
    params = ({'b': -.2} if model == 'exponential_normalized' else
              {'a': 1.15, 'b': -.1, 'c': 1.3})
    response = get_model_spec(model).model_function(time, **params)
    response *= np.resize([1., 1.002, .998, 1.001, .999], len(time))
    return TimeCourse(time, response, observation_uncertainty=ResolvedObservationUncertainty(
        np.full(len(time), .01), response_kind='mean', replicate_counts=np.full(len(time), 4)))


def sources(pair=PAIR):
    return course(pair.in_vitro_model), course(pair.in_vivo_model)


def target():
    time = np.linspace(0., 8., 17)
    return TimeCourse(time, .9*np.exp(-.2*time), observation_uncertainty=
                     ResolvedObservationUncertainty(np.full(len(time), .001), response_kind='mean'))


pytestmark = pytest.mark.filterwarnings('ignore:Mean of empty slice:RuntimeWarning')


@pytest.mark.parametrize('pair', [PAIR, Approach2ModelPair(PAIR.in_vivo_model, PAIR.in_vitro_model)])
@pytest.mark.parametrize('method', ['value_ratio', 'tau_ratio', 'observed_response_inverse'])
def test_assessment_matches_core_fit_and_predictions_for_both_component_orders(pair, method):
    if method == 'tau_ratio':
        pytest.importorskip('uncertainties', reason='tau point estimates require the declared dependency')
    vitro, vivo = sources(pair)
    relation = ({'evaluation_times': GRID} if method == 'value_ratio' else
                {'response_levels': [.8, .6, .4]} if method == 'observed_response_inverse' else {})
    probe = (TimeCourse(GRID, np.ones(3)) if method == 'value_ratio' else
             TimeCourse(np.zeros(3), [.8, .6, .4]) if method == 'observed_response_inverse' else
             TimeCourse([1.], [1.]))
    actual = assess_ivivc_calibration(vitro, vivo, model_pair=pair, method=method,
                                    prediction=target(), **relation, **OPTIONS)
    assert not actual.errors
    prepared = prepare_ivivc_data(vitro, vivo, selected_interpolation=['none'])
    expected_fit = fit_ivivc(prepared, selections=pair.key, selected_metrics=['rmse'],
                             analysis_config=CONFIG, fail_fast=True)
    assert actual.metadata['selection'] == pair.key
    assert actual.metadata['model_pair'] == asdict(pair)
    for side in ('in_vitro', 'in_vivo'):
        fit = getattr(actual.analysis[pair.key], side + '_fit')
        expected = getattr(expected_fit[pair.key], side + '_fit')
        assert fit.model_name == getattr(pair, side + '_model')
        np.testing.assert_array_equal(fit.parameter_vector, expected.parameter_vector)
        np.testing.assert_array_equal(fit.covariance, expected.covariance)
        np.testing.assert_array_equal(fit.observation_uncertainty.sigma, .01)
    for evaluated, input_course in [(actual.relationship, probe), (actual.prediction, target())]:
        expected = predict_in_vivo(expected_fit, input_course, methods={'approach2': method},
            n_samples=12, random_state=19, fail_fast=True)[pair.key + ':' + method]
        axis = 'value' if method == 'value_ratio' else 'time'
        np.testing.assert_array_equal(evaluated.estimate, getattr(expected, 'in_vivo_' + axis))
        np.testing.assert_array_equal(evaluated.lower, getattr(expected, axis + '_lower'))
        np.testing.assert_array_equal(evaluated.upper, getattr(expected, axis + '_upper'))


def test_explicit_same_pair_matches_legacy_numerics_and_metadata():
    vitro = course('exponential_normalized')
    options = dict(evaluation_times=GRID, **OPTIONS)
    old = assess_ivivc_calibration(vitro, vitro, model_name='exponential_normalized', **options)
    pair = Approach2ModelPair('exponential_normalized', 'exponential_normalized')
    new = assess_ivivc_calibration(vitro, vitro, model_pair=pair, **options)
    both = assess_ivivc_calibration(vitro, vitro, model_name=pair.in_vitro_model,
                                   model_pair=pair, **options)
    for item in (new, both):
        assert not item.errors
        assert item.metadata == old.metadata
        assert list(item.analysis.model_results) == [pair.key]
        for field in ('estimate', 'lower', 'upper'):
            np.testing.assert_array_equal(getattr(item.relationship, field), getattr(old.relationship, field))


@pytest.mark.parametrize('options, exception', [
    ({'model_pair': PAIR, 'model_name': 'exponential_normalized'}, ValueError),
    ({'model_pair': PAIR.key}, TypeError),
    ({'model_pair': Approach2ModelPair('linear', 'exponential')}, ValueError),
    ({'model_pair': Approach2ModelPair('exponential', 'missing-model')}, KeyError),
    ({'model_pair': PAIR, 'approach_id': 'approach1'}, ValueError),
    ({}, ValueError),
])
def test_assessor_and_simulation_request_reject_invalid_or_conflicting_identities(options, exception):
    vitro, vivo = sources()
    with pytest.raises(exception):
        assess_ivivc_calibration(vitro, vivo, evaluation_times=GRID, **options, **OPTIONS)
    with pytest.raises(exception):
        IVIVCAssessmentRequest(vitro, {**OPTIONS, 'evaluation_times': GRID, **options})


@pytest.mark.parametrize('prefix, pair_prefix', [('ivivc', 'ivivc'), ('cal', 'cal_ivivc')])
def test_forms_preserve_old_defaults_and_ignore_only_inactive_pair_fields(prefix, pair_prefix):
    selection, identity = design_model_selection({}, prefix, 'approach2', default='exponential')
    assert selection == 'approach2:exponential'
    assert identity.is_same_model
    same_fields = {pair_prefix + '_in_vitro_model': 'exponential',
                   pair_prefix + '_in_vivo_model': 'exponential'}
    assert design_model_selection(same_fields, prefix, 'approach2', default='exponential',
                                  pair_prefix=pair_prefix)[0] == selection
    form = {prefix + '_model': 'stale-inactive-choice',
            pair_prefix + '_in_vitro_model': PAIR.in_vitro_model,
            pair_prefix + '_in_vivo_model': PAIR.in_vivo_model}
    selected, identity = design_model_selection(form, prefix, 'approach2', default='exponential',
                                               pair_prefix=pair_prefix)
    assert selected == PAIR.key and identity == PAIR
    for bad_side, bad_value in [('in_vitro', ''), ('in_vivo', 'linear'), ('in_vivo', None)]:
        invalid = {**form, pair_prefix + '_' + bad_side + '_model': bad_value}
        if bad_value is None:
            del invalid[pair_prefix + '_' + bad_side + '_model']
        with pytest.raises(PlanningInputError) as caught:
            design_model_selection(invalid, prefix, 'approach2', default='exponential', pair_prefix=pair_prefix)
        assert caught.value.field_id == pair_prefix + '_' + bad_side + '_model'
    form[prefix + '_model'] = 'linear'
    assert design_model_selection(form, prefix, 'approach1', default='linear',
                                  pair_prefix=pair_prefix)[0] == 'approach1:linear'
    assert design_model_selection(form, prefix, 'approach3', default='exponential',
                                  pair_prefix=pair_prefix) == ('approach3', None)


def planning_settings():
    return dict(normalization='none', one_minus=False, reference_draws=8, random_seed=12345)


def planning_form(pair=PAIR, method='value_ratio'):
    return dict(ivivc_approach='approach2', ivivc_method=method,
                ivivc_in_vitro_model=pair.in_vitro_model, ivivc_in_vivo_model=pair.in_vivo_model)


@pytest.mark.parametrize('method', ['value_ratio', 'tau_ratio', 'observed_response_inverse'])
def test_planning_adapter_retains_the_core_mixed_pair_trajectories(method):
    vitro, vivo = sources()
    settings, grid = planning_settings(), np.linspace(3., 4., 5)
    actual = build_ivivc_reference(vitro, vivo, target(), planning_form(method=method), settings, grid)
    expected = reference_from_ivivc(actual.analysis, target(), selection=PAIR.key, method=method,
                                   n_samples=8, random_state=12345)
    assert actual.details['selection'] == PAIR.key
    assert actual.details['model_pair'] == asdict(PAIR)
    assert actual.reference.metadata['ivivc_calibration_model_pair'] == asdict(PAIR)
    np.testing.assert_array_equal(actual.reference.value_draws, expected.evaluate(grid))
    np.testing.assert_array_equal(actual.reference.central_curve, expected.evaluate_central(grid))
    np.testing.assert_array_equal(actual.reference.valid_draws, expected.valid_draws)
    assert actual.reference.metadata['prediction_input_uncertainty_propagated']
    assert not actual.reference.metadata['future_observation_variability_included']


def test_planning_row_minimum_uses_each_environments_selected_model():
    # Three rows suffice for the one-parameter vitro fit, but not the three-
    # parameter vivo model. A common/maximum parameter count is not appropriate.
    vitro = course(PAIR.in_vitro_model, time=[0., 4., 8.])
    vivo = course(PAIR.in_vivo_model)
    args = (vitro, vivo, target())
    actual = build_ivivc_reference(*args, planning_form(), planning_settings(), [3., 4.])
    assert actual.details['selection'] == PAIR.key
    reverse = Approach2ModelPair(PAIR.in_vivo_model, PAIR.in_vitro_model)
    with pytest.raises(PlanningInputError) as caught:
        build_ivivc_reference(*args, planning_form(reverse), planning_settings(), [3., 4.])
    assert caught.value.field_id == 'ivivc-calibration-file'
    # The larger model must also reject too few vivo rows, before attempting fit.
    with pytest.raises(PlanningInputError):
        build_ivivc_reference(vivo, vitro, target(), planning_form(), planning_settings(), [3., 4.])


def test_calibration_source_models_do_not_implicitly_select_the_ivivc_pair():
    form = dict(cal_model='exponential', cal_relationship='on', cal_evaluation_times='1,3',
                cal_in_vitro_model='exponential_normalized', cal_in_vivo_model='stretched_exponential')
    settings = _settings(form)
    assert settings['model_name'] == 'exponential'
    assert 'model_pair' not in settings
    form.update(cal_ivivc_in_vitro_model=PAIR.in_vitro_model,
                cal_ivivc_in_vivo_model=PAIR.in_vivo_model)
    settings = _settings(form)
    assert settings['model_name'] is None
    assert settings['selection'] == PAIR.key
    assert settings['model_pair'] == asdict(PAIR)
    json.dumps(settings, default=lambda array: array.tolist(), allow_nan=False)


def test_sparse_mixed_fit_failures_remain_in_simulation_denominator():
    vitro, vivo = sources()
    ref = ReferenceTrajectoryEnsemble(vivo.time, [vivo.value], [True])
    comparison = compare_calibration_designs(
        {'sparse': CalibrationDesign(in_vivo_times=[2.],
            in_vivo_observation_model=ObservationModel('constant_sd', .01, 1))},
        existing_in_vitro=vitro, in_vivo_reference=ref,
        assessment_options=dict(model_pair=PAIR, evaluation_times=GRID, **OPTIONS),
        n_simulations=2, random_state=4)
    outcome = comparison.results['sparse']
    assert outcome.n_simulations == 2
    assert not np.any(outcome.fit_success)
    assert outcome.failure_rate == 1.
    assert outcome.metadata['selection'] == PAIR.key
    assert outcome.metadata['model_pair'] == asdict(PAIR)
    for item in outcome.assessments:
        assert item.metadata['selection'] == PAIR.key
        assert item.metadata['model_pair'] == asdict(PAIR)
        assert 'fit' in item.errors


@pytest.fixture(scope='module')
def calibration_run():
    vitro = course(PAIR.in_vitro_model)
    form = dict(task='calibration', varied_environment='in_vivo', cal_approach='approach2',
        cal_model='stale-choice', cal_ivivc_in_vitro_model=PAIR.in_vitro_model,
        cal_ivivc_in_vivo_model=PAIR.in_vivo_model,
        cal_method='value_ratio', cal_relationship='on', cal_evaluation_times='1,3',
        cal_in_vitro_source='existing', cal_in_vitro_model=PAIR.in_vitro_model,
        cal_in_vivo_mode='prospective', cal_in_vivo_source='file',
        cal_in_vivo_model='exponential_normalized',
        cal_in_vivo_observation_kind='constant_sd', cal_in_vivo_observation_value='.01',
        cal_candidate_0_name='Plan', cal_candidate_0_in_vivo_kind='manual',
        cal_candidate_0_in_vivo_times='0,2,4,6,8', cal_candidate_0_in_vivo_replicates='2',
        reference_draws='4', n_simulations='2', cal_interval_draws='8', random_seed='3',
        cal_assess_target='on')
    return run_calibration_comparison(form, existing_in_vitro=vitro,
        in_vivo_source=course('exponential_normalized'), prediction=target())


def test_calibration_comparison_routes_the_pair_but_keeps_source_models_independent(calibration_run):
    run = calibration_run
    assert run.settings['model_pair'] == asdict(PAIR)
    assert run.source_fits['in_vivo'].model_name == 'exponential_normalized'
    outcome = run.comparison.results['Plan']
    assert np.all(outcome.fit_success)
    for item, vitro, vivo in zip(outcome.assessments, outcome.in_vitro_data, outcome.in_vivo_data):
        assert list(item.analysis.model_results) == [PAIR.key]
        assert item.prediction is not None
        # All simulated observations enter the actual per-environment fits.
        model = item.analysis[PAIR.key]
        np.testing.assert_array_equal(model.in_vitro_fit.response, vitro.value)
        np.testing.assert_array_equal(model.in_vivo_fit.response, vivo.value)
        assert model.in_vivo_fit.model_name == PAIR.in_vivo_model
        assert len(model.in_vivo_fit.parameter_vector) == 3


def test_mixed_recovery_reconstructs_both_curves_from_their_own_retained_models(calibration_run):
    run = calibration_run
    inspection = build_calibration_recovery(run)
    outcome = run.comparison.results['Plan']
    for side in ('in_vitro', 'in_vivo'):
        actual = inspection['candidates'][0]['sides'][side]
        assert actual['n_curves'] == outcome.n_simulations
        grid = np.asarray(inspection['environments'][side]['time'])
        profile = getattr(outcome.assessments[0].analysis[PAIR.key], side + '_fit')
        expected = get_model_spec(profile.model_name).model_function(grid, **profile.parameters)
        np.testing.assert_array_equal(actual['example']['curve'], expected)
    json.dumps(inspection, allow_nan=False)


def test_mixed_calibration_result_renders_retained_pair_and_finite_output(calibration_run):
    from jinja2 import Environment, FileSystemLoader, StrictUndefined
    presented = present_calibration_result(calibration_run)
    # Distinct data identities, not fixed explanatory sentences.
    settings = dict(presented['settings_rows'])
    assert PAIR.in_vitro_model in settings.values()
    assert PAIR.in_vivo_model in settings.values()
    template = Environment(loader=FileSystemLoader(Path(__file__).parents[1] / 'templates'),
                           autoescape=True, undefined=StrictUndefined)
    html = template.get_template('design/_calibration_results.html').render(**presented)
    assert PAIR.in_vitro_model in html and PAIR.in_vivo_model in html
    assert 'data-calibration-inspection' in html
