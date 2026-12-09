"""Combined-study contracts keep sampling resources and data roles explicit."""

import unittest

import numpy as np

from ivivc_core import Approach2ModelPair, ResolvedObservationUncertainty, TimeCourse
from study_design_core.calibration_simulation import CalibrationDesign
from study_design_core.combined import (
    CombinedEnvironment, CombinedStudyRequest, count_candidate_sampling,
)
from study_design_core.types import ObservationModel, ReferenceTrajectoryEnsemble


def history(times=(0., 4., 8.)):
    times = np.asarray(times, dtype=float)
    return TimeCourse(times, np.exp(-times / 10.), observation_uncertainty=
        ResolvedObservationUncertainty(
            np.linspace(.01, .03, len(times)), response_kind='mean',
            replicate_counts=np.arange(2, len(times) + 2)))


def reference():
    time = np.array([0., 4., 8., 12., 16., 20.])
    return ReferenceTrajectoryEnsemble(
        time, np.exp(-time[None, :] / 10.), [True], interpolation='linear',
        metadata={'model_name': 'exponential_normalized'})


def design(times=(), count=3, side='in_vivo'):
    settings = {side + '_times': times}
    if len(times):
        settings[side + '_observation_model'] = ObservationModel('constant_sd', .1, count)
    return CalibrationDesign(**settings)


def ivivc_options(**changes):
    options = dict(model_name='exponential_normalized', method='value_ratio',
                   evaluation_times=[1., 3.], n_samples=10, random_state=19)
    options.update(changes)
    return options


def count_values(counts):
    return (counts.existing_distinct_times, counts.proposed_measurement_times,
            counts.additional_distinct_times, counts.repeated_existing_times,
            counts.new_measurements, counts.total_distinct_times)


class CombinedStudyRequestTests(unittest.TestCase):
    def test_counts_distinguish_new_coordinates_from_new_measurements(self):
        old = history([0., 4., 4., 8.])
        cases = [
            (None, [0., 4., 8.], 2, (0, 3, 3, 0, 6, 3)),
            (old, [12., 16.], 3, (3, 2, 2, 0, 6, 5)),
            (old, [8., 12., 16.], 3, (3, 3, 2, 1, 9, 5)),
            (old, [4.], 5, (3, 1, 0, 1, 5, 3)),
            (old, [], 3, (3, 0, 0, 0, 0, 3)),
            (None, [], 3, (0, 0, 0, 0, 0, 0)),
            # A new baseline is an additional time even when other times exist.
            (history([4., 8.]), [0., 12.], 3, (2, 2, 2, 0, 6, 4)),
        ]
        for existing, proposed, count, expected in cases:
            with self.subTest(proposed=proposed, count=count, expected=expected):
                actual = count_candidate_sampling(design(proposed, count), existing_in_vivo=existing)
                self.assertEqual(count_values(actual['in_vivo']), expected)
                self.assertEqual(count_values(actual['in_vitro']), (0, 0, 0, 0, 0, 0))

    def test_replicate_changes_preserve_historical_mean_precision_and_counts(self):
        old = history([0., 4., 4., 8.])
        before = (old.time.copy(), old.value.copy(),
                  old.observation_uncertainty.sigma.copy(),
                  old.observation_uncertainty.replicate_counts.copy())
        environment = CombinedEnvironment(old, reference(), 'exponential_normalized')
        request = CombinedStudyRequest(
            {'one': design([8., 12.], 1), 'nine': design([8., 12.], 9)}, in_vivo=environment)
        counts = request.sampling_counts()
        self.assertEqual(count_values(counts['one']['in_vivo']), (3, 2, 1, 1, 2, 4))
        self.assertEqual(count_values(counts['nine']['in_vivo']), (3, 2, 1, 1, 18, 4))
        for actual, expected in zip((old.time, old.value, old.observation_uncertainty.sigma,
                                     old.observation_uncertainty.replicate_counts), before):
            np.testing.assert_array_equal(actual, expected)
        self.assertEqual(old.observation_uncertainty.response_kind, 'mean')

    def test_environment_counts_are_separate_and_reference_rows_are_not_history(self):
        candidate = CalibrationDesign(
            in_vitro_times=[4., 12.],
            in_vitro_observation_model=ObservationModel('constant_sd', .1, 2),
            in_vivo_times=[4., 12.],
            in_vivo_observation_model=ObservationModel('constant_sd', .2, 5))
        request = CombinedStudyRequest(
            {'both': candidate},
            in_vitro=CombinedEnvironment(history([0., 4.]), reference(), 'exponential'),
            in_vivo=CombinedEnvironment(reference=reference(), recovery_model_name='stretched_exponential'))
        counts = request.sampling_counts()['both']
        self.assertEqual(count_values(counts['in_vitro']), (2, 2, 1, 1, 4, 3))
        self.assertEqual(count_values(counts['in_vivo']), (0, 2, 2, 0, 10, 2))

    def test_historical_membership_uses_absolute_time_tolerance(self):
        for time, expected in ((5e-13, (1, 1, 0, 1, 3, 1)),
                               (2e-12, (1, 1, 1, 0, 3, 2))):
            with self.subTest(time=time):
                counts = count_candidate_sampling(design([time]), existing_in_vivo=history([0., 0.]))
                self.assertEqual(count_values(counts['in_vivo']), expected)

    def test_ambiguous_time_matches_are_rejected_without_rounding_data(self):
        with self.assertRaises(ValueError):
            count_candidate_sampling(design([4., 4. + 5e-13]))
        old = history([0., 1.5e-12])
        original = old.time.copy()
        with self.assertRaises(ValueError):
            count_candidate_sampling(design([.75e-12]), existing_in_vivo=old)
        np.testing.assert_array_equal(old.time, original)
        with self.assertRaises(ValueError):
            CombinedStudyRequest(
                {'first': design([4.]), 'second': design([4. + 5e-13])},
                in_vivo=CombinedEnvironment(reference=reference(), recovery_model_name='exponential'))

    def test_candidate_ids_survive_input_mapping_changes_and_equal_schedules(self):
        candidate = design([4., 12.])
        supplied = {'candidate-7': candidate, 'candidate-2': candidate}
        request = CombinedStudyRequest(supplied, in_vivo=CombinedEnvironment(
            reference=reference(), recovery_model_name='exponential'))
        supplied.clear()
        self.assertEqual(list(request.candidates), ['candidate-7', 'candidate-2'])
        self.assertIs(request.candidates['candidate-7'], candidate)
        self.assertIs(request.candidates['candidate-2'], candidate)
        self.assertEqual(set(request.sampling_counts()), {'candidate-7', 'candidate-2'})
        for key in ('', ' ', ' leading', 'trailing ', 1, None):
            with self.subTest(key=key), self.assertRaises((TypeError, ValueError)):
                CombinedStudyRequest({key: candidate}, in_vivo=request.in_vivo)

    def test_environment_requires_prepared_data_and_registered_recovery_model(self):
        invalid = [
            {'existing': []}, {'existing': TimeCourse([], [])},
            {'existing': TimeCourse([0.], [np.nan])},
            {'existing': TimeCourse([np.inf], [1.])},
            {'reference': history()},
        ]
        for settings in invalid:
            with self.subTest(settings=settings), self.assertRaises((TypeError, ValueError)):
                CombinedEnvironment(**settings)
        with self.assertRaises(KeyError):
            CombinedEnvironment(recovery_model_name='unknown_model')

    def test_request_requires_candidates_assessments_and_data_for_selected_sides(self):
        recovery = CombinedEnvironment(recovery_model_name='exponential')
        valid = CombinedEnvironment(reference=reference(), recovery_model_name='exponential')
        invalid = [
            dict(candidates={}, in_vivo=valid),
            dict(candidates={'x': object()}, in_vivo=valid),
            dict(candidates={'x': design([4.])}, in_vivo=CombinedEnvironment(reference=reference())),
            dict(candidates={'x': CalibrationDesign()}, in_vivo=recovery),
            dict(candidates={'x': design([4.])}, in_vivo=recovery),
            dict(candidates={'x': design([4.])}, in_vivo=valid,
                 in_vitro=CombinedEnvironment(recovery_model_name='exponential')),
            dict(candidates={'x': design([4.])}, in_vivo=valid, ivivc_options=ivivc_options()),
        ]
        for settings in invalid:
            with self.subTest(settings=settings), self.assertRaises((TypeError, ValueError)):
                CombinedStudyRequest(**settings)

    def test_proposed_times_require_reference_support_but_history_does_not(self):
        environment = CombinedEnvironment(history([-5., 0.]), reference(), 'exponential')
        CombinedStudyRequest({'valid': design([0., 20.])}, in_vivo=environment)
        for times in ([-1.], [21.]):
            with self.subTest(times=times), self.assertRaises(ValueError):
                CombinedStudyRequest({'outside': design(times)}, in_vivo=environment)

    def test_fixed_data_needs_no_reference_and_small_studies_reach_assessment(self):
        # These contracts describe the requested study; fitting failure belongs to the runner.
        old = history([0.])
        request = CombinedStudyRequest(
            {'baseline': CalibrationDesign()},
            in_vitro=CombinedEnvironment(existing=history()),
            in_vivo=CombinedEnvironment(existing=old, recovery_model_name='stretched_exponential'),
            ivivc_options=ivivc_options())
        self.assertEqual(request.sampling_counts()['baseline']['in_vivo'].new_measurements, 0)
        self.assertIs(request.in_vivo.existing, old)

    def test_source_recovery_and_ivivc_model_choices_remain_independent(self):
        source = reference()
        pair = Approach2ModelPair('exponential_normalized', 'stretched_exponential')
        options = dict(model_pair=pair, method='value_ratio', evaluation_times=[1., 3.], n_samples=10)
        request = CombinedStudyRequest(
            {'candidate': design([12., 16.])},
            in_vitro=CombinedEnvironment(existing=history(), recovery_model_name='exponential'),
            in_vivo=CombinedEnvironment(history(), source, 'exponential'), ivivc_options=options)
        self.assertIs(request.in_vivo.reference, source)
        self.assertEqual(source.metadata['model_name'], 'exponential_normalized')
        self.assertEqual(request.in_vivo.recovery_model_name, 'exponential')
        self.assertEqual(request.ivivc_options['model_pair'], pair)
        options['evaluation_times'][0] = 99.
        np.testing.assert_array_equal(request.ivivc_options['evaluation_times'], [1., 3.])

    def test_target_identity_is_checked_before_options_are_copied(self):
        vitro, vivo = history(), history()
        environments = dict(in_vitro=CombinedEnvironment(existing=vitro),
                            in_vivo=CombinedEnvironment(existing=vivo))
        for target in (vitro, vivo):
            with self.subTest(target=target), self.assertRaises(ValueError):
                CombinedStudyRequest({'fixed': CalibrationDesign()}, **environments,
                                     ivivc_options=ivivc_options(prediction=target))
        separate = TimeCourse(vitro.time, vitro.value)
        CombinedStudyRequest({'fixed': CalibrationDesign()}, **environments,
                             ivivc_options=ivivc_options(prediction=separate))

    def test_ivivc_options_keep_existing_method_and_preprocessing_validation(self):
        environments = dict(in_vitro=CombinedEnvironment(existing=history()),
                            in_vivo=CombinedEnvironment(existing=history()))
        changes = [dict(method='unknown_method'), dict(selected_normalizations=['min_max']),
                   dict(in_vitro=history())]
        for change in changes:
            with self.subTest(change=change), self.assertRaises((TypeError, ValueError)):
                CombinedStudyRequest({'fixed': CalibrationDesign()}, **environments,
                                     ivivc_options=ivivc_options(**change))

    def test_replicate_counts_accept_integral_values_but_not_boolean_flags(self):
        actual = count_candidate_sampling(design([4., 8.], 3.0))['in_vivo']
        self.assertEqual(actual.new_measurements, 6)
        for flag in (True, np.bool_(True)):
            with self.subTest(flag=flag), self.assertRaises((TypeError, ValueError)):
                count_candidate_sampling(design([4.], flag))


if __name__ == '__main__':
    unittest.main()
