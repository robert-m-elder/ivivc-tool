"""Active Combined IVIVC choices are explicit, including reference generation."""
from copy import deepcopy
import unittest

from utilities.design_calibration import _settings as calibration_settings
from utilities.design_combined import combined_input_settings
from utilities.design_planning import PlanningInputError
from test_design_calibration import settings as calibration_form
from test_design_combined import form, ivivc_form
from test_design_combined_generation import generated_form
from test_design_combined_references import source_form


class CombinedAnalysisChoices(unittest.TestCase):
    def assert_rejected_choice(self, values, field, *, generation_only=False):
        with self.assertRaises(PlanningInputError) as caught:
            combined_input_settings(values, generation_only=generation_only)
        self.assertEqual(caught.exception.field_id, field)

    def test_assessment_requires_present_and_nonblank_choices_only_when_applicable(self):
        for suffix in ('approach', 'method', 'interpolation'):
            for empty in (None, ''):
                values = ivivc_form(combined_approach='approach1', combined_model='linear',
                                    combined_method='time_mapping')
                field = 'combined_' + suffix
                if empty is None:
                    values.pop(field)
                else:
                    values[field] = empty
                with self.subTest(field=field, empty=empty):
                    self.assert_rejected_choice(values, field)
        values = ivivc_form(combined_interpolation='unused invalid value')
        before = deepcopy(values)
        self.assertTrue(combined_input_settings(values)['assess_ivivc'])
        self.assertEqual(values, before)

    def test_invalid_or_incompatible_choices_are_not_replaced_by_defaults(self):
        for change, field in ((dict(combined_approach='unknown'), 'combined_approach'),
                              (dict(combined_method='time_mapping'), 'combined_method'),
                              (dict(combined_approach='approach1', combined_method='time_mapping',
                                    combined_interpolation='unknown'), 'combined_interpolation')):
            with self.subTest(change=change):
                self.assert_rejected_choice(ivivc_form(**change), field)

    def test_reference_building_requires_its_own_choices_in_calculation_and_generation(self):
        for suffix in ('approach', 'method', 'interpolation'):
            for empty in (None, ''):
                values = source_form('ivivc', combined_reference_ivivc_approach='approach1',
                    combined_reference_ivivc_method='time_mapping', combined_reference_ivivc_model='linear',
                    combined_candidate_0_in_vivo_kind='generated', combined_candidate_0_in_vivo_number_of_times='3')
                field = 'combined_reference_ivivc_' + suffix
                if empty is None:
                    values.pop(field)
                else:
                    values[field] = empty
                for preview in (False, True):
                    with self.subTest(field=field, empty=empty, preview=preview):
                        self.assert_rejected_choice(values, field, generation_only=preview)
        values = source_form('ivivc', combined_reference_ivivc_approach='approach3',
                             combined_reference_ivivc_method='value_scaling')
        values.pop('combined_reference_ivivc_interpolation')
        self.assertEqual(combined_input_settings(values)['sources']['in_vivo'], 'ivivc')

    def test_unused_choices_do_not_block_recovery_or_ordinary_generation(self):
        invalid = dict(combined_approach='', combined_method='', combined_interpolation='',
                       combined_reference_ivivc_approach='', combined_reference_ivivc_method='',
                       combined_reference_ivivc_interpolation='')
        self.assertFalse(combined_input_settings(form(**invalid))['assess_ivivc'])
        choices = combined_input_settings(generated_form(combined_ivivc='on', **invalid), generation_only=True)
        self.assertFalse(choices['assess_ivivc'])
        values = generated_form(combined_ivivc='on', combined_in_vivo_source='ivivc',
            combined_recover_in_vitro='on', combined_in_vitro_mode='prospective',
            combined_in_vitro_source='file', combined_candidate_0_in_vitro_kind='generated',
            combined_candidate_0_in_vivo_kind='manual', **invalid)
        self.assertEqual(combined_input_settings(values, generation_only=True)['active_sides'], ('in_vitro',))

    def test_legacy_calibration_keeps_its_existing_defaults(self):
        values = calibration_form()
        for key in ('cal_approach', 'cal_method', 'cal_interpolation'):
            values.pop(key, None)
        chosen = calibration_settings(values)
        self.assertEqual((chosen['approach_id'], chosen['method'], chosen['interpolation']),
                         ('approach2', 'value_ratio', 'none'))
        values.update(cal_approach='approach1', cal_model='linear')
        chosen = calibration_settings(values)
        self.assertEqual((chosen['method'], chosen['interpolation']), ('time_mapping', 'default'))


if __name__ == '__main__':
    unittest.main()
