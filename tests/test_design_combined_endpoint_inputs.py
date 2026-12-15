"""Combined endpoint controls reuse reporting validation without simulations."""
import unittest
from pathlib import Path

from utilities.design_combined import _canonical_form, _settings, combined_input_settings
from utilities.design_planning import PlanningInputError

try:
    from jinja2 import Environment, FileSystemLoader, StrictUndefined
except ImportError:
    Environment = None


def settings(*, generation_only=False, **fields):
    form = dict(task='combined', combined_recover_in_vivo='on')
    form.update(fields)
    choices = combined_input_settings(form, generation_only=generation_only)
    return _settings(form, _canonical_form(form, choices), choices)


class CombinedEndpointInputs(unittest.TestCase):
    def test_default_and_explicit_empty_selections_are_distinct(self):
        defaults = settings()
        self.assertEqual([row['value'] for row in defaults['recovery_endpoints']], [50., 90.])
        self.assertEqual(defaults['recovery_baselines'], {'in_vivo': 0.})
        empty = settings(combined_recovery_endpoints_present='1',
                         combined_in_vivo_baseline_time='unused')
        self.assertEqual(empty['recovery_endpoints'], [])
        self.assertEqual(empty['recovery_baselines'], {})

    def test_one_selection_uses_separate_environment_baselines(self):
        result = settings(combined_recover_in_vitro='on',
                          combined_in_vitro_baseline_time='2', combined_in_vivo_baseline_time='3',
                          combined_recovery_endpoints_present='1', combined_recovery_t90='on',
                          combined_recovery_tx_custom='25, 90, 25, 75')
        self.assertEqual([row['value'] for row in result['recovery_endpoints']], [90., 25., 75.])
        self.assertTrue(all(row['kind'] == 'relative_decrease' for row in result['recovery_endpoints']))
        self.assertEqual(result['recovery_baselines'], {'in_vitro': 2., 'in_vivo': 3.})

    def test_fixed_recovery_retains_its_baseline_without_sampling_constraints(self):
        result = settings(combined_in_vivo_mode='fixed', combined_in_vivo_source='none',
                          combined_in_vivo_baseline_time='4')
        self.assertEqual(result['recovery_baselines'], {'in_vivo': 4.})
        self.assertNotIn('sampling', result)

    def test_other_task_and_absolute_fields_cannot_change_combined_endpoints(self):
        result = settings(recovery_tx_custom='bad', recovery_t50='off',
                          recovery_endpoints_present='1',
                          combined_recovery_absolute_thresholds='invalid',
                          combined_recovery_absolute_direction='invalid',
                          combined_in_vitro_baseline_time='invalid')
        self.assertEqual([row['value'] for row in result['recovery_endpoints']], [50., 90.])
        self.assertEqual(result['recovery_baselines'], {'in_vivo': 0.})

    def test_validation_points_to_combined_controls(self):
        for field, value in (
                ('combined_recovery_tx_custom', '0'), ('combined_recovery_tx_custom', '100'),
                ('combined_recovery_tx_custom', 'nan'), ('combined_recovery_tx_custom', '25,'),
                ('combined_recovery_tx_custom', ',25'),
                ('combined_recovery_tx_custom', ','.join(str(value) for value in range(1, 22))),
                ('combined_in_vivo_baseline_time', '-1'),
                ('combined_in_vivo_baseline_time', 'nan')):
            with self.subTest(field=field, value=value):
                with self.assertRaises(PlanningInputError) as caught:
                    settings(**{field: value})
                self.assertEqual(caught.exception.field_id, field)
        self.assertEqual(len(settings(combined_recovery_tx_custom=','.join(['50'] * 25))[
            'recovery_endpoints']), 2)

    def test_inactive_recovery_and_generation_ignore_reporting_settings(self):
        invalid_reporting = dict(combined_recovery_tx_custom='bad',
                                 combined_in_vivo_baseline_time='bad')
        ivivc = settings(combined_recover_in_vivo='off', combined_ivivc='on',
                         combined_approach='approach2', combined_method='value_ratio',
                         combined_relationship='on', combined_evaluation_times='1,3',
                         **invalid_reporting)
        generation = settings(generation_only=True,
                              combined_candidate_0_name='Generated',
                              combined_candidate_0_in_vivo_kind='generated', **invalid_reporting)
        for result in (ivivc, generation):
            self.assertEqual(result['recovery_endpoints'], [])
            self.assertEqual(result['recovery_baselines'], {})


@unittest.skipIf(Environment is None, 'Jinja is supplied by the Flask environment.')
class CombinedEndpointMarkup(unittest.TestCase):
    def test_endpoint_controls_and_baselines_have_one_accessible_owner(self):
        from test_design_navigation_markup import ShellElements
        from utilities.design_calibration import calibration_options
        from utilities.design_planning import model_options
        from utilities.design_uploads import DATASETS

        environment = Environment(loader=FileSystemLoader(Path(__file__).parents[1] / 'templates'),
                                  autoescape=True, undefined=StrictUndefined)
        environment.globals['url_for'] = lambda endpoint, **values: '/' + endpoint
        template = environment.get_template('design/_combined_inputs.html').module
        page = ShellElements()
        page.feed(template.combined_assessments(model_options(), calibration_options(), DATASETS)
                  + template.combined_candidates(100))
        for identifier in ('combined_recovery_t50', 'combined_recovery_t90',
                           'combined_recovery_tx_custom', 'combined_in_vitro_baseline_time',
                           'combined_in_vivo_baseline_time'):
            matches = [(attrs, ancestors) for _, attrs, ancestors in page.elements
                       if attrs.get('id') == identifier]
            self.assertEqual(len(matches), 1, identifier)
            attrs, ancestors = matches[0]
            self.assertEqual(attrs['name'], identifier)
            self.assertTrue(any(tag == 'label' and row.get('for') == identifier
                                for tag, row, _ in page.elements))
            if identifier.endswith('baseline_time'):
                self.assertTrue(any('data-combined-time-options' in parent
                                    for _, parent in ancestors))
                self.assertFalse(any('data-combined-sampling-controls' in parent
                                     for _, parent in ancestors))
            else:
                self.assertTrue(any(tag == 'details' and 'data-combined-recovery-endpoints' in parent
                                    and 'open' not in parent for tag, parent in ancestors))
        for identifier in ('combined_recovery_t50', 'combined_recovery_t90'):
            attrs = next(attrs for _, attrs, _ in page.elements if attrs.get('id') == identifier)
            self.assertIn('checked', attrs)
        endpoint_status, = [(tag, attrs, ancestors) for tag, attrs, ancestors in page.elements
                            if attrs.get('data-calculation-summary') == 'combined-endpoints']
        self.assertEqual(endpoint_status[0], 'span')
        self.assertIn('design-option-summary', endpoint_status[1].get('class', '').split())
        self.assertNotIn('name', endpoint_status[1])
        self.assertTrue(any(tag == 'summary' and attrs.get('id') == 'combined-recovery-endpoints-heading'
                            for tag, attrs in endpoint_status[2]))
        time_statuses = [(tag, attrs, ancestors) for tag, attrs, ancestors in page.elements
                         if 'data-combined-time-summary' in attrs]
        self.assertEqual({attrs['data-combined-time-summary'] for _, attrs, _ in time_statuses},
                         {'in_vitro', 'in_vivo'})
        self.assertEqual(len(time_statuses), 2)
        for tag, attrs, ancestors in time_statuses:
            self.assertEqual(tag, 'span')
            self.assertNotIn('name', attrs)
            self.assertTrue(any(parent_tag == 'summary' for parent_tag, _ in ancestors))
            self.assertTrue(any(parent.get('data-combined-time-options') == attrs['data-combined-time-summary']
                                for _, parent in ancestors))


if __name__ == '__main__':
    unittest.main()
