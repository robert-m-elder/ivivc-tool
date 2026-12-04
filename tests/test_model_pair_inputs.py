"""Browser selections stay explicit, ordered, canonical and recoverable."""

from importlib.util import find_spec
from html.parser import HTMLParser
import io
import unittest
from unittest.mock import patch

from utilities.model_pair_inputs import parse_model_selections


SAME = 'approach2:exponential_normalized'
MIXED = 'approach2:exponential_normalized|stretched_exponential'
REVERSE = 'approach2:stretched_exponential|exponential_normalized'


class Form(dict):
    """The getlist interface keeps pure form parsing independent of Flask."""
    def getlist(self, name):
        value = self.get(name, [])
        return list(value) if isinstance(value, (list, tuple)) else [value]


class ModelPairInputTests(unittest.TestCase):
    def test_checkbox_only_pair_only_and_combined_select_exactly_the_listed_pairs(self):
        cases = [
            ({'models': [SAME]}, [SAME]),
            ({'approach2_in_vitro_model': ['exponential_normalized'],
              'approach2_in_vivo_model': ['stretched_exponential']}, [MIXED]),
            ({'models': [SAME], 'approach2_in_vitro_model': ['exponential_normalized', 'stretched_exponential'],
              'approach2_in_vivo_model': ['stretched_exponential', 'exponential_normalized']},
             [SAME, MIXED, REVERSE]),
        ]
        for fields, expected in cases:
            with self.subTest(fields=fields):
                result = parse_model_selections(Form(approaches=['approach2'], **fields))
                self.assertEqual(result['selected_models'], expected)
                self.assertEqual([pair['key'] for pair in result['approach2_pair_preview']], expected)
                self.assertEqual(result['errors'], [])

    def test_duplicates_are_nonblocking_and_aliases_keep_legacy_identity(self):
        result = parse_model_selections(Form(
            approaches=['approach2'], models=[SAME, SAME + '|exponential_normalized'],
            approach2_in_vitro_model=['exponential_normalized'] * 3,
            approach2_in_vivo_model=['exponential_normalized', 'stretched_exponential', 'stretched_exponential'],
        ))
        self.assertEqual(result['selected_models'], [SAME, MIXED])
        self.assertEqual(result['errors'], [])
        self.assertTrue(result['approach2_pair_rows'][0]['duplicate_message'])
        self.assertFalse(result['approach2_pair_rows'][1]['duplicate_message'])
        self.assertTrue(result['approach2_pair_rows'][2]['duplicate_message'])
        self.assertEqual(result['checkbox_selected_models'], [SAME, SAME])

    def test_identical_row_and_variant_mixing_are_valid_without_checkbox(self):
        result = parse_model_selections(Form(
            approaches=['approach2'],
            approach2_in_vitro_model=['exponential_normalized', 'exponential'],
            approach2_in_vivo_model=['exponential_normalized', 'exponential_normalized'],
        ))
        self.assertEqual(result['selected_models'], [SAME, 'approach2:exponential|exponential_normalized'])
        self.assertEqual(result['errors'], [])
        preview = result['approach2_pair_preview'][1]
        self.assertEqual((preview['in_vitro_label'], preview['in_vivo_label']),
                         ('Exponential', 'Exponential (Normalized)'))

    def test_incomplete_and_mismatched_rows_preserve_values_and_target_each_missing_field(self):
        cases = [
            ([''], [''], ['approach2-pair-1-in-vitro', 'approach2-pair-1-in-vivo']),
            (['exponential'], [], ['approach2-pair-1-in-vivo']),
            ([], ['exponential'], ['approach2-pair-1-in-vitro']),
            (['exponential', 'stretched_exponential'], ['exponential'], ['approach2-pair-2-in-vivo']),
        ]
        for vitro, vivo, targets in cases:
            with self.subTest(vitro=vitro, vivo=vivo):
                result = parse_model_selections(Form(approaches=['approach2'],
                    approach2_in_vitro_model=vitro, approach2_in_vivo_model=vivo))
                self.assertEqual([error['field_id'] for error in result['errors']], targets)
                self.assertEqual(len(result['approach2_pair_rows']), max(len(vitro), len(vivo)))
                self.assertEqual([row['in_vitro_model'] for row in result['approach2_pair_rows']],
                                 vitro + [''] * (len(vivo) - len(vitro)))

    def test_unavailable_identifiers_and_embedded_pair_tokens_are_rejected_per_environment(self):
        for invalid in ('unknown_model', 'power', 'exponential|stretched_exponential',
                        'exponential:extra', ' exponential'):
            for field, suffix in (('approach2_in_vitro_model', 'in-vitro'),
                                  ('approach2_in_vivo_model', 'in-vivo')):
                with self.subTest(invalid=invalid, field=field):
                    fields = dict(approaches=['approach2'], approach2_in_vitro_model=['exponential'],
                                  approach2_in_vivo_model=['exponential'])
                    fields[field] = [invalid]
                    result = parse_model_selections(Form(fields))
                    self.assertEqual([error['field_id'] for error in result['errors']],
                                     ['approach2-pair-1-' + suffix])
                    self.assertEqual(result['selected_models'], [])
                    self.assertEqual(result['approach2_pair_preview'], [])

    def test_disabled_approaches_contribute_no_models_or_row_errors_but_keep_state(self):
        result = parse_model_selections(Form(
            approaches=['approach1'], models=['approach1:linear', SAME],
            approach2_in_vitro_model=['unknown'], approach2_in_vivo_model=[''],
        ))
        self.assertEqual(result['selected_models'], ['approach1:linear'])
        self.assertEqual(result['errors'], [])
        self.assertEqual(result['approach2_pair_preview'], [])
        self.assertEqual(result['checkbox_selected_models'], ['approach1:linear', SAME])
        self.assertEqual(result['approach2_pair_rows'][0]['in_vitro_model'], 'unknown')
        self.assertEqual(result['approach2_pair_rows'][0]['in_vivo_model'], '')

    def test_each_enabled_parametric_approach_requires_its_own_selection(self):
        for fields, target in (({'models': ['approach1:linear']}, 'approach2-models'),
                               ({'models': [SAME]}, 'approach1-models')):
            result = parse_model_selections(Form(approaches=['approach1', 'approach2'], **fields))
            self.assertEqual([error['field_id'] for error in result['errors']], [target])
        self.assertEqual(parse_model_selections(Form(approaches=['approach3']))['errors'], [])
        self.assertEqual(parse_model_selections(Form())['errors'][0]['field_id'], 'approaches-group')

    def test_invalid_checkbox_keys_and_unknown_approaches_are_rejected(self):
        for value in ('approach2:power', 'approach2:unknown', 'approach2:a|b|c', 'unknown:model'):
            result = parse_model_selections(Form(approaches=['approach2'], models=[value]))
            self.assertTrue(result['errors'])
            self.assertEqual(result['selected_models'], [])
        self.assertEqual(parse_model_selections(Form(approaches=['unknown']))['selected_approaches'], [])

    def test_direct_pair_tokens_restore_as_rows_without_cloning_existing_rows(self):
        for has_row in (False, True):
            fields = dict(approaches=['approach2'], models=[MIXED, SAME + '|exponential_normalized'])
            if has_row:
                fields.update(approach2_in_vitro_model=['exponential_normalized'],
                              approach2_in_vivo_model=['stretched_exponential'])
            result = parse_model_selections(Form(fields))
            self.assertEqual(result['selected_models'], [SAME, MIXED])
            self.assertEqual(result['checkbox_selected_models'], [SAME])
            self.assertEqual(len(result['approach2_pair_rows']), 1)
            self.assertEqual(result['errors'], [])


APP_AVAILABLE = all(find_spec(name) is not None for name in ('flask', 'plotly', 'uncertainties', 'jinja2'))


class ParsedControls(HTMLParser):
    def __init__(self, html):
        super().__init__()
        self.selected, self.checked, self.errors, self.select_id = {}, [], set(), None
        self.feed(html)

    def handle_starttag(self, tag, attributes):
        attrs = dict(attributes)
        if attrs.get('aria-invalid') == 'true':
            self.errors.add(attrs.get('id'))
        if tag == 'select':
            self.select_id = attrs.get('id')
        if tag == 'option' and 'selected' in attrs:
            self.selected[self.select_id] = attrs.get('value')
        if tag == 'input' and attrs.get('name') == 'models' and 'checked' in attrs:
            self.checked.append(attrs.get('value'))

    def handle_endtag(self, tag):
        if tag == 'select':
            self.select_id = None


@unittest.skipUnless(APP_AVAILABLE, 'requires the declared full application dependencies')
class ModelPairInputRouteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import app
        cls.module = app
        app.app.config.update(TESTING=True)

    def post(self, **changes):
        values = dict(file=(io.BytesIO(b't1,y1,t2,y2\n0,1,0,1\n1,.8,2,.8\n2,.6,4,.6\n'), 'fit.csv'),
                      approaches=['approach2'], metrics=['rmse'], interpolation=['none'], cv_scheme='none')
        values.update(changes)
        return self.module.app.test_client().post('/', data=values, content_type='multipart/form-data')

    def assert_selections_reach_engine(self, expected, **changes):
        class ReachedEngine(Exception):
            pass
        with (patch.object(self.module, 'create_initial_plotly', return_value={}),
              patch.object(self.module, 'create_interpolation_plotly', return_value={}),
              patch.object(self.module, 'create_value_interpolation_plotly', return_value={}),
              patch.object(self.module, 'process_data', side_effect=ReachedEngine) as fit):
            with self.assertRaises(ReachedEngine):
                self.post(**changes)
            self.assertEqual(fit.call_args.args[1], expected)

    def test_checkbox_pair_only_combined_and_duplicate_requests_reach_engine_canonically(self):
        self.assert_selections_reach_engine([SAME], models=[SAME])
        self.assert_selections_reach_engine([MIXED], approach2_in_vitro_model=['exponential_normalized'],
                                           approach2_in_vivo_model=['stretched_exponential'])
        self.assert_selections_reach_engine([SAME, MIXED], models=[SAME],
            approach2_in_vitro_model=['exponential_normalized', 'exponential_normalized'],
            approach2_in_vivo_model=['exponential_normalized', 'stretched_exponential'])

    def test_invalid_or_incomplete_rows_block_engine_and_restore_values(self):
        with patch.object(self.module, 'process_data') as fit:
            response = self.post(models=[SAME], approach2_in_vitro_model=['exponential_normalized', 'unknown'],
                                 approach2_in_vivo_model=['stretched_exponential'])
        self.assertEqual(response.status_code, 400)
        fit.assert_not_called()
        controls = ParsedControls(response.get_data(as_text=True))
        self.assertIn(SAME, controls.checked)
        self.assertEqual(controls.selected['approach2-pair-1-in-vitro'], 'exponential_normalized')
        self.assertEqual(controls.selected['approach2-pair-1-in-vivo'], 'stretched_exponential')
        self.assertEqual(controls.selected['approach2-pair-2-in-vitro'], 'unknown')
        self.assertTrue({'approach2-pair-2-in-vitro', 'approach2-pair-2-in-vivo'} <= controls.errors)

    def test_unrelated_validation_errors_restore_complete_pairs_and_identical_alias_checkbox(self):
        for change in ({'file': (io.BytesIO(b''), '')}, {'grid_search_num_points': 'invalid'}):
            with self.subTest(change=change):
                response = self.post(models=[SAME + '|exponential_normalized'],
                    approach2_in_vitro_model=['exponential_normalized'],
                    approach2_in_vivo_model=['stretched_exponential'], **change)
                self.assertEqual(response.status_code, 400)
                controls = ParsedControls(response.get_data(as_text=True))
                self.assertIn(SAME, controls.checked)
                self.assertEqual(controls.selected['approach2-pair-1-in-vivo'], 'stretched_exponential')

    def test_disabled_approach_two_does_not_reach_engine_and_other_approaches_still_require_models(self):
        self.assert_selections_reach_engine(['approach1:linear'], approaches=['approach1'],
            models=['approach1:linear', SAME], approach2_in_vitro_model=['unknown'], approach2_in_vivo_model=[''])
        with patch.object(self.module, 'process_data') as fit:
            response = self.post(approaches=['approach1', 'approach2'],
                approach2_in_vitro_model=['exponential_normalized'], approach2_in_vivo_model=['stretched_exponential'])
        self.assertEqual(response.status_code, 400)
        fit.assert_not_called()
        self.assertIn('Select at least one model for Approach 1.', response.get_data(as_text=True))


if __name__ == '__main__':
    unittest.main()
