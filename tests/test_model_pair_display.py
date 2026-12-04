"""Result labels preserve component roles without inventing a pair model."""

import re
import unittest

from models import approaches, models
from utilities.model_display import describe_model_selection


class ModelPairDisplayTests(unittest.TestCase):
    def test_same_model_and_explicit_same_pair_keep_the_legacy_display(self):
        legacy = describe_model_selection('approach2:exponential_normalized', models)
        explicit = describe_model_selection(
            'approach2:exponential_normalized|exponential_normalized', models,
        )
        self.assertEqual(explicit, legacy)
        self.assertEqual(legacy['label'], models['exponential_normalized']['display_name'])
        self.assertEqual(legacy['dom_id'], 'exponential-normalized')
        self.assertEqual(legacy['token'], 'exponential_normalized')
        self.assertEqual(legacy['model_name'], 'exponential_normalized')
        self.assertEqual(legacy['equation'], models['exponential_normalized']['latex_equation'])
        self.assertFalse(legacy['is_mixed'])

    def test_mixed_pair_labels_and_equations_follow_the_environment(self):
        display = describe_model_selection(
            'approach2:exponential|stretched_exponential', models,
        )
        self.assertEqual(display['label'],
                         'In vitro: Exponential · In vivo: Stretched Exponential')
        self.assertTrue(display['is_mixed'])
        self.assertIsNone(display['model_name'])
        self.assertIsNone(display['equation'])
        for environment, model_name in (('in_vitro', 'exponential'),
                                        ('in_vivo', 'stretched_exponential')):
            self.assertEqual(display[environment]['model_name'], model_name)
            self.assertEqual(display[environment]['label'], models[model_name]['display_name'])
            self.assertEqual(display[environment]['equation'], models[model_name]['latex_equation'])

    def test_pair_reversal_reverses_components_and_has_a_distinct_target(self):
        forward = describe_model_selection('approach2:exponential|stretched_exponential', models)
        reverse = describe_model_selection('approach2:stretched_exponential|exponential', models)
        self.assertEqual(forward['in_vitro'], reverse['in_vivo'])
        self.assertEqual(forward['in_vivo'], reverse['in_vitro'])
        self.assertNotEqual(forward['label'], reverse['label'])
        self.assertNotEqual(forward['dom_id'], reverse['dom_id'])

    def test_all_registered_ordered_pairs_have_unique_safe_stable_dom_targets(self):
        seen = set()
        names = approaches['approach2']['models']
        for vitro in names:
            for vivo in names:
                key = f'approach2:{vitro}|{vivo}'
                display = describe_model_selection(key, models)
                self.assertRegex(display['dom_id'], r'^[A-Za-z0-9_-]+$')
                self.assertNotIn(display['dom_id'], seen, key)
                seen.add(display['dom_id'])
                self.assertEqual(display, describe_model_selection(key, models))
        self.assertEqual(len(seen), len(names) ** 2)

    def test_identity_does_not_depend_on_display_names_or_lossy_slugging(self):
        registry = {name: {'display_name': 'Same label'} for name in ('a_b', 'a-b', 'a', 'b')}
        selections = ('approach2:a_b|a', 'approach2:a-b|a',
                      'approach2:a|a_b', 'approach2:a|a-b', 'approach2:a_b')
        targets = {describe_model_selection(key, registry)['dom_id'] for key in selections}
        self.assertEqual(len(targets), len(selections))

    def test_unknown_and_malformed_results_still_have_error_labels(self):
        unknown = describe_model_selection('approach2:unknown|exponential', models)
        self.assertEqual(unknown['in_vitro']['label'], 'unknown')
        self.assertEqual(unknown['in_vitro']['equation'], '')
        for key in ('approach2:a|b|c', 'approach2:|exponential', 'approach2:', 'unknown'):
            with self.subTest(key=key):
                display = describe_model_selection(key, models)
                self.assertEqual(display['key'], key)
                self.assertIsNone(display['in_vitro'])
                self.assertTrue(re.fullmatch(r'[A-Za-z0-9_-]+', display['dom_id']))

    def test_approach1_and_direct_mapping_do_not_acquire_pair_components(self):
        direct = describe_model_selection('approach1:linear_zero_intercept', models)
        self.assertEqual(direct['model_name'], 'linear_zero_intercept')
        self.assertEqual(direct['dom_id'], 'linear-zero-intercept')
        self.assertEqual(direct['equation'], models['linear_zero_intercept']['latex_equation'])
        self.assertIsNone(direct['in_vitro'])
        self.assertIsNone(direct['in_vivo'])
        mapping = describe_model_selection('approach3', models)
        self.assertIsNone(mapping['model_name'])
        self.assertFalse(mapping['is_mixed'])


if __name__ == '__main__':
    unittest.main()
