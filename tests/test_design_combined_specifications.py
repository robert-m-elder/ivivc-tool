"""Systematic count specifications remain explicit before source preparation."""
from copy import deepcopy
from itertools import product
import unittest

from utilities.design_combined_candidates import discover_generated_sides
from utilities.design_planning import PlanningInputError
from test_design_combined_candidates import SIDES, expand, inputs


def sweep(**changes):
    form = dict(combined_sweep_enabled='on',
                combined_sweep_number_of_times='3,4,6',
                combined_sweep_replicates='1,2,3')
    form.update(changes)
    return form


def coordinates(manifest):
    return [tuple((entry['number_of_times'], entry['replicates'])
                  for entry in variant['allocation'].values())
            for variant in manifest['variants'].values()]


class CombinedSystematicSpecifications(unittest.TestCase):
    def test_matched_cartesian_counts_apply_together_and_preserve_order_and_identity(self):
        form = sweep(combined_sweep_number_of_times='6,3,4', combined_sweep_replicates='2 1 3',
                     combined_sweep_in_vitro_number_of_times='inactive invalid')
        before = deepcopy(form)
        rows, manifest = expand(form)
        expected = [(value, value) for value in product((6, 3, 4), (2, 1, 3))]
        self.assertEqual(coordinates(manifest), expected)
        self.assertEqual(manifest['candidate_count'], 9)
        self.assertEqual(manifest['specification_count'], 1)
        self.assertEqual(manifest['named_candidate_count'], 0)
        self.assertEqual(manifest['named_specification_count'], 0)
        self.assertEqual(manifest['systematic_candidate_count'], 9)
        self.assertEqual(form, before)
        for row, variant in zip(rows, manifest['variants'].values()):
            self.assertEqual(row['index'], -1)
            self.assertEqual(variant['origin'], 'systematic')
            self.assertEqual(variant['sweep_mode'], 'matched')
            self.assertEqual(variant['sweep_id'], 'systematic')
            self.assertEqual(variant['shared_coordinates'], variant['allocation']['in_vivo'])
            for side in SIDES:
                self.assertEqual(row['sides'][side], dict(kind='generated',
                    **variant['allocation'][side], field='combined_sweep_'))
        reordered, reordered_manifest = expand(sweep())
        self.assertEqual({row['variant_id'] for row in rows},
                         {row['variant_id'] for row in reordered})
        self.assertEqual(set(manifest['variants']), set(reordered_manifest['variants']))
        self.assertEqual(discover_generated_sides(form, SIDES), SIDES)

    def test_one_environment_sweep_generates_held_companion_and_ignores_fixed_fields(self):
        for side, held in (('in_vitro', 'in_vivo'), ('in_vivo', 'in_vitro')):
            with self.subTest(side=side):
                form = sweep(combined_sweep_mode=side, **{
                    f'combined_sweep_{held}_number_of_times': '7',
                    f'combined_sweep_{held}_replicates': '4',
                    f'combined_sweep_{side}_replicates': 'inactive invalid'})
                rows, manifest = expand(form)
                self.assertEqual(len(rows), 9)
                self.assertEqual(discover_generated_sides(form, SIDES), SIDES)
                for row, variant in zip(rows, manifest['variants'].values()):
                    self.assertEqual(variant['allocation'][held], dict(number_of_times=7, replicates=4))
                    self.assertEqual(row['sides'][held]['kind'], 'generated')
                    self.assertIsNone(variant['shared_coordinates'])
                form[f'combined_sweep_{held}_replicates'] = 'inactive invalid'
                fixed_rows, fixed = expand(form, candidate_sides=(side,))
                self.assertEqual(len(fixed_rows), 9)
                self.assertTrue(all(set(v['allocation']) == {side} for v in fixed['variants'].values()))
                self.assertEqual(discover_generated_sides(form, (side,)), (side,))
                with self.assertRaises(PlanningInputError) as caught:
                    expand(dict(form, **{f'combined_sweep_{held}_replicates': '2,4'}))
                self.assertEqual(caught.exception.field_id, f'combined_sweep_{held}_replicates')

    def test_independent_expansion_has_36_or_81_explicit_combinations(self):
        for reps, count in (('1,3', 36), ('1,2,3', 81)):
            with self.subTest(count=count):
                form = sweep(combined_sweep_mode='independent',
                    combined_sweep_number_of_times='inactive invalid',
                    combined_sweep_replicates='inactive invalid',
                    combined_sweep_in_vitro_number_of_times='3,4,6',
                    combined_sweep_in_vivo_number_of_times='2,5,7',
                    combined_sweep_in_vitro_replicates=reps,
                    combined_sweep_in_vivo_replicates=reps)
                rows, manifest = expand(form)
                expected = list(product(product((3, 4, 6), map(int, reps.split(','))),
                                        product((2, 5, 7), map(int, reps.split(',')))))
                self.assertEqual(coordinates(manifest), expected)
                self.assertEqual(len(rows), count)
                self.assertEqual(len({row['variant_id'] for row in rows}), count)
                self.assertTrue(all(v['shared_coordinates'] is None for v in manifest['variants'].values()))

    def test_named_and_systematic_designs_keep_separate_provenance_and_preview_identity(self):
        form = dict(inputs(combined_candidate_0_in_vivo_kind='generated',
                           combined_candidate_0_in_vivo_number_of_times='3'),
                    **sweep(combined_sweep_number_of_times='3', combined_sweep_replicates='3'))
        rows, manifest = expand(form)
        self.assertEqual(manifest['candidate_count'], 2)
        self.assertEqual(manifest['specification_count'], 2)
        self.assertEqual(manifest['named_specification_count'], 1)
        self.assertEqual(manifest['systematic_candidate_count'], 1)
        self.assertEqual(manifest['named_candidate_count'], 1)
        self.assertEqual([v['origin'] for v in manifest['variants'].values()], ['systematic', 'named'])
        named = manifest['variants']['Schedule']
        self.assertEqual(named['variant_id'], 'c0_vitro3_vivo3')
        self.assertEqual(named['allocation'], {'in_vitro': dict(number_of_times=None, replicates=3),
                                               'in_vivo': dict(number_of_times=3, replicates=3)})
        self.assertIsNone(named['sweep_id'])
        self.assertIsNone(named['sweep_mode'])
        preview_rows, preview = expand(dict(form, combined_candidate_0_in_vitro_times='unparsed'),
                                       prepared_sides=('in_vivo',))
        self.assertEqual(preview, manifest)
        self.assertEqual([r['variant_id'] for r in preview_rows], [r['variant_id'] for r in rows])
        with self.assertRaises(PlanningInputError) as caught:
            expand(dict(form, combined_candidate_0_name=rows[0]['name']))
        self.assertEqual(caught.exception.field_id, 'combined_candidate_0_name')

    def test_total_candidate_cap_includes_named_designs_and_keeps_named_row_limit(self):
        ten = ','.join(map(str, range(1, 11)))
        form = sweep(combined_sweep_number_of_times=ten, combined_sweep_replicates=ten)
        rows, manifest = expand(form)
        self.assertEqual(len(rows), 100)
        self.assertEqual(manifest['candidate_count'], 100)
        for invalid in (dict(form, **inputs()),
                        dict(form, combined_sweep_replicates=ten + ',11')):
            with self.subTest(invalid=invalid), self.assertRaises(PlanningInputError) as caught:
                expand(invalid)
            self.assertEqual(caught.exception.field_id, 'combined-candidates')
        with self.assertRaises(PlanningInputError) as caught:
            expand(sweep(combined_candidate_6_name='Too many named rows'))
        self.assertEqual(caught.exception.field_id, 'calibration-candidates')

    def test_validation_uses_only_active_fields_and_requires_an_available_candidate_path(self):
        for suffix, invalid_values in (
                ('number_of_times', ('', '0', '-1', '2.5', 'nan', '31', '3,3.0', '1_0')),
                ('replicates', ('', '0', '-1', '2.5', 'inf', '21', '100', '3 3e0', '1_0'))):
            for value in invalid_values:
                with self.subTest(field=suffix, value=value), self.assertRaises(PlanningInputError) as caught:
                    expand(sweep(**{'combined_sweep_' + suffix: value}))
                self.assertEqual(caught.exception.field_id, 'combined_sweep_' + suffix)
        for mode, sides in (('unknown', SIDES), ('in_vitro', ('in_vivo',)), ('matched', ())):
            with self.subTest(mode=mode, sides=sides), self.assertRaises(PlanningInputError) as caught:
                expand(sweep(combined_sweep_mode=mode), candidate_sides=sides)
            self.assertEqual(caught.exception.field_id, 'combined_sweep_mode')
        legacy = inputs(combined_sweep_mode='inactive invalid', combined_sweep_replicates='inactive invalid')
        self.assertEqual(expand(legacy)[1]['systematic_candidate_count'], 0)
        self.assertEqual(discover_generated_sides(legacy, SIDES), ())
        legacy['combined_candidate_0_in_vivo_kind'] = 'generated'
        self.assertEqual(discover_generated_sides(legacy, SIDES), ('in_vivo',))
        matched_one, _ = expand(sweep(), candidate_sides=('in_vivo',))
        self.assertEqual(len(matched_one), 9)
        with self.assertRaises(PlanningInputError) as caught:
            expand({})
        self.assertEqual(caught.exception.field_id, 'combined-candidates')
