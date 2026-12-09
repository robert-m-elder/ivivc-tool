"""Explicit replicate expansion preserves schedules and candidate provenance."""
from copy import deepcopy
import unittest

import numpy as np

from utilities.design_combined_candidates import expand_combined_candidates
from utilities.design_planning import PlanningInputError


SIDES = ('in_vitro', 'in_vivo')


def inputs(**changes):
    form = dict(combined_candidate_0_name='Schedule',
        combined_candidate_0_in_vitro_times='0,2,6',
        combined_candidate_0_in_vivo_times='0,4,8',
        combined_candidate_0_in_vitro_replicates='3',
        combined_candidate_0_in_vivo_replicates='3')
    form.update(changes)
    return form


def expand(form, *, candidate_sides=SIDES, prepared_sides=None):
    prepared_sides = candidate_sides if prepared_sides is None else prepared_sides
    settings = dict(candidate_sides=candidate_sides,
        varied_environment='both' if len(prepared_sides) == 2 else prepared_sides[0] if prepared_sides else 'none')
    canonical = {'cal_' + key[len('combined_'):]: value
                 for key, value in form.items() if key.startswith('combined_')}
    return expand_combined_candidates(form, canonical, settings)


def allocations(manifest):
    return [tuple(item['replicate_counts'].values()) for item in manifest['variants'].values()]


class CombinedCandidateExpansion(unittest.TestCase):
    def test_single_counts_keep_existing_identity_and_inactive_choices_stay_unused(self):
        form = inputs(combined_candidate_0_in_vivo_replicates='3.0',
            combined_candidate_0_in_vitro_replicates='inactive invalid',
            combined_candidate_0_in_vitro_times='inactive invalid',
            combined_candidate_0_replicate_combinations='inactive invalid')
        rows, manifest = expand(form, candidate_sides=('in_vivo',))
        self.assertEqual([row['name'] for row in rows], ['Schedule'])
        self.assertEqual(rows[0]['sides']['in_vivo']['replicates'], 3)
        np.testing.assert_array_equal(rows[0]['sides']['in_vivo']['times'], [0., 4., 8.])
        self.assertEqual(allocations(manifest), [(3,)])
        self.assertFalse(manifest['variants']['Schedule']['is_sweep'])
        fixed, fixed_manifest = expand(form, candidate_sides=())
        self.assertEqual(fixed[0]['sides'], {})
        self.assertEqual(allocations(fixed_manifest), [()])

    def test_corresponding_counts_preserve_order_broadcast_singletons_and_keep_arrays_independent(self):
        form = inputs(combined_candidate_0_in_vitro_replicates='4, 2',
                      combined_candidate_0_in_vivo_replicates='3\t5')
        before = deepcopy(form)
        rows, manifest = expand(form)
        self.assertEqual(allocations(manifest), [(4, 3), (2, 5)])
        self.assertEqual([row['index'] for row in rows], [0, 0])
        self.assertEqual(len({row['variant_id'] for row in rows}), 2)
        self.assertEqual(form, before)
        rows[0]['sides']['in_vitro']['times'][0] = 99.
        self.assertEqual(rows[1]['sides']['in_vitro']['times'][0], 0.)
        _, singleton = expand(dict(form, combined_candidate_0_in_vivo_replicates='7'))
        self.assertEqual(allocations(singleton), [(4, 7), (2, 7)])
        reversed_rows, reversed_manifest = expand(dict(form,
            combined_candidate_0_in_vitro_replicates='2,4', combined_candidate_0_in_vivo_replicates='5,3'))
        self.assertEqual(set(row['variant_id'] for row in reversed_rows),
                         set(item['variant_id'] for item in manifest['variants'].values()))
        self.assertEqual(set(reversed_manifest['variants']), set(manifest['variants']))

    def test_all_combinations_are_explicit_and_do_not_cross_different_named_rows(self):
        form = inputs(combined_candidate_0_in_vitro_replicates='2 4',
            combined_candidate_0_in_vivo_replicates='3,5,7',
            combined_candidate_0_replicate_combinations='all',
            combined_candidate_1_name='Separate schedule',
            combined_candidate_1_in_vitro_times='0,1,6', combined_candidate_1_in_vivo_times='0,2,8')
        rows, manifest = expand(form)
        self.assertEqual(allocations(manifest), [(2, 3), (2, 5), (2, 7), (4, 3), (4, 5), (4, 7), (3, 3)])
        self.assertEqual(manifest['specification_count'], 2)
        self.assertEqual(manifest['candidate_count'], 7)
        self.assertEqual([row['variant_count'] for row in manifest['specifications']], [6, 1])
        self.assertEqual(rows[-1]['name'], 'Separate schedule')
        for row in rows[:-1]:
            np.testing.assert_array_equal(row['sides']['in_vitro']['times'], [0., 2., 6.])
            np.testing.assert_array_equal(row['sides']['in_vivo']['times'], [0., 4., 8.])
        with self.assertRaises(PlanningInputError) as caught:
            expand(dict(form, combined_candidate_0_replicate_combinations='corresponding'))
        self.assertEqual(caught.exception.field_id, 'combined_candidate_0_replicate_combinations')

    def test_preview_and_full_manifest_match_without_parsing_companion_schedule_or_sources(self):
        form = inputs(combined_candidate_0_in_vitro_replicates='2,4',
            combined_candidate_0_in_vivo_replicates='3,5',
            combined_candidate_0_replicate_combinations='all',
            combined_candidate_0_in_vivo_kind='generated',
            combined_candidate_0_in_vivo_number_of_times='3')
        _, full_manifest = expand(form)
        preview_rows, preview_manifest = expand(dict(form,
            combined_candidate_0_in_vitro_times='inactive invalid',
            combined_in_vitro_model='inactive invalid',
            combined_in_vitro_source='inactive invalid'), prepared_sides=('in_vivo',))
        self.assertEqual(preview_manifest, full_manifest)
        self.assertEqual(len(preview_rows), 4)
        self.assertTrue(all(set(row['sides']) == {'in_vivo'} for row in preview_rows))
        self.assertEqual([row['sides']['in_vivo']['replicates'] for row in preview_rows], [3, 5, 3, 5])

    def test_invalid_replicate_choices_and_irrelevant_policy_have_focused_validation(self):
        for text in ('', '0', '-1', '2.5', 'nan', 'inf', '101', '1_0', '3 3.0', '1,2,3,4,5,6,7'):
            with self.subTest(text=text), self.assertRaises(PlanningInputError) as caught:
                expand(inputs(combined_candidate_0_in_vivo_replicates=text))
            self.assertEqual(caught.exception.field_id, 'combined_candidate_0_in_vivo_replicates')
        with self.assertRaises(PlanningInputError) as caught:
            expand(inputs(combined_candidate_0_in_vitro_replicates='2,4',
                combined_candidate_0_in_vivo_replicates='3,5',
                combined_candidate_0_replicate_combinations='invalid'))
        self.assertEqual(caught.exception.field_id, 'combined_candidate_0_replicate_combinations')
        rows, manifest = expand(inputs(combined_candidate_0_in_vivo_replicates='3,5',
            combined_candidate_0_replicate_combinations='inactive invalid'))
        self.assertEqual(len(rows), 2)
        self.assertEqual(manifest['specifications'][0]['combination_mode'], 'corresponding')

    def test_no_additions_cannot_sweep_counts_and_expansion_cannot_exceed_24_or_collide(self):
        with self.assertRaises(PlanningInputError) as caught:
            expand(inputs(combined_in_vivo_mode='additions',
                combined_candidate_0_in_vivo_times='', combined_candidate_0_in_vivo_replicates='2,4'))
        self.assertEqual(caught.exception.field_id, 'combined_candidate_0_in_vivo_replicates')
        form = inputs()
        for index in range(6):
            form.update({f'combined_candidate_{index}_name': f'Schedule {index}',
                         f'combined_candidate_{index}_in_vivo_times': '0,4,8',
                         f'combined_candidate_{index}_in_vivo_replicates': '1,2,3,4'})
        rows, manifest = expand(form, candidate_sides=('in_vivo',))
        self.assertEqual(len(rows), 24)
        self.assertEqual(manifest['candidate_count'], 24)
        with self.assertRaises(PlanningInputError) as caught:
            expand(dict(form, combined_candidate_5_in_vivo_replicates='1,2,3,4,5'),
                   candidate_sides=('in_vivo',))
        self.assertEqual(caught.exception.field_id, 'combined-candidates')
        collision = inputs(combined_candidate_0_in_vivo_replicates='2,4')
        expanded, _ = expand(collision, candidate_sides=('in_vivo',))
        collision.update(combined_candidate_1_name=expanded[0]['name'],
                         combined_candidate_1_in_vivo_times='0,4,8')
        with self.assertRaises(PlanningInputError) as caught:
            expand(collision, candidate_sides=('in_vivo',))
        self.assertEqual(caught.exception.field_id, 'combined_candidate_1_name')
