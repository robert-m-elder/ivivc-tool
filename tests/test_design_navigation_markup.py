"""Render the production shell to check form ownership and reachable navigation.

These checks complement the JS DOM fixtures; native submission, sticky geometry,
and assistive-technology announcements still need the browser smoke checks.
"""
from html.parser import HTMLParser
from pathlib import Path
import unittest

from utilities.design_uploads import DATASETS
from utilities.design_planning import model_options
from utilities.design_reference_sources import reference_options
from utilities.design_calibration import calibration_options

try:
    from jinja2 import Environment, FileSystemLoader, StrictUndefined
except ImportError:
    Environment = None


class ShellElements(HTMLParser):
    def __init__(self):
        super().__init__()
        self.elements = []
        self.stack = []

    def handle_starttag(self, tag, attributes):
        attributes = dict(attributes)
        self.elements.append((tag, attributes, tuple(self.stack)))
        if tag not in {'area', 'base', 'br', 'col', 'embed', 'hr', 'img', 'input',
                       'link', 'meta', 'param', 'source', 'track', 'wbr'}:
            self.stack.append((tag, attributes))

    def handle_endtag(self, tag):
        for index in range(len(self.stack) - 1, -1, -1):
            if self.stack[index][0] == tag:
                del self.stack[index:]
                break


@unittest.skipIf(Environment is None, 'Jinja is supplied by the Flask environment.')
class DesignNavigationMarkup(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pages = []
        for prefix in ('', '/tools/design'):
            environment = Environment(
                loader=FileSystemLoader(Path(__file__).parents[1] / 'templates'),
                autoescape=True, undefined=StrictUndefined,
            )
            routes = dict(calculate_comparison='/calculate',
                          inspect_data='/data/inspect', preview_data='/data/preview',
                          generate_candidates='/candidates/generate')
            def url_for(endpoint, filename=None, prefix=prefix):
                return prefix + ('/static/' + filename if endpoint == 'static' else routes[endpoint])
            environment.globals['url_for'] = url_for
            for task in ('study', 'calibration', 'combined'):
                page = ShellElements()
                page.feed(environment.get_template('design/index.html').render(
                    settings=dict(task=task, reference_source='measured', varied_environment='in_vivo',
                                  n_simulations=2, random_seed=123),
                    datasets=DATASETS, planning_models=model_options(),
                    reference_options=reference_options(), cal_options=calibration_options(),
                ))
                cls.pages.append((prefix, task, page))

    def test_hidden_task_selector_retains_its_form_owner_and_task_branches(self):
        for prefix, task, page in self.pages:
            with self.subTest(prefix=prefix, task=task):
                _, control, ancestors = next(row for row in page.elements if row[1].get('id') == 'task')
                self.assertTrue(any('hidden' in attrs for _, attrs in ancestors))
                self.assertEqual((control['name'], control['form']), ('task', 'design-setup-form'))
                self.assertNotIn('disabled', control)
                options = [attrs for tag, attrs, parents in page.elements if tag == 'option'
                           and any(attrs.get('id') == 'task' for _, attrs in parents)]
                self.assertEqual({option['value'] for option in options}, {'study', 'calibration', 'combined'})
                self.assertEqual([option['value'] for option in options if 'selected' in option], [task])
                _, task_label, _ = next(row for row in page.elements if row[1].get('id') == 'design-navigation-task')
                self.assertEqual('hidden' in task_label, task == 'combined')
                groups = [attrs for _, attrs, _ in page.elements if 'data-design-task' in attrs]
                self.assertEqual({attrs['data-design-task'] for attrs in groups if 'hidden' not in attrs}, {task})

    def test_all_combined_model_roles_start_with_a_selectable_blank_choice(self):
        from ivivc_core import iter_model_specs

        response_models = {spec.key for spec in iter_model_specs('approach2')}
        source_models = {model['id'] for model in model_options()}
        mapping_models = {model['id'] for model in reference_options()['models']}
        expected = {'combined_model': mapping_models,
                    'combined_reference_ivivc_model': mapping_models,
                    'combined_reference_scaling_model': source_models}
        for side in ('in_vitro', 'in_vivo'):
            expected.update({
                f'combined_{side}_model': source_models,
                f'combined_{side}_recovery_model': source_models,
                f'combined_ivivc_{side}_model': response_models,
                f'combined_reference_ivivc_{side}_model': response_models,
            })
        for prefix, task, page in self.pages:
            by_id = {attrs['id']: attrs for _, attrs, _ in page.elements if 'id' in attrs}
            for identifier, models in expected.items():
                with self.subTest(prefix=prefix, task=task, control=identifier):
                    control = by_id[identifier]
                    self.assertEqual(control['name'], identifier)
                    self.assertIn('required', control)
                    self.assertTrue(any(tag == 'label' and attrs.get('for') == identifier
                                        for tag, attrs, _ in page.elements))
                    self.assertEqual(by_id[identifier + '-error']['data-error-for'], identifier)
                    options = [attrs for tag, attrs, parents in page.elements if tag == 'option'
                               and any(attrs.get('id') == identifier for _, attrs in parents)]
                    self.assertEqual(options[0]['value'], '')
                    self.assertNotIn('disabled', options[0])
                    self.assertNotIn('hidden', options[0])
                    self.assertEqual({option['value'] for option in options}, models | {''})
                    self.assertEqual([option['value'] for option in options if 'selected' in option], [''])

    def test_combined_analysis_choices_are_blank_while_legacy_controls_keep_their_defaults(self):
        for prefix, task, page in self.pages:
            by_id = {attrs['id']: attrs for _, attrs, _ in page.elements if 'id' in attrs}
            for control_prefix in ('combined_', 'combined_reference_ivivc_'):
                for kind in ('approach', 'method', 'interpolation'):
                    identifier = control_prefix + kind
                    with self.subTest(prefix=prefix, task=task, field=identifier):
                        control = by_id[identifier]
                        self.assertIn('required', control)
                        self.assertEqual(control['data-explicit-analysis-choice'], kind)
                        self.assertEqual(control['name'], identifier)
                        options = [attrs for tag, attrs, parents in page.elements if tag == 'option'
                                   and any(attrs.get('id') == identifier for _, attrs in parents)]
                        self.assertEqual(options[0]['value'], '')
                        self.assertNotIn('disabled', options[0])
                        self.assertNotIn('hidden', options[0])
                        self.assertEqual([option['value'] for option in options if 'selected' in option], [''])
                        self.assertEqual(by_id[identifier + '-error']['data-error-for'], identifier)
            for control_prefix in ('cal_', 'ivivc_'):
                for kind, expected in (('approach', 'approach2'), ('method', 'value_ratio'), ('interpolation', 'default')):
                    identifier = control_prefix + kind
                    options = [attrs for tag, attrs, parents in page.elements if tag == 'option'
                               and any(attrs.get('id') == identifier for _, attrs in parents)]
                    self.assertNotIn('data-explicit-analysis-choice', by_id[identifier])
                    self.assertEqual([option['value'] for option in options if 'selected' in option], [expected])

    def test_ivivc_pairs_use_registered_response_models_and_distinct_accessible_fields(self):
        from ivivc_core import iter_model_specs

        expected = {model.key for model in iter_model_specs('approach2')}
        for prefix, task, page in self.pages:
            by_id = {attrs['id']: (tag, attrs) for tag, attrs, _ in page.elements if 'id' in attrs}
            for model_prefix in ('ivivc', 'cal_ivivc'):
                for side in ('in_vitro', 'in_vivo'):
                    identifier = model_prefix + '_' + side + '_model'
                    with self.subTest(prefix=prefix, task=task, control=identifier):
                        tag, field = by_id[identifier]
                        self.assertEqual(tag, 'select')
                        self.assertEqual(field['name'], identifier)
                        self.assertTrue(any(tag == 'label' and attrs.get('for') == identifier
                                            for tag, attrs, _ in page.elements))
                        self.assertEqual(by_id[identifier + '-error'][1]['data-error-for'], identifier)
                        for help_id in field['aria-describedby'].split():
                            self.assertIn(help_id, by_id)
                        options = [attrs for tag, attrs, ancestors in page.elements
                                   if tag == 'option' and any(parent.get('id') == identifier
                                                              for _, parent in ancestors)]
                        self.assertEqual({option['value'] for option in options}, expected)
                        self.assertEqual([option['value'] for option in options if 'selected' in option],
                                         ['exponential'])
            # Existing source-model controls remain separate from IVIVC controls.
            for side in ('in_vitro', 'in_vivo'):
                self.assertIn('cal_' + side + '_model', by_id)
            for identifier in ('ivivc_model', 'cal_model'):
                self.assertIn('disabled', by_id[identifier][1])

    def test_completed_study_defaults_to_updating_a_separate_prior(self):
        for prefix, task, page in self.pages:
            with self.subTest(prefix=prefix, task=task):
                defaults = [attrs['value'] for tag, attrs, ancestors in page.elements
                            if tag == 'option' and 'selected' in attrs
                            and any(parent.get('id') == 'measured_adaptive_mode'
                                    for _, parent in ancestors)]
                self.assertEqual(defaults, ['refit_completed'])

    def test_calculate_has_one_form_owner_and_remains_outside_hidden_views(self):
        for prefix, task, page in self.pages:
            with self.subTest(prefix=prefix, task=task):
                forms = [attrs for tag, attrs, _ in page.elements if tag == 'form']
                self.assertEqual(len(forms), 1)
                self.assertEqual(forms[0]['action'], prefix + '/calculate')
                self.assertEqual(forms[0]['method'], 'post')
                buttons = [(attrs, ancestors) for tag, attrs, ancestors in page.elements
                           if attrs.get('id') == 'calculate-comparison']
                self.assertEqual(len(buttons), 1)
                button, ancestors = buttons[0]
                self.assertEqual(button['form'], forms[0]['id'])
                self.assertEqual(button['type'], 'submit')
                self.assertNotIn('formaction', button)
                self.assertNotIn('name', button)
                self.assertFalse(any(tag == 'form' for tag, _ in ancestors))
                self.assertFalse(any('hidden' in attrs for _, attrs in ancestors))

    def test_section_buttons_reach_unique_focusable_headings_for_the_selected_task(self):
        for prefix, task, page in self.pages:
            with self.subTest(prefix=prefix, task=task):
                by_id = {attrs['id']: (tag, attrs) for tag, attrs, _ in page.elements if 'id' in attrs}
                self.assertEqual(len(by_id), sum('id' in attrs for _, attrs, _ in page.elements))
                visible = []
                for tag, attrs, _ in page.elements:
                    if 'data-design-section' not in attrs:
                        continue
                    self.assertEqual(tag, 'button')
                    self.assertEqual(attrs['type'], 'button')
                    target_tag, target = by_id[attrs['data-design-section']]
                    self.assertIn(target_tag, ('h2', 'h3'))
                    self.assertEqual(target['tabindex'], '-1')
                    if 'hidden' not in attrs:
                        visible.append(attrs['data-section-task'])
                self.assertIn(task, visible)
                self.assertEqual(by_id['design-section-select'][0], 'select')
                self.assertNotIn('name', by_id['design-section-select'][1])
                for _, attrs, _ in page.elements:
                    if 'data-design-view' in attrs:
                        self.assertIn(attrs['aria-controls'], by_id)

    def test_feedback_is_outside_the_busy_form_and_hidden_views(self):
        for prefix, task, page in self.pages:
            with self.subTest(prefix=prefix, task=task):
                for identifier in ('design-comparison-status', 'design-operation-feedback',
                                   'design-request-status'):
                    _, attrs, ancestors = next(row for row in page.elements if row[1].get('id') == identifier)
                    self.assertEqual(attrs['role'], 'status')
                    self.assertEqual(attrs['aria-live'], 'polite')
                    self.assertFalse(any(tag == 'form' for tag, _ in ancestors))
                    self.assertFalse(any('hidden' in item and item.get('id') != 'design-navigation-feedback'
                                         for _, item in ancestors))

    def test_both_first_time_modes_are_available(self):
        for prefix, task, page in self.pages:
            with self.subTest(prefix=prefix, task=task):
                options = [attrs for tag, attrs, ancestors in page.elements if tag == 'option'
                           and any(item.get('id') == 'first_time_mode' for _, item in ancestors)]
                self.assertEqual({attrs['value'] for attrs in options}, {'specified', 'latest_completed'})

    def test_each_preview_toggle_controls_its_own_initially_hidden_preview(self):
        for prefix, task, page in self.pages:
            with self.subTest(prefix=prefix, task=task):
                by_id = {attrs['id']: (tag, attrs, ancestors) for tag, attrs, ancestors in page.elements if 'id' in attrs}
                toggles = [row for row in page.elements if 'data-import-preview-toggle' in row[1]]
                self.assertTrue(toggles)
                for tag, attrs, ancestors in toggles:
                    self.assertEqual(tag, 'button')
                    self.assertEqual(attrs['type'], 'button')
                    self.assertEqual(attrs['aria-expanded'], 'false')
                    self.assertIn('hidden', attrs)
                    _, target, target_ancestors = by_id[attrs['aria-controls']]
                    self.assertIn('data-import-preview', target)
                    self.assertIn('hidden', target)
                    dataset = next(item['data-design-dataset'] for _, item in ancestors if 'data-design-dataset' in item)
                    target_dataset = next(item['data-design-dataset'] for _, item in target_ancestors if 'data-design-dataset' in item)
                    self.assertEqual(dataset, target_dataset)
                for _, attrs, ancestors in page.elements:
                    if 'data-import-stale' in attrs:
                        self.assertFalse(any('data-import-preview' in item for _, item in ancestors))


if __name__ == '__main__':
    unittest.main()
