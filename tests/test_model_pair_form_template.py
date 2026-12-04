"""Render the real editor with validated/restored form state, without Flask."""

from collections import Counter
from html.parser import HTMLParser
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
import unittest

from metrics import metrics
from models import approaches, models
from preprocessing import preprocessing_options
from utilities.descriptions import (
    GRID_SEARCH_DESCRIPTION_HTML, METRIC_DESCRIPTIONS, MODAL_HELP,
    PREPROCESSING_DESCRIPTIONS, TOOL_PURPOSE_HTML,
)
from utilities.model_pair_inputs import parse_model_selections


ROOT = Path(__file__).resolve().parents[1]
JINJA_AVAILABLE = find_spec('jinja2') is not None


class Form(dict):
    def getlist(self, key):
        value = super().get(key, [])
        return value if isinstance(value, list) else [value]

    def get(self, key, default=None):
        values = self.getlist(key)
        return values[0] if values else default


def render_form(values=None, method='POST'):
    """Used by editor tests and the standalone, non-analysis UI preview."""
    from jinja2 import Environment, FileSystemLoader
    form = Form(values or {})
    state = parse_model_selections(form)
    errors = state.pop('errors') if method == 'POST' else []
    context = dict(
        models=models, approaches=approaches, metrics=metrics,
        preprocessing_options=preprocessing_options,
        preprocessing_descriptions=PREPROCESSING_DESCRIPTIONS,
        metric_descriptions=METRIC_DESCRIPTIONS, metric_description_rows=[],
        grid_search_description_html=GRID_SEARCH_DESCRIPTION_HTML,
        tool_purpose_html=TOOL_PURPOSE_HTML, modal_help=MODAL_HELP,
        default_grid_search_num_points=200, default_grid_search_param_min='-1000000',
        default_grid_search_param_max='1000000', default_grid_search_random_state='12345',
        form_errors=errors, error_field_ids={error['field_id'] for error in errors},
        request=SimpleNamespace(method=method, form=form), app_info={},
        url_for=lambda endpoint, **kwargs: '/static/' + kwargs['filename'] if endpoint == 'static' else '/' + endpoint,
        **state,
    )
    environment = Environment(loader=FileSystemLoader(ROOT / 'templates'), autoescape=True)
    return environment.get_template('index.html').render(**context)


class FormElements(HTMLParser):
    def __init__(self, html):
        super().__init__()
        self.ids, self.inputs, self.selects, self.labels = [], [], {}, []
        self.elements = {}
        self.active_select = None
        self.feed(html)

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if attrs.get('id'):
            self.ids.append(attrs['id'])
            self.elements[attrs['id']] = attrs
        if tag == 'input':
            self.inputs.append(attrs)
        if tag == 'label' and attrs.get('for'):
            self.labels.append(attrs['for'])
        if tag == 'select':
            self.active_select = attrs['id']
            self.selects[attrs['id']] = {'attrs': attrs, 'options': []}
        if tag == 'option' and self.active_select:
            self.selects[self.active_select]['options'].append(attrs)

    def handle_endtag(self, tag):
        if tag == 'select':
            self.active_select = None


@unittest.skipUnless(JINJA_AVAILABLE, 'requires the declared Jinja2 dependency')
class ModelPairFormTemplateTests(unittest.TestCase):
    def test_same_model_matrix_and_complete_pair_preview_are_preserved(self):
        html = render_form({
            'approaches': ['approach2'],
            'models': ['approach2:exponential_normalized|exponential_normalized'],
            'approach2_in_vitro_model': ['exponential', 'exponential_normalized'],
            'approach2_in_vivo_model': ['stretched_exponential', 'exponential_normalized'],
        })
        parsed = FormElements(html)
        self.assertTrue(all(count == 1 for count in Counter(parsed.ids).values()))
        matrix = [item for item in parsed.inputs
                  if item.get('name') == 'models' and item.get('value', '').startswith('approach2:')]
        self.assertEqual({item['value'] for item in matrix},
                         {'approach2:' + name for name in approaches['approach2']['models']})
        self.assertEqual([item['value'] for item in matrix if 'checked' in item],
                         ['approach2:exponential_normalized'])
        self.assertNotIn('open', parsed.elements['approach2-additional-pairs'])
        self.assertIn('This pair is already selected and will be evaluated once.', html)
        self.assertIn('1 additional pair', html)
        self.assertIn('1 duplicate row', html)
        self.assertIn('data-pair-key="approach2:exponential_normalized"', html)
        self.assertIn('data-pair-key="approach2:exponential|stretched_exponential"', html)
        for side in ('in-vitro', 'in-vivo'):
            control_id = 'approach2-pair-1-' + side
            self.assertIn(control_id, parsed.labels)
            options = parsed.selects[control_id]['options']
            self.assertEqual({option['value'] for option in options if option['value']},
                             set(approaches['approach2']['models']))
            self.assertTrue(all(option.get('data-model-label') for option in options if option['value']))

    def test_row_validation_restores_values_opens_editor_and_targets_each_environment(self):
        unknown = '<invalid-model>'
        html = render_form({
            'approaches': ['approach2'], 'models': ['approach2:exponential'],
            'approach2_in_vitro_model': [unknown], 'approach2_in_vivo_model': [''],
        })
        parsed = FormElements(html)
        self.assertIn('open', parsed.elements['approach2-additional-pairs'])
        self.assertNotIn('<invalid-model>', html)
        self.assertIn('&lt;invalid-model&gt; (unavailable)', html)
        for side in ('in-vitro', 'in-vivo'):
            control_id = 'approach2-pair-1-' + side
            control = parsed.selects[control_id]['attrs']
            self.assertEqual(control['aria-invalid'], 'true')
            self.assertIn(control_id + '-error', control['aria-describedby'].split())
            self.assertIn(control_id + '-error', parsed.ids)
            self.assertIn('href="#' + control_id + '"', html)
        invalid = [option for option in parsed.selects['approach2-pair-1-in-vitro']['options']
                   if 'selected' in option]
        self.assertEqual(invalid[0]['value'], unknown)
        self.assertIn('data-invalid-model', invalid[0])
        self.assertNotIn(unknown, [option['value'] for option in parsed.selects['approach2-pair-template-in-vitro']['options']])
        self.assertIn('1 row needs attention', html)

    def test_empty_model_groups_have_focusable_described_error_targets(self):
        html = render_form({'approaches': ['approach1', 'approach2']})
        parsed = FormElements(html)
        for approach in ('approach1', 'approach2'):
            group_id = approach + '-models'
            self.assertEqual(parsed.elements[group_id]['tabindex'], '-1')
            self.assertEqual(parsed.elements[group_id]['aria-invalid'], 'true')
            self.assertEqual(parsed.elements[group_id]['aria-describedby'], group_id + '-error')
            self.assertIn(group_id + '-error', parsed.ids)
            self.assertIn('href="#' + group_id + '"', html)

    def test_disabled_approach_retains_rows_but_excludes_them_from_the_preview(self):
        html = render_form({
            'approaches': ['approach3'], 'models': ['approach2:exponential'],
            'approach2_in_vitro_model': ['exponential_normalized'],
            'approach2_in_vivo_model': ['stretched_exponential'],
        })
        parsed = FormElements(html)
        for side in ('in-vitro', 'in-vivo'):
            self.assertIn('disabled', parsed.selects['approach2-pair-1-' + side]['attrs'])
        self.assertIn('disabled', parsed.elements['add-approach2-pair'])
        self.assertNotIn('data-pair-key=', html)
        self.assertIn('Selections are retained for re-enabling it.', html)
        self.assertIn('· inactive', html)
        self.assertNotIn('aria-invalid="true"', html)


if __name__ == '__main__':
    unittest.main()
