"""Combined model-based reference controls reuse their single accessible fields."""
from pathlib import Path
import unittest

from utilities.design_planning import model_options
from utilities.design_reference_sources import reference_options
from utilities.design_uploads import DATASETS
from test_design_navigation_markup import ShellElements

try:
    from jinja2 import Environment, FileSystemLoader, StrictUndefined
except ImportError:
    Environment = None


@unittest.skipIf(Environment is None, 'Template checks require Jinja2.')
class CombinedModelReferenceMarkup(unittest.TestCase):
    def test_reference_model_and_optional_extrapolation_have_one_form_owner(self):
        environment = Environment(loader=FileSystemLoader(Path(__file__).parents[1] / 'templates'),
                                  autoescape=True, undefined=StrictUndefined)
        environment.globals['url_for'] = lambda endpoint, **values: '/' + endpoint
        template = environment.get_template('design/_combined_inputs.html').module
        page = ShellElements()
        page.feed(template.combined_data(model_options(), DATASETS, reference_options()))
        for side in ('in_vitro', 'in_vivo'):
            prefix = 'combined_' + side + '_'
            for suffix in ('model', 'allow_extrapolation'):
                identifier = prefix + suffix
                controls = [(tag, attrs, ancestors) for tag, attrs, ancestors in page.elements
                            if attrs.get('id') == identifier]
                self.assertEqual(len(controls), 1)
                _, control, ancestors = controls[0]
                self.assertEqual(control['name'], identifier)
                self.assertTrue(any(attrs.get('data-combined-source-controls') == side
                                    for _, attrs in ancestors))
                self.assertTrue(any(tag == 'label' and attrs.get('for') == identifier
                                    for tag, attrs, _ in page.elements))
                self.assertTrue(any(attrs.get('data-error-for') == identifier
                                    for _, attrs, _ in page.elements))
                if suffix == 'allow_extrapolation':
                    self.assertNotIn('checked', control)
                    help_id = control['aria-describedby']
                    self.assertTrue(any(attrs.get('id') == help_id
                                        for _, attrs, _ in page.elements))
        ids = [attrs['id'] for _, attrs, _ in page.elements if 'id' in attrs]
        self.assertEqual(len(ids), len(set(ids)))


if __name__ == '__main__':
    unittest.main()
