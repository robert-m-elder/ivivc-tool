"""Meaningful chart captions, accessible axis descriptions, and escaped labels."""
from html.parser import HTMLParser
from pathlib import Path
import unittest

try:
    from jinja2 import Environment, FileSystemLoader, StrictUndefined
except ImportError:
    Environment = None


class ChartText(HTMLParser):
    def __init__(self):
        super().__init__()
        self.captions, self.labels = [], []
        self.current = None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == 'figcaption':
            self.current = []
        if 'data-design-plot-target' in attrs:
            self.labels.append(attrs['aria-label'])

    def handle_data(self, text):
        if self.current is not None:
            self.current.append(text)

    def handle_endtag(self, tag):
        if tag == 'figcaption':
            self.captions.append(''.join(self.current))
            self.current = None


@unittest.skipIf(Environment is None, 'Jinja is supplied by the Flask environment.')
class ChartCaptions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.environment = Environment(
            loader=FileSystemLoader(Path(__file__).parents[1] / 'templates'),
            autoescape=True, undefined=StrictUndefined,
        )
        cls.macros = cls.environment.get_template('design/_charts.html').module

    @staticmethod
    def plot(*lines):
        return dict(x_ticks=[], y_ticks=[], band='', observations=[(100., 100.)],
                    series=[dict(label=label, color='#24535c', dash=dash,
                                 path='M100,100 L200,150', join=True, circles=[])
                            for label, dash in lines])

    def render(self, title, *lines, interactive=False):
        plot = self.plot(*lines)
        if interactive:
            html = str(self.macros.interactive_chart(
                {'data': [], 'layout': {}}, plot, title,
                'In vitro time', 'Analyzed response', 'source',
            ))
        else:
            html = str(self.macros.chart(
                plot, title, 'In vitro time', 'Analyzed response', 'source',
            ))
        text = ChartText()
        text.feed(html)
        return html, text

    def test_static_caption_identifies_each_series_and_dashed_style(self):
        _, text = self.render('Reference', ('Prior', '6 4'), ('Updated', ''))
        self.assertEqual(len(text.captions), 1)
        for meaning in ('Reference', 'Prior', 'dashed', 'Updated'):
            self.assertIn(meaning, text.captions[0])

    def test_observation_only_interactive_plot_has_a_caption_and_axis_description(self):
        _, text = self.render('  Target in vitro.  ', interactive=True)
        self.assertEqual(len(text.captions), 1)
        self.assertIn('Target in vitro', text.captions[0])
        self.assertEqual(len(text.labels), 1)
        for meaning in ('Target in vitro', 'Analyzed response', 'In vitro time'):
            self.assertIn(meaning, text.labels[0])

    def test_hostile_titles_and_series_labels_remain_escaped(self):
        html, text = self.render('<script>target</script>', ('<img src=x>', ''), interactive=True)
        self.assertNotIn('<script>target</script>', html)
        self.assertNotIn('<img src=x>', html)
        self.assertEqual(len(text.captions), 1)
        self.assertIn('<script>target</script>', text.captions[0])
        self.assertIn('<img src=x>', text.captions[0])
        self.assertEqual(len(text.labels), 1)
        self.assertIn('<script>target</script>', text.labels[0])


if __name__ == '__main__':
    unittest.main()
