"""Approach 2 plots preserve each component's model, parameters, and bands."""

from importlib.util import find_spec
import unittest
from unittest.mock import patch

import numpy as np

from ivivc_core import Approach2ModelPair, PredictedTrajectory


ENGINE_AVAILABLE = all(find_spec(name) is not None for name in ('plotly', 'uncertainties'))
if ENGINE_AVAILABLE:
    import engine
else:
    engine = None


@unittest.skipUnless(ENGINE_AVAILABLE, 'requires declared Plotly and uncertainties dependencies')
class ModelPairPlottingTests(unittest.TestCase):
    def setUp(self):
        self.pair = Approach2ModelPair('exponential_normalized', 'stretched_exponential')
        self.params = [{'b': -.2}, {'a': 1.2, 'b': -.04, 'c': 2.}]
        self.info = engine._approach2_plot_model_info(self.pair)
        self.times = [np.array([0., 1., 3.]), np.array([0., 2., 5.])]
        self.responses = [self.info[f'model_function{index}'](time, **parameters)
                          for index, (time, parameters) in enumerate(zip(self.times, self.params), start=1)]
        t1, t2 = self.times
        y1, y2 = self.responses
        self.data = (t1, y1, t2, y2, y1, t1, t1, t2, y1, y2)
        self.figures = []
        capture = patch.object(engine.pio, 'to_html', side_effect=self.capture)
        capture.start()
        self.addCleanup(capture.stop)

    def capture(self, figure, **kwargs):
        self.figures.append(figure)
        return '<plot>'

    def test_fit_curves_and_parameter_bands_use_their_own_models(self):
        info = dict(self.info, params1=self.params[0], params2=self.params[1],
                    pcov1=np.zeros((1, 1)), pcov2=np.zeros((3, 3)))
        result = engine.create_plotly_a2(self.times[0], self.responses[0],
                                        self.times[1], self.responses[1], info)
        figure = self.figures[0]
        self.assertIn(self.info['model_name'], figure.layout.title.text)
        for index, environment in enumerate(('In Vitro', 'In Vivo'), start=1):
            label = self.info[f'model_name{index}']
            function = self.info[f'model_function{index}']
            line = next(trace for trace in figure.data if trace.name == f'{label} Fit ({environment} Data)')
            expected = function(np.asarray(line.x), **self.params[index-1])
            np.testing.assert_allclose(line.y, expected)
            bands = [trace for trace in figure.data if 'Parameter-Uncertainty Band' in trace.name
                     and trace.name.endswith(f'({environment})')]
            self.assertEqual(len(bands), 2)
            for trace in bands:
                np.testing.assert_allclose(trace.y, expected, atol=0., rtol=1e-12)
            self.assertIn(label, result['table_html'])

    def test_prediction_reference_curves_keep_pair_labels_and_extend_inverse_range(self):
        prediction_time = np.array([1., 2.])
        prediction_value = np.array([.3, .2])
        reference_time = np.linspace(0., 5., 20)
        reference_curves = [self.info[f'model_function{index}'](reference_time, **parameters)
                            for index, parameters in enumerate(self.params, start=1)]
        for method in ('value_ratio', 'tau_ratio', 'observed_response_inverse'):
            with self.subTest(method=method):
                # Explicit precomputed values make this a renderer check. The
                # intervals extend beyond both the data and the initial grid.
                trajectory = PredictedTrajectory(
                    source_approach='approach2', source_method=method, model_name=None,
                    in_vitro_time=prediction_time, in_vitro_value=prediction_value,
                    in_vivo_time=np.array([10., 15.]), in_vivo_value=prediction_value,
                    time_lower=np.array([9., 14.]), time_upper=np.array([11., 18.]),
                )
                options = ({'value_prediction': trajectory} if method == 'value_ratio'
                           else {'time_prediction': trajectory})
                engine.create_prediction_plot_a2(
                    self.data, prediction_time, prediction_value,
                    trajectory.in_vivo_value if method == 'value_ratio' else trajectory.in_vivo_time,
                    reference_time, *reference_curves, dict(self.info, params=self.params),
                    prediction_mode=method, **options,
                )
                figure = self.figures[-1]
                self.assertIn(self.info['model_name'], figure.layout.title.text)
                for index, environment in enumerate(('In Vitro', 'In Vivo'), start=1):
                    label = self.info[f'model_name{index}']
                    line = next(trace for trace in figure.data
                                if trace.name == f'{environment} ({label} Fitted Model)')
                    expected = self.info[f'model_function{index}'](np.asarray(line.x), **self.params[index-1])
                    np.testing.assert_allclose(line.y, expected)
                    self.assertEqual(max(line.x), 18. if method == 'observed_response_inverse' else 5.)


if __name__ == '__main__':
    unittest.main()
