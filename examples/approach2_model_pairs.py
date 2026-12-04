"""Reproducible Approach 2 example with one same-model and one mixed pair.

Run from the repository root::

    python -m examples.approach2_model_pairs --output-dir mixed-pair-example

The calibration responses are exact synthetic curves on different schedules:
in vitro exp(-0.1*t), in vivo 0.9*exp(-(t/20)**2). No SD/SEM, replicate counts,
or future-observation errors are supplied. The mixed fit therefore has almost
zero residual covariance; its tiny intervals do not demonstrate real-world
precision, interval coverage, or IVIVC transferability.

All three methods use the public trajectory-ensemble API. Exported bounds are
95% pointwise percentiles from its valid fitted-parameter draws, not the app's
method-specific displayed intervals or future-observation prediction intervals.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ivivc_core import (
    TimeCourse, fit_ivivc, generate_trajectory_ensembles, prepare_data,
    summarize_draws,
)


SAME = 'approach2:exponential_normalized'
MIXED = 'approach2:exponential_normalized|stretched_exponential'
METHODS = ('value_ratio', 'tau_ratio', 'observed_response_inverse')
CONFIG = dict(cv_scheme='none', grid_search_num_points=5,
              grid_search_num_cores=1, grid_search_param_min=-2.,
              grid_search_param_max=2., grid_search_random_state=12345)
N_SAMPLES = 128


def example_inputs():
    """Return the two uploadable dataframes without preprocessing or noise."""
    vitro = np.array([0., 2., 5., 8., 12., 16., 20., 24.])
    vivo = np.array([0., 3., 6., 10., 15., 20., 25., 30.])
    calibration = pd.DataFrame({
        'in_vitro_time': vitro, 'in_vitro_response': np.exp(-.1 * vitro),
        'in_vivo_time': vivo, 'in_vivo_response': .9 * np.exp(-(vivo / 20.) ** 2),
    })
    prediction = pd.DataFrame({'time': [5., 10., 15.], 'response': [.6, .4, .2]})
    return calibration, prediction


def run_example(output_dir):
    """Fit both selections, sample their predictions, and write numerical files."""
    output_dir = Path(output_dir)
    calibration, prediction = example_inputs()
    prepared = prepare_data(
        *(calibration[column].to_numpy() for column in calibration),
        selected_interpolation=['none'],
    )
    analysis = fit_ivivc(
        prepared, selections=[SAME, MIXED], selected_metrics=['rmse', 'aicc'],
        analysis_config=CONFIG, fail_fast=True,
    )
    ensembles = generate_trajectory_ensembles(
        analysis, TimeCourse(prediction['time'], prediction['response']),
        methods={'approach2': METHODS}, n_samples=N_SAMPLES,
        random_state=12345, fail_fast=True,
    )

    parameters, selections = [], []
    for key, result in analysis.model_results.items():
        selection = {'model_key': key, 'components': {}}
        for environment in ('in_vitro', 'in_vivo'):
            fit = getattr(result, environment + '_fit')
            selection['components'][environment] = {
                'model': fit.model_name, 'n_parameters': fit.n_parameters,
                'tau': float(fit.tau_estimate),
                'metrics': {name: float(value) for name, value in fit.fit_metrics.items()},
            }
            for name, value in fit.parameters.items():
                parameters.append(dict(model_key=key, environment=environment,
                                       component_model=fit.model_name,
                                       parameter=name, estimate=float(value)))
        selections.append(selection)

    rows = []
    for key, ensemble in ensembles.results.items():
        model_key, method = key.rsplit(':', 1)
        pair = analysis[model_key].model_pair
        central = ensemble.central
        time = summarize_draws(ensemble.time_draws[ensemble.valid_draws])
        value = summarize_draws(ensemble.value_draws[ensemble.valid_draws])
        for index in range(len(central.in_vitro_time)):
            rows.append(dict(
                model_key=model_key, in_vitro_model=pair.in_vitro_model,
                in_vivo_model=pair.in_vivo_model, method=method, row=index + 1,
                input_time=central.in_vitro_time[index],
                input_response=central.in_vitro_value[index],
                predicted_in_vivo_time=central.in_vivo_time[index],
                predicted_in_vivo_response=central.in_vivo_value[index],
                available=central.available, skip_reason=central.skip_reason,
                mapping_status=central.status[index] if central.status is not None else '',
                time_lower_95=time.lower[index], time_upper_95=time.upper[index],
                response_lower_95=value.lower[index], response_upper_95=value.upper[index],
                valid_time_draws=int(time.valid_counts[index]),
                valid_response_draws=int(value.valid_counts[index]),
                valid_trajectories=ensemble.n_valid_draws, requested_draws=ensemble.n_draws,
            ))

    summary = {
        'calibration': {'in_vitro': 'exp(-0.1*t)', 'in_vivo': '0.9*exp(-(t/20)**2)',
                        'synthetic': True, 'noise_added': False},
        'analysis_config': CONFIG, 'selections': selections,
        'prediction_api': 'generate_trajectory_ensembles',
        'prediction_methods': list(METHODS), 'requested_draws': N_SAMPLES,
        'random_state': 12345,
        'intervals': {
            'confidence_level': .95,
            'kind': 'pointwise percentiles of valid fitted-parameter trajectory draws',
            'supplied_measurement_uncertainty': False,
            'future_observation_variability': False,
            'model_choice_uncertainty': False,
            'note': 'Exact synthetic calibration produces nearly zero mixed-pair '
                    'residual covariance. Tiny intervals are not evidence of real-world '
                    'precision or coverage. These ensemble summaries need not equal '
                    'the app\'s method-specific displayed intervals.',
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    calibration.to_csv(output_dir / 'calibration.csv', index=False)
    prediction.to_csv(output_dir / 'prediction.csv', index=False)
    pd.DataFrame(parameters).to_csv(output_dir / 'fit_parameters.csv', index=False)
    pd.DataFrame(rows).to_csv(output_dir / 'predictions.csv', index=False)
    (output_dir / 'summary.json').write_text(
        json.dumps(summary, indent=2, allow_nan=False) + '\n', encoding='utf-8',
    )
    return analysis, ensembles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    analysis, ensembles = run_example(args.output_dir)
    print(f'Wrote {len(analysis.model_results)} selections and '
          f'{len(ensembles.results)} prediction methods to {args.output_dir}')
    print('Synthetic data: intervals describe fitted-parameter sampling only; '
          'see summary.json for assumptions and limitations.')


if __name__ == '__main__':
    main()
