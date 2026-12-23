import numpy as np

from .linear import _finite_pairs

display_name = "Linear (zero intercept)"
approaches = ['approach1']
fit_kwargs = {}
latex_equation = r"y = a x"
description = (
    "Straight-line empirical relationship constrained to pass through zero. It "
    "may be useful when a zero in vitro value should correspond to a zero in vivo "
    "value under the selected preprocessing and response scale."
)

def model_function(x, a):
    return a * x


def initial_guess(x, y):
    """Initialize the slope by least squares through the origin."""
    x, y = _finite_pairs(x, y)
    if not len(x):
        return np.array([0.])
    x_scale = float(np.max(np.abs(x)))
    y_scale = float(np.max(np.abs(y)))
    # All-zero predictors do not identify a slope. A finite neutral start must
    # not turn that into a claim of identifiability in the downstream fit.
    if x_scale == 0. or y_scale == 0.:
        return np.array([0.])
    scaled_x, scaled_y = x / x_scale, y / y_scale
    slope = np.dot(scaled_x, scaled_y) / np.dot(scaled_x, scaled_x)
    with np.errstate(over='ignore', invalid='ignore', under='ignore'):
        slope = float(np.longdouble(slope) * y_scale / x_scale)
    return np.array([slope if np.isfinite(slope) else 0.])
