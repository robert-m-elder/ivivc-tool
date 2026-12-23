import numpy as np

from .linear_zero_intercept import initial_guess as _linear_initial_guess

display_name = "Power"
approaches = ['approach1']
fit_kwargs = {}
latex_equation = r"y = a x^{b}"
description = (
    "Power-law empirical relationship. It can describe nonlinear monotonic "
    "relationships where the response changes as a fitted power of time or the "
    "mapped predictor."
)

def model_function(x, a, b):
    return a * x**b


def initial_guess(x, y):
    """Start at the line through the origin; leave both fit parameters free."""
    return np.array([_linear_initial_guess(x, y)[0], 1.])
