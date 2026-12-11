import numpy as np

from .exponential import _initial_guess_candidates as _exponential_starts

display_name = "Stretched Exponential"
approaches = ['approach2']
fit_kwargs = {'maxfev':10000, 'ftol':1e-5, 'xtol':1e-5}
latex_equation = r"y = a e^{b x^{c}}"
description = (
    "Exponential relationship with a fitted stretching exponent. It can describe "
    "non-single-rate behavior, but the additional shape parameter can increase "
    "sensitivity when data are sparse."
)

def model_function(x, a, b, c):
    return a * np.exp(b * x**c)


def _initial_guess_candidates(x, y, normalized=False):
    """Derive amplitude/rate starts on a few fixed stretched-time coordinates."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    candidates = []
    for shape in (0.5, 1.0, 2.0):
        if shape == 0.5 and np.any(x < 0):
            continue
        with np.errstate(over='ignore', invalid='ignore'):
            transformed = x ** shape
        starts = _exponential_starts(transformed, y, normalized=normalized)
        candidates.extend([*start, shape] for start in starts)
    return np.asarray(candidates, dtype=float)


def initial_guess(x, y):
    return _initial_guess_candidates(x, y)
