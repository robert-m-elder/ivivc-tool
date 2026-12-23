import numpy as np

display_name = "Linear"
approaches = ['approach1']
fit_kwargs = {}
latex_equation = r"y = a + b x"
description = (
    "Straight-line empirical relationship with an intercept and slope. It is "
    "appropriate when the in vitro/in vivo relationship is approximately linear "
    "over the fitted range."
)

def model_function(x, a, b):
    return a + b * x


def _finite_pairs(x, y):
    """Select finite pairs for starting guesses without changing fit inputs."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    finite = np.isfinite(x) & np.isfinite(y)
    return x[finite], y[finite]


def initial_guess(x, y):
    """Initialize intercept and slope from ordinary linear least squares."""
    x, y = _finite_pairs(x, y)
    if not len(x):
        return np.array([0., 0.])
    # Scale both columns/response so ordinary changes of time or response units
    # do not overflow the least-squares calculation. This is only a guess;
    # the registered fitter still receives the original analyzed data/weights.
    x_scale = float(np.max(np.abs(x))) or 1.
    y_scale = float(np.max(np.abs(y))) or 1.
    design = np.column_stack((np.ones(len(x)), x / x_scale))
    try:
        intercept, slope = np.linalg.lstsq(design, y / y_scale, rcond=None)[0]
    except np.linalg.LinAlgError:
        return np.array([float(np.mean(y / y_scale)) * y_scale, 0.])
    with np.errstate(over='ignore', invalid='ignore', under='ignore'):
        result = np.array([np.longdouble(intercept) * y_scale,
                           np.longdouble(slope) * y_scale / x_scale], dtype=float)
    if not np.isfinite(result).all():
        return np.array([float(np.mean(y / y_scale)) * y_scale, 0.])
    return result
