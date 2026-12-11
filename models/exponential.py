import numpy as np

display_name = "Exponential"
approaches = ['approach1','approach2']
fit_kwargs = {}
latex_equation = r"y = a e^{b x}"
description = (
    "Two-parameter exponential relationship. It can describe monotonic change "
    "that accelerates or decelerates exponentially over the fitted range."
)

def model_function(x, a, b):
    return a * np.exp(b * x)


def _initial_guess_candidates(x, y, normalized=False):
    """Use log trends only for starts; fitting still uses the original responses."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    with np.errstate(over='ignore', invalid='ignore'):
        amplitude = float(np.mean(y)) if len(y) else 1.0
    if not np.isfinite(amplitude):
        amplitude = float(y[0])
    candidates = [[0.0] if normalized else [amplitude, 0.0]]
    for sign in ((1.0,) if normalized else (1.0, -1.0)):
        usable = sign * y > 0
        times, log_response = x[usable], np.log(sign * y[usable])
        if not len(times):
            continue
        center = 0.0 if normalized else float(np.mean(times))
        log_center = 0.0 if normalized else float(np.mean(log_response))
        centered = times - center
        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            denominator = np.dot(centered, centered)
            if denominator <= 0:
                continue
            rate = np.dot(centered, log_response - log_center) / denominator
            row = ([rate] if normalized else
                   [sign * np.exp(log_center - rate * center), rate])
        if np.isfinite(row).all():
            candidates.append(row)
    return np.asarray(candidates, dtype=float)


def initial_guess(x, y):
    return _initial_guess_candidates(x, y)
