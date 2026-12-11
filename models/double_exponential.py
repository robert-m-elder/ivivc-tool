import numpy as np

from .exponential import _initial_guess_candidates as _exponential_starts

display_name = "Double Exponential"
approaches = ['approach1','approach2']
fit_kwargs = {'maxfev':10000, 'ftol':1e-5, 'xtol':1e-5}
latex_equation = r"y = a e^{b x} + c e^{d x}"
description = (
    "Sum of two exponential terms. It can represent profiles with two apparent "
    "rates, but the added flexibility may require more data to estimate stably."
)

def model_function(x, a, b, c, d):
    return a * np.exp(b * x) + c * np.exp(d * x)


def _initial_guess_candidates(x, y, normalized=False):
    """Split observed exponential trends into distinct slow and fast starts."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    span = float(np.ptp(x)) if len(x) else 0.0
    scale = span if span > 0 else 1.0
    starts = _exponential_starts(x, y, normalized=normalized)
    # The single-exponential helper's first row is flat. Prefer its observed
    # log trends; retain a finite time-scaled fallback for flat/sparse data.
    trends = starts[1:] if len(starts) > 1 else starts
    candidates = []
    for start in trends:
        amplitude, rate = (1.0, start[0]) if normalized else start
        if abs(rate) < 1e-12 / scale:
            rate = -1.0 / scale
        slow, fast = 0.5 * rate, 2.0 * rate
        for weight in (0.25, 0.5, 0.75):
            row = ([weight, slow, fast] if normalized else
                   [weight * amplitude, slow, (1.0 - weight) * amplitude, fast])
            if np.isfinite(row).all():
                candidates.append(row)
        # At these fixed rates, estimate coefficients without restricting their
        # signs (or the normalized weight to [0, 1]).
        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            terms = np.exp(x[:, None] * np.array([slow, fast]))
            if not np.isfinite(terms).all():
                continue
            if normalized:
                delta = terms[:, 0] - terms[:, 1]
                denominator = np.dot(delta, delta)
                if denominator <= 0:
                    continue
                weight = np.dot(delta, y - terms[:, 1]) / denominator
                row = [weight, slow, fast]
            else:
                try:
                    a, c = np.linalg.lstsq(terms, y, rcond=None)[0]
                except np.linalg.LinAlgError:
                    continue
                row = [a, slow, c, fast]
        if np.isfinite(row).all():
            candidates.append(row)
    return np.asarray(candidates, dtype=float)


def initial_guess(x, y):
    return _initial_guess_candidates(x, y)
