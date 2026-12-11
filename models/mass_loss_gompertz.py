import numpy as np

# Compact asymmetric sigmoidal mass-loss model with lag/plateau behavior.
display_name = 'Modified Gompertz'
approaches = ['approach2']
fit_kwargs = {'maxfev': 20000, 'ftol': 1e-6, 'xtol': 1e-6}
latex_equation = r"y = y_0 - A \exp\{-\exp[(e r_{max}/A)(t_{lag}-x)+1]\}"
description = (
    'Modified Gompertz response profile with an asymmetric sigmoidal transition, fitted '
    'baseline, change magnitude, rate, and lag. Examples include mass remaining, molecular '
    'weight, or retained properties with a delayed asymmetric change.'
)


def _safe_nonzero(value):
    """Avoid division by zero while preserving the sign of the parameter."""
    value = float(value)
    eps = np.finfo(float).eps
    if abs(value) < eps:
        return eps if value >= 0 else -eps
    return value


def model_function(x, y0, A, rmax, lag):
    """Modified Gompertz model expressed as response over time.

    Parameters
    ----------
    y0 : initial mass/response level
    A : ultimate mass-loss magnitude
    rmax : maximum mass-loss rate parameter
    lag : apparent lag time before rapid mass loss
    """
    x = np.asarray(x, dtype=float)
    A_safe = _safe_nonzero(A)

    inner = (np.e * rmax / A_safe) * (lag - x) + 1.0
    inner = np.clip(inner, -700, 700)
    loss = A * np.exp(-np.exp(inner))
    return y0 - loss


def _initial_candidates(x, y, normalized=False):
    """Estimate both response directions without fixing the amplitude sign."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    if not np.any(mask):
        return np.array([[0.1, 1.0]] if normalized else [[100.0, 10.0, 1.0, 1.0]])

    x = x[mask]
    y = y[mask]
    order = np.argsort(x)
    x = x[order]
    y = y[order]

    span = float(np.ptp(x)) or 1.0
    amplitude = 1.0 if normalized else max(float(np.ptp(y)), np.finfo(float).eps)
    dx = np.diff(x)
    usable = dx > 0
    slopes = np.diff(y)[usable] / dx[usable]
    falling = -slopes[slopes < 0]
    rate = float(np.max(falling)) if len(falling) else amplitude / span
    baseline = 1.0 if normalized else float(y[0])
    changed = np.flatnonzero(baseline - y >= 0.05 * amplitude)
    lag = float(x[changed[0]]) if len(changed) else float(x[0] + 0.25 * span)
    candidates = [[rate, lag] if normalized else [baseline, amplitude, rate, lag]]

    if len(slopes) and np.max(np.abs(slopes)) > 0:
        peak = int(np.argmax(np.abs(slopes)))
        rate = -float(slopes[peak])
        inflection = float(((x[:-1] + x[1:]) / 2)[usable][peak])
        for sign in ((1.0,) if normalized else (1.0, -1.0)):
            change = sign * amplitude
            lag = inflection - change / (np.e * rate)
            baseline = float(np.max(y) if sign > 0 else np.min(y))
            candidates.append([rate, lag] if normalized else [baseline, change, rate, lag])

    # The log-log transform is linear in time for known asymptotes. Try a few
    # nearby asymptotes for the free model; normalized asymptotes are exact.
    extensions = ((0.0, 0.0),) if normalized else (
        (0.0, 0.0), (0.0, 0.25), (0.1, 0.0), (0.1, 0.25))
    for sign in ((1.0,) if normalized else (1.0, -1.0)):
        for padding, extension in extensions:
            baseline = 1.0 if normalized else float(
                np.max(y) + padding * amplitude if sign > 0 else np.min(y) - padding * amplitude)
            change = sign * amplitude * (1 + 2 * padding + extension)
            loss = (baseline - y) / change
            valid = (loss > 0) & (loss < 1)
            times = x[valid]
            if len(times) < 2 or np.ptp(times) == 0:
                continue
            values = np.log(-np.log(loss[valid]))
            centered = times - np.mean(times)
            slope = float(np.dot(centered, values - np.mean(values)) / np.dot(centered, centered))
            if slope != 0:
                intercept = float(np.mean(values) - slope * np.mean(times))
                rate, lag = -slope * change / np.e, (1 - intercept) / slope
                candidates.append([rate, lag] if normalized else [baseline, change, rate, lag])

    rows = np.asarray(candidates, dtype=float)
    return rows[np.all(np.isfinite(rows), axis=1)]


def initial_guess(x, y):
    """Return data-driven starts for rising or falling Gompertz profiles."""
    return _initial_candidates(x, y)


model_function.supports_tau = False
