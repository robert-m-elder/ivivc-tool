import numpy as np

# A parsimonious mass-remaining model for profiles with an optional early
# burst-loss phase, an intermediate plateau, and a delayed/bulk-loss phase.
display_name = 'Exponential + Logistic'
approaches = ['approach2']
fit_kwargs = {'maxfev': 20000, 'ftol': 1e-6, 'xtol': 1e-6}
latex_equation = r"y = y_0 - B(1-e^{-k_b x}) - D/(1+e^{-(x-t_{50})/s})"
description = (
    'Two-phase response profile combining an early exponential change and a delayed logistic '
    'transition, with fitted baseline and magnitudes. Examples include multistage changes '
    'in mass remaining, molecular weight, or retained mechanical properties.'
)


def _safe_width(value):
    """Avoid division by zero while preserving the sign of the width parameter."""
    value = float(value)
    eps = np.finfo(float).eps
    if abs(value) < eps:
        return eps
    return value


def model_function(x, y0, B, kb, D, t50, s):
    """Two-phase model expressed as response over time.

    Parameters
    ----------
    y0 : initial mass/response level
    B : magnitude of the early burst-loss phase
    kb : first-order rate constant for the early burst-loss phase
    D : magnitude of the delayed loss phase
    t50 : midpoint time of the delayed loss phase
    s : transition-width parameter for the delayed loss phase
    """
    x = np.asarray(x, dtype=float)
    s_safe = _safe_width(s)

    early_exponent = np.clip(-kb * x, -700, 700)
    delayed_exponent = np.clip(-((x - t50) / s_safe), -700, 700)

    early_loss = B * (1 - np.exp(early_exponent))
    delayed_loss = D / (1 + np.exp(delayed_exponent))
    return y0 - early_loss - delayed_loss


def _initial_guess_candidates(x, y, *, normalized=False):
    """Seed early through late transitions, allowing either response direction."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    if not np.any(mask):
        if normalized:
            return np.array([[0.1, 1.0, 0.9, 1.0, 1.0]], dtype=float)
        return np.array([[100.0, 0.0, 1.0, 1.0, 1.0, 1.0]], dtype=float)

    x = x[mask]
    y = y[mask]
    order = np.argsort(x)
    x = x[order]
    y = y[order]

    x_min = float(x[0])
    span = float(np.ptp(x)) or 1.0

    y0 = 1.0 if normalized else float(y[0])
    y_end = float(y[-1])
    response_span = float(np.ptp(y))

    n_early = max(2, int(np.ceil(len(y) / 3)))
    early_level = float(np.median(y[:n_early]))
    burst_loss = y0 - early_level
    total_loss = y0 - y_end
    delayed_loss = total_loss - burst_loss
    direction = delayed_loss or total_loss or 1.0
    delayed_loss = np.copysign(max(abs(delayed_loss), response_span * 0.25), direction)

    burst_rate = 10.0 / span
    transition_width = span * 0.1
    half_response = (float(y[0]) + y_end) / 2.0
    observed_midpoint = float(x[np.argmin(np.abs(y - half_response))])
    midpoints = np.unique([
        observed_midpoint,
        x_min + 0.25 * span,
        x_min + 0.5 * span,
        x_min + 0.75 * span,
    ])

    candidates = []
    for midpoint in midpoints:
        candidate = [burst_loss, burst_rate, delayed_loss, midpoint, transition_width]
        if not normalized:
            candidate.insert(0, y0)
        candidates.append(candidate)
    return np.asarray(candidates, dtype=float)


def initial_guess(x, y):
    """Return a few data-driven starting points for the two-phase model."""
    return _initial_guess_candidates(x, y)


model_function.supports_tau = False
