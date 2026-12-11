import numpy as np

from .mass_loss_two_phase import _initial_guess_candidates

# Constrained two-phase mass-loss model for responses already normalized to 0-1.
# The baseline response is fixed at 1; the early and delayed loss magnitudes remain fitted.
display_name = 'Exponential + Logistic (Normalized)'
approaches = ['approach2']
fit_kwargs = {'maxfev': 20000, 'ftol': 1e-6, 'xtol': 1e-6}
latex_equation = r"y = 1 - B(1-e^{-k_b x}) - D/(1+e^{-(x-t_{50})/s})"
description = (
    'Exponential-plus-logistic response profile with baseline fixed at 1. Both change '
    'magnitudes remain fitted, so the terminal response is not fixed. Examples include '
    'fraction remaining or normalized retained properties with early and delayed changes. '
    'Selecting this model does not normalize data.'
)


def _safe_width(value):
    """Avoid division by zero while preserving the sign of the width parameter."""
    value = float(value)
    eps = np.finfo(float).eps
    if abs(value) < eps:
        return eps
    return value


def model_function(x, B, kb, D, t50, s):
    """Normalized exponential-plus-logistic response model.

    Parameters
    ----------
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

    early_loss = B * (1.0 - np.exp(early_exponent))
    delayed_loss = D / (1.0 + np.exp(delayed_exponent))
    return 1.0 - early_loss - delayed_loss


def initial_guess(x, y):
    """Return starting points without changing the supplied response scale."""
    return _initial_guess_candidates(x, y, normalized=True)


model_function.supports_tau = False
