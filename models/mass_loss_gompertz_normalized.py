import numpy as np
from .mass_loss_gompertz import _initial_candidates

# Constrained modified-Gompertz mass-loss model for responses already normalized
# to a 0-1 scale. The baseline response and ultimate loss magnitude are fixed at 1.
display_name = 'Modified Gompertz (Normalized)'
approaches = ['approach2']
fit_kwargs = {'maxfev': 20000, 'ftol': 1e-6, 'xtol': 1e-6}
latex_equation = r"y = 1 - \exp\{-\exp[e r_{max}(t_{lag}-x)+1]\}"
description = (
    'Modified Gompertz response profile with baseline and total change fixed at 1, giving '
    'asymptotes at 0 and 1. Examples include fraction remaining or normalized retained '
    'properties with a delayed asymmetric transition. Selecting this model does not '
    'normalize data.'
)


def model_function(x, rmax, lag):
    """Normalized modified-Gompertz response model.

    Parameters
    ----------
    rmax : maximum mass-loss rate parameter on the normalized response scale
    lag : apparent lag time before rapid mass loss
    """
    x = np.asarray(x, dtype=float)
    inner = (np.e * rmax) * (lag - x) + 1.0
    inner = np.clip(inner, -700, 700)
    loss = np.exp(-np.exp(inner))
    return 1.0 - loss


def initial_guess(x, y):
    """Return data-driven starts for either normalized response direction."""
    return _initial_candidates(x, y, normalized=True)


model_function.supports_tau = False
