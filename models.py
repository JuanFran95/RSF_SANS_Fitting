"""
Scattering model functions used to fit time-resolved SANS curves in RSF gelation.

This module provides:
- func : low-q power law + Lorentzian + constant background
- func2: power law *exp cutoff* + Lorentzian + Gaussian + background

Notation (parameters):
    q      : scattering vector magnitude [Å^-1]
    a      : amplitude of low-q power law
    n      : exponent of low-q power law (fractal/Porod-like behaviour)
    c      : amplitude of Lorentzian ("internal" correlation term)
    eta    : correlation length [Å] of Lorentzian (1/(characteristic q))
    m      : exponent of Lorentzian 
    d      : amplitude of Gaussian feature (intermediate correlation)
    q0     : centre of Gaussian [Å^-1] (correlation peak position)
    sigma  : Gaussian width [Å^-1]
    b      : flat incoherent/measurement background

Both functions are vectorised over q (NumPy arrays).
"""

from __future__ import annotations
import numpy as np

def func(q: np.ndarray, a: float, n: float, c: float, eta: float, m: float, b: float) -> np.ndarray:
    """
    Baseline model: power-law + Lorentzian + background.

    I(q) = a * q^{-n}  +  c / (1 + (eta*q)^m)  +  b

    Parameters
    ----------
    q : array_like
        Scattering vector magnitude [Å^-1].
    a : float
        Amplitude of the low-q power law term.
    n : float
        Exponent of the low-q power law term.
    c : float
        Amplitude of the Lorentzian term (internal correlation).
    eta : float
        Correlation length [Å] for the Lorentzian term.
    m : float
        Exponent of the Lorentzian term (commonly ≈2).
    b : float
        Constant background.

    Returns
    -------
    ndarray
        Modeled intensity I(q).
    """
    q = np.asarray(q, dtype=float)
    return a / np.power(q, n) + c / (1.0 + np.power(eta * q, m)) + b


def func2(q: np.ndarray,
          a: float, n: float,
          c: float, eta: float, m: float,
          d: float, q0: float, sigma: float,
          b: float) -> np.ndarray:
    """
    Extended model: *modulated* power law + Lorentzian + Gaussian + background.

    I(q) = a * q^{-n} * exp(-(eta*q)^{m})   +   c / (1 + (eta*q)^m)
           + d * exp( -(q - q0)^2 / (2*sigma^2) )   +   b

    Notes
    -----
    - The power-law is exponentially damped at higher q using the same (eta, m)
      scale parameters as the Lorentzian "internal" term.
    - The Gaussian represents an intermediate correlation/peak-like feature.
    - All inputs are in absolute units (q in Å^-1, eta in Å).

    Parameters
    ----------
    q : array_like
        Scattering vector magnitude [Å^-1].
    a, n : float
        Amplitude and exponent of the low-q power law term.
    c, eta, m : float
        Amplitude, correlation length [Å], and exponent of the Lorentzian term.
    d : float
        Amplitude of the Gaussian feature.
    q0 : float
        Centre of the Gaussian feature [Å^-1].
    sigma : float
        Width (standard deviation) of the Gaussian [Å^-1].
    b : float
        Constant background.

    Returns
    -------
    ndarray
        Modeled intensity I(q).
    """
    q = np.asarray(q, dtype=float)
    pl = a / np.power(q, n) * np.exp(-np.power(eta * q, m))
    lor = c / (1.0 + np.power(eta * q, m))
    gauss = d * np.exp(-np.square(q - q0) / (2.0 * sigma * sigma))
    return pl + lor + gauss + b
