"""Raw SVI (Stochastic Volatility Inspired) parameterization.

Reference: Gatheral, J. (2004). A parsimonious arbitrage-free implied volatility
parameterization with application to the valuation of volatility derivatives.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


def svi_total_var(
    k: ArrayLike,
    a: float,
    b: float,
    rho: float,
    m: float,
    sigma: float,
) -> NDArray[np.float64]:
    """Compute raw SVI total implied variance w(k).

    Formula::

        w(k) = a + b * (rho*(k - m) + sqrt((k - m)^2 + sigma^2))

    Parameters
    ----------
    k:
        Log-moneyness, k = log(K/F).
    a:
        Variance level. Vertical shift of the smile; sets the overall minimum
        total variance. Must satisfy a >= 0.
    b:
        Wing steepness. Controls how steeply implied variance rises away from
        the ATM point in both wings. Must satisfy b >= 0.
    rho:
        Skew parameter. Tilts the smile: rho < 0 elevates the left (put) wing
        relative to the right (call) wing, producing the classic equity skew.
        Must satisfy rho in (-1, 1).
    m:
        ATM shift. Translates the minimum-variance point along the log-moneyness
        axis. m = 0 centres the smile at-the-money.
    sigma:
        ATM smoothness. Controls the curvature at the bottom of the smile.
        As sigma -> 0 the smile becomes a V-shape (non-differentiable kink);
        larger sigma gives a rounded, smoother ATM region. Must satisfy sigma > 0.

    Returns
    -------
    NDArray[np.float64]
        Total implied variance w(k), same shape as k.
    """
    k_arr = np.asarray(k, dtype=np.float64)
    z = k_arr - m
    return a + b * (rho * z + np.sqrt(z**2 + sigma**2))


def total_var_to_iv(
    w: ArrayLike,
    T: float,
) -> NDArray[np.float64]:
    """Convert total implied variance to implied volatility.

    Formula::

        iv(k, T) = sqrt(w(k) / T)

    Parameters
    ----------
    w:
        Total implied variance w = sigma_BS^2 * T.
    T:
        Time to expiry in years. Must be positive.

    Returns
    -------
    NDArray[np.float64]
        Implied volatility (annualised), same shape as w.
    """
    w_arr = np.asarray(w, dtype=np.float64)
    return np.sqrt(w_arr / T)


def iv_to_total_var(
    iv: ArrayLike,
    T: float,
) -> NDArray[np.float64]:
    """Convert implied volatility to total implied variance.

    Formula::

        w(k) = iv^2 * T

    Parameters
    ----------
    iv:
        Implied volatility (annualised).
    T:
        Time to expiry in years. Must be positive.

    Returns
    -------
    NDArray[np.float64]
        Total implied variance, same shape as iv.
    """
    iv_arr = np.asarray(iv, dtype=np.float64)
    return iv_arr**2 * T


def log_moneyness(
    K: ArrayLike,
    F: float,
) -> NDArray[np.float64]:
    """Compute log-moneyness k = log(K / F).

    Parameters
    ----------
    K:
        Strike price(s).
    F:
        Forward price. Must be positive.

    Returns
    -------
    NDArray[np.float64]
        Log-moneyness, same shape as K.
    """
    K_arr = np.asarray(K, dtype=np.float64)
    return np.log(K_arr / F)
