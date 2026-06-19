"""Arbitrage detection for SVI implied-volatility surfaces.

Implements the Gatheral-Jacquier butterfly-density condition and calendar-spread
monotonicity check.

Reference: Gatheral, J. & Jacquier, A. (2014). Arbitrage-free SVI volatility
surfaces. Quantitative Finance, 14(1), 59-71.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from svisurf.svi import svi_total_var


@dataclass
class ViolationReport:
    """Record of a single no-arbitrage violation on a surface slice.

    Attributes
    ----------
    slice_id:
        Label identifying the expiry slice (e.g. maturity in years as a string).
    k_range:
        (k_min, k_max) interval over which the violation was detected.
    magnitude:
        Worst (most negative) value of g(k) for butterfly violations, or the
        largest positive excess of w(k, T1) - w(k, T2) for calendar violations.
    arb_type:
        Either ``"butterfly"`` or ``"calendar"``.
    """

    slice_id: str
    k_range: tuple[float, float]
    magnitude: float
    arb_type: str


def _svi_dw(
    k: NDArray[np.float64],
    b: float,
    rho: float,
    m: float,
    sigma: float,
) -> NDArray[np.float64]:
    """First derivative of SVI total variance w'(k).

    Formula::

        w'(k) = b * (rho + (k - m) / sqrt((k - m)^2 + sigma^2))
    """
    z = k - m
    return b * (rho + z / np.sqrt(z**2 + sigma**2))


def _svi_ddw(
    k: NDArray[np.float64],
    b: float,
    m: float,
    sigma: float,
) -> NDArray[np.float64]:
    """Second derivative of SVI total variance w''(k).

    Formula::

        w''(k) = b * sigma^2 / ((k - m)^2 + sigma^2)^(3/2)
    """
    z = k - m
    return b * sigma**2 / (z**2 + sigma**2) ** 1.5


def butterfly_density(
    k_array: ArrayLike,
    a: float,
    b: float,
    rho: float,
    m: float,
    sigma: float,
) -> NDArray[np.float64]:
    """Compute the Gatheral-Jacquier risk-neutral density proxy g(k).

    g(k) is proportional to the risk-neutral density of log-returns implied by
    the SVI slice.  By Breeden-Litzenberger, the price of an infinitesimally
    thin butterfly spread at strike k equals this density times a positive
    constant.  If g(k) < 0 at any point, that butterfly has a negative price
    — the market pays you to hold a non-negative payoff — which is a model-free
    free-money arbitrage.

    Formula (Gatheral-Jacquier 2014, eq. 2.3)::

        g(k) = (1 - k*w'(k) / (2*w(k)))^2
               - (w'(k))^2 * (1/4 + 1/w(k))
               + w''(k) / 2

    where w'(k) and w''(k) are the first and second derivatives of the SVI
    total variance with respect to log-moneyness, computed analytically.

    Parameters
    ----------
    k_array:
        Log-moneyness grid on which to evaluate g.
    a, b, rho, m, sigma:
        SVI parameters; see :func:`svisurf.svi.svi_total_var`.

    Returns
    -------
    NDArray[np.float64]
        Array of g(k) values, same shape as ``k_array``.
        No-butterfly-arbitrage requires all values >= 0.
    """
    k = np.asarray(k_array, dtype=np.float64)
    w = svi_total_var(k, a, b, rho, m, sigma)
    dw = _svi_dw(k, b, rho, m, sigma)
    ddw = _svi_ddw(k, b, m, sigma)

    term1 = (1.0 - k * dw / (2.0 * w)) ** 2
    term2 = dw**2 * (0.25 + 1.0 / w)
    term3 = ddw / 2.0

    return term1 - term2 + term3


def calendar_arb_check(
    slice_params_list: list[dict[str, float]],
    maturities: list[float],
    k_grid: NDArray[np.float64] | None = None,
) -> list[tuple[float, float, bool]]:
    """Check for calendar arbitrage between adjacent SVI slices.

    Calendar arbitrage is present when total variance is not non-decreasing in
    maturity at some log-moneyness point: w(k, T1) > w(k, T2) for T1 < T2
    implies a calendar spread can be entered for a credit with non-negative
    future payoff.

    Parameters
    ----------
    slice_params_list:
        List of SVI parameter dicts, each with keys ``a, b, rho, m, sigma``.
        Must be ordered by increasing maturity.
    maturities:
        Corresponding maturities in years, same length as ``slice_params_list``.
    k_grid:
        Log-moneyness grid for comparison. Defaults to 200 points on [-1, 1].

    Returns
    -------
    list of (T1, T2, violation)
        One tuple per adjacent pair. ``violation`` is ``True`` if total variance
        decreases from T1 to T2 at any grid point.
    """
    if k_grid is None:
        k_grid = np.linspace(-1.0, 1.0, 200)

    results: list[tuple[float, float, bool]] = []
    for i in range(len(maturities) - 1):
        T1, T2 = maturities[i], maturities[i + 1]
        p1, p2 = slice_params_list[i], slice_params_list[i + 1]

        w1 = svi_total_var(k_grid, **p1)
        w2 = svi_total_var(k_grid, **p2)

        violation = bool(np.any(w2 < w1))
        results.append((T1, T2, violation))

    return results
