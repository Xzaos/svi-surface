"""Surface SVI (SSVI) parameterization for globally consistent vol surfaces.

SSVI imposes a power-law relationship between the per-maturity ATM variance
theta_t and the smile curvature phi, yielding a parsimonious surface that is
free of static arbitrage under mild parameter constraints.

Reference: Gatheral, J. & Jacquier, A. (2014). Arbitrage-free SVI volatility
surfaces. Quantitative Finance, 14(1), 59-71.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import minimize

from svisurf.svi import iv_to_total_var, log_moneyness, total_var_to_iv

_PARAM_NAMES_GLOBAL: list[str] = ["rho", "eta", "gamma"]


def _phi(
    theta_t: float | NDArray[np.float64], eta: float, gamma: float
) -> NDArray[np.float64]:
    """Power-law wing-flattening function.

    Formula::

        phi(theta_t) = eta / (theta_t^gamma * (1 + theta_t)^(1 - gamma))

    Parameters
    ----------
    theta_t:
        ATM total variance for a given maturity.
    eta:
        Overall level of the phi function. Controls smile curvature globally.
    gamma:
        Power-law exponent in (0, 1). Governs how quickly curvature decays
        as theta_t grows (i.e. as maturity increases).
    """
    theta_t = np.asarray(theta_t, dtype=np.float64)
    return eta / (theta_t**gamma * (1.0 + theta_t) ** (1.0 - gamma))


def ssvi_total_var(
    k: ArrayLike,
    theta_t: float,
    rho: float,
    eta: float,
    gamma: float,
) -> NDArray[np.float64]:
    """Compute SSVI total implied variance w(k) for a single maturity slice.

    Formula::

        phi = eta / (theta_t^gamma * (1 + theta_t)^(1 - gamma))

        w(k) = (theta_t / 2) * (1 + rho*phi*k
                + sqrt((phi*k + rho)^2 + (1 - rho^2)))

    At k=0 the formula collapses to w(0) = theta_t, confirming theta_t is
    the ATM total variance.

    Parameters
    ----------
    k:
        Log-moneyness, k = log(K/F).
    theta_t:
        ATM total implied variance for this maturity (slice-specific).
        Must be positive.
    rho:
        Surface skew parameter, shared across all maturities.
        Must satisfy rho in (-1, 1).
    eta:
        Curvature level of the power-law phi function, shared across all
        maturities. Must be positive.
    gamma:
        Power-law exponent, shared across all maturities. Controls how smile
        curvature evolves with maturity. Must satisfy gamma in (0, 1).

    Returns
    -------
    NDArray[np.float64]
        Total implied variance, same shape as ``k``.
    """
    k_arr = np.asarray(k, dtype=np.float64)
    phi_val = _phi(theta_t, eta, gamma)
    pk = phi_val * k_arr
    return (theta_t / 2.0) * (
        1.0 + rho * pk + np.sqrt((pk + rho) ** 2 + (1.0 - rho**2))
    )


def calibrate_surface(
    slices: list[dict],
) -> dict:
    """Calibrate an SSVI surface jointly across all maturity slices.

    Fits one ``theta_t`` per maturity and shared ``rho``, ``eta``, ``gamma``
    across the full surface by minimising the total mean-squared error between
    SSVI model implied vols and market implied vols.

    Parameters
    ----------
    slices:
        List of dicts, one per maturity, each with keys:

        - ``"maturity"`` (float): time to expiry in years.
        - ``"strikes"`` (array-like): strike prices.
        - ``"market_ivs"`` (array-like): market implied volatilities.
        - ``"forward"`` (float): forward price for this expiry.

    Returns
    -------
    dict
        ``{"rho": float, "eta": float, "gamma": float,
        "theta_t": {maturity: float, ...}}``

        ``theta_t`` maps each maturity (float) to its fitted ATM total variance.
    """
    maturities = [s["maturity"] for s in slices]
    n = len(slices)

    prepared: list[tuple[NDArray, NDArray, float]] = []
    theta0: list[float] = []

    for s in slices:
        T = s["maturity"]
        ivs = np.asarray(s["market_ivs"], dtype=np.float64)
        k = log_moneyness(np.asarray(s["strikes"], dtype=np.float64), s["forward"])
        w_mkt = iv_to_total_var(ivs, T)
        prepared.append((k, w_mkt, T))
        theta0.append(float(np.mean(w_mkt)))

    x0 = np.array(theta0 + [-0.3, 0.5, 0.5])

    lb = [1e-6] * n + [-0.999, 1e-6, 0.01]
    ub = [np.inf] * n + [0.999, np.inf, 0.99]

    def objective(x: NDArray[np.float64]) -> float:
        thetas = x[:n]
        rho, eta, gamma = x[n], x[n + 1], x[n + 2]
        total_mse = 0.0
        for i, (k, w_mkt, T) in enumerate(prepared):
            w_model = ssvi_total_var(k, thetas[i], rho, eta, gamma)
            iv_model = total_var_to_iv(np.maximum(w_model, 1e-12), T)
            iv_mkt = total_var_to_iv(np.maximum(w_mkt, 1e-12), T)
            total_mse += float(np.mean((iv_model - iv_mkt) ** 2))
        return total_mse / n

    result = minimize(
        objective,
        x0,
        method="L-BFGS-B",
        bounds=list(zip(lb, ub)),
        options={"ftol": 1e-12, "maxiter": 5000},
    )

    x_best = result.x
    thetas_fit = x_best[:n]
    rho_fit, eta_fit, gamma_fit = x_best[n], x_best[n + 1], x_best[n + 2]

    return {
        "rho": float(rho_fit),
        "eta": float(eta_fit),
        "gamma": float(gamma_fit),
        "theta_t": {T: float(th) for T, th in zip(maturities, thetas_fit)},
    }
