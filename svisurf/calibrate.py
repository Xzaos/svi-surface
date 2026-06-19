"""Per-slice SVI calibration with no-arbitrage constraints.

Optimisation strategy
---------------------
Primary: scipy SLSQP with an explicit butterfly-density inequality constraint
(g(k) >= 0 at 50 log-moneyness points) and parameter bounds.

Fallback: if SLSQP does not converge, a penalty-augmented L-BFGS-B minimisation
is run.  Constraint violations are folded into the objective as a large quadratic
penalty.  The result is accepted but ``CalibrationResult.converged`` is set to
``False`` and a WARNING is emitted so callers can distinguish the two paths.
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import Bounds, LinearConstraint, minimize

from svisurf.arbitrage import ViolationReport, butterfly_density
from svisurf.svi import iv_to_total_var, log_moneyness, svi_total_var, total_var_to_iv

logger = logging.getLogger(__name__)

_PARAM_NAMES: list[str] = ["a", "b", "rho", "m", "sigma"]

_BOUNDS = Bounds(
    lb=[1e-6, 1e-6, -0.999, -np.inf, 0.001],
    ub=[np.inf, np.inf, 0.999, np.inf, np.inf],
)

_K_CONSTRAINT = np.linspace(-1.0, 1.0, 50)
_K_VIOLATION_CHECK = np.linspace(-1.0, 1.0, 200)

_PENALTY_WEIGHT = 1e5


@dataclass
class CalibrationResult:
    """Result of a single SVI slice calibration.

    Attributes
    ----------
    params:
        Fitted SVI parameters as ``{"a": ..., "b": ..., "rho": ..., "m": ...,
        "sigma": ...}``.
    rmse:
        Root-mean-square error between fitted and market implied volatilities.
    converged:
        ``True`` if the primary SLSQP solver converged; ``False`` if the
        penalty-method fallback was used instead.
    violations:
        List of :class:`~svisurf.arbitrage.ViolationReport` instances for any
        butterfly violations found in the fitted surface.  Empty when the
        fitted slice is arbitrage-free.
    """

    params: dict[str, float]
    rmse: float
    converged: bool
    violations: list[ViolationReport] = field(default_factory=list)


def _params_to_dict(x: NDArray[np.float64]) -> dict[str, float]:
    return dict(zip(_PARAM_NAMES, x.tolist()))


def _objective(
    x: NDArray[np.float64],
    k: NDArray[np.float64],
    w_market: NDArray[np.float64],
) -> float:
    """Mean squared error between model and market total variance."""
    w_model = svi_total_var(k, *x)
    return float(np.mean((w_model - w_market) ** 2))


def _penalty_objective(
    x: NDArray[np.float64],
    k: NDArray[np.float64],
    w_market: NDArray[np.float64],
) -> float:
    """MSE objective augmented with a quadratic butterfly-violation penalty."""
    mse = _objective(x, k, w_market)
    g = butterfly_density(_K_CONSTRAINT, *x)
    penalty = _PENALTY_WEIGHT * float(np.sum(np.maximum(0.0, -g) ** 2))
    return mse + penalty


def _butterfly_constraint(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """SLSQP inequality constraint: g(k) >= 0 at 50 points."""
    return butterfly_density(_K_CONSTRAINT, *x)


def _default_initial_params(
    w_market: NDArray[np.float64],
) -> NDArray[np.float64]:
    a0 = float(np.clip(np.mean(w_market) * 0.5, 1e-4, None))
    return np.array([a0, 0.1, -0.3, 0.0, 0.3])


def _compute_violations(
    params: dict[str, float],
    slice_id: str,
) -> list[ViolationReport]:
    g = butterfly_density(_K_VIOLATION_CHECK, **params)
    if np.all(g >= 0.0):
        return []
    mask = g < 0.0
    k_bad = _K_VIOLATION_CHECK[mask]
    return [
        ViolationReport(
            slice_id=slice_id,
            k_range=(float(k_bad.min()), float(k_bad.max())),
            magnitude=float(g[mask].min()),
            arb_type="butterfly",
        )
    ]


def _compute_rmse_iv(
    params: dict[str, float],
    k: NDArray[np.float64],
    market_ivs: NDArray[np.float64],
    maturity: float,
) -> float:
    w_fit = svi_total_var(k, **params)
    iv_fit = total_var_to_iv(np.maximum(w_fit, 0.0), maturity)
    return float(np.sqrt(np.mean((iv_fit - market_ivs) ** 2)))


def calibrate_slice(
    market_ivs: ArrayLike,
    strikes: ArrayLike,
    forward: float,
    maturity: float,
    initial_params: dict[str, float] | None = None,
) -> CalibrationResult:
    """Calibrate a single SVI slice to market implied volatilities.

    Uses SLSQP with an explicit butterfly no-arbitrage constraint
    (g(k) >= 0 at 50 log-moneyness points).  If SLSQP does not converge,
    falls back to L-BFGS-B with a quadratic penalty on constraint violations.

    Parameters
    ----------
    market_ivs:
        Market implied volatilities (annualised) for each strike.
    strikes:
        Strike prices, same length as ``market_ivs``.
    forward:
        Forward price for this expiry.
    maturity:
        Time to expiry in years.
    initial_params:
        Optional starting SVI parameter dict.  If ``None``, sensible defaults
        derived from the market variance level are used.

    Returns
    -------
    CalibrationResult
        Fitted parameters, RMSE (in IV space), convergence flag, and any
        butterfly :class:`~svisurf.arbitrage.ViolationReport` instances.
    """
    ivs = np.asarray(market_ivs, dtype=np.float64)
    k = log_moneyness(np.asarray(strikes, dtype=np.float64), forward)
    w_market = iv_to_total_var(ivs, maturity)

    x0 = (
        np.array([initial_params[n] for n in _PARAM_NAMES])
        if initial_params is not None
        else _default_initial_params(w_market)
    )

    constraint = {"type": "ineq", "fun": _butterfly_constraint}

    slsqp_result = minimize(
        _objective,
        x0,
        args=(k, w_market),
        method="SLSQP",
        bounds=list(zip(_BOUNDS.lb, _BOUNDS.ub)),
        constraints=[constraint],
        options={"ftol": 1e-10, "maxiter": 1000},
    )

    if slsqp_result.success:
        x_best = slsqp_result.x
        converged = True
    else:
        warnings.warn(
            f"SLSQP did not converge (message: '{slsqp_result.message}'). "
            "Falling back to penalty-augmented L-BFGS-B. "
            "CalibrationResult.converged will be False.",
            RuntimeWarning,
            stacklevel=2,
        )
        logger.warning(
            "SLSQP fallback triggered for slice (maturity=%.4f forward=%.4f): %s",
            maturity,
            forward,
            slsqp_result.message,
        )
        fallback_result = minimize(
            _penalty_objective,
            slsqp_result.x,
            args=(k, w_market),
            method="L-BFGS-B",
            bounds=list(zip(_BOUNDS.lb, _BOUNDS.ub)),
            options={"ftol": 1e-12, "maxiter": 2000},
        )
        x_best = fallback_result.x
        converged = False

    params = _params_to_dict(x_best)
    slice_id = f"{maturity:.4f}"
    rmse = _compute_rmse_iv(params, k, ivs, maturity)
    violations = _compute_violations(params, slice_id)

    return CalibrationResult(
        params=params,
        rmse=rmse,
        converged=converged,
        violations=violations,
    )
