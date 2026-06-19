"""Tests for svisurf.calibrate slice calibration."""

from __future__ import annotations

import numpy as np
import pytest

from svisurf.arbitrage import ViolationReport
from svisurf.calibrate import CalibrationResult, calibrate_slice
from svisurf.svi import log_moneyness, svi_total_var, total_var_to_iv

# ---------------------------------------------------------------------------
# Shared synthetic data
# ---------------------------------------------------------------------------

TRUE_PARAMS = dict(a=0.04, b=0.1, rho=-0.3, m=0.0, sigma=0.3)
FORWARD = 100.0
MATURITY = 0.5

_strikes = np.linspace(0.7 * FORWARD, 1.3 * FORWARD, 21)
_k = log_moneyness(_strikes, FORWARD)
_w_true = svi_total_var(_k, **TRUE_PARAMS)
CLEAN_IVS = total_var_to_iv(_w_true, MATURITY)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _calibrate_clean(initial: dict[str, float] | None = None) -> CalibrationResult:
    return calibrate_slice(
        market_ivs=CLEAN_IVS,
        strikes=_strikes,
        forward=FORWARD,
        maturity=MATURITY,
        initial_params=initial,
    )


# ---------------------------------------------------------------------------
# Parameter recovery
# ---------------------------------------------------------------------------


def test_calibration_recovers_params_within_tolerance() -> None:
    """Fitted SVI params recover true params from noiseless quotes within 1e-3."""
    result = _calibrate_clean()
    for name, true_val in TRUE_PARAMS.items():
        fitted_val = result.params[name]
        assert abs(fitted_val - true_val) < 1e-3, (
            f"param '{name}': fitted={fitted_val:.6f}, true={true_val:.6f}, "
            f"diff={abs(fitted_val - true_val):.2e}"
        )


def test_calibration_recovers_params_from_warm_start() -> None:
    """Parameter recovery also holds when a near-true initial guess is supplied."""
    perturbed = {k: v * 1.05 for k, v in TRUE_PARAMS.items()}
    result = _calibrate_clean(initial=perturbed)
    for name, true_val in TRUE_PARAMS.items():
        assert abs(result.params[name] - true_val) < 2e-2, (
            f"param '{name}' not recovered from warm start"
        )


# ---------------------------------------------------------------------------
# RMSE
# ---------------------------------------------------------------------------


def test_rmse_below_threshold_on_clean_data() -> None:
    """RMSE < 0.001 (in IV space) on noiseless synthetic quotes."""
    result = _calibrate_clean()
    assert result.rmse < 1e-3, f"RMSE={result.rmse:.2e} exceeds 1e-3"


def test_rmse_is_nonnegative() -> None:
    """RMSE is always a non-negative float."""
    result = _calibrate_clean()
    assert result.rmse >= 0.0


# ---------------------------------------------------------------------------
# Convergence flag
# ---------------------------------------------------------------------------


def test_converged_true_on_easy_data() -> None:
    """CalibrationResult.converged is True when SLSQP solves clean data."""
    result = _calibrate_clean()
    assert result.converged is True


# ---------------------------------------------------------------------------
# Violations
# ---------------------------------------------------------------------------


def test_no_violations_on_well_behaved_params() -> None:
    """No butterfly violations are reported for the well-behaved TRUE_PARAMS."""
    result = _calibrate_clean()
    assert result.violations == [], (
        f"Unexpected violations: {result.violations}"
    )


# ---------------------------------------------------------------------------
# CalibrationResult structure
# ---------------------------------------------------------------------------


def test_result_params_contains_all_keys() -> None:
    """CalibrationResult.params has exactly the five SVI keys."""
    result = _calibrate_clean()
    assert set(result.params.keys()) == {"a", "b", "rho", "m", "sigma"}


def test_result_params_bounds_respected() -> None:
    """Fitted params respect the optimiser bounds: a>0, b>0, |rho|<1, sigma>0.001."""
    result = _calibrate_clean()
    p = result.params
    assert p["a"] > 0.0
    assert p["b"] > 0.0
    assert -1.0 < p["rho"] < 1.0
    assert p["sigma"] > 0.001


def test_result_is_calibration_result_instance() -> None:
    """calibrate_slice always returns a CalibrationResult."""
    result = _calibrate_clean()
    assert isinstance(result, CalibrationResult)


def test_violations_field_is_list() -> None:
    """violations field is always a list (never None)."""
    result = _calibrate_clean()
    assert isinstance(result.violations, list)


# ---------------------------------------------------------------------------
# Varying maturities and forwards
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("maturity", [0.1, 0.25, 1.0, 2.0])
def test_calibration_converges_across_maturities(maturity: float) -> None:
    """Calibration converges and RMSE < 1e-3 for a range of maturities."""
    k = log_moneyness(_strikes, FORWARD)
    w = svi_total_var(k, **TRUE_PARAMS)
    ivs = total_var_to_iv(w, maturity)
    result = calibrate_slice(
        market_ivs=ivs,
        strikes=_strikes,
        forward=FORWARD,
        maturity=maturity,
    )
    assert result.converged is True
    assert result.rmse < 1e-3, f"maturity={maturity}: RMSE={result.rmse:.2e}"
