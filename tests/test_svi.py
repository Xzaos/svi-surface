"""Tests for svisurf.svi core functions."""

from __future__ import annotations

import numpy as np
import pytest

from svisurf.svi import (
    iv_to_total_var,
    log_moneyness,
    svi_total_var,
    total_var_to_iv,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

VALID_PARAMS = dict(a=0.04, b=0.4, rho=-0.3, m=0.0, sigma=0.1)
K_GRID = np.linspace(-0.5, 0.5, 101)


# ---------------------------------------------------------------------------
# Round-trip tests
# ---------------------------------------------------------------------------


def test_iv_total_var_round_trip_scalar() -> None:
    """iv -> total_var -> iv recovers the original value within 1e-8."""
    iv_original = 0.20
    T = 0.5
    w = iv_to_total_var(iv_original, T)
    iv_recovered = total_var_to_iv(w, T)
    assert float(iv_recovered) == pytest.approx(iv_original, abs=1e-8)


def test_iv_total_var_round_trip_array() -> None:
    """Round-trip holds element-wise for an array of IVs."""
    ivs = np.array([0.10, 0.15, 0.20, 0.25, 0.40])
    T = 1.0
    recovered = total_var_to_iv(iv_to_total_var(ivs, T), T)
    np.testing.assert_allclose(recovered, ivs, atol=1e-8)


def test_total_var_iv_round_trip_array() -> None:
    """total_var -> iv -> total_var recovers the original array within 1e-8."""
    ws = np.array([0.01, 0.04, 0.09, 0.16])
    T = 0.25
    recovered = iv_to_total_var(total_var_to_iv(ws, T), T)
    np.testing.assert_allclose(recovered, ws, atol=1e-8)


# ---------------------------------------------------------------------------
# Non-negativity
# ---------------------------------------------------------------------------


def test_svi_total_var_nonnegative_valid_params() -> None:
    """SVI total variance is non-negative for valid parameter choices."""
    w = svi_total_var(K_GRID, **VALID_PARAMS)
    assert np.all(w >= 0.0), f"Negative total variance found: min={w.min()}"


@pytest.mark.parametrize(
    "params",
    [
        dict(a=0.01, b=0.2, rho=0.0, m=0.0, sigma=0.15),
        dict(a=0.10, b=0.5, rho=-0.5, m=-0.1, sigma=0.05),
        dict(a=0.00, b=0.1, rho=0.3, m=0.2, sigma=0.20),
    ],
)
def test_svi_total_var_nonnegative_parametrized(
    params: dict[str, float],
) -> None:
    """SVI total variance is non-negative across a range of valid parameter sets."""
    w = svi_total_var(K_GRID, **params)
    assert np.all(w >= 0.0)


# ---------------------------------------------------------------------------
# Known-value sanity checks
# ---------------------------------------------------------------------------


def test_svi_atm_known_value() -> None:
    """At k=0 with rho=0, m=0: w(0) == a + b*sigma."""
    a, b, sigma = 0.04, 0.3, 0.1
    w = svi_total_var(0.0, a=a, b=b, rho=0.0, m=0.0, sigma=sigma)
    expected = a + b * sigma
    assert float(w) == pytest.approx(expected, rel=1e-12)


def test_svi_symmetry_zero_rho() -> None:
    """With rho=0, m=0, w(k) == w(-k) for all k."""
    params = dict(a=0.04, b=0.3, rho=0.0, m=0.0, sigma=0.1)
    k_pos = np.linspace(0.0, 0.5, 50)
    w_pos = svi_total_var(k_pos, **params)
    w_neg = svi_total_var(-k_pos, **params)
    np.testing.assert_allclose(w_pos, w_neg, atol=1e-14)


def test_svi_total_var_scalar_and_array_agree() -> None:
    """Scalar and array inputs return identical results."""
    params = VALID_PARAMS
    k_vals = [-0.3, 0.0, 0.2]
    array_result = svi_total_var(np.array(k_vals), **params)
    scalar_results = np.array([float(svi_total_var(k, **params)) for k in k_vals])
    np.testing.assert_allclose(array_result, scalar_results, atol=1e-14)


# ---------------------------------------------------------------------------
# log_moneyness
# ---------------------------------------------------------------------------


def test_log_moneyness_atm() -> None:
    """log_moneyness(F, F) == 0."""
    assert float(log_moneyness(100.0, 100.0)) == pytest.approx(0.0, abs=1e-14)


def test_log_moneyness_array() -> None:
    """log_moneyness produces correct values for an array of strikes."""
    F = 100.0
    K = np.array([80.0, 100.0, 120.0])
    expected = np.log(K / F)
    np.testing.assert_allclose(log_moneyness(K, F), expected, atol=1e-14)
