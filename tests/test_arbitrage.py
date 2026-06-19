"""Tests for svisurf.arbitrage butterfly density and calendar-arb checks."""

from __future__ import annotations

import numpy as np
import pytest

from svisurf.arbitrage import ViolationReport, butterfly_density, calendar_arb_check

# ---------------------------------------------------------------------------
# Shared grids and parameter sets
# ---------------------------------------------------------------------------

K_GRID = np.linspace(-0.5, 0.5, 200)

WELL_BEHAVED = dict(a=0.04, b=0.1, rho=-0.3, m=0.0, sigma=0.3)

# Degenerate slice designed to violate the butterfly condition:
# near-zero sigma collapses the smile to a V-shape, and large b drives
# (w')^2/w above the (1 - k*w'/(2w))^2 + w''/2 terms in the wings.
BAD_SLICE = dict(a=0.0, b=2.0, rho=-0.7, m=0.0, sigma=0.001)


# ---------------------------------------------------------------------------
# butterfly_density — well-behaved slice
# ---------------------------------------------------------------------------


def test_butterfly_density_nonnegative_well_behaved() -> None:
    """g(k) >= 0 everywhere on a standard, well-behaved SVI slice."""
    g = butterfly_density(K_GRID, **WELL_BEHAVED)
    assert np.all(g >= 0.0), (
        f"Unexpected negative g(k): min={g.min():.6f} at k={K_GRID[g.argmin()]:.3f}"
    )


def test_butterfly_density_returns_correct_shape() -> None:
    """butterfly_density output shape matches the input k_array shape."""
    k = np.linspace(-1.0, 1.0, 77)
    g = butterfly_density(k, **WELL_BEHAVED)
    assert g.shape == k.shape


# ---------------------------------------------------------------------------
# butterfly_density — bad slice
# ---------------------------------------------------------------------------


def test_butterfly_density_negative_on_bad_slice() -> None:
    """g(k) < 0 is detected on a degenerate slice (sigma=0.001, b=2.0, a=0.0)."""
    k_wide = np.linspace(-0.8, 0.8, 500)
    g = butterfly_density(k_wide, **BAD_SLICE)
    assert np.any(g < 0.0), (
        "Expected at least one negative g(k) value on the bad slice, "
        f"but min(g) = {g.min():.6f}"
    )


def test_butterfly_density_bad_slice_min_is_substantially_negative() -> None:
    """The minimum g(k) on the bad slice is materially below zero, not noise."""
    k_wide = np.linspace(-0.8, 0.8, 500)
    g = butterfly_density(k_wide, **BAD_SLICE)
    assert g.min() < -1.0, f"min(g) = {g.min():.4f} not sufficiently negative"


# ---------------------------------------------------------------------------
# calendar_arb_check — violation detected
# ---------------------------------------------------------------------------


def test_calendar_check_catches_violation() -> None:
    """calendar_arb_check flags a pair where the short-dated slice has larger w."""
    # T=0.25 slice has inflated total variance (large a) vs T=1.0 (small a).
    # This forces w(k, T=0.25) > w(k, T=1.0) in the interior — calendar arb.
    params_short = dict(a=0.20, b=0.2, rho=0.0, m=0.0, sigma=0.1)
    params_long = dict(a=0.01, b=0.2, rho=0.0, m=0.0, sigma=0.1)

    results = calendar_arb_check(
        [params_short, params_long],
        [0.25, 1.0],
    )

    assert len(results) == 1
    T1, T2, violation = results[0]
    assert T1 == pytest.approx(0.25)
    assert T2 == pytest.approx(1.0)
    assert violation is True


def test_calendar_check_multiple_pairs_flags_correct_one() -> None:
    """With three slices, only the violated pair is flagged."""
    params_t1 = dict(a=0.02, b=0.2, rho=0.0, m=0.0, sigma=0.1)
    params_t2 = dict(a=0.20, b=0.2, rho=0.0, m=0.0, sigma=0.1)  # large jump
    params_t3 = dict(a=0.10, b=0.2, rho=0.0, m=0.0, sigma=0.1)  # drops back

    results = calendar_arb_check(
        [params_t1, params_t2, params_t3],
        [0.25, 0.5, 1.0],
    )

    assert len(results) == 2
    _, _, v01 = results[0]
    _, _, v12 = results[1]
    assert v01 is False   # t1 -> t2: variance increases, clean
    assert v12 is True    # t2 -> t3: variance decreases, arb


# ---------------------------------------------------------------------------
# calendar_arb_check — valid surface passes
# ---------------------------------------------------------------------------


def test_calendar_check_passes_valid_surface() -> None:
    """calendar_arb_check returns no violations on a monotonically ordered surface."""
    # Scale a with maturity so total variance is strictly increasing everywhere.
    params_list = [
        dict(a=0.01 * T, b=0.3, rho=-0.2, m=0.0, sigma=0.1)
        for T in [0.25, 0.5, 1.0]
    ]
    maturities = [0.25, 0.5, 1.0]

    results = calendar_arb_check(params_list, maturities)

    assert len(results) == 2
    for T1, T2, violation in results:
        assert violation is False, (
            f"Unexpected calendar violation between T={T1} and T={T2}"
        )


def test_calendar_check_returns_correct_maturity_pairs() -> None:
    """Return tuples contain the correct (T1, T2) values from the input list."""
    params_list = [
        dict(a=0.02, b=0.2, rho=0.0, m=0.0, sigma=0.1),
        dict(a=0.05, b=0.2, rho=0.0, m=0.0, sigma=0.1),
        dict(a=0.10, b=0.2, rho=0.0, m=0.0, sigma=0.1),
    ]
    maturities = [0.25, 0.5, 1.0]
    results = calendar_arb_check(params_list, maturities)

    assert results[0][0] == pytest.approx(0.25)
    assert results[0][1] == pytest.approx(0.5)
    assert results[1][0] == pytest.approx(0.5)
    assert results[1][1] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# ViolationReport dataclass
# ---------------------------------------------------------------------------


def test_violation_report_fields() -> None:
    """ViolationReport stores all four fields correctly."""
    report = ViolationReport(
        slice_id="0.25",
        k_range=(-0.3, 0.3),
        magnitude=-2.5,
        arb_type="butterfly",
    )
    assert report.slice_id == "0.25"
    assert report.k_range == (-0.3, 0.3)
    assert report.magnitude == pytest.approx(-2.5)
    assert report.arb_type == "butterfly"
