"""End-to-end SVI and SSVI surface calibration demo.

Loads data/sample_quotes.csv, calibrates one SVI slice per expiry,
asserts no static arbitrage, calibrates a global SSVI surface, and
writes three figures to figures/.

Run from the repository root::

    python examples/calibrate_demo.py
"""

from __future__ import annotations

import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from svisurf.arbitrage import butterfly_density
from svisurf.calibrate import calibrate_slice
from svisurf.svi import log_moneyness, svi_total_var, total_var_to_iv
from svisurf.ssvi import calibrate_surface, ssvi_total_var

FIGURES = ROOT / "figures"
DATA = ROOT / "data" / "sample_quotes.csv"

K_PLOT = np.linspace(-0.5, 0.5, 300)
STRIKE_PLOT_GRID = np.linspace(0.7, 1.3, 300)


# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------


def load_slices(path: pathlib.Path) -> list[dict]:
    df = pd.read_csv(path)
    slices = []
    for expiry, group in df.groupby("expiry"):
        slices.append(
            {
                "maturity": float(expiry),
                "strikes": group["strike"].to_numpy(),
                "market_ivs": group["mid_iv"].to_numpy(),
                "forward": float(group["forward"].iloc[0]),
            }
        )
    return sorted(slices, key=lambda s: s["maturity"])


# ---------------------------------------------------------------------------
# Calibrate SVI slices
# ---------------------------------------------------------------------------


def calibrate_all_slices(slices: list[dict]) -> list[dict]:
    results = []
    print("\n-- SVI per-slice calibration ------------------------------------------")
    print(f"  {'T':>6}  {'a':>8}  {'b':>8}  {'rho':>8}  {'m':>8}  {'sigma':>8}  {'RMSE':>10}  converged")
    for s in slices:
        res = calibrate_slice(
            market_ivs=s["market_ivs"],
            strikes=s["strikes"],
            forward=s["forward"],
            maturity=s["maturity"],
        )
        p = res.params
        print(
            f"  {s['maturity']:>6.2f}  {p['a']:>8.5f}  {p['b']:>8.5f}"
            f"  {p['rho']:>8.5f}  {p['m']:>8.5f}  {p['sigma']:>8.5f}"
            f"  {res.rmse:>10.6f}  {res.converged}"
        )
        if res.violations:
            raise RuntimeError(
                f"Arbitrage violation on slice T={s['maturity']}: {res.violations}"
            )
        results.append({"slice": s, "result": res})

    print("  No arbitrage violations detected.")
    return results


# ---------------------------------------------------------------------------
# Calibrate SSVI surface
# ---------------------------------------------------------------------------


def calibrate_ssvi(slices: list[dict]) -> dict:
    surface = calibrate_surface(slices)
    print("\n-- SSVI surface calibration -------------------------------------------")
    print(f"  rho={surface['rho']:.5f}  eta={surface['eta']:.5f}  gamma={surface['gamma']:.5f}")
    print("  theta_t per maturity:")
    for T, th in surface["theta_t"].items():
        print(f"    T={T:.2f}  theta_t={th:.6f}")
    return surface


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------


def _slice_color(i: int, n: int) -> str:
    cmap = plt.get_cmap("plasma")
    return cmap(i / max(n - 1, 1))


def plot_surface(calibrated: list[dict], surface: dict) -> None:
    """3D implied-vol surface coloured by maturity."""
    fig = plt.figure(figsize=(9, 6))
    ax = fig.add_subplot(111, projection="3d")

    maturities = [r["slice"]["maturity"] for r in calibrated]
    n = len(maturities)

    for i, entry in enumerate(calibrated):
        s = entry["slice"]
        p = entry["result"].params
        T = s["maturity"]
        color = _slice_color(i, n)

        iv_fit = total_var_to_iv(
            np.maximum(svi_total_var(K_PLOT, **p), 0.0), T
        )
        ax.plot(
            K_PLOT,
            np.full_like(K_PLOT, T),
            iv_fit,
            color=color,
            linewidth=1.8,
            label=f"T={T:.2f}",
        )
        k_mkt = log_moneyness(s["strikes"], s["forward"])
        ax.scatter(
            k_mkt,
            np.full_like(k_mkt, T),
            s["market_ivs"],
            color=color,
            s=18,
            zorder=5,
        )

    ax.set_xlabel("Log-moneyness k")
    ax.set_ylabel("Maturity T")
    ax.set_zlabel("Implied volatility")
    ax.set_title("Fitted SVI implied-volatility surface")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "surface_plot.png", dpi=150)
    plt.close(fig)
    print("\n  Saved figures/surface_plot.png")


def plot_g_density(calibrated: list[dict]) -> None:
    """g(k) per slice — must be >= 0 everywhere."""
    fig, ax = plt.subplots(figsize=(8, 4))
    n = len(calibrated)

    for i, entry in enumerate(calibrated):
        p = entry["result"].params
        T = entry["slice"]["maturity"]
        g = butterfly_density(K_PLOT, **p)
        ax.plot(K_PLOT, g, color=_slice_color(i, n), linewidth=1.6, label=f"T={T:.2f}")

    ax.axhline(0.0, color="black", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Log-moneyness k")
    ax.set_ylabel("g(k)")
    ax.set_title("Gatheral-Jacquier density g(k) -- must be >= 0 everywhere")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "g_density.png", dpi=150)
    plt.close(fig)
    print("  Saved figures/g_density.png")


def plot_residuals(calibrated: list[dict]) -> None:
    """Market vs fitted IV per slice with residuals."""
    n = len(calibrated)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4), sharey=False)
    if n == 1:
        axes = [axes]

    for i, (ax, entry) in enumerate(zip(axes, calibrated)):
        s = entry["slice"]
        p = entry["result"].params
        T = s["maturity"]
        color = _slice_color(i, n)

        k_mkt = log_moneyness(s["strikes"], s["forward"])
        iv_fit = total_var_to_iv(
            np.maximum(svi_total_var(k_mkt, **p), 0.0), T
        )

        ax.scatter(k_mkt, s["market_ivs"], color=color, s=28, label="Market", zorder=5)
        ax.plot(K_PLOT, total_var_to_iv(
            np.maximum(svi_total_var(K_PLOT, **p), 0.0), T
        ), color=color, linewidth=1.6, label="Fitted")

        residuals = s["market_ivs"] - iv_fit
        ax2 = ax.twinx()
        ax2.bar(k_mkt, residuals, width=0.015, alpha=0.35, color="grey")
        ax2.axhline(0.0, color="grey", linewidth=0.6)
        ax2.set_ylabel("Residual IV", fontsize=8)

        ax.set_title(f"T = {T:.2f}")
        ax.set_xlabel("Log-moneyness k")
        ax.set_ylabel("Implied volatility")
        ax.legend(fontsize=8)

    fig.suptitle("Market vs fitted implied volatility (bars = residuals)", y=1.01, fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGURES / "residuals.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved figures/residuals.png")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    print(f"Loading {DATA}")
    slices = load_slices(DATA)
    print(f"  {len(slices)} expiry slices, "
          f"{sum(len(s['strikes']) for s in slices)} total quotes")

    calibrated = calibrate_all_slices(slices)
    surface = calibrate_ssvi(slices)

    print("\n-- Writing figures -----------------------------------------------------")
    plot_surface(calibrated, surface)
    plot_g_density(calibrated)
    plot_residuals(calibrated)

    print("\nDone.")


if __name__ == "__main__":
    main()
