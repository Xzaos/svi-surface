"""Generate sample_quotes.csv for use in calibration demos and tests.

Produces a deterministic synthetic option quote file (seed=42) from a known
SVI surface.  Run from the repository root::

    python data/generate_quotes.py

The true SVI parameters are printed at exit so calibration results can be
verified against the ground truth.
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from svisurf.svi import log_moneyness, svi_total_var, total_var_to_iv

# ---------------------------------------------------------------------------
# Ground-truth SVI surface
# ---------------------------------------------------------------------------

TRUE_PARAMS: dict[float, dict[str, float]] = {
    0.25: dict(a=0.01, b=0.10, rho=-0.30, m=0.00, sigma=0.30),
    0.50: dict(a=0.02, b=0.10, rho=-0.30, m=0.00, sigma=0.30),
    1.00: dict(a=0.04, b=0.10, rho=-0.30, m=0.00, sigma=0.30),
}

MATURITIES: list[float] = [0.25, 0.50, 1.00]
FORWARD: float = 100.0
N_STRIKES: int = 11
NOISE_STD: float = 0.001
HALF_SPREAD: float = 0.0005

OUTPUT_PATH = pathlib.Path(__file__).parent / "sample_quotes.csv"


def generate() -> pd.DataFrame:
    rng = np.random.default_rng(seed=42)
    rows: list[dict] = []

    for T in MATURITIES:
        params = TRUE_PARAMS[T]
        strikes = np.linspace(0.7 * FORWARD, 1.3 * FORWARD, N_STRIKES)
        k = log_moneyness(strikes, FORWARD)
        w = svi_total_var(k, **params)
        iv_true = total_var_to_iv(w, T)
        noise = rng.normal(0.0, NOISE_STD, size=N_STRIKES)
        mid_iv = iv_true + noise

        for strike, mid in zip(strikes, mid_iv):
            rows.append(
                {
                    "expiry": T,
                    "strike": round(float(strike), 6),
                    "forward": FORWARD,
                    "bid_iv": round(float(mid - HALF_SPREAD), 6),
                    "ask_iv": round(float(mid + HALF_SPREAD), 6),
                    "mid_iv": round(float(mid), 6),
                }
            )

    return pd.DataFrame(rows)


def main() -> None:
    df = generate()
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Wrote {len(df)} rows to {OUTPUT_PATH}")
    print()
    print("True SVI parameters (shared rho, b, m, sigma; a scales with maturity):")
    print(f"  {'expiry':>8}  {'a':>8}  {'b':>8}  {'rho':>8}  {'m':>8}  {'sigma':>8}")
    for T, p in TRUE_PARAMS.items():
        print(
            f"  {T:>8.2f}  {p['a']:>8.4f}  {p['b']:>8.4f}"
            f"  {p['rho']:>8.4f}  {p['m']:>8.4f}  {p['sigma']:>8.4f}"
        )


if __name__ == "__main__":
    main()
