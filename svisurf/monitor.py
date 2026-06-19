"""Surface drift monitoring over a time series of daily calibrations.

For each day in the history the monitor calibrates every slice, then flags:
- RMSE spikes: per-slice RMSE whose z-score exceeds a configurable threshold.
- Arbitrage violations: any butterfly violation reported by the calibration.

Input contract
--------------
``daily_quote_list`` is a list of dicts, one per trading day::

    {
        "date": str | datetime.date,   # used as a label; compared by sort order
        "slices": [
            {
                "maturity": float,
                "strikes": array-like,
                "market_ivs": array-like,
                "forward": float,
            },
            ...
        ],
    }
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np

from svisurf.calibrate import calibrate_slice

logger = logging.getLogger(__name__)


@dataclass
class DriftEvent:
    """A single flagged anomaly in the surface history.

    Attributes
    ----------
    date:
        Trading date on which the event was detected.
    slice_id:
        Identifier for the affected expiry slice (maturity as a string).
    event_type:
        ``"rmse_spike"`` when the per-slice RMSE z-score exceeds the
        threshold; ``"arb_violation"`` when the fitted slice has negative
        butterfly density.
    magnitude:
        For ``rmse_spike``: the z-score of the RMSE on this date.
        For ``arb_violation``: the most negative g(k) value found.
    details:
        Free-form string with additional diagnostic context.
    """

    date: Any
    slice_id: str
    event_type: str
    magnitude: float
    details: str


def monitor_surface_history(
    daily_quote_list: list[dict],
    zscore_threshold: float = 2.0,
) -> list[DriftEvent]:
    """Calibrate a daily surface history and flag fit-quality or arbitrage anomalies.

    For each day and each expiry slice:
    1. Calibrates the SVI slice via :func:`svisurf.calibrate.calibrate_slice`.
    2. After processing the full history, computes a z-score of each slice's
       RMSE time series across all days.  Any day with z-score > ``zscore_threshold``
       is flagged as an ``"rmse_spike"``.
    3. Any calibration result carrying a non-empty violations list is flagged
       immediately as an ``"arb_violation"``.

    Parameters
    ----------
    daily_quote_list:
        List of daily market data dicts; see module docstring for the schema.
    zscore_threshold:
        Number of standard deviations above the mean RMSE that triggers an
        ``"rmse_spike"`` event. Default is ``2.0``.

    Returns
    -------
    list[DriftEvent]
        All detected events, sorted ascending by date then by slice_id.
    """
    # ------------------------------------------------------------------ #
    # Pass 1: calibrate every day / slice and collect raw results.        #
    # ------------------------------------------------------------------ #
    # rmse_history[slice_id] = [(date, rmse), ...]
    rmse_history: dict[str, list[tuple[Any, float]]] = {}
    arb_events: list[DriftEvent] = []

    for day in daily_quote_list:
        date = day["date"]
        for s in day["slices"]:
            T = s["maturity"]
            slice_id = f"{T:.4f}"

            result = calibrate_slice(
                market_ivs=s["market_ivs"],
                strikes=s["strikes"],
                forward=s["forward"],
                maturity=T,
            )

            rmse_history.setdefault(slice_id, []).append((date, result.rmse))

            for violation in result.violations:
                arb_events.append(
                    DriftEvent(
                        date=date,
                        slice_id=slice_id,
                        event_type="arb_violation",
                        magnitude=violation.magnitude,
                        details=(
                            f"butterfly violation in k-range "
                            f"[{violation.k_range[0]:.3f}, {violation.k_range[1]:.3f}]"
                        ),
                    )
                )
                logger.warning(
                    "Arbitrage violation on %s slice %s: min g(k)=%.4f",
                    date,
                    slice_id,
                    violation.magnitude,
                )

    # ------------------------------------------------------------------ #
    # Pass 2: z-score RMSE per slice across the history.                  #
    # ------------------------------------------------------------------ #
    rmse_events: list[DriftEvent] = []

    for slice_id, history in rmse_history.items():
        if len(history) < 2:
            continue

        dates, rmses = zip(*history)
        rmse_arr = np.asarray(rmses, dtype=np.float64)
        mean = rmse_arr.mean()
        std = rmse_arr.std(ddof=1)

        if std == 0.0:
            continue

        zscores = (rmse_arr - mean) / std
        for date, rmse, z in zip(dates, rmses, zscores):
            if z > zscore_threshold:
                rmse_events.append(
                    DriftEvent(
                        date=date,
                        slice_id=slice_id,
                        event_type="rmse_spike",
                        magnitude=float(z),
                        details=(
                            f"RMSE={rmse:.6f} (z={z:.2f}, "
                            f"mean={mean:.6f}, std={std:.6f})"
                        ),
                    )
                )
                logger.warning(
                    "RMSE spike on %s slice %s: z=%.2f (rmse=%.6f)",
                    date,
                    slice_id,
                    z,
                    rmse,
                )

    all_events = arb_events + rmse_events
    all_events.sort(key=lambda e: (str(e.date), e.slice_id))
    return all_events
