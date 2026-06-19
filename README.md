# svi-surface

Arbitrage-free implied-volatility surface calibration using SVI and SSVI, with
explicit no-arbitrage constraints and a monitor that flags calibration failures
over time.

## What it does
- Calibrates the raw SVI parameterization per expiry slice to market implied vols,
  and SSVI for a globally consistent surface.
- Enforces no butterfly arbitrage (Gatheral-Jacquier density g(k) >= 0) and no
  calendar arbitrage (total variance non-decreasing in maturity) directly in
  calibration via constrained optimization.
- Monitors a time series of daily surfaces and flags slices/days where fit quality
  degrades or arbitrage constraints break.

## Run
```bash
pip install -e .
python data/generate_quotes.py
python examples/calibrate_demo.py
```
Calibrates the surface, asserts no static arbitrage, and writes the fitted surface,
g(k) densities (>= 0 everywhere), and residual plots to figures/.

## Failure modes & assumptions
- SLSQP can stall on ill-conditioned slices (sparse wings, wide spreads); a
  penalty-method fallback handles these, and unconverged slices are reported, not
  hidden.
- Constraints guarantee static no-arbitrage of the fitted surface, not that the
  input quotes are themselves arb-free.
- SSVI is a parsimonious global form; very irregular surfaces may trade fit accuracy
  for global consistency.

## Method note
Butterfly arbitrage is ruled out via the Gatheral-Jacquier condition on the implied
density; calendar arbitrage via monotonic total variance in maturity.
## Used by
This model is the calibration backend for [volsurf-service](https://github.com/Xzaos/volsurf-service).
