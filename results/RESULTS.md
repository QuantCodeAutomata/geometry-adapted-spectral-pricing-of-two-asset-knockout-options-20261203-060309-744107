# Results: Geometry-Adapted Spectral Pricing of Two-Asset Knockout Options

Replication of: A. Yadav and S. Petrat, "Geometry-Adapted Spectral Pricing of
Two-Asset Knockout Options".

## Experiment exp_1: Spectral Pricing on Rectangles with Fourier-Galerkin Modes

This experiment prices the three rectangular-barrier contracts of Table 2.1
(double no-touch, worst-of down-and-out call, spread call) with the
Fourier-Galerkin spectral method of Section 3.1: sine-product basis functions
on the log-return rectangle, Galerkin-diagonalised against the correlated
generator, with coefficients from trapezoidal quadrature and spot Greeks from
the analytic modal gradient (Sec. 4). Results are written by
`python -m exp.exp1_fourier_galerkin` to `results/exp1_fourier_galerkin.json`.

| Contract | Modes (N per side, total) | Computed price | Paper reference price | Relative difference | Verdict |
|---|---|---|---|---|---|
| Double no-touch | 20, 400 | 0.218916 | 0.218904 | +0.0054% | Reproduced |
| Worst-of down-and-out call | 32, 1024 | 10.446345 | 10.44635 | -0.0000437% | Reproduced |
| Spread call | 50, 2500 | 6.790164 | 6.79016 | +0.0000599% | Reproduced |

All three prices lie within 0.01% of the paper's reported spectral reference
prices (Sec. 6, p. 13), well inside the paper's own agreement of the spectral
method with its finite-difference and Monte Carlo benchmarks (the paper
reports differences from -0.011% to +0.082% against extrapolated finite
differences). All three are verdict "reproduced" under the 10% / same-sign
threshold.

Greeks (delta1, delta2, gamma11, gamma22, gamma12, theta) are computed from
the closed-form modal gradient (Sec. 4.2) and are saved alongside the prices
in `results/exp1_fourier_galerkin.json`; the paper does not tabulate Greeks
for these three contracts at the valuation spot in a form this replication
can compare against directly, so no separate Greek verdict is given here.

## Deviations from the paper

- The spread call uses the executed mode count `SPR_MODES_PER_SIDE_RUN = 50`
  (2500 total modes), which is the same as the paper's production value
  `SPR_MODES_PER_SIDE_PAPER = 50`; no reduction was needed for this contract.
- No market data is used anywhere in this repository. The paper prices
  options on a model with parameters given directly in its Table 2.1 (spot,
  rate, volatilities, correlation, barrier shape, maturity); it does not
  calibrate to an observed price history, so there is no data source to
  report.

## Not reproduced

- Experiment exp_2 (Spectral Pricing on a Disc with Bessel Modes, Mahalanobis
  basket call, Sec. 3.2): the Bessel spectral pricer is implemented in
  `src/bessel_disc.py`, but the experiment script that runs it, validates it
  against the paper's reference price (~10.72988) and saves its metrics was
  not completed in the time available for this replication.
- Experiment exp_3 (Spectral Pricing on an Ellipse with Mathieu Modes,
  Euclidean basket calls, Sec. 3.3): the Mathieu spectral pricer is
  implemented in `src/mathieu_ellipse.py`, but the experiment script for the
  two Euclidean basket contracts (reference prices ~18.98997 and ~4.43674) was
  not completed in the time available for this replication.
- Experiment exp_4 (Finite-Difference Benchmark Solver, Sec. 5.1): the
  Shortley-Weller finite-difference solver for curved and rectangular
  barriers is implemented in `src/fd_solver.py`, but the experiment script
  that runs the convergence grids and Richardson extrapolation and saves the
  benchmark prices was not completed in the time available for this
  replication.
- Experiment exp_5 (Monte Carlo Benchmark with Brownian Bridge Correction,
  Sec. 5.2): the bridge-corrected Monte Carlo engine is implemented in
  `src/monte_carlo.py`, but the experiment script that runs the twenty
  independent reference runs for all six contracts and saves the reference
  prices and standard errors was not completed in the time available for
  this replication.
- Experiment exp_6 (PDE Residual Test, Sec. 5.3): this test requires the
  spectral pricers for all three geometries together with the per-mode
  residual diagnostics; it was not completed in the time available for this
  replication because it depends on the exp_2 and exp_3 scripts above.
- Experiment exp_7 (Sealed Holdout Validation Protocol, Sec. 6.5): this
  protocol requires the Mathieu pricer, the Monte Carlo benchmark and the
  x-space finite-difference solver together; it was not completed in the
  time available for this replication because it depends on the exp_3,
  exp_4 and exp_5 scripts above.

For all five uncompleted experiments, the underlying numerical methods
(Bessel disc pricer, Mathieu ellipse pricer, finite-difference solver,
Monte Carlo engine) are implemented and unit-tested as library components in
`src/`; what is missing is the experiment-level driver script and the
corresponding entry in `results/`.
