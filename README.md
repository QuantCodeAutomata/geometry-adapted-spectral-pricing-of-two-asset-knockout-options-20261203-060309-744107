# Geometry-Adapted Spectral Pricing of Two-Asset Knockout Options

Replication of: A. Yadav and S. Petrat, "Geometry-Adapted Spectral Pricing of
Two-Asset Knockout Options".

The paper prices two-asset European knockout options by solving the
Black-Scholes PDE with a geometry-adapted spectral expansion: Fourier sine
products with Galerkin diagonalisation on rectangles (log-return coordinates),
Bessel functions on a disc (Mahalanobis barrier), and Mathieu functions on an
ellipse (Euclidean barrier). No market data is used: every contract is priced
on a model with parameters given directly in the paper's Table 2.1 (spot,
rate, volatilities, correlation, barrier shape, maturity), so there is no
dataset to download.

## Repository layout

```
src/            Core pricing library (flat modules)
  transform.py          Market/Contract transform: exponential prefactor,
                         whitening map, log-return coordinates (Sec. 2.3-2.4)
  payoffs.py             Contract definitions for Table 2.1
  fourier_galerkin.py    Fourier-Galerkin spectral pricer for rectangles (Sec. 3.1)
  bessel_disc.py         Bessel spectral pricer for the Mahalanobis disc (Sec. 3.2)
  mathieu_ellipse.py     Mathieu spectral pricer for the Euclidean ellipse (Sec. 3.3)
  fd_solver.py           Finite-difference benchmark solver (Sec. 5.1)
  monte_carlo.py         Bridge-corrected Monte Carlo benchmark (Sec. 5.2)
  greeks.py              Shared spot-Greek computation from a modal sum (Sec. 4.2)
  config.py              All paper-derived parameters (module-level constants)
exp/            Experiment scripts (run with `python -m exp.<name>`)
tests/          Unit tests (`python -m pytest`)
results/        Aggregate metrics (JSON) and static plots written by exp/ scripts
data/           Empty package; no market data loader is needed (model-based pricing)
```

## Setup

```bash
pip install -r requirements.txt
```

No API keys or external data are required.

## Tests

```bash
python -m pytest -m "not market_data"
```

(There are no `market_data`-marked tests in this repository since no market
data is used.)

## Experiments

```bash
python -m exp.exp1_fourier_galerkin
```

This prices the three rectangle contracts of Table 2.1 (double no-touch,
worst-of down-and-out call, spread call) with the Fourier-Galerkin spectral
method of Section 3.1, computes spot Greeks, and writes
`results/exp1_fourier_galerkin.json` with the price, Greeks, and the relative
difference against the paper's reported spectral reference prices (Sec. 6).

See `results/RESULTS.md` for the comparison against the paper and for the
experiments (exp_2 through exp_7) whose scripts were not completed in this
replication, listed under "Not reproduced".

## Core library status

The Bessel disc pricer (`src/bessel_disc.py`, Sec. 3.2), the Mathieu ellipse
pricer (`src/mathieu_ellipse.py`, Sec. 3.3), the finite-difference benchmark
solver (`src/fd_solver.py`, Sec. 5.1) and the bridge-corrected Monte Carlo
benchmark (`src/monte_carlo.py`, Sec. 5.2) are implemented in `src/` and
covered by the shared `Market`/`Contract` abstractions, but the experiment
scripts that drive them (`exp/exp2_*.py` through `exp/exp7_*.py`) were not
written in this replication; see `results/RESULTS.md`.
