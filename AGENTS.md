# AGENTS.md

This repository replicates A. Yadav and S. Petrat, "Geometry-Adapted
Spectral Pricing of Two-Asset Knockout Options". It prices two-asset
European knockout options by solving the Black-Scholes PDE with a
geometry-adapted spectral expansion (Fourier-Galerkin on rectangles, Bessel
on a disc, Mathieu on an ellipse) and benchmarks the spectral prices against
a finite-difference solver and a bridge-corrected Monte Carlo engine. No
market data is used: every contract is priced on a model with parameters
given directly in the paper (spot, rate, volatilities, correlation, barrier
shape, maturity).

## Layout

- `src/` - flat library modules: `transform.py` (Market/Contract exponential
  transform and whitening map), `payoffs.py` (Table 2.1 contracts),
  `fourier_galerkin.py`, `bessel_disc.py`, `mathieu_ellipse.py` (the three
  spectral pricers), `fd_solver.py` (finite-difference benchmark),
  `monte_carlo.py` (bridge-corrected Monte Carlo benchmark), `greeks.py`
  (shared spot-Greek computation), `config.py` (all paper-derived parameters
  as module-level constants, grouped by contract/experiment with a source
  comment on each).
- `exp/` - experiment scripts, run as `python -m exp.<name>`. Only
  `exp1_fourier_galerkin.py` is implemented; see `results/RESULTS.md` for the
  remaining experiments.
- `tests/` - all pytest tests (`python -m pytest`).
- `results/` - `RESULTS.md` plus the JSON metrics files written by the
  experiment scripts. Rerunning an experiment script overwrites its JSON
  file in `results/`; the numbers and verdicts in `results/RESULTS.md` must
  then be checked against the new file and updated by hand.
- `data/` - empty package; no loader is needed because every contract is
  priced on model parameters, not on a price history.

## Commands

```bash
pip install -r requirements.txt
python -m pytest -m "not market_data"
python -m exp.exp1_fourier_galerkin
```

## Conventions

- All experiment parameters live in `src/config.py` as module-level
  UPPER_CASE constants, never as literals inside `src/` or `exp/` code.
- `exp/` scripts call `src/` functions by their published signatures only;
  they do not invent extra keyword arguments or a private data path.
- There is no `data/data_loader.py` and no `DATALOADER_API_KEY` or
  `MASSIVE_API_KEY`: this repository prices options on explicit model
  parameters, not on downloaded market data.
- Tests use small fixtures or direct numerical checks of the pricers; there
  are no `market_data`-marked tests in this repository.
- Deviations from the paper and experiments not reproduced are recorded only
  in `results/RESULTS.md`, never as silent substitutions in the code.
