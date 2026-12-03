"""Bridge-corrected Monte Carlo benchmark for two-asset knockout options
(paper Section 5.2).

Paths are simulated with exact log-normal increments (no time-discretization
bias in the marginal law). Because the barrier may be crossed strictly
between two discrete observation times, a running "survival weight" is
maintained and multiplied, at every step, by a Brownian-bridge crossing
probability for each barrier edge that is locally linearized at the step's
tangent plane (paper Eq. 5.3): for signed distances d_k, d_{k+1} > 0 of the
two endpoints to the edge (positive = inside the survival region) and normal
variance-per-unit-time sigma_n^2,

    factor = 1 - exp(-2 * d_k * d_{k+1} / (sigma_n^2 * dt))

and factor = 0 if either endpoint has already crossed (d <= 0). Edges within
one step are treated as independent and their factors multiplied (paper
Sec. 5.2).

Antithetic pairs (Z, -Z) are used throughout, and random increments are
generated one time step at a time to keep memory O(n_paths) regardless of
n_steps, which matters at the paper's full scale (n_paths up to 2,000,000).
"""

from __future__ import annotations

import numpy as np

from src import config
from src.payoffs import Contract
from src.transform import Market

# Fixed reference spot the contracts' payoff/domain are expressed against
# (paper Table 2.1: config.S1_0, config.S2_0). The ``S0`` argument of the
# public API below is the *actual* simulation spot, which may differ from
# this reference when bumped for finite-difference deltas; the log-return
# coordinate x therefore starts at x(0) = ln(S0 / S_REF), not at zero, so
# that contract.payoff_vec / domain (defined relative to S_REF) are applied
# consistently regardless of which S0 the caller requests.
_S_REF = np.array([config.S1_0, config.S2_0])


def _initial_x(S0: np.ndarray) -> np.ndarray:
    return np.log(np.asarray(S0, dtype=float) / _S_REF)


def _bridge_factor(d0: np.ndarray, d1: np.ndarray, sigma_n2: np.ndarray, dt: float) -> np.ndarray:
    """Per-path survival factor for one locally-linearized edge (paper Eq. 5.3)."""
    killed = (d0 <= 0.0) | (d1 <= 0.0)
    sigma_n2_safe = np.maximum(sigma_n2, 1e-300)
    with np.errstate(over="ignore", invalid="ignore"):
        exponent = -2.0 * d0 * d1 / (sigma_n2_safe * dt)
        factor = 1.0 - np.exp(exponent)
    factor = np.where(killed, 0.0, factor)
    return np.clip(factor, 0.0, 1.0)


def _rectangle_factor(
    domain_lo: np.ndarray, domain_hi: np.ndarray, Sigma: np.ndarray,
    x0: np.ndarray, x1: np.ndarray, dt: float,
) -> np.ndarray:
    sn2_1, sn2_2 = Sigma[0, 0], Sigma[1, 1]
    factor = _bridge_factor(x0[:, 0] - domain_lo[0], x1[:, 0] - domain_lo[0], sn2_1, dt)
    factor *= _bridge_factor(domain_hi[0] - x0[:, 0], domain_hi[0] - x1[:, 0], sn2_1, dt)
    factor *= _bridge_factor(x0[:, 1] - domain_lo[1], x1[:, 1] - domain_lo[1], sn2_2, dt)
    factor *= _bridge_factor(domain_hi[1] - x0[:, 1], domain_hi[1] - x1[:, 1], sn2_2, dt)
    return factor


def _mahalanobis_factor(Wm: np.ndarray, R: float, x0: np.ndarray, x1: np.ndarray, dt: float) -> np.ndarray:
    z0 = x0 @ Wm.T
    z1 = x1 @ Wm.T
    d0 = R - np.linalg.norm(z0, axis=1)
    d1 = R - np.linalg.norm(z1, axis=1)
    return _bridge_factor(d0, d1, np.ones_like(d0), dt)


def _euclidean_factor(Sigma: np.ndarray, R: float, x0: np.ndarray, x1: np.ndarray, dt: float) -> np.ndarray:
    d0 = R - np.linalg.norm(x0, axis=1)
    d1 = R - np.linalg.norm(x1, axis=1)
    x_mid = 0.5 * (x0 + x1)
    norm_mid = np.linalg.norm(x_mid, axis=1)
    norm_mid_safe = np.where(norm_mid > 0.0, norm_mid, 1.0)
    u = x_mid / norm_mid_safe[:, None]
    sigma_n2 = np.einsum("ni,ij,nj->n", u, Sigma, u)
    return _bridge_factor(d0, d1, sigma_n2, dt)


def _survival_factor(
    contract: Contract, Sigma: np.ndarray, Wm: np.ndarray | None,
    x0: np.ndarray, x1: np.ndarray, dt: float,
) -> np.ndarray:
    if contract.shape == "rectangle":
        return _rectangle_factor(contract.domain_lo, contract.domain_hi, Sigma, x0, x1, dt)
    if contract.shape == "mahalanobis_disc":
        assert Wm is not None
        return _mahalanobis_factor(Wm, contract.barrier_param, x0, x1, dt)
    if contract.shape == "euclidean_disc":
        return _euclidean_factor(Sigma, contract.barrier_param, x0, x1, dt)
    raise ValueError(f"unknown contract shape: {contract.shape}")


def _simulate_multi(
    market: Market, contract: Contract, x0_list: list[np.ndarray],
    maturity: float, n_paths: int, n_steps: int, seed: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Simulate several scenarios (different starting x, same random draws).

    Increments are drawn one time step at a time (shape (n_paths//2, 2) per
    step) to keep peak memory O(n_paths) independent of n_steps, and reused
    identically across all scenarios in ``x0_list`` (common random numbers).
    """
    half = n_paths // 2
    rng = np.random.default_rng(seed)
    dt = maturity / n_steps
    sqrt_dt = np.sqrt(dt)
    L = np.linalg.cholesky(market.Sigma)
    b = market.b
    Sigma = market.Sigma
    Wm = market.whitening_matrix() if contract.shape == "mahalanobis_disc" else None

    n_scen = len(x0_list)
    xs = [np.tile(x0.astype(float), (2 * half, 1)) for x0 in x0_list]
    weights = [np.ones(2 * half) for _ in range(n_scen)]

    for _ in range(n_steps):
        N = rng.standard_normal((half, 2))
        incr_half = b * dt + sqrt_dt * (N @ L.T)
        incr_anti = b * dt + sqrt_dt * (-N @ L.T)
        incr = np.concatenate([incr_half, incr_anti], axis=0)
        for i in range(n_scen):
            x_new = xs[i] + incr
            weights[i] *= _survival_factor(contract, Sigma, Wm, xs[i], x_new, dt)
            xs[i] = x_new

    return list(zip(xs, weights))


def mc_price(
    market: Market, contract: Contract, S0: np.ndarray, maturity: float,
    n_paths: int, n_steps: int, seed: int,
) -> float:
    """Single Monte Carlo run: n_paths total paths (n_paths//2 antithetic pairs),
    n_steps time steps, bridge-corrected survival. Returns the discounted price estimate."""
    x0 = _initial_x(S0)
    (x_T, weight), = _simulate_multi(market, contract, [x0], maturity, n_paths, n_steps, seed)
    payoff = contract.payoff_vec(x_T)
    discount = np.exp(-market.r * maturity)
    return float(discount * np.mean(weight * payoff))


def mc_price_with_sem(
    market: Market, contract: Contract, S0: np.ndarray, maturity: float,
    n_paths_per_run: int, n_runs: int, n_steps: int, seed: int,
) -> tuple[float, float]:
    """Runs mc_price n_runs times with seeds seed, seed+1, ..., seed+n_runs-1 (independent runs),
    and returns (mean_price, standard_error_of_the_mean) computed from the n_runs run-level means."""
    prices = np.array([
        mc_price(market, contract, S0, maturity, n_paths_per_run, n_steps, seed + i)
        for i in range(n_runs)
    ])
    mean_price = float(np.mean(prices))
    sem = float(np.std(prices, ddof=1) / np.sqrt(n_runs))
    return mean_price, sem


def mc_deltas(
    market: Market, contract: Contract, S0: np.ndarray, maturity: float,
    n_paths: int, n_steps: int, seed: int, bump_fraction: float,
) -> tuple[float, float, float, float]:
    """Deltas via common random numbers: re-run the SAME underlying standard-normal draws
    (same seed, so the Z-array used is identical) at S0 bumped up and down by bump_fraction
    of spot in each asset in turn, central difference. Returns
    (delta1, delta1_stderr, delta2, delta2_stderr)."""
    S0 = np.asarray(S0, dtype=float)

    S0_1up, S0_1dn = S0.copy(), S0.copy()
    S0_1up[0] *= 1.0 + bump_fraction
    S0_1dn[0] *= 1.0 - bump_fraction

    S0_2up, S0_2dn = S0.copy(), S0.copy()
    S0_2up[1] *= 1.0 + bump_fraction
    S0_2dn[1] *= 1.0 - bump_fraction

    x0_list = [_initial_x(S0_1up), _initial_x(S0_1dn), _initial_x(S0_2up), _initial_x(S0_2dn)]
    results = _simulate_multi(market, contract, x0_list, maturity, n_paths, n_steps, seed)
    discount = np.exp(-market.r * maturity)

    disc_values = [discount * w * contract.payoff_vec(x_T) for x_T, w in results]

    diff1 = (disc_values[0] - disc_values[1]) / (2.0 * S0[0] * bump_fraction)
    diff2 = (disc_values[2] - disc_values[3]) / (2.0 * S0[1] * bump_fraction)

    n = diff1.shape[0]
    delta1 = float(np.mean(diff1))
    delta1_sem = float(np.std(diff1, ddof=1) / np.sqrt(n))
    delta2 = float(np.mean(diff2))
    delta2_sem = float(np.std(diff2, ddof=1) / np.sqrt(n))

    return delta1, delta1_sem, delta2, delta2_sem
