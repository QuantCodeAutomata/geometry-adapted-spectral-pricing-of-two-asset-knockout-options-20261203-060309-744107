"""Finite-difference benchmark solver for two-asset knockout options
(paper Section 5.1).

Independent cross-check of the spectral prices: we solve the same heat
equation the spectral pricers solve, but with Crank-Nicolson finite
differences (and Rannacher start-up, to damp the spurious oscillations CN
produces on a non-smooth payoff), in two different coordinate systems:

* Curved barriers (``mahalanobis_disc``, ``euclidean_disc``): the domain is
  solved in the WHITENED coordinates ``z = W @ x`` (``W`` from
  ``market.cholesky_whitening()``). On a disc/ellipse boundary we use the
  Shortley-Weller non-uniform stencil so the barrier is resolved to its true
  (sub-grid-spacing) location rather than snapped to the nearest grid line.
* Rectangles (``double_no_touch``, ``worst_of_call``, ``spread_call``): the
  domain is solved directly in log-return coordinates ``x``, where the whole
  boundary of the survival rectangle coincides with the grid boundary, so a
  plain uniform-grid stencil suffices.

In both cases we solve for the EXPONENTIALLY TRANSFORMED unknown ``u``
(paper Eq. 2.4), i.e. the same ``u`` the spectral pricers solve for
(``u(x, 0) = g_tilde(x) = g(x) * exp(-beta.x)``), not for the raw
(drift-and-discount-bearing) price ``V``. This is a deliberate, purely
algebraic change of dependent variable: a linear change of coordinates
applied to the pure-diffusion operator for ``u`` cannot reintroduce a drift
term (whitening maps ``Sigma`` to the identity exactly), so in whitened
coordinates ``u`` satisfies the plain scaled Laplace heat equation
``d_tau u = 0.5 * Laplacian_z u`` with NO drift and NO discount term. This
is exactly what the existing Bessel-disc spectral pricer assumes (its modes
decay as ``exp(-0.5 * lambda^2 * tau)`` with no ``r`` or drift dependence
at all, see ``src/bessel_disc.py``), and it matches the instruction that the
rectangle solve must use "exactly the same u as the Fourier-Galerkin
pricer". Working with ``u`` instead of ``V`` also means the discretized
generator is a pure, drift-free diffusion operator, so the Shortley-Weller /
5-point Laplacian stencils used below have non-negative off-diagonal
entries unconditionally (no drift-dominance condition to check).

Greeks are then recovered from ``u`` and its spatial derivatives at the spot
via the same product-rule algebra as ``src/greeks.py`` (``V = G * u`` with
``G = exp(beta.x + gamma*tau)``), with the second-derivative (gamma) terms
obtained in closed form from the discrete Hessian of ``u`` (the natural
finite-difference analogue of the analytic Hessian), rather than from the
``h = 1e-4`` central-difference-of-the-gradient trick ``src/greeks.py`` uses
for the spectral bases (which have an analytic gradient but no analytic
Hessian).
"""

from __future__ import annotations

import numpy as np
import scipy.sparse
import scipy.sparse.linalg

from src.config import FD_RANNACHER_STEPS
from src.payoffs import Contract
from src.transform import Market

_EPS_REL = 1e-9  # relative tolerance used to decide "no barrier crossing within one grid step"


# =============================================================================
# Small shared algebra: price/Greeks from (u, grad_x u, Hess_x u, du/dtau) at spot
# =============================================================================
def _price_and_greeks_from_u(
    market: Market,
    S0: np.ndarray,
    maturity: float,
    u0: float,
    grad_x: np.ndarray,
    hess_x: np.ndarray,
    du_dtau: float,
) -> dict[str, float]:
    """Closed-form price and Greeks at the spot (x = 0), given u and its
    x-space gradient/Hessian there, following the product rule V = G * u.

    Derivation (x_i = ln(S_i / S0_i), so d/dS_i = (1/S_i) d/dx_i, and
    G(x, tau) = exp(beta.x + gamma_exp * tau) so dG/dx_i = beta_i * G):

        dV/dS_i = (G/S_i) * (beta_i*u + u_i) =: (G/S_i) * f_i

        d^2V/dS_i dS_j (i != j) = (G/(S_i S_j)) *
            [beta_i*beta_j*u + beta_j*u_i + beta_i*u_j + u_ij]

        d^2V/dS_i^2 = (G/S_i^2) *
            [beta_i^2*u + 2*beta_i*u_i + u_ii - (beta_i*u + u_i)]

    the extra "- (beta_i*u + u_i)" term in the diagonal case comes from
    differentiating the 1/S_i prefactor itself (absent for i != j, where
    1/S_i does not depend on S_j); omitting it would silently break the
    diagonal gammas while leaving the (symmetric) off-diagonal one correct.

        theta = -G * (gamma_exp * u + du/dtau)
    """
    beta, gamma_exp = market.beta_gamma()
    G = float(np.exp(gamma_exp * maturity))  # beta @ 0 == 0 at the spot
    u1, u2 = grad_x
    u11, u22, u12 = hess_x[0, 0], hess_x[1, 1], hess_x[0, 1]
    b1, b2 = beta

    V = G * u0
    f1 = b1 * u0 + u1
    f2 = b2 * u0 + u2
    delta1 = (G / S0[0]) * f1
    delta2 = (G / S0[1]) * f2
    gamma11 = (G / S0[0] ** 2) * (b1 * b1 * u0 + 2.0 * b1 * u1 + u11 - f1)
    gamma22 = (G / S0[1] ** 2) * (b2 * b2 * u0 + 2.0 * b2 * u2 + u22 - f2)
    gamma12 = (G / (S0[0] * S0[1])) * (b1 * b2 * u0 + b2 * u1 + b1 * u2 + u12)
    theta = -G * (gamma_exp * u0 + du_dtau)

    return {
        "price": V,
        "delta1": delta1,
        "delta2": delta2,
        "gamma11": gamma11,
        "gamma22": gamma22,
        "gamma12": gamma12,
        "theta": theta,
    }


# =============================================================================
# Crank-Nicolson time stepping with Rannacher start-up (shared by both grids)
# =============================================================================
def _cn_rannacher(A: scipy.sparse.spmatrix, V0: np.ndarray, dt: float, n_steps: int) -> np.ndarray:
    """Advance V0 forward in tau by n_steps of size dt, solving
    d_tau V = A @ V, using Crank-Nicolson with Rannacher start-up: the first
    FD_RANNACHER_STEPS full CN steps are replaced by 2*FD_RANNACHER_STEPS
    implicit-Euler half-steps of size dt/2 (paper Sec. 5.1)."""
    n = A.shape[0]
    I = scipy.sparse.identity(n, format="csc")
    A_csc = A.tocsc()

    n_rannacher = min(FD_RANNACHER_STEPS, n_steps)
    M_half = (I - (0.5 * dt) * A_csc).tocsc()
    lu_half = scipy.sparse.linalg.splu(M_half)

    V = V0.copy()
    for _ in range(2 * n_rannacher):
        V = lu_half.solve(V)

    n_remaining = n_steps - n_rannacher
    if n_remaining > 0:
        M_imp = (I - 0.5 * dt * A_csc).tocsc()
        M_exp = (I + 0.5 * dt * A_csc).tocsc()
        lu_full = scipy.sparse.linalg.splu(M_imp)
        for _ in range(n_remaining):
            V = lu_full.solve(M_exp @ V)
    return V


# =============================================================================
# Part (A): curved barriers (Mahalanobis / Euclidean discs), whitened grid
# =============================================================================
def _barrier_param_in_z(market: Market, contract: Contract) -> float:
    R = contract.barrier_param
    if contract.shape == "mahalanobis_disc":
        return float(R)
    if contract.shape == "euclidean_disc":
        _, d = market.whitening()
        return float(R * np.max(1.0 / np.sqrt(d)))
    raise ValueError(f"unsupported curved-barrier shape: {contract.shape}")


def _inside_curved(contract: Contract, L: np.ndarray, Z1: np.ndarray, Z2: np.ndarray) -> np.ndarray:
    """Vectorized survival test in whitened coordinates z = (Z1, Z2)."""
    R = contract.barrier_param
    if contract.shape == "mahalanobis_disc":
        return Z1 * Z1 + Z2 * Z2 <= R * R
    # euclidean_disc: barrier is |x| <= R with x = L @ z
    X1 = L[0, 0] * Z1 + L[0, 1] * Z2
    X2 = L[1, 0] * Z1 + L[1, 1] * Z2
    return X1 * X1 + X2 * X2 <= R * R


def _line_circle_roots(contract: Contract, L: np.ndarray, axis: int, other: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For the family of grid lines along `axis` at the given array of fixed
    values of the other coordinate, return (t1, t2), the two z-values (t1 <=
    t2) along that axis where the line crosses the barrier. NaN where the
    line does not intersect the barrier at all."""
    R = contract.barrier_param
    if contract.shape == "mahalanobis_disc":
        a = 1.0
        b = np.zeros_like(other)
        c = other * other - R * R
    else:  # euclidean_disc: x(t) = L[:, axis] * t + L[:, 1-axis] * other
        Lk = L[:, axis]
        Lo = L[:, 1 - axis]
        a = float(Lk @ Lk)
        b = 2.0 * (Lk @ Lo) * other
        c = (Lo @ Lo) * other * other - R * R
    disc = b * b - 4.0 * a * c
    with np.errstate(invalid="ignore"):
        sq = np.sqrt(np.where(disc >= 0, disc, np.nan))
    t1 = (-b - sq) / (2.0 * a)
    t2 = (-b + sq) / (2.0 * a)
    return t1, t2


def solve_curved(market: Market, contract: Contract, m: int, n_steps: int, S0: np.ndarray, maturity: float) -> dict:
    """Second-order Crank-Nicolson / Shortley-Weller benchmark for curved
    (disc) barriers, solved in whitened coordinates z = W @ x."""
    assert contract.shape in ("mahalanobis_disc", "euclidean_disc"), contract.shape
    beta, _ = market.beta_gamma()
    W = market.cholesky_whitening()
    L = np.linalg.inv(W)  # x = L @ z

    half_width = 1.3 * _barrier_param_in_z(market, contract)
    h = half_width / m
    k = np.arange(-m, m + 1)
    Z1 = k * h
    Z2 = k * h
    n_side = 2 * m + 1
    Zg1, Zg2 = np.meshgrid(Z1, Z2, indexing="ij")  # Zg1[i, j] = Z1[i], Zg2[i, j] = Z2[j]

    inside = _inside_curved(contract, L, Zg1, Zg2)
    assert inside[m, m], "the spot z=0 must lie inside the barrier"

    idx_grid = np.full((n_side, n_side), -1, dtype=np.int64)
    ii, jj = np.where(inside)
    n_unknowns = ii.size
    idx_grid[ii, jj] = np.arange(n_unknowns)

    # Shortley-Weller distances, vectorized over whole rows (axis=0, varying
    # z1 at fixed z2) and whole columns (axis=1, varying z2 at fixed z1).
    t1_rows, t2_rows = _line_circle_roots(contract, L, 0, Z2)  # indexed by j
    t1_cols, t2_cols = _line_circle_roots(contract, L, 1, Z1)  # indexed by i

    dm1_full = np.minimum(h, Zg1 - t1_rows[None, :])
    dp1_full = np.minimum(h, t2_rows[None, :] - Zg1)
    dm2_full = np.minimum(h, Zg2 - t1_cols[:, None])
    dp2_full = np.minimum(h, t2_cols[:, None] - Zg2)

    dm1, dp1 = dm1_full[ii, jj], dp1_full[ii, jj]
    dm2, dp2 = dm2_full[ii, jj], dp2_full[ii, jj]
    # Guard against numerical edge cases (should not occur for valid interior nodes).
    dm1, dp1, dm2, dp2 = (np.clip(d, 1e-12, h) for d in (dm1, dp1, dm2, dp2))

    use_m1 = dm1 >= h * (1.0 - _EPS_REL)
    use_p1 = dp1 >= h * (1.0 - _EPS_REL)
    use_m2 = dm2 >= h * (1.0 - _EPS_REL)
    use_p2 = dp2 >= h * (1.0 - _EPS_REL)

    # Off-diagonal entries are non-negative unconditionally here: the drift
    # has already been removed by the exponential transform, so the
    # generator is a pure (Shortley-Weller) discretization of 0.5*Laplacian,
    # which is diffusion-dominant for any h (no CFL-type sign condition).
    row_idx = []
    col_idx = []
    data = []

    p = np.arange(n_unknowns)
    diag = -(1.0 / (dm1 * dp1) + 1.0 / (dm2 * dp2))
    row_idx.append(p)
    col_idx.append(p)
    data.append(diag)

    def _add_neighbor(mask: np.ndarray, neighbor_idx: np.ndarray, coeff: np.ndarray) -> None:
        sel = mask
        row_idx.append(p[sel])
        col_idx.append(neighbor_idx[sel])
        data.append(coeff[sel])

    left_idx = idx_grid[np.clip(ii - 1, 0, n_side - 1), jj]
    right_idx = idx_grid[np.clip(ii + 1, 0, n_side - 1), jj]
    down_idx = idx_grid[ii, np.clip(jj - 1, 0, n_side - 1)]
    up_idx = idx_grid[ii, np.clip(jj + 1, 0, n_side - 1)]

    _add_neighbor(use_m1 & (left_idx >= 0), left_idx, 1.0 / (dm1 * (dm1 + dp1)))
    _add_neighbor(use_p1 & (right_idx >= 0), right_idx, 1.0 / (dp1 * (dm1 + dp1)))
    _add_neighbor(use_m2 & (down_idx >= 0), down_idx, 1.0 / (dm2 * (dm2 + dp2)))
    _add_neighbor(use_p2 & (up_idx >= 0), up_idx, 1.0 / (dp2 * (dm2 + dp2)))

    row_idx = np.concatenate(row_idx)
    col_idx = np.concatenate(col_idx)
    data = np.concatenate(data)
    A = scipy.sparse.coo_matrix((data, (row_idx, col_idx)), shape=(n_unknowns, n_unknowns)).tocsr()

    # Initial condition u(z, 0) = g_tilde(x(z)) = g(x) * exp(-beta.x), x = L @ z.
    Z1i, Z2i = Zg1[ii, jj], Zg2[ii, jj]
    X1i = L[0, 0] * Z1i + L[0, 1] * Z2i
    X2i = L[1, 0] * Z1i + L[1, 1] * Z2i
    Xi = np.stack([X1i, X2i], axis=-1)
    g = contract.payoff_vec(Xi)
    V0 = g * np.exp(-(beta[0] * X1i + beta[1] * X2i))

    dt = maturity / n_steps
    V_final = _cn_rannacher(A, V0, dt, n_steps)

    # Read off price/Greeks at the spot z = 0 (guaranteed a grid node by construction).
    spot_idx = idx_grid[m, m]
    assert spot_idx >= 0

    def _val(i: int, j: int) -> float:
        gi = idx_grid[i, j]
        return float(V_final[gi]) if gi >= 0 else 0.0

    u0 = _val(m, m)
    u_zp1, u_zm1 = _val(m + 1, m), _val(m - 1, m)
    u_zp2, u_zm2 = _val(m, m + 1), _val(m, m - 1)
    u_pp, u_pm, u_mp, u_mm = _val(m + 1, m + 1), _val(m + 1, m - 1), _val(m - 1, m + 1), _val(m - 1, m - 1)

    grad_z = np.array([(u_zp1 - u_zm1) / (2.0 * h), (u_zp2 - u_zm2) / (2.0 * h)])
    hess_z = np.array([
        [(u_zp1 - 2.0 * u0 + u_zm1) / h ** 2, (u_pp - u_pm - u_mp + u_mm) / (4.0 * h ** 2)],
        [(u_pp - u_pm - u_mp + u_mm) / (4.0 * h ** 2), (u_zp2 - 2.0 * u0 + u_zm2) / h ** 2],
    ])

    du_dtau_grid = np.zeros((n_side, n_side))
    du_dtau_grid.ravel()[idx_grid.ravel() >= 0] = (A @ V_final)
    du_dtau0 = float(du_dtau_grid[m, m])

    grad_x = W.T @ grad_z
    hess_x = W.T @ hess_z @ W

    return _price_and_greeks_from_u(market, S0, maturity, u0, grad_x, hess_x, du_dtau0)


# =============================================================================
# Part (B): rectangles, direct log-return grid
# =============================================================================
def _bracket4(coords: np.ndarray, x0: float) -> np.ndarray:
    """Indices of the 4 nodes (2 below, 2 above) bracketing x0 in `coords`,
    clipped so 4 valid indices always exist."""
    n = coords.size
    i0 = int(np.searchsorted(coords, x0)) - 1
    i0 = max(1, min(i0, n - 3))
    return np.array([i0 - 1, i0, i0 + 1, i0 + 2])


def _lagrange_weights(nodes4: np.ndarray, x0: float) -> np.ndarray:
    """Cubic Lagrange interpolation weights at x0 for the 4 nodes."""
    w = np.empty(4)
    for a in range(4):
        num, den = 1.0, 1.0
        for b in range(4):
            if a == b:
                continue
            num *= x0 - nodes4[b]
            den *= nodes4[a] - nodes4[b]
        w[a] = num / den
    return w


def _lagrange_interp2d(grid: np.ndarray, x1_nodes: np.ndarray, x2_nodes: np.ndarray, x0: float, x1: float) -> float:
    i_idx = _bracket4(x1_nodes, x0)
    j_idx = _bracket4(x2_nodes, x1)
    w1 = _lagrange_weights(x1_nodes[i_idx], x0)
    w2 = _lagrange_weights(x2_nodes[j_idx], x1)
    block = grid[np.ix_(i_idx, j_idx)]
    return float(w1 @ block @ w2)


def solve_rectangle(market: Market, contract: Contract, N: int, n_steps: int, S0: np.ndarray, maturity: float) -> dict:
    """Second-order Crank-Nicolson benchmark for rectangular barriers,
    solved directly in log-return coordinates x."""
    assert contract.shape == "rectangle", contract.shape
    beta, _ = market.beta_gamma()
    a11, a22, a12 = market.a11, market.a22, market.a12

    lo, hi = contract.domain_lo, contract.domain_hi
    h1 = (hi[0] - lo[0]) / N
    h2 = (hi[1] - lo[1]) / N
    x1_nodes = lo[0] + h1 * np.arange(N + 1)
    x2_nodes = lo[1] + h2 * np.arange(N + 1)
    assert x1_nodes[0] < 0.0 < x1_nodes[-1], "spot must lie inside the domain"
    assert x2_nodes[0] < 0.0 < x2_nodes[-1], "spot must lie inside the domain"

    n_in = N - 1  # interior nodes per side (i, j = 1..N-1)
    idx_grid = np.full((N + 1, N + 1), -1, dtype=np.int64)
    idx_grid[1:N, 1:N] = np.arange(n_in * n_in).reshape(n_in, n_in)
    n_unknowns = n_in * n_in

    row_idx, col_idx, data = [], [], []
    ii, jj = np.meshgrid(np.arange(1, N), np.arange(1, N), indexing="ij")
    ii, jj = ii.ravel(), jj.ravel()
    p = idx_grid[ii, jj]

    diag = np.full(n_unknowns, -2.0 * a11 / h1 ** 2 - 2.0 * a22 / h2 ** 2)
    row_idx.append(p)
    col_idx.append(p)
    data.append(diag)

    def _add(di: int, dj: int, coeff: float) -> None:
        ni, nj = ii + di, jj + dj
        valid = (ni >= 0) & (ni <= N) & (nj >= 0) & (nj <= N)
        nb = idx_grid[np.clip(ni, 0, N), np.clip(nj, 0, N)]
        sel = valid & (nb >= 0)
        row_idx.append(p[sel])
        col_idx.append(nb[sel])
        data.append(np.full(sel.sum(), coeff))

    _add(-1, 0, a11 / h1 ** 2)
    _add(1, 0, a11 / h1 ** 2)
    _add(0, -1, a22 / h2 ** 2)
    _add(0, 1, a22 / h2 ** 2)
    # Mixed-derivative 4-corner stencil; a neighbor that lies on the
    # rectangle boundary is simply the Dirichlet value 0 (no correction
    # needed, since the whole boundary is grid-aligned here).
    _add(1, 1, a12 / (4.0 * h1 * h2))
    _add(-1, -1, a12 / (4.0 * h1 * h2))
    _add(1, -1, -a12 / (4.0 * h1 * h2))
    _add(-1, 1, -a12 / (4.0 * h1 * h2))

    row_idx = np.concatenate(row_idx)
    col_idx = np.concatenate(col_idx)
    data = np.concatenate(data)
    A = scipy.sparse.coo_matrix((data, (row_idx, col_idx)), shape=(n_unknowns, n_unknowns)).tocsr()

    X1i, X2i = x1_nodes[ii], x2_nodes[jj]
    Xi = np.stack([X1i, X2i], axis=-1)
    g = contract.payoff_vec(Xi)
    V0 = g * np.exp(-(beta[0] * X1i + beta[1] * X2i))

    dt = maturity / n_steps
    V_final = _cn_rannacher(A, V0, dt, n_steps)

    full = np.zeros((N + 1, N + 1))
    full[ii, jj] = V_final
    du_dtau_full = np.zeros((N + 1, N + 1))
    du_dtau_full[ii, jj] = A @ V_final

    # Nodal derivative grids over the interior (boundary neighbors are 0 by
    # Dirichlet, consistent with the matrix assembly above).
    u_x1 = (full[2:, 1:-1] - full[:-2, 1:-1]) / (2.0 * h1)
    u_x2 = (full[1:-1, 2:] - full[1:-1, :-2]) / (2.0 * h2)
    u_x1x1 = (full[2:, 1:-1] - 2.0 * full[1:-1, 1:-1] + full[:-2, 1:-1]) / h1 ** 2
    u_x2x2 = (full[1:-1, 2:] - 2.0 * full[1:-1, 1:-1] + full[1:-1, :-2]) / h2 ** 2
    u_x1x2 = (full[2:, 2:] - full[2:, :-2] - full[:-2, 2:] + full[:-2, :-2]) / (4.0 * h1 * h2)

    inner_x1 = x1_nodes[1:-1]
    inner_x2 = x2_nodes[1:-1]

    u0 = _lagrange_interp2d(full[1:-1, 1:-1], inner_x1, inner_x2, 0.0, 0.0)
    g1 = _lagrange_interp2d(u_x1, inner_x1, inner_x2, 0.0, 0.0)
    g2 = _lagrange_interp2d(u_x2, inner_x1, inner_x2, 0.0, 0.0)
    h11 = _lagrange_interp2d(u_x1x1, inner_x1, inner_x2, 0.0, 0.0)
    h22 = _lagrange_interp2d(u_x2x2, inner_x1, inner_x2, 0.0, 0.0)
    h12 = _lagrange_interp2d(u_x1x2, inner_x1, inner_x2, 0.0, 0.0)
    du_dtau0 = _lagrange_interp2d(du_dtau_full[1:-1, 1:-1], inner_x1, inner_x2, 0.0, 0.0)

    grad_x = np.array([g1, g2])
    hess_x = np.array([[h11, h12], [h12, h22]])

    return _price_and_greeks_from_u(market, S0, maturity, u0, grad_x, hess_x, du_dtau0)


# =============================================================================
# Richardson extrapolation
# =============================================================================
def richardson_extrapolate(values: list[float]) -> dict:
    """Richardson-extrapolate a sequence of prices from grids of increasing
    resolution (each doubling the previous resolution). Uses the finest
    three values: p is estimated from the ratio of successive differences,
    and the extrapolated value / step from the standard two-grid formula
    applied to the two finest grids."""
    assert len(values) >= 3, "need at least 3 grid resolutions to estimate the order"
    v_n2, v_n1, v_n = values[-3], values[-2], values[-1]
    ratio = (v_n2 - v_n1) / (v_n1 - v_n)
    p = float(np.log2(ratio))
    V_R = v_n + (v_n - v_n1) / (2.0 ** p - 1.0)
    e = abs(V_R - v_n)
    return {"price": V_R, "order": p, "extrapolation_step": e}
