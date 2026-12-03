"""Mathieu spectral pricer for the Euclidean-disc barrier mapped to an ellipse
(paper Sec. 3.3 "Ellipse: Mathieu modes", Sec. 3.4 quadrature, Appendix A).

The Euclidean disc |x| <= R becomes, after the whitening map z = D^{-1/2} P^T x
(Eq. 2.6), an ellipse with semi-axes R/sqrt(d1) and R/sqrt(d2) aligned with the
z-axes (because the map is a rotation followed by an anisotropic scaling, and a
disc is rotation-invariant). The Laplacian separates there in elliptic
coordinates into angular and radial Mathieu functions (Eqs. 3.4-3.11).

Both Mathieu families are built from the same three-term recurrence, cast as a
symmetric tridiagonal eigenproblem per symmetry class (Appendix A, Table A.1),
which avoids both the wrong-characteristic-value intervals of SciPy's Mathieu
routines and the ill-conditioned cosh series (Remark 3.1).
"""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import brentq
from scipy.special import jv, jvp

from src.greeks import price_and_greeks
from src.payoffs import Contract
from src.transform import Market

# ---------------------------------------------------------------------------
# Symmetry-class tridiagonal construction (paper Appendix A, Table A.1)
# ---------------------------------------------------------------------------
# Four classes, indexed k = 0, 1, 2, ...:
#   even_even: ce_{2k}        (orders 0, 2, 4, ...)
#   odd_even:  ce_{2k+1}      (orders 1, 3, 5, ...)
#   odd_odd:   se_{2k+1}      (orders 1, 3, 5, ...)
#   even_odd:  se_{2k+2}      (orders 2, 4, 6, ...)


def _order_of_index(cls: str, k: int) -> int:
    """Mathieu order n (also the Fourier harmonic r) at tridiagonal index k."""
    if cls == "even_even":
        return 2 * k
    if cls in ("odd_even", "odd_odd"):
        return 2 * k + 1
    if cls == "even_odd":
        return 2 * k + 2
    raise ValueError(cls)


def _index_of_order(cls: str, n: int) -> int:
    if cls == "even_even":
        return n // 2
    if cls in ("odd_even", "odd_odd"):
        return (n - 1) // 2
    if cls == "even_odd":
        return n // 2 - 1
    raise ValueError(cls)


def _class_and_index(n: int, kind: str) -> tuple[str, int]:
    """The symmetry class and within-class index of order ``n`` for ``kind``
    in {"ce", "se"} (se_0 does not exist)."""
    if kind == "ce":
        cls = "even_even" if n % 2 == 0 else "odd_even"
    elif kind == "se":
        if n == 0:
            raise ValueError("se_0 does not exist")
        cls = "odd_odd" if n % 2 == 1 else "even_odd"
    else:
        raise ValueError(kind)
    return cls, _index_of_order(cls, n)


def _build_tridiagonal(cls: str, q: float, K: int) -> tuple[np.ndarray, np.ndarray]:
    """Diagonal and off-diagonal of the symmetric tridiagonal matrix T(q)
    (paper Table A.1), truncated to K coefficients."""
    k = np.arange(K)
    if cls == "even_even":
        diag = (2.0 * k) ** 2
    elif cls == "odd_even":
        diag = (2.0 * k + 1.0) ** 2
        diag[0] = 1.0 + q
    elif cls == "odd_odd":
        diag = (2.0 * k + 1.0) ** 2
        diag[0] = 1.0 - q
    elif cls == "even_odd":
        diag = (2.0 * k + 2.0) ** 2
    else:
        raise ValueError(cls)
    off = np.full(K - 1, q, dtype=float)
    if cls == "even_even" and K > 1:
        off[0] = np.sqrt(2.0) * q  # symmetrising rescale A0 -> sqrt(2) A0 (paper App. A)
    return diag.astype(float), off


def _solve_class(cls: str, q: float, n_needed: int,
                  trunc_tol: float = 1e-15, K_cap: int = 4096) -> tuple[np.ndarray, np.ndarray]:
    """Characteristic values and Fourier-coefficient eigenvectors of class
    ``cls`` at parameter q, truncated adaptively (paper App. A: K starts at
    max(2n+16, 32) and doubles until the last coefficient of the needed order
    falls below 1e-15 of its largest)."""
    idx_needed = _index_of_order(cls, n_needed)
    K = max(2 * n_needed + 16, 32)
    while True:
        diag, off = _build_tridiagonal(cls, q, K)
        w, v = eigh_tridiagonal(diag, off)
        vec = v[:, idx_needed]
        vmax = np.max(np.abs(vec))
        if vmax == 0.0 or (abs(vec[-1]) < trunc_tol * vmax) or K >= K_cap:
            return w, v
        K *= 2


def _actual_coeffs(cls: str, vec: np.ndarray) -> np.ndarray:
    """Undo the sqrt(2) rescale of A0 in the even_even class (paper App. A),
    giving the Fourier coefficients in their natural normalisation."""
    coeffs = vec.copy()
    if cls == "even_even":
        coeffs[0] = vec[0] / np.sqrt(2.0)
    return coeffs


def _fix_sign(cls: str, kind: str, coeffs: np.ndarray) -> np.ndarray:
    """Fix the eigenvector sign so ce_n(0,q) > 0 and se_n'(0,q) > 0 (paper
    Sec. 3.3), keeping a sign change in the root scan a genuine root."""
    K = len(coeffs)
    harmonics = np.array([_order_of_index(cls, k) for k in range(K)], dtype=float)
    if kind == "ce":
        val0 = np.sum(coeffs)
    else:
        val0 = np.sum(coeffs * harmonics)
    return -coeffs if val0 < 0 else coeffs


# ---------------------------------------------------------------------------
# Angular functions ce_n(nu,q), se_n(nu,q) and their nu-derivative
# ---------------------------------------------------------------------------

def _angular_value_dnu(cls: str, kind: str, coeffs: np.ndarray, nu):
    """ce_n(nu,q) or se_n(nu,q) and its derivative, from the Fourier
    coefficients (paper Eq. 3.9 series), at scalar or array nu."""
    K = len(coeffs)
    harmonics = np.array([_order_of_index(cls, k) for k in range(K)], dtype=float)
    nu_arr = np.atleast_1d(np.asarray(nu, dtype=float))
    angle = harmonics[:, None] * nu_arr[None, :]
    if kind == "ce":
        trig, dtrig = np.cos(angle), -harmonics[:, None] * np.sin(angle)
    else:
        trig, dtrig = np.sin(angle), harmonics[:, None] * np.cos(angle)
    val = coeffs @ trig
    dval = coeffs @ dtrig
    if np.ndim(nu) == 0:
        return float(val[0]), float(dval[0])
    return val.reshape(np.shape(nu)), dval.reshape(np.shape(nu))


# ---------------------------------------------------------------------------
# Radial functions Ce_n(mu,q), Se_n(mu,q) and their mu-derivative, from the
# Bessel-product series (paper Eq. 3.11, Appendix A Eqs. A.5-A.8).
# ---------------------------------------------------------------------------

def _radial_value_dmu(cls: str, kind: str, n: int, coeffs: np.ndarray, mu,
                       q: float, want_dmu: bool = True):
    """Ce_n/Se_n (and mu-derivative) from the Bessel-product series (Eq. 3.11,
    App. A Eqs. A.5-A.8), vectorized over the Fourier index k (array order,
    broadcasting against mu via scipy's ufunc jv/jvp) instead of a Python loop:
    same series, evaluated with batched special-function calls for speed."""
    mu_arr = np.atleast_1d(np.asarray(mu, dtype=float))
    sqrtq = np.sqrt(q)
    u1 = sqrtq * np.exp(-mu_arr)
    u2 = sqrtq * np.exp(mu_arr)
    du1, du2 = -u1, u2
    K = len(coeffs)
    k = np.arange(K)
    s = np.where(k % 2 == 0, 1.0, -1.0)
    even_ce = kind == "ce" and n % 2 == 0
    odd_se = kind == "se" and n % 2 == 1
    shift = 1 if (kind == "ce" or odd_se) else 2  # neighbour-index offset in A.5-A.8
    minus = kind == "se"  # se series carries a difference, ce an even/odd sum

    k_col = k[:, None]
    u1_row, u2_row = u1[None, :], u2[None, :]
    weight = (s * coeffs)[:, None]

    if even_ce:
        Jk1, Jk2 = jv(k_col, u1_row), jv(k_col, u2_row)
        val = (weight * Jk1 * Jk2).sum(axis=0)
        if want_dmu:
            Jk1p, Jk2p = jvp(k_col, u1_row, 1), jvp(k_col, u2_row, 1)
            dterms = Jk1p * du1[None, :] * Jk2 + Jk1 * Jk2p * du2[None, :]
            dval = (weight * dterms).sum(axis=0)
        else:
            dval = np.zeros_like(val)
    else:
        ks_col = (k + shift)[:, None]
        Jk1, Jk1n = jv(k_col, u1_row), jv(ks_col, u1_row)
        Jk2, Jk2n = jv(k_col, u2_row), jv(ks_col, u2_row)
        term = (Jk1 * Jk2n - Jk1n * Jk2) if minus else (Jk1 * Jk2n + Jk1n * Jk2)
        val = (weight * term).sum(axis=0)
        if want_dmu:
            Jk1p, Jk1np = jvp(k_col, u1_row, 1), jvp(ks_col, u1_row, 1)
            Jk2p, Jk2np = jvp(k_col, u2_row, 1), jvp(ks_col, u2_row, 1)
            d1 = Jk1p * du1[None, :] * Jk2n + Jk1 * Jk2np * du2[None, :]
            d2 = Jk1np * du1[None, :] * Jk2 + Jk1n * Jk2p * du2[None, :]
            dterms = (d1 - d2) if minus else (d1 + d2)
            dval = (weight * dterms).sum(axis=0)
        else:
            dval = np.zeros_like(val)

    if np.ndim(mu) == 0:
        return float(val[0]), float(dval[0])
    return val.reshape(np.shape(mu)), dval.reshape(np.shape(mu))


def _count_interior_zeros(cls: str, kind: str, n: int, coeffs: np.ndarray,
                           mu0: float, q: float, n_probe: int = 300) -> int:
    mus = np.linspace(1e-6, mu0 - 1e-6, n_probe)
    vals, _ = _radial_value_dmu(cls, kind, n, coeffs, mus, q, want_dmu=False)
    signs = np.sign(vals)
    signs[signs == 0.0] = 1.0
    return int(np.sum(np.abs(np.diff(signs)) > 0))


# ---------------------------------------------------------------------------
# Root scan (paper Sec. 3.3, Eq. 3.8): roots of Ce_n(mu0,q)=0 / Se_n(mu0,q)=0
# ---------------------------------------------------------------------------

@dataclass
class _ScanResult:
    roots: list[float]
    feasible_at_qmax: bool


def _scan_roots(n: int, kind: str, mu0: float, q_max: float, q_floor: float,
                 points_per_unit: float, tol: float) -> _ScanResult:
    cls, idx = _class_and_index(n, kind)

    def evaluate(q: float) -> tuple[float, bool]:
        w, v = _solve_class(cls, q, n)
        coeffs = _fix_sign(cls, kind, _actual_coeffs(cls, v[:, idx]))
        radial, _ = _radial_value_dmu(cls, kind, n, coeffs, mu0, q, want_dmu=False)
        a_n = w[idx]
        feasible = a_n < 2.0 * q * np.cosh(2.0 * mu0)
        return radial, feasible

    n_pts = max(int(points_per_unit * (q_max - q_floor)), 2)
    qs = np.linspace(q_floor, q_max, n_pts)
    vals = np.empty(n_pts)
    feas = np.empty(n_pts, dtype=bool)
    for i, q in enumerate(qs):
        vals[i], feas[i] = evaluate(q)

    roots: list[float] = []
    for i in range(n_pts - 1):
        if not (feas[i] and feas[i + 1]):
            continue
        if vals[i] == 0.0:
            roots.append(float(qs[i]))
            continue
        if vals[i] * vals[i + 1] < 0.0:
            root = brentq(lambda q: evaluate(q)[0], qs[i], qs[i + 1], xtol=tol)
            roots.append(float(root))
    return _ScanResult(roots, bool(feas[-1]))


def _fundamental_lambda(c: float, mu0: float, q_floor: float,
                         points_per_unit: float, tol: float,
                         q_max_start: float = 50.0) -> float:
    """lambda_1 = 2*sqrt(q_1)/c of the fundamental mode ce_0, found by doubling
    the scan range until a root appears (paper Sec. 3.3 mode-selection)."""
    q_max = q_max_start
    while q_max < 1e6:
        result = _scan_roots(0, "ce", mu0, q_max, q_floor, points_per_unit, tol)
        if result.roots:
            return 2.0 * np.sqrt(min(result.roots)) / c
        q_max *= 2.0
    raise RuntimeError("fundamental Mathieu root not found in the bootstrap range")


def enumerate_mathieu_modes(c: float, mu0: float, tau_min: float, epsilon: float,
                             n_max_cap: int = 60, q_floor: float = 0.1,
                             points_per_unit: float = 15.0, tol: float = 1e-10
                             ) -> tuple[list[tuple], float]:
    """Every Mathieu mode with lambda^2 < Lambda (paper Sec. 3.3, same
    selection rule as the Bessel disc, Sec. 3.2). Returns a list of
    (n, kind, q, lam, m_index) and the retained cutoff Lambda."""
    lam1 = _fundamental_lambda(c, mu0, q_floor, points_per_unit, tol)
    Lambda = lam1 ** 2 + (2.0 / tau_min) * np.log(1.0 / epsilon)
    q_max = c ** 2 * Lambda / 4.0

    modes: list[tuple] = []
    for n in range(n_max_cap):
        kinds = ("ce",) if n == 0 else ("ce", "se")
        any_feasible = False
        for kind in kinds:
            result = _scan_roots(n, kind, mu0, q_max, q_floor, points_per_unit, tol)
            any_feasible = any_feasible or result.feasible_at_qmax
            for m_idx, q_root in enumerate(result.roots):
                lam = 2.0 * np.sqrt(q_root) / c
                if lam ** 2 < Lambda:
                    modes.append((n, kind, q_root, lam, m_idx))
        if not any_feasible and n > 0:
            break
    if not modes:
        raise RuntimeError("no Mathieu modes found: check the barrier shape")
    return modes, Lambda


# ---------------------------------------------------------------------------
# Pricer
# ---------------------------------------------------------------------------

class MathieuEllipsePricer:
    """Spectral pricer for an ellipse in whitened coordinates (Euclidean
    Mahalanobis-free disc barrier in log-return space)."""

    def __init__(self, market: Market, contract: Contract,
                 n_mu: int = 50, n_nu: int = 96,
                 epsilon: float = 1e-6, tau_min_fraction: float = 0.25,
                 maturity: float = 1.0, n_max_cap: int = 60,
                 q_floor: float = 0.1, points_per_unit: float = 15.0,
                 root_tol: float = 1e-10) -> None:
        assert contract.shape == "euclidean_disc"
        self.market = market
        self.contract = contract
        self.R = contract.barrier_param
        self.P, self.d = market.whitening()
        self.Wm = market.whitening_matrix()

        a1 = self.R / np.sqrt(self.d[0])  # major semi-axis, along z1 (paper Sec. 2.4)
        a2 = self.R / np.sqrt(self.d[1])  # minor semi-axis, along z2
        assert a1 >= a2 > 0.0, "whitening eigenvalues must be sorted ascending"
        ratio = self.d[0] / self.d[1]
        assert ratio < 0.93, (
            f"eigenvalue ratio {ratio:.3f} is too close to 1 for the Mathieu "
            "root scan's floor q=0.1 (paper Sec. 3.3): the barrier is nearly "
            "circular; use the Bessel pricer instead."
        )
        self.c = float(np.sqrt(a1 ** 2 - a2 ** 2))
        self.mu0 = float(np.arctanh(a2 / a1))

        tau_min = tau_min_fraction * maturity
        mode_specs, self.Lambda = enumerate_mathieu_modes(
            self.c, self.mu0, tau_min, epsilon, n_max_cap, q_floor, points_per_unit, root_tol)
        self.mode_specs = mode_specs
        self.n_modes = len(mode_specs)
        self.lam = np.array([m[3] for m in mode_specs])

        self._assemble_mode_coefficients()
        self._build_quadrature(n_mu, n_nu)
        self._normalize_modes()
        self._check_no_duplicate_modes()

    # ------------------------------------------------------------------
    def _assemble_mode_coefficients(self) -> None:
        self._coeffs_list: list[tuple[str, np.ndarray]] = []
        for n, kind, q, lam, m_idx in self.mode_specs:
            cls, idx = _class_and_index(n, kind)
            _, v = _solve_class(cls, q, n)
            coeffs = _fix_sign(cls, kind, _actual_coeffs(cls, v[:, idx]))
            zeros = _count_interior_zeros(cls, kind, n, coeffs, self.mu0, q)
            assert zeros == m_idx, (
                f"mode (n={n}, {kind}, root #{m_idx}) has {zeros} interior "
                f"zeros, expected {m_idx} (paper Sec. 3.3 root-acceptance check)"
            )
            self._coeffs_list.append((cls, coeffs))

    def _build_quadrature(self, n_mu: int, n_nu: int) -> None:
        nodes, weights = np.polynomial.legendre.leggauss(n_mu)
        mu = 0.5 * self.mu0 * (nodes + 1.0)
        w_mu = 0.5 * self.mu0 * weights
        nu = 2.0 * np.pi * np.arange(n_nu) / n_nu
        d_nu = 2.0 * np.pi / n_nu
        self.mu_grid, self.nu_grid = mu, nu
        self.w_mu, self.d_nu = w_mu, d_nu

        Mu_mesh, Nu_mesh = np.meshgrid(mu, nu, indexing="ij")  # (n_mu, n_nu)
        J = self.c ** 2 * (np.sinh(Mu_mesh) ** 2 + np.sin(Nu_mesh) ** 2)
        self._area_weight = w_mu[:, None] * d_nu * J

        psi_grid = np.empty((self.n_modes, n_mu, n_nu))
        for i, (n, kind, q, lam, m_idx) in enumerate(self.mode_specs):
            cls, coeffs = self._coeffs_list[i]
            M_vals, _ = _radial_value_dmu(cls, kind, n, coeffs, mu, q, want_dmu=False)
            Phi_vals, _ = _angular_value_dnu(cls, kind, coeffs, nu)
            psi_grid[i] = M_vals[:, None] * Phi_vals[None, :]
        self._psi_grid = psi_grid

    def _normalize_modes(self) -> None:
        norm2 = np.einsum("imn,mn->i", self._psi_grid ** 2, self._area_weight)
        self._norm = np.sqrt(norm2)
        self._psi_grid_hat = self._psi_grid / self._norm[:, None, None]

    def check_gram_identity(self) -> float:
        """Max deviation of the weighted Gram matrix from identity (paper Sec. 3.4)."""
        flat = (self._psi_grid_hat * self._area_weight).reshape(self.n_modes, -1)
        flat2 = self._psi_grid_hat.reshape(self.n_modes, -1)
        gram = flat @ flat2.T
        return float(np.max(np.abs(gram - np.eye(self.n_modes))))

    def _check_no_duplicate_modes(self, tol: float = 0.999) -> None:
        gram_off = self.check_gram_identity_offdiag_matrix()
        max_off = float(np.max(np.abs(gram_off)))
        assert max_off < tol, f"duplicate Mathieu modes detected (overlap {max_off:.4f})"

    def check_gram_identity_offdiag_matrix(self) -> np.ndarray:
        flat = (self._psi_grid_hat * self._area_weight).reshape(self.n_modes, -1)
        flat2 = self._psi_grid_hat.reshape(self.n_modes, -1)
        gram = flat @ flat2.T
        return gram - np.diag(np.diag(gram))

    # ------------------------------------------------------------------
    def project_payoff(self) -> None:
        """Weighted projection (paper Eq. 3.13): coefficients are area-weighted
        inner products on the quadrature grid, not an unweighted least-squares
        fit (Eq. 3.14, shown in Sec. 6.5 to be unstable under refinement)."""
        beta, _ = self.market.beta_gamma()
        x = self._grid_points_x()
        g = self.contract.payoff_vec(x)
        g_tilde = g * np.exp(-(beta[0] * x[..., 0] + beta[1] * x[..., 1]))
        self.coeffs = np.einsum("mn,mn,imn->i", g_tilde, self._area_weight, self._psi_grid_hat)

    def _grid_points_x(self) -> np.ndarray:
        Mu_mesh, Nu_mesh = np.meshgrid(self.mu_grid, self.nu_grid, indexing="ij")
        z1 = self.c * np.cosh(Mu_mesh) * np.cos(Nu_mesh)
        z2 = self.c * np.sinh(Mu_mesh) * np.sin(Nu_mesh)
        z = np.stack([z1, z2], axis=-1)
        return z @ (np.diag(np.sqrt(self.d)) @ self.P.T)  # x = P D^{1/2} z

    def project_payoff_unweighted(self) -> np.ndarray:
        """Unweighted least-squares fit (paper Eq. 3.14), kept only for the
        Section 6.5 ablation against the weighted projection (3.13); never
        used for production pricing."""
        beta, _ = self.market.beta_gamma()
        x = self._grid_points_x()
        g = self.contract.payoff_vec(x)
        g_tilde = g * np.exp(-(beta[0] * x[..., 0] + beta[1] * x[..., 1]))
        A = self._psi_grid_hat.reshape(self.n_modes, -1).T
        b = g_tilde.reshape(-1)
        coeffs, *_ = np.linalg.lstsq(A, b, rcond=None)
        return coeffs

    # ------------------------------------------------------------------
    def _invert_elliptic(self, z: np.ndarray) -> tuple[float, float]:
        """Elliptic coordinates (mu, nu) of a whitened point z, from the
        complex inverse of z1 + i z2 = c cosh(mu + i nu) (paper Eq. 3.4)."""
        w = complex(float(z[0]), float(z[1])) / self.c
        val = np.arccosh(w)
        mu, nu = float(val.real), float(val.imag)
        if nu < 0.0:
            nu += 2.0 * np.pi
        return mu, nu

    def _mode_values_and_grad_z(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mu, nu = self._invert_elliptic(z)
        h2 = self.c ** 2 * (np.sinh(mu) ** 2 + np.sin(nu) ** 2)
        assert h2 > 1e-10, "evaluation point too close to the elliptic foci"
        dz1_dmu = self.c * np.sinh(mu) * np.cos(nu)
        dz2_dmu = self.c * np.cosh(mu) * np.sin(nu)
        dz1_dnu = -self.c * np.cosh(mu) * np.sin(nu)
        dz2_dnu = self.c * np.sinh(mu) * np.cos(nu)

        psi = np.empty(self.n_modes)
        grad = np.empty((self.n_modes, 2))
        for i, (n, kind, q, lam, m_idx) in enumerate(self.mode_specs):
            cls, coeffs = self._coeffs_list[i]
            M, dM = _radial_value_dmu(cls, kind, n, coeffs, mu, q)
            Phi, dPhi = _angular_value_dnu(cls, kind, coeffs, nu)
            psi[i] = M * Phi
            dpsi_dmu = dM * Phi
            dpsi_dnu = M * dPhi
            grad[i, 0] = (dpsi_dmu * dz1_dmu + dpsi_dnu * dz1_dnu) / h2
            grad[i, 1] = (dpsi_dmu * dz2_dmu + dpsi_dnu * dz2_dnu) / h2
        psi /= self._norm
        grad /= self._norm[:, None]
        return psi, grad

    # ------------------------------------------------------------------
    def u_and_grad_x(self, x: np.ndarray, tau: float) -> tuple[float, np.ndarray]:
        z = self.Wm @ x
        psi, grad_z = self._mode_values_and_grad_z(z)
        decay = np.exp(-0.5 * self.lam ** 2 * tau)
        w = self.coeffs * decay
        u = float(np.dot(w, psi))
        grad_z_sum = grad_z.T @ w
        grad_x = self.Wm.T @ grad_z_sum
        return u, grad_x

    def du_dtau(self, x: np.ndarray, tau: float) -> float:
        z = self.Wm @ x
        psi, _ = self._mode_values_and_grad_z(z)
        decay = np.exp(-0.5 * self.lam ** 2 * tau)
        return float(np.dot(-0.5 * self.lam ** 2 * self.coeffs * decay, psi))

    def price(self, S1: float, S2: float, tau: float, S0: np.ndarray) -> float:
        x = np.array([np.log(S1 / S0[0]), np.log(S2 / S0[1])])
        u, _ = self.u_and_grad_x(x, tau)
        beta, gamma_exp = self.market.beta_gamma()
        G = np.exp(beta @ x + gamma_exp * tau)
        return float(G * u)

    def price_and_greeks(self, S1: float, S2: float, tau: float, S0: np.ndarray) -> dict:
        x = np.array([np.log(S1 / S0[0]), np.log(S2 / S0[1])])
        return price_and_greeks(self.market, x, tau, S0, self.u_and_grad_x, self.du_dtau)

    def survival_probability(self, S1: float, S2: float, tau: float, S0: np.ndarray) -> float:
        """S(x, tau) = e^{r tau} V_1(x, tau) with payoff g = 1 (Remark 4.1)."""
        ones = Contract("survival", lambda x: 1.0, lambda X: np.ones(X.shape[:-1]),
                         self.contract.domain_lo, self.contract.domain_hi,
                         self.contract.shape, self.contract.barrier_param)
        saved_payoff, saved_coeffs = self.contract, getattr(self, "coeffs", None)
        self.contract = ones
        self.project_payoff()
        price = self.price(S1, S2, tau, S0)
        self.contract = saved_payoff
        if saved_coeffs is not None:
            self.coeffs = saved_coeffs
        return float(np.exp(self.market.r * tau) * price)
