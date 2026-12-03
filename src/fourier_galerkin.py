"""Fourier-Galerkin spectral pricer for rectangular barriers (paper Sec. 3.1).

Builds the Galerkin matrix H of Eq. 3.2 for the sine-product basis of Eq. 3.1
in closed form (no quadrature needed for the matrix entries, since the
required inner products of sines and cosines over the unit square have an
elementary closed form), diagonalizes it, projects the payoff by trapezoidal
quadrature (Sec. 3.1), and prices through the modal sum (Eq. 4.1).
"""

from dataclasses import dataclass

import numpy as np
import scipy.linalg

from src.greeks import price_and_greeks
from src.payoffs import Contract
from src.transform import Market


def _sin_cos_integral(n: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Closed form of I(n, m) = int_0^1 sin(n*pi*xi) cos(m*pi*xi) dxi for
    positive integers n, m (broadcasts over arrays), used to assemble the
    cross-derivative block of the Galerkin matrix (Eq. 3.2) without
    quadrature. Zero whenever n + m is even (n, m same parity)."""
    n = np.asarray(n, dtype=float)
    m = np.asarray(m, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        term_sum = (1.0 - (-1.0) ** (n + m)) / ((n + m) * np.pi)
        term_diff = np.where(n != m, (1.0 - (-1.0) ** (n - m)) / np.where(n != m, (n - m) * np.pi, 1.0), 0.0)
    return 0.5 * (term_sum + term_diff)


@dataclass
class FourierGalerkinPricer:
    """Spectral pricer on a coordinate rectangle in log-return space."""

    market: Market
    contract: Contract
    n_per_side: int

    def __post_init__(self) -> None:
        self.l = self.contract.domain_lo.copy()
        self.W = self.contract.domain_hi - self.contract.domain_lo
        assert np.all(self.W > 0), "rectangle must have positive width on both axes"
        self._build_modes()

    # ------------------------------------------------------------------
    def _build_modes(self) -> None:
        N = self.n_per_side
        W1, W2 = self.W
        n = np.arange(1, N + 1)
        Sx = _sin_cos_integral(n[:, None], n[None, :])  # Sx[n-1, n'-1]
        M1 = Sx * (n[None, :] * np.pi / W1)
        M2 = Sx * (n[None, :] * np.pi / W2)
        a11, a22, a12 = self.market.a11, self.market.a22, self.market.a12
        diag = a11 * (n[:, None] * np.pi / W1) ** 2 + a22 * (n[None, :] * np.pi / W2) ** 2
        H = np.diag(diag.ravel()) - 4.0 * a12 * np.kron(M1, M2)
        asym = np.max(np.abs(H - H.T))
        assert asym < 1e-8 * max(1.0, np.max(np.abs(H))), f"Galerkin matrix not symmetric: {asym}"
        H = 0.5 * (H + H.T)
        lam2_half, V = scipy.linalg.eigh(H)  # ascending eigenvalues = 0.5*lambda_i^2
        lam2_half = np.maximum(lam2_half, 0.0)  # guard tiny negative round-off
        self.half_lambda2 = lam2_half
        self.V = V.reshape(N, N, N * N)  # V[n-1, k-1, mode]
        self.N = N

    # ------------------------------------------------------------------
    def _basis_vectors(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """sin and cos vectors of length N at a single point x, for the
        normalized basis hat_phi = phi / ||phi||, ||phi|| = sqrt(W1 W2)/2."""
        N = self.N
        n = np.arange(1, N + 1)
        xi = (x - self.l) / self.W
        s1 = np.sin(n * np.pi * xi[0])
        s2 = np.sin(n * np.pi * xi[1])
        c1 = np.cos(n * np.pi * xi[0]) * (n * np.pi / self.W[0])
        c2 = np.cos(n * np.pi * xi[1]) * (n * np.pi / self.W[1])
        return s1, s2, c1, c2

    def modes_at(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Psi_i(x) and its gradient (d/dx1, d/dx2), for every retained mode."""
        scale = 2.0 / np.sqrt(self.W[0] * self.W[1])
        s1, s2, c1, c2 = self._basis_vectors(x)
        # Psi_i = scale * s1 . V[:, :, i] . s2
        tmp = np.einsum("n,nkm->km", s1, self.V)  # (N, Nmodes)
        psi = scale * np.einsum("km,k->m", tmp, s2)
        d_x1 = scale * np.einsum("n,nkm,k->m", c1, self.V, s2)
        d_x2 = scale * np.einsum("km,k->m", tmp, c2)
        return psi, np.stack([d_x1, d_x2], axis=-1)

    # ------------------------------------------------------------------
    def project_payoff(self, g_tilde_func) -> None:
        """Trapezoidal projection on M = max(120, 4N) interior points per side
        (paper Sec. 3.1), done in mode batches to bound memory."""
        N = self.N
        M = max(120, 4 * N)
        h1, h2 = self.W / (M + 1)
        j = np.arange(1, M + 1)
        x1 = self.l[0] + j * h1
        x2 = self.l[1] + j * h2
        n = np.arange(1, N + 1)
        scale = 2.0 / np.sqrt(self.W[0] * self.W[1])
        S1 = np.sin(np.outer(n, x1 - self.l[0]) * np.pi / self.W[0])  # (N, M)
        S2 = np.sin(np.outer(n, x2 - self.l[1]) * np.pi / self.W[1])  # (N, M)
        X1, X2 = np.meshgrid(x1, x2, indexing="ij")
        beta, _ = self.market.beta_gamma()
        Xstack = np.stack([X1, X2], axis=-1)
        g_vals = g_tilde_func(Xstack) * np.exp(-(beta[0] * X1 + beta[1] * X2))

        Nmodes = N * N
        batch = max(1, min(Nmodes, 300))
        c = np.zeros(Nmodes)
        norm2 = np.zeros(Nmodes)
        for start in range(0, Nmodes, batch):
            end = min(start + batch, Nmodes)
            V3 = self.V[:, :, start:end]  # (N, N, b)
            tmp = np.einsum("jn,nkm->jkm", S1.T, V3)  # (M, N, b)
            psi_grid = scale * np.einsum("jkm,kl->jlm", tmp, S2)  # (M, M, b)
            c[start:end] = np.einsum("jl,jlm->m", g_vals, psi_grid)
            norm2[start:end] = np.einsum("jlm,jlm->m", psi_grid, psi_grid)
        self.coeffs = c / norm2
        self.mode_norm2 = norm2

    def fit_contract(self) -> None:
        self.project_payoff(self.contract.payoff_vec)

    # ------------------------------------------------------------------
    def u_and_grad(self, x: np.ndarray, tau: float) -> tuple[float, np.ndarray]:
        psi, grad_psi = self.modes_at(x)
        decay = np.exp(-self.half_lambda2 * tau)
        w = self.coeffs * decay
        u = float(np.dot(w, psi))
        grad = grad_psi.T @ w
        return u, grad

    def du_dtau(self, x: np.ndarray, tau: float) -> float:
        psi, _ = self.modes_at(x)
        decay = np.exp(-self.half_lambda2 * tau)
        return float(np.dot(-self.half_lambda2 * self.coeffs * decay, psi))

    def price(self, S1: float, S2: float, tau: float, S0: np.ndarray) -> float:
        x = np.array([np.log(S1 / S0[0]), np.log(S2 / S0[1])])
        u, _ = self.u_and_grad(x, tau)
        beta, gamma_exp = self.market.beta_gamma()
        G = np.exp(beta @ x + gamma_exp * tau)
        return float(G * u)

    def price_and_greeks(self, S1: float, S2: float, tau: float, S0: np.ndarray) -> dict:
        x = np.array([np.log(S1 / S0[0]), np.log(S2 / S0[1])])
        return price_and_greeks(self.market, x, tau, S0, self.u_and_grad, self.du_dtau)
