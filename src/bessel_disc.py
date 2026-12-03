"""Bessel spectral pricer for the Mahalanobis disc (paper Sec. 3.2, 3.4).

The Mahalanobis barrier x^T Sigma^-1 x <= R^2 becomes, after the whitening
map z = D^{-1/2} P^T x (Eq. 2.6), the Euclidean disc |z| <= R, where the
Laplacian separates in polar coordinates into Bessel eigenfunctions.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import jn_zeros, jv, jvp

from src.greeks import price_and_greeks
from src.payoffs import Contract
from src.transform import Market

_R_EPS = 1e-9  # radius below which the Cartesian center limit is used


@dataclass
class _Mode:
    n: int           # angular order
    branch: str      # "cos" or "sin" ("cos" only for n == 0)
    lam: float       # eigenvalue lambda_{n,m} = j_{n,m} / R


def _enumerate_modes(R: float, Lambda: float, n_max_cap: int = 200) -> list[_Mode]:
    """Every Bessel mode with lambda^2 < Lambda (paper Sec. 3.2 mode selection)."""
    modes: list[_Mode] = []
    for n in range(n_max_cap):
        # enough radial roots to exceed sqrt(Lambda) * R for this order
        m_guess = max(4, int(np.sqrt(Lambda) * R / np.pi) + 4)
        zeros = jn_zeros(n, m_guess)
        while zeros[-1] / R < np.sqrt(Lambda):
            m_guess *= 2
            zeros = jn_zeros(n, m_guess)
        kept = zeros[zeros / R < np.sqrt(Lambda)]
        if kept.size == 0:
            break
        for z in kept:
            lam = z / R
            modes.append(_Mode(n, "cos", lam))
            if n >= 1:
                modes.append(_Mode(n, "sin", lam))
    return modes


class BesselDiscPricer:
    """Spectral pricer for a Euclidean disc in whitened coordinates (Mahalanobis barrier)."""

    def __init__(self, market: Market, contract: Contract,
                 n_r: int = 40, n_theta: int = 96,
                 epsilon: float = 1e-6, tau_min_fraction: float = 0.25,
                 maturity: float = 1.0) -> None:
        assert contract.shape == "mahalanobis_disc"
        self.market = market
        self.contract = contract
        self.R = contract.barrier_param
        self.P, self.d = market.whitening()
        self.Wm = market.whitening_matrix()

        tau_min = tau_min_fraction * maturity
        # First-mode selection pass: Lambda needs lambda_1 itself (paper Sec. 3.2);
        # lambda_1 = j_{0,1}/R is the smallest zero overall, used as a first estimate
        # and then refined once the true smallest eigenvalue is known.
        lam1_guess = jn_zeros(0, 1)[0] / self.R
        Lambda = lam1_guess ** 2 + (2.0 / tau_min) * np.log(1.0 / epsilon)
        modes = _enumerate_modes(self.R, Lambda)
        lam1 = min(m.lam for m in modes)
        Lambda = lam1 ** 2 + (2.0 / tau_min) * np.log(1.0 / epsilon)
        modes = _enumerate_modes(self.R, Lambda)
        self.modes = modes
        self.n_modes = len(modes)
        self.lam = np.array([m.lam for m in modes])

        self._build_quadrature(n_r, n_theta)
        self._normalize_modes()

    # ------------------------------------------------------------------
    def _build_quadrature(self, n_r: int, n_theta: int) -> None:
        nodes, weights = np.polynomial.legendre.leggauss(n_r)
        r = 0.5 * self.R * (nodes + 1.0)       # map (-1,1) -> (0,R)
        w_r = 0.5 * self.R * weights
        theta = 2.0 * np.pi * np.arange(n_theta) / n_theta
        d_theta = 2.0 * np.pi / n_theta
        self.r_grid, self.theta_grid = r, theta
        self.w_r, self.d_theta = w_r, d_theta

        R_mesh, T_mesh = np.meshgrid(r, theta, indexing="ij")   # (n_r, n_theta)
        psi_grid = np.empty((self.n_modes, n_r, n_theta))
        for i, m in enumerate(self.modes):
            radial = jv(m.n, m.lam * R_mesh)
            angular = np.cos(m.n * T_mesh) if m.branch == "cos" else np.sin(m.n * T_mesh)
            psi_grid[i] = radial * angular
        self._psi_grid = psi_grid
        self._area_weight = (w_r[:, None] * self.d_theta * R_mesh)  # Jacobian J = r

    def _normalize_modes(self) -> None:
        norm2 = np.einsum("mrt,rt->m", self._psi_grid ** 2, self._area_weight)
        self._norm = np.sqrt(norm2)
        self._psi_grid_hat = self._psi_grid / self._norm[:, None, None]

    def check_gram_identity(self) -> float:
        """Max deviation of the weighted Gram matrix from identity (paper Sec. 3.4)."""
        flat = (self._psi_grid_hat * self._area_weight).reshape(self.n_modes, -1)
        flat2 = self._psi_grid_hat.reshape(self.n_modes, -1)
        gram = flat @ flat2.T
        return float(np.max(np.abs(gram - np.eye(self.n_modes))))

    # ------------------------------------------------------------------
    def project_payoff(self) -> None:
        """Weighted projection (paper Eq. 3.13, polar case, J = r)."""
        beta, _ = self.market.beta_gamma()
        R_mesh, T_mesh = np.meshgrid(self.r_grid, self.theta_grid, indexing="ij")
        z1 = R_mesh * np.cos(T_mesh)
        z2 = R_mesh * np.sin(T_mesh)
        z = np.stack([z1, z2], axis=-1)
        x = z @ (np.diag(np.sqrt(self.d)) @ self.P.T)  # x = P D^{1/2} z
        g = self.contract.payoff_vec(x)
        g_tilde = g * np.exp(-(beta[0] * x[..., 0] + beta[1] * x[..., 1]))
        self.coeffs = np.einsum("rt,rt,mrt->m", g_tilde, self._area_weight, self._psi_grid_hat)

    # ------------------------------------------------------------------
    def _mode_values_and_grad_z(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Unit-normalized Psihat_n(z) and gradient d Psihat_n / dz at one point."""
        r = float(np.hypot(z[0], z[1]))
        psi = np.empty(self.n_modes)
        grad = np.empty((self.n_modes, 2))
        if r < _R_EPS:
            # Cartesian limit at the center: only n=0 (value) and n=1 (gradient) survive.
            for i, m in enumerate(self.modes):
                psi[i] = 1.0 if m.n == 0 else 0.0
                if m.n == 0:
                    grad[i] = 0.0
                elif m.n == 1:
                    half_lam = 0.5 * m.lam
                    grad[i] = [half_lam, 0.0] if m.branch == "cos" else [0.0, half_lam]
                else:
                    grad[i] = 0.0
        else:
            theta = float(np.arctan2(z[1], z[0]))
            cos_t, sin_t = np.cos(theta), np.sin(theta)
            for i, m in enumerate(self.modes):
                x_arg = m.lam * r
                Jn = jv(m.n, x_arg)
                Jn_p = jvp(m.n, x_arg, 1)
                trig = np.cos(m.n * theta) if m.branch == "cos" else np.sin(m.n * theta)
                dtrig_dtheta = (-m.n * np.sin(m.n * theta) if m.branch == "cos"
                                else m.n * np.cos(m.n * theta))
                psi[i] = Jn * trig
                dpsi_dr = m.lam * Jn_p * trig
                dpsi_dtheta = Jn * dtrig_dtheta
                grad[i, 0] = dpsi_dr * cos_t - dpsi_dtheta * sin_t / r
                grad[i, 1] = dpsi_dr * sin_t + dpsi_dtheta * cos_t / r
        psi /= self._norm
        grad /= self._norm[:, None]
        return psi, grad

    # ------------------------------------------------------------------
    def u_and_grad_x(self, x: np.ndarray, tau: float) -> tuple[float, np.ndarray]:
        """u(x, tau) and its x-gradient, via z = Wm @ x and the chain rule nabla_x = Wm^T nabla_z."""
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
