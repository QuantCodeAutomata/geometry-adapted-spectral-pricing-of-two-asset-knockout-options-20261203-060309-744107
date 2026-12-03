"""Reduction of the two-asset Black-Scholes equation to the heat equation.

Implements the exponential transformation and whitening map of Section 2.3
(Eqs. 2.4-2.7) of the paper. These are shared by every spectral basis
(Fourier, Bessel, Mathieu) and by the finite-difference benchmark.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Market:
    """Two-asset Black-Scholes market (paper Eq. 2.1), in log-return space."""

    sigma1: float
    sigma2: float
    rho: float
    r: float

    def __post_init__(self) -> None:
        assert self.sigma1 > 0 and self.sigma2 > 0, "volatilities must be positive"
        assert -1.0 < self.rho < 1.0, "correlation must lie in (-1, 1)"

    @property
    def Sigma(self) -> np.ndarray:
        """Covariance matrix Sigma of the log-returns' diffusion (paper Eq. 2.5)."""
        s1, s2, rho = self.sigma1, self.sigma2, self.rho
        return np.array([[s1 * s1, rho * s1 * s2], [rho * s1 * s2, s2 * s2]])

    @property
    def a11(self) -> float:
        return 0.5 * self.sigma1 ** 2

    @property
    def a22(self) -> float:
        return 0.5 * self.sigma2 ** 2

    @property
    def a12(self) -> float:
        return self.rho * self.sigma1 * self.sigma2

    @property
    def b(self) -> np.ndarray:
        """Drift vector b = (r - sigma1^2/2, r - sigma2^2/2) (paper Eq. 2.4)."""
        return np.array([self.r - 0.5 * self.sigma1 ** 2, self.r - 0.5 * self.sigma2 ** 2])

    def beta_gamma(self) -> tuple[np.ndarray, float]:
        """Exponents of the exponential transformation V = e^{beta.x+gamma*tau} u.

        beta = -Sigma^{-1} b, gamma = -r - 0.5 * beta^T Sigma beta (paper Eq. 2.4).
        """
        Sigma = self.Sigma
        b = self.b
        beta = -np.linalg.solve(Sigma, b)
        gamma = -self.r - 0.5 * beta @ Sigma @ beta
        return beta, gamma

    def whitening(self) -> tuple[np.ndarray, np.ndarray]:
        """Eigendecomposition Sigma = P D P^T and the whitening map z = D^{-1/2} P^T x.

        Returns (P, d) with d = diag(D) the two eigenvalues sorted ascending.
        """
        d, P = np.linalg.eigh(self.Sigma)
        assert np.all(d > 0), "Sigma must be positive definite"
        return P, d

    def whitening_matrix(self) -> np.ndarray:
        """The 2x2 matrix Wm such that z = Wm @ x (paper Eq. 2.6)."""
        P, d = self.whitening()
        return np.diag(1.0 / np.sqrt(d)) @ P.T

    def cholesky_whitening(self) -> np.ndarray:
        """W = L^{-1} from Sigma = L L^T (paper Eq. 5.1), used by the FD benchmark."""
        L = np.linalg.cholesky(self.Sigma)
        return np.linalg.inv(L)


def exponential_prefactor(market: Market, x: np.ndarray, tau: float) -> float:
    """G(x, tau) = e^{beta.x + gamma*tau} of Eq. 2.4."""
    beta, gamma = market.beta_gamma()
    return float(np.exp(beta @ x + gamma * tau))


def spot_to_logreturn(S1: float, S2: float, S1_0: float, S2_0: float) -> np.ndarray:
    """x_i = ln(S_i / S_i^0) (paper Sec. 2.1)."""
    return np.array([np.log(S1 / S1_0), np.log(S2 / S2_0)])
