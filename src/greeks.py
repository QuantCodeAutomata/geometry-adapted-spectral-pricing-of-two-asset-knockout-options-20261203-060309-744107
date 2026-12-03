"""Generic spot-Greek computation from the modal sum (paper Section 4.2).

Any spectral basis (Fourier, Bessel, Mathieu) supplies ``u_and_grad(x, tau)``
(the value and gradient of the transformed solution u, both analytic in
every basis used here) and ``du_dtau(x, tau)``; this module applies the
product rule (Eqs. 4.2-4.5) to obtain the spot Greeks, and follows the paper
in taking the gammas from central differences of the analytic gradient
(Sec. 4.2: "the second derivatives of u are obtained by central differences
of the analytic gradient with a step h = 1e-4 in log-price").
"""

from typing import Callable

import numpy as np

from src.transform import Market

UAndGrad = Callable[[np.ndarray, float], tuple[float, np.ndarray]]
DuDTau = Callable[[np.ndarray, float], float]


def price_and_greeks(
    market: Market,
    x: np.ndarray,
    tau: float,
    S0: np.ndarray,
    u_and_grad: UAndGrad,
    du_dtau: DuDTau,
    h: float = 1e-4,
) -> dict[str, float]:
    """Price V and spot Greeks at log-return point ``x`` and maturity ``tau``."""
    beta, gamma_exp = market.beta_gamma()

    def prefactor(xx: np.ndarray) -> float:
        return float(np.exp(beta @ xx + gamma_exp * tau))

    def delta_at(xx: np.ndarray) -> np.ndarray:
        """Analytic deltas (Eq. 4.2) at a possibly-bumped log-return point."""
        G = prefactor(xx)
        u, grad_u = u_and_grad(xx, tau)
        S = S0 * np.exp(xx)
        return (G / S) * (beta * u + grad_u)

    u0, grad0 = u_and_grad(x, tau)
    G0 = prefactor(x)
    S = S0 * np.exp(x)
    V = G0 * u0
    delta = (G0 / S) * (beta * u0 + grad0)

    x1p, x1m = x.copy(), x.copy()
    x1p[0] += h
    x1m[0] -= h
    d1p, d1m = delta_at(x1p), delta_at(x1m)
    S1p, S1m = S0[0] * np.exp(x1p[0]), S0[0] * np.exp(x1m[0])
    gamma11 = (d1p[0] - d1m[0]) / (S1p - S1m)
    gamma21 = (d1p[1] - d1m[1]) / (S1p - S1m)  # d Delta2 / d S1

    x2p, x2m = x.copy(), x.copy()
    x2p[1] += h
    x2m[1] -= h
    d2p, d2m = delta_at(x2p), delta_at(x2m)
    S2p, S2m = S0[1] * np.exp(x2p[1]), S0[1] * np.exp(x2m[1])
    gamma22 = (d2p[1] - d2m[1]) / (S2p - S2m)
    gamma12 = (d2p[0] - d2m[0]) / (S2p - S2m)  # d Delta1 / d S2

    dtau0 = du_dtau(x, tau)
    theta = -G0 * (gamma_exp * u0 + dtau0)

    return {
        "price": V,
        "delta1": delta[0],
        "delta2": delta[1],
        "gamma11": gamma11,
        "gamma22": gamma22,
        "gamma12": 0.5 * (gamma12 + gamma21),  # symmetrize the two mixed estimates
        "theta": theta,
    }
