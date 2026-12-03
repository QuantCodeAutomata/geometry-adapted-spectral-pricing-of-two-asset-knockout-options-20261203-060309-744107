"""Payoffs and survival regions for the six production contracts of Table 2.1
and for the Euclidean-basket family used by the sealed holdouts (Sec. 6.5).

Each contract is described in log-return coordinates x = (x1, x2), with
x_i = ln(S_i / S_i^0) (paper Sec. 2.1). ``g(x)`` returns the terminal payoff
in price units; ``inside(x)`` returns whether the point is in the survival
region (True) or has already knocked out (False), used only for Monte Carlo
and finite-difference boundary handling, not by the spectral payoff
projection (which is defined on the already-truncated domain).
"""

from dataclasses import dataclass
from typing import Callable

import numpy as np

from src import config


@dataclass(frozen=True)
class Contract:
    """A two-asset knockout contract in log-return coordinates."""

    name: str
    payoff: Callable[[np.ndarray], float]
    payoff_vec: Callable[[np.ndarray], np.ndarray]  # vectorized over last axis
    domain_lo: np.ndarray  # lower-left corner of the rectangular bounding box, in x
    domain_hi: np.ndarray  # upper-right corner
    shape: str  # "rectangle", "mahalanobis_disc", "euclidean_disc"
    barrier_param: float | None  # R for disc barriers, None for the rectangle


def _dnt_contract() -> Contract:
    x1_lo, x1_hi = np.log(config.DNT_S1_LO / config.S1_0), np.log(config.DNT_S1_HI / config.S1_0)
    x2_lo, x2_hi = np.log(config.DNT_S2_LO / config.S2_0), np.log(config.DNT_S2_HI / config.S2_0)
    g = lambda x: 1.0
    gv = lambda X: np.ones(X.shape[:-1])
    return Contract("double_no_touch", g, gv,
                     np.array([x1_lo, x2_lo]), np.array([x1_hi, x2_hi]), "rectangle", None)


def _worst_of_contract() -> Contract:
    x_lo_barrier = np.log(config.WOF_BARRIER_M)  # m = min(S1/S1_0, S2/S2_0) >= 0.6
    # truncated above at x_i <= ln(0.6) + 1.5 ~ 0.989, i.e. S_i <= 269 (paper p. 4)
    x_hi = x_lo_barrier + config.WOF_TRUNCATION_X

    def g(x: np.ndarray) -> float:
        m = np.exp(min(x[0], x[1]))
        return max(100.0 * m - config.WOF_STRIKE, 0.0)

    def gv(X: np.ndarray) -> np.ndarray:
        m = np.exp(np.minimum(X[..., 0], X[..., 1]))
        return np.maximum(100.0 * m - config.WOF_STRIKE, 0.0)

    return Contract("worst_of_call", g, gv,
                     np.array([x_lo_barrier, x_lo_barrier]), np.array([x_hi, x_hi]),
                     "rectangle", None)


def _spread_contract() -> Contract:
    x_hi = config.SPR_TRUNCATION_X

    def g(x: np.ndarray) -> float:
        S1 = config.S1_0 * np.exp(x[0])
        S2 = config.S2_0 * np.exp(x[1])
        return max(S1 - S2 - config.SPR_STRIKE, 0.0)

    def gv(X: np.ndarray) -> np.ndarray:
        S1 = config.S1_0 * np.exp(X[..., 0])
        S2 = config.S2_0 * np.exp(X[..., 1])
        return np.maximum(S1 - S2 - config.SPR_STRIKE, 0.0)

    return Contract("spread_call", g, gv,
                     np.array([-x_hi, -x_hi]), np.array([x_hi, x_hi]), "rectangle", None)


def _basket_payoff(strike: float, w1: float = 1.0, w2: float = 1.0):
    def g(x: np.ndarray) -> float:
        S1 = config.S1_0 * np.exp(x[0])
        S2 = config.S2_0 * np.exp(x[1])
        return max(w1 * S1 + w2 * S2 - strike, 0.0)

    def gv(X: np.ndarray) -> np.ndarray:
        S1 = config.S1_0 * np.exp(X[..., 0])
        S2 = config.S2_0 * np.exp(X[..., 1])
        return np.maximum(w1 * S1 + w2 * S2 - strike, 0.0)

    return g, gv


def _mahalanobis_contract() -> Contract:
    g, gv = _basket_payoff(config.MAH_STRIKE)
    R = config.MAH_BARRIER_R
    return Contract("mahalanobis_basket", g, gv,
                     np.array([-R, -R]), np.array([R, R]), "mahalanobis_disc", R)


def _euclidean_contract(R: float, name: str) -> Contract:
    g, gv = _basket_payoff(config.EUC_STRIKE)
    return Contract(name, g, gv, np.array([-R, -R]), np.array([R, R]), "euclidean_disc", R)


def holdout_contract(name: str, params: dict) -> Contract:
    """Euclidean basket call (w1*S1 + w2*S2 - K)^+ with barrier x1^2+x2^2<=R^2
    (paper Sec. 6.5, sealed holdout configurations)."""
    g, gv = _basket_payoff(params["K"], params["w1"], params["w2"])
    R = params["R"]
    return Contract(name, g, gv, np.array([-R, -R]), np.array([R, R]), "euclidean_disc", R)


def get_contract(name: str) -> Contract:
    builders = {
        "double_no_touch": _dnt_contract,
        "worst_of_call": _worst_of_contract,
        "spread_call": _spread_contract,
        "mahalanobis_basket": _mahalanobis_contract,
        "euclidean_basket": lambda: _euclidean_contract(config.EUC_BARRIER_R, "euclidean_basket"),
        "euclidean_tight": lambda: _euclidean_contract(config.TIGHT_BARRIER_R, "euclidean_tight"),
    }
    return builders[name]()


ALL_CONTRACT_NAMES = [
    "double_no_touch", "worst_of_call", "spread_call",
    "mahalanobis_basket", "euclidean_basket", "euclidean_tight",
]
