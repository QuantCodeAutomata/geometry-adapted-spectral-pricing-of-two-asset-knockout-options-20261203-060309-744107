"""Unit tests for src/transform.py and src/payoffs.py (paper Sec. 2.1-2.4)."""
import numpy as np
import pytest

from src.transform import Market, exponential_prefactor, spot_to_logreturn
from src.payoffs import get_contract, ALL_CONTRACT_NAMES


def test_market_rejects_invalid_params():
    with pytest.raises(AssertionError):
        Market(sigma1=-0.1, sigma2=0.2, rho=0.0, r=0.05)
    with pytest.raises(AssertionError):
        Market(sigma1=0.2, sigma2=0.2, rho=1.5, r=0.05)


def test_beta_gamma_removes_drift_term():
    """Eq. 2.4: beta = -Sigma^{-1} b, gamma = -r - 0.5 beta^T Sigma beta."""
    market = Market(sigma1=0.2, sigma2=0.3, rho=0.5, r=0.05)
    beta, gamma = market.beta_gamma()
    b = market.b
    Sigma = market.Sigma
    np.testing.assert_allclose(Sigma @ beta, -b, atol=1e-12)
    expected_gamma = -market.r - 0.5 * beta @ Sigma @ beta
    assert gamma == pytest.approx(expected_gamma)


def test_whitening_sends_sigma_to_identity():
    """z = D^{-1/2} P^T x should whiten Sigma exactly (Eq. 2.6)."""
    market = Market(sigma1=0.25, sigma2=0.18, rho=0.35, r=0.03)
    Wm = market.whitening_matrix()
    whitened_cov = Wm @ market.Sigma @ Wm.T
    np.testing.assert_allclose(whitened_cov, np.eye(2), atol=1e-10)


def test_cholesky_whitening_also_whitens_sigma():
    market = Market(sigma1=0.2, sigma2=0.3, rho=-0.2, r=0.04)
    W = market.cholesky_whitening()
    np.testing.assert_allclose(W @ market.Sigma @ W.T, np.eye(2), atol=1e-10)


def test_spot_to_logreturn_zero_at_reference():
    x = spot_to_logreturn(100.0, 100.0, 100.0, 100.0)
    np.testing.assert_allclose(x, [0.0, 0.0])


def test_exponential_prefactor_is_one_at_spot_and_zero_maturity():
    market = Market(sigma1=0.2, sigma2=0.25, rho=0.4, r=0.05)
    G = exponential_prefactor(market, np.zeros(2), 0.0)
    assert G == pytest.approx(1.0)


@pytest.mark.parametrize("name", ALL_CONTRACT_NAMES)
def test_contract_payoff_nonnegative_and_vectorized_matches_scalar(name):
    contract = get_contract(name)
    rng = np.random.default_rng(0)
    pts = rng.uniform(-0.2, 0.2, size=(20, 2))
    vec = contract.payoff_vec(pts)
    assert np.all(vec >= 0.0)
    for i in range(pts.shape[0]):
        assert vec[i] == pytest.approx(contract.payoff(pts[i]))


def test_double_no_touch_domain_matches_table_2_1():
    contract = get_contract("double_no_touch")
    np.testing.assert_allclose(contract.domain_lo, [np.log(0.8), np.log(0.75)])
    np.testing.assert_allclose(contract.domain_hi, [np.log(1.25), np.log(1.30)])
