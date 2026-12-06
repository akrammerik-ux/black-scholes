import numpy as np
import pytest

from bsmodel.pricing import call_price, mc_price, put_price

S, K, T, r, SIGMA = 100.0, 110.0, 1.0, 0.03, 0.2


def test_known_call_value():
    # Reference value for S=100, K=110, T=1, r=3%, sigma=20%
    assert call_price(S, K, T, r, SIGMA) == pytest.approx(5.293, abs=2e-3)


def test_put_call_parity():
    lhs = call_price(S, K, T, r, SIGMA) - put_price(S, K, T, r, SIGMA)
    assert lhs == pytest.approx(S - K * np.exp(-r * T))


def test_monte_carlo_matches_closed_form():
    price, stderr = mc_price(S, K, T, r, SIGMA, n_paths=200_000)
    assert abs(price - call_price(S, K, T, r, SIGMA)) < 4 * stderr


def test_price_at_maturity_is_the_payoff():
    assert call_price(120.0, K, 0.0, r, SIGMA) == pytest.approx(10.0)
    assert put_price(100.0, K, 0.0, r, SIGMA) == pytest.approx(10.0)
