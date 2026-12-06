import pytest

from bsmodel.greeks import greeks
from bsmodel.pricing import call_price, put_price

S, K, T, r, SIGMA, H = 100.0, 110.0, 1.0, 0.03, 0.2, 1e-4


@pytest.mark.parametrize("option, pricer", [("call", call_price), ("put", put_price)])
def test_greeks_match_finite_differences(option, pricer):
    g = greeks(S, K, T, r, SIGMA, option)
    delta = (pricer(S + H, K, T, r, SIGMA) - pricer(S - H, K, T, r, SIGMA)) / (2 * H)
    gamma = (
        pricer(S + H, K, T, r, SIGMA)
        - 2 * pricer(S, K, T, r, SIGMA)
        + pricer(S - H, K, T, r, SIGMA)
    ) / H**2
    vega = (pricer(S, K, T, r, SIGMA + H) - pricer(S, K, T, r, SIGMA - H)) / (2 * H)
    theta = -(pricer(S, K, T + H, r, SIGMA) - pricer(S, K, T - H, r, SIGMA)) / (2 * H)
    rho = (pricer(S, K, T, r + H, SIGMA) - pricer(S, K, T, r - H, SIGMA)) / (2 * H)
    assert g["delta"] == pytest.approx(delta, abs=1e-5)
    assert g["gamma"] == pytest.approx(gamma, abs=1e-3)
    assert g["vega"] == pytest.approx(vega, abs=1e-4)
    assert g["theta"] == pytest.approx(theta, abs=1e-4)
    assert g["rho"] == pytest.approx(rho, abs=1e-4)
