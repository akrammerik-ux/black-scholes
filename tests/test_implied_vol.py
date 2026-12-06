import numpy as np
import pytest

from bsmodel.implied_vol import implied_vol
from bsmodel.pricing import call_price, put_price


@pytest.mark.parametrize("sigma", [0.05, 0.2, 0.8])
@pytest.mark.parametrize("option, pricer", [("call", call_price), ("put", put_price)])
def test_implied_vol_recovers_sigma(sigma, option, pricer):
    price = pricer(100.0, 95.0, 0.5, 0.02, sigma)
    assert implied_vol(price, 100.0, 95.0, 0.5, 0.02, option) == pytest.approx(sigma, abs=1e-6)


def test_price_below_intrinsic_value_gives_nan():
    assert np.isnan(implied_vol(0.01, 100.0, 50.0, 1.0, 0.0))
