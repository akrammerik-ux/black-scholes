import numpy as np
import pytest

from bsmodel.pde import pde_residual
from bsmodel.simulation import delta_hedge, gbm_paths


def test_gbm_mean_under_risk_neutral_measure():
    paths = gbm_paths(100.0, 0.03, 0.2, 1.0, n_steps=50, n_paths=200_000)
    assert paths[:, -1].mean() == pytest.approx(100 * np.exp(0.03), rel=5e-3)


def test_delta_hedge_error_is_small_with_daily_rebalancing():
    path = gbm_paths(100.0, 0.08, 0.2, 0.25, n_steps=63, n_paths=1, seed=3)[0]
    out = delta_hedge(path, K=100.0, T=0.25, r=0.03, sigma=0.2)
    assert out["value"][0] == pytest.approx(0.0)
    assert abs(out["value"][-1]) < 1.0  # small compared with a call price of ~4


def test_black_scholes_prices_solve_the_pde():
    S = np.linspace(50, 150, 101)
    t = np.linspace(0, 0.9, 91)
    V, residual = pde_residual(S, t, K=100.0, T=1.0, r=0.03, sigma=0.2)
    # Finite-difference error only: tiny compared with the size of the time decay term
    theta_scale = np.nanmax(np.abs(np.diff(V, axis=0) / (t[1] - t[0])))
    assert np.nanmax(np.abs(residual)) < 0.01 * theta_scale
