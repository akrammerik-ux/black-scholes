"""Check that Black-Scholes prices solve the Black-Scholes PDE, with finite differences."""

import numpy as np

from bsmodel.pricing import call_price


# Residual of dV/dt + 1/2 sigma^2 S^2 d2V/dS2 + r S dV/dS - r V on a (t, S) grid
def pde_residual(S_grid, t_grid, K, T, r, sigma):
    """Return (V, residual), both of shape (len(t_grid), len(S_grid)).

    Derivatives use central differences, so the first and last rows/columns are NaN.
    The residual should be close to 0 inside the grid.
    """
    t_mesh, S_mesh = np.meshgrid(t_grid, S_grid, indexing="ij")
    V = call_price(S_mesh, K, T - t_mesh, r, sigma)
    dS = S_grid[1] - S_grid[0]
    dt = t_grid[1] - t_grid[0]

    V_S = np.full_like(V, np.nan)
    V_SS = np.full_like(V, np.nan)
    V_t = np.full_like(V, np.nan)
    V_S[:, 1:-1] = (V[:, 2:] - V[:, :-2]) / (2 * dS)
    V_SS[:, 1:-1] = (V[:, 2:] - 2 * V[:, 1:-1] + V[:, :-2]) / dS**2
    V_t[1:-1, :] = (V[2:, :] - V[:-2, :]) / (2 * dt)

    residual = V_t + 0.5 * sigma**2 * S_mesh**2 * V_SS + r * S_mesh * V_S - r * V
    return V, residual
