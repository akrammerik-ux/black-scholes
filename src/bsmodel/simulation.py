"""Simulations of geometric Brownian motion and of a delta-hedged call."""

import numpy as np

from bsmodel.greeks import greeks
from bsmodel.pricing import call_price


# GBM paths: drift mu under the real-world measure P, drift r under the risk-neutral measure Q
def gbm_paths(S0, drift, sigma, T, n_steps, n_paths, seed=0):
    """Return an array (n_paths, n_steps + 1) of simulated prices, starting at S0."""
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    increments = (drift - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * rng.standard_normal(
        (n_paths, n_steps)
    )
    log_paths = np.concatenate([np.zeros((n_paths, 1)), np.cumsum(increments, axis=1)], axis=1)
    return S0 * np.exp(log_paths)


# Sell a call and delta-hedge it with daily rebalancing; returns the hedging P&L along the path
def delta_hedge(path, K, T, r, sigma):
    """Self-financing hedge of a short call along one price path.

    Returns a dict of arrays: time, call price, delta, and portfolio value
    (cash + shares - call). With continuous rebalancing the final value is 0;
    with discrete rebalancing it is a small hedging error.
    """
    n_steps = len(path) - 1
    dt = T / n_steps
    times = np.linspace(0.0, T, n_steps + 1)
    tau = np.maximum(T - times, 1e-12)

    calls = call_price(path, K, tau, r, sigma)
    calls[-1] = max(path[-1] - K, 0.0)
    deltas = greeks(path[:-1], K, tau[:-1], r, sigma)["delta"]

    cash = calls[0] - deltas[0] * path[0]  # sell the call, buy delta shares
    values = [cash + deltas[0] * path[0] - calls[0]]
    for i in range(1, n_steps + 1):
        cash *= np.exp(r * dt)
        shares = deltas[i - 1]
        if i < n_steps:  # rebalance to the new delta
            cash -= (deltas[i] - shares) * path[i]
            shares = deltas[i]
        values.append(cash + shares * path[i] - calls[i])
    return {
        "time": times,
        "call": calls,
        "delta": np.append(deltas, np.nan),
        "value": np.array(values),
    }
