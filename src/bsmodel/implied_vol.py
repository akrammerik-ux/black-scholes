"""Implied volatility: the sigma that makes the Black-Scholes price match a market price."""

import numpy as np

from bsmodel.pricing import call_price, put_price


# Bisection on sigma: the option price is increasing in volatility, so the root is unique
def implied_vol(price, S, K, T, r, option="call", low=1e-4, high=5.0, tol=1e-8, max_iter=200):
    """Return the implied volatility, or NaN if the price is outside the no-arbitrage bounds."""
    pricer = call_price if option == "call" else put_price
    if not (pricer(S, K, T, r, low) <= price <= pricer(S, K, T, r, high)):
        return np.nan
    for _ in range(max_iter):
        mid = 0.5 * (low + high)
        if pricer(S, K, T, r, mid) > price:
            high = mid
        else:
            low = mid
        if high - low < tol:
            break
    return 0.5 * (low + high)
