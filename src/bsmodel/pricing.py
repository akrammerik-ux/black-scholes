"""Black-Scholes prices of European calls and puts, closed form and Monte Carlo."""

import numpy as np
from scipy.stats import norm


# d1 and d2: the two standardized log-moneyness terms of the Black-Scholes formula
def d1_d2(S, K, T, r, sigma):
    """Return (d1, d2). Works with scalars or numpy arrays."""
    S, K, T, sigma = map(np.asarray, (S, K, T, sigma))
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    return d1, d1 - sigma * np.sqrt(T)


# Closed-form price of a European call
def call_price(S, K, T, r, sigma):
    """C = S N(d1) - K e^{-rT} N(d2). At T = 0 returns the payoff."""
    T = np.asarray(T, dtype=float)
    if np.all(T <= 0):
        return np.maximum(np.asarray(S) - K, 0.0)
    d1, d2 = d1_d2(S, K, T, r, sigma)
    return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)


# Closed-form price of a European put
def put_price(S, K, T, r, sigma):
    """P = K e^{-rT} N(-d2) - S N(-d1). At T = 0 returns the payoff."""
    T = np.asarray(T, dtype=float)
    if np.all(T <= 0):
        return np.maximum(K - np.asarray(S), 0.0)
    d1, d2 = d1_d2(S, K, T, r, sigma)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)


# Monte Carlo price: discounted mean payoff under the risk-neutral measure Q
def mc_price(S, K, T, r, sigma, option="call", n_paths=100_000, seed=0):
    """Return (price, standard error) from n_paths simulations of S_T under Q."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n_paths)
    S_T = S * np.exp((r - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * z)
    payoff = np.maximum(S_T - K, 0.0) if option == "call" else np.maximum(K - S_T, 0.0)
    discounted = np.exp(-r * T) * payoff
    return float(discounted.mean()), float(discounted.std(ddof=1) / np.sqrt(n_paths))
