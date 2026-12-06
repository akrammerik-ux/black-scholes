"""Black-Scholes Greeks: sensitivities of the option price to its inputs."""

import numpy as np
from scipy.stats import norm

from bsmodel.pricing import d1_d2


# All Greeks of a European call or put; theta is per year, vega and rho per unit (not per %)
def greeks(S, K, T, r, sigma, option="call"):
    """Return a dict with delta, gamma, vega, theta and rho."""
    d1, d2 = d1_d2(S, K, T, r, sigma)
    pdf = norm.pdf(d1)
    discount = np.exp(-r * T)
    gamma = pdf / (S * sigma * np.sqrt(T))
    vega = S * pdf * np.sqrt(T)
    decay = -S * pdf * sigma / (2 * np.sqrt(T))
    if option == "call":
        delta = norm.cdf(d1)
        theta = decay - r * K * discount * norm.cdf(d2)
        rho = K * T * discount * norm.cdf(d2)
    else:
        delta = norm.cdf(d1) - 1
        theta = decay + r * K * discount * norm.cdf(-d2)
        rho = -K * T * discount * norm.cdf(-d2)
    return {"delta": delta, "gamma": gamma, "vega": vega, "theta": theta, "rho": rho}
