# Black-Scholes from scratch

A step-by-step implementation of the Black-Scholes model for European options, from the
risk-neutral measure to implied volatility surfaces built on real market quotes.

| Notebook | Content |
|---|---|
| [01 — Risk-neutral simulation](notebooks/01_risk_neutral_simulation.ipynb) | Geometric Brownian motion under the real-world measure P vs the risk-neutral measure Q |
| [02 — Black-Scholes PDE](notebooks/02_black_scholes_pde.ipynb) | Finite-difference check that option prices solve the PDE; delta and gamma |
| [03 — Pricing formula](notebooks/03_pricing_formula.ipynb) | Closed-form call and put prices, put-call parity, Monte Carlo convergence |
| [04 — Greeks and delta hedging](notebooks/04_greeks_and_hedging.ipynb) | Delta, gamma, vega, theta, rho; hedging error vs rebalancing frequency |
| [05 — Implied volatility surface](notebooks/05_implied_volatility_surface.ipynb) | Implied volatility by bisection on MSFT options (Yahoo Finance): smile and surface |

## Key results

- Monte Carlo prices converge to the closed form with a standard error in $1/\sqrt{N}$.
- Put-call parity holds to machine precision; every Greek matches its finite-difference estimate.
- The delta-hedging error has zero mean, and its standard deviation halves each time the number
  of rebalancings is multiplied by 4 (0.83 → 0.43 → 0.22 → 0.11 on a one-month call).
- On real quotes, implied volatility is not constant across strikes and maturities (smile/skew):
  the main empirical limit of Black-Scholes.

## Code

```
src/bsmodel/
├── pricing.py       closed-form call/put prices, Monte Carlo pricer
├── greeks.py        delta, gamma, vega, theta, rho (calls and puts)
├── implied_vol.py   implied volatility by bisection
├── simulation.py    GBM paths, delta-hedging simulation
├── pde.py           finite-difference residual of the Black-Scholes PDE
└── market.py        Yahoo Finance option chains, cleaning, implied vol surface
tests/               16 tests: parity, Monte Carlo vs closed form, Greeks vs finite
                     differences, implied vol round trip, hedging error, PDE residual
```

## Setup

```bash
uv sync
uv run pytest
uv run jupyter lab
```

Notebook 05 downloads live option quotes, so it needs an internet connection and its results
change over time.
