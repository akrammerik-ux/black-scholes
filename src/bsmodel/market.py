"""Load and clean real option quotes from Yahoo Finance."""

from datetime import date, datetime

import numpy as np
import pandas as pd
import yfinance as yf

from bsmodel.implied_vol import implied_vol


# Time to maturity in years (ACT/365) from a yfinance expiration string 'YYYY-MM-DD'
def year_fraction(expiration, today=None):
    today = today or date.today()
    exp_date = datetime.strptime(expiration, "%Y-%m-%d").date()
    return max((exp_date - today).days, 0) / 365.0


# Keep liquid quotes only: positive bid and ask, and a sensible quoted volatility
def clean_quotes(quotes):
    mask = (
        (quotes["bid"] > 0) & (quotes["ask"] > 0) & quotes["impliedVolatility"].between(0.01, 2.0)
    )
    out = quotes[mask].copy()
    out["mid"] = 0.5 * (out["bid"] + out["ask"])  # mid price: less stale than lastPrice
    return out


# Implied volatility surface of the calls of one ticker, one row per (maturity, strike)
def call_surface(ticker, r=0.03, max_expirations=None, min_days=7):
    """Return (spot, DataFrame with columns T, strike, mid, iv_yahoo, iv_bs)."""
    tk = yf.Ticker(ticker)
    spot = float(tk.history(period="1d")["Close"].iloc[-1])
    rows = []
    for expiration in tk.options[:max_expirations]:
        T = year_fraction(expiration)
        if T * 365 < min_days:  # very short maturities make implied vol unstable
            continue
        calls = clean_quotes(tk.option_chain(expiration).calls)
        for _, q in calls.iterrows():
            rows.append(
                {
                    "T": T,
                    "strike": float(q["strike"]),
                    "mid": float(q["mid"]),
                    "iv_yahoo": float(q["impliedVolatility"]),
                    "iv_bs": implied_vol(float(q["mid"]), spot, float(q["strike"]), T, r),
                }
            )
    surface = pd.DataFrame(rows)
    surface["moneyness"] = surface["strike"] / spot
    return spot, surface.replace([np.inf, -np.inf], np.nan)
