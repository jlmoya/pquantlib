"""Shortcuts for greeks that follow from other results.

# C++ parity: ql/pricingengines/greeks.{hpp,cpp} (v1.43).
"""

from __future__ import annotations

from pquantlib.processes.generalized_black_scholes_process import GeneralizedBlackScholesProcess
from pquantlib.time.compounding import Compounding


def black_scholes_theta(
    process: GeneralizedBlackScholesProcess, value: float, delta: float, gamma: float
) -> float:
    """Theta from the Black-Scholes equation, with the short rates and the local volatility of today."""
    u = process.state_variable().value()
    r = process.risk_free_rate().zero_rate(0.0, Compounding.Continuous).rate()
    q = process.dividend_yield().zero_rate(0.0, Compounding.Continuous).rate()
    v = process.local_volatility().local_vol_at_time(0.0, u)
    return r * value - (r - q) * u * delta - 0.5 * v * v * u * u * gamma


def default_theta_per_day(theta: float) -> float:
    """Theta for one calendar day."""
    return theta / 365.0


__all__ = ["black_scholes_theta", "default_theta_per_day"]
