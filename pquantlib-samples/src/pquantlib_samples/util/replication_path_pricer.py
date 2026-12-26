"""The profit or loss of a hedger on one path of the stock.

# C++ parity: ``class ReplicationPathPricer`` in Examples/DiscreteHedging/DiscreteHedging.cpp (v1.44.1).
"""

from __future__ import annotations

from pquantlib import qassert
from pquantlib.math import ieee
from pquantlib.methods.montecarlo.path import Path
from pquantlib.methods.montecarlo.path_pricer import PathPricer
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.black_calculator import BlackCalculator


class ReplicationPathPricer(PathPricer[Path]):
    """The hedger sells an option for its Black-Scholes value and hedges it at evenly spaced times.

    At each of these times the stock position becomes the Black-Scholes delta. At expiration the hedger delivers the
    payoff and sells the stock.
    """

    def __init__(self, option_type: OptionType, strike: float, r: float, maturity: float, sigma: float) -> None:
        qassert.require(strike > 0.0, "strike must be positive")
        qassert.require(r >= 0.0, "risk free rate (r) must be positive or zero")
        qassert.require(maturity > 0.0, "maturity must be positive")
        qassert.require(sigma >= 0.0, "volatility (sigma) must be positive or zero")
        self._payoff: PlainVanillaPayoff = PlainVanillaPayoff(option_type, strike)
        self._r: float = r
        self._maturity: float = maturity
        self._sigma: float = sigma

    def _black(self, stock: float, time_to_maturity: float) -> BlackCalculator:
        # for simplicity, the stock pays no dividends
        stock_dividend_yield = 0.0
        r_discount = ieee.exp(-self._r * time_to_maturity)
        q_discount = ieee.exp(-stock_dividend_yield * time_to_maturity)
        forward = stock * q_discount / r_discount
        std_dev = ieee.sqrt(self._sigma * self._sigma * time_to_maturity)
        return BlackCalculator(self._payoff, forward, std_dev, r_discount)

    def __call__(self, path: Path) -> float:
        n = path.length() - 1
        qassert.require(n > 0, "the path cannot be empty")

        # discrete hedging interval
        dt = self._maturity / n
        t = 0.0
        stock = path.front()
        money_account = 0.0

        # the initial deal: sell the option at its fair price and buy delta stocks
        black = self._black(stock, self._maturity)
        money_account += black.value()
        stock_amount = black.delta(stock)
        money_account -= stock_amount * stock

        # hedging during the life of the option
        for step in range(n - 1):
            t += dt
            money_account *= ieee.exp(self._r * dt)
            stock = path[step + 1]
            # delta at the current stock value and time to maturity
            delta = self._black(stock, self._maturity - t).delta(stock)
            money_account -= (delta - stock_amount) * stock
            stock_amount = delta

        # expiration: deliver the payoff to the option holder and sell the stock position
        money_account *= ieee.exp(self._r * dt)
        stock = path[n]
        money_account -= self._payoff(stock)
        money_account += stock_amount * stock
        return money_account


__all__ = ["ReplicationPathPricer"]
