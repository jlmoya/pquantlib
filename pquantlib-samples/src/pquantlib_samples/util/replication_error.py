"""The replication error of a discrete hedging strategy, by Monte Carlo simulation.

# C++ parity: ``class ReplicationError`` in Examples/DiscreteHedging/DiscreteHedging.cpp (v1.44.1).
"""

from __future__ import annotations

import math

from pquantlib import qassert
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.math import ieee
from pquantlib.math.statistics.statistics import Statistics
from pquantlib.methods.montecarlo.gaussian_sequence_generator import make_pseudo_random_rsg
from pquantlib.methods.montecarlo.monte_carlo_model import MonteCarloModel
from pquantlib.methods.montecarlo.path import Path
from pquantlib.methods.montecarlo.path_generator import PathGenerator
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.black_calculator import BlackCalculator
from pquantlib.processes.black_scholes_merton_process import BlackScholesMertonProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.black_constant_vol import BlackConstantVol
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib_samples.util.replication_path_pricer import ReplicationPathPricer


class ReplicationError:
    """The outcome of the hedging strategy over randomly generated scenarios of the future stock price.

    The object prints the value of the option and the head of a table, and :meth:`compute` a row of it.
    """

    def __init__(
        self, option_type: OptionType, maturity: float, strike: float, s0: float, sigma: float, r: float
    ) -> None:
        self._maturity: float = maturity
        self._payoff: PlainVanillaPayoff = PlainVanillaPayoff(option_type, strike)
        self._s0: float = s0
        self._sigma: float = sigma
        self._r: float = r

        r_discount = ieee.exp(-r * maturity)
        q_discount = 1.0
        forward = s0 * q_discount / r_discount
        black = BlackCalculator(self._payoff, forward, ieee.sqrt(sigma * sigma * maturity), r_discount)
        self._option_value: float = black.value()
        # the formula of Derman and Kamal needs it
        self._vega: float = black.vega(maturity)

        print(f"Option value: {self._option_value:g}")
        print()
        for row in (
            (" ", " ", "P&L", "P&L", "Derman&Kamal", "P&L", "P&L"),
            ("samples", "trades", "mean", "std.dev.", "formula", "skewness", "kurtosis"),
        ):
            print(" | ".join(f"{text:>{width}}" for text, width in zip(row, (8, 8, 8, 8, 12, 8, 8), strict=True)))
        print("-" * 78)

    def option_value(self) -> float:
        return self._option_value

    def theoretical_standard_deviation(self, n_time_steps: int) -> float:
        """The standard deviation of the profit and loss by the formula of Derman and Kamal."""
        return ieee.sqrt(math.pi / 4 / n_time_steps) * self._vega * self._sigma

    def simulate(self, n_time_steps: int, n_samples: int, seed: int = 0) -> Statistics:
        """The profit and loss over ``n_samples`` paths; a seed of 0 is taken from the clock, as in C++."""
        qassert.require(n_time_steps > 0, "the number of steps must be > 0")
        today = Date.todays_date()
        day_count = Actual365Fixed()
        diffusion = BlackScholesMertonProcess(
            x0=SimpleQuote(self._s0),
            dividend_ts=FlatForward.from_rate(today, 0.0, day_count),
            risk_free_ts=FlatForward.from_rate(today, self._r, day_count),
            black_vol_ts=BlackConstantVol(
                reference_date=today, calendar=TARGET(), day_counter=day_count, volatility=self._sigma
            ),
        )
        rsg = make_pseudo_random_rsg(n_time_steps, seed)
        path_generator = PathGenerator(diffusion, self._maturity, n_time_steps, rsg, brownian_bridge=False)
        path_pricer = ReplicationPathPricer(
            self._payoff.option_type(), self._payoff.strike(), self._r, self._maturity, self._sigma
        )
        model: MonteCarloModel[Path] = MonteCarloModel(path_generator, path_pricer, Statistics(), False)
        model.add_samples(n_samples)
        statistics = model.sample_accumulator()
        assert isinstance(statistics, Statistics)
        return statistics

    def compute(self, n_time_steps: int, n_samples: int) -> None:
        """Print the distribution of the profit and loss over ``n_samples`` paths."""
        s = self.simulate(n_time_steps, n_samples)
        print(
            f"{n_samples:8} | {n_time_steps:8} | {s.mean():8.3f} | {s.standard_deviation():8.2f} | "
            f"{self.theoretical_standard_deviation(n_time_steps):12.2f} | {s.skewness():8.2f} | {s.kurtosis():8.2f}"
        )


__all__ = ["ReplicationError"]
