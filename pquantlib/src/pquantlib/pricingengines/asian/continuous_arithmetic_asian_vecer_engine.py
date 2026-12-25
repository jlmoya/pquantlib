"""ContinuousArithmeticAsianVecerEngine — Vecer 2001 PDE engine.

# C++ parity: ql/experimental/exoticoptions/continuousarithmeticasianvecerengine.{hpp,cpp} (v1.43).

A change of variables turns the equation in the spot and the average into one
with a single state. Crank-Nicolson steps solve it. The value is zero at the
lower end of the grid and has the slope one at the upper end.

Only averages that have not started yet are supported.

Reference: J. Vecer, "A new PDE approach for pricing arithmetic average Asian
options", Journal of Computational Finance 4(4), 2001.
"""

from __future__ import annotations

import math

import numpy as np

from pquantlib import qassert
from pquantlib.exercise import Exercise
from pquantlib.instruments.asian_option import (
    AverageType,
    ContinuousAveragingAsianOptionArguments,
)
from pquantlib.instruments.european_option import EuropeanOption
from pquantlib.instruments.one_asset_option import OneAssetOptionResults
from pquantlib.math import ieee
from pquantlib.math.array import Array
from pquantlib.methods.finitedifferences.tridiagonal_operator import TridiagonalOperator
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import OptionType, StrikedTypePayoff
from pquantlib.pricingengines.generic_engine import GenericEngine
from pquantlib.pricingengines.vanilla.analytic_european_engine import (
    AnalyticEuropeanEngine,
)
from pquantlib.processes.generalized_black_scholes_process import (
    GeneralizedBlackScholesProcess,
)
from pquantlib.quotes.quote import Quote
from pquantlib.time.compounding import Compounding
from pquantlib.time.date import Date
from pquantlib.time.frequency import Frequency

_VECER_EPS = 1e-5


def _cont_strategy(t: float, t1: float, t2: float, v: float, r: float) -> float:
    """Replication of running-average forward by holding ``cont_strategy(t)`` assets.

    # C++ parity:
    # ``ContinuousArithmeticAsianVecerEngine::cont_strategy(t, T1, T2, v, r)``.
    """
    qassert.require(t1 <= t2, "Average Start must be before Average End")
    if abs(t - t2) < _VECER_EPS:
        return 0.0
    if t < t1:
        if abs(r - v) >= _VECER_EPS:
            return (
                ieee.exp(v * (t - t2))
                * (1.0 - ieee.exp((v - r) * (t2 - t1)))
                / ((r - v) * (t2 - t1))
            )
        return ieee.exp(v * (t - t2))
    if abs(r - v) >= _VECER_EPS:
        return (
            ieee.exp(v * (t - t2))
            * (1.0 - ieee.exp((v - r) * (t2 - t)))
            / ((r - v) * (t2 - t1))
        )
    return ieee.exp(v * (t - t2)) * (t2 - t) / (t2 - t1)


class ContinuousArithmeticAsianVecerEngine(
    GenericEngine[ContinuousAveragingAsianOptionArguments, OneAssetOptionResults]
):
    """Vecer 2001 PDE engine for continuously-averaged arithmetic Asians.

    # C++ parity: ``ContinuousArithmeticAsianVecerEngine``.
    """

    def __init__(
        self,
        process: GeneralizedBlackScholesProcess,
        current_average: Quote,
        start_date: Date,
        time_steps: int = 100,
        asset_steps: int = 100,
        z_min: float = -1.0,
        z_max: float = 1.0,
    ) -> None:
        super().__init__(
            ContinuousAveragingAsianOptionArguments(), OneAssetOptionResults()
        )
        self._process: GeneralizedBlackScholesProcess = process
        self._current_average: Quote = current_average
        self._start_date: Date = start_date
        self._z_min: float = z_min
        self._z_max: float = z_max
        self._time_steps: int = time_steps
        self._asset_steps: int = asset_steps
        process.register_with(self)
        current_average.register_with(self)

    def calculate(self) -> None:  # noqa: PLR0915 — one C++ function
        """Run the Vecer PDE.

        # C++ parity:
        # ``ContinuousArithmeticAsianVecerEngine::calculate``.
        """
        args = self._arguments
        results = self._results

        qassert.require(
            args.average_type == AverageType.Arithmetic,
            "not an Arithmetic average option",
        )
        assert args.exercise is not None
        qassert.require(
            args.exercise.type() == Exercise.Type.European,
            "not an European Option",
        )

        rfdc = self._process.risk_free_rate().day_counter()
        s_0 = self._process.state_variable().value()

        payoff = args.payoff
        qassert.require(
            isinstance(payoff, StrikedTypePayoff), "non-plain payoff given"
        )
        assert isinstance(payoff, StrikedTypePayoff)

        maturity = args.exercise.last_date()
        x_strike = payoff.strike()
        qassert.require(
            self._z_min <= 0 and self._z_max >= 0,
            "strike (0 for vecer fixed strike asian)  not on Grid",
        )

        sigma = self._process.black_volatility().black_vol(maturity, x_strike)
        r = self._process.risk_free_rate().zero_rate(
            maturity, Compounding.Continuous, Frequency.NoFrequency
        ).rate()
        q = self._process.dividend_yield().zero_rate(
            maturity, Compounding.Continuous, Frequency.NoFrequency
        ).rate()

        today = ObservableSettings().evaluation_date_or_today()
        qassert.require(
            self._start_date >= today, "Seasoned Asian not yet implemented"
        )

        t = rfdc.year_fraction(today, maturity)
        t1 = rfdc.year_fraction(today, self._start_date)  # Average Begin
        t2 = t  # Average End (= Maturity in this version)

        results.reset()

        if (t2 - t1) < 0.001:
            # Vanilla short-circuit: degenerate to a European option.
            european_option = EuropeanOption(payoff, args.exercise)
            european_option.set_pricing_engine(AnalyticEuropeanEngine(self._process))
            results.value = european_option.npv()
            return

        theta = 0.5  # Crank-Nicolson.
        z_0 = (
            _cont_strategy(0.0, t1, t2, q, r) - ieee.exp(-r * t) * x_strike / s_0
        )

        qassert.require(
            self._z_min <= z_0 <= self._z_max, "spot not on grid"
        )

        n = self._asset_steps
        h = (self._z_max - self._z_min) / n  # space step
        k = t / self._time_steps  # time step
        s_vec = np.array([self._z_min + i * h for i in range(n + 1)], dtype=np.float64)
        sigma2 = sigma * sigma
        identity = TridiagonalOperator.identity(n + 1)

        def vecer_operator(time: float) -> TridiagonalOperator:
            """The second derivative times ``0.5 * sigma^2 * vecerTerm^2``; the first and the last row are zero."""
            hedge = ieee.exp(-q * time) * _cont_strategy(time, t1, t2, q, r)
            gamma_op = TridiagonalOperator(n + 1)
            for i in range(1, n):
                vecer_term = float(s_vec[i]) - hedge
                factor = 0.5 * sigma2 * vecer_term * vecer_term
                gamma_op.set_mid_row(
                    i, factor * (1 / (h * h)), factor * (-2 / (h * h)), factor * (1 / (h * h))
                )
            return gamma_op

        # the payoff of a call; a put follows from the parity below
        u: Array = np.maximum(s_vec, 0.0)
        for j in range(1, self._time_steps + 1):
            explicit_part = identity.add(
                vecer_operator(t - (j - 1) * k).multiply((1 - theta) * k)
            )
            explicit_part.set_first_row(1.0, 0.0)
            explicit_part.set_last_row(-1.0, 1.0)
            u = explicit_part.apply_to(u)
            u[n] = u[n - 1] + h
            u[0] = 0.0

            implicit_part = identity.subtract(vecer_operator(t - j * k).multiply(theta * k))
            implicit_part.set_first_row(1.0, 0.0)
            implicit_part.set_last_row(-1.0, 1.0)
            rhs = u.copy()
            rhs[0] = 0.0
            rhs[n] = h
            u = implicit_part.solve_for(rhs)

        # Linear interpolate at z_0.
        lower_i = math.floor((z_0 - self._z_min) / h)
        pv = float(u[lower_i] + (u[lower_i + 1] - u[lower_i]) * (z_0 - s_vec[lower_i]) / h)

        results.value = s_0 * pv

        if payoff.option_type() == OptionType.Put:
            # Apply call-put parity for Asians.
            if r == q:
                expected_average = s_0
            else:
                expected_average = (
                    s_0
                    * (ieee.exp((r - q) * t2) - ieee.exp((r - q) * t1))
                    / ((r - q) * (t2 - t1))
                )
            asian_forward = ieee.exp(-r * t2) * (expected_average - x_strike)
            assert results.value is not None
            results.value = results.value - asian_forward

    def update(self) -> None:
        self.notify_observers()


__all__ = ["ContinuousArithmeticAsianVecerEngine"]
