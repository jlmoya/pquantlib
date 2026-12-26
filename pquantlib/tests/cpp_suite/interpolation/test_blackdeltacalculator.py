"""Deltas of currency options in the four conventions, and the strikes that belong to them.

# C++ parity: test-suite/blackdeltacalculator.cpp (v1.44.1).
"""

from __future__ import annotations

import math

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.exercise import EuropeanExercise
from pquantlib.instruments.european_option import EuropeanOption
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.vanilla.analytic_european_engine import AnalyticEuropeanEngine
from pquantlib.pricingengines.vanilla.black_delta_calculator import BlackDeltaCalculator
from pquantlib.processes.black_scholes_merton_process import BlackScholesMertonProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.black_constant_vol import BlackConstantVol
from pquantlib.termstructures.volatility.equity_fx.delta_vol_quote import AtmType, DeltaType
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date

from ..utilities import time_to_days

# option type, delta type, spot, domestic discount, foreign discount, standard deviation, strike, delta; from a
# parallel implementation in R, the last two from Castagna, "FX Options and Smile Risk" (Wiley 2009)
_DELTAS = (
    (OptionType.Call, DeltaType.Spot, 1.421, 0.997306, 0.992266, 0.1180654, 1.608080, 0.15),
    (OptionType.Call, DeltaType.PaSpot, 1.421, 0.997306, 0.992266, 0.1180654, 1.600545, 0.15),
    (OptionType.Call, DeltaType.Fwd, 1.421, 0.997306, 0.992266, 0.1180654, 1.609029, 0.15),
    (OptionType.Call, DeltaType.PaFwd, 1.421, 0.997306, 0.992266, 0.1180654, 1.601550, 0.15),
    (OptionType.Call, DeltaType.Spot, 122.121, 0.9695434, 0.9872347, 0.0887676, 119.8031, 0.67),
    (OptionType.Call, DeltaType.PaSpot, 122.121, 0.9695434, 0.9872347, 0.0887676, 117.7096, 0.67),
    (OptionType.Call, DeltaType.Fwd, 122.121, 0.9695434, 0.9872347, 0.0887676, 120.0592, 0.67),
    (OptionType.Call, DeltaType.PaFwd, 122.121, 0.9695434, 0.9872347, 0.0887676, 118.0532, 0.67),
    (OptionType.Put, DeltaType.Spot, 3.4582, 0.99979, 0.9250616, 0.3199034, 4.964924, -0.821),
    (OptionType.Put, DeltaType.PaSpot, 3.4582, 0.99979, 0.9250616, 0.3199034, 3.778327, -0.821),
    (OptionType.Put, DeltaType.Fwd, 3.4582, 0.99979, 0.9250616, 0.3199034, 4.51896, -0.821),
    (OptionType.Put, DeltaType.PaFwd, 3.4582, 0.99979, 0.9250616, 0.3199034, 3.65728, -0.821),
    (OptionType.Put, DeltaType.Spot, 103.00, 0.99482, 0.98508, 0.07247845, 97.47, -0.25),
    (OptionType.Put, DeltaType.PaSpot, 103.00, 0.99482, 0.98508, 0.07247845, 97.22, -0.25),
)


class _Market:
    """The curves that the cases with option data share.

    As in C++, the domestic curve is on the quote of the foreign one, so its own rate is never used.
    """

    def __init__(self) -> None:
        self.today = Date.todays_date()
        self.spot = SimpleQuote(0.0)
        self.q_rate = SimpleQuote(0.0)
        self.r_rate = SimpleQuote(0.0)
        self.volatility = SimpleQuote(0.0)
        self.foreign = FlatForward(self.today, self.q_rate, Actual360())
        self.domestic = FlatForward(self.today, self.q_rate, Actual360())
        self.black_volatility = BlackConstantVol(
            reference_date=self.today, calendar=TARGET(), volatility=self.volatility, day_counter=Actual360()
        )

    def set(self, spot: float, q: float, r: float, volatility: float) -> None:
        self.spot.set_value(spot)
        self.volatility.set_value(volatility)
        self.r_rate.set_value(r)
        self.q_rate.set_value(q)

    def calculator(self, option_type: OptionType, delta_type: DeltaType, date: Date) -> BlackDeltaCalculator:
        return BlackDeltaCalculator(
            option_type,
            delta_type,
            self.spot.value(),
            self.domestic.discount(date),
            self.foreign.discount(date),
            math.sqrt(self.black_volatility.black_variance(date, 0.0)),
        )


def test_delta_values() -> None:
    failures: list[str] = []
    for i, row in enumerate(_DELTAS):
        option_type, delta_type, spot, domestic, foreign, std_dev, strike, delta = row
        calculator = BlackDeltaCalculator(option_type, delta_type, spot, domestic, foreign, std_dev)
        calculated = calculator.delta_from_strike(strike)
        if not abs(calculated - delta) <= 1.0e-3:
            failures.append(f"{i}: delta {calculated} instead of {delta}")
        # not that small, because the strikes can come from a numerical procedure
        calculated = calculator.strike_from_delta(delta)
        if not abs(calculated - strike) <= 1.0e-2:
            failures.append(f"{i}: strike {calculated} instead of {strike}")
    assert not failures, "\n".join(failures)


def test_delta_price_consistency() -> None:
    """A premium-adjusted delta is the delta of the Black-Scholes engine without the premium."""
    tolerance = 1.0e-10
    market = _Market()
    failures: list[str] = []
    # option type, strike, spot, q, r, time, volatility
    for option_type, strike, spot, q, r, t, volatility in (
        (OptionType.Call, 0.9123, 1.2212, 0.0231, 0.0000, 0.25, 0.301),
        (OptionType.Call, 0.9234, 1.2212, 0.0231, 0.0000, 0.35, 0.111),
        (OptionType.Call, 0.9783, 1.2212, 0.0231, 0.0000, 0.45, 0.071),
        (OptionType.Call, 1.0000, 1.2212, 0.0231, 0.0000, 0.55, 0.082),
        (OptionType.Call, 1.1230, 1.2212, 0.0231, 0.0000, 0.65, 0.012),
        (OptionType.Call, 1.2212, 1.2212, 0.0231, 0.0000, 0.75, 0.129),
        (OptionType.Call, 1.3212, 1.2212, 0.0231, 0.0000, 0.85, 0.034),
        (OptionType.Call, 1.3923, 1.2212, 0.0131, 0.2344, 0.95, 0.001),
        (OptionType.Call, 1.3455, 1.2212, 0.0000, 0.0000, 1.00, 0.127),
        (OptionType.Put, 0.9123, 1.2212, 0.0231, 0.0000, 0.25, 0.301),
        (OptionType.Put, 0.9234, 1.2212, 0.0231, 0.0000, 0.35, 0.111),
        (OptionType.Put, 0.9783, 1.2212, 0.0231, 0.0000, 0.45, 0.071),
        (OptionType.Put, 1.0000, 1.2212, 0.0231, 0.0000, 0.55, 0.082),
        (OptionType.Put, 1.1230, 1.2212, 0.0231, 0.0000, 0.65, 0.012),
        (OptionType.Put, 1.2212, 1.2212, 0.0231, 0.0000, 0.75, 0.129),
        (OptionType.Put, 1.3212, 1.2212, 0.0231, 0.0000, 0.85, 0.034),
        (OptionType.Put, 1.3923, 1.2212, 0.0131, 0.2344, 0.95, 0.001),
        (OptionType.Put, 1.3455, 1.2212, 0.0000, 0.0000, 1.00, 0.127),
        (OptionType.Put, 1.3455, 1.2212, 0.0000, 0.0000, 0.50, 0.000),
        (OptionType.Put, 0.0000, 1.2212, 0.0000, 0.0000, 1.50, 0.133),
        (OptionType.Put, 0.0000, 1.2212, 0.0000, 0.0000, 1.00, 0.133),
    ):
        market.set(spot, q, r, volatility)
        date = market.today + time_to_days(t)
        std_dev = math.sqrt(market.black_volatility.black_variance(date, 0.0))
        foreign_discount = market.foreign.discount(date)
        calculator = market.calculator(option_type, DeltaType.PaSpot, date)

        process = BlackScholesMertonProcess(
            x0=market.spot,
            dividend_ts=market.foreign,
            risk_free_ts=market.domestic,
            black_vol_ts=market.black_volatility,
        )
        option = EuropeanOption(PlainVanillaPayoff(option_type, strike), EuropeanExercise(date))
        option.set_pricing_engine(AnalyticEuropeanEngine(process))
        delta = 0.0
        if std_dev > 0.0:
            delta = option.delta()
        else:
            forward = spot * foreign_discount / market.domestic.discount(date)
            if option_type == OptionType.Call and forward > strike:
                delta = 1.0
            elif option_type == OptionType.Put and forward < strike:
                delta = -1.0

        premium_adjusted = delta - option.npv() / spot
        for delta_type, expected in (
            (DeltaType.PaSpot, premium_adjusted),
            (DeltaType.PaFwd, premium_adjusted / foreign_discount),
            (DeltaType.Spot, delta),
        ):
            calculator.set_delta_type(delta_type)
            calculated = calculator.delta_from_strike(strike)
            if not abs(calculated - expected) <= tolerance:
                failures.append(
                    f"{option_type.name}, {strike=}, {t=}, {volatility=}, {delta_type.name}: "
                    f"{calculated} instead of {expected}"
                )
    assert not failures, "\n".join(failures)


def test_put_call_parity() -> None:
    """With the data of E.G. Haug, "Option pricing formulas" (McGraw-Hill 1998), pages 11-16."""
    tolerance = 1.0e-10
    market = _Market()
    failures: list[str] = []
    # option type (not used), strike, spot, q, r, time, volatility
    for _, strike, spot, q, r, t, volatility in (
        (OptionType.Call, 65.00, 60.00, 0.00, 0.08, 0.25, 0.30),
        (OptionType.Put, 95.00, 100.00, 0.05, 0.10, 0.50, 0.20),
        (OptionType.Put, 19.00, 19.00, 0.10, 0.10, 0.75, 0.28),
        (OptionType.Call, 19.00, 19.00, 0.10, 0.10, 0.75, 0.28),
        (OptionType.Call, 1.60, 1.56, 0.08, 0.06, 0.50, 0.12),
        (OptionType.Put, 70.00, 75.00, 0.05, 0.10, 0.50, 0.35),
        (OptionType.Call, 100.00, 90.00, 0.10, 0.10, 0.10, 0.15),
        (OptionType.Call, 100.00, 100.00, 0.10, 0.10, 0.10, 0.15),
        (OptionType.Call, 100.00, 110.00, 0.10, 0.10, 0.10, 0.15),
        (OptionType.Call, 100.00, 90.00, 0.10, 0.10, 0.10, 0.25),
        (OptionType.Call, 100.00, 100.00, 0.10, 0.10, 0.10, 0.25),
        (OptionType.Call, 100.00, 110.00, 0.10, 0.10, 0.10, 0.25),
        (OptionType.Call, 100.00, 90.00, 0.10, 0.10, 0.10, 0.35),
        (OptionType.Call, 100.00, 100.00, 0.10, 0.10, 0.10, 0.35),
        (OptionType.Call, 100.00, 110.00, 0.10, 0.10, 0.10, 0.35),
        (OptionType.Call, 100.00, 90.00, 0.10, 0.10, 0.50, 0.15),
        (OptionType.Call, 100.00, 100.00, 0.10, 0.10, 0.50, 0.15),
        (OptionType.Call, 100.00, 110.00, 0.10, 0.10, 0.50, 0.15),
        (OptionType.Call, 100.00, 90.00, 0.10, 0.10, 0.50, 0.25),
        (OptionType.Call, 100.00, 100.00, 0.10, 0.10, 0.50, 0.25),
        (OptionType.Call, 100.00, 110.00, 0.10, 0.10, 0.50, 0.25),
        (OptionType.Call, 100.00, 90.00, 0.10, 0.10, 0.50, 0.35),
        (OptionType.Call, 100.00, 100.00, 0.10, 0.10, 0.50, 0.35),
        (OptionType.Call, 100.00, 110.00, 0.10, 0.10, 0.50, 0.35),
        (OptionType.Put, 100.00, 90.00, 0.10, 0.10, 0.10, 0.15),
        (OptionType.Put, 100.00, 100.00, 0.10, 0.10, 0.10, 0.15),
        (OptionType.Put, 100.00, 110.00, 0.10, 0.10, 0.10, 0.15),
        (OptionType.Put, 100.00, 90.00, 0.10, 0.10, 0.10, 0.25),
        (OptionType.Put, 100.00, 100.00, 0.10, 0.10, 0.10, 0.25),
        (OptionType.Put, 100.00, 110.00, 0.10, 0.10, 0.10, 0.25),
        (OptionType.Put, 100.00, 90.00, 0.10, 0.10, 0.10, 0.35),
        (OptionType.Put, 100.00, 100.00, 0.10, 0.10, 0.10, 0.35),
        (OptionType.Put, 100.00, 110.00, 0.10, 0.10, 0.10, 0.35),
        (OptionType.Put, 100.00, 90.00, 0.10, 0.10, 0.50, 0.15),
        (OptionType.Put, 100.00, 100.00, 0.10, 0.10, 0.50, 0.15),
        (OptionType.Put, 100.00, 110.00, 0.10, 0.10, 0.50, 0.15),
        (OptionType.Put, 100.00, 90.00, 0.10, 0.10, 0.50, 0.25),
        (OptionType.Put, 100.00, 100.00, 0.10, 0.10, 0.50, 0.25),
        (OptionType.Put, 100.00, 110.00, 0.10, 0.10, 0.50, 0.25),
        (OptionType.Put, 100.00, 90.00, 0.10, 0.10, 0.50, 0.35),
        (OptionType.Put, 100.00, 100.00, 0.10, 0.10, 0.50, 0.35),
        (OptionType.Put, 100.00, 110.00, 0.10, 0.10, 0.50, 0.35),
        (OptionType.Call, 40.00, 42.00, 0.08, 0.04, 0.75, 0.35),
    ):
        market.set(spot, q, r, volatility)
        date = market.today + time_to_days(t)
        foreign_discount = market.foreign.discount(date)
        forward = spot * foreign_discount / market.domestic.discount(date)
        calculator = market.calculator(OptionType.Call, DeltaType.Spot, date)
        for delta_type, expected in (
            (DeltaType.Spot, foreign_discount),
            (DeltaType.Fwd, 1.0),
            (DeltaType.PaSpot, foreign_discount * strike / forward),
            (DeltaType.PaFwd, strike / forward),
        ):
            calculator.set_delta_type(delta_type)
            calculator.set_option_type(OptionType.Call)
            call = calculator.delta_from_strike(strike)
            calculator.set_option_type(OptionType.Put)
            put = calculator.delta_from_strike(strike)
            if not abs(expected - (call - put)) <= tolerance:
                failures.append(
                    f"{strike=}, {spot=}, {t=}, {volatility=}, {delta_type.name}: call {call} and put {put}, "
                    f"difference {call - put} instead of {expected}"
                )
    assert not failures, "\n".join(failures)


def test_atm_calcs() -> None:
    tolerance = 1.0e-2
    failures: list[str] = []
    for i, (_, quoted_type, spot, domestic, foreign, std_dev, _, _) in enumerate(
        (
            *_DELTAS,
            # without volatility the strike at the money is the forward
            (OptionType.Call, DeltaType.Fwd, 103.00, 0.99482, 0.98508, 0.0, 101.0013, 0.5),
            (OptionType.Call, DeltaType.Spot, 103.00, 0.99482, 0.98508, 0.0, 101.0013, 0.99482 * 0.5),
        )
    ):
        calculator = BlackDeltaCalculator(OptionType.Call, quoted_type, spot, domestic, foreign, std_dev)
        # delta neutrality
        for delta_type in (quoted_type, DeltaType.Fwd, DeltaType.PaSpot, DeltaType.PaFwd):
            calculator.set_delta_type(delta_type)
            strike = calculator.atm_strike(AtmType.AtmDeltaNeutral)
            calculator.set_option_type(OptionType.Call)
            call = calculator.delta_from_strike(strike)
            calculator.set_option_type(OptionType.Put)
            put = calculator.delta_from_strike(strike)
            calculator.set_option_type(OptionType.Call)
            if not abs(call + put) <= tolerance:
                failures.append(f"{i}, {delta_type.name}: the sum of the deltas is {call + put} instead of 0")

        calculated = calculator.atm_strike(AtmType.AtmFwd)
        expected = spot * foreign / domestic
        if not abs(expected - calculated) <= tolerance:
            failures.append(f"{i}: strike at the forward {calculated} instead of {expected}")

        calculator.set_delta_type(DeltaType.Fwd)
        calculated = abs(calculator.delta_from_strike(calculator.atm_strike(AtmType.AtmPutCall50)))
        if not abs(0.50 - calculated) <= tolerance:
            failures.append(f"{i}: delta {calculated} instead of 0.5")
    assert not failures, "\n".join(failures)
