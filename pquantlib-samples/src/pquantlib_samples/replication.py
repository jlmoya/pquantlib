"""Replication sample: a down-and-out barrier option as a portfolio of European options.

The portfolios are composite instruments, built as in section 10.2 of Mark Joshi, "The Concepts and Practice of
Mathematical Finance".

# C++ parity: Examples/Replication/Replication.cpp (v1.44.1).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exercise import EuropeanExercise
from pquantlib.instruments.barrier_option import BarrierOption, BarrierType
from pquantlib.instruments.composite_instrument import CompositeInstrument
from pquantlib.instruments.european_option import EuropeanOption
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import CashOrNothingPayoff, OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.barrier.analytic_barrier_engine import AnalyticBarrierEngine
from pquantlib.pricingengines.vanilla.analytic_european_engine import AnalyticEuropeanEngine
from pquantlib.processes.black_scholes_process import BlackScholesProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.black_constant_vol import BlackConstantVol
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_TODAY: Final = Date.from_ymd(29, Month.May, 2006)
_BARRIER: Final = 70.0
_STRIKE: Final = 100.0
_UNDERLYING: Final = 100.0


def _kill_at_barrier(
    portfolio: CompositeInstrument,
    underlying: SimpleQuote,
    engine: AnalyticEuropeanEngine,
    last: int,
    step: int,
    unit: TimeUnit,
) -> None:
    """Subtract puts struck at the barrier, from the last date to the first.

    The notional of each one makes the portfolio worthless if the underlying is at the barrier one step before the put
    expires.
    """
    settings = ObservableSettings()
    for i in range(last, step - 1, -step):
        put = EuropeanOption(
            PlainVanillaPayoff(OptionType.Put, _BARRIER), EuropeanExercise(_TODAY + Period(i, unit))
        )
        put.set_pricing_engine(engine)
        settings.evaluation_date = _TODAY + Period(i - step, unit)
        underlying.set_value(_BARRIER)
        portfolio.subtract(put, portfolio.npv() / put.npv())
    settings.evaluation_date = _TODAY
    underlying.set_value(_UNDERLYING)


def _heading(title: str) -> None:
    print("=" * 75)
    print(title)
    print("=" * 75)
    _row("Option", "NPV", "Error")
    print("-" * 75)


def _row(name: str, value: str, error: str) -> None:
    print(f"{name:<45}{value:<15}{error:<15}")


def _table(option: BarrierOption, portfolios: Sequence[tuple[int, CompositeInstrument]]) -> None:
    reference = option.npv()
    _row("Original barrier option", f"{reference:.6f}", "N/A")
    for dates, portfolio in portfolios:
        value = portfolio.npv()
        _row(f"Replicating portfolio ({dates} dates)", f"{value:.6f}", f"{value - reference:.6f}")


def run() -> None:
    print()
    ObservableSettings().evaluation_date = _TODAY
    underlying = SimpleQuote(_UNDERLYING)
    day_counter = Actual365Fixed()
    process = BlackScholesProcess(
        x0=underlying,
        risk_free_ts=FlatForward(
            None, SimpleQuote(0.04), day_counter, settlement_days=0, calendar=NullCalendar()
        ),
        black_vol_ts=BlackConstantVol(
            settlement_days=0, calendar=NullCalendar(), volatility=SimpleQuote(0.20), day_counter=day_counter
        ),
    )
    engine = AnalyticEuropeanEngine(process)
    exercise = EuropeanExercise(_TODAY + Period(1, TimeUnit.Years))
    payoff = PlainVanillaPayoff(OptionType.Put, _STRIKE)
    option = BarrierOption(BarrierType.DownOut, _BARRIER, 0.0, payoff, exercise)
    option.set_pricing_engine(AnalyticBarrierEngine(process))

    # The payoff at maturity is the same for all portfolios: as shown by Joshi, a put struck at K, ...
    put = EuropeanOption(payoff, exercise)
    # ... minus K-B digital puts struck at B, ...
    digital_put = EuropeanOption(CashOrNothingPayoff(OptionType.Put, _BARRIER, 1.0), exercise)
    # ... minus a put struck at B.
    lower_put = EuropeanOption(PlainVanillaPayoff(OptionType.Put, _BARRIER), exercise)
    for part in (put, digital_put, lower_put):
        part.set_pricing_engine(engine)

    portfolios: list[tuple[int, CompositeInstrument]] = []
    for dates, last, step, unit in (
        (12, 12, 1, TimeUnit.Months),
        (26, 52, 2, TimeUnit.Weeks),
        (52, 52, 1, TimeUnit.Weeks),
    ):
        portfolio = CompositeInstrument()
        portfolio.add(put)
        portfolio.subtract(digital_put, _STRIKE - _BARRIER)
        portfolio.subtract(lower_put)
        _kill_at_barrier(portfolio, underlying, engine, last, step, unit)
        portfolios.append((dates, portfolio))

    print()
    _heading("Initial market conditions")
    _table(option, portfolios)

    # Does the replication hold when the market moves?
    _heading("Modified market conditions: out of the money")
    underlying.set_value(110.0)
    _table(option, portfolios)
    _heading("Modified market conditions: in the money")
    underlying.set_value(90.0)
    _table(option, portfolios)

    print("=" * 75)
    print()
    print("The replication seems to be less robust when volatility and ")
    print("risk-free rate are changed. Feel free to experiment with ")
    print("the example and contribute a patch if you spot any errors.")


if __name__ == "__main__":
    run()
