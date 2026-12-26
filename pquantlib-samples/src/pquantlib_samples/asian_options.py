"""AsianOptions sample: puts on discrete and continuous averages, arithmetic and geometric, with the engines for each.

# C++ parity: Examples/AsianOption/AsianOption.cpp (v1.44.1).
"""

from __future__ import annotations

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exercise import EuropeanExercise
from pquantlib.instruments.asian_option import ContinuousAveragingAsianOption, DiscreteAveragingAsianOption
from pquantlib.instruments.average_type import AverageType
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.asian.analytic_continuous_geometric_average_price_engine import (
    AnalyticContinuousGeometricAveragePriceAsianEngine,
)
from pquantlib.pricingengines.asian.analytic_discrete_geometric_average_price_engine import (
    AnalyticDiscreteGeometricAveragePriceAsianEngine,
)
from pquantlib.pricingengines.asian.continuous_arithmetic_asian_levy_engine import (
    ContinuousArithmeticAsianLevyEngine,
)
from pquantlib.pricingengines.asian.fd_black_scholes_asian_engine import FdBlackScholesAsianEngine
from pquantlib.pricingengines.asian.mc_discr_arith_av_price import MakeMCDiscreteArithmeticAPEngine
from pquantlib.pricingengines.asian.mc_discr_geom_av_price import MakeMCDiscreteGeometricAPEngine
from pquantlib.pricingengines.asian.turnbull_wakeman_asian_engine import TurnbullWakemanAsianEngine
from pquantlib.pricingengines.pricing_engine import PricingEngine
from pquantlib.processes.black_scholes_merton_process import BlackScholesMertonProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.black_constant_vol import BlackConstantVol
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.time_unit import TimeUnit
from pquantlib.utilities.data_formatters import rate


def _value(option: DiscreteAveragingAsianOption | ContinuousAveragingAsianOption, engine: PricingEngine) -> str:
    option.set_pricing_engine(engine)
    return f"{option.npv():.6f}"


def _title(text: str) -> None:
    print()
    print(text)
    print("=" * len(text))


def _row(method: str, value: str) -> None:
    print(f"{method:<40}{value:<16}")


def _summary_row(averaging: str, method: str, value: str) -> None:
    print(f"{averaging:<24}{method:<36}{value}")


def _monthly_dates(first: Date, last: Date) -> list[Date]:
    dates: list[Date] = []
    d = first
    while d <= last:
        dates.append(d)
        d = TARGET().advance(d, 1, TimeUnit.Months)
    return dates


def run() -> None:
    settlement_date = Date.from_ymd(17, Month.November, 2025)
    ObservableSettings().evaluation_date = Date.from_ymd(15, Month.November, 2025)

    option_type = OptionType.Put
    underlying = 100.0
    strike = 100.0
    dividend_yield = 0.03
    risk_free_rate = 0.06
    volatility = 0.20
    maturity = Date.from_ymd(17, Month.November, 2026)
    day_counter = Actual365Fixed()
    fixing_dates = _monthly_dates(settlement_date, maturity)

    for line in (
        "",
        "Asian Option Pricing Example",
        "=============================",
        "",
        f"Option type = {option_type}",
        f"Maturity = {maturity}",
        f"Underlying price = {underlying:g}",
        f"Strike = {strike:g}",
        f"Risk-free interest rate = {rate(risk_free_rate)}",
        f"Dividend yield = {rate(dividend_yield)}",
        f"Volatility = {rate(volatility)}",
        "",
        f"Number of fixings: {len(fixing_dates)}",
        "",
    ):
        print(line)

    process = BlackScholesMertonProcess(
        x0=SimpleQuote(underlying),
        dividend_ts=FlatForward.from_rate(settlement_date, dividend_yield, day_counter),
        risk_free_ts=FlatForward.from_rate(settlement_date, risk_free_rate, day_counter),
        black_vol_ts=BlackConstantVol(
            reference_date=settlement_date, calendar=TARGET(), volatility=volatility, day_counter=day_counter
        ),
    )
    payoff = PlainVanillaPayoff(option_type, strike)
    exercise = EuropeanExercise(maturity)

    # Nothing is fixed yet: the running sum, or product, does not count.
    discrete_arithmetic = DiscreteAveragingAsianOption(
        AverageType.Arithmetic, 0.0, 0, fixing_dates, payoff, exercise
    )
    discrete_geometric = DiscreteAveragingAsianOption(
        AverageType.Geometric, 0.0, 0, fixing_dates, payoff, exercise
    )
    continuous_arithmetic = ContinuousAveragingAsianOption(
        AverageType.Arithmetic, payoff, exercise, settlement_date
    )
    continuous_geometric = ContinuousAveragingAsianOption(AverageType.Geometric, payoff, exercise)

    samples = 10000
    seed = 42
    geometric_analytic = AnalyticDiscreteGeometricAveragePriceAsianEngine(process)
    turnbull_wakeman = TurnbullWakemanAsianEngine(process)
    continuous_analytic = AnalyticContinuousGeometricAveragePriceAsianEngine(process)
    levy = ContinuousArithmeticAsianLevyEngine(process, SimpleQuote(0.0))

    def with_control_variate() -> PricingEngine:
        return (
            MakeMCDiscreteArithmeticAPEngine(process)
            .with_samples(samples)
            .with_control_variate()
            .with_seed(seed)
            .engine()
        )

    _title("DISCRETE AVERAGING - GEOMETRIC AVERAGE")
    _row("Analytic (Discrete Geometric)", _value(discrete_geometric, geometric_analytic))
    _row(
        "Monte Carlo (Discrete Geometric)",
        _value(
            discrete_geometric,
            MakeMCDiscreteGeometricAPEngine(process).with_samples(samples).with_seed(seed).engine(),
        ),
    )

    _title("DISCRETE AVERAGING - ARITHMETIC AVERAGE")
    _row(
        "Monte Carlo (Discrete Arithmetic)",
        _value(
            discrete_arithmetic,
            MakeMCDiscreteArithmeticAPEngine(process).with_samples(samples).with_seed(seed).engine(),
        ),
    )
    _row("MC with Control Variate", _value(discrete_arithmetic, with_control_variate()))
    _row("Turnbull-Wakeman Approximation", _value(discrete_arithmetic, turnbull_wakeman))
    _row(
        "Finite Differences (PDE)",
        _value(discrete_arithmetic, FdBlackScholesAsianEngine(process, 100, 100, 50)),
    )

    _title("CONTINUOUS AVERAGING - GEOMETRIC AVERAGE")
    _row("Analytic (Continuous Geometric)", _value(continuous_geometric, continuous_analytic))

    _title("CONTINUOUS AVERAGING - ARITHMETIC AVERAGE")
    _row("Continuous Arithmetic Levy Engine", _value(continuous_arithmetic, levy))

    _title("SUMMARY COMPARISON")
    print()
    _summary_row("Averaging Type", "Method", "NPV")
    print("-" * 80)
    _summary_row("Discrete Geometric", "Analytic", _value(discrete_geometric, geometric_analytic))
    _summary_row(
        "Discrete Arithmetic",
        "Monte Carlo (Control Variate)",
        _value(discrete_arithmetic, with_control_variate()),
    )
    _summary_row("Discrete Arithmetic", "Turnbull-Wakeman", _value(discrete_arithmetic, turnbull_wakeman))
    _summary_row("Continuous Geometric", "Analytic", _value(continuous_geometric, continuous_analytic))
    _summary_row("Continuous Arithmetic", "Levy Engine", _value(continuous_arithmetic, levy))
    print()


if __name__ == "__main__":
    run()
