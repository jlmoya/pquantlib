"""Vanilla options with cash dividends: analytic, semi-analytic and finite difference engines.

# C++ parity: test-suite/dividendoption.cpp (v1.44.1).
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterator

import pytest

from pquantlib.cashflows.dividend import dividend_vector
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.exceptions import LibraryException
from pquantlib.exercise import AmericanExercise, EuropeanExercise, Exercise
from pquantlib.instruments.vanilla_option import VanillaOption
from pquantlib.math.randomnumbers.mersenne_twister import MersenneTwisterUniformRng
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.pricing_engine import PricingEngine
from pquantlib.pricingengines.vanilla.analytic_dividend_european_engine import AnalyticDividendEuropeanEngine
from pquantlib.pricingengines.vanilla.analytic_european_engine import AnalyticEuropeanEngine
from pquantlib.pricingengines.vanilla.cash_dividend_european_engine import (
    CashDividendEuropeanEngine,
    CashDividendModel,
)
from pquantlib.pricingengines.vanilla.fd_black_scholes_vanilla_engine import MakeFdBlackScholesVanillaEngine
from pquantlib.processes.black_scholes_merton_process import BlackScholesMertonProcess
from pquantlib.quotes.quote import Quote
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.black_variance_curve import BlackVarianceCurve
from pquantlib.termstructures.yield_.zero_curve import ZeroCurve
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit
from tests.cpp_suite.utilities import flat_rate, flat_vol, relative_error

_CALL, _PUT = OptionType.Call, OptionType.Put
_SPOT, _ESCROWED = CashDividendModel.Spot, CashDividendModel.Escrowed
_D, _M, _Y = TimeUnit.Days, TimeUnit.Months, TimeUnit.Years
_STRIKES = (50.0, 99.5, 100.0, 100.5, 150.0)
_RATES = (0.01, 0.05, 0.15)


def _set_today(day: int, month: Month, year: int) -> Date:
    today = Date.from_ymd(day, month, year)
    ObservableSettings().evaluation_date = today
    return today


def _today() -> Date:
    today = ObservableSettings().evaluation_date_or_today()
    ObservableSettings().evaluation_date = today
    return today


def _process(
    spot: float | Quote,
    q: float | Quote,
    r: float | Quote,
    vol: float | Quote,
    day_counter: DayCounter,
    today: Date | None = None,
) -> BlackScholesMertonProcess:
    return BlackScholesMertonProcess(
        x0=spot if isinstance(spot, Quote) else SimpleQuote(spot),
        dividend_ts=flat_rate(q, day_counter, today),
        risk_free_ts=flat_rate(r, day_counter, today),
        black_vol_ts=flat_vol(vol, day_counter, today),
    )


class _Market:
    """The quotes of a case."""

    def __init__(self, day_counter: DayCounter) -> None:
        self.spot, self.q, self.r, self.vol = (SimpleQuote(0.0) for _ in range(4))
        self.process = _process(self.spot, self.q, self.r, self.vol, day_counter)

    def scenarios(self, q_rates: tuple[float, ...], vols: tuple[float, ...]) -> Iterator[None]:
        for q, r, v in itertools.product(q_rates, _RATES, vols):
            self.spot.set_value(100.0)
            self.q.set_value(q)
            self.r.set_value(r)
            self.vol.set_value(v)
            yield

    def __str__(self) -> str:
        return f"spot {self.spot.value()}, q {self.q.value()}, r {self.r.value()}, vol {self.vol.value()}"


def _option(
    option_type: OptionType, strike: float, exercise: Exercise, engine: PricingEngine | None = None
) -> VanillaOption:
    option = VanillaOption(PlainVanillaPayoff(option_type, strike), exercise)
    if engine is not None:
        option.set_pricing_engine(engine)
    return option


def _half_yearly(today: Date, last: Date, amount: float) -> tuple[list[Date], list[float]]:
    dates: list[Date] = []
    d = today + Period(3, _M)
    while d < last:
        dates.append(d)
        d += Period(6, _M)
    return dates, [amount] * len(dates)


def _fd_engine(
    process: BlackScholesMertonProcess,
    grid: tuple[int, int],
    dates: list[Date],
    amounts: list[float],
    model: CashDividendModel,
) -> PricingEngine:
    return (
        MakeFdBlackScholesVanillaEngine(process)
        .with_t_grid(grid[0])
        .with_x_grid(grid[1])
        .with_cash_dividends(dates, amounts)
        .with_cash_dividend_model(model)
        .engine()
    )


def _european_cases(today: Date) -> Iterator[tuple[OptionType, float, Date]]:
    for option_type, strike, length in itertools.product((_CALL, _PUT), _STRIKES, (1, 2)):
        yield option_type, strike, today + Period(length, _Y)


def test_european_values() -> None:
    today = _today()
    market = _Market(Actual360())
    failures: list[str] = []
    for option_type, strike, last in _european_cases(today):
        exercise = EuropeanExercise(last)
        reference = _option(option_type, strike, exercise, AnalyticEuropeanEngine(market.process))
        null_dividends = dividend_vector(*_half_yearly(today, last, 0.0))
        dividend_after_the_end = dividend_vector([last + Period(6, _M)], [1.0])
        options = [
            _option(option_type, strike, exercise, AnalyticDividendEuropeanEngine(market.process, dividends))
            for dividends in (null_dividends, dividend_after_the_end)
        ]
        for _ in market.scenarios((0.00, 0.10, 0.30), (0.05, 0.20, 0.70)):
            expected = reference.npv()
            for name, option in zip(("null dividends", "dividend after the end"), options, strict=True):
                calculated = option.npv()
                if not abs(calculated - expected) <= 1.0e-5:
                    failures.append(
                        f"{name}, {option_type.name} {strike} to {last}, {market}: {calculated}, not {expected}"
                    )
    assert failures == []


def test_european_known_value() -> None:
    # Hull, Options, Futures, and Other Derivatives, 5th ed., pg. 253, exercise 12.8
    today = _today()
    process = _process(40.0, 0.0, 0.09, 0.30, Actual360())
    dividends = dividend_vector([today + 2 * 30, today + 5 * 30], [0.50, 0.50])
    engine = AnalyticDividendEuropeanEngine(process, dividends)
    calculated = _option(_CALL, 40.0, EuropeanExercise(today + 180), engine).npv()
    assert abs(calculated - 3.67) <= 1.0e-2


def test_european_start_limit() -> None:
    today = _today()
    market = _Market(Actual360())
    dividend = 10.0
    engine = AnalyticDividendEuropeanEngine(market.process, dividend_vector([today], [dividend]))
    failures: list[str] = []
    for option_type, strike, last in _european_cases(today):
        exercise = EuropeanExercise(last)
        reference = _option(option_type, strike, exercise, AnalyticEuropeanEngine(market.process))
        option = _option(option_type, strike, exercise, engine)
        for _ in market.scenarios((0.00, 0.10, 0.30), (0.05, 0.20, 0.70)):
            calculated = option.npv()
            market.spot.set_value(market.spot.value() - dividend)
            expected = reference.npv()
            if not abs(calculated - expected) <= 1.0e-5:
                failures.append(
                    f"{option_type.name} {strike} to {last}, {market} after the dividend: "
                    f"{calculated}, expected {expected}"
                )
    assert failures == []


def test_european_greeks() -> None:
    today = _today()
    day_counter = Actual360()
    market = _Market(day_counter)
    settings = ObservableSettings()
    failures: list[str] = []

    def bumped(option: VanillaOption, quote: SimpleQuote) -> float:
        value = quote.value()
        h = value * 1.0e-4
        quote.set_value(value + h)
        up = option.npv()
        quote.set_value(value - h)
        down = option.npv()
        quote.set_value(value)
        return (up - down) / (2 * h)

    for option_type, strike, last in _european_cases(today):
        dividends = dividend_vector(*_half_yearly(today, last, 5.0))
        engine = AnalyticDividendEuropeanEngine(market.process, dividends)
        option = _option(option_type, strike, EuropeanExercise(last), engine)
        for _ in market.scenarios((0.00, 0.10, 0.30), (0.05, 0.20, 0.40)):
            value = option.npv()
            u = market.spot.value()
            calculated = {
                "delta": option.delta(),
                "gamma": option.gamma(),
                "theta": option.theta(),
                "rho": option.rho(),
                "vega": option.vega(),
            }
            if not value > u * 1.0e-5:
                continue
            du = u * 1.0e-4
            market.spot.set_value(u + du)
            value_p, delta_p = option.npv(), option.delta()
            market.spot.set_value(u - du)
            value_m, delta_m = option.npv(), option.delta()
            market.spot.set_value(u)
            expected = {
                "delta": (value_p - value_m) / (2 * du),
                "gamma": (delta_p - delta_m) / (2 * du),
                "rho": bumped(option, market.r),
                "vega": bumped(option, market.vol),
            }
            dt = day_counter.year_fraction(today - 1, today + 1)
            settings.evaluation_date = today - 1
            value_m = option.npv()
            settings.evaluation_date = today + 1
            value_p = option.npv()
            settings.evaluation_date = today
            expected["theta"] = (value_p - value_m) / dt
            failures += [
                f"{greek} of {option_type.name} {strike} to {last}, {market}: {calculated[greek]}, "
                f"expected {expected[greek]}"
                for greek in calculated
                if not relative_error(expected[greek], calculated[greek], u) <= 1.0e-5
            ]
    assert failures == []


def test_fd_european_values() -> None:
    today = _today()
    market = _Market(Actual360())
    failures: list[str] = []
    for option_type, strike, last in _european_cases(today):
        dates, amounts = _half_yearly(today, last, 5.0)
        exercise = EuropeanExercise(last)
        analytic_engine = AnalyticDividendEuropeanEngine(market.process, dividend_vector(dates, amounts))
        reference = _option(option_type, strike, exercise, analytic_engine)
        engine = _fd_engine(market.process, (40, 400), dates, amounts, _ESCROWED)
        option = _option(option_type, strike, exercise, engine)
        for _ in market.scenarios((0.00, 0.10, 0.30), (0.05, 0.20, 0.40)):
            calculated = option.npv()
            if calculated > market.spot.value() * 1.0e-5:
                expected = reference.npv()
                if not abs(calculated - expected) <= 1.0e-2:
                    failures.append(
                        f"{option_type.name} {strike} to {last}, {market}: {calculated}, expected {expected}"
                    )
    assert failures == []


def _check_fd_greeks(today: Date, exercise: Exercise, model: CashDividendModel) -> list[str]:
    tolerance = {"delta": 5.0e-3, "gamma": 7.0e-3}
    market = _Market(Actual365Fixed())
    dates, amounts = _half_yearly(today, exercise.last_date(), 5.0)
    failures: list[str] = []
    for option_type, strike in itertools.product((_CALL, _PUT), _STRIKES):
        engine = (
            MakeFdBlackScholesVanillaEngine(market.process)
            .with_cash_dividends(dates, amounts)
            .with_cash_dividend_model(model)
            .engine()
        )
        option = _option(option_type, strike, exercise, engine)
        for _ in market.scenarios((0.00, 0.10, 0.20), (0.05, 0.20, 0.50)):
            value = option.npv()
            u = market.spot.value()
            calculated = {"delta": option.delta(), "gamma": option.gamma()}
            if not value > u * 1.0e-5:
                continue
            du = u * 1.0e-4
            market.spot.set_value(u + du)
            value_p, delta_p = option.npv(), option.delta()
            market.spot.set_value(u - du)
            value_m, delta_m = option.npv(), option.delta()
            market.spot.set_value(u)
            expected = {
                "delta": (value_p - value_m) / (2 * du),
                "gamma": (delta_p - delta_m) / (2 * du),
            }
            failures += [
                f"{greek} of {option_type.name} {strike} to {exercise.last_date()}, {model.name}, {market}: "
                f"{calculated[greek]}, expected {expected[greek]}"
                for greek, limit in tolerance.items()
                if not relative_error(expected[greek], calculated[greek], u) <= limit
            ]
    return failures


def test_fd_european_greeks() -> None:
    today = _today()
    failures: list[str] = []
    for length in (1, 2):
        exercise = EuropeanExercise(today + Period(length, _Y))
        for model in (_SPOT, _ESCROWED):
            failures += _check_fd_greeks(today, exercise, model)
    assert failures == []


def test_fd_american_greeks() -> None:
    today = _today()
    failures: list[str] = []
    for length in (1, 2):
        exercise = AmericanExercise(today, today + Period(length, _Y))
        failures += _check_fd_greeks(today, exercise, _SPOT)
    assert failures == []


def _check_fd_degenerate(today: Date, exercise: Exercise, model: CashDividendModel) -> None:
    process = _process(54.625, 0.0, 0.052706, 0.282922, Actual360())
    option = _option(_CALL, 55.0, exercise)
    option.set_pricing_engine(
        MakeFdBlackScholesVanillaEngine(process)
        .with_t_grid(100)
        .with_x_grid(300)
        .with_cash_dividend_model(model)
        .engine()
    )
    expected = option.npv()
    failures: list[str] = []
    for count in range(7):
        dates = [today + i for i in range(1, count + 1)]
        option.set_pricing_engine(_fd_engine(process, (100, 300), dates, [0.0] * count, model))
        value = option.npv()
        if not abs(expected - value) <= 1.0e-6:
            failures.append(f"{count} null dividends, {model.name}: {value}, without dividends {expected}")
    assert failures == []


def test_fd_european_degenerate() -> None:
    today = _set_today(27, Month.February, 2005)
    exercise = EuropeanExercise(Date.from_ymd(13, Month.April, 2005))
    for model in (_SPOT, _ESCROWED):
        _check_fd_degenerate(today, exercise, model)


def test_fd_american_degenerate() -> None:
    today = _set_today(27, Month.February, 2005)
    exercise = AmericanExercise(today, Date.from_ymd(13, Month.April, 2005))
    for model in (_SPOT, _ESCROWED):
        _check_fd_degenerate(today, exercise, model)


def _check_fd_dividend_at_t_zero(today: Date, exercise: Exercise, model: CashDividendModel) -> None:
    process = _process(54.625, 0.0, 0.0, 0.282922, Actual360())
    # today's dividend must be taken into account
    dates, amounts = [today], [1.0]
    option = _option(_CALL, 55.0, exercise, _fd_engine(process, (50, 400), dates, amounts, model))
    calculated = option.npv()
    if model == _SPOT:
        with pytest.raises(LibraryException):
            option.theta()
    else:
        option.theta()
    expected = _option(
        _CALL,
        55.0,
        EuropeanExercise(exercise.last_date()),
        AnalyticDividendEuropeanEngine(process, dividend_vector(dates, amounts)),
    ).npv()
    assert abs(calculated - expected) <= 1e-4, model.name


def test_fd_european_with_dividend_today() -> None:
    today = _set_today(27, Month.February, 2005)
    exercise = EuropeanExercise(Date.from_ymd(13, Month.April, 2005))
    for model in (_SPOT, _ESCROWED):
        _check_fd_dividend_at_t_zero(today, exercise, model)


def test_fd_american_with_dividend_today() -> None:
    today = _set_today(27, Month.February, 2005)
    exercise = AmericanExercise(today, Date.from_ymd(13, Month.April, 2005))
    _check_fd_dividend_at_t_zero(today, exercise, _SPOT)


def test_escrowed_dividend_model() -> None:
    today = _set_today(12, Month.October, 2019)
    process = _process(100.0, 0.063, 0.094, 0.3, Actual365Fixed(), today)
    exercise = EuropeanExercise(today + Period(1, _Y))
    dates = [today + Period(3, _M), today + Period(9, _M)]
    amounts = [8.3, 6.8]
    analytic = _option(
        _PUT, 100.0, exercise, AnalyticDividendEuropeanEngine(process, dividend_vector(dates, amounts))
    )
    pde = _option(
        _PUT,
        100.0,
        exercise,
        MakeFdBlackScholesVanillaEngine(process)
        .with_t_grid(50)
        .with_x_grid(200)
        .with_damping_steps(1)
        .with_cash_dividends(dates, amounts)
        .with_cash_dividend_model(_ESCROWED)
        .engine(),
    )
    assert abs(pde.npv() - analytic.npv()) <= 0.0025
    assert abs(pde.delta() - analytic.delta()) <= 0.0025


def test_cash_dividend_european_engine() -> None:
    day_counter = Actual365Fixed()
    today = _set_today(1, Month.January, 2024)
    process = BlackScholesMertonProcess(
        x0=SimpleQuote(100.0),
        dividend_ts=ZeroCurve(
            [
                today,
                Date.from_ymd(1, Month.May, 2024),
                Date.from_ymd(1, Month.November, 2025),
                Date.from_ymd(1, Month.January, 2027),
            ],
            [0.05, 0.03, 0.1, 0.05],
            day_counter,
        ),
        risk_free_ts=ZeroCurve(
            [
                today,
                Date.from_ymd(1, Month.May, 2024),
                Date.from_ymd(1, Month.November, 2024),
                Date.from_ymd(1, Month.January, 2027),
            ],
            [0.3, 0.15, 0.1, 0.15],
            day_counter,
        ),
        black_vol_ts=BlackVarianceCurve(
            reference_date=today,
            dates=[
                Date.from_ymd(2, Month.January, 2024),
                Date.from_ymd(1, Month.July, 2024),
                Date.from_ymd(1, Month.August, 2024),
                Date.from_ymd(1, Month.January, 2027),
            ],
            black_vol_curve=[0.3, 0.4, 0.42, 0.5],
            day_counter=day_counter,
        ),
    )
    dates = [
        Date.from_ymd(1, Month.April, 2024),
        Date.from_ymd(1, Month.November, 2024),
        Date.from_ymd(1, Month.October, 2024),
        Date.from_ymd(1, Month.April, 2026),
        Date.from_ymd(27, Month.March, 2028),
        Date.from_ymd(1, Month.October, 2023),
    ]
    amounts = [4.0, 10.0, 2.0, 5.0, 25.0, 15.0]
    failures: list[str] = []
    for model in (_SPOT, _ESCROWED):
        fd_engine = _fd_engine(process, (100, 800), dates, amounts, model)
        cash_dividend_engine = CashDividendEuropeanEngine(process, dividend_vector(dates, amounts), model)
        for option_type, maturity, strike in itertools.product(
            (_CALL, _PUT),
            (Date.from_ymd(1, Month.April, 2026), Date.from_ymd(1, Month.January, 2027)),
            (50.0, 100.0, 125.0, 175.0),
        ):
            option = _option(option_type, strike, EuropeanExercise(maturity), fd_engine)
            fd = option.npv()
            option.set_pricing_engine(cash_dividend_engine)
            calculated = option.npv()
            if not abs(fd - calculated) <= 0.005:
                failures.append(
                    f"{model.name}, {option_type.name} {strike} to {maturity}: {calculated}, finite differences {fd}"
                )
    assert failures == []


def test_cash_dividend_european_engine_with_many_dividends() -> None:
    day_counter = Actual365Fixed()
    today = _set_today(9, Month.November, 2025)
    maturity = today + Period(2, _Y)
    process = BlackScholesMertonProcess(
        x0=SimpleQuote(100.0),
        dividend_ts=flat_rate(0.05, day_counter, today),
        risk_free_ts=ZeroCurve(
            [
                today,
                Date.from_ymd(1, Month.May, 2026),
                Date.from_ymd(1, Month.November, 2027),
                Date.from_ymd(1, Month.January, 2032),
            ],
            [0.05, 0.075, 0.04, 0.06],
            day_counter,
        ),
        black_vol_ts=BlackVarianceCurve(
            reference_date=today,
            dates=[
                Date.from_ymd(2, Month.January, 2026),
                Date.from_ymd(1, Month.July, 2026),
                Date.from_ymd(1, Month.August, 2027),
                Date.from_ymd(1, Month.January, 2032),
            ],
            black_vol_curve=[0.3, 0.4, 0.42, 0.5],
            day_counter=day_counter,
        ),
    )
    rng = MersenneTwisterUniformRng(1234)
    dates = [today + Period(-1, _M)]
    amounts = [1.0]
    while dates[-1] < maturity + Period(1, _M):
        dates.append(dates[-1] + Period(1 + rng.next_int32() % 5, _D))
        amounts.append(0.1 * rng.next_real())

    option = _option(_CALL, 110.0, EuropeanExercise(maturity))
    option.set_pricing_engine(_fd_engine(process, (10, 500), dates, amounts, _SPOT))
    expected = option.npv()
    option.set_pricing_engine(CashDividendEuropeanEngine(process, dividend_vector(dates, amounts), _SPOT))
    assert abs(expected - option.npv()) <= 0.04


def test_cash_dividend_european_engine_with_single_dividends() -> None:
    today = _set_today(11, Month.November, 2025)
    maturity = today + Period(18, _M)
    process = _process(100.0, 0.05, 0.025, 0.3, Actual365Fixed(), today)
    exercise = EuropeanExercise(maturity)
    failures: list[str] = []
    for date in (today - 1, today, today + 1, today + Period(6, _M), maturity, maturity + 1):
        for model in (_SPOT, _ESCROWED):
            fd_engine = _fd_engine(process, (200, 400), [date], [5.0], model)
            cash_dividend_engine = CashDividendEuropeanEngine(process, dividend_vector([date], [5.0]), model)
            for option_type in (_CALL, _PUT):
                option = _option(option_type, 95.0, exercise, fd_engine)
                expected = option.npv()
                option.set_pricing_engine(cash_dividend_engine)
                calculated = option.npv()
                if not abs(expected - calculated) <= 0.001:
                    failures.append(
                        f"dividend on {date}, {model.name}, {option_type.name}: {calculated}, "
                        f"finite differences {expected}"
                    )
    assert failures == []


def test_zero_strike_call_with_cash_dividends() -> None:
    today = _set_today(26, Month.October, 2025)
    maturity = today + Period(1, _Y)
    process = _process(100.0, 0.063, 0.094, 0.3, Actual365Fixed(), today)
    q, r = process.dividend_yield(), process.risk_free_rate()
    european = _option(_CALL, 0.0, EuropeanExercise(maturity))
    american = _option(_CALL, 0.0, AmericanExercise(maturity))
    dividend = 5.0
    failures: list[str] = []
    for date in (today, Date.from_ymd(1, Month.January, 2026), maturity):
        fd_engine = _fd_engine(process, (100, 400), [date], [dividend], _ESCROWED)
        expected = process.x0() * q.discount(maturity) - dividend * r.discount(date) / q.discount(
            date
        ) * q.discount(maturity)
        european.set_pricing_engine(fd_engine)
        fd = european.npv()
        european.set_pricing_engine(CashDividendEuropeanEngine(process, dividend_vector([date], [dividend])))
        semi_analytic = european.npv()
        american.set_pricing_engine(fd_engine)
        for name, value, target in (
            ("European, finite differences", fd, expected),
            ("European, semi-analytic", semi_analytic, expected),
            ("American, finite differences", american.npv(), process.x0()),
        ):
            if not abs(value - target) <= 1e-3:
                failures.append(f"{name}, dividend on {date}: {value}, expected {target}")
    assert failures == []


def test_american_options_with_escrowed_dividends() -> None:
    day_counter = Actual365Fixed()
    today = _set_today(26, Month.October, 2025)
    maturity = today + Period(18, _M)
    maturity_time = day_counter.year_fraction(today, maturity)
    v = 0.3
    vol = SimpleQuote(v)
    spot, dividend = 100.0, 5.0
    process = BlackScholesMertonProcess(
        x0=SimpleQuote(spot),
        dividend_ts=flat_rate(0.05, day_counter, today),
        risk_free_ts=flat_rate(0.15, day_counter, today),
        black_vol_ts=flat_vol(vol, day_counter),
    )
    failures: list[str] = []
    for option_type in (_CALL, _PUT):
        for date in (
            today,
            Date.from_ymd(1, Month.January, 2026),
            Date.from_ymd(1, Month.January, 2027),
            maturity,
        ):
            option = _option(option_type, 95.0, AmericanExercise(maturity))
            vol.set_value(v)
            option.set_pricing_engine(_fd_engine(process, (100, 400), [date], [dividend], _ESCROWED))
            escrowed = option.npv()
            vol.set_value(
                math.sqrt(
                    (
                        v * v * day_counter.year_fraction(today, date) * ((spot - dividend) / spot) ** 2
                        + v * v * day_counter.year_fraction(date, maturity)
                    )
                    / maturity_time
                )
            )
            option.set_pricing_engine(_fd_engine(process, (100, 400), [date], [dividend], _SPOT))
            cash = option.npv()
            if not abs(cash - escrowed) <= 0.1:
                failures.append(f"{option_type.name}, dividend on {date}: escrowed {escrowed}, cash {cash}")
    assert failures == []
