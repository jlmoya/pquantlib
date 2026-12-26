"""Cross-check the European and American FD dividend helpers.

The C++ measurements use QuantLib v1.44.1 Crank-Nicolson rollback
(finitedifferencemodel.hpp:79-87) with 100 grid points, 100 steps per
interval and a final single step. The legacy price and payoff grids
share the first dividend rescaling. As in FDDividendOptionTest, the
vega and rho bumps are 0.01% of volatility and rate respectively.

The Java emitter (cluster/ws2_java.json) supplies the separate NPV,
delta and gamma comparisons. Both American solvers target the legacy
FD price here. FDDividendOptionTest uses 110% of that price.
"""

from __future__ import annotations

import pytest

from pquantlib.cashflows.dividend import dividend_vector
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.exercise import AmericanExercise
from pquantlib.instruments.vanilla_option import VanillaOption
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.processes.black_scholes_merton_process import BlackScholesMertonProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.black_constant_vol import (
    BlackConstantVol,
)
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing import reference_reader, tolerance
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit
from pquantlib_helpers.helpers.fd_american_dividend_option_helper import (
    FDAmericanDividendOptionHelper,
)
from pquantlib_helpers.helpers.fd_european_dividend_option_helper import (
    FDEuropeanDividendOptionHelper,
)

# ---------------------------------------------------------------------------
# Reference data
# ---------------------------------------------------------------------------

_JAVA = reference_reader.load("cluster/ws2_java")
_SCEN = _JAVA["scenario"]

# ---------------------------------------------------------------------------
# Canonical scenario — mirrors FDDividendOptionTest.__init__
# ---------------------------------------------------------------------------

_CALENDAR = TARGET()
_TODAY = Date.from_ymd(15, Month.May, 1998)
_SETTLEMENT = Date.from_ymd(17, Month.May, 1998)
_MATURITY = Date.from_ymd(17, Month.May, 1999)
_DC = Actual365Fixed()

_OPTION_TYPE = OptionType.Put
_STRIKE = 40.0
_UNDERLYING = 36.0
_RISK_FREE_RATE = 0.06
_VOLATILITY = 0.2
_DIVIDEND_YIELD = 0.00
_DIVIDEND_AMOUNT = 2.06


def _build_dividend_schedule() -> tuple[list[Date], list[float]]:
    """Reproduce Java: 3 dividends at today+i*3M+15D for i in 1..3."""
    dates: list[Date] = []
    amounts: list[float] = []
    for i in range(1, 4):
        div_date = _TODAY + Period(i * 3, TimeUnit.Months) + Period(15, TimeUnit.Days)
        dates.append(div_date)
        amounts.append(_DIVIDEND_AMOUNT)
    return dates, amounts


def _make_european() -> FDEuropeanDividendOptionHelper:
    ObservableSettings().evaluation_date = _TODAY
    div_dates, div_amounts = _build_dividend_schedule()
    return FDEuropeanDividendOptionHelper(
        _OPTION_TYPE,
        _UNDERLYING,
        _STRIKE,
        _RISK_FREE_RATE,
        _DIVIDEND_YIELD,
        _VOLATILITY,
        _SETTLEMENT,
        _MATURITY,
        div_dates,
        div_amounts,
        _CALENDAR,
        _DC,
    )


def _make_american() -> FDAmericanDividendOptionHelper:
    ObservableSettings().evaluation_date = _TODAY
    div_dates, div_amounts = _build_dividend_schedule()
    return FDAmericanDividendOptionHelper(
        _OPTION_TYPE,
        _UNDERLYING,
        _STRIKE,
        _RISK_FREE_RATE,
        _DIVIDEND_YIELD,
        _VOLATILITY,
        _SETTLEMENT,
        _MATURITY,
        div_dates,
        div_amounts,
        _CALENDAR,
        _DC,
    )


# ---------------------------------------------------------------------------
# Price and Greeks against C++ and the Java emitter
# ---------------------------------------------------------------------------


class TestFDEuropeanDividendOption:
    def test_price_and_greeks_against_cpp(self) -> None:
        option = _make_european()
        tolerance.tight(option.npv(), 8.084115674976765)
        tolerance.tight(option.delta(), -0.6649699798141108)
        tolerance.tight(option.gamma(), 0.023780048621289365)
        tolerance.exact(option.theta(), 0.0)
        # Raising spot by one ulp in C++ moves vega by 1.46e-9 and rho by 3.99e-9.
        tolerance.custom(
            option.vega(),
            7.129247696591178,
            abs_tol=1.46e-9,
            rel_tol=0.0,
            reason="C++ central difference sensitivity to a one-ulp spot increase",
        )
        tolerance.custom(
            option.rho(),
            -36.29319941704049,
            abs_tol=3.99e-9,
            rel_tol=0.0,
            reason="C++ central difference sensitivity to a one-ulp spot increase",
        )

    def test_npv(self) -> None:
        option = _make_european()
        tolerance.tight(
            option.npv(),
            float(_JAVA["fd_european"]["npv"]),
        )

    def test_delta(self) -> None:
        option = _make_european()
        tolerance.tight(
            option.delta(),
            float(_JAVA["fd_european"]["delta"]),
        )

    def test_gamma(self) -> None:
        option = _make_european()
        tolerance.tight(
            option.gamma(),
            float(_JAVA["fd_european"]["gamma"]),
        )


class TestFDAmericanDividendOption:
    def test_vanilla_implied_volatility_at_fd_npv(self) -> None:
        target = _make_american().npv()
        process = BlackScholesMertonProcess(
            x0=SimpleQuote(_UNDERLYING),
            dividend_ts=FlatForward.from_rate(_SETTLEMENT, _DIVIDEND_YIELD, _DC),
            risk_free_ts=FlatForward.from_rate(_SETTLEMENT, _RISK_FREE_RATE, _DC),
            black_vol_ts=BlackConstantVol(
                reference_date=_SETTLEMENT, calendar=_CALENDAR, day_counter=_DC, volatility=_VOLATILITY
            ),
        )
        option = VanillaOption(
            PlainVanillaPayoff(_OPTION_TYPE, _STRIKE), AmericanExercise(_SETTLEMENT, _MATURITY)
        )
        dividends = dividend_vector(*_build_dividend_schedule())
        iv = option.implied_volatility(target, process, dividends=dividends)
        # QuantLib v1.44.1 vanillaoption.cpp:49-91 uses FdBlackScholesVanillaEngine
        # with the dividend schedule at the legacy rollback price of 8.459969009854959.
        cpp_iv = 0.18067450971366267
        tolerance.tight(iv, cpp_iv)
        java_iv = float(_JAVA["vanilla_american_implied_volatility_at_fd_npv"])
        tolerance.tight(java_iv, cpp_iv)
        tolerance.tight(iv, java_iv)

    def test_price_and_greeks_against_cpp(self) -> None:
        option = _make_american()
        tolerance.tight(option.npv(), 8.459969009854959)
        tolerance.tight(option.delta(), -0.6835669939472446)
        tolerance.tight(option.gamma(), 0.02217725055735776)
        tolerance.exact(option.theta(), 0.0)
        # Raising spot by one ulp in C++ moves vega by 1.42e-9 and rho by 3.40e-9.
        tolerance.custom(
            option.vega(),
            6.169119243049081,
            abs_tol=1.42e-9,
            rel_tol=0.0,
            reason="C++ central difference sensitivity to a one-ulp spot increase",
        )
        tolerance.custom(
            option.rho(),
            -30.70478880025836,
            abs_tol=3.40e-9,
            rel_tol=0.0,
            reason="C++ central difference sensitivity to a one-ulp spot increase",
        )

    def test_npv(self) -> None:
        option = _make_american()
        tolerance.tight(
            option.npv(),
            float(_JAVA["fd_american"]["npv"]),
        )

    def test_delta(self) -> None:
        option = _make_american()
        tolerance.tight(
            option.delta(),
            float(_JAVA["fd_american"]["delta"]),
        )

    def test_gamma(self) -> None:
        option = _make_american()
        tolerance.tight(
            option.gamma(),
            float(_JAVA["fd_american"]["gamma"]),
        )


# ---------------------------------------------------------------------------
# THETA gate — economic sanity (helper override, not raw engine value)
# ---------------------------------------------------------------------------


class TestFDEuropeanTheta:
    """The helper reprices one day either side of the evaluation date.

    The curves stay anchored at settlement, so the C++ date difference is
    zero. The emitter also calls the helper's theta() and records zero.
    """

    def test_theta_finite(self) -> None:
        option = _make_european()
        theta = option.theta()
        assert theta == theta, f"theta is NaN; got {theta}"  # noqa: PLR0124

    def test_theta_order_of_magnitude(self) -> None:
        """For a ~1Y put, |theta/day| should be well within (-inf, +inf) and finite."""
        option = _make_european()
        theta = option.theta()
        # theta is expressed as annual rate; |theta| < 1000 is a sane bound.
        assert abs(theta) < 1000.0, f"theta out of expected range: {theta}"


class TestFDAmericanTheta:
    """Theta sanity for the American FD helper's date-perturbation override."""

    def test_theta_finite(self) -> None:
        option = _make_american()
        theta = option.theta()
        assert theta == theta, f"theta is NaN; got {theta}"  # noqa: PLR0124

    def test_theta_order_of_magnitude(self) -> None:
        option = _make_american()
        theta = option.theta()
        assert abs(theta) < 1000.0, f"theta out of expected range: {theta}"


# ---------------------------------------------------------------------------
# SECONDARY gate — vega / rho economic sanity
# ---------------------------------------------------------------------------


class TestFDEuropeanGreeksSanity:
    """Additional sign and magnitude checks for vega and rho."""

    def test_vega_positive(self) -> None:
        """Higher vol → higher put price → vega > 0."""
        option = _make_european()
        vega = option.vega()
        assert vega > 0.0, f"vega expected positive; got {vega}"

    def test_vega_order_of_magnitude(self) -> None:
        """For a ~1Y ATM-ish put, vega should be in (0, 100)."""
        option = _make_european()
        vega = option.vega()
        assert 0.0 < vega < 100.0, f"vega out of expected range: {vega}"

    def test_rho_negative(self) -> None:
        """Higher r → lower put price → rho < 0 for a put."""
        option = _make_european()
        rho = option.rho()
        assert rho < 0.0, f"rho expected negative for a put; got {rho}"

    def test_rho_order_of_magnitude(self) -> None:
        """For this one-year in-the-money put, the magnitude of rho is between 0 and 100."""
        option = _make_european()
        rho = option.rho()
        assert -100.0 < rho < 0.0, f"rho out of expected range: {rho}"

    def test_implied_vol_round_trips(self) -> None:
        """impliedVolatility(NPV) should reproduce the original vol ≈ 20%."""
        option = _make_european()
        target = option.npv()
        # A fresh option instance is used for the implied-vol solve so that
        # the solve's internal bump does not pollute the reference helper.
        option2 = _make_european()
        iv = option2.implied_volatility(target)
        tolerance.custom(
            iv,
            _VOLATILITY,
            abs_tol=1.3e-6,
            rel_tol=0.0,
            reason="the solver stops at 1e-4 and is off by 1.279e-6. C++'s, with its own engine, is off by 4.69e-6",
        )


class TestFDAmericanGreeksSanity:
    """Sanity checks for bump-and-revalue greeks (American)."""

    def test_vega_positive(self) -> None:
        option = _make_american()
        vega = option.vega()
        assert vega > 0.0, f"vega expected positive; got {vega}"

    def test_vega_order_of_magnitude(self) -> None:
        option = _make_american()
        vega = option.vega()
        assert 0.0 < vega < 100.0, f"vega out of expected range: {vega}"

    def test_rho_negative(self) -> None:
        """Higher r → lower American put price → rho < 0."""
        option = _make_american()
        rho = option.rho()
        assert rho < 0.0, f"rho expected negative for an American put; got {rho}"

    def test_rho_order_of_magnitude(self) -> None:
        option = _make_american()
        rho = option.rho()
        assert -100.0 < rho < 0.0, f"rho out of expected range: {rho}"

    def test_implied_vol_round_trips(self) -> None:
        """impliedVolatility(NPV) should reproduce the original vol ≈ 20%."""
        option = _make_american()
        target = option.npv()
        option2 = _make_american()
        # At the default 1e-4 accuracy Java stops about 5.17e-6 below the input.
        # Compare that solve with Java and ask for full accuracy for the round trip.
        tolerance.tight(option2.implied_volatility(target), float(_JAVA["fd_american_implied_volatility"]))
        tolerance.tight(option2.implied_volatility(target, accuracy=1e-14), _VOLATILITY)


# ---------------------------------------------------------------------------
# DEFAULT-ARGS check — NullCalendar / Actual360 defaults wired correctly
# ---------------------------------------------------------------------------


class TestFDDefaultArgs:
    """Construct helpers with default cal/dc (NullCalendar / Actual360).

    The helpers must accept the 10-argument form (without cal/dc) and price
    without error.  We don't assert a specific NPV because the day counter
    changes the year fraction and hence the time_steps count.
    """

    def test_european_default_args_prices(self) -> None:
        ObservableSettings().evaluation_date = _TODAY
        div_dates, div_amounts = _build_dividend_schedule()
        option = FDEuropeanDividendOptionHelper(
            _OPTION_TYPE,
            _UNDERLYING,
            _STRIKE,
            _RISK_FREE_RATE,
            _DIVIDEND_YIELD,
            _VOLATILITY,
            _SETTLEMENT,
            _MATURITY,
            div_dates,
            div_amounts,
        )
        npv = option.npv()
        assert npv > 0.0, f"expected positive NPV; got {npv}"

    def test_american_default_args_prices(self) -> None:
        ObservableSettings().evaluation_date = _TODAY
        div_dates, div_amounts = _build_dividend_schedule()
        option = FDAmericanDividendOptionHelper(
            _OPTION_TYPE,
            _UNDERLYING,
            _STRIKE,
            _RISK_FREE_RATE,
            _DIVIDEND_YIELD,
            _VOLATILITY,
            _SETTLEMENT,
            _MATURITY,
            div_dates,
            div_amounts,
        )
        npv = option.npv()
        assert npv > 0.0, f"expected positive NPV; got {npv}"


# ---------------------------------------------------------------------------
# GUARD tests — zero-vol / zero-rate degenerate cases
# ---------------------------------------------------------------------------


class TestFDZeroGreekGuards:
    """Verify vega/rho raise LibraryException at zero vol/rate (review fix)."""

    def test_vega_raises_at_zero_vol(self) -> None:
        """vega() must raise LibraryException when vol=0 (relative bump = 0)."""
        ObservableSettings().evaluation_date = _TODAY
        div_dates, div_amounts = _build_dividend_schedule()
        option = FDEuropeanDividendOptionHelper(
            _OPTION_TYPE,
            _UNDERLYING,
            _STRIKE,
            _RISK_FREE_RATE,
            _DIVIDEND_YIELD,
            0.0,  # zero vol — degenerate relative bump
            _SETTLEMENT,
            _MATURITY,
            div_dates,
            div_amounts,
            _CALENDAR,
            _DC,
        )
        with pytest.raises(LibraryException, match="zero volatility"):
            option.vega()

    def test_rho_raises_at_zero_rate(self) -> None:
        """rho() must raise LibraryException when r=0 (relative bump = 0)."""
        ObservableSettings().evaluation_date = _TODAY
        div_dates, div_amounts = _build_dividend_schedule()
        option = FDEuropeanDividendOptionHelper(
            _OPTION_TYPE,
            _UNDERLYING,
            _STRIKE,
            0.0,  # zero rate — degenerate relative bump
            _DIVIDEND_YIELD,
            _VOLATILITY,
            _SETTLEMENT,
            _MATURITY,
            div_dates,
            div_amounts,
            _CALENDAR,
            _DC,
        )
        with pytest.raises(LibraryException, match="zero rate"):
            option.rho()
