"""Yield curves bootstrapped from market quotes.

# C++ parity: test-suite/piecewiseyieldcurve.cpp (v1.44.1).

testLargeRates and testIterativeBootstrapRetries are in
``termstructures/bootstrap/test_iterative_bootstrap_reference.py``, testGlobalBootstrapInitialGuessFn is in
``termstructures/test_global_bootstrap.py``, and testHelperDatesFromNonBusinessEvaluationDate and testBmaHelperSwap are
with the tests of the rate helpers.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from itertools import pairwise
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from pquantlib.cashflows.coupon_pricer import BlackIborCouponPricer, set_coupon_pricer
from pquantlib.cashflows.floating_rate_coupon import FloatingRateCoupon
from pquantlib.cashflows.ibor_coupon import IborLeg
from pquantlib.currencies.america import MXNCurrency
from pquantlib.currencies.currency import Currency
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.actual_365_fixed import Convention as Actual365FixedConvention
from pquantlib.daycounters.actual_actual import ActualActual
from pquantlib.daycounters.actual_actual import Convention as ActualActualConvention
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.experimental.termstructures.basis_swap_rate_helpers import IborIborBasisSwapRateHelper
from pquantlib.indexes.bma_index import BMAIndex
from pquantlib.indexes.ibor.estr import Estr
from pquantlib.indexes.ibor.euribor import Euribor, Euribor1M, Euribor3M, Euribor6M
from pquantlib.indexes.ibor.jpy_libor import JPYLibor
from pquantlib.indexes.ibor.usd_libor import USDLibor
from pquantlib.indexes.ibor_index import IborIndex
from pquantlib.instruments.bma_swap import BMASwap
from pquantlib.instruments.bonds.fixed_rate_bond import FixedRateBond
from pquantlib.instruments.forward_rate_agreement import ForwardRateAgreement
from pquantlib.instruments.make_vanilla_swap import MakeVanillaSwap
from pquantlib.instruments.swap import Swap, SwapType
from pquantlib.instruments.vanilla_swap import VanillaSwap
from pquantlib.math.array import Array
from pquantlib.math.interpolations.backward_flat import BackwardFlat
from pquantlib.math.interpolations.convex_monotone_interpolation import ConvexMonotone
from pquantlib.math.interpolations.cubic_interpolation import BoundaryCondition, Cubic, DerivativeApprox
from pquantlib.math.interpolations.forward_flat import ForwardFlat
from pquantlib.math.interpolations.linear import Linear
from pquantlib.math.interpolations.log_interpolation import (
    KrugerLog,
    LogCubic,
    LogLinear,
    LogLinearInterpolation,
    MonotonicLogCubic,
)
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.patterns.observer import unobserved
from pquantlib.position import PositionType
from pquantlib.pricingengines.bond.discounting_bond_engine import DiscountingBondEngine
from pquantlib.pricingengines.swap.discounting_swap_engine import DiscountingSwapEngine
from pquantlib.quotes.futures_conv_adjustment_quote import FuturesConvAdjustmentQuote
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.bootstrap.iterative_bootstrap import IterativeBootstrap
from pquantlib.termstructures.bootstrap.local_bootstrap import LocalBootstrap
from pquantlib.termstructures.bootstrap_helper import BootstrapHelper, PillarChoice
from pquantlib.termstructures.global_bootstrap import GlobalBootstrap
from pquantlib.termstructures.global_bootstrap_vars import SimpleQuoteVariables
from pquantlib.termstructures.multi_curve import MultiCurve
from pquantlib.termstructures.relinkable_yield_term_structure import RelinkableYieldTermStructure
from pquantlib.termstructures.volatility.optionlet.constant_optionlet_vol import ConstantOptionletVolatility
from pquantlib.termstructures.yield_.bma_swap_rate_helper import BMASwapRateHelper
from pquantlib.termstructures.yield_.bond_helper import FixedRateBondHelper
from pquantlib.termstructures.yield_.deposit_rate_helper import DepositRateHelper
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.termstructures.yield_.fra_rate_helper import FraRateHelper
from pquantlib.termstructures.yield_.futures_rate_helper import FuturesRateHelper, FuturesType
from pquantlib.termstructures.yield_.interpolated_spread_discount_curve import InterpolatedSpreadDiscountCurve
from pquantlib.termstructures.yield_.ois_rate_helper import OISRateHelper
from pquantlib.termstructures.yield_.piecewise_spread_yield_curve import (
    PiecewiseSpreadYieldCurve,
    SpreadTraits,
)
from pquantlib.termstructures.yield_.piecewise_yield_curve import PiecewiseYieldCurve
from pquantlib.termstructures.yield_.swap_rate_helper import SwapRateHelper
from pquantlib.termstructures.yield_.yield_traits import Discount, ForwardRate, SimpleZeroYield, ZeroYield
from pquantlib.termstructures.yield_.zero_spreaded_term_structure import ZeroSpreadedTermStructure
from pquantlib.termstructures.yield_term_structure import YieldTermStructure
from pquantlib.time import asx, imm
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendar import Calendar
from pquantlib.time.calendars.canada import Canada
from pquantlib.time.calendars.japan import Japan
from pquantlib.time.calendars.joint_calendar import JointCalendar, JointCalendarRule
from pquantlib.time.calendars.mexico import Mexico
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.calendars.united_states import UnitedStates
from pquantlib.time.compounding import Compounding
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import MakeSchedule, Schedule
from pquantlib.time.time_unit import TimeUnit
from tests.cpp_suite.utilities import Flag

_ANNUAL = Frequency.Annual
_CONTINUOUS = Compounding.Continuous
_FOLLOWING = BusinessDayConvention.Following
_MODIFIED_FOLLOWING = BusinessDayConvention.ModifiedFollowing
_UNADJUSTED = BusinessDayConvention.Unadjusted
_LONG = PositionType.Long

type _Helper = BootstrapHelper[Any]


def _days(n: int) -> Period:
    return Period(n, TimeUnit.Days)


def _weeks(n: int) -> Period:
    return Period(n, TimeUnit.Weeks)


def _months(n: int) -> Period:
    return Period(n, TimeUnit.Months)


def _years(n: int) -> Period:
    return Period(n, TimeUnit.Years)


def _date(day: int, month: int, year: int) -> Date:
    return Date.from_ymd(day, Month(month), year)


def _bond_basis() -> Thirty360:
    return Thirty360(Convention.BondBasis)


# Rates in percent.
_DEPOSITS = [
    (_weeks(1), 4.559), (_months(1), 4.581), (_months(2), 4.573), (_months(3), 4.557), (_months(6), 4.496),
    (_months(9), 4.490),
]  # fmt: skip
_FRAS = [(1, 4.581), (2, 4.573), (3, 4.557), (6, 4.496), (9, 4.490)]
_IMM_FUTURES = [4.581, 4.573, 4.557]
_ASX_FUTURES = [4.581, 4.573, 4.557]
_SWAPS = [
    (1, 4.54), (2, 4.63), (3, 4.75), (4, 4.86), (5, 4.99), (6, 5.11), (7, 5.23), (8, 5.33), (9, 5.41), (10, 5.47),
    (12, 5.60), (15, 5.75), (20, 5.89), (25, 5.95), (30, 5.96),
]  # fmt: skip
# Time to maturity, length in years, coupon in percent, price.
_BONDS = [
    (_months(6), 5, 4.75, 101.320), (_years(1), 3, 2.75, 100.590), (_years(2), 5, 5.00, 105.650),
    (_years(5), 11, 5.50, 113.610), (_years(10), 11, 3.75, 104.070),
]  # fmt: skip
_BMA_FRACTIONS = [
    (1, 67.56), (2, 68.00), (3, 68.25), (4, 68.50), (5, 68.81), (7, 69.50), (10, 70.44), (15, 71.69), (20, 72.69),
    (30, 73.81),
]  # fmt: skip


def _next_futures_date(contract: ModuleType, date: Date | None, index: IborIndex, main_cycle: bool = False) -> Date:
    """The next date, or the one after it if the fixing would be before the evaluation date."""
    following: Date = contract.next_date(date, main_cycle)
    if index.fixing_date(following) < ObservableSettings().evaluation_date_or_today():
        following = contract.next_date(following, main_cycle)
    return following


class CommonVars:
    def __init__(self, evaluation_date: Date | None = None) -> None:
        self.calendar: Calendar = TARGET()
        self.settlement_days = 2
        self.today = self.calendar.adjust(Date.todays_date() if evaluation_date is None else evaluation_date)
        ObservableSettings().evaluation_date = self.today
        self.settlement = self.calendar.advance(self.today, self.settlement_days, TimeUnit.Days)
        self.fixed_leg_convention = _UNADJUSTED
        self.fixed_leg_frequency = _ANNUAL
        self.fixed_leg_day_counter = _bond_basis()
        self.bond_settlement_days = 3
        self.bond_day_counter = ActualActual(ActualActualConvention.ISDA)
        self.bond_convention = _FOLLOWING
        self.bond_redemption = 100.0

        # deposits, then swaps
        self.rates = [SimpleQuote(rate / 100) for _, rate in _DEPOSITS + _SWAPS]
        self.fra_rates = [SimpleQuote(rate / 100) for _, rate in _FRAS]
        self.imm_futures_prices = [SimpleQuote(100.0 - rate) for rate in _IMM_FUTURES]

        euribor6m = Euribor6M()
        self.instruments: list[_Helper] = [
            DepositRateHelper(quote, ibor_index=Euribor(tenor))
            for quote, (tenor, _) in zip(self.rates, _DEPOSITS, strict=False)
        ]
        self.instruments += self.swap_helpers(self.rates[len(_DEPOSITS) :], euribor6m)

        euribor3m = Euribor3M()
        self.imm_futures_helpers: list[_Helper] = []
        date: Date | None = None
        for quote in self.imm_futures_prices:
            date = _next_futures_date(imm, date, euribor3m)
            self.imm_futures_helpers.append(
                FuturesRateHelper(quote, date, ibor_index=euribor3m, futures_type=FuturesType.IMM)
            )
        self.asx_futures_helpers: list[_Helper] = []
        date = None
        for rate in _ASX_FUTURES:
            date = _next_futures_date(asx, date, euribor3m)
            if euribor3m.fixing_calendar().is_business_day(date):
                self.asx_futures_helpers.append(
                    FuturesRateHelper(
                        SimpleQuote(100.0 - rate), date, ibor_index=euribor3m, futures_type=FuturesType.ASX
                    )
                )

        self.bond_helpers: list[_Helper] = []
        self.schedules: list[Schedule] = []
        for time_to_maturity, length, coupon, price in _BONDS:
            maturity, issue = self.bond_dates(time_to_maturity, length)
            schedule = Schedule.from_rule(
                issue, maturity, Period.from_frequency(Frequency.Semiannual), self.calendar, self.bond_convention,
                self.bond_convention, DateGeneration.Backward, False,
            )  # fmt: skip
            self.schedules.append(schedule)
            self.bond_helpers.append(
                FixedRateBondHelper(
                    SimpleQuote(price), self.bond_settlement_days, self.bond_redemption, schedule, [coupon / 100.0],
                    self.bond_day_counter, self.bond_convention, self.bond_redemption, issue,
                )
            )  # fmt: skip

    def bond_dates(self, time_to_maturity: Period, length: int) -> tuple[Date, Date]:
        maturity = self.calendar.advance_period(self.today, time_to_maturity)
        return maturity, self.calendar.advance(maturity, -length, TimeUnit.Years)

    def swap_helpers(self, quotes: Sequence[SimpleQuote], index: IborIndex) -> list[_Helper]:
        return [
            SwapRateHelper(
                quote, _years(n), self.calendar, self.fixed_leg_frequency, self.fixed_leg_convention,
                self.fixed_leg_day_counter, index,
            )
            for quote, (n, _) in zip(quotes, _SWAPS, strict=True)
        ]  # fmt: skip

    def fra_helpers(self, use_indexed_fra: bool) -> list[_Helper]:
        euribor3m = Euribor3M()
        return [
            FraRateHelper(
                quote,
                months_to_start=n,
                months_to_end=n + 3,
                fixing_days=euribor3m.fixing_days(),
                calendar=euribor3m.fixing_calendar(),
                convention=euribor3m.business_day_convention(),
                end_of_month=euribor3m.end_of_month(),
                day_counter=euribor3m.day_counter(),
                pillar=PillarChoice.LastRelevantDate,
                use_indexed_coupon=use_indexed_fra,
            )
            for quote, (n, _) in zip(self.fra_rates, _FRAS, strict=True)
        ]

    def months_after_settlement(self, n: int, index: IborIndex) -> Date:
        return self.calendar.advance(
            self.settlement, n, TimeUnit.Months, index.business_day_convention(), index.end_of_month()
        )

    def make_swap(self, tenor: Period, index: IborIndex, effective_date: Date | None = None) -> MakeVanillaSwap:
        return (
            MakeVanillaSwap(tenor, index)
            .with_fixed_rate(0.0)
            .with_effective_date(self.settlement if effective_date is None else effective_date)
            .with_fixed_leg_day_count(self.fixed_leg_day_counter)
            .with_fixed_leg_tenor(Period.from_frequency(self.fixed_leg_frequency))
            .with_fixed_leg_convention(self.fixed_leg_convention)
            .with_fixed_leg_termination_date_convention(self.fixed_leg_convention)
        )


class _Checks:
    """The differences that are too large. C++ goes on after the first one too."""

    def __init__(self, tolerance: float) -> None:
        self._tolerance = tolerance
        self._errors: list[str] = []

    def check(self, what: str, estimated: float, expected: float) -> None:
        if not abs(expected - estimated) <= self._tolerance:
            self._errors.append(f"{what}: estimated {estimated}, expected {expected}")

    def done(self) -> None:
        assert not self._errors, "\n".join(self._errors)


def _check_swaps(
    checks: _Checks, common: CommonVars, index: IborIndex, swaps: Sequence[tuple[int, float]], when: str = ""
) -> None:
    for n, rate in swaps:
        checks.check(f"{when}{n} year(s) swap", common.make_swap(_years(n), index).build().fair_rate(), rate / 100)


def _check_deposits(checks: _Checks, common: CommonVars, curve: YieldTermStructure) -> None:
    for tenor, rate in _DEPOSITS:
        checks.check(f"{tenor} deposit", Euribor(tenor, curve).fixing(common.today), rate / 100)


def _check_curve_consistency(
    common: CommonVars, traits: type, interpolator: Any, bootstrap: Any = None, tolerance: float = 1.0e-9
) -> None:
    checks = _Checks(tolerance)

    def curve(helpers: Sequence[_Helper], bootstrap: Any = None) -> PiecewiseYieldCurve:
        return PiecewiseYieldCurve(
            traits, common.settlement, helpers, Actual360(), interpolator=interpolator, bootstrap=bootstrap
        )

    link = RelinkableYieldTermStructure(curve(common.instruments, bootstrap))
    _check_deposits(checks, common, link)
    _check_swaps(checks, common, Euribor6M(link), _SWAPS)

    link.link_to(curve(common.bond_helpers, bootstrap))
    for schedule, (time_to_maturity, length, coupon, price) in zip(common.schedules, _BONDS, strict=True):
        _, issue = common.bond_dates(time_to_maturity, length)
        bond = FixedRateBond(
            common.bond_settlement_days, 100.0, schedule, [coupon / 100.0], common.bond_day_counter,
            common.bond_convention, common.bond_redemption, issue,
        )  # fmt: skip
        bond.set_pricing_engine(DiscountingBondEngine(link))
        checks.check(f"bond in {time_to_maturity}", bond.clean_price(), price)

    # From here on C++ takes the default bootstrap.
    euribor3m = Euribor3M(link)

    def forward_rate(start: Date, rate: float, end: Date | None = None) -> float:
        return ForwardRateAgreement(euribor3m, start, _LONG, rate / 100, 100.0, end, link).forward_rate().rate()

    link.link_to(curve(common.fra_helpers(use_indexed_fra=True)))
    for n, rate in _FRAS:
        start = common.months_after_settlement(n, euribor3m)
        checks.check(f"FRA (indexed) in {n} months", forward_rate(start, rate), rate / 100)

    link.link_to(curve(common.fra_helpers(use_indexed_fra=False)))
    for n, rate in _FRAS:
        start, end = (common.months_after_settlement(m, euribor3m) for m in (n, n + 3))
        checks.check(f"FRA (at par) in {n} months", forward_rate(start, rate, end), rate / 100)

    link.link_to(curve(common.imm_futures_helpers))
    date: Date | None = None
    for rate in _IMM_FUTURES:
        date = _next_futures_date(imm, date, euribor3m)
        checks.check(f"IMM futures of {date}", forward_rate(date, rate), rate / 100)

    link.link_to(curve(common.asx_futures_helpers))
    date = None
    for rate in _ASX_FUTURES:
        date = _next_futures_date(asx, date, euribor3m)
        if euribor3m.fixing_calendar().is_business_day(date):
            checks.check(f"ASX futures of {date}", forward_rate(date, rate), rate / 100)
    checks.done()


def _check_bma_curve_consistency(
    common: CommonVars, traits: type, interpolator: Any, bootstrap: Any = None, tolerance: float = 1.0e-9
) -> None:
    checks = _Checks(tolerance)
    calendar = JointCalendar(
        [BMAIndex().fixing_calendar(), USDLibor(_months(3)).fixing_calendar()], JointCalendarRule.JoinHolidays
    )
    today = calendar.adjust(Date.todays_date())
    ObservableSettings().evaluation_date = today
    settlement = calendar.advance(today, common.settlement_days, TimeUnit.Days)
    bma_period, bma_day_counter = Period.from_frequency(Frequency.Quarterly), ActualActual(ActualActualConvention.ISDA)

    risk_free_curve = FlatForward.from_rate(settlement, 0.04, Actual360())
    bma_index = BMAIndex()
    libor3m = USDLibor(_months(3), risk_free_curve)
    helpers = [
        BMASwapRateHelper(
            SimpleQuote(fraction / 100), _years(n), common.settlement_days, calendar, bma_period, _FOLLOWING,
            bma_day_counter, bma_index, libor3m,
        )
        for n, fraction in _BMA_FRACTIONS
    ]  # fmt: skip
    # Sunday is 1.
    w = int(today.weekday())
    last_wednesday = today - (w - 4) if w >= 4 else today + (4 - w - 7)
    bma_index.add_fixing(bma_index.fixing_calendar().adjust(last_wednesday), 0.03)

    curve = PiecewiseYieldCurve(
        traits, today, helpers, Actual360(), interpolator=interpolator, bootstrap=bootstrap
    )
    bma = BMAIndex(curve)
    for n, fraction in _BMA_FRACTIONS:
        maturity = settlement + _years(n)
        bma_schedule = (
            MakeSchedule()
            .from_date(settlement)
            .to(maturity)
            .with_frequency(Frequency.Quarterly)
            .with_calendar(bma.fixing_calendar())
            .with_convention(_FOLLOWING)
            .backwards()
            .build()
        )
        libor_schedule = (
            MakeSchedule()
            .from_date(settlement)
            .to(maturity)
            .with_tenor(libor3m.tenor())
            .with_calendar(libor3m.fixing_calendar())
            .with_convention(libor3m.business_day_convention())
            .with_end_of_month(libor3m.end_of_month())
            .backwards()
            .build()
        )
        swap = BMASwap(
            SwapType.Payer, 100.0, libor_schedule, 0.75, 0.0, libor3m, libor3m.day_counter(), bma_schedule, bma,
            bma_day_counter,
        )  # fmt: skip
        swap.set_pricing_engine(DiscountingSwapEngine(libor3m.forecast_term_structure()))
        checks.check(f"{n} year(s) BMA swap", swap.fair_libor_fraction(), fraction / 100)
    checks.done()


def _check_consistency(traits: type, interpolator: Any) -> None:
    common = CommonVars()
    _check_curve_consistency(common, traits, interpolator)
    _check_bma_curve_consistency(common, traits, interpolator)


def test_log_linear_discount_consistency() -> None:
    _check_consistency(Discount, LogLinear())


def test_linear_discount_consistency() -> None:
    _check_consistency(Discount, Linear())


def test_linear_zero_consistency() -> None:
    _check_consistency(ZeroYield, Linear())


def test_spline_zero_consistency() -> None:
    second_derivative = BoundaryCondition.SecondDerivative
    _check_consistency(
        ZeroYield, Cubic(DerivativeApprox.Spline, True, second_derivative, 0.0, second_derivative, 0.0)
    )


def test_linear_forward_consistency() -> None:
    _check_consistency(ForwardRate, Linear())


def test_flat_forward_consistency() -> None:
    _check_consistency(ForwardRate, BackwardFlat())


def test_convex_monotone_forward_consistency() -> None:
    _check_consistency(ForwardRate, ConvexMonotone())


def test_local_bootstrap_consistency() -> None:
    common = CommonVars()
    _check_curve_consistency(common, ForwardRate, ConvexMonotone(), LocalBootstrap, 1.0e-6)
    _check_bma_curve_consistency(common, ForwardRate, ConvexMonotone(), LocalBootstrap, 1.0e-7)


def test_par_fra_regression() -> None:
    common = CommonVars(_date(23, 2, 2023))
    curve = PiecewiseYieldCurve(
        ZeroYield, common.settlement, common.fra_helpers(use_indexed_fra=False), Actual360(), interpolator=Linear()
    )
    euribor3m = Euribor3M(curve)
    checks = _Checks(1.0e-6)
    for n, rate in _FRAS:
        start, end = (common.months_after_settlement(m, euribor3m) for m in (n, n + 3))
        fra = ForwardRateAgreement(euribor3m, start, _LONG, rate / 100, 100.0, end, curve)
        checks.check(f"FRA (at par) in {n} months", fra.forward_rate().rate(), rate / 100)
    checks.done()


def test_observability() -> None:
    common = CommonVars()
    curve = PiecewiseYieldCurve(
        Discount,
        None,
        common.instruments,
        Actual360(),
        common.calendar,
        LogLinear(),
        settlement_days=common.settlement_days,
    )
    curve.forward_first_notification_only()
    flag = Flag()
    curve.register_with(flag)
    for quote, helper in zip(common.rates, common.instruments, strict=True):
        test_time = Actual360().year_fraction(common.settlement, helper.pillar_date())
        discount = curve.discount(test_time)
        flag.lower()
        quote.set_value(quote.value() * 1.01)
        assert flag.is_up(), "observer was not notified of underlying rate change"
        assert curve.discount(test_time, extrapolate=True) != discount, "rate change did not trigger recalculation"
        quote.set_value(quote.value() / 1.01)

    curve.max_date()
    flag.lower()
    ObservableSettings().evaluation_date = common.calendar.advance(common.today, 15, TimeUnit.Days)
    assert flag.is_up(), "observer was not notified of date change"

    flag.lower()
    ObservableSettings().evaluation_date = common.today
    assert not flag.is_up(), "observer was notified of date change without an intervening recalculation"


def test_libor_fixing() -> None:
    common = CommonVars()
    helpers = common.swap_helpers(common.rates[len(_DEPOSITS) :], Euribor6M())
    curve = PiecewiseYieldCurve(Discount, common.settlement, helpers, Actual360(), interpolator=LogLinear())
    index = Euribor6M(curve)
    checks = _Checks(1.0e-9)
    _check_swaps(checks, common, index, _SWAPS, "before the fixing, ")

    flag = Flag()
    curve.register_with(flag)
    flag.lower()
    index.add_fixing(common.today, 0.0425)
    assert flag.is_up(), "observer was not notified of rate fixing"
    _check_swaps(checks, common, index, _SWAPS, "after the fixing, ")
    checks.done()


def test_jpy_libor() -> None:
    common = CommonVars()
    common.today = _date(4, 10, 2007)
    ObservableSettings().evaluation_date = common.today
    common.calendar = Japan()
    common.settlement = common.calendar.advance(common.today, common.settlement_days, TimeUnit.Days)
    quotes = [SimpleQuote(rate / 100) for _, rate in _SWAPS]
    helpers = common.swap_helpers(quotes, JPYLibor(_months(6)))
    curve = PiecewiseYieldCurve(Discount, common.settlement, helpers, Actual360(), interpolator=LogLinear())
    index = JPYLibor(_months(6), curve)
    checks = _Checks(1.0e-9)
    for n, rate in _SWAPS:
        swap = (
            common.make_swap(_years(n), index)
            .with_fixed_leg_calendar(common.calendar)
            .with_floating_leg_calendar(common.calendar)
            .build()
        )
        checks.check(f"{n} year(s) swap", swap.fair_rate(), rate / 100)
    checks.done()


def test_ca365_futures() -> None:
    common = CommonVars()
    index = IborIndex(
        "foo", _months(3), 2, Currency(), Canada(), _MODIFIED_FOLLOWING, True,
        Actual365Fixed(Actual365FixedConvention.Canadian),
    )  # fmt: skip
    helpers: list[_Helper] = []
    date: Date | None = None
    for quote in common.imm_futures_prices:
        date = _next_futures_date(imm, date, index)
        helpers.append(FuturesRateHelper(quote, date, ibor_index=index, futures_type=FuturesType.IMM))
    curve = PiecewiseYieldCurve(Discount, common.settlement, helpers, Actual360(), interpolator=LogLinear())
    assert len(curve.nodes()) == len(helpers) + 1


def test_default_instantiation() -> None:
    """C++ only looks whether these curves compile."""
    common = CommonVars()
    second_derivative = BoundaryCondition.SecondDerivative
    spline_log_cubic = LogCubic(DerivativeApprox.Spline, False, second_derivative, 0.0, second_derivative, 0.0)
    kinds: list[tuple[type, Any]] = [
        (Discount, LogLinear()),
        (Discount, spline_log_cubic),
        (Discount, MonotonicLogCubic()),
        (Discount, KrugerLog()),
        (ForwardRate, BackwardFlat()),
        (ForwardRate, ForwardFlat()),
        (ForwardRate, ConvexMonotone()),
    ]
    for traits, interpolator in kinds:
        PiecewiseYieldCurve(traits, common.settlement, common.instruments, Actual360(), interpolator=interpolator)


def test_swap_rate_helper_last_relevant_date() -> None:
    today = _date(22, 12, 2016)
    ObservableSettings().evaluation_date = today
    usd_libor3m = USDLibor(_months(3), FlatForward(today, SimpleQuote(0.02), Actual365Fixed()))
    # The calendar should be the one of the US and the UK, but it should work with the one of the US too.
    helper = SwapRateHelper(
        0.02, _years(50), UnitedStates(UnitedStates.Market.GovernmentBond), Frequency.Semiannual, _MODIFIED_FOLLOWING,
        _bond_basis(), usd_libor3m,
    )  # fmt: skip
    curve = PiecewiseYieldCurve(Discount, today, [helper], Actual365Fixed(), interpolator=LogLinear())
    assert 0.0 < curve.discount(1.0) < 1.0


def test_swap_rate_helper_spot_date() -> None:
    helper = SwapRateHelper(
        0.02, _years(5), UnitedStates(UnitedStates.Market.GovernmentBond), Frequency.Semiannual, _MODIFIED_FOLLOWING,
        _bond_basis(), USDLibor(_months(3)),
    )  # fmt: skip
    ObservableSettings().evaluation_date = _date(11, 10, 2019)
    # Two days on the US calendar would give October 16th, because October 14th is Columbus day. The spot date of LIBOR
    # is calculated on the UK calendar: October 15th, which is a business day in the US too.
    assert helper.swap().start_date() == _date(15, 10, 2019)


def test_bad_previous_curve() -> None:
    data = [
        (_weeks(1), -0.003488), (_weeks(2), -0.0033), (_months(6), -0.00339), (_years(2), -0.00336),
        (_years(8), 0.00302), (_years(50), 0.01185),
    ]  # fmt: skip
    euribor1m = Euribor1M()
    helpers = [
        SwapRateHelper(rate, tenor, TARGET(), Frequency.Monthly, _UNADJUSTED, _bond_basis(), euribor1m)
        for tenor, rate in data
    ]
    test_date = _date(16, 12, 2016)
    ObservableSettings().evaluation_date = _date(12, 10, 2017)
    curve = PiecewiseYieldCurve(ForwardRate, test_date, helpers, Actual360(), interpolator=BackwardFlat())
    # A bootstrap on this date, then a move to a date where the previous curve is a bad guess.
    curve.discount(1.0)
    ObservableSettings().evaluation_date = test_date

    index = Euribor1M(curve)
    checks = _Checks(1.0e-9)
    for tenor, rate in data:
        swap = (
            MakeVanillaSwap(tenor, index)
            .with_fixed_rate(0.0)
            .with_fixed_leg_day_count(_bond_basis())
            .with_fixed_leg_tenor(_months(1))
            .with_fixed_leg_convention(_UNADJUSTED)
            .build()
        )
        swap.set_pricing_engine(DiscountingSwapEngine(curve))
        checks.check(f"{tenor} swap", swap.fair_rate(), rate)
    checks.done()


def test_construction_with_explicit_bootstrap() -> None:
    common = CommonVars()
    for interpolator, bootstrap in ((Linear(), IterativeBootstrap), (ConvexMonotone(), LocalBootstrap)):
        curve = PiecewiseYieldCurve(
            ForwardRate, common.settlement, common.instruments, Actual360(), interpolator=interpolator,
            bootstrap=bootstrap,
        )  # fmt: skip
        assert 0.0 < curve.discount(1.0, extrapolate=True) < 1.0


_GLOBAL_MARKET_RATES = [
    -0.373, -0.388, -0.402, -0.418, -0.431, -0.441, -0.45, -0.457, -0.463, -0.469, -0.461, -0.463, -0.479, -0.4511,
    -0.45418, -0.439, -0.4124, -0.37703, -0.3335, -0.28168, -0.22725, -0.1745, -0.12425, -0.07746, 0.0385, 0.1435,
    0.17525, 0.17275, 0.1515, 0.1225, 0.095, 0.0644,
]  # fmt: skip
_GLOBAL_DATES = [
    _date(31, 3, 2020), _date(30, 4, 2020), _date(29, 5, 2020), _date(30, 6, 2020), _date(31, 7, 2020),
    _date(31, 8, 2020), _date(30, 9, 2020), _date(30, 10, 2020), _date(30, 11, 2020), _date(31, 12, 2020),
    _date(29, 1, 2021), _date(26, 2, 2021), _date(31, 3, 2021), _date(30, 9, 2021), _date(30, 9, 2022),
    _date(29, 9, 2023), _date(30, 9, 2024), _date(30, 9, 2025), _date(30, 9, 2026), _date(30, 9, 2027),
    _date(29, 9, 2028), _date(28, 9, 2029), _date(30, 9, 2030), _date(30, 9, 2031), _date(29, 9, 2034),
    _date(30, 9, 2039), _date(30, 9, 2044), _date(30, 9, 2049), _date(30, 9, 2054), _date(30, 9, 2059),
    _date(30, 9, 2064), _date(30, 9, 2069),
]  # fmt: skip


def _global_helpers(index: IborIndex) -> list[_Helper]:
    rates = [rate / 100.0 for rate in _GLOBAL_MARKET_RATES]
    helpers: list[_Helper] = [
        DepositRateHelper(rates[0], _months(6), 2, TARGET(), _MODIFIED_FOLLOWING, True, Actual360())
    ]
    helpers += [FraRateHelper(rates[i], period_to_start=_months(i), ibor_index=index) for i in range(1, 13)]
    swap_tenors = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 15, 20, 25, 30, 35, 40, 45, 50]
    helpers += [
        SwapRateHelper(rate, _years(n), TARGET(), _ANNUAL, _MODIFIED_FOLLOWING, _bond_basis(), index)
        for rate, n in zip(rates[13:], swap_tenors, strict=True)
    ]
    return helpers


def _check_global_curve(
    curve: PiecewiseYieldCurve, helpers: Sequence[_Helper], expected_rates: Sequence[float]
) -> None:
    assert [helper.pillar_date() for helper in helpers] == _GLOBAL_DATES
    checks = _Checks(1e-6)
    for date, expected in zip(_GLOBAL_DATES, expected_rates, strict=True):
        rate = curve.zero_rate(date, _CONTINUOUS, result_day_counter=Actual360()).rate()
        checks.check(f"zero rate of {date}", rate, expected)
    checks.done()


def test_global_bootstrap() -> None:
    ObservableSettings().evaluation_date = _date(26, 9, 2019)
    index = Euribor(_months(6))
    helpers = _global_helpers(index)
    additional_helpers = [FraRateHelper(-0.004, period_to_start=_months(12 + i), ibor_index=index) for i in range(7)]

    def additional_errors() -> Array:
        a = additional_helpers[0].implied_quote()
        b = additional_helpers[6].implied_quote()
        return np.array(
            [
                (5.0 - k) / 6.0 * a + (1.0 + k) / 6.0 * b - additional_helpers[1 + k].implied_quote()
                for k in range(5)
            ]
        )

    def additional_dates() -> list[Date]:
        today = ObservableSettings().evaluation_date_or_today()
        settlement = TARGET().advance(today, 2, TimeUnit.Days)
        # Dates before the reference date, and not in order: the bootstrap skips them.
        return [today - 1, *(TARGET().advance(settlement, 1 + i, TimeUnit.Months) for i in range(5)), today - 2]

    curve = PiecewiseYieldCurve(
        SimpleZeroYield,
        None,
        helpers,
        Actual365Fixed(),
        TARGET(),
        Linear(),
        settlement_days=2,
        bootstrap=GlobalBootstrap(
            SimpleZeroYield,
            1.0e-12,
            additional_helpers=additional_helpers,
            additional_dates=additional_dates,
            additional_penalties=additional_errors,
        ),
    )
    curve.enable_extrapolation()
    _check_global_curve(
        curve,
        helpers,
        [
            -0.00373354, -0.00381005, -0.00387689, -0.00394124, -0.00407706, -0.00413633, -0.00411935, -0.00416370,
            -0.00420557, -0.00424431, -0.00427824, -0.00430977, -0.00434401, -0.00445243, -0.00448506, -0.00433690,
            -0.00407401, -0.00372752, -0.00330050, -0.00279139, -0.00225477, -0.00173422, -0.00123688, -0.00077237,
            0.00038554, 0.00144248, 0.00175995, 0.00172873, 0.00150782, 0.00121145, 0.000933912, 0.000628946,
        ],
    )  # fmt: skip


def test_global_bootstrap_penalty() -> None:
    ObservableSettings().evaluation_date = _date(26, 9, 2019)
    helpers = _global_helpers(Euribor(_months(6)))

    def curve(penalties: Callable[[list[float], list[float]], Array] | None = None) -> PiecewiseYieldCurve:
        return PiecewiseYieldCurve(
            ForwardRate,
            None,
            helpers,
            Actual365Fixed(),
            TARGET(),
            BackwardFlat(),
            settlement_days=2,
            bootstrap=GlobalBootstrap(ForwardRate, 1.0e-12, additional_penalties=penalties),
        )

    _check_global_curve(
        curve(),
        helpers,
        [
            -0.00373354, -0.00386194, -0.00395205, -0.00403303, -0.00408033, -0.00410875, -0.00411935, -0.00419161,
            -0.00424817, -0.00429923, -0.00428029, -0.00429178, -0.00434401, -0.00445243, -0.00448506, -0.0043369,
            -0.00407401, -0.00372752, -0.0033005, -0.00279139, -0.00225477, -0.00173422, -0.00123688, -0.00077236,
            0.00038550, 0.00144208, 0.00175947, 0.00172834, 0.00150757, 0.00121131, 0.00093384, 0.00062891,
        ],
    )  # fmt: skip

    def gradient_penalty(times: list[float], data: list[float]) -> Array:
        return np.array(
            [0.01 * (d1 - d0) / (t1 - t0) for (t0, t1), (d0, d1) in zip(pairwise(times), pairwise(data), strict=True)]
        )

    _check_global_curve(
        curve(gradient_penalty),
        helpers,
        [
            -0.00377892, -0.00386127, -0.00394737, -0.00402914, -0.00409541, -0.00413252, -0.00415463, -0.00419484,
            -0.00424238, -0.00427875, -0.00429712, -0.00431898, -0.00436027, -0.00445297, -0.00448502, -0.00433694,
            -0.00407406, -0.00372755, -0.00330018, -0.00279133, -0.00225491, -0.00173429, -0.00123643, -0.00077298,
            0.00038547, 0.00144206, 0.00175948, 0.00172834, 0.00150756, 0.00121135, 0.00093379, 0.00062895,
        ],
    )  # fmt: skip


def _close_in_percent(x: float, y: float, tolerance: float) -> bool:
    return abs(x - y) <= tolerance / 100.0 * min(abs(x), abs(y))


def test_global_bootstrap_variables() -> None:
    # Any date works, but the tolerance depends on it.
    common = CommonVars(_date(25, 9, 2019))

    def curve(helpers: Sequence[_Helper], bootstrap: GlobalBootstrap) -> PiecewiseYieldCurve:
        return PiecewiseYieldCurve(
            Discount, common.settlement, helpers, Actual365Fixed(), interpolator=LogLinear(), bootstrap=bootstrap
        )

    without_futures = curve(common.instruments, GlobalBootstrap(Discount))

    # The futures are adjusted to the level of the swaps. The first swap is no longer among the helpers, so that it does
    # not make a pillar. The volatility is a variable of the bootstrap.
    helpers = list(common.instruments)
    first_swap = helpers.pop(len(_DEPOSITS))
    euribor3m = Euribor3M()
    volatility = SimpleQuote()
    mean_reversion = SimpleQuote(0.03)
    date = common.today
    for quote in common.imm_futures_prices:
        date = _next_futures_date(imm, date, euribor3m, main_cycle=True)
        adjustment = FuturesConvAdjustmentQuote(euribor3m, date, quote, volatility, mean_reversion)
        # A change of the volatility during the bootstrap must not invalidate the curve.
        with unobserved(adjustment):
            helpers.append(
                FuturesRateHelper(
                    quote, date, ibor_index=euribor3m, convexity_adjustment=adjustment, futures_type=FuturesType.IMM
                )
            )

    with_futures = curve(
        helpers,
        GlobalBootstrap(
            Discount,
            1e-12,
            additional_helpers=[first_swap],
            additional_penalties=lambda: np.array([1e4 * first_swap.quote_error()]),
            additional_variables=SimpleQuoteVariables([volatility], [1.0], [0.0]),
        ),
    )
    assert without_futures.dates() != with_futures.dates()
    errors = [
        f"{date}: {x} and {y}"
        for date in (helper.pillar_date() for helper in common.instruments)
        if not _close_in_percent(x := without_futures.discount(date), y := with_futures.discount(date), 1e-6)
    ]
    assert not errors, "\n".join(errors)


def _multi_curve_member(common: CommonVars, helpers: Sequence[_Helper], accuracy: float) -> PiecewiseYieldCurve:
    return PiecewiseYieldCurve(
        Discount,
        common.today,
        helpers,
        Actual360(),
        interpolator=LogLinear(),
        bootstrap=GlobalBootstrap(Discount, accuracy),
    )


def _multi_curve_swap(n: int, index: IborIndex, rate: float, discount_curve: YieldTermStructure) -> VanillaSwap:
    swap = (
        MakeVanillaSwap(_years(n), index)
        .with_fixed_rate(rate)
        .with_settlement_days(index.fixing_days())
        .with_fixed_leg_day_count(_bond_basis())
        .with_fixed_leg_tenor(_years(1))
        .with_fixed_leg_convention(_FOLLOWING)
        .with_fixed_leg_termination_date_convention(_FOLLOWING)
        .build()
    )
    swap.set_pricing_engine(DiscountingSwapEngine(discount_curve))
    return swap


def test_multi_curve_two_piecewise_yield_curves() -> None:
    common = CommonVars(_date(23, 10, 2025))
    accuracy = tolerance = 1e-10
    discount_curve = FlatForward.from_rate(common.settlement, 0.02, Actual360())
    link_3m, link_6m = RelinkableYieldTermStructure(), RelinkableYieldTermStructure()
    euribor3m, euribor6m = Euribor3M(link_3m), Euribor6M(link_6m)
    calendar, convention, end_of_month = (
        euribor3m.fixing_calendar(),
        euribor3m.business_day_convention(),
        euribor3m.end_of_month(),
    )
    rate, basis = SimpleQuote(0.03), SimpleQuote(0.0020)

    def basis_helper(tenor: Period, bootstrap_base_curve: bool) -> _Helper:
        return IborIborBasisSwapRateHelper(
            basis, tenor, euribor3m.fixing_days(), calendar, convention, end_of_month, euribor3m, euribor6m,
            discount_curve, bootstrap_base_curve,
        )  # fmt: skip

    helpers_3m: list[_Helper] = [
        FraRateHelper(
            rate,
            months_to_start=i,
            months_to_end=i + 3,
            fixing_days=euribor3m.fixing_days(),
            calendar=calendar,
            convention=convention,
            end_of_month=end_of_month,
            day_counter=euribor3m.day_counter(),
            pillar=PillarChoice.LastRelevantDate,
        )
        for i in range(1, 10)
    ]
    helpers_3m += [basis_helper(_years(i), True) for i in range(2, 11)]
    helpers_6m = [basis_helper(_months(6 * i), False) for i in range(1, 4)]
    helpers_6m += [
        SwapRateHelper(
            rate, _years(i), euribor6m.fixing_calendar(), _ANNUAL, _FOLLOWING, _bond_basis(), euribor6m,
            discount_curve=discount_curve,
        )
        for i in range(2, 11)
    ]  # fmt: skip

    multi_curve = MultiCurve(accuracy)
    curve_3m = multi_curve.add_bootstrapped_curve(link_3m, _multi_curve_member(common, helpers_3m, accuracy))
    multi_curve.add_bootstrapped_curve(link_6m, _multi_curve_member(common, helpers_6m, accuracy))

    errors: list[str] = []
    spot = calendar.advance(common.today, euribor3m.fixing_days(), TimeUnit.Days)
    for i in range(1, 10):
        start = calendar.advance(spot, i, TimeUnit.Months, convention, end_of_month)
        fra = ForwardRateAgreement(euribor3m, start, _LONG, rate.value(), 1.0, discount_curve=curve_3m)
        forward = fra.forward_rate().rate()
        if not _close_in_percent(forward, rate.value(), tolerance):
            errors.append(f"FRA in {i} months: {forward}")

    def schedule(maturity: Date, index: IborIndex) -> Schedule:
        return (
            MakeSchedule()
            .from_date(spot)
            .to(maturity)
            .with_tenor(index.tenor())
            .with_calendar(index.fixing_calendar())
            .with_convention(index.business_day_convention())
            .with_end_of_month(index.end_of_month())
            .forwards()
            .build()
        )

    for tenor in [*(_years(i) for i in range(2, 11)), *(_months(6 * i) for i in range(1, 4))]:
        maturity = calendar.advance_period(spot, tenor, convention)
        base_leg = IborLeg(schedule(maturity, euribor3m), euribor3m).with_spreads(basis.value()).with_notionals(1.0)
        other_leg = IborLeg(schedule(maturity, euribor6m), euribor6m).with_notionals(1.0)
        swap = Swap.from_legs(base_leg.build(), other_leg.build())
        swap.set_pricing_engine(DiscountingSwapEngine(discount_curve))
        if not abs(swap.npv()) < tolerance:
            errors.append(f"{tenor} basis swap: NPV {swap.npv()}")

    for i in range(2, 11):
        npv = _multi_curve_swap(i, euribor6m, rate.value(), discount_curve).npv()
        if not abs(npv) < tolerance:
            errors.append(f"{i} year(s) swap: NPV {npv}")
    assert not errors, "\n".join(errors)


def test_multi_curve_piecewise_yield_curve_and_spreaded_curve() -> None:
    common = CommonVars(_date(23, 10, 2025))
    accuracy = tolerance = 1e-10
    link_ois, link_3m = RelinkableYieldTermStructure(), RelinkableYieldTermStructure()
    euribor3m = Euribor3M(link_3m)
    rate, spread = SimpleQuote(0.03), SimpleQuote(-0.01)
    helpers = [
        SwapRateHelper(
            rate, _years(i), euribor3m.fixing_calendar(), _ANNUAL, _FOLLOWING, _bond_basis(), euribor3m,
            discount_curve=link_ois,
        )
        for i in range(1, 11)
    ]  # fmt: skip

    multi_curve = MultiCurve(accuracy)
    curve_3m = multi_curve.add_bootstrapped_curve(link_3m, _multi_curve_member(common, helpers, accuracy))
    curve_ois = multi_curve.add_non_bootstrapped_curve(link_ois, ZeroSpreadedTermStructure(link_3m, spread))

    difference = curve_ois.zero_rate(1.0, _CONTINUOUS).rate() - curve_3m.zero_rate(1.0, _CONTINUOUS).rate()
    assert _close_in_percent(difference, spread.value(), tolerance)
    npvs = {i: _multi_curve_swap(i, euribor3m, rate.value(), curve_ois).npv() for i in range(1, 11)}
    assert all(abs(npv) < tolerance for npv in npvs.values()), npvs


def test_global_bootstrap_instrument_weights() -> None:
    common = CommonVars(_date(23, 10, 2025))
    # Two quotes for the same deposit.
    helpers = [
        DepositRateHelper(rate, _months(6), 2, TARGET(), _MODIFIED_FOLLOWING, True, Actual360()) for rate in (0.01, 0.02)
    ]
    weights = [0.1, 0.9]

    def curve(helpers: Sequence[_Helper], bootstrap: GlobalBootstrap) -> PiecewiseYieldCurve:
        return PiecewiseYieldCurve(
            Discount, common.today, helpers, Actual360(), interpolator=LogLinear(), bootstrap=bootstrap
        )

    curve1 = curve(helpers, GlobalBootstrap(Discount, 1e-10, instrument_weights=weights))
    # The same with dates and penalties of our own.
    curve2 = curve(
        [],
        GlobalBootstrap(
            Discount,
            1e-10,
            additional_helpers=helpers,
            additional_dates=lambda: [helper.pillar_date() for helper in helpers],
            additional_penalties=lambda: np.array(
                [weight * helper.quote_error() for weight, helper in zip(weights, helpers, strict=True)]
            ),
        ),
    )
    assert _close_in_percent(curve1.discount(0.3), curve2.discount(0.3), 1e-13)


@pytest.mark.parametrize("bootstrap", [None, GlobalBootstrap], ids=["iterative", "global"])
def test_piecewise_spread_yield_curve(bootstrap: type[GlobalBootstrap] | None) -> None:
    common = CommonVars(_date(23, 9, 2019))
    day_counter = Actual365Fixed()
    base_curve = PiecewiseYieldCurve(
        Discount, common.settlement, common.instruments, day_counter, interpolator=LogLinear()
    )
    base_curve.enable_extrapolation()

    swaps = [(1, 4.44), (3, 4.55), (6, 4.81), (9, 5.01), (15, 5.25), (30, 5.36)]
    helpers = [
        SwapRateHelper(
            rate / 100.0, _years(n), common.calendar, common.fixed_leg_frequency, common.fixed_leg_convention,
            common.fixed_leg_day_counter, Euribor3M(),
        )
        for n, rate in swaps
    ]  # fmt: skip
    curve = PiecewiseSpreadYieldCurve(
        base_curve, helpers, LogLinearInterpolation, bootstrap=None if bootstrap is None else bootstrap(SpreadTraits)
    )
    curve.enable_extrapolation()

    checks = _Checks(1.0e-9)
    _check_swaps(checks, common, Euribor3M(curve), swaps)
    checks.done()

    def forward(ts: YieldTermStructure, start: Date, end: Date) -> float:
        return ts.forward_rate(start, end, _CONTINUOUS, result_day_counter=day_counter).rate()

    # The curve has a shape between the pillars.
    previous = common.settlement
    for helper in helpers:
        pillar = helper.pillar_date()
        middle = previous + (pillar - previous) // 2
        assert abs(forward(curve, previous, pillar) - forward(curve, previous, middle)) > 1e-4
        previous = pillar

    # Extrapolation keeps the spread.
    max_date = curve.max_date()
    assert max_date == base_curve.max_date()
    before, after = (max_date - _years(1), max_date), (max_date, max_date + _years(1))
    assert _close_in_percent(
        forward(curve, *before) - forward(base_curve, *before), forward(curve, *after) - forward(base_curve, *after), 1e-9
    )

    dates, times, data = curve.dates(), curve.times(), curve.data()
    pillars = [helper.pillar_date() for helper in helpers]
    assert dates == [common.settlement, *pillars]
    assert times == [0.0, *(curve.time_from_reference(pillar) for pillar in pillars)]
    assert len(data) == len(helpers) + 1
    assert data[0] == 1.0
    assert curve.nodes() == list(zip(dates, data, strict=True))

    # The curve can be made again from the raw data.
    raw_curve = InterpolatedSpreadDiscountCurve(curve.base_curve(), dates, data)
    raw_curve.enable_extrapolation()
    errors: list[str] = []
    for i in range(30 + 3):
        date = common.settlement + _years(i)
        x, y = curve.discount(date), raw_curve.discount(date)
        if not _close_in_percent(x, y, 1e-9):
            errors.append(f"{date}: {x} and {y}")
    assert not errors, "\n".join(errors)


def test_custom_futures_helpers() -> None:
    common = CommonVars()
    day_counter = Actual360()
    calendar = TARGET()
    index = Euribor3M()
    custom = FuturesType.Custom
    start1, start2, start3 = (common.today + n for n in (60, 120, 180))
    end2 = start2 + 45
    helpers = [
        FuturesRateHelper(
            97.0, start1, 2, calendar=calendar, convention=_MODIFIED_FOLLOWING, end_of_month=True,
            day_counter=day_counter, convexity_adjustment=0.0, futures_type=custom,
        ),
        FuturesRateHelper(
            96.5, start2, ibor_end_date=end2, day_counter=day_counter, convexity_adjustment=0.0, futures_type=custom
        ),
        FuturesRateHelper(96.0, start3, ibor_index=index, convexity_adjustment=0.0, futures_type=custom),
    ]  # fmt: skip
    curve = PiecewiseYieldCurve(ForwardRate, common.today, helpers, Actual360(), interpolator=BackwardFlat())
    end1 = calendar.advance(start1, 2, TimeUnit.Months, _MODIFIED_FOLLOWING, True)
    end3 = index.fixing_calendar().advance_period(start3, index.tenor(), index.business_day_convention())
    checks = _Checks(1e-8)
    for start, end, price in ((start1, end1, 97.0), (start2, end2, 96.5), (start3, end3, 96.0)):
        rate = curve.forward_rate(start, end, Compounding.Simple, result_day_counter=day_counter).rate()
        checks.check(f"{start} to {end}", rate, (100 - price) / 100)
    checks.done()


def test_swap_helpers_with_once_frequency() -> None:
    index = IborIndex("TestIndex", _weeks(4), 1, MXNCurrency(), Mexico(), _FOLLOWING, False, Actual360())
    rate = SimpleQuote(0.02)
    once = Frequency.Once
    assert len(SwapRateHelper(rate, _weeks(4), Mexico(), once, _FOLLOWING, Actual360(), index).swap().fixed_leg()) == 1
    helper = OISRateHelper(2, _weeks(4), rate, Estr(), None, False, 0, _FOLLOWING, once)
    assert len(helper.swap().fixed_leg()) == 1


def test_deposit_for_dates() -> None:
    common = CommonVars()
    fixing_date = TARGET().adjust(common.today)
    helpers = [
        DepositRateHelper(quote, fixing_date=fixing_date, ibor_index=Euribor(tenor))
        for quote, (tenor, _) in zip(common.rates, _DEPOSITS, strict=False)
    ]
    curve = PiecewiseYieldCurve(ZeroYield, common.settlement, helpers, Actual365Fixed(), interpolator=Linear())
    checks = _Checks(1.0e-9)
    _check_deposits(checks, common, curve)
    checks.done()


def test_fra_for_dates() -> None:
    common = CommonVars()
    euribor6m = Euribor6M()

    def dates(n: int) -> tuple[Date, Date]:
        return common.months_after_settlement(n, euribor6m), common.months_after_settlement(n + 3, euribor6m)

    helpers: list[_Helper] = []
    for quote, (n, _) in zip(common.fra_rates, _FRAS, strict=True):
        start, end = dates(n)
        helpers.append(
            FraRateHelper(
                quote, start_date=start, end_date=end, ibor_index=euribor6m, pillar=PillarChoice.LastRelevantDate,
                use_indexed_coupon=False,
            )
        )  # fmt: skip
    curve = PiecewiseYieldCurve(ZeroYield, common.settlement, helpers, Actual365Fixed(), interpolator=Linear())
    index = Euribor6M(curve)
    checks = _Checks(1.0e-9)
    for n, rate in _FRAS:
        start, end = dates(n)
        fra = ForwardRateAgreement(index, start, _LONG, rate / 100, 100.0, end)
        checks.check(f"FRA in {n} months", fra.forward_rate().rate(), rate / 100)
    checks.done()


def test_dated_swap_helpers() -> None:
    today = _date(28, 10, 2024)
    ObservableSettings().evaluation_date = today
    swaps = [
        (_date(1, 11, 2024), _date(1, 11, 2025), 4.54),
        (_date(15, 10, 2024), _date(15, 10, 2026), 4.63),
        (_date(28, 10, 2024), _date(1, 11, 2029), 4.99),
        (_date(4, 11, 2024), _date(4, 11, 2034), 5.47),
        (_date(11, 10, 2024), _date(11, 10, 2044), 5.89),
    ]
    euribor6m = Euribor6M()
    euribor6m.add_fixing(_date(9, 10, 2024), 0.0447)
    euribor6m.add_fixing(_date(11, 10, 2024), 0.045)
    euribor6m.add_fixing(_date(24, 10, 2024), 0.0442)
    helpers = [
        SwapRateHelper(
            SimpleQuote(rate / 100), None, TARGET(), _ANNUAL, _UNADJUSTED, _bond_basis(), euribor6m,
            start_date=start, end_date=end,
        )
        for start, end, rate in swaps
    ]  # fmt: skip
    curve = PiecewiseYieldCurve(ZeroYield, today, helpers, Actual365Fixed(), interpolator=Linear())
    index = Euribor6M(curve)
    checks = _Checks(1e-9)
    for start, end, rate in swaps:
        swap = (
            MakeVanillaSwap(Period(), index)
            .with_fixed_rate(0.0)
            .with_effective_date(start)
            .with_termination_date(end)
            .with_fixed_leg_day_count(_bond_basis())
            .with_fixed_leg_tenor(Period.from_frequency(_ANNUAL))
            .with_fixed_leg_convention(_UNADJUSTED)
            .with_fixed_leg_termination_date_convention(_UNADJUSTED)
            .build()
        )
        checks.check(f"swap from {start} to {end}", swap.fair_rate(), rate / 100)
    checks.done()


def test_swap_rate_helper_with_coupon_pricer() -> None:
    today = _date(15, 6, 2020)
    ObservableSettings().evaluation_date = today
    swaps = [(2, 0.015), (5, 0.020), (10, 0.025), (20, 0.030)]
    volatility = ConstantOptionletVolatility(
        reference_date=today, calendar=TARGET(), business_day_convention=_FOLLOWING, volatility=0.20,
        day_counter=Actual365Fixed(),
    )  # fmt: skip
    pricer = BlackIborCouponPricer(volatility)
    link = RelinkableYieldTermStructure()
    index = Euribor6M(link)
    helpers = [
        SwapRateHelper(
            rate, _years(n), TARGET(), _ANNUAL, _MODIFIED_FOLLOWING, _bond_basis(), index, coupon_pricer=pricer
        )
        for n, rate in swaps
    ]
    for helper in helpers:
        for cash_flow in helper.swap().floating_leg():
            assert isinstance(cash_flow, FloatingRateCoupon)
            assert cash_flow.pricer() is pricer, "the coupon pricer was not attached to the swap of the helper"

    # A swap at its market rate, with the same pricer, is at par on the curve.
    link.link_to(PiecewiseYieldCurve(Discount, today, helpers, Actual365Fixed(), interpolator=LogLinear()))
    checks = _Checks(1.0e-6)
    for n, rate in swaps:
        swap = (
            MakeVanillaSwap(_years(n), index)
            .with_fixed_rate(rate)
            .with_forward_start(_days(0))
            .with_discounting_term_structure(link)
            .with_fixed_leg_day_count(_bond_basis())
            .with_fixed_leg_tenor(Period.from_frequency(_ANNUAL))
            .with_fixed_leg_convention(_MODIFIED_FOLLOWING)
            .with_fixed_leg_termination_date_convention(_MODIFIED_FOLLOWING)
            .with_fixed_leg_calendar(TARGET())
            .with_fixed_leg_end_of_month(False)
            .with_floating_leg_calendar(TARGET())
            .with_floating_leg_end_of_month(False)
            .build()
        )
        set_coupon_pricer(swap.floating_leg(), pricer)
        checks.check(f"NPV of the {n} year(s) swap", swap.npv(), 0.0)
    checks.done()
