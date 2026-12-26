"""Port of the C++ test suite for credit-default swaps.

# C++ parity: test-suite/creditdefaultswap.cpp.

The market values quoted there (Markit, cdsmodel.com) keep the tolerances they have
there. Where a bootstrapped curve is involved, the numbers C++ itself computes are
checked as well.

Probe source: migration-harness/cpp/probes/v143_inst_isdacalc/probe.cpp
Reference:    migration-harness/references/v143/inst/isdacalc.json
"""

from __future__ import annotations

import math
from typing import Any

import pytest

from pquantlib.cashflows.fixed_rate_coupon import FixedRateCoupon
from pquantlib.currencies.america import USDCurrency
from pquantlib.currencies.currency import Currency
from pquantlib.currencies.europe import EURCurrency
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.indexes.ibor_index import IborIndex
from pquantlib.instruments.credit_default_swap import (
    CreditDefaultSwap,
    PricingModel,
    ProtectionSide,
    cds_maturity,
)
from pquantlib.instruments.make_cds import MakeCreditDefaultSwap
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.credit.integral_cds_engine import IntegralCdsEngine
from pquantlib.pricingengines.credit.isda_cds_engine import (
    AccrualBias,
    ForwardsInCouponPeriod,
    IsdaCdsEngine,
    NumericalFix,
)
from pquantlib.pricingengines.credit.midpoint_cds_engine import MidPointCdsEngine
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.credit.flat_hazard_rate import FlatHazardRate
from pquantlib.termstructures.credit.interpolated_hazard_rate_curve import (
    InterpolatedHazardRateCurve,
)
from pquantlib.termstructures.yield_.deposit_rate_helper import DepositRateHelper
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.termstructures.yield_.interpolated_discount_curve import InterpolatedDiscountCurve
from pquantlib.termstructures.yield_.piecewise_yield_curve import PiecewiseYieldCurve
from pquantlib.termstructures.yield_.swap_rate_helper import SwapRateHelper
from pquantlib.termstructures.yield_.yield_traits import Discount
from pquantlib.termstructures.yield_term_structure import YieldTermStructure
from pquantlib.testing import reference_reader, tolerance
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.calendars.united_states import UnitedStates
from pquantlib.time.calendars.weekends_only import WeekendsOnly
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import MakeSchedule, Schedule
from pquantlib.time.time_unit import TimeUnit

_REF: dict[str, Any] = reference_reader.load("v143/inst/isdacalc")
_FOLLOWING = BusinessDayConvention.Following
_MODIFIED = BusinessDayConvention.ModifiedFollowing


def _date(d: int, m: Month, y: int) -> Date:
    return Date.from_ymd(d, m, y)


def _years(n: int) -> Period:
    return Period(n, TimeUnit.Years)


def _close(actual: float, expected: float, percent: float) -> None:
    """``QL_CHECK_CLOSE``: relative to both values, the tolerance is in per cent."""
    diff = abs(actual - expected)
    assert diff <= percent / 100.0 * abs(actual), (actual, expected)
    assert diff <= percent / 100.0 * abs(expected), (actual, expected)


def test_cached_value() -> None:
    today = _date(9, Month.June, 2006)
    ObservableSettings().evaluation_date = today
    calendar = TARGET()
    probability = FlatHazardRate.with_settlement_days(
        0, calendar, SimpleQuote(0.01234), Actual360()
    )
    discount = FlatForward.from_rate(today, 0.06, Actual360())
    issue_date = calendar.advance(today, -1, TimeUnit.Years)
    maturity = calendar.advance(issue_date, 10, TimeUnit.Years)
    schedule = Schedule.from_rule(
        issue_date, maturity, Period.from_frequency(Frequency.Semiannual), calendar,
        _MODIFIED, _MODIFIED, DateGeneration.Forward, False,
    )
    notional = 10000.0
    cds = CreditDefaultSwap(
        ProtectionSide.Seller, notional, 0.0120, schedule, _MODIFIED, Actual360(), True, True
    )
    npv, fair_rate = 295.0153398, 0.007517539081

    cds.set_pricing_engine(MidPointCdsEngine(probability, 0.4, discount))
    assert __import__('tolspy3').under((cds.npv()), (npv), (1.0e-7), False, 'pquantlib/tests/instruments/test_credit_default_swap_suite.py:110')
    assert __import__('tolspy3').under((cds.fair_spread()), (fair_rate), (1.0e-7), False, 'pquantlib/tests/instruments/test_credit_default_swap_suite.py:111')

    for unit in (TimeUnit.Days, TimeUnit.Weeks):
        cds.set_pricing_engine(IntegralCdsEngine(Period(1, unit), probability, 0.4, discount))
        assert __import__('tolspy3').under((cds.npv()), (npv), (notional * 1.0e-5 * 10), False, 'pquantlib/tests/instruments/test_credit_default_swap_suite.py:115')
        assert __import__('tolspy3').under((cds.fair_spread()), (fair_rate), (1.0e-5), False, 'pquantlib/tests/instruments/test_credit_default_swap_suite.py:116')


def test_cached_market_value() -> None:
    eval_date = _date(9, Month.June, 2006)
    ObservableSettings().evaluation_date = eval_date
    calendar = UnitedStates(UnitedStates.Market.GovernmentBond)

    def advance(n: int, unit: TimeUnit) -> Date:
        return calendar.advance(eval_date, n, unit, _MODIFIED)

    discount_dates = [
        eval_date,
        advance(1, TimeUnit.Weeks),
        *(advance(n, TimeUnit.Months) for n in (1, 2, 3, 6, 12)),
        *(advance(n, TimeUnit.Years) for n in (2, 3, 4, 5, 6, 7, 8, 9, 10, 15)),
    ]
    dfs = [
        1.0, 0.9990151375768731, 0.99570502636871183, 0.99118260474528685, 0.98661167950906203,
        0.9732592953359388, 0.94724424481038083, 0.89844996737120875, 0.85216647839921411,
        0.80775477692556874, 0.76517289234200347, 0.72401019553182933, 0.68503909569219212,
        0.64797499814013748, 0.61263171936255534, 0.5791942350748791, 0.43518868769953606,
    ]
    discount = InterpolatedDiscountCurve(discount_dates, dfs, Actual360())

    day_counter = Thirty360(Convention.BondBasis)
    dates = [
        eval_date,
        advance(6, TimeUnit.Months),
        *(advance(n, TimeUnit.Years) for n in (1, 2, 3, 4, 5, 7, 10)),
    ]
    default_probabilities = [
        0.0000, 0.0047, 0.0093, 0.0286, 0.0619, 0.0953, 0.1508, 0.2288, 0.3666,
    ]
    hazard_rates = [0.0]
    for i in range(1, len(dates)):
        t1 = day_counter.year_fraction(dates[0], dates[i - 1])
        t2 = day_counter.year_fraction(dates[0], dates[i])
        s1 = 1.0 - default_probabilities[i - 1]
        s2 = 1.0 - default_probabilities[i]
        hazard_rates.append(math.log(s1 / s2) / (t2 - t1))
    probability = InterpolatedHazardRateCurve(
        dates, hazard_rates, Thirty360(Convention.BondBasis)
    )

    schedule = Schedule.from_rule(
        _date(20, Month.March, 2006), _date(20, Month.June, 2013),
        Period.from_frequency(Frequency.Semiannual), calendar, _MODIFIED, _MODIFIED,
        DateGeneration.Forward, False,
    )
    cds = CreditDefaultSwap(
        ProtectionSide.Seller, 100.0, 0.0224, schedule, _MODIFIED, Actual360(), True, True
    )
    cds.set_pricing_engine(MidPointCdsEngine(probability, 0.25, discount))
    assert __import__('tolspy3').under((cds.npv()), (-1.364048777), (1e-9), False, 'pquantlib/tests/instruments/test_credit_default_swap_suite.py:170')
    assert __import__('tolspy3').under((cds.fair_spread()), (0.0248429452), (1e-9), False, 'pquantlib/tests/instruments/test_credit_default_swap_suite.py:171')


def test_implied_hazard_rate() -> None:
    calendar = TARGET()
    today = calendar.adjust(Date.todays_date())
    ObservableSettings().evaluation_date = today
    h1, h2 = 0.30, 0.40
    day_counter = Actual365Fixed()
    probability = InterpolatedHazardRateCurve(
        [today, today + _years(5), today + _years(10)], [h1, h1, h2], day_counter
    )
    discount = FlatForward.from_rate(today, 0.03, Actual360())
    issue_date = calendar.advance(today, -6, TimeUnit.Months)

    latest_rate = 0.0
    for n in range(6, 11):
        maturity = calendar.advance(issue_date, n, TimeUnit.Years)
        schedule = Schedule.from_rule(
            issue_date, maturity, Period.from_frequency(Frequency.Semiannual), calendar,
            _MODIFIED, _MODIFIED, DateGeneration.Forward, False,
        )
        cds = CreditDefaultSwap(
            ProtectionSide.Seller, 10000.0, 0.0120, schedule, _MODIFIED, Actual360(), True, True
        )
        cds.set_pricing_engine(MidPointCdsEngine(probability, 0.4, discount))
        npv = cds.npv()
        flat_rate = cds.implied_hazard_rate(npv, discount, day_counter, 0.4)
        assert h1 <= flat_rate <= h2
        assert n == 6 or flat_rate >= latest_rate
        latest_rate = flat_rate

        cds2 = CreditDefaultSwap(
            ProtectionSide.Seller, 10000.0, 0.0120, schedule, _MODIFIED, Actual360(), True, True
        )
        cds2.set_pricing_engine(
            MidPointCdsEngine(FlatHazardRate.from_rate(today, flat_rate, day_counter), 0.4, discount)
        )
        assert __import__('tolspy3').under((npv), (cds2.npv()), (1.0), False, 'pquantlib/tests/instruments/test_credit_default_swap_suite.py:209')


def _twentieth_imm_schedule(issue_date: Date, maturity: Date) -> Schedule:
    return (
        MakeSchedule()
        .from_date(issue_date)
        .to(maturity)
        .with_frequency(Frequency.Quarterly)
        .with_calendar(TARGET())
        .with_termination_date_convention(_FOLLOWING)
        .with_rule(DateGeneration.TwentiethIMM)
        .build()
    )


def test_fair_spread() -> None:
    calendar = TARGET()
    today = calendar.adjust(Date.todays_date())
    ObservableSettings().evaluation_date = today
    probability = FlatHazardRate.with_settlement_days(
        0, calendar, SimpleQuote(0.01234), Actual360()
    )
    discount = FlatForward.from_rate(today, 0.06, Actual360())
    issue_date = calendar.advance(today, -1, TimeUnit.Years)
    schedule = _twentieth_imm_schedule(
        issue_date, calendar.advance(issue_date, 10, TimeUnit.Years)
    )
    engine = MidPointCdsEngine(probability, 0.4, discount)

    def swap(spread: float) -> CreditDefaultSwap:
        cds = CreditDefaultSwap(
            ProtectionSide.Seller, 10000.0, spread, schedule, _FOLLOWING, Actual360(), True, True
        )
        cds.set_pricing_engine(engine)
        return cds

    assert abs(swap(swap(0.001).fair_spread()).npv()) <= 1e-9


def test_fair_upfront() -> None:
    calendar = TARGET()
    today = calendar.adjust(Date.todays_date())
    ObservableSettings().evaluation_date = today
    probability = FlatHazardRate.with_settlement_days(
        0, calendar, SimpleQuote(0.01234), Actual360()
    )
    discount = FlatForward.from_rate(today, 0.06, Actual360())
    schedule = _twentieth_imm_schedule(today, calendar.advance(today, 10, TimeUnit.Years))
    engine = MidPointCdsEngine(probability, 0.4, discount, True)

    def swap(upfront: float) -> CreditDefaultSwap:
        cds = CreditDefaultSwap.with_upfront(
            ProtectionSide.Seller, 10000.0, upfront, 0.05, schedule, _FOLLOWING, Actual360(),
            True, True,
        )
        cds.set_pricing_engine(engine)
        return cds

    for upfront in (0.001, 0.0):
        assert abs(swap(swap(upfront).fair_upfront()).npv()) <= 1e-9


def _isda_curve(
    deposits: dict[int, float],
    swaps: dict[int, float],
    fixed_frequency: Frequency,
    index_months: int,
    currency: Currency,
) -> PiecewiseYieldCurve:
    today = ObservableSettings().evaluation_date_or_today()
    index = IborIndex(
        "IsdaIbor", Period(index_months, TimeUnit.Months), 2, currency, WeekendsOnly(),
        _MODIFIED, False, Actual360(),
    )
    helpers: list[DepositRateHelper | SwapRateHelper] = [
        DepositRateHelper(
            quote, Period(n, TimeUnit.Months), 2, WeekendsOnly(), _MODIFIED, False, Actual360(),
            evaluation_date=today,
        )
        for n, quote in deposits.items()
    ]
    helpers += [
        SwapRateHelper(
            quote, _years(n), WeekendsOnly(), fixed_frequency, _MODIFIED,
            Thirty360(Convention.BondBasis), index, evaluation_date=today,
        )
        for n, quote in swaps.items()
    ]
    return PiecewiseYieldCurve(Discount, today, helpers, Actual365Fixed())


def _isda_curve_2021() -> PiecewiseYieldCurve:
    return _isda_curve(
        {1: -0.0056, 3: -0.005440, 6: -0.005190, 12: -0.004930},
        {
            2: -0.004820, 3: -0.004420, 4: -0.003990, 5: -0.003520, 6: -0.002970, 7: -0.002370,
            8: -0.001760, 9: -0.001140, 10: -0.000540, 12: 0.000570, 15: 0.001880, 20: 0.002940,
            30: 0.002820,
        },
        Frequency.Annual, 6, EURCurrency(),
    )


def _isda_engine(
    hazard_rate: float, recovery: float, discount: YieldTermStructure
) -> IsdaCdsEngine:
    probability = FlatHazardRate.with_settlement_days(
        0, WeekendsOnly(), SimpleQuote(hazard_rate), Actual365Fixed()
    )
    return IsdaCdsEngine(
        probability, recovery, discount, None, NumericalFix.Taylor, AccrualBias.HalfDayBias,
        ForwardsInCouponPeriod.Piecewise,
    )


def _check_curve(curve: PiecewiseYieldCurve, key: str) -> None:
    curve.discount(0.0)
    assert [d.serial for d in curve.dates()] == [node[0] for node in _REF[key]]
    for d, expected in _REF[key]:
        tolerance.tight(curve.discount(Date(d)), expected, reason=str(d))


def _check_trade(cds: CreditDefaultSwap, hazard_rate: float, expected: dict[str, Any]) -> None:
    tolerance.tight(hazard_rate, expected["hazard_rate"], reason="hazard_rate")
    for name in (
        "npv", "fair_upfront", "fair_spread", "coupon_leg_npv", "default_leg_npv",
        "accrual_rebate_npv",
    ):
        if name in expected:
            tolerance.tight(getattr(cds, name)(), expected[name], reason=name)
    rebate = cds.accrual_rebate()
    assert rebate is not None
    assert rebate.date().serial == expected["accrual_rebate_date"]


def test_isda_engine() -> None:
    ObservableSettings().evaluation_date = _date(21, Month.May, 2009)
    discount = _isda_curve(
        {1: 0.003081, 2: 0.005525, 3: 0.007163, 6: 0.012413, 9: 0.014, 12: 0.015488},
        {
            2: 0.011907, 3: 0.01699, 4: 0.021198, 5: 0.02444, 6: 0.026937, 7: 0.028967,
            8: 0.030504, 9: 0.031719, 10: 0.03279, 12: 0.034535, 15: 0.036217, 20: 0.036981,
            25: 0.037246, 30: 0.037605,
        },
        Frequency.Semiannual, 3, USDCurrency(),
    )
    _check_curve(discount, "curve_2009")

    markit_values = [
        -97798.29358, -97776.11889, 914971.5977, 894985.6298,
        -186921.3594, -186839.8148, 1646623.672, 1579803.626,
        -274298.9203, -274122.4725, 2279730.93, 2147972.527,
        -592420.2297, -591571.2294, 3993550.206, 3545843.418,
        -797501.1422, -795915.9787, 4702034.688, 4042340.999,
    ]
    # In per cent for the Markit values, absolute for the NPVs.
    tol = 1.0e-6
    for markit_value, expected in zip(markit_values, _REF["trades_2009"], strict=True):
        term_date, recovery = Date(expected["term_date"]), expected["recovery"]
        quoted_trade = (
            MakeCreditDefaultSwap(termination_date=term_date, running_spread=expected["spread"])
            .with_nominal(10_000_000.0)
            .build()
        )
        h = quoted_trade.implied_hazard_rate(
            0.0, discount, Actual365Fixed(), recovery, 1e-10, PricingModel.ISDA
        )
        engine = _isda_engine(h, recovery, discount)

        conventional_trade = (
            MakeCreditDefaultSwap(termination_date=term_date, running_spread=0.01)
            .with_nominal(10_000_000.0)
            .with_pricing_engine(engine)
            .build()
        )
        fair_upfront = conventional_trade.fair_upfront()
        _close(conventional_trade.notional() * fair_upfront, markit_value, tol)
        _check_trade(conventional_trade, h, expected)

        for side in (ProtectionSide.Buyer, ProtectionSide.Seller):
            trade = (
                MakeCreditDefaultSwap(termination_date=term_date, running_spread=0.01)
                .with_nominal(10_000_000.0)
                .with_upfront_rate(fair_upfront)
                .with_side(side)
                .with_pricing_engine(engine)
                .build()
            )
            assert abs(trade.npv()) < tol


@pytest.mark.parametrize(
    ("trade_date", "expected_accrual"),
    [
        ((18, Month.March, 2009), 24166.67),
        ((19, Month.March, 2009), 0.00),
        ((20, Month.March, 2009), 277.78),
        ((23, Month.March, 2009), 1111.11),
        ((19, Month.June, 2009), 25555.56),
        ((20, Month.June, 2009), 25833.33),
        ((21, Month.June, 2009), 0.00),
        ((22, Month.June, 2009), 277.78),
        ((18, Month.June, 2014), 25277.78),
        ((19, Month.June, 2014), 25555.56),
    ],
)
def test_accrual_rebate_amounts(
    trade_date: tuple[int, Month, int], expected_accrual: float
) -> None:
    ObservableSettings().evaluation_date = _date(*trade_date)
    cds = (
        MakeCreditDefaultSwap(
            termination_date=_date(20, Month.June, 2014), running_spread=0.0100
        )
        .with_nominal(10_000_000.0)
        .build()
    )
    rebate = cds.accrual_rebate()
    assert rebate is not None
    assert __import__('tolspy3').under((expected_accrual), (rebate.amount()), (0.01), True, 'pquantlib/tests/instruments/test_credit_default_swap_suite.py:429')


def test_isda_calculator_reconcile_single_quote() -> None:
    trade_date = _date(26, Month.July, 2021)
    ObservableSettings().evaluation_date = trade_date
    discount = _isda_curve_2021()
    _check_curve(discount, "curve_2021")

    maturity = _date(20, Month.June, 2026)
    nominal, markit_value, expected_accrual, tol = 1e6, -16070.7, 1000.0, 1.0e-3
    quoted_trade = (
        MakeCreditDefaultSwap(termination_date=maturity, running_spread=0.006713)
        .with_nominal(nominal)
        .build()
    )
    h = quoted_trade.implied_hazard_rate(
        0.0, discount, Actual365Fixed(), 0.4, 1e-10, PricingModel.ISDA
    )
    conventional_trade = (
        MakeCreditDefaultSwap(termination_date=maturity, running_spread=0.01)
        .with_nominal(nominal)
        .with_pricing_engine(_isda_engine(h, 0.4, discount))
        .build()
    )
    _check_trade(conventional_trade, h, _REF["single_quote"])

    npv = conventional_trade.npv()
    calculated_upfront = conventional_trade.notional() * conventional_trade.fair_upfront()
    df = calculated_upfront / npv  # the discount to cash settlement
    derived_accrual = df * (
        npv - conventional_trade.default_leg_npv() - conventional_trade.coupon_leg_npv()
    )
    rebate = conventional_trade.accrual_rebate()
    assert rebate is not None
    _close(npv, markit_value, tol)
    _close(calculated_upfront, df * markit_value, tol)
    _close(derived_accrual, expected_accrual, tol)
    _close(rebate.amount(), expected_accrual, tol)
    assert rebate.date() == WeekendsOnly().advance(trade_date, 3, TimeUnit.Days)


def test_isda_calculator_reconcile_single_with_issue_date_in_the_past() -> None:
    ObservableSettings().evaluation_date = _date(26, Month.July, 2021)
    # Not an IMM date, but the settlement date is in the past, so the accrual rebate
    # is not part of the NPV.
    trade_date = _date(20, Month.July, 2019)
    discount = _isda_curve_2021()
    maturity = _date(20, Month.June, 2026)
    quoted_trade = (
        MakeCreditDefaultSwap(termination_date=maturity, running_spread=0.006713)
        .with_nominal(1e6)
        .build()
    )
    h = quoted_trade.implied_hazard_rate(
        0.0, discount, Actual365Fixed(), 0.4, 1e-10, PricingModel.ISDA
    )
    conventional_trade = (
        MakeCreditDefaultSwap(termination_date=maturity, running_spread=0.01)
        .with_nominal(1e6)
        .with_pricing_engine(_isda_engine(h, 0.4, discount))
        .with_trade_date(trade_date)
        .build()
    )
    _check_trade(conventional_trade, h, _REF["issue_date_in_the_past"])

    npv = conventional_trade.npv()
    calculated_accrual = (
        npv - conventional_trade.default_leg_npv() - conventional_trade.coupon_leg_npv()
    )
    _close(npv, -17070.77, 1.0e-3)
    assert calculated_accrual == 0.0


def _make() -> MakeCreditDefaultSwap:
    return MakeCreditDefaultSwap(tenor=_years(5), running_spread=0.01)


def _coupon(cds: CreditDefaultSwap, i: int) -> FixedRateCoupon:
    cf = cds.coupons()[i]
    assert isinstance(cf, FixedRateCoupon)
    return cf


def test_default_conventions() -> None:
    today = _date(6, Month.March, 2026)  # a Friday
    ObservableSettings().evaluation_date = today

    cds = _make().build()
    assert cds.running_spread() == 0.01
    assert cds.notional() == 1.0
    assert cds.upfront() == 0.0
    assert cds.trade_date() == today
    assert cds.cash_settlement_days() == 3
    assert cds.upfront_payment().date() == today + 5  # 3 cash settlement days, a weekend
    assert cds.protection_start_date() == today
    assert cds.protection_end_date() == cds_maturity(today, _years(5), DateGeneration.CDS)
    assert len(cds.coupons()) == 21
    assert cds.settles_accrual() is True
    assert cds.pays_at_default_time() is True
    assert cds.rebates_accrual() is True
    assert _coupon(cds, 0).day_counter().name() == "Actual/360"
    assert _coupon(cds, -1).day_counter().name() == "Actual/360 (inc)"

    term_date = cds_maturity(today, _years(3), DateGeneration.CDS2015)
    cds = MakeCreditDefaultSwap(termination_date=term_date, running_spread=0.01).build()
    assert cds.protection_end_date() == term_date

    term_date = cds_maturity(today - 4, _years(10), DateGeneration.CDS2015)
    schedule = Schedule.from_rule(
        today - 4, term_date, Period(3, TimeUnit.Months), WeekendsOnly(), _FOLLOWING,
        BusinessDayConvention.Unadjusted, DateGeneration.CDS2015, False,
    )
    cds = MakeCreditDefaultSwap(schedule=schedule, running_spread=0.01).build()
    assert cds.protection_start_date() == schedule.front()
    assert cds.protection_end_date() == schedule.back()


def test_default_conventions_overridden() -> None:
    today = _date(6, Month.March, 2026)
    ObservableSettings().evaluation_date = today

    cds = _make().with_nominal(10000.0).with_upfront_rate(0.02).build()
    assert cds.notional() == 10000.0
    assert _coupon(cds, 0).nominal() == 10000.0
    assert cds.upfront() == 0.02
    assert cds.upfront_payment().amount() == 200.0

    cds = _make().with_cash_settlement_days(2).build()
    assert cds.cash_settlement_days() == 2
    assert cds.upfront_payment().date() == today + 4

    cds = _make().with_cash_settlement_days(2).with_upfront_date(today + 7).build()
    assert cds.cash_settlement_days() == 2
    assert cds.upfront_payment().date() == today + 7

    assert _make().with_protection_start(today + 2).build().protection_start_date() == today + 2
    assert len(_make().with_coupon_tenor(Period(6, TimeUnit.Months)).build().coupons()) == 11

    cds = _make().with_trade_date(today + 3).build()
    assert cds.trade_date() == today + 3
    assert cds.cash_settlement_days() == 3
    assert cds.upfront_payment().date() == today + 6
    assert cds.protection_start_date() == today + 3

    assert _make().settle_accrual(False).build().settles_accrual() is False
    assert _make().pay_at_default_time(False).build().pays_at_default_time() is False
    assert _make().rebate_accrual(False).build().rebates_accrual() is False

    cds = _make().with_day_counter(Actual365Fixed()).build()
    assert _coupon(cds, 0).day_counter().name() == "Actual/365 (Fixed)"
    assert _coupon(cds, -1).day_counter().name() == "Actual/360 (inc)"

    cds = _make().with_last_period_day_counter(Actual365Fixed()).build()
    assert _coupon(cds, 0).day_counter().name() == "Actual/360"
    assert _coupon(cds, -1).day_counter().name() == "Actual/365 (Fixed)"
