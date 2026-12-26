"""Cases of the C++ test suite for overnight-indexed swaps.

# C++ parity: test-suite/overnightindexedswap.cpp (v1.44.1).
"""

from __future__ import annotations

import pytest

from pquantlib.cashflows.coupon import Coupon
from pquantlib.cashflows.overnight_indexed_coupon import OvernightIndexedCoupon
from pquantlib.cashflows.rate_averaging import RateAveraging
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.ibor.aonia import Aonia
from pquantlib.indexes.ibor.corra import Corra
from pquantlib.indexes.ibor.destr import Destr
from pquantlib.indexes.ibor.eonia import Eonia
from pquantlib.indexes.ibor.estr import Estr
from pquantlib.indexes.ibor.fed_funds import FedFunds
from pquantlib.indexes.ibor.kofr import Kofr
from pquantlib.indexes.ibor.nzocr import Nzocr
from pquantlib.indexes.ibor.saron import Saron
from pquantlib.indexes.ibor.sofr import Sofr
from pquantlib.indexes.ibor.sonia import Sonia
from pquantlib.indexes.ibor.swestr import Swestr
from pquantlib.indexes.ibor.tonar import Tonar
from pquantlib.instruments.make_ois import MakeOIS
from pquantlib.instruments.nonstandard_swap import NonstandardSwap
from pquantlib.instruments.overnight_indexed_swap import OvernightIndexedSwap
from pquantlib.instruments.swap import SwapType
from pquantlib.math.rounding import ClosestRounding
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.swap.discounting_swap_engine import DiscountingSwapEngine
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendar import EmptyCalendar
from pquantlib.time.calendars.joint_calendar import JointCalendar
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.calendars.united_states import UnitedStates
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit

_NOMINAL = 100.0


class _CommonVars:
    """# C++ parity: ``CommonVars`` (overnightindexedswap.cpp:131-217)."""

    def __init__(self) -> None:
        self.today = Date.from_ymd(5, Month.February, 2009)
        ObservableSettings().evaluation_date = self.today
        self.curve = FlatForward.from_rate(self.today, 0.05, Actual365Fixed())
        self.index = Estr(self.curve)
        self.settlement = self.index.fixing_calendar().advance(self.today, 2, TimeUnit.Days)

    def make_swap(self, rate: float | None, rounding_precision: int | None) -> OvernightIndexedSwap:
        return (
            MakeOIS(Period(2, TimeUnit.Years), self.index)
            .with_fixed_rate(rate)
            .with_effective_date(self.settlement)
            .with_overnight_leg_spread(0.0)
            .with_nominal(_NOMINAL)
            .with_payment_lag(0)
            .with_discounting_term_structure(self.curve)
            .with_telescopic_value_dates(False)
            .with_averaging_method(RateAveraging.Compound)
            .with_rounding_precision(rounding_precision)
            .build()
        )


def test_make_ois_default_settlement_days() -> None:
    today = Date.from_ymd(12, Month.May, 2025)
    ObservableSettings().evaluation_date = today
    tenor = Period(6, TimeUnit.Months)
    indexes = [
        Sonia(),
        Corra(),
        Eonia(),
        Estr(),
        FedFunds(),
        Sofr(),
        Aonia(),
        Tonar(),
        Saron(),
        Nzocr(),
        Destr(),
        Swestr(),
        Kofr(),
    ]
    for index in indexes:
        days = 0 if isinstance(index, Sonia) else 1 if isinstance(index, Corra) else 2
        assert MakeOIS(tenor, index).with_fixed_rate(0.01).build().start_date() == today + days, index.name()

    for index in indexes:
        days = 2 if isinstance(index, Corra) else 1
        swap = MakeOIS(tenor, index).with_fixed_rate(0.01).with_settlement_days(days).build()
        assert swap.start_date() == today + days, index.name()

    # a Saturday
    ObservableSettings().evaluation_date = Date.from_ymd(10, Month.May, 2025)
    for index, day in ((Sonia(), 12), (Corra(), 12), (Eonia(), 13)):
        swap = MakeOIS(tenor, index).with_fixed_rate(0.01).build()
        assert swap.start_date() == Date.from_ymd(day, Month.May, 2025), index.name()


def test_settlement_days_effective_date_conflict() -> None:
    v = _CommonVars()
    effective_date = Date.from_ymd(9, Month.February, 2009)

    def make() -> MakeOIS:
        return MakeOIS(Period(5, TimeUnit.Years), v.index).with_fixed_rate(0.03)

    for conflict in (
        make().with_settlement_days(2).with_effective_date(effective_date),
        make().with_effective_date(effective_date).with_settlement_days(2),
    ):
        with pytest.raises(LibraryException, match="cannot set both"):
            conflict.build()

    assert make().with_settlement_days(2).build().start_date() != Date()
    assert make().with_effective_date(effective_date).build().start_date() == effective_date
    assert make().build().start_date() != Date()


def test_rounding_precision() -> None:
    v = _CommonVars()
    precision = 6
    fixed_rate = 0.03
    plain_swap = v.make_swap(fixed_rate, None)
    rounded_swap = v.make_swap(fixed_rate, precision)
    assert rounded_swap.rounding_precision() == precision
    assert plain_swap.rounding_precision() is None

    round_ = ClosestRounding(precision)
    changed = False
    for rounded, plain in zip(rounded_swap.overnight_leg(), plain_swap.overnight_leg(), strict=True):
        assert isinstance(rounded, Coupon)
        assert isinstance(plain, Coupon)
        # the rate itself is not rounded, the amount is that of the rounded rate
        assert __import__('tolspy3').under((rounded.rate()), (plain.rate()), (1.0e-15), False, 'pquantlib/tests/instruments/test_overnight_indexed_swap_cpp.py:147')
        expected = rounded.nominal() * round_(rounded.rate()) * rounded.accrual_period()
        assert __import__('tolspy3').under((rounded.amount()), (expected), (1.0e-10), False, 'pquantlib/tests/instruments/test_overnight_indexed_swap_cpp.py:149')
        changed = changed or rounded.amount() != plain.amount()
    assert changed

    expected_npv = sum(cf.amount() * v.curve.discount(cf.date()) for cf in rounded_swap.overnight_leg())
    assert __import__('tolspy3').under((rounded_swap.overnight_leg_npv()), (expected_npv), (1.0e-10), False, 'pquantlib/tests/instruments/test_overnight_indexed_swap_cpp.py:154')

    # the fair rate is found with the same rounded coupons
    assert abs(v.make_swap(None, precision).npv()) <= 1.0e-10

    direct = OvernightIndexedSwap(
        SwapType.Payer,
        _NOMINAL,
        rounded_swap.fixed_schedule(),
        fixed_rate,
        Actual360(),
        v.index,
        0.0,
        0,
        BusinessDayConvention.Following,
        EmptyCalendar(),
        False,
        RateAveraging.Compound,
        None,
        0,
        False,
        precision,
        overnight_schedule=rounded_swap.overnight_schedule(),
    )
    assert [cf.amount() for cf in direct.overnight_leg()] == [cf.amount() for cf in rounded_swap.overnight_leg()]


def test_spot_date_from_non_business_evaluation_date() -> None:
    # a Saturday
    today = Date.from_ymd(20, Month.June, 2026)
    ObservableSettings().evaluation_date = today
    index = Estr()
    expected = index.fixing_calendar().advance(today, 2, TimeUnit.Days)
    swap = MakeOIS(Period(1, TimeUnit.Years), index).with_fixed_rate(0.03).with_settlement_days(2).build()
    assert swap.start_date() == expected


def test_settlement_calendar() -> None:
    # the next day is a holiday in the United States and not in the TARGET calendar
    today = Date.from_ymd(2, Month.July, 2026)
    ObservableSettings().evaluation_date = today
    index = Estr()
    settlement_calendar = JointCalendar([TARGET(), UnitedStates(UnitedStates.Market.Settlement)])
    expected = settlement_calendar.advance(today, 2, TimeUnit.Days)
    swap = (
        MakeOIS(Period(1, TimeUnit.Years), index)
        .with_fixed_rate(0.03)
        .with_settlement_days(2)
        .with_settlement_calendar(settlement_calendar)
        .build()
    )
    assert swap.start_date() == expected
    assert expected != index.fixing_calendar().advance(today, 2, TimeUnit.Days)


def test_nonstandard_swap_conversion_preserves_observation_conventions() -> None:
    today = Date.from_ymd(30, Month.June, 2025)
    ObservableSettings().evaluation_date = today
    curve = FlatForward.from_rate(today, 0.03, Actual360())
    sofr = Sofr(curve)
    calendar = sofr.fixing_calendar()
    start = calendar.advance(today, 1, TimeUnit.Years)
    end = calendar.advance(start, 2, TimeUnit.Years)
    modified = BusinessDayConvention.ModifiedFollowing
    schedule = Schedule.from_rule(
        start, end, Period(6, TimeUnit.Months), calendar, modified, modified, DateGeneration.Forward, False
    )

    source = OvernightIndexedSwap(
        SwapType.Payer,
        1.0,
        schedule,
        0.03,
        Actual360(),
        sofr,
        0.0,
        2,
        BusinessDayConvention.Following,
        calendar,
        True,
        RateAveraging.Compound,
        5,
        2,
        True,
    )
    converted = NonstandardSwap.from_swap(source)
    source_coupon, converted_coupon = source.overnight_leg()[0], converted.floating_leg()[0]
    assert isinstance(source_coupon, OvernightIndexedCoupon)
    assert isinstance(converted_coupon, OvernightIndexedCoupon)
    assert converted_coupon.fixing_days() == source_coupon.fixing_days()
    assert converted_coupon.lockout_days() == source_coupon.lockout_days()
    assert converted_coupon.apply_observation_shift() == source_coupon.apply_observation_shift()
    assert converted_coupon.value_dates() == source_coupon.value_dates()
    assert converted_coupon.fixing_dates() == source_coupon.fixing_dates()

    simple_source = OvernightIndexedSwap(
        SwapType.Payer,
        1.0,
        schedule,
        0.03,
        Actual360(),
        sofr,
        0.0,
        2,
        BusinessDayConvention.Following,
        calendar,
        False,
        RateAveraging.Simple,
    )
    simple_converted = NonstandardSwap.from_swap(simple_source)
    simple_converted_coupon = simple_converted.floating_leg()[0]
    assert isinstance(simple_converted_coupon, OvernightIndexedCoupon)
    assert simple_converted_coupon.averaging_method() == RateAveraging.Simple

    engine = DiscountingSwapEngine(curve)
    for swap in (source, converted, simple_source, simple_converted):
        swap.set_pricing_engine(engine)
    assert __import__('tolspy3').under((converted.npv()), (source.npv()), (1.0e-12), False, 'pquantlib/tests/instruments/test_overnight_indexed_swap_cpp.py:271')
    assert __import__('tolspy3').under((simple_converted.npv()), (simple_source.npv()), (1.0e-12), False, 'pquantlib/tests/instruments/test_overnight_indexed_swap_cpp.py:272')
