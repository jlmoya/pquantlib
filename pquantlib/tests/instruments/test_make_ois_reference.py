"""Every setter of MakeOIS, compared with C++: schedules, payment dates, the rate chosen and the results.

C++ probe: migration-harness/cpp/probes/java/instruments/make_ois_probe.cpp.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from pquantlib.cashflows.cash_flow import CashFlow
from pquantlib.cashflows.rate_averaging import RateAveraging
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.ibor.corra import Corra
from pquantlib.indexes.ibor.eonia import Eonia
from pquantlib.indexes.ibor.estr import Estr
from pquantlib.indexes.ibor.euribor import Euribor3M
from pquantlib.indexes.ibor.sofr import Sofr
from pquantlib.indexes.ibor.sonia import Sonia
from pquantlib.instruments.make_multiple_resets_swap import MakeMultipleResetsSwap
from pquantlib.instruments.make_ois import MakeOIS, make_ois
from pquantlib.instruments.make_vanilla_swap import MakeVanillaSwap
from pquantlib.instruments.swap import SwapType
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.swap.discounting_swap_engine import DiscountingSwapEngine
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing import tolerance
from pquantlib.testing.reference_reader import load
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendar import EmptyCalendar
from pquantlib.time.calendars.united_kingdom import UnitedKingdom
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit

_CASES: list[dict[str, Any]] = load("java/instruments/make/ois")["cases"]
_INDEXES = {"Sofr": Sofr, "Sonia": Sonia, "Corra": Corra, "Eonia": Eonia, "Estr": Estr}
_BIMONTHLY = Frequency.Bimonthly
_PRECEDING = BusinessDayConvention.Preceding
_UNADJUSTED = BusinessDayConvention.Unadjusted


class _Market:
    """What the setters of a case are given: the two curves, and the dates that belong to its evaluation date."""

    def __init__(self, today: Date) -> None:
        def date(day: int, month: Month, year: int) -> Date:
            return Date.from_ymd(day, month, year)

        self.forward = FlatForward.from_rate(today, 0.035, Actual365Fixed())
        self.discount = FlatForward.from_rate(today, 0.020, Actual365Fixed())
        if today == date(17, Month.April, 2025):
            self.effective = date(5, Month.May, 2025)
            self.termination = date(18, Month.November, 2026)
            self.weekend = date(19, Month.September, 2026)
        else:
            self.effective = date(31, Month.October, 2025)
            self.termination = date(30, Month.April, 2027)
            self.weekend = date(31, Month.January, 2027)

    def engine(self) -> DiscountingSwapEngine:
        return DiscountingSwapEngine(self.discount)


def _lagged(make: MakeOIS) -> MakeOIS:
    return make.with_payment_frequency(_BIMONTHLY).with_payment_lag(3)


def _coupon_today(make: MakeOIS) -> MakeOIS:
    make.with_effective_date(Date.from_ymd(20, Month.March, 2025))
    make.with_termination_date(Date.from_ymd(20, Month.November, 2025))
    return make.with_payment_frequency(Frequency.Monthly)


_Setter = Callable[[MakeOIS, _Market], object]
_METHODS: dict[str, _Setter] = {
    "receiveFixed": lambda m, _: m.receive_fixed(),
    "receiveFixed false": lambda m, _: m.with_type(SwapType.Receiver).receive_fixed(False),
    "withType": lambda m, _: m.with_type(SwapType.Receiver),
    "withNominal": lambda m, _: m.with_nominal(250.0),
    "withSettlementDays 0": lambda m, _: m.with_settlement_days(0),
    "withSettlementDays 5": lambda m, _: m.with_settlement_days(5),
    "withEffectiveDate": lambda m, s: m.with_effective_date(s.effective),
    "withTerminationDate": lambda m, s: m.with_termination_date(s.termination),
    "withTerminationDate taken back": lambda m, s: m.with_termination_date(s.termination).with_termination_date(Date()),
    "both dates": lambda m, s: m.with_effective_date(s.effective).with_termination_date(s.termination),
    "settlement days and effective date": lambda m, s: m.with_settlement_days(2).with_effective_date(s.effective),
    "effective date taken back": lambda m, s: (
        m.with_effective_date(s.effective).with_settlement_days(3).with_effective_date(Date())
    ),
    "withRule": lambda m, _: m.with_rule(DateGeneration.Forward),
    "withRule Zero": lambda m, _: m.with_rule(DateGeneration.Zero),
    "withFixedLegRule": lambda m, _: m.with_fixed_leg_rule(DateGeneration.Forward),
    "withFixedLegRule Zero": lambda m, _: m.with_fixed_leg_rule(DateGeneration.Zero),
    "withOvernightLegRule": lambda m, _: m.with_overnight_leg_rule(DateGeneration.Forward),
    "withOvernightLegRule Zero": lambda m, _: m.with_overnight_leg_rule(DateGeneration.Zero),
    "withPaymentFrequency": lambda m, _: m.with_payment_frequency(Frequency.Quarterly),
    "withPaymentFrequency EveryFourthWeek": lambda m, _: m.with_payment_frequency(Frequency.EveryFourthWeek),
    "withPaymentFrequency Once": lambda m, _: m.with_payment_frequency(Frequency.Once),
    "withFixedLegPaymentFrequency": lambda m, _: m.with_fixed_leg_payment_frequency(Frequency.Semiannual),
    "withFixedLegPaymentFrequency Once": lambda m, _: m.with_fixed_leg_payment_frequency(Frequency.Once),
    "withOvernightLegPaymentFrequency": lambda m, _: m.with_overnight_leg_payment_frequency(Frequency.Quarterly),
    "withPaymentAdjustment": lambda m, s: (
        m.with_termination_date(s.weekend)
        .with_termination_date_convention(_UNADJUSTED)
        .with_payment_adjustment(_UNADJUSTED)
    ),
    "withPaymentLag": lambda m, _: m.with_payment_lag(2),
    "withPaymentCalendar": lambda m, _: _lagged(m).with_payment_calendar(UnitedKingdom()),
    "withCalendar": lambda m, _: _lagged(m).with_calendar(UnitedKingdom()),
    "withFixedLegCalendar": lambda m, _: _lagged(m).with_fixed_leg_calendar(UnitedKingdom()),
    "withOvernightLegCalendar": lambda m, _: _lagged(m).with_overnight_leg_calendar(UnitedKingdom()),
    "withConvention": lambda m, _: m.with_payment_frequency(_BIMONTHLY).with_convention(_PRECEDING),
    "withFixedLegConvention": lambda m, _: m.with_payment_frequency(_BIMONTHLY).with_fixed_leg_convention(_PRECEDING),
    "withOvernightLegConvention": lambda m, _: (
        m.with_payment_frequency(_BIMONTHLY).with_overnight_leg_convention(_PRECEDING)
    ),
    "withTerminationDateConvention": lambda m, s: (
        m.with_termination_date(s.weekend).with_termination_date_convention(_PRECEDING)
    ),
    "withFixedLegTerminationDateConvention": lambda m, s: (
        m.with_termination_date(s.weekend).with_fixed_leg_termination_date_convention(_UNADJUSTED)
    ),
    "withOvernightLegTerminationDateConvention": lambda m, s: (
        m.with_termination_date(s.weekend).with_overnight_leg_termination_date_convention(_UNADJUSTED)
    ),
    "withEndOfMonth": lambda m, _: m.with_payment_frequency(_BIMONTHLY).with_end_of_month(),
    "withEndOfMonth false": lambda m, _: m.with_payment_frequency(_BIMONTHLY).with_end_of_month(False),
    "withFixedLegEndOfMonth": lambda m, _: m.with_payment_frequency(_BIMONTHLY).with_fixed_leg_end_of_month(),
    "withOvernightLegEndOfMonth": lambda m, _: m.with_payment_frequency(_BIMONTHLY).with_overnight_leg_end_of_month(),
    "withMaturityEndOfMonth": lambda m, _: m.with_maturity_end_of_month(),
    "withMaturityEndOfMonth false": lambda m, _: m.with_end_of_month(True).with_maturity_end_of_month(False),
    "withFixedLegDayCount": lambda m, _: m.with_fixed_leg_day_count(Thirty360(Convention.BondBasis)),
    "withOvernightLegSpread": lambda m, _: m.with_overnight_leg_spread(0.0015),
    "withDiscountingTermStructure": lambda m, s: m.with_discounting_term_structure(s.discount),
    "withPricingEngine": lambda m, s: m.with_pricing_engine(s.engine()),
    "engine after curve": lambda m, s: m.with_discounting_term_structure(s.forward).with_pricing_engine(s.engine()),
    "curve after engine": lambda m, s: m.with_pricing_engine(s.engine()).with_discounting_term_structure(s.forward),
    "withTelescopicValueDates": lambda m, _: m.with_telescopic_value_dates(True),
    "withAveragingMethod": lambda m, _: m.with_averaging_method(RateAveraging.Simple),
    "withLookbackDays": lambda m, _: m.with_lookback_days(2),
    "withLockoutDays": lambda m, _: m.with_lookback_days(2).with_lockout_days(2),
    "withObservationShift": lambda m, _: m.with_lookback_days(2).with_observation_shift(),
    "withFixedRate": lambda m, _: m.with_fixed_rate(0.025),
    "withForwardStart": lambda m, _: m.with_forward_start(Period(121, TimeUnit.Days)),
    "withForwardStart, backward": lambda m, _: (
        m.with_fixed_rate(0.03).with_forward_start(Period(-33, TimeUnit.Days))
    ),
    "withSettlementCalendar": lambda m, _: m.with_settlement_days(3).with_settlement_calendar(UnitedKingdom()),
    "withRoundingPrecision": lambda m, _: m.with_rounding_precision(4),
    "withRoundingPrecision 0": lambda m, _: m.with_rounding_precision(0),
    "withRoundingPrecision 16": lambda m, _: m.with_rounding_precision(16),
    "withRoundingPrecision 17": lambda m, _: m.with_rounding_precision(17),
    "withRoundingPrecision negative": lambda m, _: m.with_rounding_precision(-1),
    "withRoundingPrecision taken back": lambda m, _: m.with_rounding_precision(4).with_rounding_precision(None),
    "coupon today": lambda m, _: _coupon_today(m),
    "coupon today, withDiscountingTermStructure": lambda m, s: (
        _coupon_today(m).with_discounting_term_structure(s.discount)
    ),
    "coupon today, withPricingEngine": lambda m, s: _coupon_today(m).with_pricing_engine(s.engine()),
}
for _days, _forward in ((days, forward) for days in (0, 1, 2) for forward in (0, 9, -2)):
    _name = f"withSettlementDays {_days}, forward start {_forward}"
    _METHODS[_name] = lambda m, _, days=_days: m.with_settlement_days(days)
    _METHODS[f"{_name}, withSettlementCalendar"] = lambda m, _, days=_days: (
        m.with_settlement_days(days).with_settlement_calendar(UnitedKingdom())
    )
# these differ in the arguments of the constructor only
_PLAIN = {
    "defaults",
    "withTenor",
    "fixed rate",
    "fixed rate, forward start",
    "forward start",
    "backward start",
}


def _make(case: dict[str, Any]) -> MakeOIS:
    inputs = case["inputs"]
    if not inputs:
        ObservableSettings().evaluation_date = Date.from_ymd(17, Month.April, 2025)
        return MakeOIS(Period(1, TimeUnit.Years), Sofr(), 0.03 if case["name"] == "no curve/fixed rate" else None)
    today = Date(inputs["evaluation"])
    ObservableSettings().evaluation_date = today
    market = _Market(today)
    method = inputs["method"]
    if method.startswith("coupon today"):
        # a coupon is paid today: the engines MakeOIS makes leave it out whatever the settings say
        ObservableSettings().include_reference_date_events = True
        d = Date.from_ymd(20, Month.March, 2025)
        while d < today:
            if Sofr().is_valid_fixing_date(d):
                Sofr().add_fixing(d, 0.04)
            d = d + 1
    make = MakeOIS(
        Period(inputs["tenor_months"], TimeUnit.Months),
        _INDEXES[inputs["index"]](market.forward),
        inputs.get("rate"),
        Period(inputs["forward_days"], TimeUnit.Days),
    )
    if method not in _PLAIN:
        _METHODS[method](make, market)
    return make


def _value(f: Callable[[], float]) -> float | str:
    try:
        return f()
    except LibraryException:
        return "not available"


def _dates(schedule: Schedule) -> list[int]:
    return [d.serial_number() for d in schedule.dates]


def _payments(leg: list[CashFlow]) -> list[int]:
    return [cf.date().serial_number() for cf in leg]


@pytest.mark.parametrize("case", _CASES, ids=lambda c: c["name"])
def test_matches_cpp(case: dict[str, Any]) -> None:
    expected = case["expected"]
    make = _make(case)
    if "error" in expected:
        with pytest.raises(LibraryException) as error:
            make.build()
        assert str(error.value) == expected["error"]
        return
    swap = make.build()
    actual: dict[str, Any] = {
        "type": swap.swap_type().name,
        "nominal": swap.nominal(),
        "fixed_rate": swap.fixed_rate(),
        "spread": swap.spread(),
        "start": swap.start_date().serial_number(),
        "maturity": swap.maturity_date().serial_number(),
        "fixed_dates": _dates(swap.fixed_schedule()),
        "overnight_dates": _dates(swap.overnight_schedule()),
        "fixed_payments": _payments(swap.fixed_leg()),
        "overnight_payments": _payments(swap.overnight_leg()),
        "npv": _value(swap.npv),
        "fixed_npv": _value(swap.fixed_leg_npv),
        "overnight_npv": _value(swap.overnight_leg_npv),
        "fixed_bps": _value(swap.fixed_leg_bps),
        "overnight_bps": _value(swap.overnight_leg_bps),
        "fair_rate": _value(swap.fair_rate),
    }
    assert set(actual) == set(expected)
    for key, value in expected.items():
        if isinstance(value, float) and not isinstance(actual[key], str):
            tolerance.tight(actual[key], value, reason=key)
        else:
            assert actual[key] == value, key


def test_the_keywords_are_the_setters() -> None:
    today = Date.from_ymd(3, Month.May, 2025)
    ObservableSettings().evaluation_date = today
    index = Sofr(FlatForward.from_rate(today, 0.035, Actual365Fixed()))
    tenor = Period(1, TimeUnit.Years)
    swap = make_ois(
        tenor, index, settlement_days=1, settlement_calendar=UnitedKingdom(), rounding_precision=4, evaluation_date=today
    )
    same = (
        MakeOIS(tenor, index)
        .with_settlement_days(1)
        .with_settlement_calendar(UnitedKingdom())
        .with_rounding_precision(4)
        .build()
    )
    assert swap.start_date() == same.start_date() == Date.from_ymd(6, Month.May, 2025)
    assert swap.rounding_precision() == same.rounding_precision() == 4
    assert swap.fixed_rate() == same.fixed_rate()


def test_an_empty_settlement_calendar_is_none() -> None:
    ObservableSettings().evaluation_date = Date.from_ymd(3, Month.May, 2025)
    make = MakeOIS(Period(1, TimeUnit.Years), Sofr(), 0.03).with_settlement_calendar(EmptyCalendar())
    assert make.build().start_date() == MakeOIS(Period(1, TimeUnit.Years), Sofr(), 0.03).build().start_date()


def test_every_method_is_used() -> None:
    used = {c["inputs"]["method"] for c in _CASES if c["inputs"]}
    assert used == set(_METHODS) | _PLAIN


def test_the_other_builders_without_the_termination_date_taken_back() -> None:
    """C++ probe: migration-harness/cpp/probes/v143_inst_notermination/probe.cpp."""
    ObservableSettings().evaluation_date = Date.from_ymd(17, Month.April, 2025)
    end = Date.from_ymd(17, Month.April, 2027)
    tenor = Period(2, TimeUnit.Years)
    builders = {
        "vanilla": MakeVanillaSwap(tenor, Euribor3M(), 0.03),
        "multiple_resets": MakeMultipleResetsSwap(tenor, Euribor3M(), 2).with_fixed_rate(0.03),
    }
    for name, message in load("v143/inst/notermination").items():
        make = builders[name].with_termination_date(end).with_termination_date(Date())
        with pytest.raises(LibraryException) as error:
            make.build()
        assert str(error.value) == message
