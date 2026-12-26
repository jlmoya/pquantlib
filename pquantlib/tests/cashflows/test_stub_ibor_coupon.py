"""Ibor coupons of irregular periods, which fix on a selection of indices.

# C++ parity: test-suite/cashflows.cpp:624-918 (v1.44.1) for the first tests.

Reference: migration-harness/references/java/cashflows/stub/ibor/coupon.json
Probe:     migration-harness/cpp/probes/java/cashflows/stub_ibor_coupon_probe.cpp
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, cast

import pytest

from pquantlib.cashflows.cash_flow import CashFlow
from pquantlib.cashflows.coupon import Coupon
from pquantlib.cashflows.coupon_pricer import BlackIborCouponPricer
from pquantlib.cashflows.ibor_coupon import IborCoupon, IborLeg
from pquantlib.cashflows.stub_ibor_coupon import StubIborCoupon, StubIndexSelection
from pquantlib.currencies.america import USDCurrency
from pquantlib.currencies.currency import Currency
from pquantlib.currencies.europe import EURCurrency
from pquantlib.currencies.oceania import NZDCurrency
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.ibor.bkbm import Bkbm1M, Bkbm2M, Bkbm3M, Bkbm6M
from pquantlib.indexes.ibor.euribor import Euribor
from pquantlib.indexes.ibor_index import IborIndex
from pquantlib.indexes.index_manager import IndexManager
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.termstructures.relinkable_yield_term_structure import RelinkableYieldTermStructure
from pquantlib.termstructures.volatility.optionlet.constant_optionlet_vol import ConstantOptionletVolatility
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing import tolerance
from pquantlib.testing.reference_reader import load
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendar import Calendar
from pquantlib.time.calendars.bespoke_calendar import BespokeCalendar
from pquantlib.time.calendars.new_zealand import NewZealand
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.calendars.weekends_only import WeekendsOnly
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.month import Month
from pquantlib.time.period import Period, short_period
from pquantlib.time.schedule import MakeSchedule, Schedule
from pquantlib.time.time_unit import TimeUnit
from pquantlib.time.weekday import Weekday

_CASES: dict[str, Any] = {c["name"]: c for c in load("java/cashflows/stub/ibor/coupon")["cases"]}
_MODIFIED_FOLLOWING = BusinessDayConvention.ModifiedFollowing
_CLOSEST = StubIndexSelection.Convention.ClosestIndex
_INTERPOLATED = StubIndexSelection.Convention.Interpolated


def _months(n: int) -> Period:
    return Period(n, TimeUnit.Months)


# --- the tests of C++ ---------------------------------------------------------


def _at(day: int, month: Month, year: int = 2026) -> Date:
    today = Date.from_ymd(day, month, year)
    ObservableSettings().evaluation_date = today
    return today


def _flat(today: Date, rate: float) -> FlatForward:
    return FlatForward.from_rate(today, rate, Actual365Fixed())


def _irregular(
    dates: Sequence[Date], calendar: Calendar, is_regular: Sequence[bool], rule: DateGeneration
) -> Schedule:
    return Schedule(
        dates, calendar=calendar, convention=_MODIFIED_FOLLOWING, tenor=_months(3), rule=rule, end_of_month=True,
        is_regular=is_regular,
    )


def _leg(schedule: Schedule, index: IborIndex, selection: StubIndexSelection | None) -> list[CashFlow]:
    builder = IborLeg(schedule, index).with_notionals(1.0).with_indexed_coupons(True)
    if selection is not None:
        builder.with_stub_index_selection(selection)
    return builder.build()


def _stub(flow: CashFlow) -> StubIborCoupon:
    assert isinstance(flow, StubIborCoupon)
    return flow


def _between(coupon: StubIborCoupon, shorter: IborIndex, longer: IborIndex) -> float:
    """The fixings of two indices, interpolated in days at the end of the coupon."""
    start, fixing_date = coupon.accrual_start_date(), coupon.fixing_date()
    short_maturity, long_maturity = shorter.maturity_date(start), longer.maturity_date(start)
    weight = (coupon.accrual_end_date() - short_maturity) / (long_maturity - short_maturity)
    short_rate, long_rate = shorter.fixing(fixing_date), longer.fixing(fixing_date)
    return short_rate + (long_rate - short_rate) * weight


def test_interpolated_ibor_stub_coupon() -> None:
    today = _at(27, Month.May)
    calendar = NewZealand()

    def bkbm(tenor: int, rate: float) -> IborIndex:
        return IborIndex(
            "Bkbm", _months(tenor), 0, NZDCurrency(), calendar, _MODIFIED_FOLLOWING, False, Actual365Fixed(),
            _flat(today, rate),
        )

    bkbm2m, bkbm3m = bkbm(2, 0.02), bkbm(3, 0.04)
    start = Date.from_ymd(29, Month.May, 2026)
    schedule = (
        MakeSchedule()
        .from_date(start)
        .to(Date.from_ymd(28, Month.February, 2027))
        .with_tenor(_months(3))
        .with_calendar(calendar)
        .with_convention(_MODIFIED_FOLLOWING)
        .backwards()
        .build()
    )
    assert not schedule.is_regular_at(1)
    assert schedule[1] == Date.from_ymd(28, Month.August, 2026)

    convention = StubIndexSelection(_INTERPOLATED, [bkbm2m, bkbm3m])
    leg = _leg(schedule, bkbm3m, convention)
    coupon = _stub(leg[0])
    assert not isinstance(leg[1], StubIborCoupon)
    assert coupon.stub_index_selection() is convention

    assert bkbm2m.maturity_date(start) == Date.from_ymd(29, Month.July, 2026)
    assert bkbm3m.maturity_date(start) == Date.from_ymd(31, Month.August, 2026)
    assert abs(coupon.index_fixing() - _between(coupon, bkbm2m, bkbm3m)) < 1e-14

    closest = _stub(_leg(schedule, bkbm3m, StubIndexSelection(_CLOSEST, [bkbm2m, bkbm3m]))[0])
    assert abs(closest.index_fixing() - bkbm3m.fixing(coupon.fixing_date())) < 1e-14

    with pytest.raises(LibraryException):
        IborLeg(schedule, bkbm3m).with_notionals(1.0).with_indexed_coupons(False).with_stub_index_selection(
            convention
        ).build()
    with pytest.raises(LibraryException):
        _leg(schedule, bkbm3m, StubIndexSelection(_INTERPOLATED, [bkbm2m, bkbm3m, bkbm3m]))

    assert StubIndexSelection().empty()
    assert not isinstance(_leg(schedule, bkbm3m, StubIndexSelection())[0], StubIborCoupon)

    with pytest.raises(LibraryException):
        StubIndexSelection(_INTERPOLATED, [])
    with pytest.raises(LibraryException):
        StubIndexSelection(_INTERPOLATED, [bkbm2m, None])


def test_ibor_stub_interpolation_endpoints_and_regular_schedule() -> None:
    today = _at(27, Month.May)
    bkbm2m, bkbm3m = Bkbm2M(_flat(today, 0.02)), Bkbm3M(_flat(today, 0.04))
    start = Date.from_ymd(29, Month.May, 2026)
    convention = StubIndexSelection(_INTERPOLATED, [bkbm2m, bkbm3m])

    for endpoint in (bkbm2m, bkbm3m):
        end = endpoint.maturity_date(start)
        schedule = _irregular([start, end], endpoint.fixing_calendar(), [False], DateGeneration.Backward)
        coupon = _stub(_leg(schedule, bkbm3m, convention)[0])
        assert abs(coupon.index_fixing() - endpoint.fixing(coupon.fixing_date())) < 1e-14

    end = bkbm3m.maturity_date(start)
    regular = _irregular([start, end], bkbm3m.fixing_calendar(), [True], DateGeneration.Backward)
    default, configured = _leg(regular, bkbm3m, None)[0], _leg(regular, bkbm3m, convention)[0]
    assert not isinstance(configured, StubIborCoupon)
    assert isinstance(default, IborCoupon)
    assert isinstance(configured, IborCoupon)
    assert abs(default.rate() - configured.rate()) < 1e-14


def test_final_and_long_ibor_stub_coupons() -> None:
    today = _at(27, Month.May)
    calendar = NewZealand()
    bkbm1m, bkbm3m, bkbm6m = Bkbm1M(_flat(today, 0.01)), Bkbm3M(_flat(today, 0.03)), Bkbm6M(_flat(today, 0.06))
    start, end = Date.from_ymd(29, Month.May, 2026), Date.from_ymd(30, Month.October, 2026)

    final = _irregular(
        [start, Date.from_ymd(31, Month.August, 2026), end], calendar, [True, False], DateGeneration.Forward
    )
    leg = _leg(final, bkbm3m, StubIndexSelection(_INTERPOLATED, [bkbm1m, bkbm3m]))
    assert not isinstance(leg[0], StubIborCoupon)
    coupon = _stub(leg[-1])
    assert abs(coupon.index_fixing() - _between(coupon, bkbm1m, bkbm3m)) < 1e-14

    long = _irregular([start, end], calendar, [False], DateGeneration.Backward)
    coupon = _stub(_leg(long, bkbm3m, StubIndexSelection(_INTERPOLATED, [bkbm3m, bkbm6m]))[0])
    assert abs(coupon.index_fixing() - _between(coupon, bkbm3m, bkbm6m)) < 1e-14


class _Flag:
    up = False

    def update(self) -> None:
        self.up = True


def test_ibor_stub_coupon_historical_fixings_and_relinking() -> None:
    fixing_date = Date.from_ymd(29, Month.May, 2026)
    start, end = fixing_date, Date.from_ymd(28, Month.August, 2026)
    two_month_curve = RelinkableYieldTermStructure(_flat(fixing_date, 0.02))
    three_month_curve = RelinkableYieldTermStructure(_flat(fixing_date, 0.04))
    bkbm2m, bkbm3m = Bkbm2M(two_month_curve), Bkbm3M(three_month_curve)
    schedule = _irregular([start, end], bkbm3m.fixing_calendar(), [False], DateGeneration.Backward)
    coupon = _stub(_leg(schedule, bkbm3m, StubIndexSelection(_INTERPOLATED, [bkbm2m, bkbm3m]))[0])

    _at(27, Month.May)
    initial_rate = coupon.rate()
    flag = _Flag()
    coupon.register_with(flag)
    two_month_curve.link_to(_flat(fixing_date, 0.03))
    assert flag.up
    assert abs(coupon.rate() - initial_rate) > 1e-6

    _at(1, Month.June)
    bkbm2m.add_fixing(fixing_date, 0.05)
    bkbm3m.add_fixing(fixing_date, 0.08)
    short_maturity, long_maturity = bkbm2m.maturity_date(start), bkbm3m.maturity_date(start)
    weight = (end - short_maturity) / (long_maturity - short_maturity)
    assert abs(coupon.index_fixing() - (0.05 + (0.08 - 0.05) * weight)) < 1e-14


def test_ibor_stub_coupon_has_fixed_uses_selected_indices() -> None:
    fixing_date = _at(29, Month.May)
    start, end = fixing_date, Date.from_ymd(28, Month.August, 2026)
    bkbm2m, bkbm3m = Bkbm2M(_flat(fixing_date, 0.02)), Bkbm3M(_flat(fixing_date, 0.04))
    schedule = _irregular([start, end], bkbm3m.fixing_calendar(), [False], DateGeneration.Backward)
    coupon = _stub(_leg(schedule, bkbm3m, StubIndexSelection(_INTERPOLATED, [bkbm2m, bkbm3m]))[0])
    assert coupon.fixing_date() == fixing_date
    assert not coupon.has_fixed()

    # the fixing of the index of the leg is not enough: that of two months is still missing
    bkbm3m.add_fixing(fixing_date, 0.08)
    assert not coupon.has_fixed()
    bkbm2m.add_fixing(fixing_date, 0.05)
    assert coupon.has_fixed()

    short_maturity, long_maturity = bkbm2m.maturity_date(start), bkbm3m.maturity_date(start)
    weight = (end - short_maturity) / (long_maturity - short_maturity)
    assert abs(coupon.index_fixing() - (0.05 + (0.08 - 0.05) * weight)) < 1e-14


# --- compared with C++ --------------------------------------------------------

_TODAY = Date.from_ymd(16, Month.September, 2015)
_START = Date.from_ymd(30, Month.October, 2015)
_END = Date.from_ymd(20, Month.January, 2016)


class _Euribor:
    def __init__(self) -> None:
        ObservableSettings().evaluation_date = _TODAY
        self.m1, self.m2, self.m3, self.m6 = (
            Euribor(_months(n), _flat(_TODAY, rate)) for n, rate in ((1, 0.01), (2, 0.015), (3, 0.02), (6, 0.03))
        )
        self.all = [self.m3, self.m1, self.m6, self.m2]


def _coupon(selection: StubIndexSelection, start: Date, end: Date, fixing_days: int = 2) -> StubIborCoupon:
    coupon = StubIborCoupon(end, 100.0, start, end, fixing_days, selection, 1.5, 0.001)
    coupon.set_pricer(BlackIborCouponPricer(use_indexed_coupons=True))
    return coupon


def _described(coupon: StubIborCoupon) -> dict[str, Any]:
    index = coupon.ibor_index()
    assert isinstance(index, StubIborCoupon.WeightedIndex)
    return {
        "components": [{"index": i.name(), "weight": weight} for i, weight in index.components()],
        "name": index.name(),
        "family": index.family_name(),
        "tenor": short_period(index.tenor()),
        "fixingDate": coupon.fixing_date().serial,
        "valueDate": coupon.fixing_value_date().serial,
        "maturityDate": coupon.fixing_maturity_date().serial,
        "endDate": coupon.fixing_end_date().serial,
        "spanningTime": coupon.spanning_time(),
        "hasFixed": coupon.has_fixed(),
        "indexFixing": coupon.index_fixing(),
        "rate": coupon.rate(),
        "amount": coupon.amount(),
    }


def _same(actual: Any, expected: Any, where: str = "") -> None:
    if isinstance(expected, dict):
        values = cast("dict[str, Any]", expected)
        assert actual.keys() == values.keys()
        for key, value in values.items():
            _same(actual[key], value, f"{where}/{key}")
    elif isinstance(expected, list):
        items = cast("list[Any]", expected)
        assert len(actual) == len(items), where
        for i, item in enumerate(items):
            _same(actual[i], item, f"{where}[{i}]")
    elif isinstance(expected, float):
        tolerance.tight(actual, expected, reason=where)
    else:
        assert actual == expected, where


@pytest.mark.parametrize("name", [n for n in _CASES if n.startswith("coupon: ")])
def test_a_coupon_fixes_on_the_indices_that_cpp_selects(name: str) -> None:
    case = _CASES[name]
    selection = StubIndexSelection(_CLOSEST if case["inputs"]["closest"] else _INTERPOLATED, _Euribor().all)
    end, expected = Date(case["inputs"]["end"]), case["expected"]
    if isinstance(expected, str):
        with pytest.raises(LibraryException) as refused:
            _coupon(selection, _START, end)
        assert str(refused.value) == expected
    else:
        _same(_described(_coupon(selection, _START, end)), expected)


def test_a_tie_goes_to_the_shorter_index() -> None:
    euribor = _Euribor()
    coupon = _coupon(
        StubIndexSelection(_CLOSEST, [euribor.m3, euribor.m1]), _START, Date.from_ymd(30, Month.December, 2015)
    )
    _same(_described(coupon), _CASES["tie"]["expected"])


def test_the_pricer_does_not_make_it_a_par_coupon() -> None:
    coupon = _coupon(StubIndexSelection(_INTERPOLATED, _Euribor().all), _START, _END)
    coupon.set_pricer(BlackIborCouponPricer(use_indexed_coupons=False))
    _same(_described(coupon), _CASES["par pricer"]["expected"])

    vol = ConstantOptionletVolatility(
        volatility=0.2, reference_date=_TODAY, calendar=TARGET(),
        business_day_convention=BusinessDayConvention.Following, day_counter=Actual365Fixed(),
    )
    pricer, expected = BlackIborCouponPricer(vol), _CASES["optionlets"]["expected"]
    pricer.initialize(coupon)
    tolerance.tight(pricer.caplet_rate(0.02), expected["capletRate"])
    tolerance.tight(pricer.floorlet_rate(0.02), expected["floorletRate"])
    with pytest.raises(LibraryException) as refused:
        pricer.swaplet_price()
    assert str(refused.value) == expected["swapletPrice"]


@pytest.mark.parametrize(
    ("name", "first_gearing"), [("leg", 1.1), ("leg that starts with a fixed coupon", 0.0)]
)
def test_a_leg_matches_cpp(name: str, first_gearing: float) -> None:
    euribor = _Euribor()
    dates = [
        _START, Date.from_ymd(14, Month.December, 2015), Date.from_ymd(14, Month.March, 2016),
        Date.from_ymd(14, Month.June, 2016), Date.from_ymd(22, Month.July, 2016),
    ]
    schedule = Schedule(
        dates, calendar=TARGET(), convention=_MODIFIED_FOLLOWING, termination_date_convention=_MODIFIED_FOLLOWING,
        tenor=_months(3), rule=DateGeneration.Backward, end_of_month=False, is_regular=[False, True, True, False],
    )
    leg = (
        IborLeg(schedule, euribor.m3)
        .with_notionals([100.0, 90.0, 80.0, 70.0])
        .with_gearings([first_gearing, 1.2, 1.3, 1.4])
        .with_spreads([0.001, 0.002, 0.003, 0.004])
        .with_payment_day_counter(Actual365Fixed())
        .with_payment_lag(2)
        .with_payment_calendar(TARGET())
        .with_ex_coupon_period(Period(5, TimeUnit.Days), TARGET(), BusinessDayConvention.Preceding)
        .with_indexed_coupons()
        .with_stub_index_selection(StubIndexSelection(_INTERPOLATED, [euribor.m1, euribor.m2, euribor.m3]))
        .build()
    )
    rows: list[dict[str, Any]] = []
    for coupon in leg:
        assert isinstance(coupon, Coupon)
        rows.append({
            "stub": isinstance(coupon, StubIborCoupon),
            "index": coupon.ibor_index().name() if isinstance(coupon, IborCoupon) else "none",
            "date": coupon.date().serial,
            "nominal": coupon.nominal(),
            "accrualStart": coupon.accrual_start_date().serial,
            "accrualEnd": coupon.accrual_end_date().serial,
            "referenceStart": coupon.reference_period_start().serial,
            "referenceEnd": coupon.reference_period_end().serial,
            "exCouponDate": coupon.ex_coupon_date().serial,
            "dayCounter": coupon.day_counter().name(),
            "rate": coupon.rate(),
            "amount": coupon.amount(),
        })
    _same(rows, _CASES[name]["expected"])


def test_the_weighted_index_takes_its_fixings_from_its_components() -> None:
    euribor, yesterday = _Euribor(), _TODAY - 1
    index = StubIborCoupon.WeightedIndex([(euribor.m1, 0.25), (euribor.m3, 0.75)])
    euribor.m1.add_fixing(yesterday, 0.04)
    missing = index.past_fixing(yesterday) is None
    euribor.m3.add_fixing(yesterday, 0.06)
    past, forecast = index.fixing(yesterday), index.fixing(_TODAY)
    euribor.m1.add_fixing(_TODAY, 0.05)
    _same(
        {
            "missing": missing,
            "past": past,
            "forecast": forecast,
            "oneToday": index.fixing(_TODAY),
            "name": index.name(),
            "maturityDate": index.maturity_date(_START).serial,
            "nativeFixings": index.allows_native_fixings(),
        },
        _CASES["weighted index"]["expected"],
    )


def _custom(
    fixing_days: int = 2,
    currency: Currency | None = None,
    calendar: Calendar | None = None,
    day_counter: DayCounter | None = None,
) -> IborIndex:
    return IborIndex(
        "Other", _months(1), fixing_days, currency or EURCurrency(), calendar or TARGET(), _MODIFIED_FOLLOWING,
        False, day_counter or Actual360(), _flat(_TODAY, 0.01),
    )


def test_rejected_weighted_index_leaves_no_observers_with_traceback_held() -> None:
    first, second = _Euribor().m3, _custom(fixing_days=0)
    sources = (first, second, ObservableSettings(), IndexManager().notifier("Weighted3M Actual/360"))
    before = [source.observers() for source in sources]

    with pytest.raises(LibraryException) as refused:
        StubIborCoupon.WeightedIndex([(first, 0.5), (second, 0.5)])

    assert str(refused.value) == _CASES["refused: weighted index with other fixing days"]["expected"]
    assert refused.value.__traceback__ is not None
    assert [source.observers() for source in sources] == before


def _two_calendars() -> StubIndexSelection:
    calendar = BespokeCalendar("other")
    calendar.add_weekend(Weekday.Saturday)
    calendar.add_weekend(Weekday.Sunday)
    calendar.add_holiday(Date.from_ymd(28, Month.October, 2015))
    second = IborIndex(
        "Second", _months(3), 3, EURCurrency(), WeekendsOnly(), _MODIFIED_FOLLOWING, False, Actual360(),
        _flat(_TODAY, 0.01),
    )
    return StubIndexSelection(_CLOSEST, [_custom(calendar=calendar), second])


@pytest.mark.parametrize("name", ["coupon without a gearing", "fixing date by another calendar"])
def test_rejected_stub_detaches_only_its_own_observers_with_traceback_held(name: str) -> None:
    if name == "coupon without a gearing":
        euribor = _Euribor()
        selection = StubIndexSelection(_INTERPOLATED, [euribor.m1, euribor.m3])
        live = StubIborCoupon(_END, 100.0, _START, _END, 2, selection)
        gearing, spread = 0.0, 0.0
    else:
        selection = _two_calendars()
        second = selection.indices()[1]
        live = StubIborCoupon(_END, 100.0, _START, _END, 3, StubIndexSelection(_CLOSEST, [second]))
        gearing, spread = 1.5, 0.001

    # The live coupon shares components and both history notifiers with the rejected one.
    index = live.ibor_index()
    assert isinstance(index, StubIborCoupon.WeightedIndex)
    sources = (
        *selection.indices(), ObservableSettings(), IndexManager().notifier("Weighted3M Actual/360"),
        IndexManager().notifier(index.name()), index,
    )
    before = [source.observers() for source in sources]

    with pytest.raises(LibraryException) as refused:
        StubIborCoupon(_END, 100.0, _START, _END, 2, selection, gearing, spread)

    assert str(refused.value) == _CASES["refused: " + name]["expected"]
    assert refused.value.__traceback__ is not None
    assert [source.observers() for source in sources] == before


def _refused() -> dict[str, Callable[[], object]]:
    euribor = _Euribor()
    m1, m3 = euribor.m1, euribor.m3
    both = StubIndexSelection(_INTERPOLATED, [m1, m3])
    irregular = Schedule(
        [_START, _END], calendar=TARGET(), convention=_MODIFIED_FOLLOWING,
        termination_date_convention=_MODIFIED_FOLLOWING, tenor=_months(3), rule=DateGeneration.Backward,
        end_of_month=False, is_regular=[False],
    )

    def interpolated(*indices: IborIndex | None) -> StubIndexSelection:
        return StubIndexSelection(_INTERPOLATED, indices)

    def weighted(*indices: IborIndex) -> StubIborCoupon.WeightedIndex:
        return StubIborCoupon.WeightedIndex([(index, 0.5) for index in indices])

    def leg(schedule: Schedule = irregular) -> IborLeg:
        return IborLeg(schedule, m3).with_notionals(100.0).with_stub_index_selection(both)

    def today_enforced() -> float:
        ObservableSettings().enforces_todays_historic_fixings = True
        return weighted(m1, m3).fixing(_TODAY)

    return {
        "selection without indices": interpolated,
        "selection with a null index": lambda: interpolated(m1, None),
        "coupon with an empty selection": lambda: _coupon(StubIndexSelection(), _START, _END),
        "coupon in arrears": lambda: StubIborCoupon(_END, 100.0, _START, _END, 2, both, is_in_arrears=True),
        "coupon that starts on a holiday": lambda: _coupon(both, _START + 1, _END),
        "coupon with other fixing days": lambda: _coupon(both, _START, _END, 1),
        "coupon without a gearing": lambda: StubIborCoupon(_END, 100.0, _START, _END, 2, both, 0.0),
        "duplicate maturities": lambda: _coupon(interpolated(m1, m3, m1), _START, _END),
        "duplicate maturities, closest": lambda: _coupon(
            StubIndexSelection(_CLOSEST, [m1, m3, m1]), _START, _END
        ),
        "end before the maturities": lambda: _coupon(both, _START, _START + 7),
        "end after the maturities": lambda: _coupon(both, _START, Date.from_ymd(29, Month.April, 2016)),
        "fixing date by another calendar": lambda: _coupon(_two_calendars(), _START, _END),
        "weighted index without components": weighted,
        "weighted index with other fixing days": lambda: weighted(m3, _custom(fixing_days=0)),
        "weighted index with another calendar": lambda: weighted(m3, _custom(calendar=NullCalendar())),
        "weighted index with another day counter": lambda: weighted(m3, _custom(day_counter=Actual365Fixed())),
        "weighted index with another currency": lambda: weighted(m3, _custom(currency=USDCurrency())),
        "clone": lambda: weighted(m1, m3).clone(_flat(_TODAY, 0.01)),
        "fixing of a weighted index": lambda: weighted(m1, m3).add_fixing(_TODAY, 0.01),
        "missing fixing": lambda: weighted(m1, m3).fixing(_TODAY - 1),
        "missing component fixing today": today_enforced,
        "leg with caps": lambda: leg().with_caps(0.03).with_indexed_coupons().build(),
        "leg with floors": lambda: leg().with_floors(0.03).with_indexed_coupons().build(),
        "leg in arrears": lambda: leg().in_arrears().with_indexed_coupons().build(),
        "leg with par coupons": lambda: leg().with_at_par_coupons().build(),
        "leg with the default coupons": lambda: leg().build(),
        "leg with a list of dates": lambda: leg(Schedule([_START, _END])).with_indexed_coupons().build(),
        "leg with caps and an empty selection": lambda: leg()
        .with_caps(0.03)
        .with_stub_index_selection(StubIndexSelection())
        .build(),
    }


@pytest.mark.parametrize("name", [n.removeprefix("refused: ") for n in _CASES if n.startswith("refused: ")])
def test_refuses_what_cpp_refuses(name: str) -> None:
    message, call = _CASES["refused: " + name]["expected"], _refused()[name]
    if message == "none":
        call()
        return
    with pytest.raises(LibraryException) as refused:
        call()
    assert str(refused.value) == message
