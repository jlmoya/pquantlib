"""Bonds with an ex-coupon period, caps, floors, a payment lag or another first day counter.

Reference: ``migration-harness/cpp/probes/java/instruments/bond_features_probe.cpp``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from typing import Any, cast

import pytest

from pquantlib.cashflows.coupon_pricer import BlackIborCouponPricer, set_coupon_pricer
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.exceptions import LibraryException
from pquantlib.exercise import EuropeanExercise
from pquantlib.indexes.ibor.euribor import Euribor
from pquantlib.indexes.inflation.cpi import InterpolationType
from pquantlib.indexes.inflation.uk_rpi import UKRPI
from pquantlib.instruments.bond import Bond
from pquantlib.instruments.bonds.amortizing_fixed_rate_bond import (
    AmortizingFixedRateBond,
    sinking_notionals,
    sinking_schedule,
)
from pquantlib.instruments.bonds.amortizing_floating_rate_bond import AmortizingFloatingRateBond
from pquantlib.instruments.bonds.convertible_bonds import (
    ConvertibleFixedCouponBond,
    ConvertibleFloatingRateBond,
    ConvertibleZeroCouponBond,
)
from pquantlib.instruments.bonds.cpi_bond import CPIBond
from pquantlib.instruments.bonds.fixed_rate_bond import FixedRateBond
from pquantlib.instruments.bonds.floating_rate_bond import FloatingRateBond
from pquantlib.instruments.callable_bond import CallableBondArguments, CallableFixedRateBond
from pquantlib.instruments.cat_bond import FloatingCatBond
from pquantlib.instruments.risky_notional import DigitalNotionalRisk, NoOffset
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.bond.discounting_bond_engine import DiscountingBondEngine
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.optionlet.constant_optionlet_vol import (
    ConstantOptionletVolatility,
)
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.reference_reader import load
from pquantlib.testing.tolerance import tight
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendar import Calendar
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit

_CASES: dict[str, Any] = {
    c["name"]: c["expected"] for c in load("java/instruments/bond/features")["cases"]
}
_TODAY = Date.from_ymd(16, Month.September, 2015)
_DC, _ACT360 = Actual365Fixed(), Actual360()
_THIRTY = Thirty360(Convention.BondBasis)
_TARGET, _NULL = TARGET(), NullCalendar()
_FOLLOWING = BusinessDayConvention.Following
_MODIFIED = BusinessDayConvention.ModifiedFollowing
_PRECEDING = BusinessDayConvention.Preceding
_UNADJUSTED = BusinessDayConvention.Unadjusted
_NOTIONALS = [100.0, 100.0, 70.0, 70.0, 30.0]
_REDEMPTIONS = [100.0, 101.0, 102.0]


def _days(n: int) -> Period:
    return Period(n, TimeUnit.Days)


def _schedule(
    start: Date,
    end: Date,
    convention: BusinessDayConvention = _UNADJUSTED,
    end_of_month: bool = False,
) -> Schedule:
    return Schedule.from_rule(
        start,
        end,
        Period(6, TimeUnit.Months),
        _TARGET,
        convention,
        _UNADJUSTED,
        DateGeneration.Backward,
        end_of_month,
    )


_START, _END = Date.from_ymd(20, Month.November, 2015), Date.from_ymd(7, Month.October, 2018)
_SCHEDULE = _schedule(_START, _END)
_MONTH_ENDS = _schedule(
    Date.from_ymd(30, Month.November, 2015),
    Date.from_ymd(30, Month.November, 2017),
    end_of_month=True,
)
_ADJUSTED = _schedule(Date.from_ymd(7, Month.October, 2015), _END, _FOLLOWING)


@pytest.fixture(autouse=True)
def _evaluation_date() -> Iterator[None]:  # pyright: ignore[reportUnusedFunction]
    settings = ObservableSettings()
    before = settings.evaluation_date
    settings.evaluation_date = _TODAY
    yield
    settings.evaluation_date = before


@pytest.fixture
def quote() -> SimpleQuote:
    return SimpleQuote(0.03)


@pytest.fixture
def curve(quote: SimpleQuote) -> FlatForward:
    return FlatForward(_TODAY, quote, _DC)


@pytest.fixture
def index(curve: FlatForward) -> Euribor:
    return Euribor.six_months(curve)


def _pricer(volatility: float) -> BlackIborCouponPricer:
    return BlackIborCouponPricer(
        ConstantOptionletVolatility(
            business_day_convention=_FOLLOWING,
            volatility=volatility,
            calendar=_NULL,
            day_counter=_DC,
            settlement_days=0,
        )
    )


def _priced(bond: Bond) -> Bond:
    set_coupon_pricer(bond.cashflows(), _pricer(0.20))
    return bond


def _serial(date: Date) -> int:
    return 0 if date == Date() else date.serial_number()


def _flows(bond: Bond) -> list[list[float]]:
    return [
        [f.date().serial_number(), f.amount(), _serial(f.ex_coupon_date())]
        for f in bond.cashflows()
    ]


def _ex_dates(bond: Bond) -> list[list[float]]:
    return [[f.date().serial_number(), _serial(f.ex_coupon_date())] for f in bond.cashflows()]


def _around(bond: Bond, curve: FlatForward) -> list[float]:
    """Values, and accrued amounts around the first date without the coupon."""
    bond.set_pricing_engine(DiscountingBondEngine(curve))
    first = Date.from_ymd(1, Month.March, 2016)
    accrued = [bond.accrued_amount(first + day) for day in range(28, 38)]
    return [bond.npv(), bond.settlement_value(), *accrued]


def _check(name: str, f: Callable[[], Sequence[Any]]) -> None:
    expected = _CASES[name]
    if isinstance(expected, str):
        with pytest.raises(LibraryException) as refusal:
            f()
        assert str(refusal.value) == expected
        return
    actual = f()
    assert len(actual) == len(expected)
    for a, e in zip(actual, expected, strict=True):
        for x, y in zip(_as_row(a), _as_row(e), strict=True):
            tight(x, y)


def _as_row(item: Any) -> Sequence[float]:
    return cast("list[float]", item) if isinstance(item, list) else [item]


# --- fixed rate ------------------------------------------------------------------


def _fixed(
    schedule: Schedule = _SCHEDULE,
    period: Period | None = None,
    calendar: Calendar | None = None,
    convention: BusinessDayConvention = _UNADJUSTED,
    end_of_month: bool = False,
    first: DayCounter | None = None,
) -> FixedRateBond:
    return FixedRateBond(
        2,
        100.0,
        schedule,
        [0.03, 0.04],
        _THIRTY,
        _FOLLOWING,
        101.0,
        None,
        None,
        period,
        calendar,
        convention,
        end_of_month,
        first,
    )


_MONTH = Period(1, TimeUnit.Months)


@pytest.mark.parametrize(
    ("name", "bond"),
    [
        ("plain", _fixed),
        ("first day counter", lambda: _fixed(first=_ACT360)),
        ("ex-coupon", lambda: _fixed(period=_days(7), calendar=_TARGET)),
        (
            "ex-coupon, a month and its end",
            lambda: _fixed(_MONTH_ENDS, _MONTH, _TARGET, _PRECEDING, end_of_month=True),
        ),
        (
            "ex-coupon, a month and its end, unadjusted",
            lambda: _fixed(_MONTH_ENDS, _MONTH, _TARGET, _UNADJUSTED, end_of_month=True),
        ),
        ("ex-coupon without a calendar", lambda: _fixed(period=_days(7))),
        (
            "ex-coupon in weeks without a calendar",
            lambda: _fixed(period=Period(1, TimeUnit.Weeks)),
        ),
        ("ex-coupon of no days", lambda: _fixed(period=_days(0))),
    ],
)
def test_fixed_rate_bond(name: str, bond: Callable[[], Bond]) -> None:
    _check(f"fixed: {name}", lambda: _flows(bond()))


def test_fixed_rate_bond_values(curve: FlatForward) -> None:
    _check("fixed: ex-coupon, values", lambda: _around(_fixed(period=_days(7), calendar=_NULL), curve))


def test_amortizing_fixed_rate_bond() -> None:
    _check(
        "amortizing fixed: plain",
        lambda: _flows(AmortizingFixedRateBond(2, _NOTIONALS, _SCHEDULE, [0.03, 0.04], _THIRTY)),
    )
    _check(
        "amortizing fixed: all",
        lambda: _flows(
            AmortizingFixedRateBond(
                2,
                _NOTIONALS,
                _SCHEDULE,
                [0.03, 0.04],
                _THIRTY,
                _MODIFIED,
                None,
                _days(5),
                _TARGET,
                _UNADJUSTED,
                False,
                _REDEMPTIONS,
                3,
            )
        ),
    )
    _check(
        "amortizing fixed: ex-coupon without a calendar",
        lambda: _flows(
            AmortizingFixedRateBond(
                2, _NOTIONALS, _SCHEDULE, [0.03], _THIRTY, _FOLLOWING, None, _days(5)
            )
        ),
    )


# --- floating rate ---------------------------------------------------------------


def _floating(
    index: Euribor,
    caps: Sequence[float] | None = None,
    floors: Sequence[float] | None = None,
    period: Period | None = None,
    calendar: Calendar | None = None,
) -> FloatingRateBond:
    return FloatingRateBond(
        2,
        100.0,
        _SCHEDULE,
        index,
        _ACT360,
        _MODIFIED,
        2,
        [1.0, 0.9],
        [0.0, 0.001],
        caps,
        floors,
        False,
        100.0,
        None,
        period,
        calendar,
    )


def test_floating_rate_bond(curve: FlatForward, index: Euribor) -> None:
    week = _days(7)
    _check("floating: plain", lambda: _flows(_floating(index)))
    _check("floating: caps", lambda: _flows(_priced(_floating(index, [0.031]))))
    _check("floating: floors", lambda: _flows(_priced(_floating(index, None, [0.029, 0.03]))))
    _check("floating: collars", lambda: _flows(_priced(_floating(index, [0.033, 0.034], [0.025]))))
    _check("floating: caps without a pricer", lambda: _flows(_floating(index, [0.031])))
    _check("floating: ex-coupon", lambda: _flows(_floating(index, period=week, calendar=_NULL)))
    _check("floating: ex-coupon without a calendar", lambda: _flows(_floating(index, period=week)))
    _check(
        "floating: ex-coupon, values",
        lambda: _around(_floating(index, period=week, calendar=_NULL), curve),
    )


def test_amortizing_floating_rate_bond(index: Euribor) -> None:
    _check(
        "amortizing floating: ex-coupon without a calendar",
        lambda: _flows(
            AmortizingFloatingRateBond(
                2,
                _NOTIONALS,
                _SCHEDULE,
                index,
                _ACT360,
                _MODIFIED,
                2,
                ex_coupon_period=_days(5),
                redemptions=_REDEMPTIONS,
                payment_lag=3,
            )
        ),
    )


# --- inflation -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "period", "calendar"),
    [
        ("plain", None, None),
        ("ex-coupon", _days(7), _NULL),
        ("ex-coupon without a calendar", _days(7), None),
    ],
)
def test_inflation_bond(name: str, period: Period | None, calendar: Calendar | None) -> None:
    _check(
        f"inflation: {name}",
        lambda: _ex_dates(
            CPIBond(
                2,
                100.0,
                250.0,
                Period(3, TimeUnit.Months),
                UKRPI(),
                InterpolationType.Flat,
                _SCHEDULE,
                [0.01],
                _DC,
                ex_coupon_period=period,
                ex_coupon_calendar=calendar,
            )
        ),
    )


# --- convertible and callable ----------------------------------------------------


def _convertible(
    schedule: Schedule, period: Period | None = None, calendar: Calendar | None = None
) -> ConvertibleFixedCouponBond:
    return ConvertibleFixedCouponBond(
        EuropeanExercise(_END),
        1.2,
        [],
        None,
        2,
        [0.03, 0.04],
        _THIRTY,
        schedule,
        105.0,
        period,
        calendar,
    )


@pytest.mark.parametrize(
    ("name", "bond"),
    [
        ("plain", lambda: _convertible(_SCHEDULE)),
        ("payment on a Monday", lambda: _convertible(_ADJUSTED)),
        ("ex-coupon", lambda: _convertible(_SCHEDULE, _days(7), _NULL)),
        ("ex-coupon without a calendar", lambda: _convertible(_SCHEDULE, _days(7))),
    ],
)
def test_convertible_fixed_coupon_bond(name: str, bond: Callable[[], Bond]) -> None:
    _check(f"convertible fixed: {name}", lambda: _flows(bond()))


def test_other_convertible_bonds(index: Euribor) -> None:
    exercise = EuropeanExercise(_END)
    _check(
        "convertible floating: ex-coupon without a calendar",
        lambda: _flows(
            ConvertibleFloatingRateBond(
                exercise,
                1.2,
                [],
                None,
                2,
                index,
                2,
                [0.001],
                _ACT360,
                _SCHEDULE,
                105.0,
                _days(7),
            )
        ),
    )
    _check(
        "convertible zero: payment on a Sunday",
        lambda: _flows(
            ConvertibleZeroCouponBond(exercise, 1.2, [], None, 2, _THIRTY, _ADJUSTED, 105.0)
        ),
    )


@pytest.mark.parametrize(
    ("name", "period", "calendar"),
    [
        ("plain", None, None),
        ("ex-coupon", _days(7), _NULL),
        ("ex-coupon without a calendar", _days(7), None),
    ],
)
def test_callable_bond(name: str, period: Period | None, calendar: Calendar | None) -> None:
    _check(
        f"callable: {name}",
        lambda: _flows(
            CallableFixedRateBond(
                2,
                100.0,
                _SCHEDULE,
                [0.03, 0.04],
                _THIRTY,
                _FOLLOWING,
                101.0,
                None,
                [],
                period,
                calendar,
            )
        ),
    )


# --- catastrophe -----------------------------------------------------------------


def _cat(
    index: Euribor, caps: Sequence[float] | None = None, floors: Sequence[float] | None = None
) -> FloatingCatBond:
    return FloatingCatBond(
        2,
        100.0,
        _SCHEDULE,
        index,
        _ACT360,
        DigitalNotionalRisk(NoOffset(), 1.0e9),
        _MODIFIED,
        2,
        [1.0],
        [0.05],
        caps,
        floors,
    )


def _cat_from_dates(
    index: Euribor,
    caps: Sequence[float],
    floors: Sequence[float],
    stub: Date | None,
    rule: DateGeneration,
) -> FloatingCatBond:
    return FloatingCatBond.from_dates(
        2,
        100.0,
        _START,
        _END,
        Frequency.Semiannual,
        _TARGET,
        index,
        _ACT360,
        DigitalNotionalRisk(NoOffset(), 1.0e9),
        _FOLLOWING,
        _MODIFIED,
        2,
        [1.0],
        [0.05],
        caps,
        floors,
        False,
        100.0,
        None,
        stub,
        rule,
    )


def test_cat_bond(index: Euribor) -> None:
    _check("cat: plain", lambda: _flows(_cat(index)))
    _check("cat: caps", lambda: _flows(_priced(_cat(index, [0.081]))))
    _check("cat: caps without a pricer", lambda: _flows(_cat(index, [0.081])))
    _check(
        "cat: collars from dates",
        lambda: _flows(
            _priced(_cat_from_dates(index, [0.083], [0.075], None, DateGeneration.Backward))
        ),
    )


@pytest.mark.parametrize("rule", list(DateGeneration))
def test_cat_bond_rules(index: Euribor, rule: DateGeneration) -> None:
    stub: Date | None = Date.from_ymd(9, Month.March, 2016)
    if rule == DateGeneration.Backward:
        stub = Date.from_ymd(9, Month.March, 2018)
    elif rule == DateGeneration.Twentieth:
        stub = None
    _check(
        f"cat: rule {int(rule)}", lambda: _flows(_cat_from_dates(index, [], [], stub, rule))
    )


# --- which changes a bond hears of -------------------------------------------------


class _Flag:
    def __init__(self) -> None:
        self.up = False

    def update(self) -> None:
        self.up = True


@pytest.mark.parametrize("name", ["floating", "amortizing floating", "a bond of flows"])
def test_changes(name: str, quote: SimpleQuote, curve: FlatForward, index: Euribor) -> None:
    bond: Bond
    if name == "amortizing floating":
        bond = AmortizingFloatingRateBond(
            2, _NOTIONALS, _SCHEDULE, index, _ACT360, _MODIFIED, 2, caps=[0.031]
        )
    else:
        bond = FloatingRateBond(
            2, 100.0, _SCHEDULE, index, _ACT360, _MODIFIED, 2, caps=[0.031]
        )
        if name == "a bond of flows":
            bond = Bond(2, _TARGET, None, bond.cashflows()[:-1])
    bond.set_pricing_engine(DiscountingBondEngine(curve))
    set_coupon_pricer(bond.cashflows(), _pricer(0.20))
    before, unheard, stale, heard, after = _CASES[f"heard: {name}"]
    tight(bond.npv(), before)
    flag = _Flag()
    bond.register_with(flag)
    set_coupon_pricer(bond.cashflows(), _pricer(0.40))
    assert flag.up is unheard
    tight(bond.npv(), stale)
    quote.set_value(0.031)
    assert flag.up is heard
    tight(bond.npv(), after)


# --- French amortization ----------------------------------------------------------

_LENGTHS = {
    "30Y": Period(30, TimeUnit.Years),
    "5Y": Period(5, TimeUnit.Years),
    "18M": Period(18, TimeUnit.Months),
    "13M": Period(13, TimeUnit.Months),
    "52W": Period(52, TimeUnit.Weeks),
    "10W": Period(10, TimeUnit.Weeks),
    "364D": Period(364, TimeUnit.Days),
    "90D": Period(90, TimeUnit.Days),
}


@pytest.mark.parametrize("name", [n for n in _CASES if n.startswith("notionals: ") and "no " not in n])
def test_sinking_notionals(name: str) -> None:
    length, frequency = name.split()[1:]

    def summary() -> list[float]:
        n = sinking_notionals(_LENGTHS[length], Frequency(int(frequency)), 0.05, 100.0)
        return [len(n), n[0], n[1], n[len(n) // 2], n[-2]]

    _check(name, summary)


# the days of 30 years take over a minute
@pytest.mark.parametrize(
    "name", [n for n in _CASES if n.startswith("schedule: ") and n != "schedule: 30Y 365"]
)
def test_sinking_schedule(name: str) -> None:
    length, frequency = name.split()[1:]

    def summary() -> list[float]:
        s = sinking_schedule(_TODAY, _LENGTHS[length], Frequency(int(frequency)), _NULL)
        return [len(s), *(d.serial_number() for d in (s.date(0), s.date(1), s.end_date))]

    _check(name, summary)


def test_sinking_notionals_without_interest() -> None:
    _check(
        "notionals: no interest",
        lambda: sinking_notionals(Period(1, TimeUnit.Years), Frequency.Quarterly, 0.0, 100.0),
    )


@pytest.mark.parametrize("frequency", [Frequency.NoFrequency, Frequency.Once])
def test_sinking_notionals_without_periods(frequency: Frequency) -> None:
    """C++ divides by a period of no days here and has no defined result."""
    with pytest.raises(
        LibraryException, match=r"^Bond frequency is incompatible with the maturity tenor$"
    ):
        sinking_notionals(Period(5, TimeUnit.Years), frequency, 0.05, 100.0)


def test_arguments_of_a_callable_bond() -> None:
    arguments = CallableBondArguments()

    def refuses(case: str) -> None:
        with pytest.raises(LibraryException) as e:
            arguments.validate()
        assert str(e.value) == _CASES[f"callable arguments: {case}"]

    refuses("no settlement date")
    arguments.settlement_date = _TODAY
    refuses("no redemption")
    arguments.redemption = -0.5
    refuses("negative redemption")
    arguments.redemption = 100.0
    arguments.callability_dates = [_TODAY]
    refuses("callability")
    arguments.callability_prices = [100.0]
    arguments.coupon_dates = [_TODAY]
    refuses("coupons")
    arguments.coupon_amounts = [1.0]
    arguments.validate()
