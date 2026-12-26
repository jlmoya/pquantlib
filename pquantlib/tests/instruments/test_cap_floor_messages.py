"""Caps, floors and collars refuse the same things as C++, with the same words.

Reference: ``migration-harness/cpp/probes/java/instruments/cap_floor_messages_probe.cpp``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any, cast

import pytest

from pquantlib.cashflows.cash_flow import CashFlow
from pquantlib.cashflows.fixed_rate_coupon import FixedRateCoupon
from pquantlib.cashflows.ibor_leg import ibor_leg
from pquantlib.cashflows.yoy_inflation_leg import YoYInflationLeg
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.ibor.euribor import Euribor
from pquantlib.indexes.inflation.cpi import InterpolationType
from pquantlib.indexes.inflation.eu_hicp import EUHICP
from pquantlib.indexes.inflation.inflation_index import YoYInflationIndex
from pquantlib.instruments.cap_floor import CapFloor, CapFloorArguments, CapFloorType
from pquantlib.instruments.cpi_cap_floor import CPICapFloor
from pquantlib.instruments.yoy_inflation_capfloor import (
    YoYInflationCapFloor,
    YoYInflationCapFloorArguments,
    YoYInflationCapFloorType,
)
from pquantlib.interest_rate import InterestRate
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import OptionType
from pquantlib.pricingengines.pricing_engine import PricingEngineArguments
from pquantlib.termstructures.inflation.interpolated_yoy_inflation_curve import (
    InterpolatedYoYInflationCurve,
)
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.reference_reader import load
from pquantlib.testing.tolerance import tight
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendar import Calendar
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.compounding import Compounding
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit

_CASES: dict[str, Any] = {
    c["name"]: c["expected"] for c in load("java/instruments/cap/floor/messages")["cases"]
}
_TODAY = Date.from_ymd(16, Month.September, 2015)
_FOLLOWING = BusinessDayConvention.Following
_LAGS = {
    "0D": Period(0, TimeUnit.Days),
    "20D": Period(20, TimeUnit.Days),
    "2W": Period(2, TimeUnit.Weeks),
    "1M": Period(1, TimeUnit.Months),
    "40D": Period(40, TimeUnit.Days),
    "3M": Period(3, TimeUnit.Months),
    "1Y": Period(1, TimeUnit.Years),
}


@pytest.fixture(autouse=True)
def _pin_eval_date() -> Iterator[None]:  # pyright: ignore[reportUnusedFunction]
    settings = ObservableSettings()
    before = settings.evaluation_date
    settings.evaluation_date = _TODAY
    yield
    settings.evaluation_date = before


class _BareArguments(PricingEngineArguments):
    def validate(self) -> None: ...


class _Counting(CashFlow):
    """A cash flow that counts its deep updates."""

    def __init__(self) -> None:
        super().__init__()
        self.deep: int = 0

    def date(self) -> Date:
        return _TODAY + 100

    def amount(self) -> float:
        return 1.0

    def deep_update(self) -> None:
        self.deep += 1


class _Listener:
    heard = 0

    def update(self) -> None:
        self.heard += 1


def _schedule() -> Schedule:
    return Schedule.from_rule(
        Date.from_ymd(18, Month.September, 2015),
        Date.from_ymd(18, Month.September, 2017),
        Period(6, TimeUnit.Months),
        TARGET(),
        BusinessDayConvention.ModifiedFollowing,
        _FOLLOWING,
        DateGeneration.Forward,
        False,
    )


def _curve() -> FlatForward:
    return FlatForward.from_rate(_TODAY, 0.03, Actual365Fixed())


def _fixed_leg() -> list[CashFlow]:
    return [
        FixedRateCoupon(
            Date.from_ymd(18, Month.March, 2016),
            100.0,
            InterestRate(0.02, Actual360(), Compounding.Simple, Frequency.Annual),
            Date.from_ymd(17, Month.September, 2015),
            Date.from_ymd(17, Month.March, 2016),
        )
    ]


def _refused(call: Callable[[], object]) -> dict[str, str]:
    with pytest.raises(LibraryException) as error:
        call()
    return {"error": str(error.value)}


def _setup(instrument: CapFloor | YoYInflationCapFloor, arguments: PricingEngineArguments) -> dict[str, str]:
    return _refused(lambda: instrument.setup_arguments(arguments))


def _optionlet(one: CapFloor | YoYInflationCapFloor) -> list[float]:
    return [
        one.start_date().serial_number(),
        one.maturity_date().serial_number(),
        one.cap_rates()[0],
        one.floor_rates()[0],
    ]


def _caps() -> dict[str, Callable[[], Any]]:
    leg = ibor_leg(
        _schedule(),
        Euribor.six_months(_curve()),
        [100.0],
        payment_day_counter=Actual360(),
        payment_lag=3,
        fixing_days=2,
        gearings=0.5,
        spreads=0.001,
    )
    cap, floor, both = CapFloorType.Cap, CapFloorType.Floor, CapFloorType.Collar
    collar = CapFloor(both, leg, [0.04, 0.05], [0.01])
    none = CapFloor.from_strikes(cap, [], [0.01])
    other = CapFloor.from_strikes(cap, _fixed_leg(), [0.01])

    def arguments() -> dict[str, Any]:
        a = CapFloorArguments()
        collar.setup_arguments(a)
        return {
            "capRates": a.cap_rates,
            "floorRates": a.floor_rates,
            "gearings": a.gearings,
            "spreads": a.spreads,
            "forwards": a.forwards,
            "nominals": a.nominals,
        }

    def deep_update() -> list[int]:
        flow, listener = _Counting(), _Listener()
        counted = CapFloor.from_strikes(cap, [flow], [0.01])
        counted.register_with(listener)
        counted.always_forward_notifications()
        counted.deep_update()
        return [flow.deep, listener.heard]

    return {
        "no cap rates": lambda: _refused(lambda: CapFloor(cap, leg, [], [0.01])),
        "no floor rates": lambda: _refused(lambda: CapFloor(floor, leg, [0.01], [])),
        "collar without floor rates": lambda: _refused(lambda: CapFloor(both, leg, [0.01], [])),
        "no strikes": lambda: _refused(lambda: CapFloor.from_strikes(cap, leg, [])),
        "no strikes for a collar": lambda: _refused(lambda: CapFloor.from_strikes(both, leg, [])),
        "one list for a collar": lambda: _refused(lambda: CapFloor.from_strikes(both, leg, [0.01])),
        "start": lambda: collar.start_date().serial_number(),
        "maturity": lambda: collar.maturity_date().serial_number(),
        "optionlet": lambda: _optionlet(collar.optionlet(2)),
        "optionlet 5": lambda: _refused(lambda: collar.optionlet(4)),
        "optionlet 22": lambda: _refused(lambda: collar.optionlet(21)),
        "argument type": lambda: _setup(collar, _BareArguments()),
        "atm rate": lambda: collar.atm_rate(_curve()),
        "arguments": arguments,
        "start of no leg": lambda: _refused(none.start_date),
        "maturity of no leg": lambda: _refused(none.maturity_date),
        "no leg is expired": none.is_expired,
        "fixed coupon": lambda: _setup(other, CapFloorArguments()),
        "start of a fixed coupon": lambda: other.start_date().serial_number(),
        "maturity of a fixed coupon": lambda: other.maturity_date().serial_number(),
        "type": lambda: f"{cap} {floor} {both}",
        "deep update": deep_update,
    }


def _yoy_caps() -> dict[str, Callable[[], Any]]:
    curve = InterpolatedYoYInflationCurve(
        _TODAY,
        [Date.from_ymd(1, Month.June, 2015), Date.from_ymd(1, Month.June, 2020)],
        [0.02, 0.03],
        Frequency.Monthly,
        Actual365Fixed(),
    )
    index = YoYInflationIndex.from_underlying(EUHICP(), ts=curve)
    leg = (
        YoYInflationLeg(_schedule(), TARGET(), index, Period(3, TimeUnit.Months), InterpolationType.Flat)
        .with_notionals(100.0)
        .with_payment_day_counter(Actual360())
        .with_payment_adjustment(_FOLLOWING)
        .with_gearings(0.5)
        .with_spreads(0.001)
        .build()
    )
    cap, floor, both = (
        YoYInflationCapFloorType.Cap,
        YoYInflationCapFloorType.Floor,
        YoYInflationCapFloorType.Collar,
    )
    make = YoYInflationCapFloor
    collar = make(both, leg, [0.04, 0.05], [0.01])
    none = make.from_strikes(cap, [], [0.01])
    other = make.from_strikes(cap, _fixed_leg(), [0.01])

    def last_date() -> int:
        last = collar.last_yoy_inflation_coupon()
        assert last is not None
        return last.date().serial_number()

    def arguments() -> dict[str, Any]:
        a = YoYInflationCapFloorArguments()
        collar.setup_arguments(a)
        return {
            "capRates": a.cap_rates,
            "floorRates": a.floor_rates,
            "gearings": a.gearings,
            "spreads": a.spreads,
            "nominals": a.nominals,
            "accrualTimes": a.accrual_times,
            "fixingDates": [d.serial_number() for d in a.fixing_dates],
            "payDates": [d.serial_number() for d in a.pay_dates],
        }

    return {
        "no cap rates": lambda: _refused(lambda: make(cap, leg, [], [0.01])),
        "no floor rates": lambda: _refused(lambda: make(floor, leg, [0.01], [])),
        "no strikes": lambda: _refused(lambda: make.from_strikes(both, leg, [])),
        "one list for a collar": lambda: _refused(lambda: make.from_strikes(both, leg, [0.01])),
        "start": lambda: collar.start_date().serial_number(),
        "maturity": lambda: collar.maturity_date().serial_number(),
        "optionlet": lambda: _optionlet(collar.optionlet(2)),
        "last coupon": last_date,
        "optionlet 5": lambda: _refused(lambda: collar.optionlet(4)),
        "argument type": lambda: _setup(collar, _BareArguments()),
        "atm rate": lambda: collar.atm_rate(_curve()),
        "arguments": arguments,
        "start of no leg": lambda: _refused(none.start_date),
        "maturity of no leg": lambda: _refused(none.maturity_date),
        "fixed coupon": lambda: _setup(other, YoYInflationCapFloorArguments()),
        "start of a fixed coupon": lambda: other.start_date().serial_number(),
        "last coupon of a fixed leg": lambda: other.last_yoy_inflation_coupon() is None,
        "type": lambda: f"{cap} {floor} {both}",
    }


def _cpi_cap(
    lag: str,
    interpolation: InterpolationType = InterpolationType.Flat,
    *,
    index: EUHICP | None = None,
    fixing: Calendar | None = None,
    payment: Calendar | None = None,
) -> CPICapFloor:
    return CPICapFloor(
        type_=OptionType.Call,
        nominal=100.0,
        start_date=_TODAY,
        base_cpi=100.0,
        maturity=_TODAY + Period(5, TimeUnit.Years),
        fix_calendar=fixing,
        fix_convention=_FOLLOWING,
        pay_calendar=payment,
        pay_convention=_FOLLOWING,
        strike=0.02,
        inflation_index=index,
        observation_lag=_LAGS[lag],
        observation_interpolation=interpolation,
    )


def _check(actual: Any, expected: Any) -> None:
    keys: list[Any] = []
    if isinstance(expected, dict):
        keys = list(cast("dict[str, Any]", expected))
        assert set(actual) == set(keys)
    elif isinstance(expected, list):
        keys = list(range(len(cast("list[Any]", expected))))
        assert len(actual) == len(keys)
    elif isinstance(expected, float):
        tight(actual, expected)
    else:
        assert actual == expected
    for key in keys:
        _check(actual[key], cast(Any, expected)[key])


@pytest.mark.parametrize("name", [n for n in _CASES if n.startswith("cap/") and n.count("/") == 1])
def test_caps_on_rates(name: str) -> None:
    _check(_caps()[name.removeprefix("cap/")](), _CASES[name])


@pytest.mark.parametrize("name", [n for n in _CASES if n.startswith("yoy/") and n.count("/") == 1])
def test_caps_on_year_on_year_inflation(name: str) -> None:
    _check(_yoy_caps()[name.removeprefix("yoy/")](), _CASES[name])


@pytest.mark.parametrize("name", [n for n in _CASES if "/arguments/" in n])
def test_lengths_of_the_arguments(name: str) -> None:
    kind, _, wrong = name.split("/")
    if kind == "cap":
        a = CapFloorArguments()
        a.type = CapFloorType.Collar
        a.end_dates, a.forwards = [Date()] * 2, [0.0] * 2
    else:
        a = YoYInflationCapFloorArguments()
        a.type = YoYInflationCapFloorType.Collar
        a.pay_dates = [Date()] * 2
    a.start_dates = [Date()] * 2
    for field in ("accrual_times", "cap_rates", "floor_rates", "gearings", "spreads", "nominals"):
        setattr(a, field, [0.0] * 2)
    if wrong == "floor without cap rates":
        assert isinstance(a, CapFloorArguments)
        a.type, a.cap_rates = CapFloorType.Floor, []
    elif wrong != "none wrong":
        setattr(a, wrong.replace(" ", "_"), [0.0] * (3 if wrong == "accrual times" else 1))
    if _CASES[name] == "no error":
        a.validate()
    else:
        assert _refused(a.validate) == _CASES[name]


@pytest.mark.parametrize("name", [n for n in _CASES if n.startswith(("cpi/flat/", "cpi/linear/"))])
def test_observation_lag_of_a_price_index(name: str) -> None:
    _, kind, lag = name.split("/")
    interpolation = InterpolationType.Flat if kind == "flat" else InterpolationType.Linear

    def make() -> CPICapFloor:
        return _cpi_cap(lag, interpolation, index=EUHICP(), fixing=TARGET(), payment=TARGET())

    if _CASES[name] == "no error":
        make()
    else:
        assert _refused(make) == _CASES[name]


def test_missing_inputs_of_a_price_index() -> None:
    target, hicp = TARGET(), EUHICP()
    assert _refused(lambda: _cpi_cap("3M", fixing=target, payment=target)) == _CASES["cpi/no index"]
    assert _refused(lambda: _cpi_cap("3M", index=hicp, payment=target)) == _CASES["cpi/no fixing calendar"]
    assert _refused(lambda: _cpi_cap("3M", index=hicp, fixing=target)) == _CASES["cpi/no payment calendar"]
    cap = _cpi_cap("3M", index=hicp, fixing=target, payment=target)
    assert _refused(lambda: cap.setup_arguments(_BareArguments())) == _CASES["cpi/argument type"]
