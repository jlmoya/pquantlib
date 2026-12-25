"""Time to each fixing in BlackCapFloorEngine and BachelierCapFloorEngine, against C++ v1.43.

C++ measures it from the reference date of the volatility: the evaluation date for a number
or a quote, the date of the structure otherwise. The discount curve has its own date.

Reference: migration-harness/references/v143/pe/capfloorexpiry.json
Probe:     migration-harness/cpp/probes/v143_pe_capfloorexpiry/probe.cpp
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

import pytest

from pquantlib.cashflows.cash_flow import CashFlow
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.ibor.euribor import Euribor
from pquantlib.indexes.index_manager import IndexManager
from pquantlib.instruments.cap_floor import Cap, CapFloor, CapFloorType, Collar, Floor
from pquantlib.instruments.make_cap_floor import MakeCapFloor
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.capfloor.bachelier_capfloor_engine import (
    BachelierCapFloorEngine,
)
from pquantlib.pricingengines.capfloor.black_capfloor_engine import (
    BlackCapFloorEngine,
    BlackStyleCapFloorEngine,
)
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.optionlet.constant_optionlet_vol import (
    ConstantOptionletVolatility,
)
from pquantlib.termstructures.volatility.optionlet.stripped_optionlet import (
    StrippedOptionlet,
)
from pquantlib.termstructures.volatility.optionlet.stripped_optionlet_adapter import (
    StrippedOptionletAdapter,
)
from pquantlib.termstructures.volatility.volatility_type import VolatilityType
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing import reference_reader, tolerance
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_REF = reference_reader.load("v143/pe/capfloorexpiry")

_TODAY = Date.from_ymd(15, Month.January, 2024)
_SPOT = Date.from_ymd(17, Month.January, 2024)
_EFFECTIVE = Date.from_ymd(18, Month.January, 2024)
_CURVE_DATES = {
    "curve_10jan": Date.from_ymd(10, Month.January, 2024),
    "curve_15jan": _TODAY,
    "curve_17jan": _SPOT,
}
_CAP_RATE = 0.03
_FLOOR_RATE = 0.025
_TYPES = ("cap", "floor", "collar")


@pytest.fixture(autouse=True)
def _settings() -> Iterator[None]:  # pyright: ignore[reportUnusedFunction]
    ObservableSettings().evaluation_date = _TODAY
    IndexManager().clear_histories()
    yield
    IndexManager().clear_histories()
    ObservableSettings().evaluation_date = None


def _curve_at(d: Date) -> FlatForward:
    return FlatForward(d, SimpleQuote(0.031), Actual365Fixed())


def _index(curve: FlatForward) -> Euribor:
    return Euribor(Period(3, TimeUnit.Months), curve)


def _leg(curve: FlatForward) -> list[CashFlow]:
    return (
        MakeCapFloor(CapFloorType.Cap, Period(2, TimeUnit.Years), _index(curve), _CAP_RATE)
        .with_nominal(1.0e6)
        .with_effective_date(_EFFECTIVE, False)
        .build()
        .floating_leg()
    )


def _instrument(kind: str, leg: list[CashFlow]) -> CapFloor:
    if kind == "cap":
        return Cap(leg, [_CAP_RATE])
    if kind == "floor":
        return Floor(leg, [_FLOOR_RATE])
    return Collar(leg, [_CAP_RATE], [_FLOOR_RATE])


def _check(cap_floor: CapFloor, expected: dict[str, Any]) -> None:
    tolerance.tight(cap_floor.npv(), expected["npv"])
    actual = cap_floor.additional_results()
    assert ("optionletsStdDev" in actual) == ("optionletsStdDev" in expected)
    tolerance.tight(actual["vega"], expected["vega"])
    for tag in (t for t in expected if t.startswith("optionlets")):
        values: list[float | None] = expected[tag]
        assert len(actual[tag]) == len(values)
        for a, e in zip(actual[tag], values, strict=True):
            if e is None:
                assert a != a, f"{tag}: C++ leaves this one at Null"  # noqa: PLR0124
            else:
                tolerance.tight(a, e, reason=tag)


def _engine(model: str, curve: FlatForward) -> BlackStyleCapFloorEngine:
    if model == "black":
        return BlackCapFloorEngine(curve, 0.20)
    if model == "black_act360":
        return BlackCapFloorEngine(curve, 0.20, Actual360())
    if model == "black_shifted":
        return BlackCapFloorEngine(curve, 0.15, Actual365Fixed(), 0.01)
    return BachelierCapFloorEngine(curve, 0.006)


@pytest.mark.parametrize("kind", _TYPES)
@pytest.mark.parametrize("model", ["black", "black_act360", "black_shifted", "bachelier"])
@pytest.mark.parametrize("curve_key", list(_CURVE_DATES))
def test_time_runs_from_the_evaluation_date(curve_key: str, model: str, kind: str) -> None:
    curve = _curve_at(_CURVE_DATES[curve_key])
    cap_floor = _instrument(kind, _leg(curve))
    cap_floor.set_pricing_engine(_engine(model, curve))
    _check(cap_floor, _REF[f"{curve_key}_{model}_{kind}"])


@pytest.mark.parametrize("model", ["black", "black_act360", "black_shifted", "bachelier"])
@pytest.mark.parametrize("curve_key", list(_CURVE_DATES))
def test_at_the_money_cap(curve_key: str, model: str) -> None:
    curve = _curve_at(_CURVE_DATES[curve_key])
    cap = (
        MakeCapFloor(CapFloorType.Cap, Period(2, TimeUnit.Years), _index(curve))
        .with_pricing_engine(_engine(model, curve))
        .build()
    )
    expected = _REF[f"{curve_key}_{model}_atm"]
    tolerance.tight(cap.cap_rates()[0], expected["strike"])
    tolerance.tight(cap.npv(), expected["npv"])


def _constant(
    vol: float,
    volatility_type: VolatilityType = VolatilityType.ShiftedLognormal,
    displacement: float = 0.0,
) -> ConstantOptionletVolatility:
    return ConstantOptionletVolatility(
        business_day_convention=BusinessDayConvention.Following,
        volatility=vol,
        calendar=TARGET(),
        day_counter=Actual365Fixed(),
        reference_date=Date.from_ymd(10, Month.January, 2024),
        volatility_type=volatility_type,
        displacement=displacement,
    )


def _smile(curve: FlatForward) -> StrippedOptionletAdapter:
    adapter = StrippedOptionletAdapter(
        StrippedOptionlet(
            settlement_days=0,
            calendar=TARGET(),
            business_day_convention=BusinessDayConvention.Following,
            ibor_index=_index(curve),
            optionlet_dates=[
                Date.from_ymd(15, Month.April, 2024),
                Date.from_ymd(15, Month.October, 2024),
                Date.from_ymd(15, Month.April, 2025),
                Date.from_ymd(15, Month.October, 2025),
            ],
            strikes=[0.02, 0.03, 0.04],
            optionlet_volatilities=[
                [0.25 - 0.01 * i - 0.02 * j for j in range(3)] for i in range(4)
            ],
            day_counter=Actual365Fixed(),
        )
    )
    adapter.enable_extrapolation(True)
    return adapter


_SURFACE_ENGINES: dict[str, Callable[[FlatForward], BlackStyleCapFloorEngine]] = {
    "surface_black": lambda c: BlackCapFloorEngine(c, _constant(0.20)),
    # the displacement comes from the structure
    "surface_black_shifted": lambda c: BlackCapFloorEngine(c, _constant(0.15, displacement=0.01)),
    "surface_bachelier": lambda c: BachelierCapFloorEngine(
        c, _constant(0.006, VolatilityType.Normal)
    ),
    "surface_smile": lambda c: BlackCapFloorEngine(c, _smile(c)),
}


@pytest.mark.parametrize("kind", _TYPES)
@pytest.mark.parametrize("key", list(_SURFACE_ENGINES))
def test_time_runs_from_the_date_of_the_volatility_structure(key: str, kind: str) -> None:
    curve = _curve_at(_SPOT)
    cap_floor = _instrument(kind, _leg(curve))
    cap_floor.set_pricing_engine(_SURFACE_ENGINES[key](curve))
    _check(cap_floor, _REF[f"{key}_{kind}"])


def test_volatility_structure_must_fit_the_engine() -> None:
    curve = _curve_at(_SPOT)
    shifted = _constant(0.15, displacement=0.01)
    assert _REF["construct_black_same_shift"] == "ok"
    BlackCapFloorEngine(curve, shifted, displacement=0.01)
    for key, build in (
        (
            "construct_black_other_shift",
            lambda: BlackCapFloorEngine(curve, shifted, displacement=0.02),
        ),
        (
            "construct_black_normal_vol",
            lambda: BlackCapFloorEngine(curve, _constant(0.006, VolatilityType.Normal)),
        ),
        (
            "construct_bachelier_lognormal_vol",
            lambda: BachelierCapFloorEngine(curve, _constant(0.20)),
        ),
    ):
        with pytest.raises(LibraryException) as e:
            build()
        assert str(e.value) == _REF[key]


def test_priced_cap_follows_the_quote_and_the_evaluation_date() -> None:
    curve = _curve_at(_SPOT)
    vol = SimpleQuote(0.20)
    cap = _instrument("cap", _leg(curve))
    cap.set_pricing_engine(BlackCapFloorEngine(curve, vol))
    _check(cap, _REF["moving_before"])
    vol.set_value(0.25)
    _check(cap, _REF["moving_quote"])
    _index(curve).add_fixing(Date.from_ymd(16, Month.January, 2024), 0.0391)
    ObservableSettings().evaluation_date = Date.from_ymd(5, Month.February, 2024)
    _check(cap, _REF["moving_date"])


_SEASONED = {
    "seasoned_18oct": Date.from_ymd(18, Month.October, 2024),
    "seasoned_1nov": Date.from_ymd(1, Month.November, 2024),
}


def _seasoned(key: str, kind: str) -> CapFloor:
    ObservableSettings().evaluation_date = _SEASONED[key]
    curve = _curve_at(_SEASONED[key])
    cap_floor = _instrument(kind, _leg(curve))
    cap_floor.set_pricing_engine(BlackCapFloorEngine(curve, 0.20))
    return cap_floor


def _add_fixing(d: Date, value: float) -> None:
    _index(_curve_at(_TODAY)).add_fixing(d, value)


@pytest.mark.parametrize("key", list(_SEASONED))
def test_seasoned_cap_needs_the_fixings_of_coupons_not_yet_paid(key: str) -> None:
    """# C++ parity: capfloor.cpp:247-252 — the rate of a paid coupon is not looked up.

    On 18 October the coupon paid that day still needs its fixing of 16 July.
    """
    for state in ("no_fixings", "last_fixing"):
        expected = _REF[f"{key}_{state}"]
        if isinstance(expected, str):
            # C++ writes the date as "July 16th, 2024"
            message = "Missing Euribor3M Actual/360 fixing for "
            assert expected.startswith(message)
            with pytest.raises(LibraryException, match=message):
                _seasoned(key, "cap").npv()
        else:
            _check(_seasoned(key, "cap"), expected)
        if state == "no_fixings":
            _add_fixing(Date.from_ymd(16, Month.October, 2024), 0.0322)
    _add_fixing(Date.from_ymd(16, Month.July, 2024), 0.0368)
    for kind in _TYPES:
        _check(_seasoned(key, kind), _REF[f"{key}_{kind}"])


def test_cap_observes_the_evaluation_date() -> None:
    """# C++ parity: capfloor.cpp:142,167."""
    cap = _instrument("cap", _leg(_curve_at(_SPOT)))
    flag = _Flag()
    cap.register_with(flag)
    # A cap passes on the first change after a calculation, also after one that failed. It has no engine here, which
    # would follow the evaluation date itself.
    with pytest.raises(LibraryException, match="null pricing engine"):
        cap.npv()
    ObservableSettings().evaluation_date = Date.from_ymd(16, Month.January, 2024)
    assert flag.raised


class _Flag:
    def __init__(self) -> None:
        self.raised = False

    def update(self) -> None:
        self.raised = True
