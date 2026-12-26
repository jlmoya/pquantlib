"""The caps that OptionletStripper1 and OptionletStripper2 strip, against C++ v1.44.1.

The curve is steep and starts below the lowest strike, so the first optionlet, which
the caps of an Ibor index leave out, would be in the money. Those of an overnight index
have all their coupons.

Reference: migration-harness/references/v143/ts/capstripping.json
Probe:     migration-harness/cpp/probes/v143_ts_capstripping/probe.cpp
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np
import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.ibor.euribor import Euribor
from pquantlib.indexes.ibor.sofr import Sofr
from pquantlib.indexes.index_manager import IndexManager
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.termstructures.volatility.capfloor.cap_floor_term_vol_curve import (
    CapFloorTermVolCurve,
)
from pquantlib.termstructures.volatility.capfloor.cap_floor_term_vol_surface import (
    CapFloorTermVolSurface,
)
from pquantlib.termstructures.volatility.optionlet.optionlet_stripper_1 import (
    OptionletStripper1,
)
from pquantlib.termstructures.volatility.optionlet.optionlet_stripper_2 import (
    OptionletStripper2,
)
from pquantlib.termstructures.volatility.volatility_type import VolatilityType
from pquantlib.termstructures.yield_.interpolated_zero_curve import InterpolatedZeroCurve
from pquantlib.testing import reference_reader, tolerance
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_REF = reference_reader.load("v143/ts/capstripping")
_KEYS = [key for key in _REF if key.endswith(("_0", "_2"))]
_MESSAGES: dict[str, str | None] = _REF["messages"]
_TODAY = Date.from_ymd(15, Month.January, 2024)
_Y = TimeUnit.Years
_M = TimeUnit.Months
_LOGNORMAL = VolatilityType.ShiftedLognormal
_TENORS = [Period(n, _Y) for n in (1, 2, 3, 5)]
_ATM_TENORS = [Period(n, _Y) for n in (1, 2, 3)]
_VOLS = [[0.24 - 0.012 * j for j in range(3)] for _ in range(4)]
_NORMAL_VOLS = [[0.0085 + 0.0002 * i - 0.0003 * j for j in range(3)] for i in range(4)]
_ATM_VOLS = [0.235, 0.225, 0.215]
# the first overnight optionlet has no value at the two higher strikes, so that its
# volatility is zero there and the spread of 3Y has to be positive
_OVERNIGHT_ATM_VOLS = [0.235, 0.232, 0.229]
_NORMAL_ATM_VOLS = [0.0080, 0.0083, 0.0091]


@pytest.fixture(autouse=True)
def _settings() -> Iterator[None]:  # pyright: ignore[reportUnusedFunction]
    ObservableSettings().evaluation_date = _TODAY
    # the first day is a holiday in New York
    Sofr().add_fixing(Date.from_ymd(12, Month.January, 2024), 0.0102)
    yield
    IndexManager().clear_histories()
    ObservableSettings().evaluation_date = None


def _surface(
    settlement_days: int, vols: Sequence[Sequence[float]], tenors: Sequence[Period] = _TENORS
) -> CapFloorTermVolSurface:
    return CapFloorTermVolSurface(
        business_day_convention=BusinessDayConvention.ModifiedFollowing,
        option_tenors=tenors,
        strikes=[0.02, 0.035, 0.05],
        volatilities=np.array(vols),
        calendar=TARGET(),
        day_counter=Actual365Fixed(),
        settlement_days=settlement_days,
    )


def _curve(
    settlement_days: int, tenors: Sequence[Period], vols: Sequence[float]
) -> CapFloorTermVolCurve:
    return CapFloorTermVolCurve(
        business_day_convention=BusinessDayConvention.ModifiedFollowing,
        option_tenors=tenors,
        vols=vols,
        calendar=TARGET(),
        day_counter=Actual365Fixed(),
        settlement_days=settlement_days,
    )


def _stripper1(
    surface: CapFloorTermVolSurface,
    *,
    volatility_type: VolatilityType = _LOGNORMAL,
    displacement: float = 0.0,
    overnight: Period | None = None,
    payment_lag: int = 0,
    dont_throw: bool = False,
) -> OptionletStripper1:
    """The first stripper, for SOFR with coupons of the given length or for Euribor 3M."""
    pillars = [
        _TODAY,
        _TODAY + Period(3, _M),
        _TODAY + Period(6, _M),
        *(_TODAY + Period(n, _Y) for n in (1, 2, 3, 10)),
    ]
    curve = InterpolatedZeroCurve(
        pillars, [0.01, 0.01, 0.015, 0.022, 0.03, 0.035, 0.04], Actual365Fixed()
    )
    return OptionletStripper1(
        surface,
        Euribor(Period(3, _M), curve) if overnight is None else Sofr(curve),
        volatility_type=volatility_type,
        displacement=displacement,
        dont_throw=dont_throw,
        optionlet_frequency=overnight,
        payment_lag=payment_lag,
    )


def _case(key: str) -> tuple[dict[str, Any], OptionletStripper1, CapFloorTermVolCurve]:
    kind, days_text = key.split("_")
    days = int(days_text)
    normal, overnight = "normal" in kind.split(",")[0].split(), "overnight" in kind
    s1 = _stripper1(
        _surface(days, _NORMAL_VOLS if normal else _VOLS),
        volatility_type=VolatilityType.Normal if normal else _LOGNORMAL,
        displacement=0.01 if "shifted" in kind else 0.0,
        overnight=Period(6 if "shifted" in kind else 3, _M) if overnight else None,
        payment_lag=int(kind.split("paid ")[1].split()[0]) if "paid" in kind else 0,
    )
    if kind == "front stub":
        curve = _curve(
            days, [Period(4, _M), Period(1, _Y), Period(18, _M)], [0.22, 0.23, 0.225]
        )
    elif normal:
        curve = _curve(days, _ATM_TENORS, _NORMAL_ATM_VOLS)
    else:
        curve = _curve(days, _ATM_TENORS, _OVERNIGHT_ATM_VOLS if overnight else _ATM_VOLS)
    return _REF[key], s1, curve


def _tight(actual: Sequence[float], expected: Sequence[float]) -> None:
    for a, e in zip(actual, expected, strict=True):
        tolerance.tight(a, e)


def _loose(actual: Sequence[float], expected: Sequence[float]) -> None:
    for a, e in zip(actual, expected, strict=True):
        tolerance.loose(a, e, reason="root of an iterative solver")


@pytest.mark.parametrize("key", _KEYS)
def test_optionlets_of_stripper1(key: str) -> None:
    """The last coupon of each cap. # C++ parity: optionletstripper1.cpp:88-104."""
    expected, s1, _ = _case(key)
    assert [str(t) for t in s1.optionlet_fixing_tenors()] == expected["tenors"]
    assert [d.serial_number() for d in s1.optionlet_fixing_dates()] == expected["fixing_dates"]
    assert [d.serial_number() for d in s1.optionlet_payment_dates()] == expected["payment_dates"]
    _tight(s1.optionlet_fixing_times(), expected["fixing_times"])
    _tight(s1.optionlet_accrual_periods(), expected["accrual_periods"])


@pytest.mark.parametrize("key", _KEYS)
def test_prices_and_volatilities_of_stripper1(key: str) -> None:
    """# C++ parity: optionletstripper1.cpp:106-181."""
    expected, s1, _ = _case(key)
    tolerance.tight(s1.switch_strike(), expected["switch_strike"])
    _tight(s1.atm_optionlet_rates(), expected["atm_optionlet_rates"])
    for i in range(s1.optionlet_maturities()):
        _tight(s1.cap_floor_prices()[i], expected["cap_floor_prices"][i])
        _tight(s1.optionlet_prices()[i], expected["optionlet_prices"][i])
        _loose(s1.optionlet_volatilities(i), expected["optionlet_volatilities"][i])


@pytest.mark.parametrize("key", _KEYS)
def test_stripper2_adjusts_to_its_caps(key: str) -> None:
    """# C++ parity: optionletstripper2.cpp:59-210."""
    expected, s1, curve = _case(key)
    s2 = OptionletStripper2(optionlet_stripper_1=s1, atm_cap_floor_term_vol_curve=curve)
    assert s2.payment_lag() == expected["stripper2_payment_lag"]
    _tight(s2.atm_cap_floor_strikes(), expected["atm_cap_floor_strikes"])
    _tight(s2.atm_cap_floor_prices(), expected["atm_cap_floor_prices"])
    _loose(s2.spreads_vol(), expected["spreads_vol"])
    for i in range(s2.optionlet_maturities()):
        _tight(s2.optionlet_strikes(i), expected["stripper2_strikes"][i])
        _loose(s2.optionlet_volatilities(i), expected["stripper2_volatilities"][i])


def _spreads(name: str) -> None:
    """The second stripper of one case of the messages."""
    flat = [[0.2] * 3] * 2
    m3 = Period(3, _M)
    s1 = _stripper1(_surface(0, _VOLS))
    match name:
        case "no optionlet":
            curve = _curve(0, [m3, Period(1, _Y)], [0.2, 0.2])
        case "one optionlet":
            s1 = _stripper1(_surface(0, flat, [Period(6, _M), Period(8, _M)]))
            curve = _curve(0, [Period(4, _M), Period(6, _M)], [0.2, 0.2])
        case "overnight cap longer than the surface":
            s1 = _stripper1(_surface(0, _VOLS), overnight=m3)
            curve = _curve(0, [Period(1, _Y), Period(7, _Y)], [0.2, 0.2])
        case "Ibor cap longer than the surface":
            curve = _curve(0, [Period(1, _Y), Period(7, _Y)], [0.2, 0.2])
        case "too high":
            curve = _curve(0, [Period(1, _Y), Period(2, _Y)], [0.24, 0.45])
        case "too low":
            s1 = _stripper1(_surface(0, [[0.10 + 0.08 * i] * 3 for i in range(4)]))
            curve = _curve(0, [Period(1, _Y), Period(3, _Y)], [0.1, 0.01])
        case "zero volatility at the strike":
            s1 = _stripper1(_surface(0, _VOLS), overnight=m3)
            curve = _curve(0, _ATM_TENORS, _ATM_VOLS)
        case "negative":
            steep = [[0.10 + 0.22 * j for j in range(3)]] * 4
            s1 = _stripper1(_surface(0, steep), dont_throw=True)
            curve = _curve(0, [Period(4, _M), Period(1, _Y)], [0.1, 0.1])
        case "overnight, surface too short":
            _stripper1(_surface(0, flat, [m3, Period(5, _M)]), overnight=Period(6, _M))
            return
        case _:
            assert name == "overnight, one period"
            s1 = _stripper1(_surface(0, flat, [m3, Period(6, _M)]), overnight=Period(6, _M))
            assert len(s1.optionlet_fixing_dates()) == 1
            return
    OptionletStripper2(optionlet_stripper_1=s1, atm_cap_floor_term_vol_curve=curve).spreads_vol()


@pytest.mark.parametrize("name", _MESSAGES)
def test_messages(name: str) -> None:
    expected = _MESSAGES[name]
    if expected is None:
        _spreads(name)
        return
    with pytest.raises(LibraryException) as e:
        _spreads(name)
    assert str(e.value) == expected
