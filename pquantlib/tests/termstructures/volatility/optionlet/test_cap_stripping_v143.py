"""The caps that OptionletStripper1 and OptionletStripper2 strip, against C++ v1.43.

The curve is steep and starts below the lowest strike, so the first optionlet, which
MakeCapFloor leaves out, would be in the money.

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
_KEYS = [key for key, value in _REF.items() if isinstance(value, dict)]
_TODAY = Date.from_ymd(15, Month.January, 2024)
_Y = TimeUnit.Years


@pytest.fixture(autouse=True)
def _settings() -> Iterator[None]:  # pyright: ignore[reportUnusedFunction]
    ObservableSettings().evaluation_date = _TODAY
    yield
    ObservableSettings().evaluation_date = None


def _stripper1(
    settlement_days: int, volatility_type: VolatilityType, displacement: float
) -> OptionletStripper1:
    pillars = [
        _TODAY,
        _TODAY + Period(3, TimeUnit.Months),
        _TODAY + Period(6, TimeUnit.Months),
        *(_TODAY + Period(n, _Y) for n in (1, 2, 3, 10)),
    ]
    curve = InterpolatedZeroCurve(
        pillars, [0.01, 0.01, 0.015, 0.022, 0.03, 0.035, 0.04], Actual365Fixed()
    )
    if volatility_type == VolatilityType.Normal:
        vols = np.full((4, 3), 0.008)
    else:
        vols = np.array([[0.24 - 0.012 * j for j in range(3)] for _ in range(4)])
    surface = CapFloorTermVolSurface(
        business_day_convention=BusinessDayConvention.ModifiedFollowing,
        option_tenors=[Period(n, _Y) for n in (1, 2, 3, 5)],
        strikes=[0.02, 0.035, 0.05],
        volatilities=vols,
        calendar=TARGET(),
        day_counter=Actual365Fixed(),
        settlement_days=settlement_days,
    )
    return OptionletStripper1(
        surface,
        Euribor(Period(3, TimeUnit.Months), curve),
        volatility_type=volatility_type,
        displacement=displacement,
    )


def _stripper2(s1: OptionletStripper1, settlement_days: int) -> OptionletStripper2:
    return OptionletStripper2(
        optionlet_stripper_1=s1,
        atm_cap_floor_term_vol_curve=CapFloorTermVolCurve(
            business_day_convention=BusinessDayConvention.ModifiedFollowing,
            option_tenors=[Period(n, _Y) for n in (1, 2, 3)],
            vols=[0.235, 0.225, 0.215],
            calendar=TARGET(),
            day_counter=Actual365Fixed(),
            settlement_days=settlement_days,
        ),
    )


def _case(key: str) -> tuple[dict[str, Any], OptionletStripper1]:
    kind, days = key.split("_")
    return _REF[key], _stripper1(
        int(days), VolatilityType.ShiftedLognormal, 0.01 if kind == "shifted" else 0.0
    )


def _tight(actual: Sequence[float], expected: Sequence[float]) -> None:
    for a, e in zip(actual, expected, strict=True):
        tolerance.tight(a, e)


def _loose(actual: Sequence[float], expected: Sequence[float]) -> None:
    for a, e in zip(actual, expected, strict=True):
        tolerance.loose(a, e, reason="root of an iterative solver")


@pytest.mark.parametrize("key", _KEYS)
def test_stripper1_leaves_out_the_first_optionlet(key: str) -> None:
    """# C++ parity: optionletstripper1.cpp:122-136, makecapfloor.cpp:33,51-53."""
    expected, s1 = _case(key)
    tolerance.tight(s1.switch_strike(), expected["switch_strike"])
    _tight(s1.atm_optionlet_rates(), expected["atm_optionlet_rates"])
    for i in range(s1.optionlet_maturities()):
        _tight(s1.cap_floor_prices()[i], expected["cap_floor_prices"][i])
        _tight(s1.optionlet_prices()[i], expected["optionlet_prices"][i])
        _loose(s1.optionlet_volatilities(i), expected["optionlet_volatilities"][i])


@pytest.mark.parametrize("key", _KEYS)
def test_stripper2_prices_its_caps_with_the_black_engine(key: str) -> None:
    """# C++ parity: optionletstripper2.cpp:58-182."""
    expected, s1 = _case(key)
    s2 = _stripper2(s1, int(key.split("_")[1]))
    _tight(s2.atm_cap_floor_strikes(), expected["atm_cap_floor_strikes"])
    _tight(s2.atm_cap_floor_prices(), expected["atm_cap_floor_prices"])
    _loose(s2.spreads_vol(), expected["spreads_vol"])
    for i in range(s2.optionlet_maturities()):
        _tight(s2.optionlet_strikes(i), expected["stripper2_strikes"][i])
        _loose(s2.optionlet_volatilities(i), expected["stripper2_volatilities"][i])


def test_stripper2_refuses_normal_volatilities() -> None:
    """Its engine is always the lognormal one. # C++ parity: optionletstripper2.cpp:170-179."""
    s2 = _stripper2(_stripper1(0, VolatilityType.Normal, 0.0), 0)
    with pytest.raises(LibraryException) as e:
        s2.atm_cap_floor_strikes()
    assert str(e.value) == _REF["stripper2_on_normal_volatilities"]
