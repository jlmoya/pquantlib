"""Optionlet volatilities of another tenor on bases whose smile sections are not just their volatilities, against C++.

Reference: ``migration-harness/cpp/probes/java/experimental/basismodels/tenor_optionlets_probe.cpp``.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from pquantlib.currencies.europe import EURCurrency
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.experimental.basismodels.tenor_optionlet_vts import TenorOptionletVTS, TwoParameterCorrelation
from pquantlib.indexes.ibor_index import IborIndex
from pquantlib.math.interpolations.linear import LinearInterpolation
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.flat_smile_section import FlatSmileSection
from pquantlib.termstructures.volatility.optionlet.constant_optionlet_vol import ConstantOptionletVolatility
from pquantlib.termstructures.volatility.optionlet.optionlet_volatility_structure import (
    OptionletVolatilityStructure,
)
from pquantlib.termstructures.volatility.optionlet.stripped_optionlet import StrippedOptionlet
from pquantlib.termstructures.volatility.optionlet.stripped_optionlet_adapter import StrippedOptionletAdapter
from pquantlib.termstructures.volatility.smile_section import SmileSection
from pquantlib.termstructures.volatility.volatility_type import VolatilityType
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.reference_reader import load
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit
from tests.outcomes import check, outcome

_CASES: dict[str, Any] = {c["name"]: c for c in load("java/experimental/basismodels/tenor/optionlets")["cases"]}
_TODAY = Date.from_ymd(15, Month.January, 2024)
_FOLLOWING = BusinessDayConvention.ModifiedFollowing
_NORMAL, _LOGNORMAL = VolatilityType.Normal, VolatilityType.ShiftedLognormal


def _ibor(tenor: Period) -> IborIndex:
    curve = FlatForward(_TODAY, 0.03, Actual365Fixed())
    return IborIndex("Ibor", tenor, 2, EURCurrency(), NullCalendar(), _FOLLOWING, False, Actual360(), curve)


class _Section(FlatSmileSection):
    def min_strike(self) -> float:
        return -0.01

    def max_strike(self) -> float:
        return 0.10


class _Sections(OptionletVolatilityStructure):
    """A surface whose sections have a volatility, type, ATM level and strikes of their own."""

    def __init__(self, volatility_type: VolatilityType, atm: float | None) -> None:
        super().__init__(
            business_day_convention=_FOLLOWING,
            reference_date=_TODAY,
            calendar=NullCalendar(),
            day_counter=Actual365Fixed(),
        )
        self._type = volatility_type
        self._atm = atm

    def max_date(self) -> Date:
        return Date.max_date()

    def min_strike(self) -> float:
        return -0.05

    def max_strike(self) -> float:
        return 0.15

    def volatility_type(self) -> VolatilityType:
        return _NORMAL

    def _smile_section_impl(self, option_date: Date | float) -> SmileSection:
        t = self.time_from_reference(option_date) if isinstance(option_date, Date) else option_date
        normal = self._type == _NORMAL
        return _Section(
            exercise_time=t,
            volatility=(0.0060 if normal else 0.20) + 0.001 * t,
            day_counter=self.day_counter(),
            atm_level=self._atm,
            volatility_type=self._type,
            shift=0.0 if normal else 0.02,
        )

    def _volatility_impl(self, t: float, strike: float) -> float:
        return 0.0099


def _stripped(volatility_type: VolatilityType, n: int) -> StrippedOptionletAdapter:
    strikes = [-0.01, 0.0, 0.01, 0.03, 0.05, 0.08][:n]
    normal = volatility_type == _NORMAL

    def quote(years: int, strike: float) -> SimpleQuote:
        x = strike - 0.03
        v = 0.0070 + 0.0001 * years - 0.01 * x + 0.8 * x * x
        return SimpleQuote(v if normal else 30.0 * v)

    terms = (1, 2, 5, 10)
    return StrippedOptionletAdapter(
        StrippedOptionlet(
            settlement_days=0,
            calendar=NullCalendar(),
            business_day_convention=_FOLLOWING,
            ibor_index=_ibor(Period(3, TimeUnit.Months)),
            optionlet_dates=[_TODAY + Period(years, TimeUnit.Years) for years in terms],
            strikes=strikes,
            optionlet_volatilities=[[quote(years, k) for k in strikes] for years in terms],
            day_counter=Actual365Fixed(),
            volatility_type=volatility_type,
            displacement=0.0 if normal else 0.02,
        )
    )


def _constant(volatility_type: VolatilityType) -> ConstantOptionletVolatility:
    return ConstantOptionletVolatility(
        business_day_convention=_FOLLOWING,
        volatility=0.0070,
        calendar=NullCalendar(),
        day_counter=Actual365Fixed(),
        reference_date=_TODAY,
        volatility_type=volatility_type,
    )


_BASES: dict[str, Callable[[], OptionletVolatilityStructure]] = {
    "stripped, 6 strikes": lambda: _stripped(_NORMAL, 6),
    "stripped, 3 strikes": lambda: _stripped(_NORMAL, 3),
    "stripped, lognormal": lambda: _stripped(_LOGNORMAL, 6),
    "normal sections": lambda: _Sections(_NORMAL, 0.03),
    "lognormal sections": lambda: _Sections(_LOGNORMAL, 0.03),
    "lognormal sections without atm": lambda: _Sections(_LOGNORMAL, None),
    "constant, normal": lambda: _constant(_NORMAL),
    "constant, lognormal": lambda: _constant(_LOGNORMAL),
}


def _line(start: float, end: float) -> LinearInterpolation:
    return LinearInterpolation(np.array([0.0, 30.0]), np.array([start, end]))


def _values(vts: TenorOptionletVTS, times: list[float], strikes: list[float]) -> list[dict[str, Any]]:
    sections = [vts.smile_section(t) for t in times]
    return [
        {
            "min strike": section.min_strike(),
            "max strike": section.max_strike(),
            "atm": section.atm_level(),
            "section": [outcome(lambda s=section, k=k: s.volatility(k)) for k in strikes],
            "surface": outcome(lambda t=t: vts.volatility(t, 0.02)),
            "variance": outcome(lambda t=t: vts.black_variance(t, 0.02)),
        }
        for t, section in zip(times, sections, strict=True)
    ]


def test_there_is_a_base_for_every_case() -> None:
    assert set(_BASES) == set(_CASES)
    assert not math.isnan(_CASES["lognormal sections"]["expected"]["6M"][0]["surface"])


@pytest.mark.parametrize("target", [6, 12])
@pytest.mark.parametrize("name", _CASES)
def test_volatilities_come_from_the_smile_sections_of_the_base(name: str, target: int) -> None:
    ObservableSettings().evaluation_date = _TODAY
    case = _CASES[name]
    vts = TenorOptionletVTS(
        _BASES[name](),
        _ibor(Period(3, TimeUnit.Months)),
        _ibor(Period(target, TimeUnit.Months)),
        TwoParameterCorrelation(_line(0.2, 0.8), _line(0.05, 0.5)),
    )
    check(_values(vts, case["inputs"]["times"], case["inputs"]["strikes"]), case["expected"][f"{target}M"], name)
