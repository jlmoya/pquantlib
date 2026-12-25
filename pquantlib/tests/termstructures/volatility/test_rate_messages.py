"""Errors that print rates give them as percentages, as in C++.

Reference: ``migration-harness/cpp/probes/java/termstructures/volatility/rate_messages_probe.cpp``.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.ibor.euribor import Euribor
from pquantlib.math.interpolations.sabr_formula import sabr_volatility, shifted_sabr_volatility
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.termstructures.volatility.capfloor.cap_floor_term_vol_surface import CapFloorTermVolSurface
from pquantlib.termstructures.volatility.optionlet.stripped_optionlet import StrippedOptionlet
from pquantlib.termstructures.volatility.sabr_smile_section import SabrSmileSection
from pquantlib.testing.reference_reader import load
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_MESSAGES: dict[str, str] = {
    c["name"]: c["expected"] for c in load("java/termstructures/volatility/rate/messages")["cases"]
}
_TODAY = Date.from_ymd(16, Month.September, 2015)
_PARAMETERS = (0.1, 0.5, 0.4, -0.2)
_FOLLOWING = BusinessDayConvention.Following

_REFUSED: dict[str, Callable[[], object]] = {
    "sabr strike": lambda: sabr_volatility(-0.0123456789, 0.03, 1.0, *_PARAMETERS),
    "sabr forward": lambda: sabr_volatility(0.03, 0.0, 1.0, *_PARAMETERS),
    "sabr expiry": lambda: sabr_volatility(0.03, 0.03, -0.123456789, *_PARAMETERS),
    "shifted sabr strike": lambda: shifted_sabr_volatility(-0.02, 0.03, 1.0, *_PARAMETERS, 0.01),
    "shifted sabr forward": lambda: shifted_sabr_volatility(0.03, -0.02, 1.0, *_PARAMETERS, 0.01),
    "sabr section by time": lambda: SabrSmileSection(
        exercise_time=1.0, forward=-0.02, sabr_params=_PARAMETERS, shift=0.01
    ),
    "sabr section by date": lambda: SabrSmileSection(
        exercise_date=_TODAY + 365,
        forward=-0.02,
        sabr_params=_PARAMETERS,
        reference_date=_TODAY,
        day_counter=Actual365Fixed(),
        shift=0.01,
    ),
    "cap surface strikes": lambda: CapFloorTermVolSurface(
        option_tenors=[Period(1, TimeUnit.Years), Period(2, TimeUnit.Years)],
        strikes=[0.02, 0.035, 0.03],
        volatilities=[[0.2] * 3] * 2,
        settlement_days=0,
        calendar=TARGET(),
        business_day_convention=_FOLLOWING,
    ),
    "optionlet strikes": lambda: StrippedOptionlet(
        settlement_days=0,
        calendar=TARGET(),
        business_day_convention=_FOLLOWING,
        ibor_index=Euribor(Period(6, TimeUnit.Months)),
        optionlet_dates=[_TODAY + 180, _TODAY + 360],
        strikes=[[0.02, 0.035, 0.04], [0.02, 0.05, 0.03]],
        optionlet_volatilities=[[0.2] * 3] * 2,
        day_counter=Actual365Fixed(),
    ),
}


@pytest.mark.parametrize("name", _MESSAGES)
def test_message_matches_cpp(name: str) -> None:
    ObservableSettings().evaluation_date = _TODAY
    with pytest.raises(LibraryException) as refused:
        _REFUSED[name]()
    assert str(refused.value) == _MESSAGES[name]
