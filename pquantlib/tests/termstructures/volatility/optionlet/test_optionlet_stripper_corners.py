"""OptionletStripper1 where some optionlets have no time left on the surface, against C++."""

from __future__ import annotations

import math
import re
from collections.abc import Iterator
from typing import Any

import numpy as np
import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.ibor.euribor import Euribor6M
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.termstructures.volatility.capfloor.cap_floor_term_vol_surface import CapFloorTermVolSurface
from pquantlib.termstructures.volatility.optionlet.optionlet_stripper_1 import OptionletStripper1
from pquantlib.termstructures.volatility.volatility_type import VolatilityType
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing import reference_reader, tolerance
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_CASES: dict[str, dict[str, Any]] = {
    c["name"]: c["expected"]
    for c in reference_reader.load("java/termstructures/optionlet/stripper/corners")["cases"]
}
_TODAY = Date.from_ymd(16, Month.September, 2015)


@pytest.fixture(autouse=True)
def _today() -> Iterator[None]:  # pyright: ignore[reportUnusedFunction]
    settings = ObservableSettings()
    saved = settings.evaluation_date
    settings.evaluation_date = _TODAY
    yield
    settings.evaluation_date = saved


@pytest.mark.parametrize("name", _CASES)
def test_optionlets(name: str) -> None:
    normal = " normal" in name
    dc = Actual365Fixed()
    vols = np.array([[1.0 + 0.05 * i - 0.04 * j for j in range(3)] for i in range(3)]) * (
        0.006 if normal else 0.2
    )
    surface = CapFloorTermVolSurface(
        option_tenors=[Period(n, TimeUnit.Years) for n in (1, 2, 3)],
        strikes=[0.01, 0.03, 0.05],
        volatilities=vols,
        reference_date=Date(int(name.split(maxsplit=1)[0])),
        calendar=TARGET(),
        business_day_convention=BusinessDayConvention.Following,
        day_counter=dc,
    )
    stripper = OptionletStripper1(
        surface,
        Euribor6M(FlatForward.from_rate(_TODAY, 0.03, dc)),
        accuracy=1.0e-10,
        volatility_type=VolatilityType.Normal if normal else VolatilityType.ShiftedLognormal,
        dont_throw="without refusal" in name,
    )
    expected = _CASES[name]
    if "message" in expected:
        with pytest.raises(LibraryException, match=re.escape(expected["message"]) + "$"):
            stripper.calculate()
        return
    for actual, reference in zip(stripper.optionlet_fixing_times(), expected["times"], strict=True):
        tolerance.tight(actual, reference)
    for actual, reference in zip(stripper.atm_optionlet_rates(), expected["atm"], strict=True):
        tolerance.tight(actual, reference)
    tolerance.tight(stripper.switch_strike(), expected["switchStrike"])
    for i, row in enumerate(expected["volatilities"]):
        for actual, reference in zip(stripper.optionlet_volatilities(i), row, strict=True):
            if reference is None:
                assert not math.isfinite(actual)
            else:
                tolerance.tight(actual, reference)
