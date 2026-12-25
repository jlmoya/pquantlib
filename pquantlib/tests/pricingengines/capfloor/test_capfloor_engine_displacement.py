"""The Black and Bachelier cap engines on a volatility structure with its own type and displacement."""

from __future__ import annotations

from typing import Any

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.ibor.euribor import Euribor
from pquantlib.instruments.cap_floor import Cap, CapFloorType, Collar, Floor
from pquantlib.instruments.make_cap_floor import MakeCapFloor
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.capfloor.black_capfloor_engine import (
    BachelierCapFloorEngine,
    BlackCapFloorEngine,
    BlackStyleCapFloorEngine,
)
from pquantlib.termstructures.volatility.optionlet.stripped_optionlet import StrippedOptionlet
from pquantlib.termstructures.volatility.optionlet.stripped_optionlet_adapter import StrippedOptionletAdapter
from pquantlib.termstructures.volatility.volatility_type import VolatilityType
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.reference_reader import load
from pquantlib.testing.tolerance import tight
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_CASES = {c["name"]: c for c in load("java/pricingengines/capfloor/cap/floor/engine/displacement")["cases"]}
_TODAY = Date.from_ymd(15, Month.February, 2027)


@pytest.mark.parametrize("name", list(_CASES))
def test_matches_cpp(name: str) -> None:
    ObservableSettings().evaluation_date = _TODAY
    inputs, expected = _CASES[name]["inputs"], _CASES[name]["expected"]
    curve = FlatForward.from_rate(_TODAY, 0.03, Actual365Fixed())
    index = Euribor(Period(6, TimeUnit.Months), curve)
    vol = StrippedOptionletAdapter(
        StrippedOptionlet(
            settlement_days=0,
            calendar=TARGET(),
            business_day_convention=BusinessDayConvention.Following,
            ibor_index=index,
            optionlet_dates=[TARGET().adjust(_TODAY + Period(2 * i + 1, TimeUnit.Years)) for i in range(3)],
            strikes=inputs["strikes"],
            optionlet_volatilities=[[v * inputs["scale"] for v in row] for row in inputs["volatilities"]],
            day_counter=Actual365Fixed(),
            volatility_type=VolatilityType.Normal if inputs["normal"] else VolatilityType.ShiftedLognormal,
            displacement=inputs["displacement"],
        )
    )
    vol.enable_extrapolation(True)

    def engine() -> BlackStyleCapFloorEngine:
        if name.startswith("black/"):
            return BlackCapFloorEngine(curve, vol, displacement=inputs["given"])
        return BachelierCapFloorEngine(curve, vol)

    if expected["error"]:
        with pytest.raises(LibraryException) as e:
            engine()
        assert str(e.value) == expected["error"]
        return

    pricing_engine = engine()
    if "displacement" in expected:
        assert pricing_engine.displacement == expected["displacement"]
    leg = MakeCapFloor(CapFloorType.Cap, Period(5, TimeUnit.Years), index, 0.035).build().floating_leg()
    results: dict[str, Any] = expected["results"]
    instruments = {"cap": Cap(leg, [0.035]), "floor": Floor(leg, [0.02]), "collar": Collar(leg, [0.035], [0.02])}
    assert results.keys() == instruments.keys()
    for kind, instrument in instruments.items():
        instrument.set_pricing_engine(pricing_engine)
        tight(instrument.npv(), results[kind]["npv"], reason=kind)
        tight(instrument.result("vega"), results[kind]["vega"], reason=kind)
        for i, (delta, cpp) in enumerate(
            zip(instrument.result("optionletsDelta"), results[kind]["deltas"], strict=True)
        ):
            tight(delta, cpp, reason=f"{kind}, optionlet {i}")
