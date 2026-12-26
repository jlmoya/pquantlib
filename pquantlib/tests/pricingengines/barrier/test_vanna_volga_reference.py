"""Vanna-volga engines for one and for two barriers.

Reference: ``migration-harness/cpp/probes/java/pricingengines/vanna_volga_probe.cpp``.
"""

from __future__ import annotations

from typing import Any

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.exercise import EuropeanExercise
from pquantlib.instruments.barrier_option import BarrierOption, BarrierType
from pquantlib.instruments.double_barrier_option import DoubleBarrierOption, DoubleBarrierType
from pquantlib.instruments.one_asset_option import OneAssetOption
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.barrier.vanna_volga_barrier_engine import VannaVolgaBarrierEngine
from pquantlib.pricingengines.barrier.vanna_volga_double_barrier_engine import (
    VannaVolgaDoubleBarrierEngine,
)
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.delta_vol_quote import AtmType, DeltaType, DeltaVolQuote
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing import tolerance
from pquantlib.testing.reference_reader import load
from pquantlib.time.date import Date
from pquantlib.time.month import Month

_CASES: dict[str, Any] = {c["name"]: c for c in load("java/pricingengines/vanna/volga")["cases"]}
_TODAY = Date.from_ymd(16, Month.September, 2015)
_ONE_BARRIER = {
    "up out": (BarrierType.UpOut, 1.15),
    "up in": (BarrierType.UpIn, 1.15),
    "down out": (BarrierType.DownOut, 0.85),
    "down in": (BarrierType.DownIn, 0.85),
    "up out, passed": (BarrierType.UpOut, 0.99),
    "down in, passed": (BarrierType.DownIn, 1.01),
}
_TWO_BARRIERS = {
    "out": (DoubleBarrierType.KnockOut, 0.8),
    "in": (DoubleBarrierType.KnockIn, 0.8),
    "in, passed": (DoubleBarrierType.KnockIn, 1.01),
}


# The engines take second differences with steps of 1e-4. Exact with the maths library of the reference; one unit in the
# last place of its functions, as between two libraries, moves a price by up to 1.1e-10 of the spot.
_NOISE = 3e-10


def _check(option: OneAssetOption, expected: Any, spot: float, name: str) -> None:
    if isinstance(expected, str):
        with pytest.raises(LibraryException) as e:
            option.npv()
        assert str(e.value) == expected, name
        return
    actual = {"value": option.npv(), **option.additional_results()}
    for key, value in expected.items():
        tolerance.custom(
            actual[key], value, abs_tol=_NOISE * spot, rel_tol=1e-12, reason=f"second differences, {name}: {key}"
        )


@pytest.mark.parametrize("name", list(_CASES))
def test_matches_cpp(name: str) -> None:
    ObservableSettings().evaluation_date = _TODAY
    inputs, expected = _CASES[name]["inputs"], _CASES[name]["expected"]
    spot, days = inputs["spot"], inputs["days"]
    t = days / 365.0
    put, atm, call = inputs["vols"]
    vols = (
        DeltaVolQuote.atm(SimpleQuote(atm), DeltaType.Fwd, t, AtmType.AtmDeltaNeutral),
        DeltaVolQuote(-0.25, SimpleQuote(put), t, DeltaType.Fwd),
        DeltaVolQuote(0.25, SimpleQuote(call), t, DeltaType.Fwd),
    )
    domestic, foreign = (FlatForward.from_rate(_TODAY, inputs[k], Actual365Fixed()) for k in ("domestic", "foreign"))
    exercise = EuropeanExercise(_TODAY + days)
    payoff = PlainVanillaPayoff(OptionType.Call if name.endswith("call") else OptionType.Put, 0.98 * spot)
    adapt, with_smile = inputs["adapt"], inputs["with smile"]
    for kind, (barrier_type, level) in _ONE_BARRIER.items():
        option = BarrierOption(barrier_type, level * spot, 0.0, payoff, exercise)
        option.set_pricing_engine(
            VannaVolgaBarrierEngine(*vols, SimpleQuote(spot), domestic, foreign, adapt, with_smile)
        )
        _check(option, expected["one barrier"][kind], spot, kind)
    for kind, (double_type, low) in _TWO_BARRIERS.items():
        double = DoubleBarrierOption(double_type, low * spot, 1.2 * spot, 0.0, payoff, exercise)
        double.set_pricing_engine(
            VannaVolgaDoubleBarrierEngine(*vols, SimpleQuote(spot), domestic, foreign, adapt, with_smile)
        )
        _check(double, expected["two barriers"][kind], spot, f"two barriers, {kind}")
