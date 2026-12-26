"""The tree engines of short-rate models after a change of the model, against C++.

Another model, other parameters, another curve; and the spread that a lattice on a given grid keeps. The reference links
handles where this test sets the model of an engine or the rate of a curve.

Reference: ``migration-harness/cpp/probes/java/pricingengines/short_rate_tree_engines_probe.cpp``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from pquantlib.cashflows.ibor_coupon import IborLeg
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.exercise import BermudanExercise, EuropeanExercise
from pquantlib.indexes.ibor.euribor import Euribor
from pquantlib.instruments.bond import BondPrice, BondPriceType
from pquantlib.instruments.callability import Callability, CallabilityType
from pquantlib.instruments.callable_bond import CallableBond, CallableFixedRateBond, CallableZeroCouponBond
from pquantlib.instruments.cap_floor import Cap, CapFloor, Collar, Floor
from pquantlib.instruments.swap import SwapType
from pquantlib.instruments.swaption import Swaption
from pquantlib.instruments.vanilla_swap import VanillaSwap
from pquantlib.models.shortrate.onefactor.black_karasinski import BlackKarasinski
from pquantlib.models.shortrate.onefactor.cox_ingersoll_ross import CoxIngersollRoss
from pquantlib.models.shortrate.onefactor.hull_white import HullWhite
from pquantlib.models.shortrate.twofactor.g2 import G2
from pquantlib.pricingengines.bond.tree_callable_bond_engine import (
    TreeCallableFixedRateBondEngine,
    TreeCallableZeroCouponBondEngine,
)
from pquantlib.pricingengines.capfloor.tree_capfloor_engine import TreeCapFloorEngine
from pquantlib.pricingengines.swap.tree_swap_engine import TreeVanillaSwapEngine
from pquantlib.pricingengines.swaption.tree_swaption_engine import TreeSwaptionEngine
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing import reference_reader
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.compounding import Compounding
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_grid import TimeGrid
from pquantlib.time.time_unit import TimeUnit
from tests.outcomes import check, outcome

_CASES: dict[str, Any] = {
    c["name"]: c["expected"] for c in reference_reader.load("java/pricingengines/short/rate/tree/engines")["cases"]
}
_TODAY = Date.from_ymd(16, Month.September, 2015)
_CALENDAR = TARGET()
_DC = Actual365Fixed()
_BOND_BASIS = Thirty360(Convention.BondBasis)
_MODIFIED = BusinessDayConvention.ModifiedFollowing
_EXPIRY = _CALENDAR.advance(_TODAY, 1, TimeUnit.Years)
_START = _CALENDAR.advance(_EXPIRY, 2, TimeUnit.Days)


def _schedule(tenor: Period) -> Schedule:
    end = _CALENDAR.advance(_START, 5, TimeUnit.Years)
    return Schedule.from_rule(
        _START, end, tenor, _CALENDAR, _MODIFIED, _MODIFIED, DateGeneration.Forward, False
    )


_ANNUAL = _schedule(Period(1, TimeUnit.Years))
_SEMIANNUAL = _schedule(Period(6, TimeUnit.Months))
_GRID = TimeGrid.with_mandatory_and_steps([_DC.year_fraction(_TODAY, d) for d in (_EXPIRY, *_SEMIANNUAL.dates)], 40)
_CIR = CoxIngersollRoss(0.03, 0.04, 0.3, 0.05)
_OTHER = np.array([0.02, 0.01])


class _Market:
    def __init__(self) -> None:
        self.rate = SimpleQuote(0.03)
        self.curve = FlatForward(_TODAY, self.rate, _DC)
        self.euribor = Euribor(Period(6, TimeUnit.Months), self.curve)

    def hull_white(self, a: float, sigma: float) -> HullWhite:
        return HullWhite(self.curve, a, sigma)

    def swap(self) -> VanillaSwap:
        return VanillaSwap(
            SwapType.Payer, 1.0e6, _ANNUAL, 0.031, _BOND_BASIS, _SEMIANNUAL, self.euribor, 0.0, Actual360()
        )

    def check_curves(self, name: str, npv: Callable[[], float]) -> None:
        self.rate.set_value(0.035)
        _compare(name + "other curve", npv)
        self.rate.set_value(0.03)
        _compare(name + "first curve again", npv)


def _compare(name: str, f: Callable[[], object]) -> None:
    check(outcome(f), _CASES[name], name)


@pytest.mark.parametrize("name", ["european swaption/", "bermudan swaption/"])
def test_swaptions(name: str) -> None:
    market = _Market()
    dates = [_EXPIRY, _ANNUAL.dates[1], _ANNUAL.dates[3]]
    exercise = EuropeanExercise(_EXPIRY) if name.startswith("european") else BermudanExercise(dates)
    swaption = Swaption(market.swap(), exercise)
    engine = TreeSwaptionEngine(None, 40)
    swaption.set_pricing_engine(engine)
    _compare(name + "empty handle", swaption.npv)
    engine.set_model(market.hull_white(0.05, 0.008))
    _compare(name + "first model", swaption.npv)
    second = market.hull_white(0.1, 0.012)
    engine.set_model(second)
    _compare(name + "second model", swaption.npv)
    second.set_params(_OTHER)
    _compare(name + "other parameters", swaption.npv)
    engine.set_model(BlackKarasinski(market.curve, 0.1, 0.2))
    _compare(name + "black-karasinski", swaption.npv)
    engine.set_model(_CIR)
    _compare(name + "cir without a curve", swaption.npv)
    swaption.set_pricing_engine(TreeSwaptionEngine(_CIR, 40, market.curve))
    _compare(name + "cir", swaption.npv)
    third = market.hull_white(0.05, 0.008)
    swaption.set_pricing_engine(TreeSwaptionEngine(third, _GRID))
    _compare(name + "grid", swaption.npv)
    third.set_params(_OTHER)
    _compare(name + "grid, other parameters", swaption.npv)


@pytest.mark.parametrize("name", ["cap/", "floor/", "collar/"])
def test_caps_and_floors(name: str) -> None:
    market = _Market()
    leg = IborLeg(_SEMIANNUAL, market.euribor).with_notionals(1.0e6).with_payment_day_counter(Actual360()).build()
    instrument: CapFloor = {
        "cap/": lambda: Cap(leg, [0.032]),
        "floor/": lambda: Floor(leg, [0.028]),
        "collar/": lambda: Collar(leg, [0.035], [0.025]),
    }[name]()
    for case, steps in ((name, 40), (name + "grid, ", _GRID)):
        model = market.hull_white(0.05, 0.008)
        instrument.set_pricing_engine(TreeCapFloorEngine(model, steps))
        _compare(case + "model", instrument.npv)
        model.set_params(_OTHER)
        _compare(case + "other parameters", instrument.npv)
        market.check_curves(case, instrument.npv)
    instrument.set_pricing_engine(TreeCapFloorEngine(_CIR, 40, market.curve))
    _compare(name + "cir", instrument.npv)
    instrument.set_pricing_engine(TreeCapFloorEngine(_CIR, 40))
    _compare(name + "cir without a curve", instrument.npv)
    instrument.set_pricing_engine(TreeCapFloorEngine(None, 40))
    _compare(name + "without a model", instrument.npv)


def _callable_bond(coupons: bool) -> CallableBond:
    def right(price: float, type_: CallabilityType, date: Date) -> Callability:
        return Callability(BondPrice(price, BondPriceType.Clean), type_, date)

    call, put = CallabilityType.Call, CallabilityType.Put
    dates = _ANNUAL.dates
    if coupons:
        rights = [right(100.0, call, dates[1]), right(100.0, call, dates[2]), right(100.0, put, dates[4])]
        return CallableFixedRateBond(2, 100.0, _ANNUAL, [0.035], _BOND_BASIS, _MODIFIED, 100.0, _START, rights)
    return CallableZeroCouponBond(
        2, 100.0, _CALENDAR, dates[-1], _BOND_BASIS, _MODIFIED, 100.0, _START, [right(95.0, call, dates[3])]
    )


@pytest.mark.parametrize("name", ["callable bond/", "callable zero/"])
def test_callable_bonds(name: str) -> None:
    market = _Market()
    bond = _callable_bond(name == "callable bond/")
    engine_type = TreeCallableFixedRateBondEngine if name == "callable bond/" else TreeCallableZeroCouponBondEngine

    def with_spread() -> float:
        return bond.clean_price_oas(0.01, market.curve, _DC, Compounding.Continuous, Frequency.Annual)

    for case, steps in ((name, 40), (name + "grid, ", _GRID)):
        model = market.hull_white(0.05, 0.008)
        bond.set_pricing_engine(engine_type(model, steps))
        _compare(case + "model", bond.npv)
        _compare(case + "settlement value", bond.settlement_value)
        model.set_params(_OTHER)
        _compare(case + "other parameters", bond.npv)
        market.check_curves(case, bond.npv)
        _compare(case + "with a spread", with_spread)
        _compare(case + "after the spread", bond.npv)
        bond.recalculate()
        _compare(case + "after the spread, calculated again", bond.npv)
        model.set_params(_OTHER)
        _compare(case + "after the spread, same parameters again", bond.npv)
    bond.set_pricing_engine(TreeCallableFixedRateBondEngine(_CIR, 40, market.curve))
    _compare(name + "cir", bond.npv)
    bond.set_pricing_engine(TreeCallableFixedRateBondEngine(_CIR, 40))
    _compare(name + "cir without a curve", bond.npv)
    bond.set_pricing_engine(TreeCallableFixedRateBondEngine(None, 40))
    _compare(name + "without a model", bond.npv)
    bond.set_pricing_engine(TreeCallableFixedRateBondEngine(G2(market.curve, 0.1, 0.01, 0.2, 0.012, -0.6), 12))
    _compare(name + "g2 with a spread", with_spread)


def test_swap() -> None:
    market = _Market()
    swap = market.swap()
    for case, steps in (("swap/", 40), ("swap/grid, ", _GRID)):
        model = market.hull_white(0.05, 0.008)
        swap.set_pricing_engine(TreeVanillaSwapEngine(model, steps))
        _compare(case + "model", swap.npv)
        model.set_params(_OTHER)
        _compare(case + "other parameters", swap.npv)
        market.check_curves(case, swap.npv)
    swap.set_pricing_engine(TreeVanillaSwapEngine(_CIR, 40, market.curve))
    _compare("swap/cir", swap.npv)
    swap.set_pricing_engine(TreeVanillaSwapEngine(_CIR, 40))
    _compare("swap/cir without a curve", swap.npv)
    swap.set_pricing_engine(TreeVanillaSwapEngine(None, 40))
    _compare("swap/without a model", swap.npv)


@pytest.mark.parametrize(
    ("name", "engine"),
    [
        ("swaption/", TreeSwaptionEngine),
        ("cap/", TreeCapFloorEngine),
        ("callable bond/", TreeCallableFixedRateBondEngine),
        ("swap/", TreeVanillaSwapEngine),
    ],
)
def test_construction_is_refused(name: str, engine: Callable[..., object]) -> None:
    _compare(name + "no steps", lambda: engine(_CIR, 0))
    _compare(name + "grid without a model", lambda: engine(None, _GRID))
