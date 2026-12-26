"""The yield functions of CashFlows and BondFunctions, and the curve based ones next to them, compared with C++.

The settlement dates lie before, on and after ex-coupon dates and payment dates: a flow that trades ex-coupon counts
as time but not as money.

Reference: migration-harness/references/java/cashflows/cash/flows/yield.json
Probe:     migration-harness/cpp/probes/java/cashflows/cash_flows_yield_probe.cpp
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import pytest

from pquantlib.cashflows.cash_flow import CashFlow
from pquantlib.cashflows.cash_flows import CashFlows
from pquantlib.cashflows.duration import Duration
from pquantlib.cashflows.fixed_rate_coupon import FixedRateLeg
from pquantlib.cashflows.simple_cash_flow import Redemption, SimpleCashFlow
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.actual_actual import ActualActual
from pquantlib.daycounters.actual_actual import Convention as ActualActualConvention
from pquantlib.daycounters.thirty_360 import Convention as Thirty360Convention
from pquantlib.daycounters.thirty_360 import Thirty360
from pquantlib.exceptions import LibraryException
from pquantlib.instruments.bond import Bond, BondPrice, BondPriceType
from pquantlib.interest_rate import InterestRate
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.bond.bond_functions import BondFunctions
from pquantlib.pricingengines.bond.discounting_bond_engine import DiscountingBondEngine
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.reference_reader import load
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.compounding import Compounding
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit

_CASES: list[dict[str, Any]] = load("java/cashflows/cash/flows/yield")["cases"]
_START = Date.from_ymd(15, Month.March, 2024)
_END = Date.from_ymd(15, Month.March, 2028)

_RATES = {
    "30/360 semiannual": InterestRate(
        0.05, Thirty360(Thirty360Convention.BondBasis), Compounding.Compounded, Frequency.Semiannual
    ),
    "30/360 US annual negative": InterestRate(
        -0.01, Thirty360(Thirty360Convention.USA), Compounding.Compounded, Frequency.Annual
    ),
    "act/act ISMA semiannual": InterestRate(
        0.045, ActualActual(ActualActualConvention.ISMA), Compounding.Compounded, Frequency.Semiannual
    ),
    "act/365 continuous": InterestRate(0.03, Actual365Fixed(), Compounding.Continuous, Frequency.Annual),
    "act/360 simple": InterestRate(0.04, Actual360(), Compounding.Simple, Frequency.Annual),
    "act/365 simple then quarterly": InterestRate(
        0.06, Actual365Fixed(), Compounding.SimpleThenCompounded, Frequency.Quarterly
    ),
    "30/360 semiannual then simple": InterestRate(
        0.05, Thirty360(Thirty360Convention.BondBasis), Compounding.CompoundedThenSimple, Frequency.Semiannual
    ),
}

type _Functions = dict[str, Callable[[], float]]


def _coupons(ex_coupon: bool) -> list[CashFlow]:
    schedule = Schedule.from_rule(
        _START, _END, Period(6, TimeUnit.Months), TARGET(), BusinessDayConvention.Unadjusted,
        BusinessDayConvention.Unadjusted, DateGeneration.Backward, False,
    )
    leg = (
        FixedRateLeg(schedule)
        .with_notionals(100.0)
        .with_coupon_rates(0.04, Actual365Fixed())
        .with_payment_adjustment(BusinessDayConvention.Following)
    )
    if ex_coupon:
        leg.with_ex_coupon_period(
            Period(7, TimeUnit.Days), NullCalendar(), BusinessDayConvention.Unadjusted, False
        )
    return leg.build()


def _leg(name: str) -> list[CashFlow]:
    if name == "empty":
        return []
    if name == "amounts":
        return [
            SimpleCashFlow(-20.0, Date.from_ymd(1, Month.September, 2025)),
            SimpleCashFlow(60.0, Date.from_ymd(16, Month.March, 2026)),
            SimpleCashFlow(80.0, _END),
        ]
    leg = _coupons(name == "ex-coupon")
    if name == "with amounts between the coupons":
        leg.insert(5, SimpleCashFlow(7.0, Date.from_ymd(20, Month.October, 2026)))
        leg.insert(2, SimpleCashFlow(-3.0, Date.from_ymd(2, Month.June, 2025)))
        return [*leg, Redemption(100.0, _END + 20)]
    return [*leg, Redemption(100.0, _END)]


def _cash_flows(
    leg: list[CashFlow], y: InterestRate, include: bool | None, s: Date | None, n: Date | None
) -> _Functions:
    def irr(factor: float) -> float:
        price = factor * CashFlows.npv_yield(leg, y, include, s, n)
        return CashFlows.irr(leg, price, y.day_counter(), y.compounding(), y.frequency(), include, s, n)

    return {
        "npv": lambda: CashFlows.npv_yield(leg, y, include, s, n),
        "bps": lambda: CashFlows.bps_yield(leg, y, include, s, n),
        "simple duration": lambda: CashFlows.duration(leg, y, Duration.Simple, include, s, n),
        "modified duration": lambda: CashFlows.duration(leg, y, Duration.Modified, include, s, n),
        "macaulay duration": lambda: CashFlows.duration(leg, y, Duration.Macaulay, include, s, n),
        "convexity": lambda: CashFlows.convexity(leg, y, include, s, n),
        "basis point value": lambda: CashFlows.basis_point_value(leg, y, include, s, n),
        "yield value of a basis point": lambda: CashFlows.yield_value_basis_point(leg, y, include, s, n),
        "yield": lambda: irr(1.01),
        "yield for a price of the wrong sign": lambda: irr(-1.01),
    }


def _bond_functions(bond: Bond, y: InterestRate, s: Date) -> _Functions:
    def irr(price: BondPrice) -> float:
        return BondFunctions.bond_yield(bond, price, y.day_counter(), y.compounding(), y.frequency(), s)

    return {
        "clean price": lambda: BondFunctions.clean_price_from_yield(bond, y, s),
        "dirty price": lambda: BondFunctions.dirty_price_from_yield(bond, y, s),
        "bps": lambda: BondFunctions.bps_from_yield(bond, y, s),
        "simple duration": lambda: BondFunctions.duration_from_yield(bond, y, Duration.Simple, s),
        "modified duration": lambda: BondFunctions.duration_from_yield(bond, y, Duration.Modified, s),
        "macaulay duration": lambda: BondFunctions.duration_from_yield(bond, y, Duration.Macaulay, s),
        "convexity": lambda: BondFunctions.convexity_from_yield(bond, y, s),
        "basis point value": lambda: BondFunctions.basis_point_value_from_yield(bond, y, s),
        "yield value of a basis point": lambda: BondFunctions.yield_value_basis_point_from_yield(bond, y, s),
        "yield": lambda: irr(BondPrice(97.0, BondPriceType.Clean)),
        "yield for a price of the wrong sign": lambda: irr(BondPrice(-97.0, BondPriceType.Dirty)),
    }


def _curve_functions(leg: list[CashFlow], s: Date, n: Date) -> _Functions:
    curve = FlatForward.from_rate(s, 0.03, Actual365Fixed())
    return {
        "npv": lambda: CashFlows.npv_curve(leg, curve, None, s, n),
        "bps": lambda: CashFlows.bps(leg, curve, None, s, n),
        "atm rate": lambda: CashFlows.atm_rate(leg, curve, None, s, n),
    }


def _engine(bond: Bond, s: Date) -> _Functions:
    bond.set_pricing_engine(DiscountingBondEngine(FlatForward.from_rate(s, 0.03, Actual365Fixed())))
    return {"npv": bond.npv, "settlement value": bond.settlement_value}


def _value(f: Callable[[], float]) -> float | str:
    """The value, or the word the probe writes for what is not a number."""
    try:
        x = f()
    except LibraryException as e:
        return "no root" if "unable to bracket root" in str(e) else "error"
    if math.isnan(x):
        return "nan"
    if math.isinf(x):
        return "inf" if x > 0.0 else "-inf"
    return x


def _compare(group: str, functions: _Functions, cpp: dict[str, float | str], differences: list[str]) -> None:
    assert set(functions) == set(cpp)
    for name, f in functions.items():
        actual, expected = _value(f), cpp[name]
        if isinstance(actual, str) or isinstance(expected, str):
            equal = actual == expected
        else:
            equal = math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-14)
        if not equal:
            differences.append(f"{group} {name}: {actual}, C++ {expected}")


@pytest.mark.parametrize("case", _CASES, ids=[c["name"] for c in _CASES])
def test_matches_cpp(case: dict[str, Any]) -> None:
    inputs, cpp = case["inputs"], case["expected"]
    ObservableSettings().evaluation_date = Date(inputs["evaluation"])
    leg = _leg(inputs["leg"])
    rate = _RATES[inputs["rate"]]
    include = None if inputs["include"] < 0 else inputs["include"] == 1
    settlement = Date(inputs["settlement"]) if inputs["settlement"] else None
    npv_date = Date(inputs["npv"]) if inputs["npv"] else None

    differences: list[str] = []
    _compare("cash flows", _cash_flows(leg, rate, include, settlement, npv_date), cpp["cash flows"], differences)
    if "curve" in cpp:
        assert settlement is not None
        _compare("curve", _curve_functions(leg, settlement, npv_date or settlement), cpp["curve"], differences)
    if "bond" in cpp:
        assert settlement is not None
        bond = Bond(2, TARGET(), _START, _coupons(inputs["leg"] == "ex-coupon"))
        _compare("bond", _bond_functions(bond, rate, settlement), cpp["bond"], differences)
        _compare("bond engine", _engine(bond, settlement), cpp["bond engine"], differences)
    assert not differences, "\n".join(differences)
