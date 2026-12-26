"""Curves fitted to bond prices.

# C++ parity: test-suite/fittedbonddiscountcurve.cpp (v1.44.1).
"""

# pyright: reportPrivateUsage=false

from __future__ import annotations

import math
from typing import override

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.actual_actual import ActualActual, Convention
from pquantlib.exceptions import LibraryException
from pquantlib.instruments.bond import BondPrice, BondPriceType
from pquantlib.instruments.bonds.fixed_rate_bond import FixedRateBond
from pquantlib.instruments.bonds.zero_coupon_bond import ZeroCouponBond
from pquantlib.math.array import Array
from pquantlib.math.optimization.constraint import Constraint, PositiveConstraint
from pquantlib.math.optimization.end_criteria import Type as EndCriteriaType
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.bond.discounting_bond_engine import DiscountingBondEngine
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.yield_.bond_helper import BondHelper
from pquantlib.termstructures.yield_.fitted_bond_discount_curve import FittedBondDiscountCurve, FittingMethod
from pquantlib.termstructures.yield_.nonlinear_fitting_methods import (
    ExponentialSplinesFitting,
    NelsonSiegelFitting,
)
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.canada import Canada
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.compounding import Compounding
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit

_FOLLOWING = BusinessDayConvention.Following


def _years(n: int) -> Period:
    return Period(n, TimeUnit.Years)


def _zero_coupon_helper(years: int, price: float) -> BondHelper:
    today = ObservableSettings().evaluation_date_or_today()
    return BondHelper(SimpleQuote(price), ZeroCouponBond(3, TARGET(), 100.0, today + _years(years)))


def test_evaluation() -> None:
    today = ObservableSettings().evaluation_date_or_today()
    max_date = today + _years(10)
    method = ExponentialSplinesFitting()
    parameters = [-51293.44, -212240.36, 168668.51, 88792.74, 120712.13, -34332.83, -66479.66, 13605.17, 0.0]
    curves = [
        FittedBondDiscountCurve.from_parameters(
            method, parameters, max_date, Actual365Fixed(), reference_date=today
        ),
        FittedBondDiscountCurve.from_parameters(
            method, parameters, max_date, Actual365Fixed(), settlement_days=0, calendar=TARGET()
        ),
    ]
    for curve in curves:
        assert math.isfinite(curve.discount(3.0))
    for curve in curves:
        with pytest.raises(LibraryException, match="past max curve time"):
            curve.discount(12.0)


def test_flat_extrapolation() -> None:
    as_of = Date.from_ymd(15, Month.July, 2019)
    ObservableSettings().evaluation_date = as_of
    day_counter = Actual365Fixed()

    def bond(start: Date, end: Date, first: Date, coupon: float) -> FixedRateBond:
        schedule = Schedule.from_rule(
            start, end, Period(6, TimeUnit.Months), Canada(), _FOLLOWING, _FOLLOWING, DateGeneration.Forward, False, first
        )
        return FixedRateBond(2, 100.0, schedule, [coupon], ActualActual(Convention.ISDA))

    bonds = [
        bond(
            Date.from_ymd(1, Month.February, 2013), Date.from_ymd(3, Month.February, 2020),
            Date.from_ymd(3, Month.August, 2013), 0.046,
        ),
        bond(
            Date.from_ymd(12, Month.June, 2015), Date.from_ymd(12, Month.June, 2020),
            Date.from_ymd(12, Month.December, 2015), 0.0295,
        ),
        bond(
            Date.from_ymd(24, Month.November, 2017), Date.from_ymd(24, Month.November, 2020),
            Date.from_ymd(24, Month.May, 2018), 0.02689,
        ),
        bond(
            Date.from_ymd(21, Month.February, 2017), Date.from_ymd(21, Month.February, 2022),
            Date.from_ymd(21, Month.August, 2017), 0.0338,
        ),
    ]  # fmt: skip
    quotes = [101.2100, 100.6270, 99.9210, 101.6700]
    helpers = [BondHelper(SimpleQuote(quote), b) for quote, b in zip(quotes, bonds, strict=True)]

    # The second method extrapolates flat before the first and after the last bond maturity.
    method1 = NelsonSiegelFitting()
    method2 = NelsonSiegelFitting(
        None, None, None,
        day_counter.year_fraction(as_of, bonds[0].maturity_date()),
        day_counter.year_fraction(as_of, bonds[-1].maturity_date()),
    )  # fmt: skip

    # This guess makes the calibration of the first method go wrong.
    guess = [0.0317, 5.0, -3.6796, 24.1703]

    def make_curve(method: FittingMethod) -> FittedBondDiscountCurve:
        curve = FittedBondDiscountCurve(
            reference_date=as_of, bonds=helpers, day_counter=day_counter, fitting_method=method, accuracy=1e-10,
            max_evaluations=10000, guess=guess,
        )  # fmt: skip
        curve.enable_extrapolation()
        return curve

    curve1, curve2 = make_curve(method1), make_curve(method2)

    def model_prices(curve: FittedBondDiscountCurve) -> list[BondPrice]:
        engine = DiscountingBondEngine(curve)
        prices: list[BondPrice] = []
        for b in bonds:
            b.set_pricing_engine(engine)
            prices.append(BondPrice(b.clean_price(), BondPriceType.Clean))
        return prices

    prices1, prices2 = model_prices(curve1), model_prices(curve2)

    assert curve1.fit_results().error_code() == EndCriteriaType.MaxIterations

    # The fits are of a similar quality.
    cost1 = math.sqrt(curve1.fit_results().minimum_cost_value())
    cost2 = math.sqrt(curve2.fit_results().minimum_cost_value())
    assert abs(cost1 - cost2) < 1e-3

    # Both give reasonable bond yields, but the yields of the first curve are far off: discounting from the evaluation
    # date to the settlement date of the bonds makes up for that.
    def model_yield(i: int, price: BondPrice) -> float:
        return bonds[i].yield_from_price(price, day_counter, Compounding.Continuous, Frequency.NoFrequency)

    def curve_yield(curve: FittedBondDiscountCurve, i: int) -> float:
        t = curve1.time_from_reference(bonds[i].maturity_date())
        return curve.zero_rate(t, Compounding.Continuous).rate()

    for i in range(len(bonds)):
        assert curve_yield(curve1, i) >= 1.0, "expecting huge yield; the test premise might be outdated"
        assert _close_in_percent(model_yield(i, prices2[i]), curve_yield(curve2, i), 1.0), f"bond {i}"

    curve1.reset_guess([0.02, 0.0, 0.0, 0.0])
    assert curve1.fit_results().error_code() == EndCriteriaType.StationaryPoint
    for i in range(len(bonds)):
        assert _close_in_percent(model_yield(i, prices1[i]), curve_yield(curve1, i), 6.0), f"bond {i}"


def _close_in_percent(x: float, y: float, tolerance: float) -> bool:
    return abs(x - y) <= tolerance / 100.0 * min(abs(x), abs(y))


def test_required_guess() -> None:
    helpers = [_zero_coupon_helper(n, price) for n, price in [(1, 99.0), (2, 98.0), (5, 95.0), (10, 90.0)]]
    curve = FittedBondDiscountCurve(
        settlement_days=0, calendar=TARGET(), bonds=helpers, day_counter=Actual365Fixed(),
        fitting_method=NelsonSiegelFitting(None, None, [0.25, 0.25, 0.25, 0.25]), accuracy=1e-10,
        max_evaluations=10000,
    )  # fmt: skip
    with pytest.raises(LibraryException, match="L2 penalty requires a guess"):
        curve.discount(3.0)


def test_guess_size() -> None:
    helpers = [_zero_coupon_helper(n, price) for n, price in [(1, 99.0), (2, 98.0), (5, 95.0), (10, 90.0)]]
    curve = FittedBondDiscountCurve(
        settlement_days=0, calendar=TARGET(), bonds=helpers, day_counter=Actual365Fixed(),
        fitting_method=NelsonSiegelFitting(), accuracy=1e-10, max_evaluations=10000, guess=[0.01, 0.0, 0.0],
    )  # fmt: skip
    with pytest.raises(LibraryException, match="wrong size for guess"):
        curve.discount(3.0)


class _FlatZero(FittingMethod):
    def __init__(self, constraint: Constraint | None = None) -> None:
        super().__init__(constrain_at_zero=True, constraint=constraint)

    @override
    def clone(self) -> _FlatZero:
        clone = self._cloned()
        assert isinstance(clone, _FlatZero)
        return clone

    @override
    def size(self) -> int:
        return 1

    @override
    def _discount_function(self, x: Array, t: float) -> float:
        return math.exp(-float(x[0]) * t)


def test_constraint() -> None:
    helpers = [_zero_coupon_helper(n, price) for n, price in [(1, 101.0), (2, 102.0)]]

    def solution(method: FittingMethod) -> float:
        # The guess is positive, so that the initial value is in the feasible region.
        curve = FittedBondDiscountCurve(
            settlement_days=0, calendar=TARGET(), bonds=helpers, day_counter=Actual365Fixed(), fitting_method=method,
            accuracy=1e-10, max_evaluations=10000, guess=[0.01],
        )  # fmt: skip
        return float(curve.fit_results().solution()[0])

    assert solution(_FlatZero()) < 0.0
    assert solution(_FlatZero(PositiveConstraint())) > 0.0
