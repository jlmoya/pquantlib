"""InterestRate with every compounding, its texts, and the yield measures of cash flows, against C++."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

import pytest

from pquantlib.cashflows.cash_flows import CashFlows
from pquantlib.cashflows.duration import Duration
from pquantlib.cashflows.simple_cash_flow import SimpleCashFlow
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.actual_actual import ActualActual, Convention
from pquantlib.exceptions import LibraryException
from pquantlib.interest_rate import InterestRate
from pquantlib.testing import reference_reader, tolerance
from pquantlib.time.compounding import Compounding
from pquantlib.time.date import Date
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month

_CASES: dict[str, Any] = {
    c["name"]: c["expected"] for c in reference_reader.load("java/termstructures/interest/rate")["cases"]
}


def _check(action: Callable[[], float], expected: Any) -> None:
    if isinstance(expected, str):
        with pytest.raises(LibraryException, match=f"^{re.escape(expected)}$"):
            action()
    else:
        tolerance.tight(action(), expected)


def _check_factors(c: dict[str, Any]) -> None:
    dc, compounding, f, t = Actual360(), Compounding[c["compounding"]], Frequency(c["frequency"]), c["time"]
    _check(lambda: InterestRate(0.04, dc, compounding, f).compound_factor(t), c["compoundFactor"])
    _check(lambda: InterestRate(-0.01, dc, compounding, f).discount_factor(t), c["discountFactor"])
    for r, suffix in ((0.04, ""), (-0.01, "OfNegativeRate")):

        def rate(r: float = r) -> InterestRate:
            return InterestRate(r, dc, compounding, f)

        _check(lambda rate=rate: rate().discount_factor_first_derivative(t), c[f"firstDerivative{suffix}"])
        _check(lambda rate=rate: rate().discount_factor_second_derivative(t), c[f"secondDerivative{suffix}"])
    _check(lambda: InterestRate.implied_rate(1.03, dc, compounding, f, t).rate(), c["impliedRate"])
    _check(lambda: InterestRate.implied_rate(1.0, dc, compounding, f, t).rate(), c["impliedFromOne"])


@pytest.mark.parametrize("compounding", list(Compounding))
def test_factors(compounding: Compounding) -> None:
    cases = [c for c in _CASES["factors"] if c["compounding"] == compounding.name]
    assert cases
    for c in cases:
        _check_factors(c)


def test_dates() -> None:
    e = _CASES["dates"]
    d1, d2 = Date.from_ymd(15, Month.January, 2026), Date.from_ymd(20, Month.May, 2026)
    r1, r2 = Date.from_ymd(1, Month.January, 2026), Date.from_ymd(1, Month.July, 2026)
    isma, simple, annual = ActualActual(Convention.ISMA), Compounding.Simple, Frequency.Annual
    rate = InterestRate(0.05, isma, Compounding.Compounded, Frequency.Semiannual)
    _check(lambda: rate.compound_factor_dates(d1, d2, r1, r2), e["compoundFactor"])
    _check(lambda: rate.compound_factor_dates(d1, d1, r1, r2), e["compoundFactorOfNoTime"])
    _check(lambda: rate.compound_factor_dates(d2, d1, r1, r2), e["compoundFactorBackwards"])
    _check(lambda: rate.discount_factor_dates(d1, d2, r1, r2), e["discountFactor"])
    _check(lambda: rate.discount_factor_dates(d2, d1, r1, r2), e["discountFactorBackwards"])
    implied = InterestRate.implied_rate_dates
    _check(
        lambda: implied(1.02, isma, Compounding.Compounded, Frequency.Quarterly, d1, d2, r1, r2).rate(),
        e["impliedRate"],
    )
    _check(lambda: implied(1.02, Actual360(), simple, annual, d2, d1).rate(), e["impliedRateBackwards"])
    equivalent = rate.equivalent_rate_dates
    _check(
        lambda: equivalent(isma, Compounding.Continuous, annual, d1, d2, r1, r2).rate(), e["equivalentRate"]
    )
    _check(
        lambda: equivalent(Actual360(), simple, annual, d1, d1, r1, r2).rate(), e["equivalentRateOfNoTime"]
    )
    _check(
        lambda: equivalent(Actual360(), simple, annual, d2, d1, r1, r2).rate(), e["equivalentRateBackwards"]
    )
    _check(lambda: InterestRate.null().compound_factor(1.0), e["nullRateHasNoFactor"])


def test_texts() -> None:
    rates = [InterestRate.null(), InterestRate(0.0, Actual360(), Compounding.Simple, Frequency.Annual)]
    order = (
        Compounding.Simple,
        Compounding.Compounded,
        Compounding.Continuous,
        Compounding.SimpleThenCompounded,
        Compounding.CompoundedThenSimple,
    )
    rates += [InterestRate(0.0312345678, Actual365Fixed(), c, Frequency.Quarterly) for c in order]
    assert [str(r) for r in rates] == _CASES["texts"]


def _check_measures(c: dict[str, Any], leg: list[SimpleCashFlow], today: Date) -> None:
    dc, compounding, frequency = Actual365Fixed(), Compounding[c["compounding"]], Frequency(c["frequency"])
    y = InterestRate(0.035, dc, compounding, frequency)
    dates = False, today, today
    _check(lambda: CashFlows.npv_yield(leg, y, *dates), c["npv"])
    _check(lambda: CashFlows.duration(leg, y, Duration.Simple, *dates), c["simpleDuration"])
    _check(lambda: CashFlows.duration(leg, y, Duration.Modified, *dates), c["modifiedDuration"])
    _check(lambda: CashFlows.duration(leg, y, Duration.Macaulay, *dates), c["macaulayDuration"])
    _check(lambda: CashFlows.convexity(leg, y, *dates), c["convexity"])
    _check(lambda: CashFlows.basis_point_value(leg, y, *dates), c["basisPointValue"])
    _check(lambda: CashFlows.yield_value_basis_point(leg, y, *dates), c["yieldValueBasisPoint"])
    _check(
        lambda: CashFlows.irr(leg, 101.0, dc, compounding, frequency, *dates, 1.0e-12, 100, 0.05), c["yield"]
    )


def test_measures_of_cash_flows() -> None:
    today = Date.from_ymd(15, Month.May, 2026)
    leg = [
        SimpleCashFlow(3.0, Date.from_ymd(1, Month.July, 2026)),
        SimpleCashFlow(4.0, Date.from_ymd(15, Month.November, 2026)),
        SimpleCashFlow(5.0, Date.from_ymd(20, Month.May, 2027)),
        SimpleCashFlow(104.0, Date.from_ymd(15, Month.May, 2029)),
    ]
    for c in _CASES["measures"]:
        _check_measures(c, leg, today)
