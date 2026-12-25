"""Survival probabilities that the credit adapters integrate themselves.

Probe source: migration-harness/cpp/probes/v143_ts_creditquadrature/probe.cpp
Reference:    migration-harness/references/v143/ts/creditquadrature.json
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.math.interpolations.linear import LinearInterpolation
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.credit.default_density_structure import DefaultDensityStructure
from pquantlib.termstructures.credit.default_probability_term_structure import (
    DefaultProbabilityTermStructure,
)
from pquantlib.termstructures.credit.factor_spreaded_hazard_rate_curve import (
    FactorSpreadedHazardRateCurve,
)
from pquantlib.termstructures.credit.hazard_rate_structure import HazardRateStructure
from pquantlib.termstructures.credit.interpolated_hazard_rate_curve import InterpolatedHazardRateCurve
from pquantlib.termstructures.credit.spreaded_hazard_rate_curve import SpreadedHazardRateCurve
from pquantlib.testing import reference_reader, tolerance
from pquantlib.time.date import Date
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_REF: dict[str, Any] = reference_reader.load("v143/ts/creditquadrature")
_TODAY = Date(_REF["reference_date"])


class _Hazard(HazardRateStructure):
    def __init__(self, f: Callable[[float], float] | None) -> None:
        super().__init__(reference_date=_TODAY, day_counter=Actual365Fixed())
        self._f = f

    def max_date(self) -> Date:
        return Date.max_date()

    def _hazard_rate_impl(self, t: float) -> float:
        return super()._hazard_rate_impl(t) if self._f is None else self._f(t)


class _Density(DefaultDensityStructure):
    def __init__(self, f: Callable[[float], float]) -> None:
        super().__init__(reference_date=_TODAY, day_counter=Actual365Fixed())
        self._f = f

    def max_date(self) -> Date:
        return Date.max_date()

    def _default_density_impl(self, t: float) -> float:
        return self._f(t)


_FUNCTIONS: dict[tuple[str, str], Callable[[float], float]] = {
    ("hazard", "flat"): lambda _: 0.03,
    ("hazard", "linear"): lambda t: 0.01 + 0.004 * t,
    ("hazard", "decaying"): lambda t: 0.02 + 0.08 * math.exp(-t),
    ("hazard", "step"): lambda t: 0.01 if t < 2.0 else 0.05,
    ("hazard", "zero"): lambda _: 0.0,
    ("density", "flat"): lambda _: 0.03,
    ("density", "decaying"): lambda t: 0.05 * math.exp(-0.05 * t),
    ("density", "used up"): lambda _: 0.15,
}


def _curve(kind: str, name: str) -> DefaultProbabilityTermStructure:
    if kind == "hazard":
        return _Hazard(_FUNCTIONS[kind, name])
    if kind == "density":
        return _Density(_FUNCTIONS[kind, name])
    dates = [_TODAY] + [_TODAY + Period(n, TimeUnit.Years) for n in (1, 5, 10)]
    base = InterpolatedHazardRateCurve(
        dates, [0.01, 0.015, 0.03, 0.02], Actual365Fixed(), interpolator=LinearInterpolation
    )
    if name == "spread":
        return SpreadedHazardRateCurve(base, SimpleQuote(0.01))
    return FactorSpreadedHazardRateCurve(base, SimpleQuote(0.5))


@pytest.mark.parametrize("case", _REF["cases"], ids=lambda c: f"{c['kind']}, {c['name']}")
def test_matches_cpp(case: dict[str, Any]) -> None:
    curve = _curve(case["kind"], case["name"])
    for t, survival, density, hazard in case["points"]:
        tolerance.tight(curve.survival_probability(t, True), survival, reason=f"survival, t = {t}")
        tolerance.tight(curve.default_density(t, True), density, reason=f"density, t = {t}")
        tolerance.tight(curve.hazard_rate(t, True), hazard, reason=f"hazard, t = {t}")


def test_a_curve_without_hazard_rates_fails() -> None:
    curve = _Hazard(None)
    message = r"hazardRateImpl\(\) must be implemented by a class derived from HazardRateStructure"
    for t in (0.0, 1.0):
        with pytest.raises(LibraryException, match=message):
            curve.survival_probability(t)
