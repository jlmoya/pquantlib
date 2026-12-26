"""PiecewiseDefaultCurve on top of a one-factor affine model.

Reference: ``migration-harness/cpp/probes/java/experimental/credit/affine_default_curve_probe.cpp``.
"""

from __future__ import annotations

from typing import Any

import pytest

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.experimental.credit.interpolated_affine_hazard_rate_curve import AffineHazardRate
from pquantlib.math.interpolations.backward_flat import BackwardFlatInterpolation
from pquantlib.math.interpolations.linear import LinearInterpolation
from pquantlib.models.shortrate.onefactor.cox_ingersoll_ross import CoxIngersollRoss
from pquantlib.models.shortrate.onefactor.vasicek import Vasicek
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.credit.default_probability_helpers import SpreadCdsHelper
from pquantlib.termstructures.credit.piecewise_default_curve import PiecewiseDefaultCurve
from pquantlib.termstructures.credit.probability_traits import HazardRate
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.reference_reader import load
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit
from tests.outcomes import check

_CASES: list[dict[str, Any]] = load("java/experimental/credit/affine/default/curve")["cases"]
_TODAY = Date.from_ymd(16, Month.September, 2015)
_SPREADS = [(1, 0.0050), (3, 0.0080), (5, 0.0110), (10, 0.0130)]


def _helpers(quotes: list[SimpleQuote]) -> list[SpreadCdsHelper]:
    discount = FlatForward(_TODAY, 0.03, Actual365Fixed())
    return [
        SpreadCdsHelper(
            quote, Period(years, TimeUnit.Years), 0, TARGET(), Frequency.Quarterly, BusinessDayConvention.Following,
            DateGeneration.TwentiethIMM, Actual360(), 0.4, discount,
        )
        for quote, (years, _) in zip(quotes, _SPREADS, strict=True)
    ]


def _values(curve: PiecewiseDefaultCurve) -> dict[str, Any]:
    times = [0.0, 0.5, 1.0, 2.5, 7.0, 9.75]
    return {
        "data": curve.data(),
        "times": curve.times(),
        "survival": [curve.survival_probability(t) for t in times],
        "density": [curve.default_density(t) for t in times],
        "hazard": [curve.hazard_rate(t) for t in times],
        "conditional": [curve.conditional_survival_probability(t, 10.0, 0.015) for t in times],
        "max date": curve.max_date().serial_number(),
    }


@pytest.mark.parametrize("case", _CASES, ids=[c["name"] for c in _CASES])
def test_the_model_and_the_curve_reproduce_the_market(case: dict[str, Any]) -> None:
    ObservableSettings().evaluation_date = _TODAY
    models = {"cir": lambda: CoxIngersollRoss(0.004, 0.006, 0.5, 0.03), "vasicek": lambda: Vasicek(0.004, 0.1, 0.005, 0.002)}
    interpolators = {"backward flat": BackwardFlatInterpolation, "linear": LinearInterpolation}
    quotes = [SimpleQuote(spread) for _, spread in _SPREADS]
    curve = PiecewiseDefaultCurve(
        AffineHazardRate, _TODAY, _helpers(quotes), Actual365Fixed(),
        interpolator=interpolators[case["inputs"]["interpolator"]], model=models[case["inputs"]["model"]](),
    )
    first = _values(curve)
    quotes[1].set_value(0.0095)
    check({"first": first, "after a quote": _values(curve)}, case["expected"])


def test_the_model_belongs_to_the_affine_traits() -> None:
    """C++ has no such curve: the constructors do not compile."""
    ObservableSettings().evaluation_date = _TODAY
    helpers = _helpers([SimpleQuote(spread) for _, spread in _SPREADS])
    with pytest.raises(LibraryException):
        PiecewiseDefaultCurve(AffineHazardRate, _TODAY, helpers, Actual365Fixed())
    with pytest.raises(LibraryException):
        PiecewiseDefaultCurve(HazardRate, _TODAY, helpers, Actual365Fixed(), model=Vasicek())
    with pytest.raises(LibraryException):
        PiecewiseDefaultCurve(HazardRate, _TODAY, helpers, Actual365Fixed()).conditional_survival_probability(1.0, 2.0, 0.01)
