"""The bootstrap of a default curve with retries.

# C++ parity: test-suite/defaultprobabilitycurves.cpp (v1.44.1), testIterativeBootstrapRetries.

A default curve from the CDS spreads of a distressed company on 1 April 2020, which are inverted. The default bootstrap
fails. With retries, which extend the bounds, it still fails. With ``dont_throw`` there is a curve.
"""

from __future__ import annotations

from functools import partial
from typing import Any

import pytest

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.math.interpolations.log_interpolation import LogLinear
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.termstructures.bootstrap.iterative_bootstrap import IterativeBootstrap
from pquantlib.termstructures.credit.default_probability_helpers import SpreadCdsHelper
from pquantlib.termstructures.credit.piecewise_default_curve import PiecewiseDefaultCurve
from pquantlib.termstructures.credit.probability_traits import SurvivalProbability
from pquantlib.termstructures.yield_.interpolated_discount_curve import InterpolatedDiscountCurve
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.weekends_only import WeekendsOnly
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_AS_OF = Date.from_ymd(1, Month.April, 2020)

# USD discount factors from Fed funds swaps
_USD = (
    ((1, 4, 2020), 1.000000000),
    ((2, 4, 2020), 0.999955835),
    ((14, 4, 2020), 0.999931070),
    ((21, 4, 2020), 0.999914629),
    ((28, 4, 2020), 0.999902799),
    ((6, 5, 2020), 0.999887990),
    ((5, 6, 2020), 0.999825782),
    ((7, 7, 2020), 0.999764392),
    ((5, 8, 2020), 0.999709076),
    ((8, 9, 2020), 0.999647785),
    ((7, 10, 2020), 0.999594638),
    ((5, 11, 2020), 0.999536198),
    ((7, 12, 2020), 0.999483093),
    ((6, 1, 2021), 0.999419291),
    ((5, 2, 2021), 0.999379417),
    ((5, 3, 2021), 0.999324981),
    ((7, 4, 2021), 0.999262356),
    ((4, 4, 2022), 0.999575101),
    ((3, 4, 2023), 0.996135441),
    ((3, 4, 2024), 0.995228348),
    ((3, 4, 2025), 0.989366687),
    ((5, 4, 2027), 0.979271200),
    ((3, 4, 2030), 0.961150726),
    ((3, 4, 2035), 0.926265361),
    ((3, 4, 2040), 0.891640651),
    ((4, 4, 2050), 0.839314063),
)

_SPREADS = {
    Period(6, TimeUnit.Months): 2.957980250,
    Period(1, TimeUnit.Years): 3.076933100,
    Period(2, TimeUnit.Years): 2.944524520,
    Period(3, TimeUnit.Years): 2.844498960,
    Period(4, TimeUnit.Years): 2.769234420,
    Period(5, TimeUnit.Years): 2.713474100,
}


def test_iterative_bootstrap_retries() -> None:
    ObservableSettings().evaluation_date = _AS_OF
    day_counter = Actual365Fixed()
    usd = InterpolatedDiscountCurve(
        [Date.from_ymd(d, Month(m), y) for (d, m, y), _ in _USD], [v for _, v in _USD], day_counter
    )
    helpers = [
        SpreadCdsHelper(
            spread,
            tenor,
            1,
            WeekendsOnly(),
            Frequency.Quarterly,
            BusinessDayConvention.Following,
            DateGeneration.CDS2015,
            Actual360(),
            0.035,
            usd,
            True,
            True,
            None,
            Actual360(True),
        )
        for tenor, spread in _SPREADS.items()
    ]

    def probability(**arguments: Any) -> float:
        curve = PiecewiseDefaultCurve(
            SurvivalProbability,
            _AS_OF,
            helpers,
            day_counter,
            interpolator=LogLinear(),
            bootstrap=partial(IterativeBootstrap, **arguments),
        )
        return curve.survival_probability(Date.from_ymd(21, Month.December, 2020))

    with pytest.raises(LibraryException, match="1st iteration: failed at 1st alive instrument"):
        probability()

    # A survival probability cannot increase, so the upper bound stays where it is. The third node still cannot be
    # found, because the probability at the second is too low.
    retries: dict[str, Any] = {"max_attempts": 5, "max_factor": 1.0, "min_factor": 10.0}
    with pytest.raises(LibraryException, match="1st iteration: failed at 3rd alive instrument"):
        probability(**retries)

    assert 0.0 < probability(**retries, dont_throw=True, dont_throw_steps=2) < 1.0
