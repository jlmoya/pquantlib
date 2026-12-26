"""Default-probability curves.

# C++ parity: test-suite/defaultprobabilitycurves.cpp (v1.44.1).

The consistency cases are in ``termstructures/credit/test_default_curve_consistency.py``, testIterativeBootstrapRetries
is in ``test_iterative_bootstrap_retries.py`` next to it, and testJumps in ``termstructures/test_jumps.py``.
"""

from __future__ import annotations

import math

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.math.interpolations.backward_flat import BackwardFlat
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.credit.default_probability_helpers import SpreadCdsHelper
from pquantlib.termstructures.credit.flat_hazard_rate import FlatHazardRate
from pquantlib.termstructures.credit.piecewise_default_curve import PiecewiseDefaultCurve
from pquantlib.termstructures.credit.probability_traits import HazardRate
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.frequency import Frequency
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_TOLERANCE = 1.0e-10


def test_default_probability() -> None:
    day_counter = Actual360()
    calendar = TARGET()
    today = ObservableSettings().evaluation_date_or_today()
    curve = FlatHazardRate(today, SimpleQuote(0.0100), day_counter)
    errors: list[str] = []

    def check(what: str, calculated: float, expected: float) -> None:
        if not abs(calculated - expected) <= _TOLERANCE:
            errors.append(f"{start} to {end}: {what} {calculated}, expected {expected}")

    end = today
    for _ in range(20):
        start = end
        end = calendar.advance(end, 1, TimeUnit.Years)
        between = curve.default_probability(end) - curve.default_probability(start)
        check("probability between two dates", curve.default_probability(start, end), between)

        t1 = day_counter.year_fraction(today, start)
        t2 = day_counter.year_fraction(today, end)
        check("probability until a time", curve.default_probability(t2), curve.default_probability(end))
        check(
            "probability between two times", curve.default_probability(t1, t2), curve.default_probability(start, end)
        )
    assert not errors, "\n".join(errors)


def test_flat_hazard_rate() -> None:
    hazard_rate = 0.0100
    day_counter = Actual360()
    calendar = TARGET()
    today = ObservableSettings().evaluation_date_or_today()
    curve = FlatHazardRate(today, SimpleQuote(hazard_rate), day_counter)
    errors: list[str] = []
    end = today
    for _ in range(20):
        end = calendar.advance(end, 1, TimeUnit.Years)
        t = day_counter.year_fraction(today, end)
        expected = 1.0 - math.exp(-hazard_rate * t)
        calculated = curve.default_probability(t)
        if not abs(calculated - expected) <= _TOLERANCE:
            errors.append(f"{end}: calculated {calculated}, expected {expected}")
    assert not errors, "\n".join(errors)


def test_single_instrument_bootstrap() -> None:
    day_counter = Thirty360(Convention.BondBasis)
    today = ObservableSettings().evaluation_date_or_today()
    helper = SpreadCdsHelper(
        0.005, Period(2, TimeUnit.Years), 0, TARGET(), Frequency.Quarterly, BusinessDayConvention.Following,
        DateGeneration.TwentiethIMM, day_counter, 0.4, FlatForward.from_rate(today, 0.06, Actual360()),
    )  # fmt: skip
    curve = PiecewiseDefaultCurve(HazardRate, today, [helper], day_counter, interpolator=BackwardFlat())
    curve.recalculate()
