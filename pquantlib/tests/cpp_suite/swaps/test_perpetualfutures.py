"""Perpetual futures with constant parameters against the formulas for them.

# C++ parity: test-suite/perpetualfutures.cpp:70-167 (v1.44.1).
"""

from __future__ import annotations

from math import exp

import pytest

from pquantlib.daycounters.actual_actual import ActualActual, Convention
from pquantlib.instruments.perpetual_futures import (
    PerpetualFutures,
    PerpetualFuturesFundingType,
    PerpetualFuturesPayoffType,
)
from pquantlib.pricingengines.futures.discounting_perpetual_futures_engine import (
    DiscountingPerpetualFuturesEngine,
)
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.date import Date
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit
from tests.cpp_suite.utilities import flat_rate

_LINEAR = PerpetualFuturesPayoffType.Linear
_INVERSE = PerpetualFuturesPayoffType.Inverse
_PREVIOUS = PerpetualFuturesFundingType.FundingWithPreviousSpot
_CURRENT = PerpetualFuturesFundingType.FundingWithCurrentSpot

_YEARS_IN_UNIT = {
    TimeUnit.Years: 1.0,
    TimeUnit.Months: 1.0 / 12.0,
    TimeUnit.Weeks: 7.0 / 365.0,
    TimeUnit.Days: 1.0 / 365.0,
    TimeUnit.Hours: 1.0 / 365.0 / 24.0,
    TimeUnit.Minutes: 1.0 / 365.0 / 24.0 / 60.0,
    TimeUnit.Seconds: 1.0 / 365.0 / 24.0 / 60.0 / 60.0,
}


def _expected(
    payoff: PerpetualFuturesPayoffType,
    funding: PerpetualFuturesFundingType,
    frequency: Period,
    s: float,
    r: float,
    q: float,
    k: float,
    i_diff: float,
) -> float:
    """Ackerer, Hugonnier and Jermann, Perpetual Futures Pricing, 2024: equation 12, the end of section 3 and
    proposition 2 for funding at discrete times, propositions 3 and 4 for continuous funding.
    """
    if frequency.length == 0:
        if payoff == _LINEAR:
            return s * (k - i_diff) / (q - r + k)
        return s * (r - q + k) / (k - i_diff)
    dt = frequency.length * _YEARS_IN_UNIT[frequency.units]
    eq, er = exp(q * dt), exp(r * dt)
    if payoff == _LINEAR:
        if funding == _PREVIOUS:
            return s * (k - i_diff) * eq / (eq - er + k * eq)
        return s * (k - i_diff) * er / (eq - er + k * er)
    if funding == _PREVIOUS:
        return s * (er - eq + k * er) / (k - i_diff) / er
    return s * (er - eq + k * eq) / (k - i_diff) / eq


@pytest.mark.parametrize(
    ("payoff", "funding", "months", "k"),
    [
        (_LINEAR, _PREVIOUS, 3, 0.01),
        (_LINEAR, _CURRENT, 3, 0.01),
        (_INVERSE, _PREVIOUS, 3, 0.01),
        (_INVERSE, _CURRENT, 3, 0.01),
        pytest.param(_LINEAR, _PREVIOUS, 3, 0.01, id="linear-previous-spot-repeat"),
        (_LINEAR, _PREVIOUS, 0, 0.2),
        (_INVERSE, _PREVIOUS, 0, 0.2),
    ],
)
def test_perpetual_futures_values(
    payoff: PerpetualFuturesPayoffType, funding: PerpetualFuturesFundingType, months: int, k: float
) -> None:
    s, r, q, i_diff, tolerance = 10000.0, 0.04, 0.02, 0.005, 1.0e-6
    dc = ActualActual(Convention.ISDA)
    today = Date.todays_date()
    frequency = Period(months, TimeUnit.Months)

    trade = PerpetualFutures(payoff, funding, frequency, NullCalendar(), dc)
    trade.set_pricing_engine(
        DiscountingPerpetualFuturesEngine(
            flat_rate(r, dc, today), flat_rate(q, dc, today), SimpleQuote(s), [0.0], [k], [i_diff]
        )
    )
    calculated = trade.npv()
    expected = _expected(payoff, funding, frequency, s, r, q, k, i_diff)
    assert abs(calculated / expected - 1.0) <= tolerance, (calculated, expected)
