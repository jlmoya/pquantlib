"""Dates that are found for year fractions.

Probe source: migration-harness/cpp/probes/java/time/year_fraction_to_date_probe.cpp
Reference:    migration-harness/references/java/time/year/fraction/to/date.json

The two other tests are those of test-suite/daycounters.cpp of v1.44.1.
"""

from __future__ import annotations

from typing import Any, Final

import pytest

from pquantlib.daycounters import actual_365_fixed, thirty_360
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_364 import Actual364
from pquantlib.daycounters.actual_365_25 import Actual36525
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.actual_366 import Actual366
from pquantlib.daycounters.actual_actual import ActualActual
from pquantlib.daycounters.actual_actual import Convention as ActualActualConvention
from pquantlib.daycounters.business_252 import Business252
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.daycounters.simple_day_counter import SimpleDayCounter
from pquantlib.daycounters.thirty_360 import Thirty360
from pquantlib.daycounters.thirty_365 import Thirty365
from pquantlib.daycounters.year_fraction_to_date import round_to_day_start, year_fraction_to_date
from pquantlib.math.closeness import close_enough
from pquantlib.math.constants import QL_EPSILON
from pquantlib.testing import reference_reader
from pquantlib.time.date import Date
from pquantlib.time.month import Month

_CASES: Final[dict[str, dict[str, Any]]] = {
    c["name"]: c for c in reference_reader.load("java/time/year/fraction/to/date")["cases"]
}
_COUNTERS: Final[dict[str, DayCounter]] = {
    "Actual365Fixed": Actual365Fixed(),
    "Actual365Fixed, no leap": Actual365Fixed(actual_365_fixed.Convention.NoLeap),
    "Actual360": Actual360(),
    "Actual360, last day": Actual360(True),
    "Actual36525": Actual36525(),
    "Actual364": Actual364(),
    "Actual366, last day": Actual366(True),
    "ActualActual, ISDA": ActualActual(ActualActualConvention.ISDA),
    "ActualActual, ISMA": ActualActual(ActualActualConvention.ISMA),
    "ActualActual, AFB": ActualActual(ActualActualConvention.AFB),
    "Business252": Business252(),
    "Thirty360, USA": Thirty360(thirty_360.Convention.USA),
    "Thirty360, BondBasis": Thirty360(thirty_360.Convention.BondBasis),
    "Thirty360, European": Thirty360(thirty_360.Convention.European),
    "Thirty360, Italian": Thirty360(thirty_360.Convention.Italian),
    "Thirty360, German": Thirty360(thirty_360.Convention.German),
    "Thirty365": Thirty365(),
    "SimpleDayCounter": SimpleDayCounter(),
}


@pytest.mark.parametrize("name", list(_COUNTERS))
def test_dates_match_cpp(name: str) -> None:
    dc = _COUNTERS[name]
    inputs = _CASES[name]["inputs"]
    reference = Date(inputs["reference"])
    expected = iter(int(x) for x in _CASES[name]["expected"].split())
    wrong: list[tuple[int, float, int, int, int]] = []
    for i in inputs["days"]:
        t = dc.year_fraction(reference, reference + i)
        following = dc.year_fraction(reference, reference + (i + 1))
        for p in inputs["parts"]:
            for e in inputs["epsilons"]:
                time = t + p * (following - t) + e * QL_EPSILON
                found, cpp = year_fraction_to_date(dc, reference, time) - reference, next(expected)
                if found != cpp:
                    wrong.append((i, p, e, found, cpp))
    assert next(expected, None) is None
    assert not wrong, f"{len(wrong)}, first: {wrong[:5]}"


def test_round_to_day_start() -> None:
    serial = _CASES["round to the start of the day"]["expected"]
    assert round_to_day_start(Date(serial)) == Date(serial)


_BULK: Final[list[DayCounter]] = [
    Actual365Fixed(),
    Actual365Fixed(actual_365_fixed.Convention.NoLeap),
    Actual360(),
    Actual360(True),
    Actual36525(),
    Actual36525(True),
    Actual364(),
    Actual366(),
    Actual366(True),
    *(ActualActual(c) for c in ActualActualConvention),
    Business252(),
    *(Thirty360(c) for c in thirty_360.Convention),
    Thirty365(),
    SimpleDayCounter(),
]


def test_year_fraction_2_date_bulk() -> None:
    """# C++ parity: test-suite/daycounters.cpp, testYearFraction2DateBulk."""
    for dc in _BULK:
        for i in range(-360, 730):
            today = Date.from_ymd(1, Month.January, 2020) + i
            target = today + i
            t = dc.year_fraction(today, target)
            inverse = year_fraction_to_date(dc, today, t)
            t_new = dc.year_fraction(today, inverse)
            assert close_enough(t, t_new), f"{dc.name()}: {today} {target} {inverse} {t - t_new}"


def test_year_fraction_2_date_rounding() -> None:
    """# C++ parity: test-suite/daycounters.cpp, testYearFraction2DateRounding."""
    d1, d2 = Date.from_ymd(1, Month.February, 2023), Date.from_ymd(17, Month.February, 2124)
    for dc in (Thirty360(thirty_360.Convention.USA), Actual360(True)):
        t = dc.year_fraction(d1, d2)
        offset = 0.0
        while offset < 1 + 1e-10:
            inverse = year_fraction_to_date(dc, d1, t + offset / 360)
            assert inverse == (d2 if offset < 0.4999 else d2 + 1), f"{dc.name()}: {offset}"
            offset += 0.05
