"""Simulated catastrophes.

The paths up to the first event do not depend on the library of C++ and are compared with it. The sizes of the events
do, so their distribution is checked as C++ does it (``testBetaRisk`` of test-suite/catbonds.cpp).

Reference: ``migration-harness/cpp/probes/java/instruments/cat_risk_probe.cpp``.
"""

from __future__ import annotations

from typing import Any

import pytest

from pquantlib.exceptions import LibraryException
from pquantlib.instruments.cat_risk import BetaRisk, EventPath
from pquantlib.testing.reference_reader import load
from pquantlib.time.date import Date
from pquantlib.time.month import Month

_CASES: list[dict[str, Any]] = load("java/instruments/cat/risk")["cases"]
_START = Date.from_ymd(16, Month.September, 2015)


@pytest.mark.parametrize("case", [c for c in _CASES if c["name"] == "first event"], ids=lambda c: str(c["inputs"]["years"]))
def test_first_event_matches_cpp(case: dict[str, Any]) -> None:
    risk = BetaRisk(100.0, case["inputs"]["years"], 10.0, 15.0)
    simulation = risk.new_simulation(_START, Date(case["inputs"]["end"]))
    path: EventPath = []
    paths = 0
    while simulation.next_path(path) and not path:
        paths += 1
    assert [paths, path[0][0].serial_number()] == case["expected"]


@pytest.mark.parametrize("case", [c for c in _CASES if c["name"] == "refusal"], ids=lambda c: c["inputs"]["case"])
def test_refusals_match_cpp(case: dict[str, Any]) -> None:
    inputs, expected = case["inputs"], case["expected"]
    if expected is None:
        BetaRisk(inputs["maximum"], 1.0, inputs["mean"], inputs["deviation"])
        return
    with pytest.raises(LibraryException) as e:
        BetaRisk(inputs["maximum"], 1.0, inputs["mean"], inputs["deviation"])
    assert str(e.value) == expected


def test_every_simulation_is_the_same() -> None:
    def paths() -> list[EventPath]:
        simulation = BetaRisk(100.0, 1.0, 10.0, 15.0).new_simulation(_START, _START + 1000)
        result: list[EventPath] = []
        for _ in range(20):
            path: EventPath = []
            assert simulation.next_path(path)
            result.append(path)
        return result

    first = paths()
    assert sum(len(p) for p in first) > 20
    assert paths() == first


def test_beta_risk() -> None:
    """# C++ parity: test-suite/catbonds.cpp, testBetaRisk.

    The bounds are those of C++ with libstdc++; with libc++ it allows 5% and 10% for the sizes.
    """
    n = 1000000
    simulation = BetaRisk(100.0, 100.0, 10.0, 15.0).new_simulation(
        Date.from_ymd(2, Month.January, 2015), Date.from_ymd(2, Month.January, 2018)
    )
    path: EventPath = []
    total = squares = events = events_squares = 0.0
    for _ in range(n):
        assert simulation.next_path(path)
        value = 0.0
        for _, loss in path:
            value += loss
        total += value
        squares += value * value
        events += len(path)
        events_squares += len(path) ** 2
    events_mean, mean = events / n, total / n
    for actual, expected, bound in (
        (events_mean, 3.0 / 100.0, 0.02),
        (events_squares / n - events_mean**2, 3.0 / 100.0, 0.05),
        (mean, 3.0 * 10.0 / 100.0, 0.01),
        (squares / n - mean**2, 3.0 * (15.0**2 + 10.0**2) / 100.0, 0.01),
    ):
        # QL_CHECK_CLOSE: relative to both
        assert abs(actual - expected) <= bound * min(actual, expected)
