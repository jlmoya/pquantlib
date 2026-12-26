"""Period relations, arithmetic and text on every ordered pair of 30 periods.

Reference: migration-harness/references/v143/time/period.json
Probe:     migration-harness/cpp/probes/v143_time_period/probe.cpp

``Period::operator==`` is ``!(p1 < p2 || p2 < p1)`` (period.hpp), so ``60M == 5Y``
and all zero-length periods are equal, and a pair that cannot be ordered, such as
``1M`` and ``30D``, throws from every relation. A string in the reference is the
message of the C++ exception.
"""

from __future__ import annotations

import operator
from collections.abc import Callable
from typing import Any, Final

import pytest

from pquantlib.exceptions import LibraryException
from pquantlib.testing import reference_reader
from pquantlib.time.period import Period, long_period, short_period
from pquantlib.time.time_unit import TimeUnit

_CPP: Final[dict[str, Any]] = reference_reader.load("v143/time/period")

_RELATIONS: Final[dict[str, Callable[[Period, Period], bool]]] = {
    "lt": operator.lt,
    "eq": operator.eq,
    "ne": operator.ne,
    "gt": operator.gt,
    "le": operator.le,
    "ge": operator.ge,
}


def _p(pair: list[int]) -> Period:
    return Period(pair[0], TimeUnit(pair[1]))


def _outcome(f: Callable[[], Any]) -> Any:
    """What ``f`` returns, or the message of its exception, in the form the probe prints."""
    try:
        value = f()
    except LibraryException as e:
        return str(e)
    # Length and unit, because equality of periods does not tell 60M from 5Y.
    return [value.length, int(value.units)] if isinstance(value, Period) else value


@pytest.mark.parametrize("name", list(_RELATIONS))
def test_relation(name: str) -> None:
    wrong = [
        (str(_p(c["a"])), name, str(_p(c["b"])), got, c[name])
        for c in _CPP["pairs"]
        if (got := _outcome(lambda c=c: _RELATIONS[name](_p(c["a"]), _p(c["b"])))) != c[name]
    ]
    assert not wrong, f"{len(wrong)} of {len(_CPP['pairs'])}, first: {wrong[:5]}"


@pytest.mark.parametrize(("name", "op"), [("add", operator.add), ("sub", operator.sub)])
def test_arithmetic(name: str, op: Callable[[Period, Period], Period]) -> None:
    wrong = [
        (str(_p(c["a"])), name, str(_p(c["b"])), got, c[name])
        for c in _CPP["pairs"]
        if (got := _outcome(lambda c=c: op(_p(c["a"]), _p(c["b"])))) != c[name]
    ]
    assert not wrong, f"{len(wrong)} of {len(_CPP['pairs'])}, first: {wrong[:5]}"


def test_division() -> None:
    for c in _CPP["divisions"]:
        assert _outcome(lambda c=c: _p(c["a"]) // c["n"]) == c["value"], c


def test_normalized_and_text() -> None:
    for c in _CPP["single"]:
        p = _p(c["a"])
        assert _outcome(p.normalized) == c["normalized"], c
        for f, expected in ((short_period, c["short"]), (long_period, c["long"]), (str, c["short"])):
            assert _outcome(lambda f=f, p=p: f(p)) == expected.removeprefix("error: "), c


def test_equal_periods_have_equal_hashes() -> None:
    equal = [(_p(c["a"]), _p(c["b"])) for c in _CPP["pairs"] if c["eq"] == 1]
    assert len(equal) > 30
    for a, b in equal:
        assert hash(a) == hash(b), (repr(a), repr(b))
    five_years = Period(5, TimeUnit.Years)
    assert {five_years: "x"}[Period(60, TimeUnit.Months)] == "x"


def test_periods_that_cannot_be_ordered_live_in_one_set() -> None:
    # Their hashes differ, so the set never has to compare them.
    assert len({Period(1, TimeUnit.Months), Period(30, TimeUnit.Days), Period(4, TimeUnit.Weeks)}) == 3


def test_comparison_with_another_type_is_not_an_error() -> None:
    assert Period(1, TimeUnit.Days) != 1
    assert Period(1, TimeUnit.Days) != None  # noqa: E711 — the operator is what is tested


def test_negative_period_comparison() -> None:
    """# C++ parity: test-suite/period.cpp, testNegativePeriodComparison.

    Negating both periods must reverse their ordering, and must keep undecidable
    comparisons undecidable.
    """

    def less(p1: Period, p2: Period) -> bool | None:
        try:
            return p1 < p2
        except LibraryException:
            return None

    days = (1, 27, 28, 30, 31, 32, 365, 366, 367)
    weeks = (1, 4, 5, 52, 53)
    periods = [
        *(Period(n, TimeUnit.Days) for n in days),
        *(Period(n, TimeUnit.Weeks) for n in weeks),
        *(Period(n, TimeUnit.Months) for n in (1, 2, 12)),
        *(Period(n, TimeUnit.Years) for n in (1, 2)),
    ]
    wrong = [
        (str(p1), str(p2), positive, negative)
        for p1 in periods
        for p2 in periods
        if (positive := less(p1, p2)) != (negative := less(-p2, -p1))
    ]
    assert wrong == []
