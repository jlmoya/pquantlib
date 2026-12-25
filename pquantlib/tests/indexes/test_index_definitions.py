"""The definition of every interest-rate index, and the dates it gives over two years, compared with C++.

Reference: migration-harness/references/java/indexes/index/definitions.json
Probe:     migration-harness/cpp/probes/java/indexes/index_definitions_probe.cpp
"""

from __future__ import annotations

import importlib
import pkgutil
from typing import Any

import pytest

import pquantlib.indexes.ibor
import pquantlib.indexes.swap
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.bma_index import BMAIndex
from pquantlib.indexes.ibor_index import IborIndex
from pquantlib.indexes.interest_rate_index import InterestRateIndex
from pquantlib.indexes.swap_index import SwapIndex
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.testing.reference_reader import load
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_CASES: list[dict[str, Any]] = load("java/indexes/index/definitions")["cases"]


def _index_classes() -> dict[str, type[Any]]:
    classes: dict[str, type[Any]] = {"BMAIndex": BMAIndex}
    for package in (pquantlib.indexes.ibor, pquantlib.indexes.swap):
        for module in pkgutil.iter_modules(package.__path__, package.__name__ + "."):
            for name, value in vars(importlib.import_module(module.name)).items():
                if isinstance(value, type) and issubclass(value, InterestRateIndex):
                    classes[name] = value
    return classes


_CLASSES = _index_classes()


def _index(inputs: dict[str, Any]) -> InterestRateIndex:
    cls = _CLASSES[inputs["class"]]
    if inputs["kind"] == "plain":
        return cls()
    if inputs["kind"] == "daily":
        return cls(inputs["settlement_days"])
    return cls(Period(inputs["length"], TimeUnit(inputs["unit"])))


def _describe(index: InterestRateIndex) -> dict[str, Any]:
    result: dict[str, Any] = {
        "name": index.name(),
        "family": index.family_name(),
        "tenor_length": index.tenor().length,
        "tenor_unit": int(index.tenor().units),
        "fixing_days": index.fixing_days(),
        "currency": index.currency().code,
        "calendar": index.fixing_calendar().name(),
        "day_counter": index.day_counter().name(),
    }
    if isinstance(index, IborIndex):
        result["convention"] = int(index.business_day_convention())
        result["end_of_month"] = index.end_of_month()
    if isinstance(index, SwapIndex):
        result["fixed_tenor_length"] = index.fixed_leg_tenor().length
        result["fixed_tenor_unit"] = int(index.fixed_leg_tenor().units)
        result["convention"] = int(index.fixed_leg_convention())
        result["ibor_index"] = index.ibor_index().name()
    valid = ""
    dates: list[str] = []
    count = 0
    first = Date.from_ymd(1, Month.January, 2026).serial
    last = Date.from_ymd(31, Month.December, 2027).serial
    for d in map(Date, range(first, last + 1)):
        ok = index.is_valid_fixing_date(d)
        valid += "1" if ok else "0"
        if ok:
            if count % 4 == 0:
                value = index.value_date(d)
                parts = [value - d]
                if not isinstance(index, SwapIndex):
                    parts.append(index.maturity_date(value) - value)
                parts.append(value - index.fixing_date(value))
                dates.append(":".join(str(p) for p in parts) + " ")
            count += 1
    result["valid"] = valid
    result["dates"] = "".join(dates)
    return result


def _check(actual: dict[str, Any], expected: dict[str, Any]) -> None:
    assert set(actual) == set(expected)
    differences: list[str] = []
    for key, cpp in expected.items():
        if actual[key] == cpp:
            continue
        if key == "valid":
            days = [i for i, (a, c) in enumerate(zip(actual[key], cpp, strict=True)) if a != c]
            first = Date.from_ymd(1, Month.January, 2026)
            differences.append("valid fixing dates: " + " ".join(str(first + i) for i in days))
        else:
            differences.append(f"{key}: C++ {cpp}, port {actual[key]}")
    assert not differences, "\n".join(differences)


@pytest.mark.parametrize("case", _CASES, ids=[c["name"] for c in _CASES])
def test_matches_cpp(case: dict[str, Any]) -> None:
    ObservableSettings().evaluation_date = Date.from_ymd(15, Month.January, 2026)
    expected = case["expected"]
    if "error" in expected:
        with pytest.raises(LibraryException):
            _index(case["inputs"])
        return
    index = _index(case["inputs"])
    _check(_describe(index), expected)
    if isinstance(index, IborIndex | SwapIndex):
        # every curve is attached to a clone, which has to give the same dates
        _check(_describe(index.clone(None)), expected)
