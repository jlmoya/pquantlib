"""Numbers in messages look as C++ prints them.

Reference: ``migration-harness/cpp/probes/java/utilities/number_text_probe.cpp``.
"""

from __future__ import annotations

import math
from typing import Any

import pytest

from pquantlib.testing.reference_reader import load
from pquantlib.utilities.data_formatters import ordinal, rate, sequence

_CASES: dict[str, dict[str, Any]] = {c["name"]: c for c in load("java/utilities/number/text")["cases"]}


@pytest.mark.parametrize("name", [n for n in _CASES if n not in ("special", "sequence")])
def test_number_looks_as_in_cpp(name: str) -> None:
    x: float = _CASES[name]["inputs"]["number"]
    texts = {"plain": f"{x:g}", "scientific": f"{x:e}", "rate": rate(x), "digits12": f"{x:.12g}", "digits16": f"{x:.16g}"}
    assert texts == _CASES[name]["expected"]


def test_infinity_and_nan() -> None:
    assert [f"{x:g}" for x in (math.inf, -math.inf, math.nan)] == _CASES["special"]["expected"]


def test_sequence() -> None:
    assert [sequence([]), sequence([1.0, 0.25, 1.0 / 3.0])] == _CASES["sequence"]["expected"]


def test_only_the_first_teens_are_special_ordinals() -> None:
    numbers = (1, 2, 3, 4, 11, 12, 13, 21, 111)
    assert " ".join(map(ordinal, numbers)) == "1st 2nd 3rd 4th 11th 12th 13th 21st 111st"
