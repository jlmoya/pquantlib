"""Compares everything a VanillaOption reports with what the probes write through ``option_results.hpp``."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import pytest

from pquantlib.exceptions import LibraryException
from pquantlib.instruments.vanilla_option import VanillaOption
from pquantlib.testing.tolerance import tight


def check_number(actual: float, expected: Any, what: str) -> None:
    """Compare with a number, or with "NaN", "Infinity" and "-Infinity", which JSON cannot hold."""
    if isinstance(expected, str):
        cpp = float(expected)
        assert math.isnan(actual) if math.isnan(cpp) else actual == cpp, f"{what}: {actual!r}, C++ {expected}"
    else:
        tight(actual, expected, reason=what)


def check_option(
    option: VanillaOption,
    expected: dict[str, Any],
    name: str,
    check: Callable[[float, Any, str], None] = check_number,
) -> None:
    """Every result of the option; "absent" is one that the engine does not provide."""
    if "throws" in expected:
        with pytest.raises(LibraryException):
            option.npv()
        return
    for key, value in expected.items():
        result = getattr(option, key)
        if value == "absent":
            with pytest.raises(LibraryException, match="not provided"):
                result()
        else:
            check(result(), value, f"{name}: {key}")
