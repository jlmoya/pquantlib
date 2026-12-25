"""Both Bachelier implied volatilities, Jaeckel's and Choi's, from the money to far outside it."""

from __future__ import annotations

import math

import pytest

from pquantlib.exceptions import LibraryException
from pquantlib.payoffs import OptionType
from pquantlib.pricingengines.black_formula import (
    bachelier_black_formula_implied_vol,
    bachelier_black_formula_implied_vol_choi,
)
from pquantlib.testing.reference_reader import load
from pquantlib.testing.tolerance import tight


@pytest.mark.parametrize("name", ["exact", "choi"])
def test_matches_cpp(name: str, subtests: pytest.Subtests) -> None:
    function = (
        bachelier_black_formula_implied_vol if name == "exact" else bachelier_black_formula_implied_vol_choi
    )
    for case in load("java/pricingengines/blackformula/bachelier/implied/vol/grid")["cases"]:
        with subtests.test(case["name"]):
            i, expected = case["inputs"], case["expected"][name]
            args = (
                OptionType.Call if i["call"] else OptionType.Put,
                i["strike"],
                i["forward"],
                i["tte"],
                i["price"],
                i["discount"],
            )
            if expected == "throws":
                with pytest.raises(LibraryException):
                    function(*args)
            elif isinstance(expected, str):
                cpp, actual = float(expected), function(*args)
                assert math.isnan(actual) if math.isnan(cpp) else actual == cpp, f"{i}: {actual!r}, C++ {expected}"
            else:
                tight(function(*args), expected, reason=str(i))
