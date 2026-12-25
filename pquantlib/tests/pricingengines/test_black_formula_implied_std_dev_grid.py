"""The implied standard deviations of the Black formula and the derivatives they use, on a grid with awkward inputs."""

from __future__ import annotations

import math
from typing import Any

import pytest

from pquantlib.exceptions import LibraryException
from pquantlib.payoffs import OptionType
from pquantlib.pricingengines.black_formula import (
    black_formula_implied_std_dev,
    black_formula_implied_std_dev_approximation,
    black_formula_implied_std_dev_approximation_rs,
    black_formula_implied_std_dev_chambers,
    black_formula_implied_std_dev_li_rs,
    black_formula_std_dev_derivative,
    black_formula_std_dev_second_derivative,
)
from pquantlib.testing.reference_reader import load
from pquantlib.testing.tolerance import custom, tight

# Almost no time value is left in these prices. When price, strike or forward change in their last bit, C++'s own
# result moves by 9e-12 (cases 27 and 30), 3e-11 (93), 3e-8 (4 to 6, 119 to 121) or 1e-3 (1, 3 and 118).
_ILL_CONDITIONED = {"1", "3", "4", "5", "6", "27", "30", "93", "118", "119", "120", "121"}


def _check(actual: float, expected: Any, inputs: dict[str, Any]) -> None:
    if isinstance(expected, str):
        cpp = float(expected)
        assert math.isnan(actual) if math.isnan(cpp) else actual == cpp, f"{inputs}: {actual!r}, C++ {expected}"
    else:
        tight(actual, expected, reason=str(inputs))


def _type(inputs: dict[str, Any]) -> OptionType:
    return OptionType.Call if inputs["call"] else OptionType.Put


def _value(function: str, i: dict[str, Any]) -> float:
    if function in ("derivative", "second-derivative"):
        derivative = (
            black_formula_std_dev_derivative
            if function == "derivative"
            else black_formula_std_dev_second_derivative
        )
        return derivative(i["strike"], i["forward"], i["std_dev"], i["discount"], i["displacement"])
    args = (_type(i), i["strike"], i["forward"], i["price"])
    if function == "approximation":
        return black_formula_implied_std_dev_approximation(*args, i["discount"], i["displacement"])
    if function == "rs":
        return black_formula_implied_std_dev_approximation_rs(*args, i["discount"], i["displacement"])
    if function == "chambers":
        return black_formula_implied_std_dev_chambers(*args, i["atm_price"], i["discount"], i["displacement"])
    assert function == "exact"
    return black_formula_implied_std_dev(
        *args, i["discount"], i["displacement"], i["guess"], i["accuracy"], i["max_iterations"]
    )


def test_matches_cpp(subtests: pytest.Subtests) -> None:
    for case in load("java/pricingengines/blackformula/implied/std/dev")["cases"]:
        with subtests.test(case["name"]):
            inputs, function = case["inputs"], case["name"].partition("/")[0]
            if case["expected"] == "throws":
                with pytest.raises(LibraryException):
                    _value(function, inputs)
            else:
                _check(_value(function, inputs), case["expected"], inputs)


def test_li_rs_matches_cpp(subtests: pytest.Subtests) -> None:
    for case in load("java/pricingengines/blackformula/implied/std/dev/li/rs")["cases"]:
        with subtests.test(case["name"]):
            i, expected = case["inputs"], case["expected"]
            args = (_type(i), i["strike"], i["forward"], i["price"])
            if case["name"].startswith("defaults/"):
                tight(black_formula_implied_std_dev_li_rs(*args), expected["4"])
                tight(black_formula_implied_std_dev_li_rs(*args, 0.95), expected["5"])
                tight(black_formula_implied_std_dev_li_rs(*args, 0.95, 3.0), expected["6"])
                continue
            options = (i["discount"], i["displacement"], i["guess"], i["omega"], i["accuracy"], i["max_iterations"])
            if expected == "throws":
                with pytest.raises(LibraryException):
                    black_formula_implied_std_dev_li_rs(*args, *options)
            elif case["name"] in _ILL_CONDITIONED:
                custom(
                    black_formula_implied_std_dev_li_rs(*args, *options),
                    expected,
                    abs_tol=1e-14,
                    rel_tol=1e-8,
                    reason="almost no time value, see above",
                )
            else:
                _check(black_formula_implied_std_dev_li_rs(*args, *options), expected, i)
