"""The probabilities of ending in the money, also without deviation or with a displaced strike of zero."""

from __future__ import annotations

import pytest

from pquantlib.exceptions import LibraryException
from pquantlib.payoffs import OptionType
from pquantlib.pricingengines.black_formula import (
    bachelier_black_formula_asset_itm_probability,
    black_formula_asset_itm_probability,
    black_formula_cash_itm_probability,
)
from pquantlib.testing.reference_reader import load
from pquantlib.testing.tolerance import tight


@pytest.mark.parametrize("name", ["cash", "asset", "bachelier"])
def test_matches_cpp(name: str) -> None:
    for case in load("v143/pe/itmprobability")["cases"]:
        args = (
            OptionType.Call if case["call"] else OptionType.Put,
            case["strike"],
            case["forward"],
            case["std_dev"],
        )

        def value(
            args: tuple[OptionType, float, float, float] = args, displacement: float = case["displacement"]
        ) -> float:
            if name == "bachelier":
                return bachelier_black_formula_asset_itm_probability(*args)
            if name == "cash":
                return black_formula_cash_itm_probability(*args, displacement)
            return black_formula_asset_itm_probability(*args, displacement)

        if case[name] == "throws":
            with pytest.raises(LibraryException):
                value()
        else:
            tight(value(), case[name], reason=str(case))
