"""LmFixedVolatilityModel at, between and outside its start times, against C++."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from pquantlib.exceptions import LibraryException
from pquantlib.legacy.libormarketmodels.lm_fixed_vol_model import LmFixedVolatilityModel
from pquantlib.testing.reference_reader import load
from pquantlib.testing.tolerance import exact

_CASES = load("java/legacy/libormarketmodels/lm/fixed/volatility")["cases"]


@pytest.mark.parametrize("case", _CASES, ids=[c["name"] for c in _CASES])
def test_against_cpp(case: dict[str, Any]) -> None:
    p, expected = case["inputs"], case["expected"]
    vols = np.array(p["volatilities"])
    if expected["error"]:
        with pytest.raises(LibraryException) as e:
            LmFixedVolatilityModel(vols, p["start_times"])
        assert str(e.value) == expected["error"]
        return
    model = LmFixedVolatilityModel(vols, p["start_times"])
    assert model.size() == expected["size"]
    for point in expected["points"]:
        t = point["t"]
        if point["error"]:
            with pytest.raises(LibraryException) as e:
                model.volatility(t)
            assert str(e.value) == point["error"]
            continue
        for actual, value in zip(model.volatility(t), point["volatilities"], strict=True):
            exact(float(actual), value)
        for i, value in enumerate(point["single"]):
            # C++ reads before the array for a rate that has started
            if value is not None:
                exact(model.volatility_scalar(i, t), value)
