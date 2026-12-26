"""Rounding of large amounts and with every precision, compared with C++.

Reference: migration-harness/references/java/math/rounding.json
"""

from __future__ import annotations

import math

from pquantlib.math.rounding import Rounding, Type
from pquantlib.testing import reference_reader


def test_every_kind_and_precision_matches_cpp() -> None:
    different: list[str] = []
    for case in reference_reader.load("java/math/rounding")["cases"]:
        inputs = case["inputs"]
        rounding = Rounding(inputs["precision"], Type[inputs["type"]], inputs["digit"])
        for value, cpp in zip(inputs["values"], map(float, case["expected"]), strict=True):
            rounded = rounding(value)
            if rounded != cpp and not (math.isnan(rounded) and math.isnan(cpp)):
                different.append(f"{case['name']}, {value}: {rounded}, C++ {cpp}")
    assert different == []
