"""Currencies.

# C++ parity: test-suite/currency.cpp (v1.44.1).
"""

from __future__ import annotations

from pquantlib.currencies.currency import Currency
from pquantlib.math.rounding import Rounding


def test_bespoke_constructor() -> None:
    custom = Currency("Some Currency", "CCY", 100, "#", "", 100, Rounding())
    assert not custom.empty()
    assert custom.name == "Some Currency"
    assert custom.code == "CCY"
    assert custom.symbol == "#"
