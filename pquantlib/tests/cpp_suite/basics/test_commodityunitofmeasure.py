"""Units of measure of commodities.

# C++ parity: test-suite/commodityunitofmeasure.cpp (v1.44.1). ``testCommodityType`` is in
tests/experimental/commodities/test_commodity_type.py.
"""

from __future__ import annotations

from pquantlib.experimental.commodities.commodity_type import NullCommodityType
from pquantlib.experimental.commodities.petroleum_units_of_measure import (
    BarrelUnitOfMeasure,
    GallonUnitOfMeasure,
    KilolitreUnitOfMeasure,
    LitreUnitOfMeasure,
    MBUnitOfMeasure,
)
from pquantlib.experimental.commodities.quantity import Quantity, close
from pquantlib.experimental.commodities.unit_of_measure_conversion import UnitOfMeasureConversion
from pquantlib.experimental.commodities.unit_of_measure_conversion_manager import (
    UnitOfMeasureConversionManager,
)


def test_direct() -> None:
    commodity = NullCommodityType()
    mb = MBUnitOfMeasure()
    barrel = BarrelUnitOfMeasure()
    gallon = GallonUnitOfMeasure()
    litre = LitreUnitOfMeasure()
    kilolitre = KilolitreUnitOfMeasure()
    manager = UnitOfMeasureConversionManager()

    wrong: list[str] = []
    # source, target and factor of the conversion, the units that are looked up, and the unit of the converted quantity
    for source, target, factor, lookup_source, lookup_target, unit in (
        (mb, barrel, 1000, barrel, mb, mb),
        (barrel, gallon, 42, barrel, gallon, gallon),
        (barrel, litre, 158.987, barrel, litre, litre),
        (kilolitre, barrel, 6.28981, barrel, kilolitre, kilolitre),
        (gallon, mb, 42000, gallon, mb, mb),
        (litre, gallon, 3.78541, gallon, litre, litre),
    ):
        quantity = Quantity(commodity, unit, 1000)
        actual = UnitOfMeasureConversion(commodity, source, target, factor).convert(quantity)
        looked_up = manager.lookup(commodity, lookup_source, lookup_target, UnitOfMeasureConversion.Type.DIRECT)
        calculated = looked_up.convert(quantity)
        if not close(calculated, actual):
            wrong.append(f"{lookup_source.code} to {lookup_target.code}: {calculated}, expected {actual}")
    assert not wrong, "\n".join(wrong)
