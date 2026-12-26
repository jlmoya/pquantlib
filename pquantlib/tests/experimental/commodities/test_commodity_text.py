"""How the commodity classes and the tables of costs, cash flows, positions and errors print, compared with C++.

Reference: migration-harness/references/java/experimental/commodities/commodity/text.json
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Final

import pytest

from pquantlib.currencies.america import USDCurrency
from pquantlib.currencies.currency import Currency
from pquantlib.currencies.europe import EURCurrency
from pquantlib.currencies.money import Money
from pquantlib.exceptions import LibraryException
from pquantlib.experimental.commodities.commodity import PricingError, PricingErrors, SecondaryCostAmounts
from pquantlib.experimental.commodities.commodity_cash_flow import CommodityCashFlow, CommodityCashFlows
from pquantlib.experimental.commodities.commodity_curve import CommodityCurve
from pquantlib.experimental.commodities.commodity_index import CommodityIndex
from pquantlib.experimental.commodities.commodity_type import CommodityType, NullCommodityType
from pquantlib.experimental.commodities.commodity_unit_cost import CommodityUnitCost
from pquantlib.experimental.commodities.date_interval import DateInterval
from pquantlib.experimental.commodities.energy_commodity import EnergyDailyPosition, EnergyDailyPositions
from pquantlib.experimental.commodities.payment_term import EventType, PaymentTerm
from pquantlib.experimental.commodities.petroleum_units_of_measure import BarrelUnitOfMeasure
from pquantlib.experimental.commodities.quantity import Quantity
from pquantlib.experimental.commodities.unit_of_measure import UnitOfMeasure
from pquantlib.testing.reference_reader import load
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.month import Month

_EXPECTED: Final[dict[str, Any]] = {
    c["name"]: c["expected"] for c in load("java/experimental/commodities/commodity/text")["cases"]
}
_TODAY: Final = Date.from_ymd(16, Month.September, 2015)
_USD: Final = USDCurrency()
_EUR: Final = EURCurrency()
_BARREL: Final = BarrelUnitOfMeasure()
_TYPE: Final = NullCommodityType()


def _text(value: object) -> str:
    try:
        return str(value)
    except LibraryException as e:
        return f"error: {e}"


def _curve(name: str, currency: Currency, basis: CommodityCurve | None = None) -> CommodityCurve:
    dates = [_TODAY, _TODAY + 90]
    curve = CommodityCurve(name, _TYPE, currency, _BARREL, TARGET(), dates, [30.0, 35.0])
    if basis is not None:
        curve.set_basis_of_curve(basis)
    return curve


def _index(currency: Currency, forward: CommodityCurve | None) -> CommodityIndex:
    return CommodityIndex("oil", _TYPE, currency, _BARREL, TARGET(), 10.0, forward)


def _flow(discounted: float, undiscounted: float) -> CommodityCashFlow:
    return CommodityCashFlow(
        _TODAY,
        Money(_USD, discounted),
        Money(_USD, undiscounted),
        Money(_EUR, discounted),
        Money(_EUR, undiscounted),
        0.9,
        0.8,
        True,
    )


def test_curves_and_indexes() -> None:
    plain = _curve("plain", _USD)
    basis = _curve("basis", _USD, plain)
    second = _curve("second", _USD, basis)
    nameless = _curve("nameless", Currency())
    curves = [plain, basis, second, nameless]
    indexes = [
        _index(_USD, None),
        _index(_EUR, plain),
        _index(_USD, second),
        _index(Currency(), None),
        _index(_USD, nameless),
    ]
    assert [_text(c) for c in curves] == _EXPECTED["curves"]
    assert [_text(i) for i in indexes] == _EXPECTED["indexes"]


def test_quantities_and_costs() -> None:
    amounts = [0.0, 1000.0, 1234567.0, 0.1234567, -2.5]
    assert [_text(Quantity(_TYPE, _BARREL, a)) for a in amounts] == _EXPECTED["quantities"]
    costs = [CommodityUnitCost(Money(_USD, a), _BARREL) for a in amounts]
    costs.append(CommodityUnitCost(Money(Currency(), 1.0), _BARREL))
    assert [_text(c) for c in costs] == _EXPECTED["unit costs"]


def test_types() -> None:
    values = [
        CommodityType(),
        _TYPE,
        CommodityType("HO", "Heating Oil"),
        UnitOfMeasure(),
        _BARREL,
        PaymentTerm(),
        PaymentTerm("30 days", EventType.TRADE_DATE, 30, TARGET()),
        DateInterval(),
        DateInterval(_TODAY, _TODAY + 30),
    ]
    assert [_text(v) for v in values] == _EXPECTED["types"]


def test_tables() -> None:
    closed = EnergyDailyPosition(_TODAY, 1000.0, 30.1234567, 31.0, 12.345, False)
    still_open = EnergyDailyPosition(_TODAY + 1, 123456789.125, 1234567.5, -0.25, -5.0, True)
    level = PricingError.Level
    tables: dict[str, object] = {
        "costs 0": SecondaryCostAmounts(),
        "costs 1": SecondaryCostAmounts(transport=Money(_USD, 1234.567), agent=Money(_USD, -7.005)),
        "costs 2": SecondaryCostAmounts(
            {
                "b": Money(_USD, 1.0),
                "a": Money(_EUR, 2.0),
                "a name of more than twenty-eight letters": Money(_USD, 12345678901.25),
            }
        ),
        "costs 3": SecondaryCostAmounts(a=Money(Currency(), 1.0)),
        "cash flows 0": CommodityCashFlows(),
        "cash flows 1": CommodityCashFlows(
            {_TODAY + 60: _flow(99.995, 101.5), _TODAY: _flow(-1234567.891, -1234568.0)}
        ),
        "cash flows 2": CommodityCashFlows({Date.from_ymd(1, Month.January, 2020): _flow(12345678901234567.0, 0.0)}),
        "positions 0": EnergyDailyPositions(),
        "positions 1": EnergyDailyPositions({_TODAY + 1: still_open, _TODAY: closed}),
        "errors 0": PricingErrors(),
        "errors 1": PricingErrors(
            [
                PricingError(level.INFO, "a"),
                PricingError(level.WARNING, "b", "why"),
                PricingError(level.ERROR, "c", "how"),
                PricingError(level.FATAL, "d"),
            ]
        ),
    }
    for name, table in tables.items():
        assert _text(table) == _EXPECTED[name], name


@pytest.mark.parametrize(
    "make",
    [
        lambda: _curve("nameless", Currency()),
        lambda: _index(Currency(), None),
        CommodityUnitCost,
        Quantity,
        CommodityType,
        UnitOfMeasure,
        PaymentTerm,
        DateInterval,
    ],
)
def test_representation_of_objects_without_data(make: Callable[[], object]) -> None:
    assert type(make()).__name__ in repr(make())
