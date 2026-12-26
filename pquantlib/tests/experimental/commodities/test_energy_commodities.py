"""Energy futures and swaps against C++: values, warnings, refusals, recalculation."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from typing import Any, Final

import pytest

from pquantlib.currencies.america import USDCurrency
from pquantlib.currencies.currency import Currency
from pquantlib.currencies.europe import CHFCurrency, EURCurrency, GBPCurrency
from pquantlib.currencies.exchange_rate import ExchangeRate
from pquantlib.currencies.exchange_rate_manager import ExchangeRateManager
from pquantlib.currencies.money import Money
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.experimental.commodities.commodity import Commodity, SecondaryCosts
from pquantlib.experimental.commodities.commodity_curve import CommodityCurve
from pquantlib.experimental.commodities.commodity_index import CommodityIndex
from pquantlib.experimental.commodities.commodity_pricing_helpers import CommodityPricingHelper
from pquantlib.experimental.commodities.commodity_settings import CommoditySettings
from pquantlib.experimental.commodities.commodity_type import NullCommodityType
from pquantlib.experimental.commodities.commodity_unit_cost import CommodityUnitCost
from pquantlib.experimental.commodities.energy_basis_swap import EnergyBasisSwap
from pquantlib.experimental.commodities.energy_commodity import (
    DeliverySchedule,
    EnergyCommodity,
    EnergyCommodityArguments,
    EnergyCommodityEngine,
    EnergyCommodityResults,
    QuantityPeriodicity,
)
from pquantlib.experimental.commodities.energy_future import EnergyFuture
from pquantlib.experimental.commodities.energy_vanilla_swap import EnergyVanillaSwap
from pquantlib.experimental.commodities.payment_term import EventType, PaymentTerm
from pquantlib.experimental.commodities.petroleum_units_of_measure import (
    BarrelUnitOfMeasure,
    GallonUnitOfMeasure,
    LitreUnitOfMeasure,
    MTUnitOfMeasure,
)
from pquantlib.experimental.commodities.pricing_period import PricingPeriod, PricingPeriods
from pquantlib.experimental.commodities.quantity import Quantity
from pquantlib.indexes.index_manager import IndexManager
from pquantlib.instruments.instrument import InstrumentResults
from pquantlib.instruments.swap import SwapArguments
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.generic_engine import GenericEngine
from pquantlib.pricingengines.pricing_engine import PricingEngine, PricingEngineArguments
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.reference_reader import load
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from tests.outcomes import check, outcome

_EXPECTED: Final[dict[str, Any]] = {
    c["name"]: c["expected"] for c in load("java/experimental/commodities/energy/commodities")["cases"]
}
_TYPE: Final = NullCommodityType()
_BARREL: Final = BarrelUnitOfMeasure()
_USD: Final = USDCurrency()
_GBP: Final = GBPCurrency()
_QUANTITY: Final = Quantity(_TYPE, _BARREL, 1000.0)
_WEEK: Final = (30.0, 31.0, 32.0, 33.0, 34.0)
_WRONG: Final[SecondaryCosts] = {"agent": Money(CHFCurrency(), 7.0)}


def _march(day: int) -> Date:
    return Date.from_ymd(day, Month.March, 2020)


@pytest.fixture(autouse=True)
def _markets() -> Iterator[None]:  # pyright: ignore[reportUnusedFunction]
    ObservableSettings().evaluation_date = _march(18)
    settings = CommoditySettings.instance()
    saved = settings.currency, settings.unit_of_measure
    settings.currency, settings.unit_of_measure = _USD, _BARREL
    rates = ExchangeRateManager.instance()
    rates.add(ExchangeRate(EURCurrency(), _USD, 1.1))
    rates.add(ExchangeRate(EURCurrency(), _GBP, 0.9))
    yield
    settings.currency, settings.unit_of_measure = saved
    rates.clear()
    IndexManager().clear_histories()


def _index(
    name: str, fixings: Sequence[float | None], currency: Currency = _USD, filled: bool = True
) -> CommodityIndex:
    dates = [_march(16), _march(19), Date.from_ymd(15, Month.September, 2020)] if filled else None
    prices = [30.0, 35.0, 40.0] if filled else None
    curve = CommodityCurve(
        f"{name} forward", _TYPE, _USD, _BARREL, TARGET(), dates, prices, Actual365Fixed()
    )
    index = CommodityIndex(name, _TYPE, currency, _BARREL, TARGET(), 10.0, curve)
    for i, fixing in enumerate(fixings):
        if fixing is not None:
            index.add_fixing(_march(16) + i, fixing, True)
    return index


def _periods(amount: float) -> PricingPeriods:
    quantity = Quantity(_TYPE, _BARREL, amount)
    return [
        PricingPeriod(_march(15), _march(17), _march(19), quantity),
        PricingPeriod(_march(18), _march(20), _march(31), quantity),
    ]


def _future(index: CommodityIndex, costs: SecondaryCosts | None = None) -> EnergyFuture:
    return EnergyFuture(-1, _QUANTITY, CommodityUnitCost(Money(_USD, 28.0), _BARREL), index, _TYPE, costs)


def _curves() -> tuple[FlatForward, FlatForward, FlatForward]:
    discount, other = (FlatForward.from_rate(_march(18), r, Actual365Fixed()) for r in (0.01, 0.03))
    return discount, other, discount


def _vanilla(
    payer: bool,
    index: CommodityIndex,
    costs: SecondaryCosts | None = None,
    amount: float = 1000.0,
    receive: Currency = _USD,
) -> EnergyVanillaSwap:
    price = Money(_USD, 30.0)
    return EnergyVanillaSwap(
        payer, TARGET(), price, _BARREL, index, _USD, receive, _periods(amount), _TYPE, costs, *_curves()
    )


def _basis(
    to_pay: bool, pay: CommodityIndex, receive: CommodityIndex, costs: SecondaryCosts | None = None
) -> EnergyBasisSwap:
    basis = CommodityUnitCost(Money(_USD, 0.5), _BARREL)
    return EnergyBasisSwap(
        TARGET(), pay, pay, receive, to_pay, _USD, _USD, _periods(1000.0), basis, _TYPE, costs, *_curves()
    )


def _costs() -> SecondaryCosts:
    return {
        "transport": CommodityUnitCost(Money(_GBP, 0.1), _BARREL),
        "agent": Money(EURCurrency(), 7.0),
        "insurance": CommodityUnitCost(Money(_USD, 0.002), GallonUnitOfMeasure()),
        "free": CommodityUnitCost(Money(CHFCurrency(), 0.0), LitreUnitOfMeasure()),
    }


_FUTURES: Final[dict[str, Callable[[], Commodity]]] = {
    "fixed": lambda: _future(_index("f1", _WEEK[:3]), _costs()),
    "in pounds": lambda: _future(_index("f2", _WEEK[:3], _GBP)),
    "old quotes": lambda: _future(_index("f3", _WEEK[:1])),
    "no quote today": lambda: _future(_index("f4", _WEEK[:2])),
    "no quotes": lambda: _future(_index("f5", ())),
    "no exchange rate": lambda: _future(_index("f6", _WEEK[:3]), _WRONG),
    "no conversion": lambda: _future(
        _index("f7", _WEEK[:3]), {"transport": CommodityUnitCost(Money(_USD, 0.1), MTUnitOfMeasure())}
    ),
}
_VANILLA: Final[dict[str, Callable[[], Commodity]]] = {
    "payer": lambda: _vanilla(True, _index("v1", _WEEK), _costs()),
    "receiver": lambda: _vanilla(False, _index("v2", _WEEK)),
    "in pounds": lambda: _vanilla(True, _index("v3", _WEEK[:3]), receive=_GBP),
    "old quotes": lambda: _vanilla(True, _index("v4", _WEEK[:1])),
    "worthless": lambda: _vanilla(True, _index("v5", (30.0, 0.0, 32.0))),
    "a day without a quote": lambda: _vanilla(True, _index("v6", (30.0, None, 32.0))),
    "no quotes": lambda: _vanilla(True, _index("v7", ())),
    "nothing": lambda: _vanilla(True, _index("v8", (), filled=False)),
    "no exchange rate": lambda: _vanilla(True, _index("v9", _WEEK[:3]), _WRONG),
    "nothing to deliver": lambda: _vanilla(True, _index("v10", _WEEK[:3]), amount=0.0),
}
_BASIS: Final[dict[str, Callable[[], Commodity]]] = {
    "to pay": lambda: _basis(
        True, _index("b1", (30.0, 30.0, 31.0, 33.0, 34.0)), _index("b0", _WEEK), _costs()
    ),
    "to receive": lambda: _basis(False, _index("b2", (30.0, 30.0, 31.0, 33.0, 34.0)), _index("b0", _WEEK)),
    "old quotes": lambda: _basis(True, _index("b3", (30.0,)), _index("b4", (29.0,))),
    "worthless": lambda: _basis(True, _index("b5", (30.0, 0.0, 31.0)), _index("b6", (0.0, 30.0, 31.0))),
    "nothing to pay": lambda: _basis(True, _index("b7", (30.0, None, 31.0)), _index("b0", _WEEK)),
    "nothing to receive": lambda: _basis(True, _index("b0", _WEEK), _index("b8", (30.0, None, 31.0))),
    "no quotes": lambda: _basis(True, _index("b0", _WEEK), _index("b9", ())),
    "nothing": lambda: _basis(True, _index("b0", _WEEK), _index("b10", (), filled=False)),
}
_CASES: Final = {"future": _FUTURES, "vanilla swap": _VANILLA, "basis swap": _BASIS}


@pytest.mark.parametrize(("group", "name"), [(g, n) for g, cases in _CASES.items() for n in cases])
def test_prices_and_diagnostics(group: str, name: str) -> None:
    assert _CASES[group].keys() == _EXPECTED[group].keys()
    instrument = _CASES[group][name]()
    actual = {
        "npv": outcome(instrument.npv),
        "errors": [str(e) for e in instrument.pricing_errors],
        "costs": {k: c.value for k, c in instrument.secondary_cost_amounts.items()},
    }
    expected = _EXPECTED[group][name]
    assert actual["errors"] == expected["errors"]
    assert list(actual["costs"]) == list(expected["costs"])
    check(actual, expected, name)


def test_calculated_again() -> None:
    watched, still = _index("w", _WEEK), _index("s", _WEEK)
    instruments = [_future(watched), _vanilla(True, watched), _basis(True, still, watched)]
    values = [[i.npv() for i in instruments]]
    watched.add_fixing(_march(18), 36.0, True)
    values.append([i.npv() for i in instruments])
    ObservableSettings().evaluation_date = _march(17)
    values.append([i.npv() for i in instruments])
    check(values, _EXPECTED["calculated again"]["values"])


def test_pricing_periods() -> None:
    term = PaymentTerm("five days", EventType.PRICING_DATE, 5, TARGET())

    def created(schedule: DeliverySchedule, periodicity: QuantityPeriodicity) -> object:
        def periods() -> list[list[float]]:
            made = CommodityPricingHelper.create_pricing_periods(
                Date.from_ymd(31, Month.January, 2020),
                Date.from_ymd(15, Month.April, 2020),
                _QUANTITY,
                schedule,
                periodicity,
                term,
            )
            return [
                [p.start_date.serial, p.end_date.serial, p.payment_date.serial, p.quantity.amount]
                for p in made
            ]

        return outcome(periods)

    monthly, daily = DeliverySchedule.MONTHLY, DeliverySchedule.DAILY
    actual = {
        "monthly": created(monthly, QuantityPeriodicity.PER_MONTH),
        "daily": created(daily, QuantityPeriodicity.PER_DAY),
        "weekly": created(DeliverySchedule.WEEKLY, QuantityPeriodicity.PER_WEEK),
        "monthly per day": created(monthly, QuantityPeriodicity.PER_DAY),
        "daily per month": created(daily, QuantityPeriodicity.PER_MONTH),
    }
    assert actual.keys() == _EXPECTED["periods"].keys()
    check(actual, _EXPECTED["periods"])


class _Tank(EnergyCommodity):
    def __init__(self) -> None:
        super().__init__(_TYPE)

    def is_expired(self) -> bool:
        return False

    def quantity(self) -> Quantity:
        return Quantity(_TYPE, _BARREL, 3.0)


def _calculate(results: InstrumentResults) -> None:
    results.value = 12.5
    results.error_estimate = 0.25
    results.additional_results["level"] = 0.75


class _TankEngine(EnergyCommodityEngine):
    def calculate(self) -> None:
        _calculate(self._results)


class _OtherEngine[A: PricingEngineArguments, R: InstrumentResults](GenericEngine[A, R]):
    def calculate(self) -> None:
        _calculate(self._results)


def test_an_energy_commodity_with_an_engine() -> None:
    def stored(engine: PricingEngine | None) -> object:
        tank = _Tank()
        if engine is not None:
            tank.set_pricing_engine(engine)
        return outcome(lambda: [tank.npv(), tank.error_estimate(), tank.result("level")])

    check(
        {
            "priced": stored(_TankEngine()),
            "no engine": stored(None),
            "other results": stored(_OtherEngine(EnergyCommodityArguments(), InstrumentResults())),
            "other arguments": stored(_OtherEngine(SwapArguments(), EnergyCommodityResults())),
        },
        _EXPECTED["own engine"],
    )
