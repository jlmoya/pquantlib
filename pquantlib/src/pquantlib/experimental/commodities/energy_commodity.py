"""EnergyCommodity — abstract base for energy commodity instruments.

# C++ parity: ql/experimental/commodities/energycommodity.hpp +
#             energycommodity.cpp (v1.44.1).

Extends the :class:`~pquantlib.experimental.commodities.commodity.Commodity`
base with energy-specific scheduling enums, the per-day position bookkeeping
struct (:class:`EnergyDailyPosition`), and the static UOM/FX conversion +
secondary-cost helpers used by the concrete energy instruments (future /
vanilla swap / basis swap).

# C++ parity notes:
# - The static ``calculateUomConversionFactor`` / ``calculateFxConversionFactor``
#   delegate to the same arithmetic as ``CommodityPricingHelper`` (the C++
#   bodies are duplicated between the two classes). We forward to the helper
#   so there is one implementation rather than two.
# - Futures and swaps calculate their own value. Another energy commodity can
#   be priced by an :class:`EnergyCommodityEngine`.
# - ``EnergyDailyPosition`` is a plain mutable record (C++ ``struct``).
"""

from __future__ import annotations

from abc import ABC
from dataclasses import dataclass, field
from enum import IntEnum

from pquantlib import qassert
from pquantlib.currencies.currency import Currency
from pquantlib.currencies.exchange_rate_manager import ExchangeRateManager
from pquantlib.currencies.money import Money
from pquantlib.experimental.commodities.commodity import Commodity, SecondaryCosts
from pquantlib.experimental.commodities.commodity_settings import CommoditySettings
from pquantlib.experimental.commodities.commodity_type import CommodityType
from pquantlib.experimental.commodities.commodity_unit_cost import CommodityUnitCost
from pquantlib.experimental.commodities.quantity import Quantity
from pquantlib.experimental.commodities.unit_of_measure import UnitOfMeasure
from pquantlib.experimental.commodities.unit_of_measure_conversion_manager import (
    UnitOfMeasureConversionManager,
)
from pquantlib.instruments.instrument import InstrumentResults
from pquantlib.math import ieee
from pquantlib.pricingengines.generic_engine import GenericEngine
from pquantlib.pricingengines.pricing_engine import PricingEngineArguments, PricingEngineResults
from pquantlib.time.date import Date
from pquantlib.utilities.data_formatters import iso_date


class DeliverySchedule(IntEnum):
    """Energy delivery schedule (parity with C++ ``DeliverySchedule``)."""

    CONSTANT = 0
    WINDOW = 1
    HOURLY = 2
    DAILY = 3
    WEEKLY = 4
    MONTHLY = 5
    QUARTERLY = 6
    YEARLY = 7


class QuantityPeriodicity(IntEnum):
    """Quantity periodicity (parity with C++ ``QuantityPeriodicity``)."""

    ABSOLUTE = 0
    PER_HOUR = 1
    PER_DAY = 2
    PER_WEEK = 3
    PER_MONTH = 4
    PER_QUARTER = 5
    PER_YEAR = 6


class PaymentSchedule(IntEnum):
    """Payment schedule (parity with C++ ``PaymentSchedule``)."""

    WINDOW_SETTLEMENT = 0
    MONTHLY_SETTLEMENT = 1
    QUARTERLY_SETTLEMENT = 2
    YEARLY_SETTLEMENT = 3


@dataclass
class EnergyDailyPosition:
    """Per-day position record in an energy swap (parity with the C++ struct)."""

    date: Date = field(default_factory=Date)
    quantity_amount: float = 0.0
    pay_leg_price: float = 0.0
    receive_leg_price: float = 0.0
    risk_delta: float = 0.0
    unrealized: bool = False


class EnergyDailyPositions(dict[Date, EnergyDailyPosition]):
    """Positions by date; printed, a table with the prices, the quantity, the delta and the open quantity."""

    def __str__(self) -> str:
        lines = [f"{'positions':<12}{'pay':>12}{'receive':>12}{'qty':>10}{'delta':>14}{'open':>10}"]
        for date, p in sorted(self.items()):
            open_quantity = p.quantity_amount if p.unrealized else 0.0
            lines.append(
                f"{iso_date(date)}  {p.pay_leg_price:12.6f}{p.receive_leg_price:12.6f}"
                f"{p.quantity_amount:10.2f}{p.risk_delta:14.2f}{open_quantity:10.2f}"
            )
        return "\n".join(lines) + "\n"


class EnergyCommodityArguments(PricingEngineArguments):
    """What an engine gets (parity with C++ ``EnergyCommodity::arguments``)."""

    def __init__(self) -> None:
        super().__init__()
        self.currency: Currency = Currency()
        self.unit_of_measure: UnitOfMeasure = UnitOfMeasure()

    def validate(self) -> None:
        """Everything is accepted."""


class EnergyCommodityResults(InstrumentResults):
    """What an engine gives back (parity with C++ ``EnergyCommodity::results``)."""

    def __init__(self) -> None:
        super().__init__()
        self.npv: float | None = None
        self.currency: Currency = Currency()
        self.unit_of_measure: UnitOfMeasure = UnitOfMeasure()


class EnergyCommodityEngine(GenericEngine[EnergyCommodityArguments, EnergyCommodityResults], ABC):
    """Base class of the engines for energy commodities (parity with C++ ``EnergyCommodity::engine``)."""

    def __init__(self) -> None:
        super().__init__(EnergyCommodityArguments(), EnergyCommodityResults())


class EnergyCommodity(Commodity):
    """Abstract energy commodity instrument (scheduling enums + cost helpers)."""

    # Nested enum aliases for the C++ idiom ``EnergyCommodity.Daily`` etc.
    DeliverySchedule = DeliverySchedule
    QuantityPeriodicity = QuantityPeriodicity
    PaymentSchedule = PaymentSchedule

    def __init__(
        self,
        commodity_type: CommodityType,
        secondary_costs: SecondaryCosts | None = None,
    ) -> None:
        super().__init__(secondary_costs)
        self._commodity_type = commodity_type

    def quantity(self) -> Quantity:
        """Total priced quantity (subclass-specific)."""
        raise NotImplementedError

    @property
    def commodity_type(self) -> CommodityType:
        return self._commodity_type

    def setup_arguments(self, args: PricingEngineArguments) -> None:
        """Only the type is checked: C++ passes nothing on."""
        qassert.require(isinstance(args, EnergyCommodityArguments), "wrong argument type")

    def fetch_results(self, results: PricingEngineResults) -> None:
        super().fetch_results(results)
        qassert.require(isinstance(results, EnergyCommodityResults), "wrong result type")

    # ---- static conversion helpers ----

    @staticmethod
    def calculate_uom_conversion_factor(
        commodity_type: CommodityType,
        from_unit_of_measure: UnitOfMeasure,
        to_unit_of_measure: UnitOfMeasure,
    ) -> float:
        if to_unit_of_measure == from_unit_of_measure:
            return 1.0
        conversion = UnitOfMeasureConversionManager.instance().lookup(
            commodity_type, from_unit_of_measure, to_unit_of_measure
        )
        return conversion.conversion_factor

    @staticmethod
    def calculate_fx_conversion_factor(
        from_currency: Currency,
        to_currency: Currency,
        evaluation_date: Date,
    ) -> float:
        """FX factor, from a stored rate or a chain of stored rates."""
        if from_currency == to_currency:
            return 1.0
        rate = ExchangeRateManager.instance().lookup(from_currency, to_currency, evaluation_date)
        assert rate.rate is not None
        return ieee.divide(1.0, rate.rate) if from_currency == rate.target else rate.rate

    def calculate_unit_cost(
        self,
        commodity_type: CommodityType,
        unit_cost: CommodityUnitCost,
        evaluation_date: Date,
    ) -> float:
        """Unit cost re-expressed in the base currency + base UOM."""
        if unit_cost.amount.value == 0:
            return 0.0
        settings = CommoditySettings.instance()
        uom_factor = self.calculate_uom_conversion_factor(
            commodity_type, unit_cost.unit_of_measure, settings.unit_of_measure
        )
        fx_factor = self.calculate_fx_conversion_factor(
            unit_cost.amount.currency, settings.currency, evaluation_date
        )
        return unit_cost.amount.value * uom_factor * fx_factor

    def calculate_secondary_cost_amounts(
        self,
        commodity_type: CommodityType,
        total_quantity_value: float,
        evaluation_date: Date,
    ) -> None:
        """Populate ``secondary_cost_amounts`` from the configured costs."""
        self._secondary_cost_amounts.clear()
        base_currency = CommoditySettings.instance().currency
        try:
            # C++ parity: both maps are sorted by name.
            for key, cost in sorted(self._secondary_costs.items()):
                if isinstance(cost, CommodityUnitCost):
                    unit_cost = self.calculate_unit_cost(commodity_type, cost, evaluation_date)
                    amount = unit_cost * total_quantity_value
                elif isinstance(cost, Money):
                    fx = self.calculate_fx_conversion_factor(cost.currency, base_currency, evaluation_date)
                    amount = cost.value * fx
                else:
                    continue
                self._secondary_cost_amounts[key] = Money(base_currency, amount)
        except Exception as e:
            qassert.fail(f"error calculating secondary costs: {e}")
