"""FloatFloatSwaption — an option to enter into a FloatFloatSwap.

# C++ parity: ql/instruments/floatfloatswaption.{hpp,cpp}.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pquantlib import qassert
from pquantlib.event import SimpleEvent
from pquantlib.exercise import Exercise
from pquantlib.instruments.float_float_swap import FloatFloatSwap, FloatFloatSwapArguments
from pquantlib.instruments.instrument import InstrumentResults
from pquantlib.instruments.swap import SwapType
from pquantlib.instruments.swaption import (
    NULL_SWAPTION_PAYOFF,
    SettlementMethod,
    SettlementType,
    check_settlement_type_and_method_consistency,
)
from pquantlib.option import Option, OptionArguments
from pquantlib.patterns.observer import observe
from pquantlib.pricingengines.pricing_engine import PricingEngineArguments
from pquantlib.pricingengines.swaption.basket_generating_engine import (
    BasketGeneratingEngine,
    CalibrationBasketType,
)

if TYPE_CHECKING:
    from pquantlib.indexes.swap_index import SwapIndex
    from pquantlib.models.swaption_helper import SwaptionHelper
    from pquantlib.termstructures.volatility.swaption.swaption_volatility_structure import (
        SwaptionVolatilityStructure,
    )


class FloatFloatSwaptionArguments(FloatFloatSwapArguments, OptionArguments):
    """# C++ parity: ``FloatFloatSwaption::arguments`` (floatfloatswaption.hpp:78-85)."""

    def __init__(self) -> None:
        FloatFloatSwapArguments.__init__(self)
        OptionArguments.__init__(self)
        self.swap: FloatFloatSwap | None = None
        self.settlement_type: SettlementType = SettlementType.Physical
        self.settlement_method: SettlementMethod = SettlementMethod.PhysicalOTC

    def validate(self) -> None:
        """# C++ parity: ``FloatFloatSwaption::arguments::validate`` (floatfloatswaption.cpp:63-69)."""
        FloatFloatSwapArguments.validate(self)
        qassert.require(self.swap is not None, "underlying cms swap not set")
        qassert.require(self.exercise is not None, "exercise not set")
        check_settlement_type_and_method_consistency(self.settlement_type, self.settlement_method)


class FloatFloatSwaptionResults(InstrumentResults):
    """The results of any instrument, as in C++."""


class FloatFloatSwaption(Option):
    """# C++ parity: ``class FloatFloatSwaption`` (floatfloatswaption.hpp:40-75)."""

    def __init__(
        self,
        swap: FloatFloatSwap,
        exercise: Exercise,
        settlement_type: SettlementType = SettlementType.Physical,
        settlement_method: SettlementMethod = SettlementMethod.PhysicalOTC,
    ) -> None:
        super().__init__(NULL_SWAPTION_PAYOFF, exercise)
        self._swap: FloatFloatSwap = swap
        self._settlement_type: SettlementType = settlement_type
        self._settlement_method: SettlementMethod = settlement_method
        observe(self, swap)
        # An expired swaption does not calculate its swap, which would then not forward later notifications;
        # so a change of the evaluation date that brings the swaption back to life would be missed.
        swap.always_forward_notifications()

    def is_expired(self) -> bool:
        """# C++ parity: ``FloatFloatSwaption::isExpired`` (floatfloatswaption.cpp:44-46)."""
        return SimpleEvent(self._exercise.dates()[-1]).has_occurred()

    def setup_arguments(self, args: PricingEngineArguments) -> None:
        """# C++ parity: ``FloatFloatSwaption::setupArguments`` (floatfloatswaption.cpp:48-61)."""
        self._swap.setup_arguments(args)
        qassert.require(isinstance(args, FloatFloatSwaptionArguments), "wrong argument type")
        assert isinstance(args, FloatFloatSwaptionArguments)
        args.swap = self._swap
        args.exercise = self._exercise
        args.settlement_type = self._settlement_type
        args.settlement_method = self._settlement_method

    def calibration_basket(
        self,
        standard_swap_base: SwapIndex,
        swaption_volatility: SwaptionVolatilityStructure,
        basket_type: CalibrationBasketType = CalibrationBasketType.MaturityStrikeByDeltaGamma,
    ) -> list[SwaptionHelper]:
        """Standard swaptions to calibrate the model of the engine to, one for each exercise date left.

        # C++ parity: ``FloatFloatSwaption::calibrationBasket`` (floatfloatswaption.cpp:71-88).
        """
        engine = self._engine
        qassert.require(
            isinstance(engine, BasketGeneratingEngine), "engine is not a basket generating engine"
        )
        assert engine is not None
        assert isinstance(engine, BasketGeneratingEngine)
        engine.reset()
        arguments = engine.get_arguments()
        self.setup_arguments(arguments)
        arguments.validate()
        return engine.calibration_basket(self._exercise, standard_swap_base, swaption_volatility, basket_type)

    # --- inspectors ------------------------------------------------------

    def type(self) -> SwapType:
        return self._swap.type()

    def underlying_swap(self) -> FloatFloatSwap:
        return self._swap

    def settlement_type(self) -> SettlementType:
        return self._settlement_type

    def settlement_method(self) -> SettlementMethod:
        return self._settlement_method


__all__ = [
    "FloatFloatSwaption",
    "FloatFloatSwaptionArguments",
    "FloatFloatSwaptionResults",
]
