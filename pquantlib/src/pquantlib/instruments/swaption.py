"""Swaption — option on a fixed-vs-floating interest rate swap.

# C++ parity: ql/instruments/swaption.{hpp,cpp} (v1.42.1).

C++ ``Swaption`` is an ``Option`` (which itself is an ``Instrument``)
that carries a ``FixedVsFloatingSwap`` underlying and a settlement
configuration (Physical / Cash * PhysicalOTC / PhysicalCleared /
CollateralizedCashPrice / ParYieldCurve). The settlement enums are
nested under a ``Settlement`` struct in C++; PQuantLib promotes them
to free ``SettlementType`` / ``SettlementMethod`` IntEnums per
Python's flat-namespace convention.

The C++ engine API expects ``Swaption::arguments``, a
multi-inheritance carrier of ``FixedVsFloatingSwap::arguments`` and
``Option::arguments``. PQuantLib mirrors that with
``SwaptionArguments`` — it carries the same fields plus the swap
reference + settlement.

Divergences from C++:

- C++ uses ``Payoff = nullptr`` (no payoff for a swaption — the swap
  itself plays that role). PQuantLib mirrors this by passing a
  shared ``_NullSwaptionPayoff`` sentinel to ``Option.__init__``.
  ``setup_arguments`` overwrites the bundled payoff to ``None`` so
  no engine ever sees it.
- C++ nests ``PriceType`` in the class; here it is ``SwaptionPriceType``.
"""

from __future__ import annotations

from enum import IntEnum
from typing import TYPE_CHECKING, Any

from pquantlib import qassert
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.event import SimpleEvent
from pquantlib.exercise import Exercise
from pquantlib.instruments.fixed_vs_floating_swap import (
    FixedVsFloatingSwap,
    FixedVsFloatingSwapArguments,
)
from pquantlib.instruments.instrument import InstrumentResults
from pquantlib.instruments.swap import SwapType
from pquantlib.math.solvers1d.newton_safe import NewtonSafe
from pquantlib.option import Option, OptionArguments
from pquantlib.payoffs import Payoff
from pquantlib.pricingengines.pricing_engine import PricingEngineArguments
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.volatility_type import VolatilityType

if TYPE_CHECKING:
    from pquantlib.pricingengines.swaption.black_swaption_engine import BlackStyleSwaptionEngine
    from pquantlib.termstructures.protocols import YieldTermStructureProtocol


class SettlementType(IntEnum):
    """Whether a swaption settles physically or in cash.

    # C++ parity: ``Settlement::Type`` in swaption.hpp:41-42 (v1.42.1).
    """

    Physical = 0
    Cash = 1

    def __str__(self) -> str:
        return "Delivery" if self is SettlementType.Physical else "Cash"


class SwaptionPriceType(IntEnum):
    """Whether a price is paid today or at the exercise date.

    # C++ parity: ``Swaption::PriceType`` in swaption.hpp:90.
    """

    Spot = 0
    Forward = 1


class SettlementMethod(IntEnum):
    """How the settlement actually happens.

    # C++ parity: ``Settlement::Method`` in swaption.hpp:43-48 (v1.42.1).
    """

    PhysicalOTC = 0
    PhysicalCleared = 1
    CollateralizedCashPrice = 2
    ParYieldCurve = 3

    def __str__(self) -> str:
        return self.name


def check_settlement_type_and_method_consistency(
    settlement_type: SettlementType, settlement_method: SettlementMethod
) -> None:
    """Reject (Physical, ParYieldCurve)-style invalid combinations.

    # C++ parity: ``Settlement::checkTypeAndMethodConsistency`` in
    # swaption.cpp:207-220 (v1.42.1).
    """
    if settlement_type == SettlementType.Physical:
        qassert.require(
            settlement_method
            in (SettlementMethod.PhysicalOTC, SettlementMethod.PhysicalCleared),
            "invalid settlement method for physical settlement",
        )
    if settlement_type == SettlementType.Cash:
        qassert.require(
            settlement_method
            in (
                SettlementMethod.CollateralizedCashPrice,
                SettlementMethod.ParYieldCurve,
            ),
            "invalid settlement method for cash settlement",
        )


class _NullSwaptionPayoff(Payoff):
    """Placeholder payoff for swaptions.

    # C++ parity: C++ passes ``ext::shared_ptr<Payoff>()`` (a null
    # shared_ptr) to ``Option(payoff, exercise)``. ``Option`` stores
    # it but the engines never call into the swaption payoff — the
    # swap itself defines the cashflow structure. PQuantLib uses a
    # sentinel ``Payoff`` subclass so ``Option.__init__``'s type
    # constraint is satisfied without introducing ``Payoff | None``
    # plumbing in the abstract base.
    """

    def name(self) -> str:
        return "NullSwaptionPayoff"

    def description(self) -> str:
        return "Null payoff (used by Swaption to satisfy Option contract)"

    def __call__(self, price: float) -> float:
        # Never called — the swap underlying determines the payoff.
        return 0.0


NULL_SWAPTION_PAYOFF: _NullSwaptionPayoff = _NullSwaptionPayoff()


class SwaptionArguments(FixedVsFloatingSwapArguments, OptionArguments):
    """Engine argument carrier for Swaption.

    # C++ parity: ``Swaption::arguments`` in swaption.hpp:141-149
    # (v1.42.1) — multi-inherits ``FixedVsFloatingSwap::arguments``
    # and ``Option::arguments``.
    """

    def __init__(self) -> None:
        # Multi-inheritance init: both parents have ``__init__`` and
        # neither calls ``super`` (they're plain data carriers).
        FixedVsFloatingSwapArguments.__init__(self)
        OptionArguments.__init__(self)
        self.swap: FixedVsFloatingSwap | None = None
        self.settlement_type: SettlementType = SettlementType.Physical
        self.settlement_method: SettlementMethod = SettlementMethod.PhysicalOTC

    def validate(self) -> None:
        # # C++ parity: ``Swaption::arguments::validate`` in
        # # swaption.cpp:175-180 (v1.42.1).
        FixedVsFloatingSwapArguments.validate(self)
        qassert.require(self.swap is not None, "swap not set")
        qassert.require(self.exercise is not None, "exercise not set")
        check_settlement_type_and_method_consistency(
            self.settlement_type, self.settlement_method
        )


class SwaptionResults(InstrumentResults):
    """Engine results carrier for Swaption.

    # C++ parity: ``Swaption::results`` is just the standard
    # ``Instrument::results`` plus the engine's ``additionalResults``
    # map — both already provided by ``InstrumentResults``.
    """


class Swaption(Option):
    """Option on a fixed-vs-floating interest rate swap.

    # C++ parity: ``class Swaption : public Option`` in
    # swaption.hpp:89-138 (v1.42.1).
    """

    def __init__(
        self,
        swap: FixedVsFloatingSwap,
        exercise: Exercise,
        settlement_type: SettlementType = SettlementType.Physical,
        settlement_method: SettlementMethod = SettlementMethod.PhysicalOTC,
    ) -> None:
        # # C++ parity: Swaption::Swaption (swaption.cpp:133-151).
        super().__init__(NULL_SWAPTION_PAYOFF, exercise)
        self._swap: FixedVsFloatingSwap = swap
        self._settlement_type: SettlementType = settlement_type
        self._settlement_method: SettlementMethod = settlement_method
        # C++ parity: swaption.cpp:139 — registerWith(swap_) — so swap
        # updates invalidate the swaption cache.
        self._swap.register_with(self)
        # An expired swaption does not calculate its swap, which would then
        # not forward later notifications; so a change of the evaluation date
        # that brings the swaption back to life would be missed.
        self._swap.always_forward_notifications()

    # --- Observer / LazyObject interface ----------------------------------

    def deep_update(self) -> None:
        """# C++ parity: ``Swaption::deepUpdate`` (swaption.cpp:153-156)."""
        self._swap.deep_update()
        self.update()

    # --- Instrument interface ----------------------------------------------

    def is_expired(self) -> bool:
        """# C++ parity: ``Swaption::isExpired``."""
        return SimpleEvent(self._exercise.dates()[-1]).has_occurred()

    def setup_arguments(self, args: PricingEngineArguments) -> None:
        """Copy swap + exercise + settlement into the engine's arguments.

        # C++ parity: ``Swaption::setupArguments`` (swaption.cpp:162-173).
        """
        # First let the swap fill its own fields. The Swaption-specific
        # argument carrier *is a* FixedVsFloatingSwapArguments.
        self._swap.setup_arguments(args)
        qassert.require(
            isinstance(args, SwaptionArguments),
            "wrong argument type",
        )
        assert isinstance(args, SwaptionArguments)
        args.swap = self._swap
        args.settlement_type = self._settlement_type
        args.settlement_method = self._settlement_method
        args.exercise = self._exercise
        # Match C++: the swaption sets ``payoff = nullptr``. PQuantLib
        # carries a sentinel ``Payoff`` to satisfy Option.__init__,
        # but engines should never read it — null it here so any
        # accidental access errors out.
        args.payoff = None

    # --- inspectors -------------------------------------------------------

    @property
    def settlement_type(self) -> SettlementType:
        return self._settlement_type

    @property
    def settlement_method(self) -> SettlementMethod:
        return self._settlement_method

    def type(self) -> SwapType:
        """Return the underlying swap's payer/receiver type.

        # C++ parity: ``Swaption::type`` (swaption.hpp:113).
        """
        return self._swap.swap_type()

    def underlying_swap(self) -> FixedVsFloatingSwap:
        """The underlying swap (Python rename of C++ ``underlying``)."""
        return self._swap

    # --- volatility of the market -----------------------------------------

    def implied_volatility(
        self,
        price: float,
        discount_curve: YieldTermStructureProtocol,
        guess: float,
        accuracy: float = 1.0e-4,
        max_evaluations: int = 100,
        min_vol: float = 1.0e-7,
        max_vol: float = 4.0,
        volatility_type: VolatilityType = VolatilityType.ShiftedLognormal,
        displacement: float = 0.0,
        price_type: SwaptionPriceType = SwaptionPriceType.Spot,
    ) -> float:
        """The volatility at which the swaption is worth ``price``.

        # C++ parity: ``Swaption::impliedVolatility`` (swaption.cpp:182-205).
        """
        qassert.require(not self.is_expired(), "instrument expired")
        qassert.require(self._exercise.type() == Exercise.Type.European, "not a European option")
        if price_type == SwaptionPriceType.Forward:
            price *= discount_curve.discount(self._exercise.date(0))
        f = _ImpliedSwaptionVolHelper(self, discount_curve, price, displacement, volatility_type)
        solver = NewtonSafe()
        solver.set_max_evaluations(max_evaluations)
        return solver.solve(f, accuracy, guess, min_vol, max_vol)


class _ImpliedSwaptionVolHelper:
    """The difference to the target price by volatility.

    # C++ parity: ``ImpliedSwaptionVolHelper`` (swaption.cpp:32-103).
    """

    def __init__(
        self,
        swaption: Swaption,
        discount_curve: YieldTermStructureProtocol,
        target_value: float,
        displacement: float,
        volatility_type: VolatilityType,
    ) -> None:
        # The engines import this module
        from pquantlib.pricingengines.swaption.black_swaption_engine import (  # noqa: PLC0415
            BachelierSwaptionEngine,
            BlackSwaptionEngine,
        )

        self._target_value: float = target_value
        # An implausible value, so that the first call calculates
        self._vol: SimpleQuote = SimpleQuote(-1.0)
        self._engine: BlackStyleSwaptionEngine = (
            BlackSwaptionEngine(discount_curve, self._vol, Actual365Fixed(), displacement)
            if volatility_type == VolatilityType.ShiftedLognormal
            else BachelierSwaptionEngine(discount_curve, self._vol, Actual365Fixed())
        )
        swaption.setup_arguments(self._engine.get_arguments())

    def _calculate(self, x: float) -> SwaptionResults:
        if x != self._vol.value():
            self._vol.set_value(x)
            self._engine.calculate()
        return self._engine.get_results()

    def __call__(self, x: float, /) -> float:
        value = self._calculate(x).value
        assert value is not None
        return value - self._target_value

    def derivative(self, x: float) -> Any:
        return self._calculate(x).additional_results["vega"]


__all__ = [
    "NULL_SWAPTION_PAYOFF",
    "SettlementMethod",
    "SettlementType",
    "Swaption",
    "SwaptionArguments",
    "SwaptionPriceType",
    "SwaptionResults",
    "check_settlement_type_and_method_consistency",
]
