"""Option payoffs.

# C++ parity: ql/payoff.hpp + ql/option.hpp + ql/instruments/payoffs.{hpp,cpp}
#             (v1.42.1).

Three abstract levels:

* ``Payoff`` — describes how a contract pays at exercise. Subclasses
  override ``__call__(price)``, ``name()``, and ``description()``.
* ``TypePayoff`` — adds a Call/Put discriminant via ``OptionType``.
* ``StrikedTypePayoff`` — adds a fixed strike.

Concrete payoffs:

* ``PlainVanillaPayoff(option_type, strike)`` — ``max(opt*(S-K), 0)``.
* ``CashOrNothingPayoff(option_type, strike, cash_payoff)`` — pays
  ``cash_payoff`` if ITM, else 0.
* ``AssetOrNothingPayoff(option_type, strike)`` — pays ``price`` if
  ITM, else 0.
* ``GapPayoff(option_type, strike, second_strike)`` — long
  PlainVanilla at strike, short CashOrNothing at strike of
  ``(second_strike - strike)``.
* ``SuperFundPayoff(strike, second_strike)`` — ``price/strike`` if
  ``strike <= price < second_strike`` else 0.
* ``SuperSharePayoff(strike, second_strike, cash_payoff)`` —
  ``cash_payoff`` if ``strike <= price < second_strike`` else 0.
* ``FloatingTypePayoff(option_type)`` — payoff at strike fixed at
  exercise (used by floating-strike lookbacks; the strike is set by
  the realized extremum at maturity).
* ``PercentageStrikePayoff(option_type, moneyness)`` — payoff =
  ``price * max(1 - moneyness, 0)`` (Call) used by cliquet ratchet
  options; moneyness expresses strike as a percentage of forward.
* ``NullPayoff()`` — a placeholder without any value.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from enum import IntEnum
from typing import final

from pquantlib import qassert
from pquantlib.patterns.visitor import AcyclicVisitor, visit_as


class OptionType(IntEnum):
    """Call/Put discriminant.

    # C++ parity: ``Option::Type`` (ql/option.hpp). Integer values
    # match C++ exactly: Put=-1, Call=+1.
    """

    Put = -1
    Call = 1

    def __str__(self) -> str:
        return "Call" if self == OptionType.Call else "Put"


class Payoff(ABC):
    """Abstract payoff at exercise.

    # C++ parity: ql/payoff.hpp ``class Payoff``.
    """

    @abstractmethod
    def name(self) -> str:
        """Short identifier (e.g. "Vanilla", "CashOrNothing")."""

    @abstractmethod
    def description(self) -> str:
        """Human-readable description (includes type + strike + extra)."""

    @abstractmethod
    def __call__(self, price: float) -> float:
        """Payoff at given underlying price."""

    def accept(self, visitor: AcyclicVisitor) -> None:
        if not visit_as(Payoff, self, visitor):
            qassert.fail("not a payoff visitor")


class TypePayoff(Payoff, ABC):
    """Payoff that depends on Call/Put discriminant.

    # C++ parity: ql/instruments/payoffs.hpp ``class TypePayoff``.
    """

    def __init__(self, option_type: OptionType) -> None:
        self._option_type: OptionType = option_type

    def option_type(self) -> OptionType:
        return self._option_type

    def description(self) -> str:
        qassert.require(self._option_type in (OptionType.Call, OptionType.Put), "unknown option type")
        return f"{self.name()} {self._option_type}"


class StrikedTypePayoff(TypePayoff, ABC):
    """Payoff with a fixed strike.

    # C++ parity: ql/instruments/payoffs.hpp ``class StrikedTypePayoff``.
    """

    def __init__(self, option_type: OptionType, strike: float) -> None:
        super().__init__(option_type)
        self._strike: float = strike

    def strike(self) -> float:
        return self._strike

    def description(self) -> str:
        return f"{super().description()}, {self._strike:g} strike"


@final
class FloatingTypePayoff(TypePayoff):
    """Floating-strike payoff — strike fixed at exercise from realized
    extremum.

    # C++ parity: ql/instruments/payoffs.{hpp,cpp} ``FloatingTypePayoff``.
    # ``operator()(price)`` is unsupported (raises) — the engine MUST
    # supply the strike via ``operator()(price, strike)`` (lookbacks
    # set the strike from the realized min/max at exercise).
    """

    def name(self) -> str:
        return "FloatingType"

    def __call__(self, price: float) -> float:
        qassert.require(False, "floating payoff not handled")
        # Unreachable — qassert.require raises. Kept for type-checker.
        return 0.0

    def call(self, price: float, strike: float) -> float:
        """Realized payoff given the strike fixed at exercise.

        # C++ parity: ``FloatingTypePayoff::operator()(Real, Real)``.
        """
        if self._option_type == OptionType.Call:
            return max(price - strike, 0.0)
        if self._option_type == OptionType.Put:
            return max(strike - price, 0.0)
        return qassert.fail("unknown/illegal option type")

    def accept(self, visitor: AcyclicVisitor) -> None:
        if not visit_as(FloatingTypePayoff, self, visitor):
            super().accept(visitor)


@final
class PercentageStrikePayoff(StrikedTypePayoff):
    """Percentage-strike (moneyness) payoff — used by cliquet ratchets.

    # C++ parity: ql/instruments/payoffs.{hpp,cpp} ``PercentageStrikePayoff``.
    # ``operator()(price)`` evaluates ``price * max(1 - moneyness, 0)``
    # (Call) or ``price * max(moneyness - 1, 0)`` (Put). The strike is
    # interpreted as a percentage of the forward.
    """

    def name(self) -> str:
        return "PercentageStrike"

    def __call__(self, price: float) -> float:
        if self._option_type == OptionType.Call:
            return price * max(1.0 - self._strike, 0.0)
        if self._option_type == OptionType.Put:
            return price * max(self._strike - 1.0, 0.0)
        return qassert.fail("unknown/illegal option type")

    def accept(self, visitor: AcyclicVisitor) -> None:
        if not visit_as(PercentageStrikePayoff, self, visitor):
            super().accept(visitor)


@final
class PlainVanillaPayoff(StrikedTypePayoff):
    """Plain vanilla Call/Put payoff: ``max(opt*(S-K), 0)``.

    # C++ parity: ql/instruments/payoffs.{hpp,cpp} ``PlainVanillaPayoff``.
    """

    def name(self) -> str:
        return "Vanilla"

    def __call__(self, price: float) -> float:
        if self._option_type == OptionType.Call:
            return max(price - self._strike, 0.0)
        if self._option_type == OptionType.Put:
            return max(self._strike - price, 0.0)
        return qassert.fail("unknown/illegal option type")

    def accept(self, visitor: AcyclicVisitor) -> None:
        if not visit_as(PlainVanillaPayoff, self, visitor):
            super().accept(visitor)


@final
class CashOrNothingPayoff(StrikedTypePayoff):
    """Binary payoff: pays ``cash_payoff`` if ITM, else 0.

    # C++ parity: ql/instruments/payoffs.{hpp,cpp} ``CashOrNothingPayoff``.
    """

    def __init__(self, option_type: OptionType, strike: float, cash_payoff: float) -> None:
        super().__init__(option_type, strike)
        self._cash_payoff: float = cash_payoff

    def cash_payoff(self) -> float:
        return self._cash_payoff

    def name(self) -> str:
        return "CashOrNothing"

    def description(self) -> str:
        return f"{super().description()}, {self._cash_payoff:g} cash payoff"

    def __call__(self, price: float) -> float:
        if self._option_type == OptionType.Call:
            return self._cash_payoff if (price - self._strike) > 0.0 else 0.0
        if self._option_type == OptionType.Put:
            return self._cash_payoff if (self._strike - price) > 0.0 else 0.0
        return qassert.fail("unknown/illegal option type")

    def accept(self, visitor: AcyclicVisitor) -> None:
        if not visit_as(CashOrNothingPayoff, self, visitor):
            super().accept(visitor)


@final
class AssetOrNothingPayoff(StrikedTypePayoff):
    """Binary payoff: pays ``price`` if ITM, else 0.

    # C++ parity: ql/instruments/payoffs.{hpp,cpp} ``AssetOrNothingPayoff``.
    """

    def name(self) -> str:
        return "AssetOrNothing"

    def __call__(self, price: float) -> float:
        if self._option_type == OptionType.Call:
            return price if (price - self._strike) > 0.0 else 0.0
        if self._option_type == OptionType.Put:
            return price if (self._strike - price) > 0.0 else 0.0
        return qassert.fail("unknown/illegal option type")

    def accept(self, visitor: AcyclicVisitor) -> None:
        if not visit_as(AssetOrNothingPayoff, self, visitor):
            super().accept(visitor)


@final
class GapPayoff(StrikedTypePayoff):
    """Gap payoff: like PlainVanilla but pays ``S - second_strike`` (Call)
    or ``second_strike - S`` (Put) when ``strike`` crosses the trigger.

    # C++ parity: ql/instruments/payoffs.{hpp,cpp} ``GapPayoff``.
    # The C++ payoff returns ``price - secondStrike`` (Call) when the
    # trigger ``price >= strike`` fires; this CAN be negative.
    """

    def __init__(self, option_type: OptionType, strike: float, second_strike: float) -> None:
        super().__init__(option_type, strike)
        self._second_strike: float = second_strike

    def second_strike(self) -> float:
        return self._second_strike

    def name(self) -> str:
        return "Gap"

    def description(self) -> str:
        return f"{super().description()}, {self._second_strike:g} strike payoff"

    def __call__(self, price: float) -> float:
        if self._option_type == OptionType.Call:
            return (price - self._second_strike) if (price - self._strike) >= 0.0 else 0.0
        if self._option_type == OptionType.Put:
            return (self._second_strike - price) if (self._strike - price) >= 0.0 else 0.0
        return qassert.fail("unknown/illegal option type")

    def accept(self, visitor: AcyclicVisitor) -> None:
        if not visit_as(GapPayoff, self, visitor):
            super().accept(visitor)


@final
class SuperFundPayoff(StrikedTypePayoff):
    """Binary supershare/superfund payoff: ``price/strike`` if
    ``strike <= price < second_strike``, else 0.

    # C++ parity: ql/instruments/payoffs.{hpp,cpp} ``SuperFundPayoff``.
    # Note: the C++ constructor is fixed to Option::Call.
    """

    def __init__(self, strike: float, second_strike: float) -> None:
        qassert.require(strike > 0.0, f"strike ({strike:g}) must be positive")
        qassert.require(
            second_strike > strike,
            f"second strike ({second_strike:g}) must be higher than first strike ({strike:g})",
        )
        super().__init__(OptionType.Call, strike)
        self._second_strike: float = second_strike

    def second_strike(self) -> float:
        return self._second_strike

    def name(self) -> str:
        return "SuperFund"

    def __call__(self, price: float) -> float:
        if self._strike <= price < self._second_strike:
            return price / self._strike
        return 0.0

    def accept(self, visitor: AcyclicVisitor) -> None:
        if not visit_as(SuperFundPayoff, self, visitor):
            super().accept(visitor)


@final
class SuperSharePayoff(StrikedTypePayoff):
    """Binary supershare payoff: ``cash_payoff`` if
    ``strike <= price < second_strike``, else 0.

    # C++ parity: ql/instruments/payoffs.{hpp,cpp} ``SuperSharePayoff``.
    # Constructor fixed to Option::Call (mirrors C++).
    """

    def __init__(self, strike: float, second_strike: float, cash_payoff: float) -> None:
        qassert.require(
            second_strike > strike,
            f"second strike ({second_strike:g}) must be higher than first strike ({strike:g})",
        )
        super().__init__(OptionType.Call, strike)
        self._second_strike: float = second_strike
        self._cash_payoff: float = cash_payoff

    def second_strike(self) -> float:
        return self._second_strike

    def cash_payoff(self) -> float:
        return self._cash_payoff

    def name(self) -> str:
        return "SuperShare"

    def description(self) -> str:
        return (
            f"{super().description()}, {self._second_strike:g} second strike, "
            f"{self._cash_payoff:g} amount"
        )

    def __call__(self, price: float) -> float:
        if self._strike <= price < self._second_strike:
            return self._cash_payoff
        return 0.0

    def accept(self, visitor: AcyclicVisitor) -> None:
        if not visit_as(SuperSharePayoff, self, visitor):
            super().accept(visitor)


@final
class NullPayoff(Payoff):
    """Marker payoff used when the engine bypasses ``args.payoff``.

    # C++ parity: ql/instruments/payoffs.{hpp,cpp} ``NullPayoff``.

    Calling ``__call__`` raises — the engine MUST compute the payoff
    directly. Used by exotic multi-asset instruments (Everest, Pagoda)
    where the payoff is path-dependent on the basket and not on a
    single terminal price.
    """

    def name(self) -> str:
        return "Null"

    def description(self) -> str:
        return self.name()

    def __call__(self, price: float) -> float:
        qassert.require(False, "dummy payoff given")
        return 0.0  # unreachable

    def accept(self, visitor: AcyclicVisitor) -> None:
        if not visit_as(NullPayoff, self, visitor):
            super().accept(visitor)


__all__ = [
    "AssetOrNothingPayoff",
    "CashOrNothingPayoff",
    "FloatingTypePayoff",
    "GapPayoff",
    "NullPayoff",
    "OptionType",
    "Payoff",
    "PercentageStrikePayoff",
    "PlainVanillaPayoff",
    "StrikedTypePayoff",
    "SuperFundPayoff",
    "SuperSharePayoff",
    "TypePayoff",
]
