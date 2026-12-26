"""VanillaSwingOption + VanillaForwardPayoff — swing instrument and its payoff.

# C++ parity: ql/instruments/vanillaswingoption.{hpp,cpp} (v1.43).

A swing option is a Bermudan-style instrument granting the holder a
range ``[min_exercise_rights, max_exercise_rights]`` of exercise
events across the swing-exercise date list. At each event the holder
collects the underlying payoff (a :class:`StrikedTypePayoff`).

Used by :class:`FdSimpleBSSwingEngine` and :class:`FdSimpleExtOUJumpSwingEngine`.

``VanillaForwardPayoff`` lives in the same C++ header, so it is kept in
the same module here.  Note the *directory* divergence: C++ has this
header under ``ql/instruments/`` while this port placed the swing option
under ``experimental/finitedifferences/`` (next to the swing exercise
and the FD swing engines that consume it).
"""

from __future__ import annotations

from typing import final

from pquantlib import qassert
from pquantlib.event import SimpleEvent
from pquantlib.experimental.finitedifferences.swing_exercise import SwingExercise
from pquantlib.instruments.one_asset_option import OneAssetOption
from pquantlib.patterns.visitor import AcyclicVisitor, visit_as
from pquantlib.payoffs import OptionType, StrikedTypePayoff
from pquantlib.pricingengines.pricing_engine import PricingEngineArguments


@final
class VanillaForwardPayoff(StrikedTypePayoff):
    """Linear (unclamped) forward payoff: ``price - strike`` / ``strike - price``.

    # C++ parity: ``VanillaForwardPayoff`` in
    # ql/instruments/vanillaswingoption.{hpp,cpp}.

    Unlike :class:`~pquantlib.payoffs.PlainVanillaPayoff` this payoff is
    **not** floored at zero — a swing right on a forward contract is an
    obligation, so an out-of-the-money exercise returns a negative
    amount.
    """

    def name(self) -> str:
        return "ForwardTypePayoff"

    def __call__(self, price: float) -> float:
        # C++ vanillaswingoption.cpp: `return price-strike_` (Call) /
        # `return strike_-price` (Put) — no max(..., 0.0).
        if self._option_type == OptionType.Call:
            return price - self._strike
        return self._strike - price

    def accept(self, visitor: AcyclicVisitor) -> None:
        if not visit_as(VanillaForwardPayoff, self, visitor):
            super().accept(visitor)


class VanillaSwingOptionArguments(PricingEngineArguments):
    """Engine arguments for :class:`VanillaSwingOption`.

    # C++ parity: ``VanillaSwingOption::arguments`` (vanillaswingoption.hpp:80-90),
    # which are no option arguments: other options refuse them.
    """

    def __init__(self) -> None:
        super().__init__()
        self.payoff: StrikedTypePayoff | None = None
        self.exercise: SwingExercise | None = None
        self.min_exercise_rights: int | None = None
        self.max_exercise_rights: int | None = None

    def validate(self) -> None:
        # C++ parity: ``VanillaSwingOption::arguments::validate()``.
        qassert.require(self.payoff is not None, "no payoff given")
        qassert.require(self.exercise is not None, "no exercise given")
        qassert.require(
            self.min_exercise_rights is not None
            and self.max_exercise_rights is not None
            and self.min_exercise_rights <= self.max_exercise_rights,
            "minExerciseRights <= maxExerciseRights",
        )
        assert self.max_exercise_rights is not None
        assert self.exercise is not None
        qassert.require(
            len(self.exercise.dates()) >= self.max_exercise_rights,
            "number of exercise rights exceeds number of exercise dates",
        )


class VanillaSwingOption(OneAssetOption):
    """Vanilla swing option.

    # C++ parity: ``class VanillaSwingOption : public OneAssetOption``.
    """

    def __init__(
        self,
        payoff: StrikedTypePayoff,
        exercise: SwingExercise,
        min_exercise_rights: int,
        max_exercise_rights: int,
    ) -> None:
        super().__init__(payoff, exercise)
        self._min_exercise_rights: int = int(min_exercise_rights)
        self._max_exercise_rights: int = int(max_exercise_rights)

    def min_exercise_rights(self) -> int:
        return self._min_exercise_rights

    def max_exercise_rights(self) -> int:
        return self._max_exercise_rights

    def is_expired(self) -> bool:
        """# C++ parity: ``VanillaSwingOption::isExpired``."""
        return SimpleEvent(self._exercise.last_date()).has_occurred()

    def setup_arguments(self, args: PricingEngineArguments) -> None:
        """Copy swing-option parameters into engine arguments.

        # C++ parity: ``VanillaSwingOption::setupArguments``.
        """
        qassert.require(
            isinstance(args, VanillaSwingOptionArguments),
            "wrong argument type",
        )
        assert isinstance(args, VanillaSwingOptionArguments)
        args.payoff = self._payoff if isinstance(self._payoff, StrikedTypePayoff) else None
        args.exercise = self._exercise if isinstance(self._exercise, SwingExercise) else None
        args.min_exercise_rights = self._min_exercise_rights
        args.max_exercise_rights = self._max_exercise_rights


__all__ = [
    "VanillaForwardPayoff",
    "VanillaSwingOption",
    "VanillaSwingOptionArguments",
]
