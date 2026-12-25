"""Double-barrier option (one asset).

# C++ parity: ql/instruments/doublebarrieroption.{hpp,cpp} +
# ql/instruments/doublebarriertype.hpp (v1.42.1).

C++ design:

* ``DoubleBarrier::Type`` — IntEnum (KnockIn / KnockOut / KIKO /
  KOKI). KIKO = "lower barrier KI, upper KO"; KOKI = "lower barrier
  KO, upper KI" (i.e. one barrier knocks in, the other knocks out).
* ``DoubleBarrierOption`` — one-asset option with a lower and an upper
  barrier. ``rebate`` is paid at expiry if/when the option is knocked
  out (or never knocked in, for KI variants).

C++'s ``impliedVolatility`` helper is deferred — it requires the
``ImpliedVolatilityHelper`` plumbing carved out in Phase 3 for
``VanillaOption``.
"""

from __future__ import annotations

from enum import IntEnum

from pquantlib import qassert
from pquantlib.exercise import Exercise
from pquantlib.instruments.implied_volatility import ImpliedVolatilityHelper
from pquantlib.instruments.one_asset_option import OneAssetOption
from pquantlib.option import OptionArguments
from pquantlib.payoffs import StrikedTypePayoff
from pquantlib.pricingengines.pricing_engine import PricingEngineArguments
from pquantlib.processes.generalized_black_scholes_process import GeneralizedBlackScholesProcess
from pquantlib.quotes.simple_quote import SimpleQuote


class DoubleBarrierType(IntEnum):
    """Double-barrier knock-in / knock-out discriminant.

    # C++ parity: ``struct DoubleBarrier { enum Type { KnockIn,
    # KnockOut, KIKO, KOKI }; };`` (ql/instruments/doublebarriertype.hpp).
    # Integer values match C++ declaration order: KnockIn=0, KnockOut=1,
    # KIKO=2, KOKI=3.
    """

    KnockIn = 0
    KnockOut = 1
    KIKO = 2
    KOKI = 3

    def __str__(self) -> str:
        return ("KnockIn", "KnockOut", "KI lo+KO up", "KO lo+KI up")[self]


class DoubleBarrierOptionArguments(OptionArguments):
    """Engine arguments for double-barrier options.

    # C++ parity: ``DoubleBarrierOption::arguments``.
    """

    def __init__(self) -> None:
        super().__init__()
        self.barrier_type: DoubleBarrierType | None = None
        self.barrier_lo: float | None = None
        self.barrier_hi: float | None = None
        self.rebate: float | None = None

    def validate(self) -> None:
        super().validate()
        qassert.require(
            self.barrier_type
            in (
                DoubleBarrierType.KnockIn,
                DoubleBarrierType.KnockOut,
                DoubleBarrierType.KIKO,
                DoubleBarrierType.KOKI,
            ),
            "Invalid barrier type",
        )
        qassert.require(self.barrier_lo is not None, "no low barrier given")
        qassert.require(self.barrier_hi is not None, "no high barrier given")
        qassert.require(self.rebate is not None, "no rebate given")


class DoubleBarrierOption(OneAssetOption):
    """Double-barrier option (one asset) with optional rebate.

    # C++ parity: ``DoubleBarrierOption(barrierType, barrier_lo,
    # barrier_hi, rebate, payoff, exercise)``.
    """

    def __init__(
        self,
        barrier_type: DoubleBarrierType,
        barrier_lo: float,
        barrier_hi: float,
        rebate: float,
        payoff: StrikedTypePayoff,
        exercise: Exercise,
    ) -> None:
        super().__init__(payoff, exercise)
        self._barrier_type: DoubleBarrierType = barrier_type
        self._barrier_lo: float = barrier_lo
        self._barrier_hi: float = barrier_hi
        self._rebate: float = rebate

    def barrier_type(self) -> DoubleBarrierType:
        return self._barrier_type

    def barrier_lo(self) -> float:
        return self._barrier_lo

    def barrier_hi(self) -> float:
        return self._barrier_hi

    def rebate(self) -> float:
        return self._rebate

    def setup_arguments(self, args: PricingEngineArguments) -> None:
        super().setup_arguments(args)
        qassert.require(
            isinstance(args, DoubleBarrierOptionArguments),
            "wrong argument type",
        )
        assert isinstance(args, DoubleBarrierOptionArguments)
        args.barrier_type = self._barrier_type
        args.barrier_lo = self._barrier_lo
        args.barrier_hi = self._barrier_hi
        args.rebate = self._rebate

    def implied_volatility(
        self,
        target_value: float,
        process: GeneralizedBlackScholesProcess,
        accuracy: float = 1.0e-4,
        max_evaluations: int = 100,
        min_vol: float = 1.0e-7,
        max_vol: float = 4.0,
    ) -> float:
        """The constant volatility at which the option is worth ``target_value``.

        # C++ parity: ``DoubleBarrierOption::impliedVolatility``.
        """
        # the engines import this module
        from pquantlib.pricingengines.barrier.analytic_double_barrier_engine import (  # noqa: PLC0415
            AnalyticDoubleBarrierEngine,
        )

        qassert.require(not self.is_expired(), "option expired")

        vol_quote = SimpleQuote(0.0)
        new_process = ImpliedVolatilityHelper.clone(process, vol_quote)

        exercise_type = self._exercise.type()
        qassert.require(
            exercise_type not in (Exercise.Type.American, Exercise.Type.Bermudan),
            "engine not available for non-European barrier option",
        )
        qassert.require(exercise_type == Exercise.Type.European, "unknown exercise type")
        engine = AnalyticDoubleBarrierEngine(new_process)

        return ImpliedVolatilityHelper.calculate(
            self, engine, vol_quote, target_value, accuracy, max_evaluations, min_vol, max_vol
        )


__all__ = [
    "DoubleBarrierOption",
    "DoubleBarrierOptionArguments",
    "DoubleBarrierType",
]
