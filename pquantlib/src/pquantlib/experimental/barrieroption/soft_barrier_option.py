"""Soft-barrier option (one asset).

# C++ parity: ql/instruments/softbarrieroption.{hpp,cpp} (v1.42.1).

A soft-barrier option gets knocked in/out *proportionally* over a
barrier range, instead of being knocked in/out in full at a hard
barrier. Equivalent to a continuum of standard barriers averaged over
the band ``[barrier_lo, barrier_hi]``.
"""

from __future__ import annotations

from pquantlib import qassert
from pquantlib.exercise import Exercise
from pquantlib.instruments.barrier_option import BarrierType
from pquantlib.instruments.implied_volatility import ImpliedVolatilityHelper
from pquantlib.instruments.one_asset_option import OneAssetOption
from pquantlib.option import OptionArguments
from pquantlib.payoffs import StrikedTypePayoff
from pquantlib.pricingengines.pricing_engine import PricingEngineArguments
from pquantlib.processes.generalized_black_scholes_process import GeneralizedBlackScholesProcess
from pquantlib.quotes.simple_quote import SimpleQuote


class SoftBarrierOptionArguments(OptionArguments):
    """Engine arguments for soft-barrier options.

    # C++ parity: ``SoftBarrierOption::arguments``.
    """

    def __init__(self) -> None:
        super().__init__()
        self.barrier_type: BarrierType | None = None
        self.barrier_lo: float | None = None
        self.barrier_hi: float | None = None

    def validate(self) -> None:
        super().validate()
        qassert.require(self.barrier_type is not None, "no barrier type given")
        qassert.require(self.barrier_lo is not None, "no low barrier given")
        qassert.require(self.barrier_hi is not None, "no high barrier given")
        assert self.barrier_lo is not None
        assert self.barrier_hi is not None
        qassert.require(
            self.barrier_lo > 0.0,
            f"low barrier ({self.barrier_lo:g}) must be positive",
        )
        qassert.require(
            self.barrier_hi > 0.0,
            f"high barrier ({self.barrier_hi:g}) must be positive",
        )
        qassert.require(
            self.barrier_hi >= self.barrier_lo,
            "upper barrier must be >= lower barrier",
        )


class SoftBarrierOption(OneAssetOption):
    """Soft-barrier european option on a single asset.

    # C++ parity: ``SoftBarrierOption(barrierType, barrier_lo,
    # barrier_hi, payoff, exercise)``. Only European exercise is
    # supported (C++ ``SoftBarrierOption`` is documented as such).
    """

    def __init__(
        self,
        barrier_type: BarrierType,
        barrier_lo: float,
        barrier_hi: float,
        payoff: StrikedTypePayoff,
        exercise: Exercise,
    ) -> None:
        super().__init__(payoff, exercise)
        self._barrier_type: BarrierType = barrier_type
        self._barrier_lo: float = barrier_lo
        self._barrier_hi: float = barrier_hi

    def barrier_type(self) -> BarrierType:
        return self._barrier_type

    def barrier_lo(self) -> float:
        return self._barrier_lo

    def barrier_hi(self) -> float:
        return self._barrier_hi

    def setup_arguments(self, args: PricingEngineArguments) -> None:
        super().setup_arguments(args)
        qassert.require(
            isinstance(args, SoftBarrierOptionArguments),
            "wrong argument type (expected SoftBarrierOptionArguments)",
        )
        assert isinstance(args, SoftBarrierOptionArguments)
        args.barrier_type = self._barrier_type
        args.barrier_lo = self._barrier_lo
        args.barrier_hi = self._barrier_hi

    def implied_volatility(
        self,
        target_value: float,
        process: GeneralizedBlackScholesProcess,
        accuracy: float = 1.0e-4,
        max_evaluations: int = 100,
        min_vol: float = 1.0e-6,
        max_vol: float = 4.0,
    ) -> float:
        """The constant volatility at which the option is worth ``target_value``.

        # C++ parity: ``SoftBarrierOption::impliedVolatility``.
        """
        # the engines import this module
        from pquantlib.pricingengines.barrier.analytic_soft_barrier_engine import (  # noqa: PLC0415
            AnalyticSoftBarrierEngine,
        )

        qassert.require(not self.is_expired(), "option expired")

        vol_quote = SimpleQuote(0.0)
        new_process = ImpliedVolatilityHelper.clone(process, vol_quote)

        exercise_type = self._exercise.type()
        qassert.require(
            exercise_type not in (Exercise.Type.American, Exercise.Type.Bermudan),
            "engine not available for non-European soft barrier option",
        )
        qassert.require(exercise_type == Exercise.Type.European, "unknown exercise type")
        engine = AnalyticSoftBarrierEngine(new_process)

        return ImpliedVolatilityHelper.calculate(
            self, engine, vol_quote, target_value, accuracy, max_evaluations, min_vol, max_vol
        )


__all__ = ["SoftBarrierOption", "SoftBarrierOptionArguments"]
