"""Barrier option (one asset).

# C++ parity: ql/instruments/barrieroption.{hpp,cpp} +
# ql/instruments/barriertype.hpp (v1.42.1).

C++ design:

* ``Barrier::Type`` — IntEnum (DownIn / UpIn / DownOut / UpOut).
* ``BarrierOption`` — one-asset option that knocks in/out when the
  underlying first touches the barrier. ``rebate`` is paid at expiry
  if the option is knocked out (or never knocked in for KI variants).
"""

from __future__ import annotations

from collections.abc import Sequence
from enum import IntEnum

from pquantlib import qassert
from pquantlib.cashflows.dividend import Dividend
from pquantlib.exercise import Exercise
from pquantlib.instruments.implied_volatility import ImpliedVolatilityHelper
from pquantlib.instruments.one_asset_option import OneAssetOption
from pquantlib.option import OptionArguments
from pquantlib.payoffs import StrikedTypePayoff
from pquantlib.pricingengines.pricing_engine import PricingEngine, PricingEngineArguments
from pquantlib.processes.generalized_black_scholes_process import GeneralizedBlackScholesProcess
from pquantlib.quotes.simple_quote import SimpleQuote


class BarrierType(IntEnum):
    """Barrier knock-in / knock-out discriminant.

    # C++ parity: ``struct Barrier { enum Type { DownIn, UpIn, DownOut,
    # UpOut }; };`` (ql/instruments/barriertype.hpp). Integer values
    # match C++ declaration order: DownIn=0, UpIn=1, DownOut=2, UpOut=3.
    """

    DownIn = 0
    UpIn = 1
    DownOut = 2
    UpOut = 3


class BarrierOptionArguments(OptionArguments):
    """Engine arguments for barrier options.

    # C++ parity: ``BarrierOption::arguments``.
    """

    def __init__(self) -> None:
        super().__init__()
        self.barrier_type: BarrierType | None = None
        self.barrier: float | None = None
        self.rebate: float | None = None

    def validate(self) -> None:
        super().validate()
        qassert.require(self.barrier_type is not None, "no barrier type given")
        qassert.require(self.barrier is not None, "no barrier value given")
        qassert.require(self.rebate is not None, "no rebate given")
        assert self.barrier is not None
        assert self.rebate is not None
        qassert.require(self.barrier > 0.0, f"barrier ({self.barrier:g}) must be positive")
        qassert.require(self.rebate >= 0.0, f"negative rebate ({self.rebate:g}) not allowed")


class BarrierOption(OneAssetOption):
    """Barrier option (one asset) with optional rebate.

    # C++ parity: ``BarrierOption(barrierType, barrier, rebate, payoff,
    # exercise)``. The ``impliedVolatility`` helper is deferred (needs
    # an FD engine for the inverse-solve).
    """

    def __init__(
        self,
        barrier_type: BarrierType,
        barrier: float,
        rebate: float,
        payoff: StrikedTypePayoff,
        exercise: Exercise,
    ) -> None:
        super().__init__(payoff, exercise)
        self._barrier_type: BarrierType = barrier_type
        self._barrier: float = barrier
        self._rebate: float = rebate

    def barrier_type(self) -> BarrierType:
        return self._barrier_type

    def barrier(self) -> float:
        return self._barrier

    def rebate(self) -> float:
        return self._rebate

    def setup_arguments(self, args: PricingEngineArguments) -> None:
        super().setup_arguments(args)
        qassert.require(
            isinstance(args, BarrierOptionArguments),
            "wrong argument type (expected BarrierOptionArguments)",
        )
        assert isinstance(args, BarrierOptionArguments)
        args.barrier_type = self._barrier_type
        args.barrier = self._barrier
        args.rebate = self._rebate

    def implied_volatility(
        self,
        target_value: float,
        process: GeneralizedBlackScholesProcess,
        accuracy: float = 1.0e-4,
        max_evaluations: int = 100,
        min_vol: float = 1.0e-7,
        max_vol: float = 4.0,
        *,
        dividends: Sequence[Dividend] = (),
    ) -> float:
        """The constant volatility at which the option is worth ``target_value``.

        # C++ parity: ``BarrierOption::impliedVolatility``. With dividends the
        finite-difference engine is used, without them the analytic one.
        """
        # the engines import this module
        from pquantlib.pricingengines.barrier.analytic_barrier_engine import (  # noqa: PLC0415
            AnalyticBarrierEngine,
        )
        from pquantlib.pricingengines.barrier.fd_black_scholes_barrier_engine import (  # noqa: PLC0415
            FdBlackScholesBarrierEngine,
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
        engine: PricingEngine = (
            FdBlackScholesBarrierEngine(new_process, dividends=dividends)
            if dividends
            else AnalyticBarrierEngine(new_process)
        )

        return ImpliedVolatilityHelper.calculate(
            self, engine, vol_quote, target_value, accuracy, max_evaluations, min_vol, max_vol
        )


__all__ = [
    "BarrierOption",
    "BarrierOptionArguments",
    "BarrierType",
]
