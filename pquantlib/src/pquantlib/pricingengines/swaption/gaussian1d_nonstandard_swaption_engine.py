"""Gaussian1dNonstandardSwaptionEngine — nonstandard swaptions in a one-factor Gaussian model.

# C++ parity: ql/pricingengines/swaption/gaussian1dnonstandardswaptionengine.{hpp,cpp} (v1.44.1).

The engine goes back through the exercise dates. Between two of them it rolls the value of the option back
on the grid of the model's states, and at each of them the option is worth at least what exercise gives.

All fixed coupons whose period starts on or after the exercise date, and all floating coupons whose period
does, are part of what is exercised into. Overnight coupons are worth their compounded rate. Cash settled
swaptions with a par yield curve are refused.
"""

from __future__ import annotations

from bisect import bisect_right
from typing import TYPE_CHECKING

import numpy as np

from pquantlib import qassert
from pquantlib.instruments.nonstandard_swaption import (
    NonstandardSwaptionArguments,
    NonstandardSwaptionResults,
)
from pquantlib.instruments.swap import SwapType
from pquantlib.instruments.swaption import SettlementMethod
from pquantlib.math import ieee
from pquantlib.math.closeness import close
from pquantlib.models.shortrate.gaussian1d_model import Gaussian1dModel
from pquantlib.patterns.observer import observe
from pquantlib.payoffs import OptionType
from pquantlib.pricingengines.generic_model_engine import GenericModelEngine
from pquantlib.pricingengines.swaption.basket_generating_engine import BasketGeneratingEngine
from pquantlib.pricingengines.swaption.gaussian1d_roll_back import (
    ExerciseProbabilities,
    Probabilities,
    RollBack,
    floating_rate,
)
from pquantlib.rebated_exercise import RebatedExercise

if TYPE_CHECKING:
    import numpy.typing as npt

    from pquantlib.quotes.quote import Quote
    from pquantlib.termstructures.protocols import YieldTermStructureProtocol
    from pquantlib.time.date import Date


class Gaussian1dNonstandardSwaptionEngine(
    GenericModelEngine[Gaussian1dModel, NonstandardSwaptionArguments, NonstandardSwaptionResults],
    BasketGeneratingEngine,
):
    """# C++ parity: ``class Gaussian1dNonstandardSwaptionEngine`` (gaussian1dnonstandardswaptionengine.hpp:53-136).

    ``oas`` is a spread, with continuous compounding and the day counter of the model's curve, for all
    discounting.
    """

    Probabilities = Probabilities

    def __init__(
        self,
        model: Gaussian1dModel,
        integration_points: int = 64,
        stddevs: float = 7.0,
        extrapolate_payoff: bool = True,
        flat_payoff_extrapolation: bool = False,
        oas: Quote | None = None,
        discount_curve: YieldTermStructureProtocol | None = None,
        probabilities: Probabilities = Probabilities.None_,
    ) -> None:
        GenericModelEngine.__init__(  # pyright: ignore[reportUnknownMemberType]
            self, NonstandardSwaptionArguments(), NonstandardSwaptionResults(), model
        )
        BasketGeneratingEngine.__init__(self, model, oas, discount_curve)
        self._integration_points: int = integration_points
        self._stddevs: float = stddevs
        self._extrapolate_payoff: bool = extrapolate_payoff
        self._flat_payoff_extrapolation: bool = flat_payoff_extrapolation
        self._discount_curve: YieldTermStructureProtocol | None = discount_curve
        self._probabilities: Probabilities = probabilities
        observe(self, oas)
        observe(self, discount_curve)

    def calculate(self) -> None:
        """# C++ parity: ``calculate`` (gaussian1dnonstandardswaptionengine.cpp:149-524)."""
        args = self._arguments
        model = self._onefactormodel
        curve = self._discount_curve
        qassert.require(
            args.settlement_method != SettlementMethod.ParYieldCurve,
            "cash settled (ParYieldCurve) swaptions not priced with Gaussian1dNonstandardSwaptionEngine",
        )
        settlement = model.term_structure.reference_date()
        exercise = args.exercise
        assert exercise is not None
        exercise_dates = exercise.dates()
        if exercise_dates[-1] <= settlement:
            self._results.value = 0.0
            return

        first_alive = bisect_right(exercise_dates, settlement)
        option_type = OptionType.Call if args.type == SwapType.Payer else OptionType.Put
        roll_back = RollBack(
            model,
            self._integration_points,
            self._stddevs,
            self._extrapolate_payoff,
            self._flat_payoff_extrapolation,
            option_type,
            self._oas,
        )
        states = roll_back.states
        exercised = ExerciseProbabilities(
            self._probabilities, model, curve, len(exercise_dates) - first_alive
        )

        # The first row is the option, the others are the probabilities.
        later = np.zeros((1 + exercised.count, states.size), dtype=np.float64)
        time1: float | None = None
        for i in range(len(exercise_dates) - 1, first_alive - 1, -1):
            expiry = exercise_dates[i]
            time0 = max(model.term_structure.time_from_reference(expiry), 0.0)
            expected = roll_back.between(later, time1, time0)
            now = np.zeros_like(later)
            for k, state in enumerate(states.tolist()):
                now[:, k] = expected(state)
                value = float(option_type) * self._swap_npv(expiry, state)
                if isinstance(exercise, RebatedExercise):
                    payment = exercise.rebate_payment_date(i)
                    value += (
                        exercise.rebate(i)
                        * model.zerobond_date(payment, expiry, state, curve)
                        * self._spread_factor(expiry, payment)
                    )
                value /= model.numeraire(time0, state, curve)
                exercised.at_exercise_date(now[1:, k], i - first_alive, time0, state, value >= now[0, k])
                now[0, k] = max(float(now[0, k]), value)
            later = now
            time1 = time0

        today = np.array(roll_back.between(later, time1, 0.0)(0.0), dtype=np.float64)
        self._results.value = float(today[0]) * model.numeraire(0.0, 0.0, curve)
        if exercised.count > 0:
            self._results.additional_results["probabilities"] = exercised.today(today[1:])

    # --- the flows that are exercised into ------------------------------

    def _spread_factor(self, start: Date, end: Date) -> float:
        """What the spread takes off a payment on ``end`` as seen from ``start``."""
        if self._oas is None:
            return 1.0
        day_counter = self._onefactormodel.term_structure.day_counter()
        return ieee.exp(-self._oas.value() * day_counter.year_fraction(start, end))

    def _swap_npv(self, expiry: Date, y: float) -> float:
        """The floating flows less the fixed ones, at ``expiry`` in the state ``y``.

        # C++ parity: gaussian1dnonstandardswaptionengine.cpp:45-99, in the same order: the fit of a
        # calibration basket shows the last digits.
        """
        args = self._arguments
        model = self._onefactormodel
        curve = self._discount_curve
        assert args.swap is not None
        index = args.swap.ibor_index()
        leg = args.swap.floating_leg()

        npv = 0.0
        for i in range(bisect_right(args.fixed_reset_dates, expiry - 1), len(args.fixed_reset_dates)):
            paid = args.fixed_pay_dates[i]
            npv -= (
                args.fixed_coupons[i]
                * model.zerobond_date(paid, expiry, y, curve)
                * self._spread_factor(expiry, paid)
            )
        for i in range(bisect_right(args.floating_reset_dates, expiry - 1), len(args.floating_reset_dates)):
            paid = args.floating_pay_dates[i]
            if args.floating_is_redemption_flow[i]:
                amount = args.floating_coupons[i]
                assert amount is not None
            else:
                rate = args.floating_gearings[i] * floating_rate(
                    model, leg[i], args.floating_fixing_dates[i], index, expiry, y
                )
                amount = (
                    (rate + args.floating_spreads[i])
                    * args.floating_accrual_times[i]
                    * args.floating_nominal[i]
                )
            npv += (
                amount * model.zerobond_date(paid, expiry, y, curve) * self._spread_factor(expiry, paid)
            )
        return npv

    # --- BasketGeneratingEngine hooks ---------------------------------

    def underlying_npv(self, expiry: Date, y: float) -> float:
        """# C++ parity: ``underlyingNpv`` (gaussian1dnonstandardswaptionengine.cpp:33-103)."""
        return float(self._arguments.type) * self._swap_npv(expiry, y)

    def underlying_type(self) -> SwapType:
        """# C++ parity: ``underlyingType`` (gaussian1dnonstandardswaptionengine.cpp:105-107)."""
        swap = self._arguments.swap
        assert swap is not None
        return swap.type()

    def underlying_last_date(self) -> Date:
        """# C++ parity: ``underlyingLastDate`` (gaussian1dnonstandardswaptionengine.cpp:110-112)."""
        return self._arguments.fixed_pay_dates[-1]

    def initial_guess(self, expiry: Date) -> npt.NDArray[np.float64]:
        """The average nominal, the time left and the average rate of the fixed leg.

        # C++ parity: ``initialGuess`` (gaussian1dnonstandardswaptionengine.cpp:115-147).
        """
        args = self._arguments
        nominal_sum = 0.0
        weighted_rate = 0.0
        periods = 0.0
        for i in range(bisect_right(args.fixed_reset_dates, expiry - 1), len(args.fixed_reset_dates)):
            nominal = args.fixed_nominal[i]
            rate = args.fixed_rate[i]
            nominal_sum += nominal
            weighted_rate += nominal * (0.03 if close(rate, 0.0) else rate)
            if nominal > 1e-8:  # a period without a nominal does not count
                periods += 1.0
        qassert.require(
            nominal_sum > 0.0, f"sum of nominals on fixed leg must be positive ({nominal_sum:g})"
        )
        curve = self._onefactormodel.term_structure
        return np.array(
            [
                ieee.divide(nominal_sum, periods),
                curve.time_from_reference(self.underlying_last_date()) - curve.time_from_reference(expiry),
                weighted_rate / nominal_sum,
            ],
            dtype=np.float64,
        )


__all__ = ["Gaussian1dNonstandardSwaptionEngine"]
