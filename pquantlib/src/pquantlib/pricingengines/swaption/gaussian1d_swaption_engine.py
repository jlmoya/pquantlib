"""One-factor Gaussian model swaption engine (numerical integration).

# C++ parity: ql/pricingengines/swaption/gaussian1dswaptionengine.{hpp,cpp} (v1.44.1).

Backward induction on the model's standardized-state grid. Walking the
exercise dates in reverse:

1. Roll the continuation value back from the previous (later) exercise
   date by interpolating the stored NPV grid at the conditional
   ``y``-grid, re-interpolating in the unconditional grid and
   integrating the resulting piecewise cubic against the standard-normal
   density in closed form.
2. At an exercise date compute the exercise value — the remaining
   floating leg minus the remaining fixed leg, discounted with the
   model's zero bonds and divided by the numeraire — and take the max.
3. The value at ``y = 0``, ``t = 0`` times ``N(0, 0)`` is the swaption
   NPV.

All fixed coupons whose period start is on or after the exercise date
are part of the exercise-into right (the C++ selection is
``upper_bound(schedule.dates(), expiry0 - 1)``, i.e. inclusive of
``expiry0`` itself).

An overnight coupon is worth its compounded rate, also with a lookback that has
an observation shift, and with a payment lag. A lookback without the shift and a
lockout are only approximated, as if the coupon had none, and averaged fixings
are priced as if they were compounded.

Cash-settled (ParYieldCurve) swaptions are rejected. Non-constant
nominals are rejected.
"""

from __future__ import annotations

from bisect import bisect_right
from typing import TYPE_CHECKING

import numpy as np

from pquantlib import qassert
from pquantlib.instruments.swap import SwapType
from pquantlib.instruments.swaption import (
    SettlementMethod,
    SwaptionArguments,
    SwaptionResults,
)
from pquantlib.math.array import Array
from pquantlib.models.shortrate.gaussian1d_model import Gaussian1dModel
from pquantlib.patterns.observer import observe
from pquantlib.payoffs import OptionType
from pquantlib.pricingengines.generic_engine import GenericEngine
from pquantlib.pricingengines.swaption.gaussian1d_roll_back import (
    ExerciseProbabilities,
    Probabilities,
    RollBack,
    floating_rates,
)

if TYPE_CHECKING:
    from pquantlib.termstructures.protocols import YieldTermStructureProtocol
    from pquantlib.time.date import Date


class Gaussian1dSwaptionEngine(GenericEngine[SwaptionArguments, SwaptionResults]):
    """Swaption engine under a one-factor Gaussian short-rate model.

    # C++ parity: ``class Gaussian1dSwaptionEngine`` in
    # gaussian1dswaptionengine.hpp:59-112.
    """

    Probabilities = Probabilities

    def __init__(
        self,
        model: Gaussian1dModel,
        integration_points: int = 64,
        stddevs: float = 7.0,
        extrapolate_payoff: bool = True,
        flat_payoff_extrapolation: bool = False,
        discount_curve: YieldTermStructureProtocol | None = None,
        probabilities: Probabilities = Probabilities.None_,
    ) -> None:
        # # C++ parity: gaussian1dswaptionengine.hpp:69-99.
        super().__init__(SwaptionArguments(), SwaptionResults())
        self._model: Gaussian1dModel = model
        self._integration_points: int = int(integration_points)
        self._stddevs: float = float(stddevs)
        self._extrapolate_payoff: bool = bool(extrapolate_payoff)
        self._flat_payoff_extrapolation: bool = bool(flat_payoff_extrapolation)
        self._discount_curve: YieldTermStructureProtocol | None = discount_curve
        self._probabilities: Probabilities = probabilities
        observe(self, model)
        observe(self, discount_curve)

    # --- engine -------------------------------------------------------

    def calculate(self) -> None:
        """# C++ parity: ``Gaussian1dSwaptionEngine::calculate`` (gaussian1dswaptionengine.cpp:28-365)."""
        args = self._arguments
        model = self._model
        curve = self._discount_curve
        qassert.require(
            args.settlement_method != SettlementMethod.ParYieldCurve,
            "cash settled (ParYieldCurve) swaptions not priced with Gaussian1dSwaptionEngine",
        )
        qassert.require(args.nominal is not None, "non-constant nominals are not supported yet")

        settlement = model.term_structure.reference_date()
        assert args.exercise is not None
        exercise_dates = args.exercise.dates()
        if exercise_dates[-1] <= settlement:
            self._results.value = 0.0
            return

        first_alive = bisect_right(exercise_dates, settlement)
        option_type = OptionType.Call if args.swap_type == SwapType.Payer else OptionType.Put
        roll_back = RollBack(
            model,
            self._integration_points,
            self._stddevs,
            self._extrapolate_payoff,
            self._flat_payoff_extrapolation,
            option_type,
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
            with np.errstate(all="ignore"):
                values = (
                    float(option_type) * self._swap_npvs(expiry, states) / model.numeraires(time0, states, curve)
                )
            for k, (state, value) in enumerate(zip(states.tolist(), values.tolist(), strict=True)):
                now[:, k] = expected(state)
                exercised.at_exercise_date(now[1:, k], i - first_alive, time0, state, value >= now[0, k])
                now[0, k] = max(float(now[0, k]), value)
            later = now
            time1 = time0

        today = np.array(roll_back.between(later, time1, 0.0)(0.0), dtype=np.float64)
        self._results.value = float(today[0]) * model.numeraire(0.0, 0.0, curve)
        if exercised.count > 0:
            self._results.additional_results["probabilities"] = exercised.today(today[1:])

    def _swap_npvs(self, expiry: Date, states: Array) -> Array:
        """The floating flows less the fixed ones that are exercised into, at ``expiry`` in each of ``states``.

        # C++ parity: gaussian1dswaptionengine.cpp:270-299.
        """
        args = self._arguments
        model = self._model
        curve = self._discount_curve
        swap = args.swap
        nominal = args.nominal
        assert swap is not None
        assert nominal is not None
        leg = swap.floating_leg()

        floating = np.zeros(states.size, dtype=np.float64)
        for i in range(bisect_right(swap.floating_schedule().dates, expiry - 1), len(args.floating_coupons)):
            floating += (
                nominal
                * args.floating_accrual_times[i]
                * (
                    args.floating_spreads[i]
                    + floating_rates(
                        model,
                        leg[i],
                        args.floating_fixing_dates[i],  # type: ignore[arg-type]
                        swap.ibor_index(),  # type: ignore[arg-type]
                        expiry,
                        states,
                    )
                )
                * model.zerobonds_date(args.floating_pay_dates[i], expiry, states, curve)  # type: ignore[arg-type]
            )
        fixed = np.zeros(states.size, dtype=np.float64)
        for i in range(bisect_right(swap.fixed_schedule().dates, expiry - 1), len(args.fixed_coupons)):
            fixed += args.fixed_coupons[i] * model.zerobonds_date(
                args.fixed_pay_dates[i],  # type: ignore[arg-type]
                expiry,
                states,
                curve,
            )
        return floating - fixed


__all__ = ["Gaussian1dSwaptionEngine", "Probabilities"]
