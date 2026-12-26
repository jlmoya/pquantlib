"""Gaussian1dFloatFloatSwaptionEngine — float-float swaptions in a one-factor Gaussian model.

# C++ parity: ql/pricingengines/swaption/gaussian1dfloatfloatswaptionengine.{hpp,cpp}.

The engine goes back through the fixing dates of both legs and the exercise dates. Between two of them it
rolls the values of the option and of the underlying back on the grid of the model's states; at a fixing
date the coupon, estimated in the model, joins the underlying; at an exercise date the option is worth at
least what exercise gives.

All coupons whose fixing date is on or after the exercise date are part of what is exercised into. Cash
settled swaptions with a par yield curve are refused.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from pquantlib import qassert
from pquantlib.indexes.ibor_index import IborIndex
from pquantlib.indexes.swap_index import SwapIndex
from pquantlib.indexes.swap_spread_index import SwapSpreadIndex
from pquantlib.instruments.float_float_swaption import (
    FloatFloatSwaptionArguments,
    FloatFloatSwaptionResults,
)
from pquantlib.instruments.swap import SwapType
from pquantlib.instruments.swaption import SettlementMethod
from pquantlib.math import ieee
from pquantlib.math.array import total
from pquantlib.models.shortrate.gaussian1d_model import Gaussian1dModel
from pquantlib.patterns.observer import observe
from pquantlib.payoffs import OptionType
from pquantlib.pricingengines.generic_model_engine import GenericModelEngine
from pquantlib.pricingengines.swaption.basket_generating_engine import BasketGeneratingEngine
from pquantlib.pricingengines.swaption.gaussian1d_roll_back import (
    ExerciseProbabilities,
    Probabilities,
    RollBack,
)
from pquantlib.rebated_exercise import RebatedExercise
from pquantlib.termstructures.relinkable_yield_term_structure import linked
from pquantlib.time.date import Date

if TYPE_CHECKING:
    from pquantlib.indexes.interest_rate_index import InterestRateIndex
    from pquantlib.quotes.quote import Quote
    from pquantlib.termstructures.protocols import YieldTermStructureProtocol


@dataclass(frozen=True, slots=True)
class _Leg:
    """The arguments of one leg."""

    index: InterestRateIndex | None
    fixing_dates: list[Date]
    pay_dates: list[Date]
    accrual_times: list[float]
    nominals: list[float]
    spreads: list[float]
    gearings: list[float]
    capped_rates: list[float | None]
    floored_rates: list[float | None]
    coupons: list[float | None]
    is_redemption_flow: list[bool]


class Gaussian1dFloatFloatSwaptionEngine(
    GenericModelEngine[Gaussian1dModel, FloatFloatSwaptionArguments, FloatFloatSwaptionResults],
    BasketGeneratingEngine,
):
    """# C++ parity: ``class Gaussian1dFloatFloatSwaptionEngine`` (gaussian1dfloatfloatswaptionengine.hpp:57-153).

    ``include_todays_exercise`` lets the option be exercised on the reference date. ``oas`` is a spread, with
    continuous compounding and the day counter of the model's curve, for all discounting.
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
        include_todays_exercise: bool = False,
        probabilities: Probabilities = Probabilities.None_,
    ) -> None:
        GenericModelEngine.__init__(  # pyright: ignore[reportUnknownMemberType]
            self, FloatFloatSwaptionArguments(), FloatFloatSwaptionResults(), model
        )
        BasketGeneratingEngine.__init__(self, model, oas, discount_curve)
        self._integration_points: int = integration_points
        self._stddevs: float = stddevs
        self._extrapolate_payoff: bool = extrapolate_payoff
        self._flat_payoff_extrapolation: bool = flat_payoff_extrapolation
        self._discount_curve: YieldTermStructureProtocol | None = discount_curve
        self._include_todays_exercise: bool = include_todays_exercise
        self._probabilities: Probabilities = probabilities
        observe(self, oas)
        observe(self, discount_curve)

    def discounting_curve(self) -> YieldTermStructureProtocol:
        """The curve given, or else the one of the model."""
        return linked(self._discount_curve) or self._onefactormodel.term_structure

    def calculate(self) -> None:
        """# C++ parity: ``calculate`` (gaussian1dfloatfloatswaptionengine.cpp:27-56)."""
        args = self._arguments
        qassert.require(
            args.settlement_method != SettlementMethod.ParYieldCurve,
            "cash settled (ParYieldCurve) swaptions not priced with Gaussian1dFloatFloatSwaptionEngine",
        )
        settlement = self._onefactormodel.term_structure.reference_date()
        assert args.exercise is not None
        if args.exercise.dates()[-1] <= settlement:
            self._results.value = 0.0
            return
        value, underlying_value = self._npvs(
            settlement, 0.0, self._include_todays_exercise, self._probabilities
        )
        self._results.value = value
        self._results.additional_results["underlyingValue"] = underlying_value

    # --- BasketGeneratingEngine hooks ---------------------------------

    def underlying_npv(self, expiry: Date, y: float) -> float:
        """# C++ parity: ``underlyingNpv`` (gaussian1dfloatfloatswaptionengine.cpp:58-63)."""
        return self._npvs(expiry, y, True, Probabilities.None_)[1]

    def underlying_type(self) -> SwapType:
        """# C++ parity: ``underlyingType`` (gaussian1dfloatfloatswaptionengine.cpp:65-67)."""
        swap = self._arguments.swap
        assert swap is not None
        return swap.type()

    def underlying_last_date(self) -> Date:
        """# C++ parity: ``underlyingLastDate`` (gaussian1dfloatfloatswaptionengine.cpp:70-74)."""
        return max(self._arguments.leg1_pay_dates[-1], self._arguments.leg2_pay_dates[-1])

    def initial_guess(self, expiry: Date) -> npt.NDArray[np.float64]:
        """The average nominal and the weighted maturity of the first leg, and a rate of 3%.

        # C++ parity: ``initialGuess`` (gaussian1dfloatfloatswaptionengine.cpp:77-107).
        """
        args = self._arguments
        first = bisect_right(args.leg1_reset_dates, expiry - 1)
        nominals = args.nominal1[first:]
        average = ieee.divide(total(nominals), len(args.leg1_reset_dates) - first)
        weighted = total(t * n for t, n in zip(args.leg1_accrual_times[first:], nominals, strict=True))
        return np.array([average, ieee.divide(weighted, average), 0.03], dtype=np.float64)

    # --- the values of the option and of the underlying ----------------

    def _npvs(
        self, expiry: Date, y: float, include_exercise_on_expiry: bool, probabilities: Probabilities
    ) -> tuple[float, float]:
        """The value of the option and that of the underlying in the state ``y`` at ``expiry``.

        # C++ parity: ``npvs`` (gaussian1dfloatfloatswaptionengine.cpp:110-691).
        """
        args = self._arguments
        model = self._onefactormodel
        curve = self._discount_curve
        exercise = args.exercise
        assert exercise is not None
        exercise_dates = exercise.dates()
        leg1, leg2 = self._legs()

        # Only what happens on or after the expiry is part of the deal that is exercised into.
        last_gone = expiry - 1 if include_exercise_on_expiry else expiry
        events = sorted({d for d in (*exercise_dates, *leg1.fixing_dates, *leg2.fixing_dates) if d > last_gone})
        exercises_left = len(exercise_dates) - bisect_right(exercise_dates, last_gone)

        option_type = OptionType.Call if args.type == SwapType.Payer else OptionType.Put
        sign = float(option_type)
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
        exercised = ExerciseProbabilities(probabilities, model, curve, exercises_left)

        qassert.require(
            isinstance(args.index1, (IborIndex, SwapIndex, SwapSpreadIndex)),
            "index1 must be ibor or swap or swap spread index",
        )
        qassert.require(
            isinstance(args.index2, (IborIndex, SwapIndex, SwapSpreadIndex)),
            "index2 must be ibor or swap or swap spread index",
        )

        # The first row is the option, the second the underlying, the others are the probabilities.
        later = np.zeros((2 + exercised.count, states.size), dtype=np.float64)
        time1: float | None = None
        time0 = 0.0
        # The expiry comes last, but only once if something happens on it.
        dates = [*reversed(events)] if events and events[0] == expiry else [*reversed(events), expiry]
        for event in dates:
            happens = event in events
            is_exercise = event in exercise_dates
            time0 = max(model.term_structure.time_from_reference(event), 0.0)
            expected = roll_back.between(later, time1, time0)
            now = np.zeros_like(later)
            for k in range(states.size if event > expiry else 1):
                state = float(states[k]) if event > expiry else y
                now[:, k] = expected(state)
                if not happens:
                    continue
                if event in leg1.fixing_dates:
                    now[1, k] -= self._coupons(leg1, event, time0, state)
                if event in leg2.fixing_dates:
                    now[1, k] += self._coupons(leg2, event, time0, state)
                if is_exercise:
                    value = sign * float(now[1, k])
                    if isinstance(exercise, RebatedExercise):
                        j = exercise_dates.index(event)
                        payment = exercise.rebate_payment_date(j)
                        value += (
                            exercise.rebate(j)
                            * model.zerobond_date(payment, event)
                            * self._spread_factor(event, payment)
                            / model.numeraire(time0, state, curve)
                        )
                    exercised.at_exercise_date(
                        now[2:, k], exercises_left - 1, time0, float(states[k]), value >= now[0, k]
                    )
                    now[0, k] = max(float(now[0, k]), value)
            if is_exercise:
                exercises_left -= 1
            later = now
            time1 = time0

        numeraire = model.numeraire(time0, y, curve)
        if exercised.count > 0:
            self._results.additional_results["probabilities"] = exercised.today(later[2:, 0])
        return float(later[0, 0]) * numeraire, float(later[1, 0]) * numeraire * sign

    def _legs(self) -> tuple[_Leg, _Leg]:
        args = self._arguments
        return (
            _Leg(
                args.index1,
                args.leg1_fixing_dates,
                args.leg1_pay_dates,
                args.leg1_accrual_times,
                args.nominal1,
                args.leg1_spreads,
                args.leg1_gearings,
                args.leg1_capped_rates,
                args.leg1_floored_rates,
                args.leg1_coupons,
                args.leg1_is_redemption_flow,
            ),
            _Leg(
                args.index2,
                args.leg2_fixing_dates,
                args.leg2_pay_dates,
                args.leg2_accrual_times,
                args.nominal2,
                args.leg2_spreads,
                args.leg2_gearings,
                args.leg2_capped_rates,
                args.leg2_floored_rates,
                args.leg2_coupons,
                args.leg2_is_redemption_flow,
            ),
        )

    def _spread_factor(self, start: Date, end: Date) -> float:
        """What the spread takes off a payment on ``end`` as seen from ``start``."""
        if self._oas is None:
            return 1.0
        day_counter = self._onefactormodel.term_structure.day_counter()
        return ieee.exp(-self._oas.value() * day_counter.year_fraction(start, end))

    def _coupons(self, leg: _Leg, event: Date, time: float, y: float) -> float:
        """The value, over the numeraire, of all the flows that fix on ``event``.

        # C++ parity: gaussian1dfloatfloatswaptionengine.cpp:430-589. The spread is that of the first flow
        # for all of them.
        """
        model = self._onefactormodel
        curve = self._discount_curve
        first = leg.fixing_dates.index(event)
        spread = self._spread_factor(event, leg.pay_dates[first])
        numeraire = model.numeraire(time, y, curve)
        value = 0.0
        j = first
        while j < len(leg.fixing_dates) and leg.fixing_dates[j] == event:
            if leg.is_redemption_flow[j]:
                amount = leg.coupons[j]
                assert amount is not None
            else:
                rate = leg.spreads[j] + leg.gearings[j] * self._fixing(leg.index, event, y)
                cap, floor = leg.capped_rates[j], leg.floored_rates[j]
                if cap is not None:
                    rate = min(cap, rate)
                if floor is not None:
                    rate = max(floor, rate)
                amount = rate * leg.nominals[j] * leg.accrual_times[j]
            value += amount * model.zerobond_date(leg.pay_dates[j], event, y, curve) / numeraire * spread
            j += 1
        return value

    def _fixing(self, index: InterestRateIndex | None, event: Date, y: float) -> float:
        """The model's estimate of the fixing on ``event`` in the state ``y``."""
        model = self._onefactormodel
        if isinstance(index, IborIndex):
            return model.forward_rate(event, event, y, index)
        if isinstance(index, SwapIndex):
            return model.swap_rate(event, index.tenor(), event, y, index)
        assert isinstance(index, SwapSpreadIndex)
        first, second = index.swap_index1(), index.swap_index2()
        return index.gearing1() * model.swap_rate(
            event, first.tenor(), event, y, first
        ) + index.gearing2() * model.swap_rate(event, second.tenor(), event, y, second)


__all__ = ["Gaussian1dFloatFloatSwaptionEngine"]
