"""What the Gaussian1d swaption engines share.

That is what they do with the values on the grid of states between two dates, and the rate of a coupon of the
floating leg.

# C++ parity: the engines have these statements each for itself, once for the values of the option and once
# more for the probabilities (ql/pricingengines/swaption/gaussian1dswaptionengine.cpp:136-268,
# gaussian1dnonstandardswaptionengine.cpp:226-379, gaussian1dfloatfloatswaptionengine.cpp:224-422).
"""

from __future__ import annotations

from collections.abc import Callable
from enum import IntEnum
from typing import TYPE_CHECKING

import numpy as np

from pquantlib.cashflows.overnight_indexed_coupon import OvernightIndexedCoupon
from pquantlib.math import ieee
from pquantlib.math.array import Array
from pquantlib.models.shortrate.gaussian1d_model import (
    EXTRAPOLATION_BOUND,
    Gaussian1dModel,
    payoff_interpolation,
)
from pquantlib.payoffs import OptionType

if TYPE_CHECKING:
    from pquantlib.cashflows.cash_flow import CashFlow
    from pquantlib.indexes.ibor_index import IborIndex
    from pquantlib.quotes.quote import Quote
    from pquantlib.termstructures.protocols import YieldTermStructureProtocol
    from pquantlib.time.date import Date


class Probabilities(IntEnum):
    """Which probabilities of exercise an engine gives, if any.

    # C++ parity: the ``Probabilities`` enumeration of each engine (gaussian1dswaptionengine.hpp:62-67).
    """

    None_ = 0
    Naive = 1
    Digital = 2


def floating_rate(
    model: Gaussian1dModel, coupon: CashFlow, fixing: Date, index: IborIndex, expiry: Date, y: float
) -> float:
    """The rate of ``coupon`` at ``expiry`` in the state ``y``, without its gearing and spread.

    That of an overnight coupon is compounded over the whole period. What counts is the coupon and not the
    index: a leg of Ibor coupons on an overnight index has one fixing for each period.

    # C++ parity: gaussian1dswaptionengine.cpp:274-280, gaussian1dnonstandardswaptionengine.cpp:78-83.
    """
    if isinstance(coupon, OvernightIndexedCoupon):
        return model.compounded_rate(coupon, expiry, y, index.forecast_term_structure())
    return model.forward_rate(fixing, expiry, y, index)


def floating_rates(
    model: Gaussian1dModel, coupon: CashFlow, fixing: Date, index: IborIndex, expiry: Date, states: Array
) -> Array:
    """``floating_rate`` for each of ``states``."""
    if isinstance(coupon, OvernightIndexedCoupon):
        rates = [floating_rate(model, coupon, fixing, index, expiry, y) for y in states.tolist()]
        return np.array(rates, dtype=np.float64)
    return model.forward_rates(fixing, expiry, states, index)


class RollBack:
    """The expected values, at a state of an earlier date, of what is known at a later one."""

    def __init__(
        self,
        model: Gaussian1dModel,
        integration_points: int,
        stddevs: float,
        extrapolate_payoff: bool,
        flat_payoff_extrapolation: bool,
        option_type: OptionType,
        oas: Quote | None = None,
    ) -> None:
        self._model: Gaussian1dModel = model
        self._integration_points: int = integration_points
        self._stddevs: float = stddevs
        self._extrapolate_payoff: bool = extrapolate_payoff
        self._flat_payoff_extrapolation: bool = flat_payoff_extrapolation
        self._option_type: OptionType = option_type
        self._oas: Quote | None = oas
        self.states: Array = model.y_grid(stddevs, integration_points)

    def between(self, grids: Array, time1: float | None, time0: float) -> Callable[[float], list[float]]:
        """The function that gives, for a state at ``time0``, the expected value of each row of ``grids``.

        A row has the values for each of ``states`` at ``time1``; without a ``time1`` there is no later date
        and everything is zero.
        """
        if time1 is None:
            return lambda _: [0.0] * len(grids)
        payoffs = [payoff_interpolation(self.states, grid) for grid in grids]
        spread = 1.0 if self._oas is None else ieee.exp(-self._oas.value() * (time1 - time0))

        def expected(y: float) -> list[float]:
            later = self._model.y_grid(self._stddevs, self._integration_points, time1, time0, y)
            return [
                self._integral(
                    np.array([payoff(float(s), allow_extrapolation=True) for s in later], dtype=np.float64),
                    spread,
                )
                for payoff in payoffs
            ]

        return expected

    def _integral(self, p: Array, factor: float) -> float:
        """The integral of the interpolated ``p`` over all states, each part times ``factor``."""
        z = self.states
        spline = payoff_interpolation(z, p)
        a, b, c = spline.a_coefficients(), spline.b_coefficients(), spline.c_coefficients()

        def part(i: int, x0: float, x1: float, flat: bool = False) -> float:
            cubic = (0.0, 0.0, 0.0) if flat else (float(c[i]), float(b[i]), float(a[i]))
            return (
                Gaussian1dModel.gaussian_shifted_polynomial_integral(
                    0.0, *cubic, float(p[i]), float(z[i]), x0, x1
                )
                * factor
            )

        lowest, highest, last = float(z[0]), float(z[-1]), z.size - 2
        result = 0.0
        for i in range(z.size - 1):
            result += part(i, float(z[i]), float(z[i + 1]))
        if self._extrapolate_payoff:
            if self._flat_payoff_extrapolation:
                result += part(last, highest, EXTRAPOLATION_BOUND, flat=True)
                result += part(0, -EXTRAPOLATION_BOUND, lowest, flat=True)
            elif self._option_type == OptionType.Call:
                result += part(last, highest, EXTRAPOLATION_BOUND)
            else:
                result += part(0, -EXTRAPOLATION_BOUND, lowest)
        return result


class ExerciseProbabilities:
    """The probability of exercise at each date that is left, and, as the last one, of none at all."""

    def __init__(
        self,
        kind: Probabilities,
        model: Gaussian1dModel,
        discount_curve: YieldTermStructureProtocol | None,
        dates: int,
    ) -> None:
        self._kind: Probabilities = kind
        self._model: Gaussian1dModel = model
        self._discount_curve: YieldTermStructureProtocol | None = discount_curve
        self.count: int = 0 if kind == Probabilities.None_ else dates + 1

    def at_exercise_date(self, values: Array, date: int, time: float, y: float, exercised: bool) -> None:
        """Change the ``values`` for the state ``y`` at the exercise date with this index and ``time``."""
        if self.count == 0:
            return
        one = 1.0
        if self._kind == Probabilities.Digital:
            one /= self._model.zerobond(time, 0.0, 0.0, self._discount_curve) * self._model.numeraire(
                time, y, self._discount_curve
            )
        if date == self.count - 2:
            values[-1] = one
        if exercised:
            values[date] = one
            values[date + 1 :] = 0.0

    def today(self, values: Array) -> list[float]:
        """The probabilities from the ``values`` rolled back to the reference date."""
        scale = (
            1.0
            if self._kind == Probabilities.Naive
            else self._model.numeraire(0.0, 0.0, self._discount_curve)
        )
        return [float(v) * scale for v in values]


__all__ = ["ExerciseProbabilities", "Probabilities", "RollBack", "floating_rate", "floating_rates"]
