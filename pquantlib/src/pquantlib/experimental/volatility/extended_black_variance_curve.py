"""ExtendedBlackVarianceCurve — Quote-backed Black variance curve.

# C++ parity: ql/experimental/volatility/extendedblackvariancecurve.{hpp,cpp}
# (v1.44.1).

Like :class:`~pquantlib.termstructures.volatility.equity_fx.black_variance_curve.BlackVarianceCurve`,
but the input volatilities are *live quotes* (:class:`Quote`) rather
than raw floats. The variances are interpolated linearly in time;
``set_interpolation`` takes another interpolation.

The (date, vol-quote) pillars are converted to (t, variance) where
``variance[j] = t[j] * vol[j-1]^2`` with a ``(t=0, variance=0)`` anchor
prepended. ``update()`` re-reads every quote and refits the interpolator,
so a downstream quote change refreshes the curve.

Divergence from C++: no ``Handle`` wrapper. We take :class:`Quote` objects
directly and register as their observer (matching the C++ ``registerWith``
calls).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from pquantlib import qassert
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.math.constants import QL_MAX_REAL
from pquantlib.math.interpolations.interpolation import Interpolation
from pquantlib.math.interpolations.linear import Linear
from pquantlib.math.interpolations.log_interpolation import Interpolator
from pquantlib.patterns.visitor import AcyclicVisitor, visit_as
from pquantlib.quotes.quote import Quote
from pquantlib.termstructures.volatility.equity_fx.black_vol_term_structure import (
    BlackVarianceTermStructure,
)
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.date import Date


class ExtendedBlackVarianceCurve(BlackVarianceTermStructure):
    """Black variance curve modelled from Quote-backed vols."""

    def __init__(
        self,
        *,
        reference_date: Date,
        dates: Sequence[Date],
        volatilities: Sequence[Quote],
        day_counter: DayCounter,
        force_monotone_variance: bool = True,
    ) -> None:
        super().__init__(
            business_day_convention=BusinessDayConvention.Following,
            reference_date=reference_date,
            day_counter=day_counter,
        )
        qassert.require(
            len(dates) == len(volatilities),
            "size mismatch between dates and volatilities",
        )
        qassert.require(len(dates) >= 1, "at least one date required")
        qassert.require(
            dates[0] > reference_date,
            "cannot have dates_[0] <= referenceDate",
        )

        n = len(dates)
        times: list[float] = [0.0] * (n + 1)
        for j in range(1, n + 1):
            t_j = day_counter.year_fraction(reference_date, dates[j - 1])
            qassert.require(t_j > times[j - 1], "dates must be sorted unique!")
            times[j] = t_j

        self._max_date: Date = dates[-1]
        self._times: list[float] = times
        self._volatilities: list[Quote] = list(volatilities)
        self._force_monotone_variance: bool = force_monotone_variance
        self._interpolator: Interpolator = Linear()
        self._variances: list[float] = [0.0] * (n + 1)

        self._set_variances()
        self._interpolate()

        # Register with each quote so the curve refreshes on quote changes.
        for q in self._volatilities:
            q.register_with(self)

    # --- internal ----------------------------------------------------------

    def _set_variances(self) -> None:
        """Recompute (t, variance) from the current quote values.

        # C++ parity: ExtendedBlackVarianceCurve::setVariances.
        """
        self._variances[0] = 0.0
        for j in range(1, len(self._volatilities) + 1):
            sigma = self._volatilities[j - 1].value()
            self._variances[j] = self._times[j] * sigma * sigma
            qassert.require(
                self._variances[j] >= self._variances[j - 1]
                or not self._force_monotone_variance,
                "variance must be non-decreasing",
            )

    def set_interpolation(self, interpolator: Interpolator | None = None) -> None:
        """Interpolate the variances with ``interpolator``, e.g. ``Cubic()``; the default is ``Linear()``.

        # C++ parity: ``ExtendedBlackVarianceCurve::setInterpolation<Interpolator>`` (v1.44.1).
        """
        self._interpolator = interpolator or Linear()
        self._interpolate()
        self.notify_observers()

    def _interpolate(self) -> None:
        self._variance_curve: Interpolation = self._interpolator.interpolate(
            np.asarray(self._times, dtype=np.float64),
            np.asarray(self._variances, dtype=np.float64),
        )

    def update(self) -> None:
        """Observer.update — re-read quotes, refit, propagate.

        # C++ parity: ExtendedBlackVarianceCurve::update.
        """
        self._set_variances()
        self._interpolate()
        self.notify_observers()

    # --- TermStructure / VolatilityTermStructure ---------------------------

    def max_date(self) -> Date:
        return self._max_date

    def min_strike(self) -> float:
        return -QL_MAX_REAL

    def max_strike(self) -> float:
        return QL_MAX_REAL

    # --- BlackVarianceTermStructure ----------------------------------------

    def _black_variance_impl(self, t: float, strike: float) -> float:
        _ = strike  # strike-independent
        if t <= self._times[-1]:
            return self._variance_curve(t, allow_extrapolation=True)
        # flat-variance-per-time extrapolation beyond the last pillar.
        # C++ parity: ``varianceCurve_(times_.back(), true)*t/times_.back()``.
        return (
            self._variance_curve(self._times[-1], allow_extrapolation=True)
            * t
            / self._times[-1]
        )

    def accept(self, visitor: AcyclicVisitor) -> None:
        if not visit_as(ExtendedBlackVarianceCurve, self, visitor):
            super().accept(visitor)


__all__ = ["ExtendedBlackVarianceCurve"]
