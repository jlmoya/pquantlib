"""LocalVolTermStructure — abstract base for local volatility surfaces.

# C++ parity: ql/termstructures/volatility/equityfx/localvoltermstructure.hpp +
#             localvoltermstructure.cpp.

Local volatility (Dupire) — ``sigma_L(t, S)`` is the diffusion coefficient
of a one-factor local-vol diffusion ``dS = mu dt + sigma_L(t,S) S dW``.
Subclasses implement ``_local_vol_impl(t, underlying_level)``; the
``local_vol`` public method performs range + strike checks first and
then delegates.

Defaults the business-day convention to ``Following``, mirroring C++.
"""

from __future__ import annotations

from abc import abstractmethod

import numpy as np

from pquantlib import qassert
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.exceptions import LibraryException
from pquantlib.math.array import Array
from pquantlib.patterns.visitor import AcyclicVisitor, visit_as
from pquantlib.termstructures.volatility_term_structure import VolatilityTermStructure
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendar import Calendar
from pquantlib.time.date import Date


class LocalVolTermStructure(VolatilityTermStructure):
    """Abstract local volatility term structure."""

    def __init_subclass__(cls) -> None:
        super().__init_subclass__()
        # An inherited batch shortcut only implements the parent's scalar formula.
        # Keep explicit batch implementations, including those that delegate to super().
        if "_local_vol_impl" in cls.__dict__ and "_local_vols_impl" not in cls.__dict__:
            cls._local_vols_impl = LocalVolTermStructure._local_vols_impl

    def __init__(
        self,
        *,
        business_day_convention: BusinessDayConvention = BusinessDayConvention.Following,
        reference_date: Date | None = None,
        calendar: Calendar | None = None,
        day_counter: DayCounter | None = None,
        settlement_days: int | None = None,
    ) -> None:
        super().__init__(
            business_day_convention=business_day_convention,
            reference_date=reference_date,
            calendar=calendar,
            day_counter=day_counter,
            settlement_days=settlement_days,
        )

    # --- subclass-implemented hook ----------------------------------------

    @abstractmethod
    def _local_vol_impl(self, t: float, underlying_level: float) -> float:
        """Subclass: local vol at (``t``, ``underlying_level``).

        Range and strike-range checks have already been performed; treat
        the call as if extrapolation is required.
        """

    def _local_vols_impl(self, t: float, underlying_levels: Array, illegal: float | None) -> Array:
        """``_local_vol_impl`` at every level. A subclass may calculate all of them at once."""
        vols = np.empty(underlying_levels.size, dtype=np.float64)
        for i, level in enumerate(underlying_levels.tolist()):
            try:
                vols[i] = self._local_vol_impl(t, level)
            except LibraryException:
                if illegal is None:
                    raise
                vols[i] = illegal
        return vols

    # --- public API --------------------------------------------------------

    def local_vol(
        self, d: Date, underlying_level: float, extrapolate: bool = False
    ) -> float:
        self.check_range(d, extrapolate)
        self.check_strike(underlying_level, extrapolate)
        t = self.time_from_reference(d)
        return self._local_vol_impl(t, underlying_level)

    def local_vol_at_time(
        self, t: float, underlying_level: float, extrapolate: bool = False
    ) -> float:
        """Time-anchored variant."""
        self.check_time_range(t, extrapolate)
        self.check_strike(underlying_level, extrapolate)
        return self._local_vol_impl(t, underlying_level)

    def accept(self, visitor: AcyclicVisitor) -> None:
        if not visit_as(LocalVolTermStructure, self, visitor):
            qassert.fail("not a local-volatility term structure visitor")

    def local_vols_at_time(
        self, t: float, underlying_levels: Array, extrapolate: bool = False, illegal: float | None = None
    ) -> Array:
        """:meth:`local_vol_at_time` at every level, which is what a finite-difference operator asks for.

        ``illegal`` is the value for the levels where there is no volatility; without it the first of them raises.
        """
        self.check_time_range(t, extrapolate)
        for level in (float(underlying_levels.min()), float(underlying_levels.max())):
            self.check_strike(level, extrapolate)
        return self._local_vols_impl(t, underlying_levels, illegal)
