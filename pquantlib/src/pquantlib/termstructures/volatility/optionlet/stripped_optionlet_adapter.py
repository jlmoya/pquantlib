"""StrippedOptionletAdapter — stripped optionlets as a volatility structure.

# C++ parity: ql/termstructures/volatility/optionlet/strippedoptionletadapter.{hpp,cpp}
# (v1.43).

Volatilities are linear in the strike for each fixing date, and then linear in
the fixing time. Smile sections put a cubic spline through the volatilities at
the strikes of the first date.
"""

from __future__ import annotations

import numpy as np

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.math import ieee
from pquantlib.math.array import Array
from pquantlib.math.interpolations.cubic_interpolation import (
    BoundaryCondition,
    CubicInterpolation,
    DerivativeApprox,
)
from pquantlib.math.interpolations.linear import LinearInterpolation
from pquantlib.patterns.lazy_object import LazyObject
from pquantlib.termstructures.volatility.interpolated_smile_section import (
    InterpolatedSmileSection,
)
from pquantlib.termstructures.volatility.optionlet.optionlet_stripper import OptionletStripper
from pquantlib.termstructures.volatility.optionlet.optionlet_volatility_structure import (
    OptionletVolatilityStructure,
)
from pquantlib.termstructures.volatility.optionlet.stripped_optionlet_base import (
    StrippedOptionletBase,
)
from pquantlib.termstructures.volatility.volatility_type import VolatilityType
from pquantlib.time.date import Date


def _spline(strikes: Array, vols: Array) -> CubicInterpolation:
    end = BoundaryCondition.Lagrange if len(strikes) >= 4 else BoundaryCondition.SecondDerivative
    return CubicInterpolation(strikes, vols, DerivativeApprox.Spline, False, end, 0.0, end, 0.0)


class StrippedOptionletAdapter(OptionletVolatilityStructure, LazyObject):
    """Adapter from a ``StrippedOptionletBase`` to a volatility structure."""

    def __init__(self, stripped: StrippedOptionletBase) -> None:
        LazyObject.__init__(self)
        OptionletVolatilityStructure.__init__(
            self,
            business_day_convention=stripped.business_day_convention(),
            calendar=stripped.calendar(),
            day_counter=stripped.day_counter(),
            settlement_days=stripped.settlement_days(),
        )
        self._stripped: StrippedOptionletBase = stripped
        self._strike_interps: list[LinearInterpolation] = []
        stripped.register_with(self)

    # --- LazyObject ------------------------------------------------------

    def _perform_calculations(self) -> None:
        self._strike_interps = [
            LinearInterpolation(
                np.asarray(self._stripped.optionlet_strikes(i), dtype=np.float64),
                np.asarray(self._stripped.optionlet_volatilities(i), dtype=np.float64),
            )
            for i in range(self._stripped.optionlet_maturities())
        ]

    def update(self) -> None:
        OptionletVolatilityStructure.update(self)
        LazyObject.update(self)

    def deep_update(self) -> None:
        self._stripped.update()
        self.update()

    # --- TermStructure interface -----------------------------------------

    def max_date(self) -> Date:
        return self._stripped.optionlet_fixing_dates()[-1]

    def min_strike(self) -> float:
        return self._stripped.optionlet_strikes(0)[0]

    def max_strike(self) -> float:
        return self._stripped.optionlet_strikes(0)[-1]

    def volatility_type(self) -> VolatilityType:
        return self._stripped.volatility_type()

    def displacement(self) -> float:
        return self._stripped.displacement()

    def optionlet_stripper(self) -> OptionletStripper | None:
        """The stripper behind the optionlets, or None if they were given."""
        return self._stripped if isinstance(self._stripped, OptionletStripper) else None

    # --- subclass hooks --------------------------------------------------

    def _smile_section_impl(self, option_date: Date | float) -> InterpolatedSmileSection:
        t = self.time_from_reference(option_date) if isinstance(option_date, Date) else option_date
        strikes = self._stripped.optionlet_strikes(0)
        return InterpolatedSmileSection(
            exercise_time=t,
            strikes=strikes,
            std_devs=[self._volatility_impl(t, k) * ieee.sqrt(t) for k in strikes],
            atm_level=None,
            interpolator=_spline,
            day_counter=Actual365Fixed(),
            volatility_type=self.volatility_type(),
            shift=self.displacement(),
        )

    def _volatility_impl(self, t: float, strike: float) -> float:
        self.calculate()
        vols = np.asarray(
            [f(strike, allow_extrapolation=True) for f in self._strike_interps], dtype=np.float64
        )
        times = np.asarray(self._stripped.optionlet_fixing_times(), dtype=np.float64)
        return LinearInterpolation(times, vols)(t, allow_extrapolation=True)
