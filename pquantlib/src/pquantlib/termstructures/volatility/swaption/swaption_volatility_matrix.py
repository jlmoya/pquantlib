"""SwaptionVolatilityMatrix — swaption volatilities at the money, by option and swap.

# C++ parity: ql/termstructures/volatility/swaption/swaptionvolmatrix.{hpp,cpp} (v1.43).

The rows belong to the options and the columns to the swaps. Between them the volatilities, and the shifts of a
shifted lognormal matrix, are interpolated linearly in both directions; ``flat_extrapolation`` keeps the ones of
the border outside of the matrix. The strike has no effect.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np

from pquantlib import qassert
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.math.constants import QL_MAX_REAL
from pquantlib.math.interpolations.bilinear import BilinearInterpolation
from pquantlib.math.interpolations.flat_extrapolation_2d import FlatExtrapolator2D
from pquantlib.math.interpolations.interpolation_2d import Interpolation2D
from pquantlib.math.matrix import Matrix
from pquantlib.quotes.quote import Quote
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.flat_smile_section import FlatSmileSection
from pquantlib.termstructures.volatility.swaption.swaption_volatility_discrete import (
    SwaptionVolatilityDiscrete,
)
from pquantlib.termstructures.volatility.volatility_type import VolatilityType
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendar import Calendar
from pquantlib.time.date import Date
from pquantlib.time.period import Period


class SwaptionVolatilityMatrix(SwaptionVolatilityDiscrete):
    """ATM swaption-volatility matrix with bilinear interpolation.

    The volatilities are numbers or quotes. The matrix follows the quotes, and the evaluation date if it has no
    ``reference_date``.
    """

    def __init__(
        self,
        *,
        business_day_convention: BusinessDayConvention,
        swap_tenors: Sequence[Period],
        volatilities: Matrix | Sequence[Sequence[float | Quote]],
        calendar: Calendar,
        day_counter: DayCounter,
        option_tenors: Sequence[Period] | None = None,
        option_dates: Sequence[Date] | None = None,
        reference_date: Date | None = None,
        settlement_days: int | None = None,
        flat_extrapolation: bool = False,
        volatility_type: VolatilityType = VolatilityType.ShiftedLognormal,
        shifts: Matrix | Sequence[Sequence[float]] | None = None,
    ) -> None:
        super().__init__(
            business_day_convention=business_day_convention,
            option_tenors=option_tenors,
            option_dates=option_dates,
            swap_tenors=swap_tenors,
            calendar=calendar,
            day_counter=day_counter,
            reference_date=reference_date,
            settlement_days=settlement_days,
        )
        rows: Iterable[Iterable[float | Quote]] = volatilities
        self._vol_quotes: list[list[Quote]] = [
            [v if isinstance(v, Quote) else SimpleQuote(float(v)) for v in row] for row in rows
        ]
        self._check_shape([len(row) for row in self._vol_quotes], "vol")
        if shifts is None or len(shifts) == 0:
            self._shifts: Matrix = np.zeros((len(self._option_dates), len(self._swap_tenors)))
        else:
            self._check_shape([len(row) for row in shifts], "shift")
            self._shifts = np.array(shifts, dtype=np.float64)
        self._flat_extrapolation: bool = flat_extrapolation
        self._volatility_type: VolatilityType = volatility_type
        for row in self._vol_quotes:
            for quote in row:
                quote.register_with(self)
        # no quote is asked before the first calculation
        self._volatilities: Matrix = np.zeros_like(self._shifts)
        self._interpolate()

    def _check_shape(self, columns: Sequence[int], name: str) -> None:
        """# C++ parity: ``checkInputs`` (swaptionvolmatrix.cpp:238-265)."""
        n_options, n_swaps = len(self._option_dates), len(self._swap_tenors)
        qassert.require(
            n_options == len(columns),
            f"mismatch between number of option dates ({n_options}) and number of rows ({len(columns)}) "
            f"in the {name} matrix",
        )
        for n in columns:
            qassert.require(
                n_swaps == n,
                f"mismatch between number of swap tenors ({n_swaps}) and number of columns ({n}) "
                f"in the {name} matrix",
            )

    def _interpolate(self) -> None:
        lengths, times = np.array(self._swap_lengths), np.array(self._option_times)

        def interpolation(z: Matrix) -> Interpolation2D:
            bilinear = BilinearInterpolation(lengths, times, z)
            return FlatExtrapolator2D(bilinear) if self._flat_extrapolation else bilinear

        self._interpolation: Interpolation2D = interpolation(self._volatilities)
        self._interpolation_shifts: Interpolation2D = interpolation(self._shifts)

    # --- LazyObject interface --------------------------------------------

    def _perform_calculations(self) -> None:
        super()._perform_calculations()
        self._volatilities = np.array([[q.value() for q in row] for row in self._vol_quotes])
        self._interpolate()

    # --- inspectors ------------------------------------------------------

    def volatility_type(self) -> VolatilityType:
        return self._volatility_type

    def volatilities(self) -> Matrix:
        self.calculate()
        return self._volatilities.copy()

    def locate(self, option: Date | float, swap: Period | float) -> tuple[int, int]:
        """The row and the column of the lower corner of the cell around the option and the swap."""
        option_time, swap_length = self._times(option, swap)
        return self._interpolation.locate_y(option_time), self._interpolation.locate_x(swap_length)

    # --- TermStructure interface -----------------------------------------

    def max_date(self) -> Date:
        return self._option_dates[-1]

    def min_strike(self) -> float:
        return -QL_MAX_REAL

    def max_strike(self) -> float:
        return QL_MAX_REAL

    def max_swap_tenor(self) -> Period:
        return self._swap_tenors[-1]

    # --- impl ------------------------------------------------------------

    def _volatility_impl(self, option_time: float, swap_length: float, strike: float) -> float:
        self.calculate()
        return self._interpolation(swap_length, option_time, allow_extrapolation=True)

    def _shift_impl(self, option_time: float, swap_length: float) -> float:
        self.calculate()
        return self._interpolation_shifts(swap_length, option_time, allow_extrapolation=True)

    def smile_section_impl(self, option_time: float, swap_length: float) -> FlatSmileSection:
        return FlatSmileSection(
            volatility=self._volatility_impl(option_time, swap_length, 0.05),  # the strike has no effect
            exercise_time=option_time,
            day_counter=self.day_counter(),
            volatility_type=self._volatility_type,
            shift=self.shift(option_time, swap_length, True),
        )
