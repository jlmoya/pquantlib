"""InterpolatedSwaptionVolatilityCube — swaption volatilities with the spreads of the market.

# C++ parity: ql/termstructures/volatility/swaption/interpolatedswaptionvolatilitycube.{hpp,cpp} (v1.43).

A smile is the volatility at the money plus the spread of each strike, which is interpolated linearly between the
options and between the swaps. Between the strikes it is interpolated linearly too.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.indexes.swap_index import SwapIndex
from pquantlib.math.ieee import sqrt
from pquantlib.math.interpolations.bilinear import BilinearInterpolation
from pquantlib.math.interpolations.linear import LinearInterpolation
from pquantlib.math.rounding import ClosestRounding
from pquantlib.quotes.quote import Quote
from pquantlib.termstructures.volatility.interpolated_smile_section import InterpolatedSmileSection
from pquantlib.termstructures.volatility.swaption.swaption_volatility_cube import SwaptionVolatilityCube
from pquantlib.termstructures.volatility.swaption.swaption_volatility_structure import (
    SwaptionVolatilityStructure,
)
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.date import Date
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit


class InterpolatedSwaptionVolatilityCube(SwaptionVolatilityCube):
    """Swaption volatility cube with interpolated volatility spreads."""

    def __init__(
        self,
        *,
        atm_vol_structure: SwaptionVolatilityStructure,
        option_tenors: Sequence[Period],
        swap_tenors: Sequence[Period],
        strike_spreads: Sequence[float],
        vol_spreads: Sequence[Sequence[Quote]],
        swap_index_base: SwapIndex,
        short_swap_index_base: SwapIndex,
        vega_weighted_smile_fit: bool = False,
    ) -> None:
        super().__init__(
            atm_vol_structure=atm_vol_structure,
            option_tenors=option_tenors,
            swap_tenors=swap_tenors,
            strike_spreads=strike_spreads,
            vol_spreads=vol_spreads,
            swap_index_base=swap_index_base,
            short_swap_index_base=short_swap_index_base,
            vega_weighted_smile_fit=vega_weighted_smile_fit,
        )
        self._index: SwapIndex = swap_index_base
        self._short_index: SwapIndex = short_swap_index_base
        self._spread_interpolators: list[BilinearInterpolation] = []

    def _perform_calculations(self) -> None:
        super()._perform_calculations()
        lengths, times = np.array(self._swap_lengths), np.array(self._option_times)
        shape = len(times), len(lengths)
        self._spread_interpolators = [
            BilinearInterpolation(
                lengths, times, np.array([row[i].value() for row in self._vol_spreads]).reshape(shape)
            )
            for i in range(len(self._strike_spreads))
        ]

    def smile_section_impl(self, option_time: float, swap_length: float) -> InterpolatedSmileSection:
        """The smile at the date and the tenor that belong to the times."""
        self.calculate()
        swap_tenor = Period(int(ClosestRounding(0)(swap_length * 12.0)), TimeUnit.Months)
        index = self._index if swap_tenor > self._short_index.tenor() else self._short_index
        option_date = index.fixing_calendar().adjust(
            self.option_date_from_time(option_time), BusinessDayConvention.Following
        )
        return self.smile_section_at_date(option_date, swap_tenor)

    def smile_section_at_date(self, option_date: Date, swap_tenor: Period) -> InterpolatedSmileSection:
        self.calculate()
        forward = self.atm_strike(option_date, swap_tenor)
        volatility = self._atm_vol.volatility(option_date, swap_tenor, forward)
        option_time = self.time_from_reference(option_date)
        swap_length = self.swap_length(swap_tenor)
        root = sqrt(option_time)
        return InterpolatedSmileSection(
            exercise_time=option_time,
            strikes=[forward + spread for spread in self._strike_spreads],
            std_devs=[
                root * (volatility + spread(swap_length, option_time, allow_extrapolation=True))
                for spread in self._spread_interpolators
            ],
            atm_level=forward,
            interpolator=LinearInterpolation,
            day_counter=Actual365Fixed(),
            volatility_type=self.volatility_type(),
            shift=self._atm_vol.shift(option_time, swap_length),
        )

    def spread_vol(self, j: int, k: int, strike_index: int) -> float:
        """The spread of the option ``j``, the swap ``k`` and the strike."""
        return self._vol_spreads[j * len(self._swap_tenors) + k][strike_index].value()
