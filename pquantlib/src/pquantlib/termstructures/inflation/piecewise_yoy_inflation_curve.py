"""PiecewiseYoYInflationCurve — year-on-year inflation curve bootstrapped from market quotes.

# C++ parity: ql/termstructures/inflation/piecewiseyoyinflationcurve.hpp (v1.43).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.math.interpolations.linear import LinearInterpolation
from pquantlib.termstructures.bootstrap.iterative_bootstrap import BootstrapFactory
from pquantlib.termstructures.bootstrap_helper import BootstrapHelper
from pquantlib.termstructures.global_bootstrap import GlobalBootstrap
from pquantlib.termstructures.inflation.piecewise_inflation_curve import PiecewiseInflationCurve
from pquantlib.termstructures.inflation.seasonality import Seasonality
from pquantlib.termstructures.inflation.yoy_inflation_term_structure import YoYInflationTermStructure
from pquantlib.termstructures.inflation.yoy_inflation_traits import YoYInflationTraits
from pquantlib.time.date import Date
from pquantlib.time.frequency import Frequency


class PiecewiseYoYInflationCurve(PiecewiseInflationCurve[YoYInflationTermStructure], YoYInflationTermStructure):
    """Year-on-year inflation curve bootstrapped from a list of helpers.

    ``base_yoy_rate`` is the rate at ``base_date``; the bootstrap keeps it.
    """

    def __init__(
        self,
        reference_date: Date,
        base_date: Date,
        base_yoy_rate: float,
        frequency: Frequency,
        day_counter: DayCounter,
        instruments: Sequence[BootstrapHelper[YoYInflationTermStructure]],
        seasonality: Seasonality | None = None,
        accuracy: float = 1.0e-12,
        interpolator: Any = LinearInterpolation,
        *,
        bootstrap: GlobalBootstrap | BootstrapFactory | None = None,
    ) -> None:
        YoYInflationTermStructure.__init__(
            self,
            reference_date=reference_date,
            base_date=base_date,
            base_yoy_rate=base_yoy_rate,
            frequency=frequency,
            day_counter=day_counter,
            seasonality=seasonality,
        )
        self._set_up_bootstrap(YoYInflationTraits(), instruments, accuracy, interpolator, bootstrap)

    def rates(self) -> list[float]:
        return self.data()

    def _yoy_rate_impl(self, t: float) -> float:
        self.calculate()
        return self._interpolation(t, allow_extrapolation=True)


__all__ = ["PiecewiseYoYInflationCurve"]
