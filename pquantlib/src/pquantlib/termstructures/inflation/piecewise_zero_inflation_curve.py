"""PiecewiseZeroInflationCurve — zero-inflation curve bootstrapped from market quotes.

# C++ parity: ql/termstructures/inflation/piecewisezeroinflationcurve.hpp (v1.43).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.math.interpolations.linear import LinearInterpolation
from pquantlib.termstructures.bootstrap.iterative_bootstrap import BootstrapFactory
from pquantlib.termstructures.bootstrap_helper import BootstrapHelper
from pquantlib.termstructures.global_bootstrap import GlobalBootstrap
from pquantlib.termstructures.inflation.piecewise_inflation_curve import PiecewiseInflationCurve
from pquantlib.termstructures.inflation.seasonality import Seasonality
from pquantlib.termstructures.inflation.zero_inflation_term_structure import ZeroInflationTermStructure
from pquantlib.termstructures.inflation.zero_inflation_traits import ZeroInflationTraits
from pquantlib.time.date import Date
from pquantlib.time.frequency import Frequency


class PiecewiseZeroInflationCurve(PiecewiseInflationCurve[ZeroInflationTermStructure], ZeroInflationTermStructure):
    """Zero-inflation curve bootstrapped from a list of helpers.

    ``base_date`` is a date or a function that gives one. The function is
    called again before each bootstrap, so that the curve can start at the last
    fixing of its index::

        PiecewiseZeroInflationCurve(today, index.last_fixing_date, ...)
    """

    _base_date_func: Callable[[], Date] | None = None

    def __init__(
        self,
        reference_date: Date,
        base_date: Date | Callable[[], Date],
        frequency: Frequency,
        day_counter: DayCounter,
        instruments: Sequence[BootstrapHelper[ZeroInflationTermStructure]],
        seasonality: Seasonality | None = None,
        accuracy: float = 1.0e-14,
        interpolator: Any = LinearInterpolation,
        *,
        bootstrap: GlobalBootstrap | BootstrapFactory | None = None,
    ) -> None:
        ZeroInflationTermStructure.__init__(
            self,
            reference_date=reference_date,
            base_date=base_date if isinstance(base_date, Date) else Date(),
            frequency=frequency,
            day_counter=day_counter,
            seasonality=seasonality,
        )
        self._set_up_bootstrap(ZeroInflationTraits(), instruments, accuracy, interpolator, bootstrap)
        if not isinstance(base_date, Date):
            self._base_date_func = base_date

    def base_date(self) -> Date:
        if self._base_date_func is not None:
            self.calculate()
        return super().base_date()

    def rates(self) -> list[float]:
        return self.data()

    def _perform_calculations(self) -> None:
        if self._base_date_func is not None:
            self._base_date = self._base_date_func()
        super()._perform_calculations()

    def _zero_rate_impl(self, t: float) -> float:
        self.calculate()
        return self._interpolation(t, allow_extrapolation=True)


__all__ = ["PiecewiseZeroInflationCurve"]
