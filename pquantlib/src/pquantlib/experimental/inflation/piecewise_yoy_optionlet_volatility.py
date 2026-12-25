"""PiecewiseYoYOptionletVolatilityCurve — bootstrapped YoY vol curve.

# C++ parity: ql/experimental/inflation/piecewiseyoyoptionletvolatility.hpp
   (v1.43) — ``YoYInflationVolatilityTraits`` +
   ``PiecewiseYoYOptionletVolatilityCurve<Interpolator, Bootstrap, Traits>``.

A flat-smile YoY optionlet vol curve bootstrapped from
:class:`YoYOptionletHelper` instruments at a constant strike. Most of the
machinery is shared with :class:`InterpolatedYoYOptionletVolatilityCurve`;
this adds the bootstrap (the early pillars are usually pure assumption,
seeded by the base vol level).

The traits take the CURVE (``const C* c`` in C++) plus the trailing
``firstAliveHelper`` index, matching the protocol
:class:`~pquantlib.termstructures.bootstrap.iterative_bootstrap.IterativeBootstrap`
calls through.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.experimental.inflation.yoy_inflation_optionlet_volatility_structure2 import (
    InterpolatedYoYOptionletVolatilityCurve,
)
from pquantlib.experimental.inflation.yoy_optionlet_helpers import YoYOptionletHelper
from pquantlib.math.interpolations.linear import LinearInterpolation
from pquantlib.patterns.lazy_object import LazyObject
from pquantlib.termstructures.bootstrap.iterative_bootstrap import (
    BootstrapFactory,
    Bootstrapper,
    IterativeBootstrap,
    interpolate_nodes,
)
from pquantlib.termstructures.volatility.inflation.yoy_optionlet_volatility_surface import (
    YoYOptionletVolatilitySurface,
)
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendar import Calendar
from pquantlib.time.date import Date
from pquantlib.time.frequency import Frequency
from pquantlib.time.period import Period


class YoYInflationVolatilityTraits:
    """Traits for the YoY inflation-volatility bootstrap.

    # C++ parity: ``YoYInflationVolatilityTraits``
    # (piecewiseyoyoptionletvolatility.hpp:36-96).
    """

    def initial_date(self, curve: YoYOptionletVolatilitySurface) -> Date:
        return curve.base_date()

    def initial_value(self, curve: YoYOptionletVolatilitySurface) -> float:
        # REALLY important: the base vol embodies assumptions on the early
        # (unquoted) options.
        return curve.base_level()

    def guess(
        self, i: int, c: InterpolatedYoYOptionletVolatilityCurve, valid_data: bool,
        first_alive_helper: int,
    ) -> float:
        # # C++ parity: piecewiseyoyoptionletvolatility.hpp:54-69.
        del first_alive_helper
        if valid_data:
            return c.data()[i]
        if i == 1:
            return 0.005
        return 0.002

    def min_value_after(
        self, i: int, c: InterpolatedYoYOptionletVolatilityCurve, valid_data: bool,
        first_alive_helper: int,
    ) -> float:
        # # C++ parity: piecewiseyoyoptionletvolatility.hpp:71-79 — the
        # validData flag is unnamed in C++ too; the bound is unconditional.
        del valid_data, first_alive_helper
        return max(0.0, c.data()[i - 1] - 0.02)  # vol cannot be negative

    def max_value_after(
        self, i: int, c: InterpolatedYoYOptionletVolatilityCurve, valid_data: bool,
        first_alive_helper: int,
    ) -> float:
        # # C++ parity: piecewiseyoyoptionletvolatility.hpp:79-87.
        del valid_data, first_alive_helper
        return c.data()[i - 1] + 0.02

    def update_guess(self, data: list[float], level: float, i: int) -> None:
        data[i] = level

    def max_iterations(self) -> int:
        return 25


class PiecewiseYoYOptionletVolatilityCurve(InterpolatedYoYOptionletVolatilityCurve, LazyObject):
    """Piecewise (bootstrapped) flat-smile YoY optionlet vol curve.

    It is bootstrapped when it is needed, and again after a helper, its quote or the evaluation date has changed.
    ``bootstrap`` makes the bootstrapper, for example ``functools.partial(IterativeBootstrap, max_attempts=5)``.
    """

    def __init__(
        self,
        settlement_days: int,
        calendar: Calendar,
        bdc: BusinessDayConvention,
        day_counter: DayCounter,
        lag: Period,
        frequency: Frequency,
        index_is_interpolated: bool,
        min_strike: float,
        max_strike: float,
        base_yoy_volatility: float,
        instruments: Sequence[YoYOptionletHelper],
        accuracy: float = 1.0e-12,
        interpolator: Any = LinearInterpolation,
        *,
        bootstrap: BootstrapFactory | None = None,
    ) -> None:
        # Only the volatility at the base date is known so far, as with the
        # protected constructor of the base class in C++.
        YoYOptionletVolatilitySurface.__init__(
            self,
            settlement_days=settlement_days,
            calendar=calendar,
            business_day_convention=bdc,
            day_counter=day_counter,
            observation_lag=lag,
            frequency=frequency,
            index_is_interpolated=index_is_interpolated,
        )
        LazyObject.__init__(self)
        self._interpolator = getattr(interpolator, "interpolate", interpolator)
        self._dates = []
        self._min_strike = min_strike
        self._max_strike = max_strike
        self._times = []
        self._data = []
        self._set_base_level(base_yoy_volatility)

        self._instruments: list[YoYOptionletHelper] = list(instruments)
        self._accuracy: float = accuracy
        self._bootstrap: Bootstrapper = (bootstrap or IterativeBootstrap)(
            self, self._instruments, YoYInflationVolatilityTraits()
        )
        for helper in self._instruments:
            helper.register_with(self)

    # -- LazyObject and Observer --------------------------------------------

    def _perform_calculations(self) -> None:
        self._bootstrap.calculate()

    def update(self) -> None:
        YoYOptionletVolatilitySurface.update(self)
        LazyObject.update(self)

    # -- what the bootstrap finds -------------------------------------------

    def base_date(self) -> Date:
        self.calculate()
        return super().base_date()

    def max_date(self) -> Date:
        self.calculate()
        return super().max_date()

    def times(self) -> list[float]:
        self.calculate()
        return super().times()

    def dates(self) -> list[Date]:
        self.calculate()
        return super().dates()

    def data(self) -> list[float]:
        self.calculate()
        return super().data()

    def nodes(self) -> list[tuple[Date, float]]:
        self.calculate()
        return list(zip(self._dates, self._data, strict=True))

    # -- IterativeBootstrap curve protocol ---------------------------------

    def set_data_at(self, i: int, level: float) -> None:
        self._data[i] = level

    def data_live(self) -> list[float]:
        return self._data

    def refresh_interpolation_through(self, up_to: int) -> None:
        self._interpolation = interpolate_nodes(
            self._interpolator, self._times[: up_to + 1], self._data[: up_to + 1]
        )

    def set_max_date(self, d: Date) -> None:
        """No-op: C++'s YoY optionlet vol curve ignores ``maxDate_``.

        ``InterpolatedYoYOptionletVolatilityCurve::maxDate``
        (yoyinflationoptionletvolatilitystructure2.hpp:73-76) derives its answer
        from the interpolation's ``xMax``, never from ``maxDate_``.
        """
        del d

    def bootstrap_install_grid(
        self, dates: list[Date], times: list[float], data: list[float]
    ) -> None:
        self._dates = list(dates)
        self._times = list(times)
        self._data = list(data)

    def accuracy(self) -> float:
        """C++ ``accuracy_``."""
        return self._accuracy

    # -- inspectors --------------------------------------------------------

    def instruments(self) -> list[YoYOptionletHelper]:
        return list(self._instruments)
