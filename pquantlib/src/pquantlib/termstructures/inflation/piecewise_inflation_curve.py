"""What PiecewiseZeroInflationCurve and PiecewiseYoYInflationCurve have in common.

# C++ parity: ql/termstructures/inflation/piecewisezeroinflationcurve.hpp and
# piecewiseyoyinflationcurve.hpp (v1.43), two class templates that differ only
# in their base class, their traits and their constructors.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from pquantlib.math.interpolations.interpolation import Interpolation
from pquantlib.patterns.lazy_object import LazyObject
from pquantlib.termstructures.bootstrap.iterative_bootstrap import IterativeBootstrap
from pquantlib.termstructures.bootstrap_helper import BootstrapHelper
from pquantlib.termstructures.global_bootstrap import GlobalBootstrap
from pquantlib.termstructures.inflation.inflation_term_structure import InflationTermStructure
from pquantlib.termstructures.inflation.interpolated_zero_inflation_curve import InterpolationFactory
from pquantlib.time.date import Date


class PiecewiseInflationCurve[TS](InflationTermStructure, LazyObject):
    """An inflation curve that is bootstrapped when it is needed and again when its helpers change.

    ``bootstrap`` is the ``Bootstrap`` template argument of C++: a
    :class:`GlobalBootstrap`, or ``None`` for the iterative one.
    """

    def _set_up_bootstrap(
        self,
        traits: Any,
        instruments: Sequence[BootstrapHelper[TS]],
        accuracy: float,
        interpolator: InterpolationFactory,
        bootstrap: GlobalBootstrap | None,
    ) -> None:
        LazyObject.__init__(self)
        self._instruments: list[BootstrapHelper[TS]] = list(instruments)
        self._accuracy: float = accuracy
        self._interpolator: InterpolationFactory = interpolator
        # The nodes and the interpolation are filled in by the bootstrap.
        self._dates: list[Date] = []
        self._times: list[float] = []
        self._data: list[float] = []
        self._interpolation: Interpolation
        self._max_date: Date | None = None
        self._bootstrap: GlobalBootstrap | IterativeBootstrap[Any, Any]
        if bootstrap is not None:
            self._bootstrap = bootstrap
            bootstrap.setup(self)
        else:
            self._bootstrap = IterativeBootstrap(
                curve=self, instruments=self._instruments, traits=traits, accuracy=accuracy
            )
            for helper in self._instruments:
                helper.register_with(self)

    # ---- LazyObject and Observer -----------------------------------------

    def _perform_calculations(self) -> None:
        self._bootstrap.calculate()

    def update(self) -> None:
        # Unlike the yield and default curves, these always notify.
        InflationTermStructure.update(self)
        LazyObject.update(self)

    # ---- TermStructure ---------------------------------------------------

    def max_date(self) -> Date:
        """The last date the helpers need, which can be after the last node."""
        self.calculate()
        return self._max_date if self._max_date is not None else self._dates[-1]

    # ---- inspectors ------------------------------------------------------

    def dates(self) -> list[Date]:
        self.calculate()
        return list(self._dates)

    def times(self) -> list[float]:
        self.calculate()
        return list(self._times)

    def data(self) -> list[float]:
        self.calculate()
        return list(self._data)

    def nodes(self) -> list[tuple[Date, float]]:
        self.calculate()
        return list(zip(self._dates, self._data, strict=True))

    def instruments(self) -> list[BootstrapHelper[TS]]:
        return list(self._instruments)

    def accuracy(self) -> float:
        return self._accuracy

    # ---- what the bootstrap does to the curve ----------------------------

    def data_live(self) -> list[float]:
        """The values themselves, not a copy: the bootstrap writes into them."""
        return self._data

    def set_data_at(self, i: int, level: float) -> None:
        self._data[i] = level

    def set_max_date(self, d: Date) -> None:
        self._max_date = d

    def bootstrap_install_grid(self, dates: list[Date], times: list[float], data: list[float]) -> None:
        self._dates = list(dates)
        self._times = list(times)
        self._data = list(data)

    def refresh_interpolation_through(self, up_to: int) -> None:
        """Interpolate the first ``up_to + 1`` nodes, those that are solved so far."""
        self._interpolation = self._interpolator(
            np.asarray(self._times[: up_to + 1], dtype=np.float64),
            np.asarray(self._data[: up_to + 1], dtype=np.float64),
        )


__all__ = ["PiecewiseInflationCurve"]
