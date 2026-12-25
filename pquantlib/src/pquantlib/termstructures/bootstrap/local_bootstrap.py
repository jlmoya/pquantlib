"""LocalBootstrap — localised piecewise-term-structure bootstrapper.

# C++ parity: ql/termstructures/localbootstrap.hpp (v1.43).

An alternative to :class:`IterativeBootstrap` for a *global* interpolation such
as the convex-monotone spline. Instead of one node after the other it fits a
window of ``localisation`` nodes to as many helpers with the Levenberg-Marquardt
method, and moves the window from the first helper to the last. The nodes the
window has left behind keep their piece of the interpolation, so a change of a
quote only moves the curve around its own maturity.

The curve must have a ``localInterpolate`` interpolation. C++ has one,
:class:`~pquantlib.math.interpolations.convex_monotone_interpolation.ConvexMonotone`.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import pairwise
from typing import Any, Protocol

import numpy as np

from pquantlib import qassert
from pquantlib.math.array import Array
from pquantlib.math.interpolations.interpolation import Interpolation
from pquantlib.math.optimization.constraint import NoConstraint, PositiveConstraint
from pquantlib.math.optimization.cost_function import SimpleCostFunction
from pquantlib.math.optimization.end_criteria import EndCriteria
from pquantlib.math.optimization.levenberg_marquardt import LevenbergMarquardt
from pquantlib.math.optimization.problem import Problem
from pquantlib.termstructures.bootstrap.bootstrap_error import BootstrapError
from pquantlib.termstructures.bootstrap.iterative_bootstrap import (
    BootstrapCurveProtocol,
    BootstrapTraitsProtocol,
)
from pquantlib.termstructures.bootstrap_helper import BootstrapHelper
from pquantlib.time.date import Date
from pquantlib.utilities.data_formatters import long_date, ordinal

# C++ ``PiecewiseYieldCurve::accuracy_``, the accuracy of a bootstrap without its own.
_CURVE_ACCURACY: float = 1.0e-12


class LocalInterpolator(Protocol):
    """An interpolation that can grow by one node at a time."""

    @property
    def required_points(self) -> int: ...

    @property
    def data_size_adjustment(self) -> int:
        """How many of the first data the interpolation does not use."""
        ...

    def local_interpolate(
        self, x_seq: Array, y_seq: Array, localisation: int, prev_interpolation: Any, final_size: int
    ) -> Interpolation: ...


class LocalBootstrapCurveProtocol(BootstrapCurveProtocol, Protocol):
    """What a curve needs for :class:`LocalBootstrap`."""

    def interpolator(self) -> Any:
        """The :class:`LocalInterpolator` of the curve."""
        ...

    def install_interpolation(self, interpolation: Interpolation) -> None:
        """Let the curve read ``interpolation`` from now on."""
        ...


class LocalBootstrap[TS, Traits]:
    """Localised piecewise-term-structure bootstrapper.

    Args:
        curve: a term structure with the surface of :class:`LocalBootstrapCurveProtocol`.
        instruments: the helpers, one for each node after the first.
        traits: see :class:`BootstrapTraitsProtocol`.
        localisation: the number of helpers fitted together.
        force_positive: keep the values of the curve positive.
        accuracy: tolerance of the optimizer; 1e-12, as in ``PiecewiseYieldCurve``, if None.
    """

    def __init__(
        self,
        curve: TS,
        instruments: Sequence[BootstrapHelper[TS]],
        traits: Traits,
        *,
        localisation: int = 2,
        force_positive: bool = True,
        accuracy: float | None = None,
    ) -> None:
        # C++ parity: ``setup``, localbootstrap.hpp:112-131.
        qassert.require(localisation >= 1, f"localisation ({localisation}) must be positive")
        n = len(instruments)
        interpolator: LocalInterpolator = _any(curve).interpolator()
        qassert.require(
            hasattr(interpolator, "local_interpolate"),
            "LocalBootstrap needs an interpolation that can grow locally, such as ConvexMonotone",
        )
        required = interpolator.required_points
        qassert.require(n >= required, f"not enough instruments: {n} provided, {required} required")
        qassert.require(
            n > localisation, f"not enough instruments: {n} provided, {localisation} required."
        )
        self._curve: TS = curve
        self._interpolator: LocalInterpolator = interpolator
        self._instruments: list[BootstrapHelper[TS]] = list(instruments)
        self._traits: Traits = traits
        self._localisation: int = localisation
        self._force_positive: bool = force_positive
        self._accuracy: float = accuracy if accuracy is not None else _CURVE_ACCURACY

    def calculate(self) -> None:
        """Fit the curve.

        # C++ parity: ``calculate``, localbootstrap.hpp:133-258.
        """
        curve = _any(self._curve)
        traits = _any(self._traits)
        instruments = self._instruments
        n = len(instruments)
        self._check_instruments()
        for helper in instruments:
            helper.set_term_structure(self._curve)

        # C++ does not write ``maxDate_`` here: the curve ends at its last node,
        # even if a helper reads beyond it.
        dates: list[Date] = [traits.initial_date(curve), *(h.pillar_date() for h in instruments)]
        times = [curve.time_from_reference(d) for d in dates]
        curve.bootstrap_install_grid(dates, times, [traits.initial_value(curve)] * (n + 1))

        solver = LevenbergMarquardt(self._accuracy, self._accuracy, self._accuracy)
        end_criteria = EndCriteria(100, 10, 0.0, self._accuracy, 0.0)
        constraint = PositiveConstraint() if self._force_positive else NoConstraint()

        localisation = self._localisation
        adjustment = self._interpolator.data_size_adjustment
        xs = np.array(times, dtype=np.float64)
        ys = np.array(curve.data_live(), dtype=np.float64)
        interpolation: Interpolation | None = None
        for i in range(localisation - 1, n):
            first = i + 1 - localisation + adjustment
            data = curve.data_live()
            start = np.array(data[first : first + localisation + 1 - adjustment], dtype=np.float64)

            # The interpolation reads ``ys`` through the slice. Until the last
            # node is in, it is free to approximate the end of the curve.
            interpolation = self._interpolator.local_interpolate(
                xs[: i + 2], ys[: i + 2], localisation, interpolation, n + 1
            )
            curve.install_interpolation(interpolation)
            start[-1] = traits.guess(i, curve, False, 0) if i >= localisation else data[0]

            errors = self._errors_of_window(i, first, ys, interpolation)
            problem = Problem(SimpleCostFunction(errors), constraint, start)
            end_type = solver.minimize(problem, end_criteria)
            if not EndCriteria.succeeded(end_type):
                raise BootstrapError(
                    f"Unable to strip yieldcurve to required accuracy: {end_type.name}",
                    helper_index=i,
                    helper=instruments[i],
                    last_residual=float(np.max(np.abs(errors(problem.current_value)))),
                    curve=self._curve,
                    accuracy=self._accuracy,
                )

    def _check_instruments(self) -> None:
        """Sort the helpers and look for two with one pillar and for missing quotes."""
        instruments = self._instruments
        instruments.sort(key=lambda h: h.pillar_date())
        for previous, helper in pairwise(instruments):
            pillar = previous.pillar_date()
            qassert.require(
                pillar != helper.pillar_date(),
                f"two instruments have the same pillar date ({long_date(pillar)})",
            )
        for i, helper in enumerate(instruments):
            qassert.require(
                helper.quote().is_valid(),
                f"{ordinal(i + 1)} instrument (maturity: {long_date(helper.maturity_date())}, "
                f"pillar: {long_date(helper.pillar_date())}) has an invalid quote",
            )

    def _errors_of_window(self, i: int, first: int, ys: Array, interpolation: Interpolation) -> Any:
        """The quote errors of the helpers up to ``i`` for given data from ``first`` on."""
        curve = _any(self._curve)
        traits = _any(self._traits)
        helpers = self._instruments[i + 1 - self._localisation : i + 1]

        def errors(x: Array) -> Array:
            data = curve.data_live()
            for k, value in enumerate(x):
                traits.update_guess(data, float(value), first + k)
            ys[:] = data
            interpolation.update()
            return np.array([h.quote_error() for h in helpers], dtype=np.float64)

        return errors


def _any(x: object) -> Any:
    """The type parameters of :class:`LocalBootstrap` have no bound to check against."""
    return x


__all__ = [
    "BootstrapCurveProtocol",
    "BootstrapTraitsProtocol",
    "LocalBootstrap",
    "LocalBootstrapCurveProtocol",
    "LocalInterpolator",
]
