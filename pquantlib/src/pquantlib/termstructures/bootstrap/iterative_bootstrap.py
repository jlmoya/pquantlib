"""IterativeBootstrap — generic piecewise-term-structure bootstrapper.

# C++ parity: ql/termstructures/iterativebootstrap.hpp (v1.43) — the
   ``IterativeBootstrap<Curve>`` template that drives the per-pillar
   Brent root-find used by ``PiecewiseYieldCurve`` /
   ``PiecewiseDefaultCurve`` / ``PiecewiseZeroInflationCurve`` /
   ``PiecewiseYoYInflationCurve``.

Design notes (Python-specific):

- C++ uses ``template <class Curve>`` to template the bootstrapper on the
  concrete curve type. PEP 695 generics give the same type-level
  discipline: ``class IterativeBootstrap[TS, Traits]``.
- The C++ template knows about ``Curve::Traits`` because the template
  parameter is the curve type. In Python, we make ``Traits`` a separate
  type parameter so the trait class can be plugged in at call site
  (Zero / YoY / Survival / Hazard / Discount / ...).
- The curve must satisfy ``BootstrapCurveProtocol``. The protocol is
  structural so any Piecewise curve subclass that exposes the right
  methods will work without an explicit ``isinstance`` check.

The algorithm (mirroring C++ ``IterativeBootstrap::initialize`` +
``::calculate``):

1. Sort instruments by pillar date and skip the expired ones — the first
   surviving index is ``firstAliveHelper`` (iterativebootstrap.hpp:164-167).
2. Build the (alive+1) dates/times/data grid: pillar 0 is the curve base
   date, and EVERY data slot is seeded with ``traits.initial_value(curve)``
   (iterativebootstrap.hpp:213-217 — the seed is not a ``guess`` call).
3. Check the quote of each helper and wire the helper to the curve.
4. For each pillar i, take the bracket from ``traits.min_value_after`` /
   ``max_value_after`` and the start point from ``traits.guess``, and solve
   ``helper.quote_error() == 0``: with Brent the first time, with
   ``FiniteDifferenceNewtonSafe`` when there is a solution to improve on.
   ``traits.update_guess(data, level, i)`` installs each trial value.
5. Repeat until the values change by no more than ``accuracy``. One pass is
   enough for a local interpolation whose helpers need no date after their
   own pillar.

A curve that keeps its bootstrapper starts the next calculation from the
solution it has, and from scratch should that fail.

A pillar that cannot be found is tried again with wider bounds if there may be
more than one attempt, and gets the value with the smallest error with
``dont_throw``.

The interpolation is extended ONE NODE AT A TIME on the first pass
(iterativebootstrap.hpp:296-311) and stays scoped to nodes ``0..i`` for
the whole of pillar ``i``'s root-find, because ``error()`` only calls
``interpolation_.update()`` (iterativebootstrap.hpp:313-317). That scoping is
observable: the trait ``guess`` for pillar ``i`` reads the curve at
``t_i``, which is an extrapolation off nodes ``0..i-1``, not a lookup of
the not-yet-solved node ``i``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, Protocol, runtime_checkable

import numpy as np

from pquantlib import qassert
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.exceptions import LibraryException
from pquantlib.math.array import Array
from pquantlib.math.interpolations.interpolation import Interpolation
from pquantlib.math.interpolations.linear import LinearInterpolation
from pquantlib.math.solvers1d.brent import Brent
from pquantlib.math.solvers1d.finite_difference_newton_safe import FiniteDifferenceNewtonSafe
from pquantlib.termstructures.bootstrap_helper import BootstrapHelper
from pquantlib.time.date import Date
from pquantlib.utilities.data_formatters import ordinal


class Bootstrapper(Protocol):
    """What makes the nodes of a curve, e.g. an :class:`IterativeBootstrap`."""

    def calculate(self) -> None: ...


type BootstrapFactory = Callable[[Any, Sequence[BootstrapHelper[Any]], Any], Bootstrapper]
"""Makes the bootstrapper of a curve from the curve, its helpers and its traits.

The ``Bootstrap`` object that C++ passes to the constructor of a curve. For the defaults it is the class of the
bootstrapper itself, otherwise for example ``functools.partial(IterativeBootstrap, max_attempts=5)``.
"""


def _of_interpolator(interpolator: Any, name: str, default: Any) -> Any:
    """An attribute of an interpolator, which can be a class, a factory or the ``interpolate`` of a factory."""
    return getattr(getattr(interpolator, "__self__", interpolator), name, default)


def interpolate_nodes(
    interpolator: Callable[[Array, Array], Interpolation], times: Sequence[float], data: Sequence[float]
) -> Interpolation:
    """Interpolate the nodes found so far: linearly while a global interpolation cannot work on so few.

    # C++ parity: iterativebootstrap.hpp:296-311.
    """
    x, y = np.asarray(times, dtype=np.float64), np.asarray(data, dtype=np.float64)
    try:
        return interpolator(x, y)
    except LibraryException:
        if not _of_interpolator(interpolator, "global_", True):
            raise
        try:
            interpolator(x, np.ones_like(y))
        except LibraryException:
            return LinearInterpolation(x, y)  # it is not the data that it refuses
        raise


@runtime_checkable
class BootstrapCurveProtocol(Protocol):
    """Structural surface a curve must expose for ``IterativeBootstrap``.

    The curve is mutated in place during the bootstrap: ``data_live()``
    returns the live ``_data`` array (NOT a defensive copy — must alias
    the curve's internal storage), ``set_data_at(i, level)`` updates
    a single pillar, and ``refresh_interpolation_through(i)`` rebuilds
    the underlying interpolation over the first ``i + 1`` nodes.

    Note: ``data_live`` is distinct from the public ``data()`` accessor
    (which returns a defensive copy per the interpolated-curve API).
    The bootstrap *must* see the live array so trait ``update_guess``
    writes through to curve state; the traits, mirroring C++'s
    ``c->data()``, read the public accessor.
    """

    def reference_date(self) -> Date: ...
    def base_date(self) -> Date: ...
    def accuracy(self) -> float: ...
    def day_counter(self) -> DayCounter: ...
    def times(self) -> list[float]: ...
    def dates(self) -> list[Date]: ...
    def data(self) -> list[float]: ...
    def data_live(self) -> list[float]: ...
    def set_data_at(self, i: int, level: float) -> None: ...
    def refresh_interpolation_through(self, up_to: int) -> None: ...

    def bootstrap_install_grid(
        self, dates: list[Date], times: list[float], data: list[float]
    ) -> None: ...

    def set_max_date(self, d: Date) -> None:
        """Extend the curve's valid range out to ``d``.

        # C++ parity: ``ts_->maxDate_ = maxDate`` in
        # ``IterativeBootstrap::initialize`` (iterativebootstrap.hpp:209).
        # The curve reaches as far as the furthest date any helper actually
        # needs, which is *not* the same as its last pillar — a helper whose
        # pillar sits at its maturity date can still read the curve at a
        # payment date days later.
        """
        ...

    def time_from_reference(self, d: Date) -> float: ...


@runtime_checkable
class BootstrapTraitsProtocol[TS](Protocol):
    """Structural surface a traits class must expose.

    Mirrors the C++ ``Traits`` template parameter (e.g.
    ``ZeroInflationTraits`` / ``YoYInflationTraits`` / ``Discount`` /
    ``ZeroYield`` / ``ForwardRate`` / ``SimpleZeroYield`` /
    ``SurvivalProbability``).

    ``guess`` / ``min_value_after`` / ``max_value_after`` take the CURVE,
    not a bare data list — C++ passes ``const C* c`` so the trait can read
    ``c->times()``, ``c->data()``, ``c->dates()`` and call back into the
    curve's rate accessors (bootstraptraits.hpp:62-102 and friends).
    ``first_alive_helper`` is the index of the first non-expired helper;
    the standard traits ignore it, but it is part of the signature.
    """

    def initial_date(self, ts: TS) -> Date: ...
    def initial_value(self, ts: TS) -> float: ...
    def guess(
        self, i: int, c: TS, valid_data: bool, first_alive_helper: int
    ) -> float: ...
    def min_value_after(
        self, i: int, c: TS, valid_data: bool, first_alive_helper: int
    ) -> float: ...
    def max_value_after(
        self, i: int, c: TS, valid_data: bool, first_alive_helper: int
    ) -> float: ...
    def update_guess(self, data: list[float], level: float, i: int) -> None: ...
    def max_iterations(self) -> int: ...


@runtime_checkable
class TransformingBootstrapTraitsProtocol[TS](BootstrapTraitsProtocol[TS], Protocol):
    """Traits that additionally map to/from an unconstrained variable.

    # C++ parity: ``Traits::transformDirect`` / ``transformInverse``.
    # Required by ``GlobalBootstrap`` (globalbootstrap.hpp:101-103, 371,
    # 383), which optimises over the unconstrained image of the curve
    # values. The yield traits (bootstraptraits.hpp) and the inflation
    # traits (inflationtraits.hpp:105-112) define them; the credit
    # probability traits (probabilitytraits.hpp) deliberately do not, so
    # they are split out of the base protocol rather than forced onto it.
    """

    def transform_direct(self, x: float, i: int, c: TS) -> float: ...
    def transform_inverse(self, x: float, i: int, c: TS) -> float: ...


class IterativeBootstrap[TS, Traits]:
    """Generic piecewise-term-structure bootstrapper.

    Construct with the curve, the bootstrap helpers, and the traits
    instance; call :meth:`calculate` to run the iterative Brent loop.

    The curve is mutated in place — at the end ``curve.data()[i]`` holds
    the bootstrapped value for pillar ``i``.

    The class is type-parameterised purely for documentation. The actual
    structural contract is enforced at runtime via duck-typed method
    lookups; the parameters ``TS`` and ``Traits`` carry the binding type
    for the caller's convenience.

    Args:
        curve: see :class:`BootstrapCurveProtocol`.
        instruments: the helpers, one for each node after the first.
        traits: see :class:`BootstrapTraitsProtocol`.
        accuracy: of the search and of the convergence loop; ``None`` for that of the curve.
        min_value: lower bound of every node; ``None`` for that of the traits.
        max_value: upper bound of every node; ``None`` for that of the traits.
        max_attempts: attempts for each node in each iteration; more than one means retries with wider bounds.
        max_factor: how much a retry moves the upper bound.
        min_factor: how much a retry moves the lower bound.
        dont_throw: whether a node that cannot be found gets the value with the smallest error.
        dont_throw_steps: the number of steps between the bounds in the search for that value.
        max_evaluations: the most evaluations in one search.
    """

    def __init__(
        self,
        curve: TS,
        instruments: Sequence[BootstrapHelper[TS]],
        traits: Traits,
        accuracy: float | None = None,
        min_value: float | None = None,
        max_value: float | None = None,
        max_attempts: int = 1,
        max_factor: float = 2.0,
        min_factor: float = 2.0,
        dont_throw: bool = False,
        dont_throw_steps: int = 10,
        max_evaluations: int = 100,
    ) -> None:
        qassert.require(
            max_factor >= 1.0, f"Expected that maxFactor would be at least 1.0 but got {max_factor:g}"
        )
        qassert.require(
            min_factor >= 1.0, f"Expected that minFactor would be at least 1.0 but got {min_factor:g}"
        )
        qassert.require(
            len(instruments) > 0,
            "no bootstrap helpers given",
        )
        self._curve: TS = curve
        # Defensive copy — caller may pass a sequence that mutates.
        self._instruments: list[BootstrapHelper[TS]] = list(instruments)
        self._traits: Traits = traits
        self._accuracy: float | None = accuracy
        self._min_value: float | None = min_value
        self._max_value: float | None = max_value
        self._max_attempts: int = max_attempts
        self._max_factor: float = max_factor
        self._min_factor: float = min_factor
        self._dont_throw: bool = dont_throw
        self._dont_throw_steps: int = dont_throw_steps
        self._first_solver: Brent = Brent()
        self._first_solver.set_max_evaluations(max_evaluations)
        self._solver: FiniteDifferenceNewtonSafe = FiniteDifferenceNewtonSafe()
        self._solver.set_max_evaluations(max_evaluations)
        self._initialized: bool = False
        self._valid_curve: bool = False
        # C++ parity: ``loopRequired_(Interpolator::global)``. An interpolator
        # that does not say whether it is global counts as such.
        self._loop_required: bool = _of_interpolator(getattr(curve, "_interpolator", None), "global_", True)
        # C++ parity: ``firstAliveHelper_`` / ``alive_``
        # (iterativebootstrap.hpp:118). Filled in by ``_initialize``.
        self._first_alive_helper: int = 0
        self._alive: int = len(instruments)

    # -- setup ------------------------------------------------------------

    def _initialize(self, curve: Any, traits: Any) -> None:
        """Sort the helpers, skip expired ones, build the grid, size the curve.

        # C++ parity: ``IterativeBootstrap::initialize`` at
        # iterativebootstrap.hpp:155-220.
        """
        n = len(self._instruments)
        self._instruments.sort(key=lambda h: h.pillar_date())

        first_date: Date = traits.initial_date(curve)
        # C++ parity: iterativebootstrap.hpp:161-163.
        qassert.require(
            self._instruments[n - 1].pillar_date() > first_date,
            "all instruments expired",
        )
        # C++ parity: iterativebootstrap.hpp:164-167 — skip expired helpers.
        first_alive = 0
        while self._instruments[first_alive].pillar_date() <= first_date:
            first_alive += 1
        self._first_alive_helper = first_alive
        self._alive = n - first_alive
        required: int = _of_interpolator(getattr(curve, "_interpolator", None), "required_points", 2)
        qassert.require(
            self._alive >= required - 1,
            f"not enough alive instruments: {self._alive} provided, {required - 1} required",
        )

        dates: list[Date] = [first_date]
        times: list[float] = [curve.time_from_reference(first_date)]

        # C++ seeds ``maxDate`` with the first grid date and grows it to the
        # furthest date any helper actually needs, then writes it onto the
        # curve. The curve therefore extends past its last pillar whenever a
        # helper's latest relevant date does — an OIS helper with a payment
        # lag pillars at its accrual end but still reads the curve at the
        # payment date.
        max_date: Date = first_date

        for j in range(first_alive, n):
            helper = self._instruments[j]
            pillar = helper.pillar_date()
            dates.append(pillar)
            times.append(curve.time_from_reference(pillar))

            # Pillar uniqueness — C++ parity iterativebootstrap.hpp:189-191.
            # Compared against the previous *grid* entry, so a helper whose
            # pillar lands on the curve's own base date is caught too.
            qassert.require(
                dates[-2] != dates[-1],
                f"more than one instrument with pillar {pillar}",
            )

            # Helpers sorted by pillar must also be sorted by latest relevant
            # date — otherwise a helper does not extend the curve at all.
            # C++ parity: iterativebootstrap.hpp:193-201.
            latest_relevant_date = helper.latest_relevant_date()
            qassert.require(
                latest_relevant_date > max_date,
                f"{ordinal(j + 1)} instrument (pillar: {pillar}) has "
                f"latestRelevantDate ({latest_relevant_date}) before or equal "
                f"to previous instrument's latestRelevantDate ({max_date})",
            )
            max_date = max(pillar, latest_relevant_date)

            # The helper then depends on the next pillar as well.
            if pillar < latest_relevant_date:
                self._loop_required = True

        # C++ parity: iterativebootstrap.hpp:213-217 — unless the previous
        # solution can serve as guess, every data slot is seeded with
        # ``Traits::initialValue(ts_)``, NOT with ``guess``. Only ``data[0]``
        # is meaningful; the rest just have to be numbers the interpolator's
        # early checks will accept.
        data: list[float] = list(curve.data_live()) if self._valid_curve else []
        if len(data) != len(dates):
            data = [traits.initial_value(curve)] * len(dates)
            self._valid_curve = False

        curve.bootstrap_install_grid(dates, times, data)
        # C++ parity: iterativebootstrap.hpp:209 — ``ts_->maxDate_ = maxDate``.
        curve.set_max_date(max_date)

        self._initialized = True

    # -- main entry -------------------------------------------------------

    def calculate(self) -> None:
        """Solve pillar by pillar, again until convergence if one pass is not enough.

        # C++ parity: ``IterativeBootstrap::calculate`` at
        # iterativebootstrap.hpp:222-389.
        """
        # Duck-typed curve view — see class docstring on TS being purely
        # for caller-side typing; we treat the curve as an Any internally
        # because pyright cannot prove a TypeVar bound at construction time.
        curve: Any = self._curve
        traits: Any = self._traits

        if not self._initialized or getattr(curve, "_moving", False):
            self._initialize(curve, traits)
        alive = self._alive
        first_alive = self._first_alive_helper
        accuracy: float = curve.accuracy() if self._accuracy is None else self._accuracy

        # C++ parity: iterativebootstrap.hpp:234-245.
        for j in range(first_alive, len(self._instruments)):
            helper = self._instruments[j]
            qassert.require(
                helper.quote().is_valid(),
                f"{ordinal(j + 1)} instrument (maturity: {helper.maturity_date()}, "
                f"pillar: {helper.pillar_date()}) has an invalid quote",
            )
            helper.set_term_structure(curve)

        # C++ parity: iterativebootstrap.hpp:257-387.
        max_iterations = traits.max_iterations() - 1
        # There might be a valid curve state to use as guess.
        valid_data = self._valid_curve
        iteration = 0

        while True:
            previous_data = list(curve.data_live()) if self._loop_required and valid_data else []

            for i in range(1, alive + 1):
                if not self._solve(curve, traits, iteration, i, accuracy, valid_data):
                    # The previous solution might have been a bad guess.
                    self._valid_curve = self._initialized = False
                    self.calculate()
                    return

            if not self._loop_required:
                break
            change = 0.0
            if valid_data:
                data = curve.data_live()
                change = max(abs(data[i] - previous_data[i]) for i in range(1, alive + 1))
                if change <= accuracy:
                    break
            if iteration == max_iterations:
                if self._dont_throw:
                    break
                qassert.fail(
                    f"convergence not reached after {iteration} iterations; last improvement "
                    f"{change:g}, required accuracy {accuracy:g}"
                )
            valid_data = True
            iteration += 1

        self._valid_curve = True

    def _solve(
        self, curve: Any, traits: Any, iteration: int, i: int, accuracy: float, valid_data: bool
    ) -> bool:
        """Find the value of node ``i``; False if that failed with the last solution as a guess.

        The data keep the last value tried, which is not always the one the solver returns.

        # C++ parity: iterativebootstrap.hpp:262-363.
        """
        first_alive = self._first_alive_helper
        helper = self._instruments[first_alive + i - 1]
        # First pass: extend the interpolation one node at a time so that
        # extrapolation never reaches an unsolved pillar.
        extent = self._alive if valid_data else i

        def error(x: float) -> float:
            # ``data_live`` is the list of the curve itself, not a copy.
            traits.update_guess(curve.data_live(), x, i)
            curve.refresh_interpolation_through(extent)
            return helper.quote_error()

        low, high = self._min_value, self._max_value
        if low is None:
            low = traits.min_value_after(i, curve, valid_data, first_alive)
        if high is None:
            high = traits.max_value_after(i, curve, valid_data, first_alive)
        attempt = 1
        while True:
            guess = traits.guess(i, curve, valid_data, first_alive)
            # A guess outside of the bounds is pulled in by a FIFTH of their distance, not recentred.
            if guess >= high:
                guess = high - (high - low) / 5.0
            elif guess <= low:
                guess = low + (high - low) / 5.0
            try:
                (self._solver if valid_data else self._first_solver).solve(error, accuracy, guess, low, high)
                return True
            except (LibraryException, ArithmeticError, ValueError) as e:
                if self._valid_curve:
                    return False
                if attempt < self._max_attempts:
                    # A negative minimum grows, a positive one shrinks towards 0; the maximum does the opposite.
                    low = low * self._min_factor if low < 0.0 else low / self._min_factor
                    high = high * self._max_factor if high > 0.0 else high / self._max_factor
                    attempt += 1
                    continue
                if not self._dont_throw:
                    raise LibraryException(
                        f"{ordinal(iteration + 1)} iteration: failed at {ordinal(i)} alive "
                        f"instrument, pillar {helper.pillar_date()}, maturity {helper.maturity_date()}, "
                        f"reference date {traits.initial_date(curve)}: {e}"
                    ) from e
            curve.data_live()[i] = self._smallest_error(error, low, high)
            curve.refresh_interpolation_through(extent)
            return True

    def _smallest_error(self, error: Callable[[float], float], low: float, high: float) -> float:
        """# C++ parity: ``detail::dontThrowFallback`` (iterativebootstrap.hpp:40-75)."""
        qassert.require(low < high, "Expected xMin to be less than xMax")
        step = (high - low) / self._dont_throw_steps
        x = result = low
        smallest = abs(error(x))
        for _ in range(self._dont_throw_steps):
            x += step
            size = abs(error(x))
            if size < smallest:
                result, smallest = x, size
        return result


__all__ = [
    "BootstrapCurveProtocol",
    "BootstrapFactory",
    "BootstrapTraitsProtocol",
    "Bootstrapper",
    "IterativeBootstrap",
    "TransformingBootstrapTraitsProtocol",
    "interpolate_nodes",
]
