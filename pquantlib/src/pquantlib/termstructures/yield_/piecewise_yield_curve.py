"""PiecewiseYieldCurve — bootstrap-from-helpers yield curve.

# C++ parity: ql/termstructures/yield/piecewiseyieldcurve.hpp (v1.43)

C++ ``PiecewiseYieldCurve<Traits, Interpolator, Bootstrap>`` is the
production-grade piecewise-bootstrap yield curve. It chains
``Traits::curve<Interpolator>::type`` with ``IterativeBootstrap<Curve>``.
The traits class (``Discount`` / ``ZeroYield`` / ``ForwardRate`` /
``SimpleZeroYield``) selects which curve quantity is the bootstrap state —
and therefore which ``InterpolatedXxxCurve`` is the underlying
interpolation engine.

In Python we take ``traits`` as either a class (auto-instantiated) or
an instance, and pick the matching ``InterpolatedXxxCurve``. C++ derives
from that class; here the curve holds one, which the bootstrap fills in.

As in C++ the curve is a ``LazyObject``: it is bootstrapped when it is
asked for a value, and again when a quote, a jump or, for a curve with
``settlement_days``, the evaluation date has changed.

The C++ ``Bootstrap`` template parameter is the ``bootstrap`` argument: nothing for
``IterativeBootstrap``, a :class:`~pquantlib.termstructures.global_bootstrap.GlobalBootstrap`,
or a callable that makes the bootstrapper from the curve, its helpers and its traits.
Such a callable is :class:`LocalBootstrap` itself for its defaults, or for example
``functools.partial(LocalBootstrap, localisation=3)``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, Protocol

import numpy as np

from pquantlib import qassert
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.math.array import Array
from pquantlib.math.interpolations.interpolation import Interpolation
from pquantlib.math.interpolations.linear import LinearInterpolation
from pquantlib.math.interpolations.log_linear import LogLinearInterpolation
from pquantlib.patterns.lazy_object import LazyObject
from pquantlib.quotes.quote import Quote
from pquantlib.termstructures.bootstrap.iterative_bootstrap import IterativeBootstrap
from pquantlib.termstructures.bootstrap_helper import BootstrapHelper
from pquantlib.termstructures.global_bootstrap import GlobalBootstrap, MultiCurveBootstrapContributor
from pquantlib.termstructures.multi_curve import MultiCurveBootstrapProvider
from pquantlib.termstructures.yield_.interpolated_discount_curve import (
    InterpolatedDiscountCurve,
)
from pquantlib.termstructures.yield_.interpolated_forward_curve import (
    InterpolatedForwardCurve,
)
from pquantlib.termstructures.yield_.interpolated_simple_zero_curve import (
    InterpolatedSimpleZeroCurve,
)
from pquantlib.termstructures.yield_.interpolated_zero_curve import (
    InterpolatedZeroCurve,
)
from pquantlib.termstructures.yield_.yield_traits import (
    Discount,
    ForwardRate,
    SimpleZeroYield,
    ZeroYield,
)
from pquantlib.termstructures.yield_term_structure import YieldTermStructure
from pquantlib.time.calendar import Calendar
from pquantlib.time.date import Date

InterpolationFactory = Callable[[Array, Array], Interpolation]


class Bootstrapper(Protocol):
    """What makes the nodes of the curve, e.g. an :class:`IterativeBootstrap`."""

    def calculate(self) -> None: ...


BootstrapFactory = Callable[["PiecewiseYieldCurve", Sequence[BootstrapHelper[Any]], Any], Bootstrapper]


def _instantiate_traits(traits: Any) -> Any:
    """Accept either a class or an instance for ``traits=``.

    Mirrors how C++ template parameters are passed as *types*; the
    Python port accepts either ``Discount`` (class) or ``Discount()``
    (instance).
    """
    if isinstance(traits, type):
        return traits()
    return traits


class PiecewiseYieldCurve(YieldTermStructure, LazyObject, MultiCurveBootstrapProvider):
    """Piecewise-bootstrapped yield term structure.

    Inputs:
    - ``traits``: ``Discount`` / ``ZeroYield`` / ``ForwardRate``
      (class or instance) — picks the underlying interpolated curve
      type and the bootstrap state variable.
    - ``reference_date``: curve reference date (pillar 0); ``None`` for a
      curve that starts ``settlement_days`` after the evaluation date.
    - ``instruments``: list of ``BootstrapHelper[YieldTermStructure]``.
    - ``day_counter``: day counter for date → time conversion.
    - ``interpolator``: factory ``(xs, ys) → Interpolation``, or an object
      with such a method ``interpolate`` like :class:`ConvexMonotone`. Default
      :class:`LinearInterpolation` for ``ZeroYield`` / ``ForwardRate``
      and :class:`LogLinearInterpolation` for ``Discount``. Pass an
      explicit factory to override (e.g. a CubicNaturalSpline from
      L9-A).
    - ``accuracy``: Brent inner tolerance of the iterative bootstrap.
      Default ``1e-12``.
    - ``jumps`` / ``jump_dates``: factors on the discount factors after
      these dates.
    - ``settlement_days``: with ``calendar``, instead of ``reference_date``.
    - ``bootstrap``: see the module; ``None`` means the iterative one.
    """

    def __init__(
        self,
        traits: Any,
        reference_date: Date | None,
        instruments: Sequence[BootstrapHelper[Any]],
        day_counter: DayCounter,
        calendar: Calendar | None = None,
        interpolator: Any = None,
        accuracy: float = 1.0e-12,
        jumps: list[Quote] | None = None,
        jump_dates: list[Date] | None = None,
        *,
        settlement_days: int | None = None,
        bootstrap: GlobalBootstrap | BootstrapFactory | None = None,
    ) -> None:
        qassert.require(
            (reference_date is None) != (settlement_days is None),
            "give exactly one of reference_date or settlement_days",
        )
        YieldTermStructure.__init__(
            self,
            reference_date=reference_date,
            calendar=calendar,
            day_counter=day_counter,
            jumps=jumps,
            jump_dates=jump_dates,
            settlement_days=settlement_days,
        )
        LazyObject.__init__(self)
        self._traits: Any = _instantiate_traits(traits)
        self._traits_class: type = traits if isinstance(traits, type) else type(traits)
        self._instruments: list[BootstrapHelper[Any]] = list(instruments)
        # TermStructure already stores day_counter; keep a typed copy
        # here for direct access during ``bootstrap_install_grid``.
        self._dc_stored: DayCounter = day_counter
        self._accuracy: float = accuracy
        self._calendar_in: Calendar | None = calendar
        # Default interpolator depends on the traits.
        if interpolator is None:
            interpolator = (
                LogLinearInterpolation
                if self._traits_class is Discount
                else LinearInterpolation
            )
        self._interpolator_in: Any = interpolator
        self._interpolator: InterpolationFactory = getattr(interpolator, "interpolate", interpolator)
        # Populated on first ``calculate``.
        self._underlying: (
            InterpolatedDiscountCurve
            | InterpolatedZeroCurve
            | InterpolatedForwardCurve
            | None
        ) = None
        # C++ parity: ``InterpolatedCurve::maxDate_`` (interpolatedcurve.hpp:137)
        # — null until the bootstrap fills it in.
        self._max_date: Date | None = None
        self._bootstrap: Bootstrapper
        if isinstance(bootstrap, GlobalBootstrap):
            self._bootstrap = bootstrap
            bootstrap.setup(self)
        else:
            self._bootstrap = (
                IterativeBootstrap(self, self._instruments, self._traits, accuracy)
                if bootstrap is None
                else bootstrap(self, self._instruments, self._traits)
            )
            for helper in self._instruments:
                helper.register_with(self)

    # ---- BootstrapCurveProtocol ------------------------------------------

    def set_max_date(self, d: Date) -> None:
        """C++ parity: ``ts_->maxDate_ = maxDate`` (iterativebootstrap.hpp:209)."""
        self._max_date = d

    def base_date(self) -> Date:
        # The earliest date on the bootstrap grid is the reference date.
        return self.reference_date()

    def times(self) -> list[float]:
        self.calculate()
        assert self._underlying is not None
        return list(self._underlying.times())

    def data_live(self) -> list[float]:
        """Live (non-defensive) reference to the underlying _data array.

        Required by IterativeBootstrap so trait ``update_guess`` writes
        through to the curve. # C++ parity:
        ``InterpolatedCurve::data_``.
        """
        u: Any = self._underlying
        assert u is not None
        return u._data

    def set_data_at(self, i: int, level: float) -> None:
        u: Any = self._underlying
        assert u is not None
        u._data[i] = level

    def interpolator(self) -> Any:
        """The interpolator given to the constructor, or the default one."""
        return self._interpolator_in

    def install_interpolation(self, interpolation: Interpolation) -> None:
        """Read the curve off ``interpolation`` from now on.

        # C++ parity: the assignment to ``ts_->interpolation_`` in
        # ``LocalBootstrap::calculate`` (localbootstrap.hpp:218).
        """
        u: Any = self._underlying
        assert u is not None
        u._interpolation = interpolation

    def refresh_interpolation_through(self, up_to: int) -> None:
        """Rebuild the interpolation over the first ``up_to + 1`` nodes.

        # C++ parity: ``InterpolatedCurve::setupInterpolation``.
        """
        u: Any = self._underlying
        assert u is not None
        partial_t = u._times[: up_to + 1]
        partial_d = u._data[: up_to + 1]
        u._interpolation = self._interpolator(
            np.asarray(partial_t, dtype=np.float64),
            np.asarray(partial_d, dtype=np.float64),
        )

    def bootstrap_install_grid(
        self, dates: list[Date], times: list[float], data: list[float],
    ) -> None:
        """Allocate the underlying interpolated curve from a grid.

        Called by the bootstrap after sorting the helpers.
        """
        # Construct the underlying with dummy positive entries we'll then
        # overwrite — the InterpolatedXxx constructors do their own
        # range checks (e.g. discounts must be > 0; survival probs must
        # be monotonic), so we bypass them by instantiating then
        # re-installing the arrays.
        underlying_cls = self._underlying_class()
        seed_data = self._seed_data(len(dates))
        self._underlying = underlying_cls(
            dates=list(dates), **{self._underlying_data_kwarg(): seed_data},
            day_counter=self._dc_stored,
            calendar=self._calendar_in,
            interpolator=self._interpolator,
        )
        # Overwrite arrays in place via the same Any cast used by the
        # other protocol shims (bootstrap-internal mutation of curve
        # state — pyright reports `reportPrivateUsage`).
        u: Any = self._underlying
        u._dates = list(dates)
        u._times = list(times)
        u._data = list(data)
        u._interpolation = self._interpolator(
            np.asarray(times, dtype=np.float64),
            np.asarray(data, dtype=np.float64),
        )

    # ---- traits → underlying class plumbing -------------------------------

    def _underlying_class(self) -> type:
        # C++ parity: ``Traits::template curve<Interpolator>::type``
        # (bootstraptraits.hpp:46-49, 130-133, 223-226, 316-319).
        if self._traits_class is Discount:
            return InterpolatedDiscountCurve
        if self._traits_class is ZeroYield:
            return InterpolatedZeroCurve
        if self._traits_class is ForwardRate:
            return InterpolatedForwardCurve
        if self._traits_class is SimpleZeroYield:
            return InterpolatedSimpleZeroCurve
        qassert.fail(
            f"PiecewiseYieldCurve: unsupported traits {self._traits_class}",
        )
        return InterpolatedDiscountCurve  # unreachable

    def _underlying_data_kwarg(self) -> str:
        if self._traits_class is Discount:
            return "dfs"
        if self._traits_class in (ZeroYield, SimpleZeroYield):
            return "yields"
        if self._traits_class is ForwardRate:
            return "forwards"
        qassert.fail(
            f"PiecewiseYieldCurve: unsupported traits {self._traits_class}",
        )
        return "data"

    def _seed_data(self, n: int) -> list[float]:
        """Seed arrays that pass the underlying constructor validation.

        Discount factors must satisfy data[0]==1.0 and data[i]>0; we
        use a monotonically-decreasing sequence. Rates accept any
        positive sequence.
        """
        if self._traits_class is Discount:
            return [1.0] + [1.0 / (1.0 + 0.05 * i) for i in range(1, n)]
        return [0.05] * n

    # ---- LazyObject and Observer interface --------------------------------

    def _perform_calculations(self) -> None:
        self._bootstrap.calculate()

    def update(self) -> None:
        # C++ parity: not ``YieldTermStructure::update``, which would always
        # notify the observers. The jump times therefore stay as they are.
        LazyObject.update(self)
        if self._moving:
            self._reference_date_cache_valid = False

    def multi_curve_bootstrap_contributor(self) -> MultiCurveBootstrapContributor | None:
        """The bootstrap, if it can take part in that of several curves."""
        return self._bootstrap if isinstance(self._bootstrap, MultiCurveBootstrapContributor) else None

    # ---- YieldTermStructure interface ------------------------------------

    def max_date(self) -> Date:
        """C++ parity: ``InterpolatedDiscountCurve::maxDate`` (discountcurve.hpp:114-119).

        The curve reaches as far as the furthest date any helper needs, which
        can be past its last pillar (an OIS helper with a payment lag pillars
        at its accrual end but still reads the curve at the payment date).
        ``LocalBootstrap`` gives no such date: its curve ends at the last pillar.
        """
        self.calculate()
        return self._max_date if self._max_date is not None else self.dates()[-1]

    def _discount_impl(self, t: float) -> float:
        self.calculate()
        u: Any = self._underlying
        assert u is not None
        return u._discount_impl(t)

    # ---- inspectors -------------------------------------------------------

    def instruments(self) -> list[BootstrapHelper[Any]]:
        return list(self._instruments)

    def traits(self) -> type:
        return self._traits_class

    def dates(self) -> list[Date]:
        self.calculate()
        u: Any = self._underlying
        assert u is not None
        return list(u._dates)

    def data(self) -> list[float]:
        self.calculate()
        u: Any = self._underlying
        assert u is not None
        return list(u._data)

    def nodes(self) -> list[tuple[Date, float]]:
        return list(zip(self.dates(), self.data(), strict=True))


__all__ = ["PiecewiseYieldCurve"]
