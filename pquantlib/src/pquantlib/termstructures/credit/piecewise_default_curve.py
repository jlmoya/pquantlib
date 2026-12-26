"""PiecewiseDefaultCurve — bootstrap default-probability curve.

# C++ parity: ql/termstructures/credit/piecewisedefaultcurve.hpp (v1.44.1).

C++ ``PiecewiseDefaultCurve<Traits, Interpolator, Bootstrap>`` is the
core piecewise bootstrap default-probability curve. It chains
``InterpolatedXxxCurve<Interpolator>`` (Xxx in {SurvivalProbability,
HazardRate, DefaultDensity}) with a per-trait bootstrap iterator that
solves for one pillar at a time given a list of ``BootstrapHelper``
instances.

The traits class chooses which interpolated underlying curve type is built
(SurvivalProbability → InterpolatedSurvivalProbability; HazardRate →
InterpolatedHazardRate; DefaultDensity → InterpolatedDefaultDensity), and the
bootstrap solves for the state variable directly (S(t) / h(t) / p(t)) at each
pillar.

The traits ``AffineHazardRate`` take a one-factor affine model as well; the
curve holds the deterministic hazard rates that, added to those of the model,
reproduce the market.

The C++ ``Bootstrap`` template parameter is the ``bootstrap`` argument.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from pquantlib import qassert
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.experimental.credit.interpolated_affine_hazard_rate_curve import (
    AffineHazardRate,
    InterpolatedAffineHazardRateCurve,
)
from pquantlib.math.array import Array
from pquantlib.math.interpolations.backward_flat import BackwardFlatInterpolation
from pquantlib.math.interpolations.interpolation import Interpolation
from pquantlib.math.interpolations.linear import LinearInterpolation
from pquantlib.math.interpolations.log_linear import LogLinearInterpolation
from pquantlib.models.shortrate.onefactor.one_factor_affine_model import OneFactorAffineModel
from pquantlib.patterns.lazy_object import LazyObject
from pquantlib.patterns.observer import register_with_observables
from pquantlib.quotes.quote import Quote
from pquantlib.termstructures.bootstrap.iterative_bootstrap import (
    BootstrapFactory,
    Bootstrapper,
    IterativeBootstrap,
    interpolate_nodes,
)
from pquantlib.termstructures.bootstrap_helper import BootstrapHelper
from pquantlib.termstructures.credit.default_probability_term_structure import (
    DefaultProbabilityTermStructure,
)
from pquantlib.termstructures.credit.interpolated_default_density_curve import (
    InterpolatedDefaultDensityCurve,
)
from pquantlib.termstructures.credit.interpolated_hazard_rate_curve import (
    InterpolatedHazardRateCurve,
)
from pquantlib.termstructures.credit.interpolated_survival_probability_curve import (
    InterpolatedSurvivalProbabilityCurve,
)
from pquantlib.termstructures.credit.probability_traits import (
    DefaultDensity,
    HazardRate,
    SurvivalProbability,
)
from pquantlib.termstructures.global_bootstrap import GlobalBootstrap
from pquantlib.time.calendar import Calendar
from pquantlib.time.date import Date

InterpolationFactory = Callable[[Array, Array], Interpolation]


def _instantiate(traits: Any) -> Any:
    """Accept either a class or an instance for ``traits=``."""
    if isinstance(traits, type):
        return traits()
    return traits


class PiecewiseDefaultCurve(DefaultProbabilityTermStructure, LazyObject):
    """Piecewise-bootstrapped default-probability term structure.

    Inputs:
    - ``traits``: ``SurvivalProbability`` / ``HazardRate`` /
      ``DefaultDensity`` / ``AffineHazardRate`` (class or instance).
    - ``reference_date``: curve reference date.
    - ``instruments``: list of default-probability bootstrap helpers.
      # C++ parity: ``std::vector<ext::shared_ptr<typename Traits::helper> >``
      # where ``Traits::helper`` is ``DefaultProbabilityHelper`` ==
      # ``BootstrapHelper<DefaultProbabilityTermStructure>``
      # (piecewisedefaultcurve.hpp:47). Any such helper qualifies, not
      # only the CDS ones — ``AssetSwapHelper`` is the other concrete
      # implementation C++ ships.
    - ``day_counter``: day counter for date → time conversion.
    - ``calendar``: optional, defaults to None.
    - ``interpolator``: optional override; default depends on the
      traits (LogLinear for SurvivalProbability, BackwardFlat for
      HazardRate and AffineHazardRate, Linear for DefaultDensity).
    - ``accuracy``: tolerance of the root search. Default ``1e-12``.
    - ``jumps`` / ``jump_dates``: as for every default-probability curve.
    - ``settlement_days``: with ``calendar``, instead of ``reference_date``:
      the curve then moves with the evaluation date.
    - ``bootstrap``: a :class:`GlobalBootstrap`, or what makes the bootstrapper,
      for example ``functools.partial(IterativeBootstrap, max_attempts=5)``.
    - ``model``: with ``AffineHazardRate``, and only with it.

    The bootstrap is lazy: it runs at the first question, and again after a
    helper, its quote or the evaluation date has changed.
    """

    def __init__(
        self,
        traits: Any,
        reference_date: Date | None,
        instruments: Sequence[BootstrapHelper[DefaultProbabilityTermStructure]],
        day_counter: DayCounter,
        calendar: Calendar | None = None,
        interpolator: Any = None,
        accuracy: float = 1.0e-12,
        jumps: list[Quote] | None = None,
        jump_dates: list[Date] | None = None,
        *,
        settlement_days: int | None = None,
        bootstrap: GlobalBootstrap | BootstrapFactory | None = None,
        model: OneFactorAffineModel | None = None,
    ) -> None:
        qassert.require(
            (reference_date is None) != (settlement_days is None),
            "give exactly one of reference_date or settlement_days",
        )
        DefaultProbabilityTermStructure.__init__(
            self,
            reference_date=reference_date,
            calendar=calendar,
            day_counter=day_counter,
            jumps=jumps,
            jump_dates=jump_dates,
            settlement_days=settlement_days,
        )
        LazyObject.__init__(self)
        qassert.require(len(instruments) > 0, "no bootstrap helpers given")
        self._traits: Any = _instantiate(traits)
        self._traits_class: type = traits if isinstance(traits, type) else type(traits)
        self._instruments: list[BootstrapHelper[DefaultProbabilityTermStructure]] = list(
            instruments
        )
        qassert.require(
            (self._traits_class is AffineHazardRate) == (model is not None),
            "the traits AffineHazardRate, and no other, need a model",
        )
        self._model: OneFactorAffineModel | None = model
        self._dc_stored: DayCounter = day_counter
        self._calendar_in: Calendar | None = calendar
        if interpolator is None:
            interpolator = self._default_interpolator()
        self._interpolator: InterpolationFactory = getattr(interpolator, "interpolate", interpolator)
        self._underlying: (
            InterpolatedSurvivalProbabilityCurve
            | InterpolatedHazardRateCurve
            | InterpolatedDefaultDensityCurve
            | InterpolatedAffineHazardRateCurve
            | None
        ) = None
        self._accuracy: float = accuracy
        self._bootstrap: Bootstrapper
        if isinstance(bootstrap, GlobalBootstrap):
            self._bootstrap = bootstrap
            bootstrap.setup(self)
        else:
            self._bootstrap = (bootstrap or IterativeBootstrap)(self, self._instruments, self._traits)
            for helper in self._instruments:
                register_with_observables(self, helper)

    # ---- LazyObject and Observer ------------------------------------------

    def update(self) -> None:
        """# C++ parity: piecewisedefaultcurve.hpp:258-268."""
        LazyObject.update(self)
        if self._moving:
            self._reference_date_cache_valid = False

    def _perform_calculations(self) -> None:
        self._bootstrap.calculate()

    # ---- inspectors -------------------------------------------------------

    def traits(self) -> type:
        return self._traits_class

    def instruments(self) -> list[BootstrapHelper[DefaultProbabilityTermStructure]]:
        return list(self._instruments)

    def max_date(self) -> Date:
        return self.dates()[-1]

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
        self.calculate()
        return list(zip(self.dates(), self.data(), strict=True))

    def conditional_survival_probability(
        self, d_fwd: float | Date, d_tgt: float | Date, y_val: float, extrapolate: bool = False
    ) -> float:
        """Of a curve with a model: the survival until ``d_tgt`` given that until ``d_fwd`` and the hazard rate there."""
        self.calculate()
        u = self._underlying
        if not isinstance(u, InterpolatedAffineHazardRateCurve):
            qassert.fail("the traits AffineHazardRate, and no other, have conditional probabilities")
        return u.conditional_survival_probability(d_fwd, d_tgt, y_val, extrapolate or self.allows_extrapolation())

    # ---- traits → underlying class plumbing -------------------------------

    def _underlying_class(self) -> type:
        if self._traits_class is SurvivalProbability:
            return InterpolatedSurvivalProbabilityCurve
        if self._traits_class is HazardRate:
            return InterpolatedHazardRateCurve
        if self._traits_class is DefaultDensity:
            return InterpolatedDefaultDensityCurve
        if self._traits_class is AffineHazardRate:
            return InterpolatedAffineHazardRateCurve
        qassert.fail(
            f"PiecewiseDefaultCurve: unsupported traits {self._traits_class}",
        )
        return InterpolatedSurvivalProbabilityCurve  # unreachable

    def _underlying_data_kwarg(self) -> str:
        if self._traits_class is SurvivalProbability:
            return "probabilities"
        if self._traits_class in (HazardRate, AffineHazardRate):
            return "hazard_rates"
        if self._traits_class is DefaultDensity:
            return "densities"
        qassert.fail(
            f"PiecewiseDefaultCurve: unsupported traits {self._traits_class}",
        )
        return "data"

    def _seed_data(self, n: int) -> list[float]:
        """Seed values that pass the underlying curve's constructor checks."""
        if self._traits_class is SurvivalProbability:
            # Probabilities must be monotonically non-increasing in (0, 1].
            return [1.0] + [1.0 / (1.0 + 0.01 * i) for i in range(1, n)]
        # Hazard / density: non-negative.
        return [0.01] * n

    def _default_interpolator(self) -> InterpolationFactory:
        if self._traits_class is SurvivalProbability:
            return LogLinearInterpolation
        if self._traits_class in (HazardRate, AffineHazardRate):
            return BackwardFlatInterpolation
        return LinearInterpolation  # DefaultDensity

    # ---- BootstrapCurveProtocol surface ----------------------------------

    def set_max_date(self, d: Date) -> None:
        """No-op: C++ credit curves ignore ``maxDate_``.

        ``IterativeBootstrap`` writes ``ts_->maxDate_`` for every curve it
        drives, but ``InterpolatedSurvivalProbabilityCurve::maxDate`` /
        ``InterpolatedHazardRateCurve::maxDate`` (v1.43) return ``dates_.back()``
        unconditionally, so the value never surfaces. Accepted and dropped
        here rather than silently diverging by honouring it.
        """
        del d

    def base_date(self) -> Date:
        return self.reference_date()

    def accuracy(self) -> float:
        """C++ ``accuracy_``."""
        return self._accuracy

    def times(self) -> list[float]:
        self.calculate()
        u: Any = self._underlying
        assert u is not None
        return list(u._times)

    def data_live(self) -> list[float]:
        u: Any = self._underlying
        assert u is not None
        return u._data

    def set_data_at(self, i: int, level: float) -> None:
        u: Any = self._underlying
        assert u is not None
        u._data[i] = level

    def refresh_interpolation_through(self, up_to: int) -> None:
        u: Any = self._underlying
        assert u is not None
        u._interpolation = interpolate_nodes(
            self._interpolator, u._times[: up_to + 1], u._data[: up_to + 1]
        )

    def bootstrap_install_grid(
        self, dates: list[Date], times: list[float], data: list[float],
    ) -> None:
        underlying_cls = self._underlying_class()
        seed_data = self._seed_data(len(dates))
        kwargs: dict[str, Any] = {
            "dates": list(dates),
            self._underlying_data_kwarg(): seed_data,
            "day_counter": self._dc_stored,
            "calendar": self._calendar_in,
            "interpolator": self._interpolator,
        }
        if self._model is not None:
            kwargs["model"] = self._model
        self._underlying = underlying_cls(**kwargs)
        u: Any = self._underlying
        u._dates = list(dates)
        u._times = list(times)
        u._data = list(data)
        u._interpolation = self._interpolator(
            np.asarray(times, dtype=np.float64),
            np.asarray(data, dtype=np.float64),
        )

    # ---- DefaultProbabilityTermStructure hooks ---------------------------

    def _survival_probability_impl(self, t: float) -> float:
        self.calculate()
        u: Any = self._underlying
        assert u is not None
        return u._survival_probability_impl(t)

    def _default_density_impl(self, t: float) -> float:
        self.calculate()
        u: Any = self._underlying
        assert u is not None
        return u._default_density_impl(t)

    def _hazard_rate_impl(self, t: float) -> float:
        if self._traits_class not in (HazardRate, AffineHazardRate):
            # from the density and the survival probability of this curve, jumps included
            return super()._hazard_rate_impl(t)
        self.calculate()
        u: Any = self._underlying
        assert u is not None
        return u._hazard_rate_impl(t)


__all__ = ["PiecewiseDefaultCurve"]
