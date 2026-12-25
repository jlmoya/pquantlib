"""GSR — Gaussian one-factor short-rate model (forward-measure formulation).

# C++ parity: ql/models/shortrate/onefactormodels/gsr.{hpp,cpp}
# @ v1.42.1 (099987f0).

Subclasses ``Gaussian1dModel`` and ``CalibratedModel``. Holds a
piecewise-constant volatility ``sigma(t)`` and a (potentially
piecewise) mean reversion ``kappa(t)``. The C++ formulation is in the
T-forward measure with a closed-form zerobond decomposition based on
the affine-form representation (Hull 2010 ch. 31 / Caspers 2013).

Construction:

- ``term_structure`` — yield curve the model fits to.
- ``volstepdates`` — list of dates where the volatility (and
  optionally reversion) switches. Length N-1 for N pieces.
- ``volatilities`` — N piecewise volatilities.
- ``reversion`` — either a single float (constant reversion) or a list
  of N floats (piecewise reversion on the same step dates).
- ``T`` — forward-measure horizon in years; default 60.0.

Closed-form discount-bond formula (gsr.cpp:186-207):

    P(t, T | y) = D(t, T) * exp(-x * G(t, T) - 0.5 * y(t) * G(t, T)^2)

where ``D(t, T) = curve.discount(T) / curve.discount(t)`` is the
curve-implied discount, ``x = y * sigma_0t + e_0t`` is the unnormalized
state, ``G(t, T)`` and ``y(t)`` come from the GSR process core.

Numeraire (gsr.cpp:209-222):

    N(t, y) = P(t, T_fwd | y)

i.e. the numeraire is the discount bond to the forward-measure
horizon T_fwd (at t=0, this reduces to the curve discount).

The four constructors of C++ are one here: volatilities and reversions are
numbers or quotes, and there is one reversion or one for each piece.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from pquantlib import qassert
from pquantlib.math import ieee
from pquantlib.models.model import CalibratedModel
from pquantlib.models.parameter import (
    ConstantParameter,
    NoConstraint,
    PiecewiseConstantParameter,
)
from pquantlib.models.shortrate.gaussian1d_model import Gaussian1dModel
from pquantlib.processes.gsr_process import GsrProcess
from pquantlib.quotes.quote import Quote
from pquantlib.quotes.simple_quote import SimpleQuote

if TYPE_CHECKING:
    from pquantlib.math.optimization.constraint import Constraint
    from pquantlib.math.optimization.end_criteria import EndCriteria
    from pquantlib.math.optimization.optimization_method import OptimizationMethod
    from pquantlib.models.calibration_helper import BlackCalibrationHelper
    from pquantlib.termstructures.protocols import YieldTermStructureProtocol
    from pquantlib.termstructures.yield_term_structure import YieldTermStructure
    from pquantlib.time.date import Date


def _as_quote(x: float | Quote) -> Quote:
    """Wrap a plain number in a SimpleQuote, as C++'s Real-taking ctors do.

    # C++ parity: gsr.cpp:36-40 and :57-62 — ``volatilities_[i] =
    # Handle<Quote>(ext::make_shared<SimpleQuote>(volatilities[i]))``.
    """
    return x if isinstance(x, Quote) else SimpleQuote(float(x))


class VolatilityObserver:
    """Routes a volatility quote's notification to ``Gsr.update_volatility``.

    # C++ parity: private nested ``Gsr::VolatilityObserver : public Observer``
    # (gsr.hpp:176-180). C++ needs a separate Observer object per target method
    # because one class cannot implement ``Observer::update()`` twice.
    """

    # Observable stores observers in a weakref.WeakSet (observer.py:27), so a
    # __slots__ class must opt back in to weak referenceability. The model holds
    # the only strong reference, which is what keeps it alive.
    __slots__ = ("__weakref__", "_model")

    def __init__(self, model: Gsr) -> None:
        self._model = model

    def update(self) -> None:
        self._model.update_volatility()


class ReversionObserver:
    """Routes a reversion quote's notification to ``Gsr.update_reversion``.

    # C++ parity: private nested ``Gsr::ReversionObserver : public Observer``
    # (gsr.hpp:181-185).
    """

    __slots__ = ("__weakref__", "_model")

    def __init__(self, model: Gsr) -> None:
        self._model = model

    def update(self) -> None:
        self._model.update_reversion()


class Gsr(Gaussian1dModel, CalibratedModel):
    """Gaussian short-rate (GSR) 1-factor model — forward-measure formulation.

    # C++ parity: ``class Gsr : public Gaussian1dModel, public
    # CalibratedModel`` in gsr.hpp (v1.42.1).

    Diamond-inheritance note: in C++ both bases are independent
    ``public`` parents. Python's MRO linearizes them as
    ``Gsr -> Gaussian1dModel -> TermStructureConsistentModel ->
    LazyObject -> CalibratedModel -> Model -> Observable``.
    Both bases'  ``__init__`` are called explicitly (mirrors G2's
    pattern in models.shortrate.twofactor.g2) — neither uses
    cooperative ``super().__init__()`` to bridge into the other.

    Attributes:
    - ``volatility()`` — piecewise volatility array.
    - ``reversion()`` — piecewise (or constant) reversion array.
    - ``numeraire_time()`` / ``numeraire_time(T)`` — forward-measure horizon.
    """

    def __init__(
        self,
        term_structure: YieldTermStructure,
        volstepdates: list[Date],
        volatilities: Sequence[float] | Sequence[Quote],
        reversion: float | Quote | Sequence[float] | Sequence[Quote],
        T: float = 60.0,  # noqa: N803 — math symbol
    ) -> None:
        Gaussian1dModel.__init__(self, term_structure=term_structure)
        CalibratedModel.__init__(self, n_arguments=2)

        # C++ parity: gsr.cpp:31-32 — arguments_[0] is reversion,
        # arguments_[1] is sigma. We mirror the convention.
        self._volstepdates: list[Date] = list(volstepdates)
        # C++ parity: gsr.cpp:26-90 — all constructors store quotes and wrap
        # plain numbers in them.
        self._volatility_quotes: list[Quote] = [_as_quote(v) for v in volatilities]
        if isinstance(reversion, (int, float, Quote)):
            self._reversion_quotes: list[Quote] = [_as_quote(reversion)]
        else:
            self._reversion_quotes = [_as_quote(r) for r in reversion]
        self._volatilities: list[float] = [q.value() for q in self._volatility_quotes]
        self._reversions: list[float] = [q.value() for q in self._reversion_quotes]

        # Will be populated by _update_times().
        self._volsteptimes: list[float] = []
        self._volsteptimes_array: npt.NDArray[np.float64] = np.zeros(
            len(self._volstepdates), dtype=np.float64
        )

        # Build the GsrProcess + Parameters.
        self._initialize(T)

        # Register with the term structure so its discount changes
        # propagate to the model.
        term_structure.register_with(self)

        # C++ parity: gsr.cpp:175-183. C++ needs two separate Observer objects
        # because one class cannot implement Observer::update() twice; each
        # routes to a different method. Python could use bound methods, but the
        # two classes are kept so the C++ structure — and its names — survive.
        #
        # NB: C++ deliberately does NOT register the model with stateProcess_,
        # "in fact would lead to an infinite notification loop" (gsr.cpp:171-173).
        self._volatility_observer: VolatilityObserver = VolatilityObserver(self)
        self._reversion_observer: ReversionObserver = ReversionObserver(self)
        for q in self._reversion_quotes:
            q.register_with(self._reversion_observer)
        for q in self._volatility_quotes:
            q.register_with(self._volatility_observer)

    def volatility_observer(self) -> VolatilityObserver:
        """The adapter registered with every volatility quote.

        # C++ parity: ``Gsr::volatilityObserver_`` (gsr.hpp:188). C++ keeps it
        # private with no accessor; exposed here because it is the only way to
        # assert the two adapters are distinct objects.
        """
        return self._volatility_observer

    def reversion_observer(self) -> ReversionObserver:
        """The adapter registered with every reversion quote (gsr.hpp:189)."""
        return self._reversion_observer

    # --- quote-driven refresh -------------------------------------------

    def update_volatility(self) -> None:
        """Re-read the volatility quotes into sigma and the state process.

        # C++ parity: ``Gsr::updateVolatility`` (gsr.cpp:121-127).
        """
        sigma = self._arguments[1]
        for i, q in enumerate(self._volatility_quotes):
            self._volatilities[i] = q.value()
            sigma.set_param(i, self._volatilities[i])
        assert isinstance(self._state_process, GsrProcess)
        self._state_process.set_vols(sigma.params)
        self.update()

    def update_reversion(self) -> None:
        """Re-read the reversion quotes into the reversion parameter and process.

        # C++ parity: ``Gsr::updateReversion`` (gsr.cpp:129-135).
        """
        reversion = self._arguments[0]
        for i, q in enumerate(self._reversion_quotes):
            self._reversions[i] = q.value()
            reversion.set_param(i, self._reversions[i])
        assert isinstance(self._state_process, GsrProcess)
        self._state_process.set_reversions(reversion.params)
        self.update()

    # --- helpers --------------------------------------------------------

    def _update_times(self) -> None:
        """Refresh the volstep-times array from current evaluation date.

        # C++ parity: gsr.cpp:100-119 — ``Gsr::updateTimes``.
        """
        self._volsteptimes = []
        ts = self.term_structure
        for j, d in enumerate(self._volstepdates):
            t = ts.time_from_reference(d)
            self._volsteptimes.append(t)
            self._volsteptimes_array[j] = t
            if j == 0:
                qassert.require(
                    self._volsteptimes[0] > 0.0,
                    f"volsteptimes must be positive ({self._volsteptimes[0]:g})",
                )
            else:
                qassert.require(
                    self._volsteptimes[j] > self._volsteptimes[j - 1],
                    f"volsteptimes must be strictly increasing "
                    f"({self._volsteptimes[j - 1]:g}@{j - 1}, "
                    f"{self._volsteptimes[j]:g}@{j})",
                )
        if self._state_process is not None:
            # Cast through assert for pyright narrowing.
            assert isinstance(self._state_process, GsrProcess)
            self._state_process.flush_cache()
            self._state_process.set_times(self._volsteptimes_array)

    def _initialize(self, T: float) -> None:  # noqa: N803 — math symbol
        """Build the parameter objects + state process.

        # C++ parity: gsr.cpp:137-184 — ``Gsr::initialize``.
        """
        self._volsteptimes_array = np.zeros(len(self._volstepdates), dtype=np.float64)
        self._update_times()

        qassert.require(
            len(self._volatilities) == len(self._volsteptimes) + 1,
            f"there must be n+1 volatilities ({len(self._volatilities)}) for "
            f"n volatility step times ({len(self._volsteptimes)})",
        )
        qassert.require(
            len(self._reversions) == 1
            or len(self._reversions) == len(self._volsteptimes) + 1,
            f"there must be 1 or n+1 reversions ({len(self._reversions)}) for "
            f"n volatility step times ({len(self._volsteptimes)})",
        )

        # arguments[0] = reversion parameter; arguments[1] = sigma parameter.
        if len(self._reversions) == 1:
            # C++ parity: gsr.cpp:153-154.
            self._arguments[0] = ConstantParameter(self._reversions[0], NoConstraint())
        else:
            # C++ parity: gsr.cpp:155-159.
            rev_param = PiecewiseConstantParameter(list(self._volsteptimes), NoConstraint())
            for i, r in enumerate(self._reversions):
                rev_param.set_param(i, r)
            self._arguments[0] = rev_param

        sigma_param = PiecewiseConstantParameter(list(self._volsteptimes), NoConstraint())
        for i, v in enumerate(self._volatilities):
            sigma_param.set_param(i, v)
        self._arguments[1] = sigma_param

        # Build the state process. C++ parity: gsr.cpp:167-168.
        self._state_process = GsrProcess(
            self._volsteptimes_array,
            self._arguments[1].params,
            self._arguments[0].params,
            T,
        )

    # --- inspectors -----------------------------------------------------

    def reversion(self) -> npt.NDArray[np.float64]:
        """Piecewise (or constant) reversion array.

        # C++ parity: gsr.hpp:65 (inline).
        """
        return self._arguments[0].params

    def volatility(self) -> npt.NDArray[np.float64]:
        """Piecewise volatility array.

        # C++ parity: gsr.hpp:66 (inline).
        """
        return self._arguments[1].params

    def numeraire_time(self) -> float:
        """Forward-measure horizon in years.

        # C++ parity: gsr.hpp:191-194 (inline).
        """
        # The state process is always a GsrProcess (set in _initialize).
        assert isinstance(self._state_process, GsrProcess)
        return self._state_process.get_forward_measure_time()

    def set_numeraire_time(self, T: float) -> None:  # noqa: N803 — math symbol
        """Update forward-measure horizon (notifies observers).

        # C++ parity: gsr.hpp:196-199 (inline).
        """
        assert isinstance(self._state_process, GsrProcess)
        self._state_process.set_forward_measure_time(T)

    # --- calibration ----------------------------------------------------

    def fixed_reversions(self) -> list[bool]:
        """Fixed parameters of a calibration of the volatilities only."""
        return [True] * len(self._reversions) + [False] * len(self._volatilities)

    def fixed_volatilities(self) -> list[bool]:
        """Fixed parameters of a calibration of the reversions only."""
        return [False] * len(self._reversions) + [True] * len(self._volatilities)

    def move_volatility(self, i: int) -> list[bool]:
        """Fixed parameters of a calibration of one volatility."""
        n = len(self._volatilities)
        qassert.require(0 <= i < n, f"volatility with index {i} does not exist (0...{n - 1})")
        return self._all_but(len(self._reversions) + i)

    def move_reversion(self, i: int) -> list[bool]:
        """Fixed parameters of a calibration of one reversion."""
        n = len(self._reversions)
        qassert.require(0 <= i < n, f"reversion with index {i} does not exist (0...{n - 1})")
        return self._all_but(i)

    def _all_but(self, free: int) -> list[bool]:
        return [i != free for i in range(len(self._reversions) + len(self._volatilities))]

    def calibrate_volatilities_iterative(
        self,
        helpers: Sequence[BlackCalibrationHelper],
        method: OptimizationMethod,
        end_criteria: EndCriteria,
        constraint: Constraint | None = None,
        weights: list[float] | None = None,
    ) -> None:
        """Calibrate the volatilities one after the other, each to one helper.

        The dates of the steps should be the fixing dates of the helpers, except
        for the last helper, which needs no step. The end criteria of the model
        are those of the last calibration.

        # C++ parity: ``Gsr::calibrateVolatilitiesIterative`` (gsr.hpp:93-107).
        """
        for i, helper in enumerate(helpers):
            self.calibrate([helper], method, end_criteria, constraint, weights, self.move_volatility(i))

    def calibrate_reversions_iterative(
        self,
        helpers: Sequence[BlackCalibrationHelper],
        method: OptimizationMethod,
        end_criteria: EndCriteria,
        constraint: Constraint | None = None,
        weights: list[float] | None = None,
    ) -> None:
        """Calibrate the reversions one after the other, each to one helper.

        The dates of the steps should be the maturities of the helpers.

        # C++ parity: ``Gsr::calibrateReversionsIterative`` (gsr.hpp:109-125).
        """
        for i, helper in enumerate(helpers):
            self.calibrate([helper], method, end_criteria, constraint, weights, self.move_reversion(i))

    # --- update / generate_arguments ------------------------------------

    def update(self) -> None:
        # C++ parity: gsr.cpp:92-98 — flush the GSR-process cache and
        # then run the standard LazyObject invalidation chain.
        if self._state_process is not None:
            assert isinstance(self._state_process, GsrProcess)
            self._state_process.flush_cache()
            self._state_process.notify_observers()
        # LazyObject.update() invalidates the calculated flag.
        super().update()

    def generate_arguments(self) -> None:
        """Refresh the state process from the model arguments after calibration.

        # C++ parity: gsr.hpp:144-149 — ``Gsr::generateArguments``.
        """
        assert isinstance(self._state_process, GsrProcess)
        self._state_process.flush_cache()
        self._state_process.set_vols(self._arguments[1].params)
        self._state_process.set_reversions(self._arguments[0].params)
        self.notify_observers()

    def _perform_calculations(self) -> None:
        # C++ parity: gsr.hpp:153-156 — ``Gsr::performCalculations``.
        Gaussian1dModel._perform_calculations(self)
        self._update_times()

    # --- closed-form zerobond / numeraire -------------------------------

    def zerobond_impl(
        self,
        T: float,  # noqa: N803 — math symbol
        t: float,
        y: float,
        yts: YieldTermStructureProtocol | None,
    ) -> float:
        """Discount-bond price ``P(t, T | y)``.

        # C++ parity: gsr.cpp:186-207.
        """
        self.calculate()

        if t == 0.0:
            ts = yts if yts is not None else self.term_structure
            return ts.discount(T, True)

        assert isinstance(self._state_process, GsrProcess)
        p = self._state_process

        # Unnormalize the state.
        x = y * p.std_deviation_1d(0.0, 0.0, t) + p.expectation_1d(0.0, 0.0, t)
        g_tT = p.G(t, T, x)  # noqa: N806 — math symbol

        if yts is not None:
            d = yts.discount(T, True) / yts.discount(t, True)
        else:
            d = (
                self.term_structure.discount(T, True)
                / self.term_structure.discount(t, True)
            )

        # exp(-x * G(t, T) - 0.5 * y(t) * G(t, T)^2)
        return d * ieee.exp(-x * g_tT - 0.5 * p.y(t) * g_tT * g_tT)

    def numeraire_impl(
        self,
        t: float,
        y: float,
        yts: YieldTermStructureProtocol | None,
    ) -> float:
        """Numeraire ``N(t, y) = P(t, T_fwd | y)``.

        # C++ parity: gsr.cpp:209-222.

        At t=0 the standardized state ``y=0`` and the numeraire is just
        the curve discount to the forward-measure horizon.
        """
        self.calculate()

        assert isinstance(self._state_process, GsrProcess)
        p = self._state_process
        T_fwd = p.get_forward_measure_time()  # noqa: N806 — math symbol

        if t == 0:
            if yts is None:
                return self.term_structure.discount(T_fwd, True)
            return yts.discount(T_fwd)
        return self.zerobond(T_fwd, t, y, yts)


__all__ = ["Gsr"]
