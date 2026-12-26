"""XabrSwaptionVolatilityCube — model-parameterised xabr-style swaption cube.

# C++ parity: ql/termstructures/volatility/swaption/sabrswaptionvolatilitycube.hpp
#             template ``XabrSwaptionVolatilityCube<Model>``, its private
#             nested ``Cube`` and ``PrivateObserver``, plus
#             ``ql/termstructures/volatility/swaption/zabrswaptionvolatilitycube.hpp``
#             (the typedef ``XabrSwaptionVolatilityCube<SwaptionVolCubeZabrModel<>>``)
#             and ``ql/experimental/volatility/noarbsabrswaptionvolatilitycube.hpp``.
#             (v1.44.1).

The C++ class is a template parameterised by an ``XabrModelTraits``
specialisation that picks the interpolation class (``SABRInterpolation``,
``ZabrInterpolation<...>``, ``NoArbSabrInterpolation``) and the
corresponding smile section. The PQuantLib generalisation uses an
:class:`XabrModelKind` IntEnum dispatch instead of C++ templates.

Three classes live here, mirroring the header:

* :class:`Cube` — C++ ``XabrSwaptionVolatilityCube<Model>::Cube``
  (hpp:130-181 declaration, hpp:986-1256 implementation). A stack of
  ``n_layers`` matrices over an ``(option_times x swap_lengths)`` grid,
  each layer carrying its own 2-D interpolation so that a parameter
  vector can be read off at ANY ``(option_time, swap_length)``, not only
  at a grid pillar.
* :class:`PrivateObserver` — C++
  ``XabrSwaptionVolatilityCube<Model>::PrivateObserver`` (hpp:268-279).
  Registered with every parameter-guess Quote; a quote move re-seeds the
  guess cube and invalidates the calculation.
* :class:`XabrSwaptionVolatilityCube` itself.

Both nested C++ classes are *private*; Python has no access control, so
they are module-level here. Names are kept verbatim.

What differs from C++:

* ``initial_guess=None`` is accepted: each cell then starts from the default
  values of its interpolation. C++ requires the quotes.
* C++ dereferences a null pointer when a recalibration without end criteria of
  its own runs out of iterations. It raises here.
"""

from __future__ import annotations

import weakref
from bisect import bisect_left
from collections.abc import Callable, Sequence
from enum import IntEnum
from typing import Any, Final

import numpy as np

from pquantlib import qassert
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.swap_index import SwapIndex
from pquantlib.math import ieee
from pquantlib.math.array import Array
from pquantlib.math.closeness import close
from pquantlib.math.constants import QL_EPSILON, QL_MAX_REAL
from pquantlib.math.interpolations.backwardflat_linear_interpolation import (
    BackwardflatLinearInterpolation,
)
from pquantlib.math.interpolations.bilinear import BilinearInterpolation
from pquantlib.math.interpolations.flat_extrapolation_2d import FlatExtrapolator2D
from pquantlib.math.interpolations.interpolation_2d import Interpolation2D
from pquantlib.math.interpolations.linear import LinearInterpolation
from pquantlib.math.interpolations.sabr_interpolation import SabrInterpolation
from pquantlib.math.interpolations.xabr_interpolation import XabrInterpolation
from pquantlib.math.interpolations.zabr_formula import ZabrEvaluation
from pquantlib.math.interpolations.zabr_interpolation import ZabrInterpolation
from pquantlib.math.matrix import Matrix
from pquantlib.math.optimization.end_criteria import EndCriteria, Type
from pquantlib.math.optimization.optimization_method import OptimizationMethod
from pquantlib.math.solvers1d.brent import Brent
from pquantlib.quotes.quote import Quote
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.sabr_smile_section import SabrSmileSection
from pquantlib.termstructures.volatility.smile_section import SmileSection
from pquantlib.termstructures.volatility.swaption.swaption_volatility_cube import (
    AtmSwapIndexProtocol,
    SwaptionVolatilityCube,
)
from pquantlib.termstructures.volatility.swaption.swaption_volatility_discrete import (
    SwaptionVolatilityDiscrete,
)
from pquantlib.termstructures.volatility.swaption.swaption_volatility_structure import (
    SwaptionVolatilityStructure,
)
from pquantlib.termstructures.volatility.volatility_type import VolatilityType
from pquantlib.termstructures.volatility.zabr_smile_section import ZabrSmileSection
from pquantlib.time.date import Date
from pquantlib.time.period import Period
from pquantlib.utilities.data_formatters import rate

# C++ parity: ``SWAPTIONVOLCUBE_TOL`` and ``SWAPTIONVOLCUBE_VEGAWEIGHTED_TOL``.
_TOLERANCE: Final = 100.0e-4
_VEGA_WEIGHTED_TOLERANCE: Final = 15.0e-4


class XabrModelKind(IntEnum):
    """Selector for the xabr model used in :class:`XabrSwaptionVolatilityCube`.

    # C++ parity: indirectly mapped from the template parameter triple
    # ``SwaptionVolCubeSabrModel`` / ``SwaptionVolCubeZabrModel<Kernel>``
    # / ``SwaptionVolCubeNoArbSabrModel``.
    """

    SABR = 0  # 4-param Hagan 2002 SABR via SabrInterpolation + SabrSmileSection
    ZABR = 1  # 5-param ZABR via ZabrInterpolation + ZabrSmileSection
    NOARB_SABR = 2  # 4-param Doust no-arb SABR via NoArbSabrInterpolation


def _n_params_for(kind: XabrModelKind) -> int:
    """``XabrModelTraits<Model>::nParams`` for each supported model.

    # C++ parity: primary template ``nParams = 4``
    # (sabrswaptionvolatilitycube.hpp:80); ``SwaptionVolCubeZabrModel``
    # specialises it to 5 (zabrswaptionvolatilitycube.hpp).
    """
    return 5 if kind == XabrModelKind.ZABR else 4


# =====================================================================
#                                Cube
# =====================================================================


class Cube:
    """Layered ``(option_times x swap_lengths)`` grid with per-layer 2-D interpolation.

    # C++ parity: ``XabrSwaptionVolatilityCube<Model>::Cube``
    # (sabrswaptionvolatilitycube.hpp:130-181, 986-1256).

    Each of the ``n_layers`` layers is a :data:`Matrix` shaped
    ``(len(option_times), len(swap_lengths))`` — rows index option times,
    columns index swap lengths. ``option_dates`` runs parallel to
    ``option_times`` and ``swap_tenors`` parallel to ``swap_lengths``.

    The interpolations are built over the **transposed** layers
    (hpp:1010, 1225): ``Interpolation2D`` indexes ``z[y, x]`` with
    ``x = option_time`` and ``y = swap_length``, while ``points_[k]``
    is stored ``[option_time][swap_length]``. Getting that backwards
    yields plausible-looking but wrong numbers everywhere off the
    diagonal, so the transpose is load-bearing.

    Args:
        option_dates: option dates, parallel to ``option_times``.
        swap_tenors: swap tenors, parallel to ``swap_lengths``.
        option_times: ascending option times; at least 2 (hpp:998).
        swap_lengths: ascending swap lengths; at least 2 (hpp:999).
        n_layers: how many matrices the cube stacks.
        extrapolation: stored, never read — see :meth:`extrapolation`.
        backward_flat: pick ``BackwardflatLinearInterpolation`` over
            ``BilinearInterpolation`` for layers 0..4 (hpp:1018).
    """

    def __init__(
        self,
        option_dates: Sequence[Date],
        swap_tenors: Sequence[Period],
        option_times: Sequence[float],
        swap_lengths: Sequence[float],
        n_layers: int,
        extrapolation: bool = True,
        backward_flat: bool = False,
    ) -> None:
        # C++ parity: hpp:998-1004.
        qassert.require(len(option_times) > 1, "Cube::Cube(...): optionTimes.size()<2")
        qassert.require(len(swap_lengths) > 1, "Cube::Cube(...): swapLengths.size()<2")
        qassert.require(
            len(option_times) == len(option_dates),
            "Cube::Cube(...): optionTimes/optionDates mismatch",
        )
        qassert.require(
            len(swap_tenors) == len(swap_lengths),
            "Cube::Cube(...): swapTenors/swapLengths mismatch",
        )

        self._option_times: list[float] = [float(t) for t in option_times]
        self._swap_lengths: list[float] = [float(s) for s in swap_lengths]
        self._option_dates: list[Date] = list(option_dates)
        self._swap_tenors: list[Period] = list(swap_tenors)
        self._n_layers: int = int(n_layers)
        self._extrapolation: bool = extrapolation
        self._backward_flat: bool = backward_flat

        # C++ parity: hpp:1006-1007 — nLayers zero matrices of the grid shape.
        points: list[Matrix] = [
            np.zeros((len(self._option_times), len(self._swap_lengths)), dtype=np.float64)
            for _ in range(self._n_layers)
        ]
        self._points: list[Matrix] = points
        self._transposed_points: list[Matrix] = []
        self._interpolators: list[Interpolation2D] = []
        # C++ builds the interpolators inside the ctor loop (hpp:1008-1033)
        # and only THEN calls setPoints; the effect is identical to setting
        # the points first and rebuilding, which is what happens here.
        self.set_points(points)
        self.update_interpolators()

    # ----- construction helpers -------------------------------------------

    def copy(self) -> Cube:
        """Return an independent copy with freshly built interpolators.

        # C++ parity: ``Cube::Cube(const Cube&)`` (hpp:1037-1061) and
        # ``Cube::operator=`` (hpp:1063-1093). Both rebuild the
        # interpolators from ``transposedPoints_`` and then ``setPoints``.
        #
        # Note: C++ ``operator=`` *appends* to ``interpolators_`` without
        # clearing it first, so an assigned-to Cube keeps its previous
        # interpolators at indices ``[0, nLayers)`` until
        # ``updateInterpolators()`` is called. Every C++ call site does
        # call it, so the latent bug is unobservable; it is not
        # reproduced here.
        """
        other = Cube(
            self._option_dates,
            self._swap_tenors,
            self._option_times,
            self._swap_lengths,
            self._n_layers,
            self._extrapolation,
            self._backward_flat,
        )
        other.set_points([p.copy() for p in self._points])
        other.update_interpolators()
        return other

    # ----- mutators --------------------------------------------------------

    def set_element(
        self,
        index_of_layer: int,
        index_of_row: int,
        index_of_column: int,
        x: float,
    ) -> None:
        """``points_[layer][row][column] = x``.

        # C++ parity: ``Cube::setElement`` (hpp:1095-1106). ``row`` indexes
        # option times, ``column`` indexes swap lengths.
        """
        qassert.require(
            0 <= index_of_layer < self._n_layers,
            "Cube::setElement: incompatible IndexOfLayer ",
        )
        qassert.require(
            0 <= index_of_row < len(self._option_times),
            "Cube::setElement: incompatible IndexOfRow",
        )
        qassert.require(
            0 <= index_of_column < len(self._swap_lengths),
            "Cube::setElement: incompatible IndexOfColumn",
        )
        self._points[index_of_layer][index_of_row, index_of_column] = float(x)

    def set_points(self, x: Sequence[Matrix]) -> None:
        """Replace every layer at once.

        # C++ parity: ``Cube::setPoints`` (hpp:1108-1118). C++ only checks
        # ``x[0]``'s shape; the loop below checks every layer, which can
        # only reject inputs C++ would have accepted and then corrupted.
        """
        qassert.require(
            len(x) == self._n_layers,
            "Cube::setPoints: incompatible number of layers ",
        )
        expected = (len(self._option_times), len(self._swap_lengths))
        for layer in x:
            arr = np.asarray(layer, dtype=np.float64)
            qassert.require(arr.shape[0] == expected[0], "Cube::setPoints: incompatible size 1")
            qassert.require(arr.shape[1] == expected[1], "Cube::setPoints: incompatible size 2")
        self._points = [np.array(layer, dtype=np.float64, copy=True) for layer in x]

    def set_layer(self, i: int, x: Matrix) -> None:
        """Replace layer ``i``.

        # C++ parity: ``Cube::setLayer`` (hpp:1120-1130).
        """
        qassert.require(0 <= i < self._n_layers, "Cube::setLayer: incompatible number of layer ")
        arr = np.asarray(x, dtype=np.float64)
        qassert.require(
            arr.shape[0] == len(self._option_times), "Cube::setLayer: incompatible size 1"
        )
        qassert.require(
            arr.shape[1] == len(self._swap_lengths), "Cube::setLayer: incompatible size 2"
        )
        self._points[i] = np.array(arr, dtype=np.float64, copy=True)

    def set_point(
        self,
        option_date: Date,
        swap_tenor: Period,
        option_time: float,
        swap_length: float,
        point: Sequence[float],
    ) -> None:
        """Write one full parameter vector, growing the grid if needed.

        # C++ parity: ``Cube::setPoint`` (hpp:1132-1166).

        The cell is located by SEARCHING ``option_times`` / ``swap_lengths``
        (``binary_search`` for "is it already a pillar", ``lower_bound``
        for "where does it belong"), not by index. A time or length that
        is not already a pillar triggers :meth:`expand_layers`, and the
        supplied date/tenor then overwrite the placeholders inserted there.

        Note that C++ does NOT call ``updateInterpolators`` here; callers
        do it once after a batch of ``setPoint`` calls (hpp:641, 715). The
        same holds in this port: until then, :meth:`__call__` still reads
        the pre-expansion interpolators.
        """
        # C++ parity: hpp:1139-1142.
        expand_option_times = not _binary_search(self._option_times, option_time)
        expand_swap_lengths = not _binary_search(self._swap_lengths, swap_length)

        # C++ parity: hpp:1147-1153 — std::lower_bound.
        option_times_index = bisect_left(self._option_times, option_time)
        swap_lengths_index = bisect_left(self._swap_lengths, swap_length)

        if expand_option_times or expand_swap_lengths:
            self.expand_layers(
                option_times_index,
                expand_option_times,
                swap_lengths_index,
                expand_swap_lengths,
            )

        # C++ parity: hpp:1159-1160.
        qassert.require(
            len(point) >= self._n_layers,
            f"Cube::setPoint: point has {len(point)} entries; need {self._n_layers}",
        )
        for k in range(self._n_layers):
            self._points[k][option_times_index, swap_lengths_index] = float(point[k])

        # C++ parity: hpp:1162-1165.
        self._option_times[option_times_index] = float(option_time)
        self._swap_lengths[swap_lengths_index] = float(swap_length)
        self._option_dates[option_times_index] = option_date
        self._swap_tenors[swap_lengths_index] = swap_tenor

    def expand_layers(
        self,
        i: int,
        expand_option_times: bool,
        j: int,
        expand_swap_lengths: bool,
    ) -> None:
        """Insert a row before ``i`` and/or a column before ``j``, shifting the rest.

        # C++ parity: ``Cube::expandLayers`` (hpp:1168-1197).

        The inserted option time / swap length is ``0.0`` and the inserted
        date / tenor are the null ``Date()`` / ``Period()`` — placeholders
        that :meth:`set_point` overwrites immediately. Existing values move
        to ``u+1`` (resp. ``v+1``) if and only if their old index is ``>= i``
        (resp. ``>= j``) AND that axis is being expanded, so a row insert and
        a column insert compose without interfering.

        Neither ``transposedPoints_`` nor ``interpolators_`` are resized
        here — C++ leaves them stale until ``updateInterpolators()``, and so
        does this port.
        """
        # C++ parity: hpp:1170-1171 — note ``<=``: inserting at the end is legal.
        qassert.require(
            0 <= i <= len(self._option_times), "Cube::expandLayers: incompatible size 1"
        )
        qassert.require(
            0 <= j <= len(self._swap_lengths), "Cube::expandLayers: incompatible size 2"
        )

        old_points = self._points
        old_rows = old_points[0].shape[0] if old_points else len(self._option_times)
        old_cols = old_points[0].shape[1] if old_points else len(self._swap_lengths)

        # C++ parity: hpp:1173-1180.
        if expand_option_times:
            self._option_times.insert(i, 0.0)
            self._option_dates.insert(i, Date())
        if expand_swap_lengths:
            self._swap_lengths.insert(j, 0.0)
            self._swap_tenors.insert(j, Period())

        # C++ parity: hpp:1182-1195.
        new_points: list[Matrix] = [
            np.zeros((len(self._option_times), len(self._swap_lengths)), dtype=np.float64)
            for _ in range(self._n_layers)
        ]
        for k in range(self._n_layers):
            for u in range(old_rows):
                index_of_row = u + 1 if (u >= i and expand_option_times) else u
                for v in range(old_cols):
                    index_of_col = v + 1 if (v >= j and expand_swap_lengths) else v
                    new_points[k][index_of_row, index_of_col] = old_points[k][u, v]
        self.set_points(new_points)

    # ----- inspectors ------------------------------------------------------

    def option_dates(self) -> list[Date]:
        """# C++ parity: ``Cube::optionDates`` (hpp:159-161). C++ returns a
        const reference; this port returns a copy, matching the convention
        set by ``Interpolation2D.x_values``.
        """
        return list(self._option_dates)

    def swap_tenors(self) -> list[Period]:
        """# C++ parity: ``Cube::swapTenors`` (hpp:162-164)."""
        return list(self._swap_tenors)

    def option_times(self) -> list[float]:
        """# C++ parity: ``Cube::optionTimes`` (hpp:1213-1216)."""
        return list(self._option_times)

    def swap_lengths(self) -> list[float]:
        """# C++ parity: ``Cube::swapLengths`` (hpp:1218-1221)."""
        return list(self._swap_lengths)

    def points(self) -> list[Matrix]:
        """# C++ parity: ``Cube::points`` (hpp:1199-1202)."""
        return [p.copy() for p in self._points]

    def n_layers(self) -> int:
        """Layer count. No C++ accessor — ``nLayers_`` is a private member."""
        return self._n_layers

    def extrapolation(self) -> bool:
        """The ``extrapolation`` constructor flag.

        # C++ parity: ``Cube::extrapolation_`` (hpp:178) is stored by the
        # constructor, the copy constructor and ``operator=`` and then
        # NEVER READ: every layer is unconditionally wrapped in a
        # ``FlatExtrapolator2D`` with extrapolation enabled
        # (hpp:1030-1032, 1239-1241). The flag is carried here for parity
        # and is likewise inert.
        """
        return self._extrapolation

    def backward_flat(self) -> bool:
        """The ``backwardFlat`` constructor flag. No C++ accessor."""
        return self._backward_flat

    # ----- evaluation ------------------------------------------------------

    def __call__(self, option_time: float, swap_length: float) -> list[float]:
        """Interpolate every layer at ``(option_time, swap_length)``.

        # C++ parity: ``Cube::operator()`` (hpp:1204-1211).

        Outside the grid the value is flat-extrapolated (each layer is
        wrapped in a ``FlatExtrapolator2D``, hpp:1030-1032), so the result
        equals the value on the nearest boundary point.
        """
        return [
            float(self._interpolators[k](option_time, swap_length))
            for k in range(self._n_layers)
        ]

    def update_interpolators(self) -> None:
        """Re-transpose every layer and rebuild its interpolation.

        # C++ parity: ``Cube::updateInterpolators`` (hpp:1223-1243).

        Must be called after any mutation — ``set_element`` /
        ``set_layer`` / ``set_points`` / ``set_point`` / ``expand_layers``
        all leave the interpolators stale, exactly as in C++, because the
        2-D interpolations own a copy of the grid.
        """
        times = np.asarray(self._option_times, dtype=np.float64)
        lengths = np.asarray(self._swap_lengths, dtype=np.float64)
        transposed: list[Matrix] = []
        interpolators: list[Interpolation2D] = []
        for k in range(self._n_layers):
            # C++ parity: hpp:1225 — the interpolation sees the TRANSPOSE.
            tp = np.ascontiguousarray(self._points[k].T)
            transposed.append(tp)
            inner: Interpolation2D
            # C++ parity: hpp:1227 — the threshold is the literal ``k <= 4``,
            # not ``k < nParams``. The header calls this out at hpp:1011-1017:
            # for a 4-parameter model the forward-rate metadata layer (index 4)
            # also gets BackwardflatLinear, while for a 5-parameter model the
            # forward-rate layer (index 5) gets Bilinear.
            if k <= 4 and self._backward_flat:
                inner = BackwardflatLinearInterpolation(times, lengths, tp)
            else:
                inner = BilinearInterpolation(times, lengths, tp)
            # C++ parity: hpp:1239-1241.
            flat = FlatExtrapolator2D(inner)
            flat.enable_extrapolation()
            interpolators.append(flat)
        self._transposed_points = transposed
        self._interpolators = interpolators

    def transposed_points(self) -> list[Matrix]:
        """The mirrored, transposed layers the interpolations are built on.

        # C++ parity: ``Cube::transposedPoints_`` (hpp:177) — a ``mutable``
        # member with no accessor. Exposed here because it is only ever
        # filled by :meth:`update_interpolators`, and a test that reads it
        # is a test that the transpose actually happened.
        """
        return [p.copy() for p in self._transposed_points]

    def browse(self) -> Matrix:
        """Flatten the cube to a ``(n_swap_lengths * n_option_times) x (n_layers + 2)`` matrix.

        # C++ parity: ``Cube::browse`` (hpp:1245-1256).

        Row ``i * n_option_times + j`` carries ``swap_lengths[i]`` in
        column 0, ``option_times[j]`` in column 1, and
        ``points_[k][j][i]`` in column ``2 + k``. Note the row-major order
        is over SWAP LENGTHS first.
        """
        n_opt = len(self._option_times)
        n_swap = len(self._swap_lengths)
        result: Matrix = np.zeros((n_swap * n_opt, self._n_layers + 2), dtype=np.float64)
        for i in range(n_swap):
            for j in range(n_opt):
                row = i * n_opt + j
                result[row, 0] = self._swap_lengths[i]
                result[row, 1] = self._option_times[j]
                for k in range(self._n_layers):
                    result[row, 2 + k] = self._points[k][j, i]
        return result


def _binary_search(values: Sequence[float], x: float) -> bool:
    """``std::binary_search`` over a sorted sequence."""
    i = bisect_left(values, x)
    return i < len(values) and values[i] == x


# =====================================================================
#                           PrivateObserver
# =====================================================================


class PrivateObserver:
    """Observer that re-seeds the guess cube when a guess Quote moves.

    # C++ parity: ``XabrSwaptionVolatilityCube<Model>::PrivateObserver``
    # (sabrswaptionvolatilitycube.hpp:268-279).

    The cube registers one of these with every parameter-guess Quote
    (``registerWithParametersGuess``, hpp:341-347) rather than registering
    itself, because the reaction is not the plain "invalidate" that a
    vol-spread move triggers: the guess cube has to be rebuilt from the
    new quote values FIRST, and only then is the calculation invalidated.

    C++ holds the cube by raw pointer — non-owning, because the cube owns
    the observer. This port holds a :class:`weakref.ref` for the same
    reason: an owning back-reference would make cube and observer an
    uncollectable cycle.
    """

    __slots__ = ("__weakref__", "_v")

    def __init__(self, v: XabrSwaptionVolatilityCube) -> None:
        self._v: weakref.ReferenceType[XabrSwaptionVolatilityCube] = weakref.ref(v)

    def update(self) -> None:
        """# C++ parity: ``PrivateObserver::update`` (hpp:272-275)."""
        cube = self._v()
        if cube is None:
            # The cube is gone; C++ cannot reach this state because the
            # observer dies with the cube that owns it.
            return
        cube.set_parameter_guess()
        cube.update()


# Initial-guess shapes. Each cell is either the parameter tuple itself or
# the Quotes carrying it; C++ only accepts ``Handle<Quote>``.
_GuessCell = Sequence[float] | Sequence[Quote]
_XabrGuess = Sequence[Sequence[_GuessCell]]


class XabrSwaptionVolatilityCube(SwaptionVolatilityCube):
    """xabr-style swaption volatility cube, model_kind-dispatched.

    Args:
        model_kind: which xabr model to use (SABR, ZABR or NOARB_SABR).
        atm_vol_structure / option_tenors / swap_tenors / strike_spreads
            / vol_spreads / swap_index_base / short_swap_index_base /
            vega_weighted_smile_fit: same as
            :class:`SwaptionVolatilityCube`.
        initial_guess: optional outer list shape
            ``n_option_tenors x n_swap_tenors``, each cell a sequence of
            ``n_params`` initial parameters — either plain floats or
            :class:`Quote` objects. Quotes are observed: moving one
            re-seeds the guess cube through :class:`PrivateObserver` and
            invalidates the fit. Plain floats are wrapped in
            :class:`SimpleQuote`, so they are observable too but nothing
            else holds a reference with which to move them.
            If ``None``, no guess cube is built and each cell falls back
            to the underlying interpolation's own default initial guess
            — a PQuantLib extension; C++ requires ``parametersGuess``.
        is_parameter_fixed: per-mode parameter-fix mask shared across
            grid cells (4 entries for SABR / NOARB_SABR, 5 for ZABR).
        backward_flat: C++ ``backwardFlat`` — use backward-flat-in-option-time
            interpolation for cube layers 0..4 instead of bilinear.
        cutoff_strike: C++ ``cutoffStrike`` — a shifted strike below this
            is dropped from the calibration slice (hpp:442).
        is_atm_calibrated: calibrate a second time on the pillars of the ATM
            structure together with those of the cube, so that the smiles return
            its volatilities. The smile sections then use this calibration.
        single_pass_calibration: calibrate only once, on the pillars of the ATM
            structure together with those of the cube, with spreads interpolated
            from the quoted ones. With ``is_atm_calibrated`` too, alpha is then
            solved for, so that the smiles return the volatilities at the money
            to the accuracy of the solver.
        end_criteria / optimization_method / error_accept / use_max_error /
            max_guesses: passed on to the interpolation of each cell.
            ``error_accept`` is ``max_error_tolerance / 5`` by default.
        max_error_tolerance: largest error of a cell, by default 0.01, or 0.0015
            if the fit is vega weighted. The calibration fails above it, and also
            when a cell runs out of iterations.
        zabr_evaluation: ZABR evaluation mode. Ignored unless
            ``model_kind == XabrModelKind.ZABR``.
    """

    def __init__(
        self,
        *,
        model_kind: XabrModelKind,
        atm_vol_structure: SwaptionVolatilityStructure,
        option_tenors: Sequence[Period],
        swap_tenors: Sequence[Period],
        strike_spreads: Sequence[float],
        vol_spreads: Sequence[Sequence[Quote]],
        swap_index_base: SwapIndex | AtmSwapIndexProtocol,
        short_swap_index_base: SwapIndex | AtmSwapIndexProtocol,
        vega_weighted_smile_fit: bool = False,
        initial_guess: _XabrGuess | None = None,
        is_parameter_fixed: Sequence[bool] = (False, False, False, False),
        is_atm_calibrated: bool = False,
        end_criteria: EndCriteria | None = None,
        max_error_tolerance: float | None = None,
        optimization_method: OptimizationMethod | None = None,
        error_accept: float | None = None,
        use_max_error: bool = False,
        max_guesses: int = 50,
        backward_flat: bool = False,
        cutoff_strike: float = 0.0001,
        single_pass_calibration: bool = False,
        zabr_evaluation: ZabrEvaluation = ZabrEvaluation.ShortMaturityLognormal,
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
        self._model_kind: XabrModelKind = model_kind
        n_expected = _n_params_for(model_kind)
        qassert.require(
            model_kind == XabrModelKind.ZABR or len(is_parameter_fixed) >= n_expected,
            f"SABR model requires {n_expected} fixed flags, but {len(is_parameter_fixed)} provided",
        )
        self._n_params: int = n_expected
        self._is_param_fixed: tuple[bool, ...] = tuple(is_parameter_fixed)
        self._zabr_evaluation: ZabrEvaluation = zabr_evaluation
        self._backward_flat: bool = backward_flat
        self._cutoff_strike: float = cutoff_strike

        self._is_atm_calibrated: bool = is_atm_calibrated
        self._single_pass_calibration: bool = single_pass_calibration
        self._end_criteria: EndCriteria | None = end_criteria
        if max_error_tolerance is None:
            max_error_tolerance = _VEGA_WEIGHTED_TOLERANCE if vega_weighted_smile_fit else _TOLERANCE
        self._max_error_tolerance: float = max_error_tolerance
        self._optimization_method: OptimizationMethod | None = optimization_method
        self._error_accept: float = (
            max_error_tolerance / 5.0 if error_accept is None else error_accept
        )
        self._use_max_error: bool = use_max_error
        self._max_guesses: int = max_guesses
        # C++ parity: ``volatilityType_`` keeps the type that the structure has now.
        self._volatility_type: VolatilityType = atm_vol_structure.volatility_type()

        # C++ parity: ``parametersGuessQuotes_`` (hpp:254) is a FLAT
        # ``[j*nSwapTenors + k]`` list of per-cell parameter Quote vectors.
        self._parameters_guess_quotes: list[list[Quote]] | None = (
            None if initial_guess is None else self._normalise_guess(initial_guess)
        )
        self._parameters_guess: Cube | None = None

        self._market_vol_cube: Cube | None = None
        self._vol_cube_atm_calibrated: Cube | None = None
        self._sparse_parameters: Cube | None = None
        self._dense_parameters: Cube | None = None
        self._sparse_smiles: list[list[SmileSection]] = []

        # C++ parity: hpp:336-338 — the observer is created, registered with
        # every guess quote, and the guess cube seeded, all in the ctor.
        self._private_observer: PrivateObserver = PrivateObserver(self)
        self._register_with_parameters_guess()
        self.set_parameter_guess()

    # --- guess plumbing ----------------------------------------------------

    def _normalise_guess(self, initial_guess: _XabrGuess) -> list[list[Quote]]:
        """Flatten a ``[j][k]`` guess grid into C++'s ``[j*nSwap + k]`` layout."""
        n_opt = len(self._option_tenors)
        n_swap = len(self._swap_tenors)
        qassert.require(
            len(initial_guess) == n_opt,
            f"initial_guess has {len(initial_guess)} rows; expected {n_opt}",
        )
        flat: list[list[Quote]] = []
        for j in range(n_opt):
            row = initial_guess[j]
            qassert.require(
                len(row) == n_swap,
                f"initial_guess row {j} has {len(row)} cells; expected {n_swap}",
            )
            for k in range(n_swap):
                cell = row[k]
                if len(cell) != self._n_params:
                    raise LibraryException(
                        f"{self._model_kind.name} cube expects a "
                        f"{self._n_params}-tuple guess at cell ({j},{k}); "
                        f"got length {len(cell)}"
                    )
                quotes: list[Quote] = [
                    p if isinstance(p, Quote) else SimpleQuote(float(p)) for p in cell
                ]
                flat.append(quotes)
        return flat

    def _register_with_parameters_guess(self) -> None:
        """# C++ parity: ``registerWithParametersGuess`` (hpp:341-347)."""
        if self._parameters_guess_quotes is None:
            return
        n_opt = len(self._option_tenors)
        n_swap = len(self._swap_tenors)
        for i in range(self._n_params):
            for j in range(n_opt):
                for k in range(n_swap):
                    self._parameters_guess_quotes[j * n_swap + k][i].register_with(
                        self._private_observer
                    )

    def set_parameter_guess(self) -> None:
        """Rebuild the guess :class:`Cube` from the guess Quotes.

        # C++ parity: ``setParameterGuess`` (hpp:349-364). Called from the
        # constructor and from :class:`PrivateObserver` on every guess-quote
        # move. A no-op when the cube was built without an ``initial_guess``.
        """
        if self._parameters_guess_quotes is None:
            self._parameters_guess = None
            return
        n_opt = len(self._option_tenors)
        n_swap = len(self._swap_tenors)
        guess = Cube(
            self._option_dates,
            self._swap_tenors,
            self._option_times,
            self._swap_lengths,
            self._n_params,
            True,
            self._backward_flat,
        )
        for i in range(self._n_params):
            for j in range(n_opt):
                for k in range(n_swap):
                    guess.set_element(
                        i, j, k, self._parameters_guess_quotes[j * n_swap + k][i].value()
                    )
        guess.update_interpolators()
        self._parameters_guess = guess

    # --- LazyObject interface ----------------------------------------------

    def _required_number_of_strikes(self) -> int:
        return 1

    def _perform_calculations(self) -> None:
        """# C++ parity: ``performCalculations`` (hpp:387-425)."""
        super()._perform_calculations()
        n_swap = len(self._swap_tenors)
        n_strikes = len(self._strike_spreads)
        market = Cube(
            self._option_dates,
            self._swap_tenors,
            self._option_times,
            self._swap_lengths,
            n_strikes,
        )
        for j, option_date in enumerate(self._option_dates):
            for k, swap_tenor in enumerate(self._swap_tenors):
                atm_forward = self.atm_strike(option_date, swap_tenor)
                atm_vol = self._atm_vol.volatility(option_date, swap_tenor, atm_forward)
                for i in range(n_strikes):
                    market.set_element(
                        i, j, k, atm_vol + self._vol_spreads[j * n_swap + k][i].value()
                    )
        market.update_interpolators()
        self._market_vol_cube = market
        if not self._single_pass_calibration:
            self._sparse_parameters = self._xabr_calibration(market)
        self._calibrate_to_the_money(market)

    def _calibrate_to_the_money(self, market: Cube) -> None:
        self._vol_cube_atm_calibrated = market.copy()
        if self._single_pass_calibration or self._is_atm_calibrated:
            self._fill_volatility_cube()
            self._dense_parameters = self._xabr_calibration(self._vol_cube_atm_calibrated)
        if self._single_pass_calibration:
            self._sparse_parameters = self._dense_parameters

    # --- calibration -------------------------------------------------------

    def _xabr_calibration(self, market_vol_cube: Cube) -> Cube:
        """Fit one xabr slice per grid cell into a fresh parameter :class:`Cube`.

        # C++ parity: ``sabrCalibration`` (hpp:488-629). The returned cube
        # has ``n_params + 4`` layers: the model parameters, then forwards,
        # rms errors, max errors and the end-criteria code.
        """
        option_times = market_vol_cube.option_times()
        swap_lengths = market_vol_cube.swap_lengths()
        n_layers = self._n_params + 4
        layers = [
            np.zeros((len(option_times), len(swap_lengths)), dtype=np.float64)
            for _ in range(n_layers)
        ]
        for j in range(len(option_times)):
            for k in range(len(swap_lengths)):
                point, errors = self._calibrate_cell(market_vol_cube, j, k)
                self._check_global_calibration(market_vol_cube, j, k, point, errors)
                for layer, x in zip(layers, point, strict=True):
                    layer[j, k] = x

        cube = Cube(
            market_vol_cube.option_dates(),
            market_vol_cube.swap_tenors(),
            option_times,
            swap_lengths,
            n_layers,
            True,
            self._backward_flat,
        )
        for i, layer in enumerate(layers):
            cube.set_layer(i, layer)
        cube.update_interpolators()
        return cube

    def xabr_calibration_section(
        self, market_vol_cube: Cube, parameters_cube: Cube, swap_tenor: Period
    ) -> None:
        """Fit the cells of one swap tenor and store them in ``parameters_cube``.

        # C++ parity: ``sabrCalibrationSection`` (hpp:631-755).
        """
        swap_tenors = market_vol_cube.swap_tenors()
        qassert.require(swap_tenor in swap_tenors, "swap tenor not found")
        k = swap_tenors.index(swap_tenor)
        for j, option_time in enumerate(market_vol_cube.option_times()):
            point, errors = self._calibrate_cell(market_vol_cube, j, k)
            self._check_section_calibration(market_vol_cube, j, k, point, errors)
            parameters_cube.set_point(
                market_vol_cube.option_dates()[j],
                swap_tenors[k],
                option_time,
                market_vol_cube.swap_lengths()[k],
                point,
            )
            parameters_cube.update_interpolators()

    def _calibrate_cell(
        self, market_vol_cube: Cube, j: int, k: int
    ) -> tuple[list[float], tuple[float, float]]:
        """The parameters of a cell, its forward, both errors and the end criterion.

        The second result are the errors of the calibration itself. They differ from the first ones if alpha
        was changed after it, and are those that the tolerance is for.
        """
        option_time = market_vol_cube.option_times()[j]
        swap_length = market_vol_cube.swap_lengths()[k]
        option_date = market_vol_cube.option_dates()[j]
        swap_tenor = market_vol_cube.swap_tenors()[k]
        atm_forward = self.atm_strike(option_date, swap_tenor)
        shift = self._atm_vol.shift(option_time, swap_length)
        strikes: list[float] = []
        volatilities: list[float] = []
        for spread, layer in zip(self._strike_spreads, market_vol_cube.points(), strict=True):
            strike = atm_forward + spread
            if strike + shift >= self._cutoff_strike:
                strikes.append(strike)
                volatilities.append(float(layer[j, k]))
        guess = (
            None
            if self._parameters_guess is None
            else self._parameters_guess(option_time, swap_length)
        )
        interpolation, parameters = self._create_interpolation(
            guess, strikes, volatilities, option_time, atm_forward, shift
        )
        errors = calibration_errors = (interpolation.rms_error(), interpolation.max_error())
        if self._single_pass_calibration and self._is_atm_calibrated:
            atm_vol = self._atm_vol.volatility(option_date, swap_tenor, atm_forward, True)
            alpha = self._calibrated_atm_alpha(option_time, atm_forward, atm_vol, parameters, shift)
            parameters = (alpha, *parameters[1:])
            smile = self._create_smile_section(option_time, atm_forward, parameters, shift)
            errors = _smile_errors(smile, strikes, volatilities, interpolation.interpolation_weights())
        point = [*parameters, atm_forward, *errors, float(interpolation.end_criteria())]
        return point, calibration_errors

    def _calibrated_atm_alpha(
        self,
        option_time: float,
        forward: float,
        atm_vol: float,
        parameters: tuple[float, ...],
        shift: float,
    ) -> float:
        """The alpha with which the smile has the volatility ``atm_vol`` at the money.

        # C++ parity: ``calibratedAtmAlpha`` (hpp:442-463).
        """

        def atm_error(alpha: float) -> float:
            smile = self._create_smile_section(option_time, forward, (alpha, *parameters[1:]), shift)
            return smile.volatility(forward) - atm_vol

        solver = Brent()
        solver.set_lower_bound(QL_EPSILON)
        guess = parameters[0]
        return solver.solve(atm_error, 1.0e-12, guess, max(0.1 * guess, 1.0e-6))

    def _check_global_calibration(
        self, market_vol_cube: Cube, j: int, k: int, point: list[float], errors: tuple[float, float]
    ) -> None:
        n = self._n_params
        rms_error, max_error = errors
        end_criteria = point[-1]
        gamma = f"\n   gamma = {point[4]:f}" if n >= 5 else ""
        cell = (
            f"option maturity = {market_vol_cube.option_dates()[j]}, \n"
            f"swap tenor = {market_vol_cube.swap_tenors()[k]}, \n"
            f"rms error = {rate(rms_error)}, \n"
            f"max error = {rate(max_error)}, \n"
            f"   alpha = {point[0]:g}\n   beta = {point[1]:g}\n"
            f"   nu = {point[2]:g}\n   rho = {point[3]:g}{gamma}\n"
        )
        qassert.require(
            end_criteria != Type.MaxIterations,
            f"global swaptions calibration failed: MaxIterations reached: \n{cell}",
        )
        qassert.require(
            (max_error if self._use_max_error else rms_error) < self._max_error_tolerance,
            "global swaptions calibration failed: error tolerance exceeded: \n"
            f"using {'maxError' if self._use_max_error else 'rmsError'} "
            f"tolerance {self._max_error_tolerance:g}, \n{cell}",
        )

    def _check_section_calibration(
        self, market_vol_cube: Cube, j: int, k: int, point: list[float], errors: tuple[float, float]
    ) -> None:
        n = self._n_params
        rms_error, max_error = errors
        end_criteria = point[-1]
        cell = (
            "section calibration failed: "
            f"option tenor {market_vol_cube.option_dates()[j]}, "
            f"swap tenor {market_vol_cube.swap_tenors()[k]}"
        )
        gamma = f", gamma {point[4]:f}" if n >= 5 else ""
        parameters = (
            f", alpha {point[0]:g}, beta {point[1]:g}, nu {point[2]:g}, rho {point[3]:g}{gamma}"
        )
        iterations = "" if self._end_criteria is None else f" ({self._end_criteria.max_iterations})"
        qassert.require(
            end_criteria != Type.MaxIterations,
            f"{cell}: max iteration{iterations}{parameters}, "
            f"max error {max_error:g}, error {rms_error:g}",
        )
        if self._use_max_error:
            shown = (f": max error {max_error:g}", f", error {rms_error:g}")
        else:
            shown = (f": error {rms_error:g}", f", max error {max_error:g}")
        qassert.require(
            (max_error if self._use_max_error else rms_error) < self._max_error_tolerance,
            f"{cell}{shown[0]}{parameters}{shown[1]}",
        )

    def _create_interpolation(
        self,
        guess: Sequence[float] | None,
        strikes: list[float],
        volatilities: list[float],
        option_time: float,
        forward: float,
        shift: float,
    ) -> tuple[XabrInterpolation, tuple[float, ...]]:
        """The calibrated interpolation of the model and its parameters.

        # C++ parity: ``XabrModelTraits<Model>::createInterpolation``.
        """
        qassert.require(
            len(self._is_param_fixed) >= self._n_params,
            f"ZABR model requires {self._n_params} fixed flags, but {len(self._is_param_fixed)} provided",
        )
        names = ("alpha", "beta", "nu", "rho", "gamma")[: self._n_params]
        arguments: dict[str, Any] = {
            f"{name}_is_fixed": fixed
            for name, fixed in zip(names, self._is_param_fixed, strict=False)
        }
        if guess is not None:
            arguments.update(zip(names, guess, strict=True))
        arguments.update(
            vega_weighted=self._vega_weighted_smile_fit,
            end_criteria=self._end_criteria,
            optimization_method=self._optimization_method,
            error_accept=self._error_accept,
            use_max_error=self._use_max_error,
            max_guesses=self._max_guesses,
        )
        slice_ = (strikes, volatilities, option_time, forward)
        if self._model_kind == XabrModelKind.ZABR:
            zabr = ZabrInterpolation(*slice_, **arguments, evaluation=self._zabr_evaluation)
            return zabr, (zabr.alpha(), zabr.beta(), zabr.nu(), zabr.rho(), zabr.gamma())
        if self._model_kind == XabrModelKind.NOARB_SABR:
            # Imported late because the model reads a large table.
            from pquantlib.experimental.volatility.no_arb_sabr_interpolation import (  # noqa: PLC0415
                NoArbSabrInterpolation,
            )

            no_arb = NoArbSabrInterpolation(*slice_, **arguments, shift=shift)
            return no_arb, (no_arb.alpha(), no_arb.beta(), no_arb.nu(), no_arb.rho())
        sabr = SabrInterpolation(
            *slice_, **arguments, shift=shift, volatility_type=self._volatility_type
        )
        return sabr, (sabr.alpha(), sabr.beta(), sabr.nu(), sabr.rho())

    # --- calibration to the volatilities at the money ----------------------

    def _fill_volatility_cube(self) -> None:
        """Add the pillars of the ATM structure to the volatilities of the cube.

        # C++ parity: ``fillVolatilityCube`` (hpp:757-833). In a single pass the spreads come from the quotes
        # (``marketSpreads``), otherwise from the smiles of the first calibration.
        """
        atm = self._atm_vol
        cube = self._vol_cube_atm_calibrated
        assert cube is not None
        if not isinstance(atm, SwaptionVolatilityDiscrete):
            raise LibraryException(
                "isAtmCalibrated requires an ATM volatility structure derived from SwaptionVolatilityDiscrete "
                "(e.g. SwaptionVolatilityMatrix), but the provided atmVolStructure is not"
            )
        option_times = cube.option_times()
        swap_lengths = cube.swap_lengths()
        all_option_times = sorted({*atm.option_times(), *option_times})
        all_swap_lengths = sorted({*atm.swap_lengths(), *swap_lengths})
        all_option_dates = sorted({*atm.option_dates(), *cube.option_dates()})
        all_swap_tenors = sorted({*atm.swap_tenors(), *cube.swap_tenors()})

        if not self._single_pass_calibration:
            self._create_sparse_smiles()
        for j, option_time in enumerate(all_option_times):
            for k, swap_length in enumerate(all_swap_lengths):
                if option_time in option_times and swap_length in swap_lengths:
                    continue
                option_date = all_option_dates[j]
                swap_tenor = all_swap_tenors[k]
                atm_forward = self.atm_strike(option_date, swap_tenor)
                atm_vol = atm.volatility(option_date, swap_tenor, atm_forward)
                spreads = self._spread_vol_interpolation(option_date, swap_tenor)
                cube.set_point(
                    option_date, swap_tenor, option_time, swap_length, [atm_vol + x for x in spreads]
                )
        cube.update_interpolators()

    def _create_sparse_smiles(self) -> None:
        """# C++ parity: ``createSparseSmiles`` (hpp:836-851)."""
        # In C++ the first smile calculates a cube whose quotes have changed; the rest see the result.
        self.calculate()
        sparse = self._sparse_parameters
        assert sparse is not None
        self._sparse_smiles = [
            [self._smile_section_from_cube(t, s, sparse) for s in sparse.swap_lengths()]
            for t in sparse.option_times()
        ]

    def _spread_vol_interpolation(self, option_date: Date, swap_tenor: Period) -> list[float]:
        """Spreads over the volatility at the money, from the four corners of the cell around the point.

        # C++ parity: ``spreadVolInterpolation`` (hpp:853-1012). At the corners the strikes have the same
        # moneyness: the distance to the forward for normal volatilities, the ratio to it otherwise. The
        # spreads of the smiles contain the errors of the four fits at the money.
        """
        single_pass = self._single_pass_calibration
        source = self._market_vol_cube if single_pass else self._sparse_parameters
        assert source is not None
        option_time = self.time_from_reference(option_date)
        swap_length = self.swap_length(swap_tenor)
        i0 = max(bisect_left(source.option_times(), option_time) - 1, 0)
        j0 = max(bisect_left(source.swap_lengths(), swap_length) - 1, 0)
        if single_pass:
            qassert.require(
                i0 + 1 < len(source.option_times()),
                f"cannot interpolate market spreads at option time {option_time:g}",
            )
            qassert.require(
                j0 + 1 < len(source.swap_lengths()),
                f"cannot interpolate market spreads at swap length {swap_length:g}",
            )
        else:
            qassert.require(
                i0 + 1 < len(self._sparse_smiles),
                "optionTimesPreviousIndex+1 >= sparseSmiles_.size()",
            )
            qassert.require(
                j0 + 1 < len(self._sparse_smiles[0]),
                "swapLengthsPreviousIndex+1 >= sparseSmiles_[0].size()",
            )
        dates = source.option_dates()[i0 : i0 + 2]
        tenors = source.swap_tenors()[j0 : j0 + 2]
        times = source.option_times()[i0 : i0 + 2]
        lengths = source.swap_lengths()[j0 : j0 + 2]

        atm_forward = self.atm_strike(option_date, swap_tenor)
        shift = self._atm_vol.shift(option_time, swap_length)
        forwards = [[self.atm_strike(d, p) for p in tenors] for d in dates]
        shifts = [[self._atm_vol.shift(t, s) for s in lengths] for t in times]
        spread_at = (
            self._quoted_spreads(i0, j0, forwards)
            if single_pass
            else self._spreads_of_smiles(i0, j0, dates, tenors, forwards)
        )

        result: list[float] = []
        for spread in self._strike_spreads:
            strike = max(atm_forward + spread, self._cutoff_strike - shift)
            moneyness = (atm_forward + shift) / (strike + shift)
            spread_vols: Matrix = np.zeros((2, 2), dtype=np.float64)
            for i in range(2):
                for j in range(2):
                    if self._volatility_type == VolatilityType.Normal:
                        k = forwards[i][j] + strike - atm_forward
                    else:
                        k = (forwards[i][j] + shifts[i][j]) / moneyness - shifts[i][j]
                    spread_vols[i, j] = spread_at[i][j](k)
            local = Cube(dates, tenors, times, lengths, 1)
            local.set_layer(0, spread_vols)
            local.update_interpolators()
            result.append(local(option_time, swap_length)[0])
        return result

    def _spreads_of_smiles(
        self,
        i0: int,
        j0: int,
        dates: Sequence[Date],
        tenors: Sequence[Period],
        forwards: Sequence[Sequence[float]],
    ) -> list[list[Callable[[float], float]]]:
        """Volatility of each smile less the one at the money, as functions of the strike."""

        def corner(i: int, j: int) -> Callable[[float], float]:
            smile = self._sparse_smiles[i0 + i][j0 + j]
            atm_vol = self._atm_vol.volatility(dates[i], tenors[j], forwards[i][j])
            return lambda strike: smile.volatility(strike) - atm_vol

        return [[corner(i, j) for j in range(2)] for i in range(2)]

    def _quoted_spreads(
        self, i0: int, j0: int, forwards: Sequence[Sequence[float]]
    ) -> list[list[Callable[[float], float]]]:
        """The quoted spreads at each corner, as functions of the strike."""

        def corner(i: int, j: int) -> Callable[[float], float]:
            quotes = self._vol_spreads[(i0 + i) * len(self._swap_tenors) + j0 + j]
            values = [q.value() for q in quotes]
            if len(values) == 1:
                return lambda strike: values[0]
            line = LinearInterpolation(
                np.array(self._strike_spreads, dtype=np.float64), np.array(values, dtype=np.float64)
            )
            return lambda strike: line(strike - forwards[i][j], allow_extrapolation=True)

        return [[corner(i, j) for j in range(2)] for i in range(2)]

    # --- recalibration -----------------------------------------------------

    def recalibration(self, beta: float | Sequence[float], swap_tenor: Period) -> None:
        """Calibrate one swap tenor again, starting from other values of ``beta``.

        # C++ parity: the first two overloads of ``recalibration`` (hpp:1060-1107).

        Args:
            beta: one value, or one for each option tenor.
            swap_tenor: a swap tenor of the cube.
        """
        self.calculate()
        n_opt = len(self._option_tenors)
        betas = [float(beta)] * n_opt if isinstance(beta, int | float) else list(beta)
        qassert.require(
            len(betas) == n_opt,
            f"beta size ({len(betas)}) must be equal to number of option tenors ({n_opt})",
        )
        market = self._market_vol_cube
        assert market is not None
        qassert.require(swap_tenor in market.swap_tenors(), f"swap tenor ({swap_tenor}) not found")
        guess = self._parameters_guess
        if guess is None:
            raise LibraryException("a cube without initial guess cannot take other values of beta")
        k = market.swap_tenors().index(swap_tenor)
        for i, b in enumerate(betas):
            guess.set_element(1, i, k, b)
        guess.update_interpolators()
        self._vol_cube_atm_calibrated = market.copy()
        if not self._single_pass_calibration:
            assert self._sparse_parameters is not None
            self.xabr_calibration_section(market, self._sparse_parameters, swap_tenor)
        if self._single_pass_calibration or self._is_atm_calibrated:
            # in a single pass these are the sparse parameters too
            assert self._dense_parameters is not None
            self._fill_volatility_cube()
            self.xabr_calibration_section(
                self._vol_cube_atm_calibrated, self._dense_parameters, swap_tenor
            )
        self.notify_observers()

    def recalibration_from_tenors(
        self, option_tenors: Sequence[Period], beta: Sequence[float], swap_tenor: Period
    ) -> None:
        """Calibrate one swap tenor again with ``beta`` interpolated between option tenors.

        # C++ parity: the overload of ``recalibration`` with ``swapLengths``
        # (hpp:1109-1141), which are option tenors in spite of their name.
        """
        qassert.require(
            len(beta) == len(option_tenors),
            f"beta size ({len(beta)}) must be equal to number of swap lengths "
            f"({len(option_tenors)})",
        )
        times = [self.time_from_reference(self.option_date_from_tenor(p)) for p in option_tenors]
        interpolation = LinearInterpolation(
            np.array(times, dtype=np.float64), np.array(beta, dtype=np.float64)
        )
        self.recalibration(
            [interpolation(min(max(t, times[0]), times[-1])) for t in self._option_times],
            swap_tenor,
        )

    def update_after_recalibration(self) -> None:
        """# C++ parity: ``updateAfterRecalibration`` (hpp:427-440)."""
        assert self._market_vol_cube is not None
        self._calibrate_to_the_money(self._market_vol_cube)
        self.notify_observers()

    # --- inspectors --------------------------------------------------------

    def model_kind(self) -> XabrModelKind:
        return self._model_kind

    def zabr_evaluation(self) -> ZabrEvaluation:
        return self._zabr_evaluation

    def n_params(self) -> int:
        """``XabrModelTraits<Model>::nParams`` for this cube's model."""
        return self._n_params

    def backward_flat(self) -> bool:
        """The C++ ``backwardFlat_`` constructor flag (hpp:264)."""
        return self._backward_flat

    def cutoff_strike(self) -> float:
        """The C++ ``cutoffStrike_`` constructor flag (hpp:265)."""
        return self._cutoff_strike

    def parameters_guess(self) -> Cube | None:
        """The guess :class:`Cube`, or ``None`` when built without one.

        # C++ parity: ``parametersGuess_`` (hpp:255) — private, no accessor.
        """
        return self._parameters_guess

    def sparse_parameters(self) -> Cube:
        """The fitted parameter :class:`Cube`.

        # C++ parity: ``sparseParameters_`` (hpp:250) — private, reachable
        # in C++ only through ``sparseSabrParameters()``.
        """
        self.calculate()
        assert self._sparse_parameters is not None
        return self._sparse_parameters

    def sparse_xabr_parameters(self) -> Matrix:
        """``sparseParameters_.browse()``.

        # C++ parity: ``sparseSabrParameters`` (hpp:886-889).
        """
        return self.sparse_parameters().browse()

    def dense_xabr_parameters(self) -> Matrix:
        """The parameters on the pillars of the ATM structure too, empty without such a calibration.

        # C++ parity: ``denseSabrParameters`` (hpp:891-894).
        """
        self.calculate()
        if self._dense_parameters is None:
            return np.zeros((0, self._n_params + 6), dtype=np.float64)
        return self._dense_parameters.browse()

    def vol_cube_atm_calibrated(self) -> Matrix:
        """The volatilities on the pillars of the cube and, if asked for, of the ATM structure.

        # C++ parity: ``volCubeAtmCalibrated`` (hpp:901-904).
        """
        self.calculate()
        assert self._vol_cube_atm_calibrated is not None
        return self._vol_cube_atm_calibrated.browse()

    def market_vol_cube(self, i: int | None = None) -> Matrix:
        """Layer ``i`` of the market vol cube, or its ``browse()`` when ``i`` is None.

        # C++ parity: ``marketVolCube(Size i)`` (hpp:215-217) and
        # ``marketVolCube()`` (hpp:896-899).
        """
        self.calculate()
        assert self._market_vol_cube is not None
        if i is None:
            return self._market_vol_cube.browse()
        return self._market_vol_cube.points()[i]

    def xabr_parameters(self, j: int, k: int) -> tuple[float, ...]:
        """Return the fitted parameter tuple at grid cell ``(j, k)``.

        Returns a 4-tuple ``(alpha, beta, nu, rho)`` in SABR / NOARB_SABR
        mode and a 5-tuple ``(alpha, beta, nu, rho, gamma)`` in ZABR mode.
        """
        points = self.sparse_parameters().points()
        return tuple(float(points[p][j, k]) for p in range(self._n_params))

    def fitted_forward(self, j: int, k: int) -> float:
        """Return the ATM forward at grid cell ``(j, k)``.

        # C++ parity: layer ``Traits::nParams`` of the parameter cube
        # (hpp:528).
        """
        return float(self.sparse_parameters().points()[self._n_params][j, k])

    # --- smile section -----------------------------------------------------

    def _smile_section_from_cube(
        self, option_time: float, swap_length: float, parameters_cube: Cube
    ) -> SmileSection:
        """Build the smile section from a parameter cube evaluated at ``(t, s)``.

        # C++ parity: ``XabrSwaptionVolatilityCube::smileSection(Time, Time,
        # const Cube&)`` (hpp:1014-1029).
        """
        self.calculate()
        all_parameters = parameters_cube(option_time, swap_length)
        # C++ parity: hpp:1022 — the forward lives at index ``Traits::nParams``.
        forward = all_parameters[self._n_params]
        shift = self._atm_vol.shift(option_time, swap_length)
        return self._create_smile_section(option_time, forward, all_parameters[: self._n_params], shift)

    def _create_smile_section(
        self, option_time: float, forward: float, model_params: Sequence[float], shift: float
    ) -> SmileSection:
        """# C++ parity: ``XabrModelTraits<Model>::createSmileSection``."""
        if self._model_kind == XabrModelKind.ZABR:
            alpha, beta, nu, rho, gamma = model_params
            qassert.require(
                close(shift, 0.0),
                "ZABR model does not support shifted volatilities; "
                f"shift = {shift:g} was provided",
            )
            # C++ ignores the volatility type of the ATM structure here.
            return ZabrSmileSection(
                forward=forward,
                zabr_params=(alpha, beta, nu, rho, gamma),
                exercise_time=option_time,
                evaluation=self._zabr_evaluation,
            )
        alpha, beta, nu, rho = model_params
        if self._model_kind == XabrModelKind.NOARB_SABR:
            from pquantlib.experimental.volatility.no_arb_sabr_smile_section import (  # noqa: PLC0415
                NoArbSabrSmileSection,
            )

            return NoArbSabrSmileSection(
                forward=forward,
                sabr_params=(alpha, beta, nu, rho),
                exercise_time=option_time,
                volatility_type=self._volatility_type,
                shift=shift,
            )
        return SabrSmileSection(
            forward=forward,
            sabr_params=(alpha, beta, nu, rho),
            exercise_time=option_time,
            volatility_type=self._volatility_type,
            shift=shift,
        )

    def smile_section_impl(self, option_time: float, swap_length: float) -> SmileSection:
        """The smile with the parameters interpolated at ``(option_time, swap_length)``.

        # C++ parity: ``smileSectionImpl`` (hpp:1031-1038).
        """
        self.calculate()
        dense = self._is_atm_calibrated or self._single_pass_calibration
        parameters = self._dense_parameters if dense else self._sparse_parameters
        assert parameters is not None
        return self._smile_section_from_cube(option_time, swap_length, parameters)

    def recalibrate(self) -> None:
        """Calibrate every cell again, C++ ``recalculate``."""
        self.recalculate()


def _smile_errors(
    smile: SmileSection, strikes: Sequence[float], volatilities: Sequence[float], weights: Array
) -> tuple[float, float]:
    """The weighted root mean square and the largest error of a smile.

    # C++ parity: ``smileErrors`` (hpp:465-486).
    """
    squared_error = 0.0
    max_error = -QL_MAX_REAL
    for strike, volatility, weight in zip(strikes, volatilities, weights, strict=True):
        error = smile.volatility(strike) - volatility
        squared_error += error * error * float(weight)
        max_error = max(max_error, abs(error))
    n = len(strikes)
    return ieee.sqrt(n * squared_error / (1 if n == 1 else n - 1)), max_error


__all__ = ["Cube", "PrivateObserver", "XabrModelKind", "XabrSwaptionVolatilityCube"]
