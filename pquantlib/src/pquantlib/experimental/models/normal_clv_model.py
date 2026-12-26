"""NormalCLVModel — Collocating Local Volatility with a normal kernel.

# C++ parity: ql/experimental/models/normalclvmodel.{hpp,cpp}.

The Collocating Local Volatility (CLV) framework of A. Grzelak (2016,
"The CLV Framework - A Fresh Look at Efficient Pricing with Smile",
https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2747541) maps a
tractable "kernel" process onto the market-implied terminal
distribution of an underlying via a collocation polynomial. The
*normal* CLV uses an Ornstein-Uhlenbeck kernel.

For each maturity, ``collocationPointsX`` are the OU collocation nodes
(``E[X] + std[X] * x_i`` for the Gauss-Hermite abscissae ``x_i``), and
``collocationPointsY`` are the corresponding underlying values obtained
by mapping the kernel CDF through the market inverse-CDF (via
``GBSMRNDCalculator``). The mapping function ``g(t, x)`` interpolates
those collocation y-points (linearly across maturities, Lagrange across
the node dimension) so that a path of the OU kernel maps to a
distribution consistent with the market smile.

The Gauss-Hermite abscissae are ``sqrt(2)`` times the nodes of the
quadrature with the weight ``exp(-x^2)``, from the largest to the smallest.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, final

import numpy as np

from pquantlib import qassert
from pquantlib.math import ieee
from pquantlib.math.array import Array
from pquantlib.math.constants import M_SQRT2
from pquantlib.math.distributions.cumulative_normal_distribution import (
    CumulativeNormalDistribution,
)
from pquantlib.math.distributions.inverse_cumulative_normal import (
    InverseCumulativeNormal,
)
from pquantlib.math.integrals.gaussian_quadrature import GaussHermiteIntegration
from pquantlib.math.interpolations.lagrange_interpolation import LagrangeInterpolation
from pquantlib.math.interpolations.linear import LinearInterpolation
from pquantlib.methods.finitedifferences.utilities.gbsm_rnd_calculator import (
    GBSMRNDCalculator,
)
from pquantlib.patterns.lazy_object import LazyObject

if TYPE_CHECKING:
    from pquantlib.processes.generalized_black_scholes_process import (
        GeneralizedBlackScholesProcess,
    )
    from pquantlib.processes.ornstein_uhlenbeck_process import OrnsteinUhlenbeckProcess
    from pquantlib.time.date import Date

_N = CumulativeNormalDistribution()
_INV_CUM_NORMAL = InverseCumulativeNormal()


@final
class NormalCLVModel(LazyObject):
    """Normal (OU-kernel) Collocating Local Volatility model.

    # C++ parity: ``class NormalCLVModel : public LazyObject`` in
    # normalclvmodel.hpp:48-115.
    """

    __slots__ = (
        "_bs_process",
        "_g",
        "_maturity_dates",
        "_maturity_times",
        "_ou_process",
        "_rnd_calculator",
        "_sigma",
        "_x",
    )

    def __init__(
        self,
        bs_process: GeneralizedBlackScholesProcess,
        ou_process: OrnsteinUhlenbeckProcess | None,
        maturity_dates: list[Date],
        lagrange_order: int,
        p_max: float | None = None,
        p_min: float | None = None,
    ) -> None:
        # C++ parity: v1.44.1 normalclvmodel.cpp:39-61. The distribution of the underlying needs no kernel process.
        super().__init__()
        self._x: Array = M_SQRT2 * GaussHermiteIntegration(lagrange_order).x()
        if p_max is not None:
            self._sigma: float = ieee.divide(float(self._x[-1]), _INV_CUM_NORMAL(p_max))
        elif p_min is not None:
            self._sigma = ieee.divide(float(self._x[0]), _INV_CUM_NORMAL(p_min))
        else:
            self._sigma = 1.0
        self._bs_process: GeneralizedBlackScholesProcess = bs_process
        self._ou_process: OrnsteinUhlenbeckProcess | None = ou_process
        self._maturity_dates: list[Date] = list(maturity_dates)
        self._rnd_calculator: GBSMRNDCalculator = GBSMRNDCalculator(bs_process)
        self._maturity_times: list[float] = [
            bs_process.time(d) for d in maturity_dates
        ]
        for i in range(1, len(self._maturity_times)):
            qassert.require(
                self._maturity_times[i - 1] < self._maturity_times[i],
                "dates must be sorted",
            )
        bs_process.register_with(self)
        if ou_process is not None:
            ou_process.register_with(self)
        self._g: MappingFunction | None = None

    def _kernel(self) -> OrnsteinUhlenbeckProcess:
        if self._ou_process is None:
            qassert.fail("no Ornstein-Uhlenbeck process given")
        return self._ou_process

    # --- distribution passthroughs --------------------------------------

    def cdf(self, d: Date, k: float) -> float:
        # C++ parity: normalclvmodel.cpp:63-65.
        return self._rnd_calculator.cdf(k, self._bs_process.time(d))

    def inv_cdf(self, d: Date, q: float) -> float:
        # C++ parity: normalclvmodel.cpp:68-70.
        return self._rnd_calculator.invcdf(q, self._bs_process.time(d))

    # --- collocation points ---------------------------------------------

    def collocation_points_x(self, d: Date) -> Array:
        # C++ parity: normalclvmodel.cpp:72-81.
        t = self._bs_process.time(d)
        kernel = self._kernel()
        x0 = kernel.x0()
        expectation = kernel.expectation_1d(0.0, x0, t)
        std_dev = kernel.std_deviation_1d(0.0, x0, t)
        return expectation + std_dev * self._x

    def collocation_points_y(self, d: Date) -> Array:
        # C++ parity: normalclvmodel.cpp:83-92.
        s = np.empty(self._x.shape[0], dtype=np.float64)
        for i in range(s.shape[0]):
            s[i] = self.inv_cdf(d, _N(float(self._x[i]) / self._sigma))
        return s

    # --- mapping function -----------------------------------------------

    def g(self) -> MappingFunction:
        # C++ parity: normalclvmodel.cpp:95-98.
        self.calculate()
        assert self._g is not None
        return self._g

    def _perform_calculations(self) -> None:
        # C++ parity: normalclvmodel.cpp:134-136. Gather the collocation
        # y-columns here (via the model's own public methods) and hand the
        # plain data to the mapping function — keeping the helper decoupled
        # from the model's private state.
        n_nodes = self._x.shape[0]
        n_mat = len(self._maturity_dates)
        s = np.empty((n_nodes, n_mat), dtype=np.float64)
        for j in range(n_mat):
            s[:, j] = self.collocation_points_y(self._maturity_dates[j])
        self._g = MappingFunction(
            sigma=self._sigma,
            ou_process=self._kernel(),
            x=self._x,
            maturity_times=self._maturity_times,
            collocation_y=s,
        )


class MappingFunction:
    """CLV mapping function g(t, x).

    # C++ parity: ``NormalCLVModel::MappingFunction`` in
    # normalclvmodel.hpp:76-103 + normalclvmodel.cpp:100-132.

    Holds, per collocation node, a ``LinearInterpolation`` of the
    underlying collocation y-values across maturities; a single
    ``LagrangeInterpolation`` over the kernel node abscissae provides the
    polynomial mapping at a given maturity.

    C++ keeps the grid state behind ``ext::shared_ptr<InterpolationData>``
    so that the copies ``std::function`` makes when the functor is stored
    (normalclvmodel.cpp:135) all share one grid. PQuantLib's
    :class:`InterpolationData` is an ordinary object, and Python's
    reference semantics give the same sharing.
    """

    class InterpolationData:
        """Grid state for :class:`MappingFunction`.

        # C++ parity: ``NormalCLVModel::MappingFunction::InterpolationData``
        # in normalclvmodel.hpp:87-100.

        * ``s`` — the ``(nodes x maturities)`` collocation-y matrix.
        * ``interpl`` — one ``LinearInterpolation`` in t per node (row of ``s``).
        * ``x`` / ``t`` — the kernel abscissae and the maturity times.
        * ``lagrange_interpl`` — the Lagrange interpolation over ``x``
          (built as ``(x, x)``; the ordinates are supplied per call).
        """

        __slots__ = ("interpl", "lagrange_interpl", "s", "t", "x")

        def __init__(
            self,
            *,
            x: Array,
            maturity_times: list[float],
            collocation_y: Array,
        ) -> None:
            # C++ parity: normalclvmodel.hpp:88-92 — s_ is sized
            # (x_.size(), maturityDates_.size()) and lagrangeInterpl_ is
            # built over (x_, x_).
            self.s: Array = collocation_y
            self.x: Array = x
            self.t: list[float] = maturity_times
            self.lagrange_interpl: LagrangeInterpolation = LagrangeInterpolation(x, x)
            # C++ parity: normalclvmodel.cpp:110-113 — one LinearInterpolation
            # per row of s_ over the maturity times.
            t_arr = np.asarray(maturity_times, dtype=np.float64)
            self.interpl: list[LinearInterpolation] = [
                LinearInterpolation(t_arr, collocation_y[i, :])
                for i in range(x.shape[0])
            ]

    __slots__ = ("_data", "_ou_process", "_sigma", "_y")

    def __init__(
        self,
        *,
        sigma: float,
        ou_process: OrnsteinUhlenbeckProcess,
        x: Array,
        maturity_times: list[float],
        collocation_y: Array,
    ) -> None:
        # C++ parity: normalclvmodel.cpp:100-116.
        self._sigma: float = sigma
        self._ou_process: OrnsteinUhlenbeckProcess = ou_process
        self._y: Array = np.empty(x.shape[0], dtype=np.float64)
        self._data: MappingFunction.InterpolationData = (
            MappingFunction.InterpolationData(
                x=x, maturity_times=maturity_times, collocation_y=collocation_y
            )
        )

    @property
    def data(self) -> MappingFunction.InterpolationData:
        """The shared grid state (C++ ``data_``)."""
        return self._data

    def __call__(self, t: float, x: float) -> float:
        # C++ parity: v1.44.1 normalclvmodel.cpp:119-132.
        expectation, std_dev = self._prepare(t)
        r = ieee.divide(self._sigma * (x - expectation), std_dev)
        return self._data.lagrange_interpl.updated_value(self._y, r)

    def at_points(self, t: float, x: Array) -> Array:
        """``g(t, x)`` for every ``x``: the same numbers as one call for each, but faster."""
        expectation, std_dev = self._prepare(t)
        r = self._sigma * (x - expectation) / std_dev
        return self._data.lagrange_interpl.updated_values(self._y, r)

    def _prepare(self, t: float) -> tuple[float, float]:
        """Set the underlying at the nodes for ``t``; the result is mean and standard deviation of the kernel."""
        for i in range(self._y.shape[0]):
            self._y[i] = self._data.interpl[i](t, allow_extrapolation=True)
        x0 = self._ou_process.x0()
        return self._ou_process.expectation_1d(0.0, x0, t), self._ou_process.std_deviation_1d(0.0, x0, t)


__all__ = ["MappingFunction", "NormalCLVModel"]
