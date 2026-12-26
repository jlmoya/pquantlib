"""TwoFactorModel — abstract two-factor short-rate model.

# C++ parity: ql/models/shortrate/twofactormodel.{hpp,cpp} (v1.44.1).

The model describes a short-rate as a deterministic function of two
state variables ``x_t``, ``y_t`` driven by correlated 1-D processes:

* ``dx_t = mu_x(t, x_t) dt + sigma_x(t, x_t) dW^x_t``
* ``dy_t = mu_y(t, y_t) dt + sigma_y(t, y_t) dW^y_t``
* ``dW^x dW^y = rho dt``

Subclasses MUST implement ``dynamics()`` returning a
``ShortRateDynamics`` instance that wraps the two 1-D processes plus
the correlation and the ``r_t = f(t, x, y)`` mapping.

The nested classes ``ShortRateDynamics`` and ``ShortRateTree`` of C++ are
classes of this module.
"""

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING

import numpy as np

from pquantlib.math import elementwise, ieee
from pquantlib.math.array import Array
from pquantlib.methods.lattices.tree_lattice_2d import TreeLattice2D
from pquantlib.methods.lattices.trinomial_tree import TrinomialTree
from pquantlib.models.shortrate.short_rate_model import ShortRateModel
from pquantlib.processes.stochastic_process_array import StochasticProcessArray

if TYPE_CHECKING:
    from pquantlib.processes.stochastic_process_1d import StochasticProcess1D
    from pquantlib.time.time_grid import TimeGrid


class ShortRateDynamics:
    """Joint dynamics of the two state variables.

    # C++ parity: nested ``TwoFactorModel::ShortRateDynamics`` in
    # twofactormodel.hpp:72-104 (v1.42.1).

    Subclasses MUST implement ``short_rate(t, x, y)`` returning the
    short-rate as a function of time and the two state variables.

    The two 1-D processes and the correlation between their Brownian
    drivers are exposed via ``x_process`` / ``y_process`` /
    ``correlation`` accessors (matches C++ naming).
    """

    __slots__ = ("_correlation", "_x_process", "_y_process")

    def __init__(
        self,
        x_process: StochasticProcess1D,
        y_process: StochasticProcess1D,
        correlation: float,
    ) -> None:
        self._x_process: StochasticProcess1D = x_process
        self._y_process: StochasticProcess1D = y_process
        self._correlation: float = float(correlation)

    @property
    def x_process(self) -> StochasticProcess1D:
        """Risk-neutral dynamics of ``x_t``.

        # C++ parity: ``ShortRateDynamics::xProcess``.
        """
        return self._x_process

    @property
    def y_process(self) -> StochasticProcess1D:
        """Risk-neutral dynamics of ``y_t``.

        # C++ parity: ``ShortRateDynamics::yProcess``.
        """
        return self._y_process

    @property
    def correlation(self) -> float:
        """Correlation between the two Brownians.

        # C++ parity: ``ShortRateDynamics::correlation``.
        """
        return self._correlation

    @abstractmethod
    def short_rate(self, t: float, x: float, y: float) -> float:
        """Short-rate at time ``t`` given ``(x_t, y_t)``.

        # C++ parity: pure-virtual ``shortRate(Time, Real, Real)``.
        """

    def short_rates(self, t: float, x: Array, y: Array) -> Array:
        """``short_rate`` for each pair of states; dynamics that can work on arrays override it."""
        return np.array(
            [self.short_rate(t, a, b) for a, b in zip(x.tolist(), y.tolist(), strict=True)], dtype=np.float64
        )

    def process(self) -> StochasticProcessArray:
        """Joint process of the two variables.

        # C++ parity: ``ShortRateDynamics::process`` (twofactormodel.cpp:51-61).
        """
        rho = self._correlation
        return StochasticProcessArray([self._x_process, self._y_process], [[1.0, rho], [rho, 1.0]])


class ShortRateTree(TreeLattice2D):
    """Recombining two-dimensional tree discretizing the state variables.

    # C++ parity: ``TwoFactorModel::ShortRateTree`` (twofactormodel.hpp:107-130, twofactormodel.cpp:42-49).
    """

    def __init__(self, tree1: TrinomialTree, tree2: TrinomialTree, dynamics: ShortRateDynamics) -> None:
        super().__init__(tree1, tree2, dynamics.correlation)
        self._dynamics: ShortRateDynamics = dynamics

    def discount(self, i: int, index: int) -> float:
        modulo = self._tree1.size(i)
        x = self._tree1.underlying(i, index % modulo)
        y = self._tree2.underlying(i, index // modulo)
        r = self._dynamics.short_rate(self._time_grid[i], x, y)
        return ieee.exp(-r * self._time_grid.dt(i))

    def discounts(self, i: int) -> Array:
        size1, size2 = self._tree1.size(i), self._tree2.size(i)
        x = np.array([self._tree1.underlying(i, j) for j in range(size1)], dtype=np.float64)
        y = np.array([self._tree2.underlying(i, j) for j in range(size2)], dtype=np.float64)
        r = self._dynamics.short_rates(self._time_grid[i], np.tile(x, size2), np.repeat(y, size1))
        return elementwise.exp(-r * self._time_grid.dt(i))


class TwoFactorModel(ShortRateModel):
    """Abstract two-factor short-rate model.

    # C++ parity: ``class TwoFactorModel`` in
    # ql/models/shortrate/twofactormodel.hpp:37-49.
    """

    def __init__(self, n_params: int) -> None:
        # C++ parity: twofactormodel.cpp:26-27 — forwards nArguments.
        super().__init__(n_arguments=n_params)

    @abstractmethod
    def dynamics(self) -> ShortRateDynamics:
        """Return the joint short-rate dynamics.

        # C++ parity: pure-virtual ``TwoFactorModel::dynamics``.
        """

    def tree(self, grid: TimeGrid) -> ShortRateTree:
        """A two-dimensional trinomial tree.

        # C++ parity: ``TwoFactorModel::tree`` (twofactormodel.cpp:28-40).
        """
        dynamics = self.dynamics()
        return ShortRateTree(
            TrinomialTree(dynamics.x_process, grid), TrinomialTree(dynamics.y_process, grid), dynamics
        )


__all__ = ["ShortRateDynamics", "ShortRateTree", "TwoFactorModel"]
