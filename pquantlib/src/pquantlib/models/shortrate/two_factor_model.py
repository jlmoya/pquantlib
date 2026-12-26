"""TwoFactorModel — abstract two-factor short-rate model.

# C++ parity: ql/models/shortrate/twofactormodel.{hpp,cpp} (v1.44.1).

The model describes a short-rate as a deterministic function of two
state variables ``x_t``, ``y_t`` driven by correlated 1-D processes:

* ``dx_t = mu_x(t, x_t) dt + sigma_x(t, x_t) dW^x_t``
* ``dy_t = mu_y(t, y_t) dt + sigma_y(t, y_t) dW^y_t``
* ``dW^x dW^y = rho dt``

Subclasses implement ``dynamics()``, which returns the two processes, their
correlation and the function ``r_t = f(t, x, y)``. ``tree(grid)`` puts them on
a two-dimensional trinomial tree.

``ShortRateDynamics`` and ``ShortRateTree`` are nested classes in C++.
"""

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING

import numpy as np

from pquantlib.math import elementwise, ieee
from pquantlib.math.array import Array
from pquantlib.methods.lattices.tree_lattice_2d import TreeLattice2D
from pquantlib.methods.lattices.trinomial_tree import TrinomialTree
from pquantlib.models.model import ShortRateModel
from pquantlib.processes.stochastic_process_array import StochasticProcessArray

if TYPE_CHECKING:
    from pquantlib.processes.stochastic_process_1d import StochasticProcess1D
    from pquantlib.time.time_grid import TimeGrid


class ShortRateDynamics:
    """Joint dynamics of the two state variables.

    # C++ parity: nested ``TwoFactorModel::ShortRateDynamics`` in
    # twofactormodel.hpp:70-103 (v1.44.1).

    Subclasses MUST implement ``short_rate(t, x, y)`` returning the
    short-rate as a function of time and the two state variables.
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
        """``short_rate(t, x, y)`` for every ``x``, in a row for each ``y``.

        A dynamics whose short rate can be calculated for whole arrays should override this: a tree asks for all of its
        nodes.
        """
        columns = [float(v) for v in x]
        return np.array([[self.short_rate(t, u, float(v)) for u in columns] for v in y], dtype=np.float64)

    def process(self) -> StochasticProcessArray:
        """Joint process of the two variables.

        # C++ parity: ``ShortRateDynamics::process`` (twofactormodel.cpp:50-60).
        """
        rho = self._correlation
        return StochasticProcessArray([self._x_process, self._y_process], [[1.0, rho], [rho, 1.0]])


class ShortRateTree(TreeLattice2D):
    """Recombining two-dimensional tree discretizing the state variables.

    # C++ parity: nested ``TwoFactorModel::ShortRateTree`` in
    # twofactormodel.hpp:106-129 and twofactormodel.cpp:42-48 (v1.44.1).
    """

    def __init__(self, tree1: TrinomialTree, tree2: TrinomialTree, dynamics: ShortRateDynamics) -> None:
        super().__init__(tree1, tree2, dynamics.correlation)
        self._dynamics: ShortRateDynamics = dynamics

    def discount(self, i: int, index: int) -> float:
        """Discount factor of one step at a node.

        # C++ parity: ``ShortRateTree::discount`` (twofactormodel.hpp:114-124).
        """
        index2, index1 = divmod(index, self._tree1.size(i))
        x = self._tree1.underlying(i, index1)
        y = self._tree2.underlying(i, index2)
        r = self._dynamics.short_rate(self._time_grid[i], x, y)
        return ieee.exp(-r * self._time_grid.dt(i))

    def discounts(self, i: int) -> Array:
        tree1, tree2 = self._tree1, self._tree2
        x = np.array([tree1.underlying(i, j) for j in range(tree1.size(i))], dtype=np.float64)
        y = np.array([tree2.underlying(i, j) for j in range(tree2.size(i))], dtype=np.float64)
        rates = self._dynamics.short_rates(self._time_grid[i], x, y)
        return elementwise.exp(-rates.ravel() * self._time_grid.dt(i))


class TwoFactorModel(ShortRateModel):
    """Abstract two-factor short-rate model.

    # C++ parity: ``class TwoFactorModel`` in
    # ql/models/shortrate/twofactormodel.hpp:37-49 (v1.44.1).
    """

    def __init__(self, n_params: int) -> None:
        # C++ parity: twofactormodel.cpp:25-26 — forwards nArguments.
        super().__init__(n_arguments=n_params)

    @abstractmethod
    def dynamics(self) -> ShortRateDynamics:
        """Return the joint short-rate dynamics.

        # C++ parity: pure-virtual ``TwoFactorModel::dynamics``.
        """

    def tree(self, grid: TimeGrid) -> ShortRateTree:
        """A two-dimensional trinomial tree on ``grid``.

        # C++ parity: ``TwoFactorModel::tree`` (twofactormodel.cpp:28-40).
        """
        dynamics = self.dynamics()
        tree1 = TrinomialTree(dynamics.x_process, grid)
        tree2 = TrinomialTree(dynamics.y_process, grid)
        return ShortRateTree(tree1, tree2, dynamics)


__all__ = ["ShortRateDynamics", "ShortRateTree", "TwoFactorModel"]
