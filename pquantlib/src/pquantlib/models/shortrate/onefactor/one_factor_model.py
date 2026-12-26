"""OneFactorModel abstract base + ShortRateDynamics.

# C++ parity: ql/models/shortrate/onefactormodel.{hpp,cpp} (v1.44.1).

The abstract one-factor short-rate model. Concrete subclasses
implement ``dynamics()`` (returning a ``ShortRateDynamics`` over a
1-D stochastic process) and inherit ``tree(grid)`` from the parent
``ShortRateModel``.

Trees: ``tree(grid)`` builds a TrinomialTree over ``dynamics().process``
and wraps it in a ``ShortRateTree`` lattice. Models that fit the tree
itself to the curve (HullWhite, BlackKarasinski,
ExtendedCoxIngersollRoss) override it.

Dynamics: ``ShortRateDynamics`` is a thin pair ``(variable(t, r),
short_rate(t, x))`` plus a backing ``StochasticProcess1D``. It
encapsulates the change of variables between the modelled state ``x``
and the short rate ``r``. Subclasses (Vasicek/HullWhite/CIR/ECIR)
provide their own ShortRateDynamics with the appropriate process.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from pquantlib.methods.lattices.trinomial_tree import TrinomialTree
from pquantlib.models.model import ShortRateModel
from pquantlib.models.shortrate.short_rate_tree import ShortRateTree

if TYPE_CHECKING:
    from pquantlib.processes.stochastic_process_1d import StochasticProcess1D
    from pquantlib.time.time_grid import TimeGrid


class ShortRateDynamics(ABC):
    """Change of variables between short-rate and state-variable.

    # C++ parity: nested ``OneFactorModel::ShortRateDynamics`` in
    # ql/models/shortrate/onefactormodel.hpp:54-72 (v1.42.1).

    Holds a 1-D stochastic process for the state ``x``, and a pair of
    abstract methods to map between ``x`` and the short rate ``r``:

    - ``variable(t, r) -> x``
    - ``short_rate(t, x) -> r``
    """

    __slots__ = ("_process",)

    def __init__(self, process: StochasticProcess1D) -> None:
        self._process: StochasticProcess1D = process

    @abstractmethod
    def variable(self, t: float, r: float) -> float:
        """Compute state variable ``x`` from short rate ``r`` at time ``t``.

        # C++ parity: ``ShortRateDynamics::variable(Time, Rate)``.
        """
        ...

    @abstractmethod
    def short_rate(self, t: float, variable: float) -> float:
        """Compute short rate ``r`` from state variable ``x`` at time ``t``.

        # C++ parity: ``ShortRateDynamics::shortRate(Time, Real)``.
        """
        ...

    @property
    def process(self) -> StochasticProcess1D:
        """The backing 1-D stochastic process for the state.

        # C++ parity: ``ShortRateDynamics::process``.
        """
        return self._process


class OneFactorModel(ShortRateModel):
    """Abstract single-factor short-rate model.

    # C++ parity: ``class OneFactorModel : public ShortRateModel`` in
    # ql/models/shortrate/onefactormodel.hpp:36-51 (v1.44.1).

    Adds the abstract ``dynamics()`` method (return the
    ``ShortRateDynamics`` describing this model's short-rate variable).

    ``tree(grid)`` puts them on a trinomial tree.
    """

    @abstractmethod
    def dynamics(self) -> ShortRateDynamics:
        """Return the model's short-rate dynamics.

        # C++ parity: ``OneFactorModel::dynamics``.
        """
        ...

    def tree(self, grid: TimeGrid) -> ShortRateTree:
        """Build a recombining trinomial-tree lattice over ``grid``.

        # C++ parity: ``OneFactorModel::tree(const TimeGrid&)`` in
        # onefactormodel.cpp:92-98 — builds ``TrinomialTree`` over
        # ``dynamics()->process()`` and wraps it in a ShortRateTree.
        """
        dyn = self.dynamics()
        trinomial = TrinomialTree(dyn.process, grid)
        return ShortRateTree(trinomial, dyn, grid)
