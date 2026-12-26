"""Black-Karasinski log-normal short-rate model.

# C++ parity: ql/models/shortrate/onefactormodels/blackkarasinski.{hpp,cpp} (v1.44.1).

Implements the SDE for the *log* short rate:

    d ln r_t = (theta(t) - a ln r_t) dt + sigma dW_t

i.e. ``ln r`` is an Ornstein-Uhlenbeck process and the short rate
``r_t = exp(phi(t) + x_t)`` is strictly positive. ``a`` and ``sigma``
are constants; ``phi(t)`` is the deterministic time-dependent
term-structure-fitting parameter (no closed form — must be
numerically calibrated via the tree).

Unlike Vasicek/Hull-White, the Black-Karasinski short rate has no
closed-form discount bond, so ``discount_bond`` / ``discount_bond_option``
are not provided. Pricing is done through the trinomial tree
(``tree(grid)``), which numerically fits ``phi(t_i)`` at each grid
point by Brent-solving for the theta that makes the lattice reprice
the curve's discount factor.

The dynamics class follows the C++ layout exactly: state is a centred
OU process; ``variable(t, r) = ln(r) - phi(t)`` and
``short_rate(t, x) = exp(x + phi(t))``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pquantlib.math import ieee
from pquantlib.math.optimization.constraint import PositiveConstraint
from pquantlib.math.solvers1d.brent import Brent
from pquantlib.methods.lattices.trinomial_tree import TrinomialTree
from pquantlib.models.model import TermStructureConsistentModel
from pquantlib.models.parameter import (
    ConstantParameter,
    Parameter,
    TermStructureFittingParameter,
    TermStructureFittingParameterImpl,
)
from pquantlib.models.shortrate.onefactor.one_factor_model import (
    OneFactorModel,
    ShortRateDynamics,
)
from pquantlib.models.shortrate.short_rate_tree import ShortRateTree
from pquantlib.processes.ornstein_uhlenbeck_process import OrnsteinUhlenbeckProcess
from pquantlib.time.time_grid import TimeGrid

if TYPE_CHECKING:
    from pquantlib.termstructures.yield_term_structure import YieldTermStructure


class _BlackKarasinskiDynamics(ShortRateDynamics):
    """Black-Karasinski short-rate dynamics: OU state + ``r = exp(phi + x)``.

    # C++ parity: ``class BlackKarasinski::Dynamics`` in
    # blackkarasinski.hpp:75-94 (v1.42.1).
    """

    __slots__ = ("_fitting",)

    def __init__(self, fitting: Parameter, a: float, sigma: float) -> None:
        # # C++ parity: blackkarasinski.hpp:80-83 — process is
        # OrnsteinUhlenbeckProcess(a, sigma) (default x0=0, level=0).
        process = OrnsteinUhlenbeckProcess(speed=a, vol=sigma, x0=0.0, level=0.0)
        super().__init__(process)
        self._fitting: Parameter = fitting

    def variable(self, t: float, r: float) -> float:
        # # C++ parity: blackkarasinski.hpp:86 — ``ln(r) - fitting(t)``.
        return ieee.log(r) - self._fitting(t)

    def short_rate(self, t: float, variable: float) -> float:
        # # C++ parity: blackkarasinski.hpp:88 — ``exp(x + fitting(t))``.
        return ieee.exp(variable + self._fitting(t))


class _Helper:
    """What a slice of the tree misses of a discount bond's price, as a function of ``phi`` there.

    # C++ parity: ``class BlackKarasinski::Helper`` (blackkarasinski.cpp:27-56).
    """

    __slots__ = ("_discount_bond_price", "_dt", "_dx", "_state_prices", "_x_min")

    def __init__(self, i: int, x_min: float, dx: float, discount_bond_price: float, tree: ShortRateTree) -> None:
        self._dt: float = tree.time_grid().dt(i)
        self._x_min: float = x_min
        self._dx: float = dx
        self._state_prices: list[float] = tree.state_prices(i).tolist()
        self._discount_bond_price: float = discount_bond_price

    def __call__(self, theta: float) -> float:
        value = self._discount_bond_price
        x = self._x_min
        for state_price in self._state_prices:
            value -= state_price * ieee.exp(-ieee.exp(theta + x) * self._dt)
            x += self._dx
        return value


class BlackKarasinski(OneFactorModel, TermStructureConsistentModel):
    """Black-Karasinski log-normal short-rate model.

    # C++ parity: ``class BlackKarasinski : public OneFactorModel,
    #                                       public TermStructureConsistentModel``
    # in blackkarasinski.hpp:41-63 (v1.42.1).

    Two free parameters: ``a`` (positive), ``sigma`` (positive).
    ``phi(t)`` is the term-structure fitting parameter, numerically
    calibrated by ``tree(grid)`` rather than analytically.
    """

    __slots__ = ("_a_param", "_phi", "_sigma_param")

    def __init__(
        self,
        term_structure: YieldTermStructure,
        a: float = 0.1,
        sigma: float = 0.1,
    ) -> None:
        """Construct Black-Karasinski consistent with ``term_structure``.

        # C++ parity: blackkarasinski.cpp:60-68 — OneFactorModel(2)
        # ctor, sets a / sigma to PositiveConstraint ConstantParameters,
        # and phi to a TermStructureFittingParameter (numerical impl).
        """
        OneFactorModel.__init__(self, n_arguments=2)
        # # C++ parity: blackkarasinski.cpp:62-63 — a and sigma slots.
        self.arguments[0] = ConstantParameter(a, PositiveConstraint())
        self.arguments[1] = ConstantParameter(sigma, PositiveConstraint())
        # # C++ parity: blackkarasinski.cpp:64 — phi_ = TermStructureFittingParameter(termStructure).
        # This default-constructs a NumericalImpl (no closed-form fitter).
        self._phi: Parameter = TermStructureFittingParameter(term_structure)
        # Cache typed aliases.
        self._a_param: Parameter = self.arguments[0]
        self._sigma_param: Parameter = self.arguments[1]
        # Set the term-structure handle on the cooperative TS-consistent base.
        self._term_structure = term_structure
        # # C++ parity: blackkarasinski.cpp:65 — registerWith(termStructure).
        term_structure.register_with(self)

    # --- inspectors ------------------------------------------------------

    def a(self) -> float:
        """Mean-reversion speed.

        # C++ parity: ``BlackKarasinski::a`` (blackkarasinski.hpp:55).
        """
        return self._a_param(0.0)

    def sigma(self) -> float:
        """Log-rate volatility.

        # C++ parity: ``BlackKarasinski::sigma`` (blackkarasinski.hpp:56).
        """
        return self._sigma_param(0.0)

    # --- ShortRateModel surface ------------------------------------------

    def dynamics(self) -> ShortRateDynamics:
        """The dynamics, after ``phi`` was fitted on fifty steps up to the end of the curve.

        # C++ parity: ``BlackKarasinski::dynamics`` (blackkarasinski.cpp:110-119).

        They know ``phi`` at these times only. They share it with the model, so that a later ``tree`` or ``dynamics``
        replaces its times and values here too.
        """
        self.tree(TimeGrid.regular(self.term_structure.max_time(), 50))
        return _BlackKarasinskiDynamics(self._phi, self.a(), self.sigma())

    def tree(self, grid: TimeGrid) -> ShortRateTree:
        """Trinomial tree on ``grid``, with ``phi`` fitted to the curve slice by slice.

        # C++ parity: ``BlackKarasinski::tree`` (blackkarasinski.cpp:71-108).
        """
        dynamics = _BlackKarasinskiDynamics(self._phi, self.a(), self.sigma())
        trinomial = TrinomialTree(dynamics.process, grid)
        numeric_tree = ShortRateTree(trinomial, dynamics, grid)

        impl = self._phi.impl
        assert isinstance(impl, TermStructureFittingParameterImpl)
        impl.reset()
        value = 1.0
        for i in range(grid.size() - 1):
            discount_bond = self.term_structure.discount(grid[i + 1])
            finder = _Helper(i, trinomial.underlying(i, 0), trinomial.dx(i), discount_bond, numeric_tree)
            solver = Brent()
            solver.set_max_evaluations(1000)
            value = solver.solve(finder, 1e-7, value, -50.0, 50.0)
            impl.set(grid[i], value)
        return numeric_tree


__all__ = ["BlackKarasinski"]
