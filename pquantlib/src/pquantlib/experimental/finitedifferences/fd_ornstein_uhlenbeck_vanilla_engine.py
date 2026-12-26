"""FdOrnsteinUhlenbeckVanillaEngine — FD vanilla engine under OU dynamics.

# C++ parity: ql/experimental/finitedifferences/fdornsteinuhlenbeckvanillaengine.{hpp,cpp}
# (v1.44.1).

Prices an option where the underlying ``x`` itself, and not its logarithm,
follows the Ornstein-Uhlenbeck SDE

.. math::

    dx_t = a (b - x_t) dt + \\sigma dW_t

The two constructors of C++, one of them with dividends, are the keyword
``dividends`` here.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import final

from pquantlib import qassert
from pquantlib.cashflows.dividend import Dividend
from pquantlib.instruments.one_asset_option import OneAssetOptionResults
from pquantlib.methods.finitedifferences.meshers.fdm_mesher import FdmMesher
from pquantlib.methods.finitedifferences.meshers.fdm_mesher_composite import (
    FdmMesherComposite,
)
from pquantlib.methods.finitedifferences.meshers.fdm_simple_process_1d_mesher import (
    FdmSimpleProcess1dMesher,
)
from pquantlib.methods.finitedifferences.operators.fdm_linear_op_layout import (
    FdmLinearOpIterator,
)
from pquantlib.methods.finitedifferences.operators.fdm_ornstein_uhlenbeck_op import (
    FdmOrnsteinUhlenbeckOp,
)
from pquantlib.methods.finitedifferences.schemes.fdm_scheme_desc import FdmSchemeDesc
from pquantlib.methods.finitedifferences.solvers.fdm_1dim_solver import Fdm1DimSolver
from pquantlib.methods.finitedifferences.solvers.fdm_solver_desc import FdmSolverDesc
from pquantlib.methods.finitedifferences.step_conditions.fdm_step_condition_composite import (
    FdmStepConditionComposite,
)
from pquantlib.methods.finitedifferences.utilities.fdm_inner_value_calculator import (
    FdmInnerValueCalculator,
)
from pquantlib.option import OptionArguments
from pquantlib.payoffs import Payoff, StrikedTypePayoff
from pquantlib.pricingengines.generic_engine import GenericEngine
from pquantlib.processes.ornstein_uhlenbeck_process import OrnsteinUhlenbeckProcess
from pquantlib.termstructures.yield_term_structure import YieldTermStructure


@final
class _FdmOUInnerValue(FdmInnerValueCalculator):
    """The payoff at the location of a node, never averaged over its cell.

    # C++ parity: the anonymous-namespace ``class FdmOUInnerValue``
    # (fdornsteinuhlenbeckvanillaengine.cpp:35-57).
    """

    def __init__(self, payoff: Payoff, mesher: FdmMesher, direction: int) -> None:
        self._payoff: Payoff = payoff
        self._mesher: FdmMesher = mesher
        self._direction: int = direction

    def inner_value(self, iterator: FdmLinearOpIterator, t: float) -> float:
        return self._payoff(self._mesher.location(iterator, self._direction))

    def avg_inner_value(self, iterator: FdmLinearOpIterator, t: float) -> float:
        return self.inner_value(iterator, t)


@final
class FdOrnsteinUhlenbeckVanillaEngine(GenericEngine[OptionArguments, OneAssetOptionResults]):
    """Finite-difference engine for vanilla options under OU dynamics.

    # C++ parity: ``class FdOrnsteinUhlenbeckVanillaEngine : public
    # VanillaOption::engine``.
    """

    def __init__(
        self,
        process: OrnsteinUhlenbeckProcess,
        rTS: YieldTermStructure,  # noqa: N803 (C++ field name preserved)
        t_grid: int = 100,
        x_grid: int = 100,
        damping_steps: int = 0,
        epsilon: float = 1e-4,
        scheme_desc: FdmSchemeDesc | None = None,
        *,
        dividends: Sequence[Dividend] = (),
    ) -> None:
        super().__init__(OptionArguments(), OneAssetOptionResults())
        self._process: OrnsteinUhlenbeckProcess = process
        self._rTS: YieldTermStructure = rTS
        self._dividends: list[Dividend] = list(dividends)
        self._t_grid: int = t_grid
        self._x_grid: int = x_grid
        self._damping_steps: int = damping_steps
        self._epsilon: float = epsilon
        self._scheme_desc: FdmSchemeDesc = scheme_desc if scheme_desc is not None else FdmSchemeDesc.douglas()
        process.register_with(self)
        rTS.register_with(self)

    def calculate(self) -> None:
        """# C++ parity: ``FdOrnsteinUhlenbeckVanillaEngine::calculate`` (cpp:91-155)."""
        # 1. Mesher
        payoff = self._arguments.payoff
        qassert.require(isinstance(payoff, StrikedTypePayoff), "non-striked payoff given")
        assert isinstance(payoff, StrikedTypePayoff)
        exercise = self._arguments.exercise
        assert exercise is not None

        day_counter = self._rTS.day_counter()
        reference_date = self._rTS.reference_date()
        maturity = day_counter.year_fraction(reference_date, exercise.last_date())
        mesher = FdmMesherComposite(
            FdmSimpleProcess1dMesher(self._x_grid, self._process, maturity, 1, self._epsilon)
        )

        # 2. Calculator
        calculator = _FdmOUInnerValue(payoff, mesher, 0)

        # 3. Step conditions
        conditions = FdmStepConditionComposite.vanilla_composite(
            self._dividends, exercise, mesher, calculator, reference_date, day_counter
        )

        # 4. Boundary conditions: none
        # 5. Solver
        solver_desc = FdmSolverDesc(
            mesher=mesher,
            condition=conditions,
            calculator=calculator.avg_inner_value,
            maturity=maturity,
            time_steps=self._t_grid,
            damping_steps=self._damping_steps,
        )
        op = FdmOrnsteinUhlenbeckOp(mesher, self._process, self._rTS, 0)
        solver = Fdm1DimSolver(solver_desc, self._scheme_desc, op)

        spot = self._process.x0()
        self._results.value = solver.interpolate_at(spot)
        self._results.delta = solver.derivative_x(spot)
        self._results.gamma = solver.derivative_xx(spot)
        self._results.theta = solver.theta_at(spot)


__all__ = ["FdOrnsteinUhlenbeckVanillaEngine"]
