"""FdSimpleKlugeExtOUVPPEngine — finite-difference engine for virtual power plants.

# C++ parity: ql/experimental/finitedifferences/fdsimpleklugeextouvppengine.{hpp,cpp} (v1.43).

Four axes: the two factors of the power price (Kluge process), the one of the fuel price (extended Ornstein-Uhlenbeck
process), and the state of the plant.
"""

from __future__ import annotations

from typing import final

import numpy as np

from pquantlib import qassert
from pquantlib.experimental.finitedifferences.fdm_exp_ext_ou_inner_value_calculator import (
    FdmExpExtOUInnerValueCalculator,
)
from pquantlib.experimental.finitedifferences.fdm_ext_ou_jump_model_inner_value import (
    FdmExtOUJumpModelInnerValue,
)
from pquantlib.experimental.finitedifferences.fdm_ext_ou_jump_model_inner_value import (
    Shape as InnerValueShape,
)
from pquantlib.experimental.finitedifferences.fdm_kluge_ext_ou_solver import (
    FdmKlugeExtOUSolver,
)
from pquantlib.experimental.finitedifferences.fdm_vpp_step_condition import (
    FdmVPPStepConditionMesher,
)
from pquantlib.experimental.finitedifferences.fdm_vpp_step_condition_factory import (
    FdmVPPStepConditionFactory,
)
from pquantlib.experimental.finitedifferences.swing_exercise import SwingExercise
from pquantlib.experimental.finitedifferences.vanilla_vpp_option import (
    VanillaVPPOptionArguments,
)
from pquantlib.experimental.processes.kluge_ext_ou_process import KlugeExtOUProcess
from pquantlib.instruments.basket_option import BasketPayoff
from pquantlib.instruments.multi_asset_option import MultiAssetOptionResults
from pquantlib.methods.finitedifferences.meshers.exponential_jump_1d_mesher import (
    ExponentialJump1dMesher,
)
from pquantlib.methods.finitedifferences.meshers.fdm_mesher_composite import (
    FdmMesherComposite,
)
from pquantlib.methods.finitedifferences.meshers.fdm_simple_process_1d_mesher import (
    FdmSimpleProcess1dMesher,
)
from pquantlib.methods.finitedifferences.operators.fdm_linear_op_layout import (
    FdmLinearOpIterator,
)
from pquantlib.methods.finitedifferences.schemes.fdm_scheme_desc import FdmSchemeDesc
from pquantlib.methods.finitedifferences.solvers.fdm_solver_desc import FdmSolverDesc
from pquantlib.methods.finitedifferences.step_conditions.fdm_step_condition_composite import (
    FdmStepConditionComposite,
)
from pquantlib.methods.finitedifferences.utilities.fdm_inner_value_calculator import (
    FdmZeroInnerValue,
)
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.generic_engine import GenericEngine
from pquantlib.termstructures.yield_term_structure import YieldTermStructure

#: # C++ parity: ``typedef FdmExtOUJumpModelInnerValue::Shape Shape;``.
Shape = InnerValueShape


@final
class FdSimpleKlugeExtOUVPPEngine(
    GenericEngine[VanillaVPPOptionArguments, MultiAssetOptionResults]
):
    """Finite-difference engine for simple power plant options.

    # C++ parity: ``class FdSimpleKlugeExtOUVPPEngine : public
    # GenericEngine<VanillaVPPOption::arguments, VanillaVPPOption::results>``.
    """

    def __init__(
        self,
        process: KlugeExtOUProcess,
        r_ts: YieldTermStructure,
        fuel_shape: Shape | None,
        power_shape: Shape | None,
        fuel_cost_addon: float,
        t_grid: int = 1,
        x_grid: int = 50,
        y_grid: int = 10,
        g_grid: int = 20,
        scheme_desc: FdmSchemeDesc | None = None,
    ) -> None:
        super().__init__(VanillaVPPOptionArguments(), MultiAssetOptionResults())
        self._process: KlugeExtOUProcess = process
        self._r_ts: YieldTermStructure = r_ts
        self._fuel_shape: Shape | None = fuel_shape
        self._power_shape: Shape | None = power_shape
        self._fuel_cost_addon: float = fuel_cost_addon
        self._t_grid: int = t_grid
        self._x_grid: int = x_grid
        self._y_grid: int = y_grid
        self._g_grid: int = g_grid
        # C++ default argument: FdmSchemeDesc::Hundsdorfer().
        self._scheme_desc: FdmSchemeDesc = (
            scheme_desc if scheme_desc is not None else FdmSchemeDesc.hundsdorfer()
        )

    def calculate(self) -> None:
        """# C++ parity: ``FdSimpleKlugeExtOUVPPEngine::calculate`` (cpp:97-215)."""
        args = self._arguments

        # 1. Exercise
        exercise = args.exercise
        qassert.require(isinstance(exercise, SwingExercise), "Swing exercise supported only")
        assert isinstance(exercise, SwingExercise)
        factory = FdmVPPStepConditionFactory(args)
        exercise_times = exercise.exercise_times(
            self._r_ts.day_counter(), self._r_ts.reference_date()
        )

        # 2. Mesher
        maturity = exercise_times[-1]
        kluge = self._process.get_kluge_process()
        state_mesher = factory.state_mesher()
        mesher = FdmMesherComposite(
            FdmSimpleProcess1dMesher(
                self._x_grid, kluge.get_extended_ornstein_uhlenbeck_process(), maturity
            ),
            ExponentialJump1dMesher(
                self._y_grid, kluge.beta(), kluge.jump_intensity(), kluge.eta(), 1e-3
            ),
            FdmSimpleProcess1dMesher(self._g_grid, self._process.get_ext_ou_process(), maturity),
            state_mesher,
        )

        # 3. Calculators
        zero_strike_call = PlainVanillaPayoff(OptionType.Call, 0.0)
        fuel_price = FdmExpExtOUInnerValueCalculator(zero_strike_call, mesher, self._fuel_shape, 2)
        power_price = FdmExtOUJumpModelInnerValue(zero_strike_call, mesher, self._power_shape)
        payoff = args.payoff
        assert isinstance(payoff, BasketPayoff)

        def spark_spread(iterator: FdmLinearOpIterator, t: float) -> float:
            """# C++ parity: ``FdmSparkSpreadInnerValue`` (cpp:48-75)."""
            return payoff.evaluate(
                [power_price.inner_value(iterator, t), fuel_price.inner_value(iterator, t)]
            )

        # 4. Step conditions
        step_condition = factory.build(
            FdmVPPStepConditionMesher(3, mesher, state_independent_prices=True),
            self._fuel_cost_addon,
            fuel_price.inner_value,
            spark_spread,
        )

        # 5. No boundary conditions. 6. Solver
        solver = FdmKlugeExtOUSolver(
            self._process,
            self._r_ts,
            FdmSolverDesc(
                mesher=mesher,
                condition=FdmStepConditionComposite([exercise_times], [step_condition]),
                calculator=FdmZeroInnerValue().avg_inner_value,
                maturity=maturity,
                time_steps=self._t_grid,
                damping_steps=0,
            ),
            self._scheme_desc,
            4,
        )

        x = [float(v) for v in self._process.initial_values()]
        tol = 1e-8
        states = state_mesher.locations()
        values = [
            solver.value_at([*x, max(float(states[0]) + tol, min(float(s), float(states[-1]) - tol))])
            for s in states
        ]
        self._results.value = step_condition.max_value(np.array(values, dtype=np.float64))


__all__ = ["FdSimpleKlugeExtOUVPPEngine", "Shape"]
