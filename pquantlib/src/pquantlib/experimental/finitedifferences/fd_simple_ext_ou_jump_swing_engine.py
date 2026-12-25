"""FdSimpleExtOUJumpSwingEngine — finite-difference engine for swing options on the Kluge process.

# C++ parity: ql/experimental/finitedifferences/fdsimpleextoujumpswingengine.{hpp,cpp} (v1.43).

Three axes: the extended Ornstein-Uhlenbeck factor, the jump factor, and the number of exercise rights already used.
All the value comes from ``FdmSimpleSwingCondition``: the terminal condition is zero.
"""

from __future__ import annotations

from typing import final

from pquantlib import qassert
from pquantlib.experimental.finitedifferences.fdm_ext_ou_jump_model_inner_value import (
    FdmExtOUJumpModelInnerValue,
)
from pquantlib.experimental.finitedifferences.fdm_ext_ou_jump_model_inner_value import (
    Shape as InnerValueShape,
)
from pquantlib.experimental.finitedifferences.fdm_simple_3d_ext_ou_jump_solver import (
    FdmSimple3dExtOUJumpSolver,
)
from pquantlib.experimental.finitedifferences.swing_exercise import SwingExercise
from pquantlib.experimental.finitedifferences.vanilla_swing_option import (
    VanillaSwingOptionArguments,
)
from pquantlib.experimental.processes.ext_ou_with_jumps_process import (
    ExtOUWithJumpsProcess,
)
from pquantlib.instruments.one_asset_option import OneAssetOptionResults
from pquantlib.methods.finitedifferences.meshers.exponential_jump_1d_mesher import (
    ExponentialJump1dMesher,
)
from pquantlib.methods.finitedifferences.meshers.fdm_mesher_composite import (
    FdmMesherComposite,
)
from pquantlib.methods.finitedifferences.meshers.fdm_simple_process_1d_mesher import (
    FdmSimpleProcess1dMesher,
)
from pquantlib.methods.finitedifferences.meshers.uniform_1d_mesher import Uniform1dMesher
from pquantlib.methods.finitedifferences.schemes.fdm_scheme_desc import FdmSchemeDesc
from pquantlib.methods.finitedifferences.solvers.fdm_solver_desc import FdmSolverDesc
from pquantlib.methods.finitedifferences.step_conditions.fdm_simple_swing_condition import (
    FdmSimpleSwingCondition,
)
from pquantlib.methods.finitedifferences.step_conditions.fdm_step_condition_composite import (
    FdmStepConditionComposite,
)
from pquantlib.methods.finitedifferences.utilities.fdm_inner_value_calculator import (
    FdmZeroInnerValue,
)
from pquantlib.payoffs import StrikedTypePayoff
from pquantlib.pricingengines.generic_engine import GenericEngine
from pquantlib.termstructures.yield_term_structure import YieldTermStructure

#: # C++ parity: ``typedef FdmExtOUJumpModelInnerValue::Shape Shape;``.
Shape = InnerValueShape


@final
class FdSimpleExtOUJumpSwingEngine(
    GenericEngine[VanillaSwingOptionArguments, OneAssetOptionResults]
):
    """Finite-difference engine for swing options on the Kluge process.

    # C++ parity: ``class FdSimpleExtOUJumpSwingEngine : public
    # GenericEngine<VanillaSwingOption::arguments, VanillaSwingOption::results>``.
    """

    def __init__(
        self,
        process: ExtOUWithJumpsProcess,
        r_ts: YieldTermStructure,
        t_grid: int = 50,
        x_grid: int = 200,
        y_grid: int = 50,
        shape: Shape | None = None,
        scheme_desc: FdmSchemeDesc | None = None,
    ) -> None:
        super().__init__(VanillaSwingOptionArguments(), OneAssetOptionResults())
        self._process: ExtOUWithJumpsProcess = process
        self._r_ts: YieldTermStructure = r_ts
        self._t_grid: int = t_grid
        self._x_grid: int = x_grid
        self._y_grid: int = y_grid
        self._shape: Shape | None = shape
        # C++ default argument: FdmSchemeDesc::Hundsdorfer().
        self._scheme_desc: FdmSchemeDesc = (
            scheme_desc if scheme_desc is not None else FdmSchemeDesc.hundsdorfer()
        )

    def calculate(self) -> None:
        """# C++ parity: ``FdSimpleExtOUJumpSwingEngine::calculate`` (cpp:55-125)."""
        args = self._arguments
        process = self._process

        # 1. Exercise
        exercise = args.exercise
        qassert.require(isinstance(exercise, SwingExercise), "Swing exercise supported only")
        assert isinstance(exercise, SwingExercise)
        assert isinstance(args.payoff, StrikedTypePayoff)
        assert args.min_exercise_rights is not None
        assert args.max_exercise_rights is not None

        # 2. Mesher
        exercise_times = exercise.exercise_times(
            self._r_ts.day_counter(), self._r_ts.reference_date()
        )
        maturity = exercise_times[-1]
        mesher = FdmMesherComposite(
            FdmSimpleProcess1dMesher(
                self._x_grid, process.get_extended_ornstein_uhlenbeck_process(), maturity
            ),
            ExponentialJump1dMesher(
                self._y_grid, process.beta(), process.jump_intensity(), process.eta()
            ),
            Uniform1dMesher(0.0, float(args.max_exercise_rights), args.max_exercise_rights + 1),
        )

        # 3. Calculator
        calculator = FdmZeroInnerValue()

        # 4. Step conditions
        exercise_calculator = FdmExtOUJumpModelInnerValue(args.payoff, mesher, self._shape)
        conditions = FdmStepConditionComposite(
            [exercise_times],
            [
                FdmSimpleSwingCondition(
                    exercise_times, mesher, exercise_calculator, 2, args.min_exercise_rights
                )
            ],
        )

        # 5. No boundary conditions. 6. Solver
        solver = FdmSimple3dExtOUJumpSolver(
            process,
            self._r_ts,
            FdmSolverDesc(
                mesher=mesher,
                condition=conditions,
                calculator=calculator.avg_inner_value,
                maturity=maturity,
                time_steps=self._t_grid,
                damping_steps=0,
            ),
            self._scheme_desc,
        )
        x = process.initial_values()
        self._results.value = solver.value_at(float(x[0]), float(x[1]), 0.0)


__all__ = ["FdSimpleExtOUJumpSwingEngine", "Shape"]
