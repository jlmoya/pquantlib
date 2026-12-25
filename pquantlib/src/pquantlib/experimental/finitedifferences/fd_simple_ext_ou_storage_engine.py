"""FdSimpleExtOUStorageEngine — finite-difference engine for storage options on an extended OU process.

# C++ parity: ql/experimental/finitedifferences/fdsimpleextoustorageengine.{hpp,cpp} (v1.43).

Two axes: the logarithm of the price, and the volume in the storage. Without ``y_grid`` the volumes are those that can
be reached from an empty or a full storage; with it they are equidistant.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import final

from pquantlib import qassert
from pquantlib.exercise import Exercise
from pquantlib.experimental.finitedifferences.fdm_exp_ext_ou_inner_value_calculator import (
    FdmExpExtOUInnerValueCalculator,
)
from pquantlib.experimental.finitedifferences.fdm_exp_ext_ou_inner_value_calculator import (
    Shape as InnerValueShape,
)
from pquantlib.experimental.finitedifferences.fdm_simple_2d_ext_ou_solver import (
    FdmSimple2dExtOUSolver,
)
from pquantlib.experimental.finitedifferences.vanilla_storage_option import (
    VanillaStorageOptionArguments,
)
from pquantlib.experimental.processes.extended_ornstein_uhlenbeck_process import (
    ExtendedOrnsteinUhlenbeckProcess,
)
from pquantlib.instruments.one_asset_option import OneAssetOptionResults
from pquantlib.math import ieee
from pquantlib.math.closeness import close_enough
from pquantlib.methods.finitedifferences.meshers.fdm_1d_mesher import Fdm1dMesher
from pquantlib.methods.finitedifferences.meshers.fdm_mesher_composite import (
    FdmMesherComposite,
)
from pquantlib.methods.finitedifferences.meshers.fdm_simple_process_1d_mesher import (
    FdmSimpleProcess1dMesher,
)
from pquantlib.methods.finitedifferences.meshers.predefined_1d_mesher import (
    Predefined1dMesher,
)
from pquantlib.methods.finitedifferences.meshers.uniform_1d_mesher import Uniform1dMesher
from pquantlib.methods.finitedifferences.operators.fdm_linear_op_layout import (
    FdmLinearOpIterator,
)
from pquantlib.methods.finitedifferences.schemes.fdm_scheme_desc import FdmSchemeDesc
from pquantlib.methods.finitedifferences.solvers.fdm_solver_desc import FdmSolverDesc
from pquantlib.methods.finitedifferences.step_conditions.fdm_simple_storage_condition import (
    FdmSimpleStorageCondition,
)
from pquantlib.methods.finitedifferences.step_conditions.fdm_step_condition_composite import (
    FdmStepConditionComposite,
)
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.generic_engine import GenericEngine
from pquantlib.termstructures.yield_term_structure import YieldTermStructure

#: # C++ parity: ``typedef std::vector<std::pair<Time, Real>> Shape;``.
Shape = InnerValueShape


def _distinct(values: Sequence[float]) -> list[float]:
    """The values in order, without those that are close to an earlier one.

    # C++ parity: a ``std::set`` with the comparator ``LessButNotCloseEnough``.
    """
    distinct: list[float] = []
    for value in values:
        if not any(close_enough(value, d, 100) for d in distinct):
            distinct.append(value)
    return sorted(distinct)


@final
class FdSimpleExtOUStorageEngine(
    GenericEngine[VanillaStorageOptionArguments, OneAssetOptionResults]
):
    """Finite-difference engine for simple storage options on an extended OU process.

    # C++ parity: ``class FdSimpleExtOUStorageEngine : public
    # GenericEngine<VanillaStorageOption::arguments, VanillaStorageOption::results>``.
    """

    def __init__(
        self,
        process: ExtendedOrnsteinUhlenbeckProcess,
        r_ts: YieldTermStructure,
        t_grid: int = 50,
        x_grid: int = 100,
        y_grid: int | None = None,
        shape: Shape | None = None,
        scheme_desc: FdmSchemeDesc | None = None,
    ) -> None:
        super().__init__(VanillaStorageOptionArguments(), OneAssetOptionResults())
        self._process: ExtendedOrnsteinUhlenbeckProcess = process
        self._r_ts: YieldTermStructure = r_ts
        self._t_grid: int = t_grid
        self._x_grid: int = x_grid
        self._y_grid: int | None = y_grid
        self._shape: Shape | None = shape
        # C++ default argument: FdmSchemeDesc::Douglas().
        self._scheme_desc: FdmSchemeDesc = (
            scheme_desc if scheme_desc is not None else FdmSchemeDesc.douglas()
        )

    def _storage_mesher(self, capacity: float, change_rate: float) -> Fdm1dMesher:
        if self._y_grid is not None:
            return Uniform1dMesher(0.0, capacity, self._y_grid)
        values = [capacity]
        level = 0.0
        while level <= capacity:
            values.extend((level, capacity - level))
            level += change_rate
        return Predefined1dMesher(_distinct(values))

    def calculate(self) -> None:
        """# C++ parity: ``FdSimpleExtOUStorageEngine::calculate`` (cpp:79-177)."""
        args = self._arguments
        exercise = args.exercise
        assert exercise is not None
        assert args.capacity is not None
        assert args.load is not None
        assert args.change_rate is not None

        # 1. Exercise
        qassert.require(
            exercise.type() == Exercise.Type.Bermudan, "Bermudan exercise supported only"
        )

        # 2. Mesher
        day_counter = self._r_ts.day_counter()
        reference_date = self._r_ts.reference_date()
        maturity = day_counter.year_fraction(reference_date, exercise.last_date())
        mesher = FdmMesherComposite(
            FdmSimpleProcess1dMesher(self._x_grid, self._process, maturity),
            self._storage_mesher(args.capacity, args.change_rate),
        )

        # 3. Calculator
        def storage_value(iterator: FdmLinearOpIterator, t: float) -> float:
            """# C++ parity: ``FdmStorageValue`` (cpp:46-64)."""
            del t
            return ieee.exp(mesher.location(iterator, 0)) * mesher.location(iterator, 1)

        # 4. Step conditions
        exercise_times: list[float] = []
        for date in exercise.dates():
            t = day_counter.year_fraction(reference_date, date)
            qassert.require(t >= 0.0, "exercise dates must not contain past date")
            exercise_times.append(t)
        underlying = FdmExpExtOUInnerValueCalculator(
            PlainVanillaPayoff(OptionType.Call, 0.0), mesher, self._shape
        )
        conditions = FdmStepConditionComposite(
            [exercise_times],
            [FdmSimpleStorageCondition(exercise_times, mesher, underlying, args.change_rate)],
        )

        # 5. No boundary conditions. 6. Solver
        solver = FdmSimple2dExtOUSolver(
            self._process,
            self._r_ts,
            FdmSolverDesc(
                mesher=mesher,
                condition=conditions,
                calculator=storage_value,
                maturity=maturity,
                time_steps=self._t_grid,
                damping_steps=0,
            ),
            self._scheme_desc,
        )
        self._results.value = solver.value_at(self._process.x0(), args.load)


__all__ = ["FdSimpleExtOUStorageEngine", "Shape"]
