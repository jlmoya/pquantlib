"""FdmSimple2dExtOUSolver — solver for storage options on an extended Ornstein-Uhlenbeck process.

# C++ parity: ql/experimental/finitedifferences/fdmsimple2dextousolver.hpp (v1.43).

The first direction is the process, the second one a state that only the step conditions change.
"""

from __future__ import annotations

from typing import final

from pquantlib.experimental.finitedifferences.fdm_extended_ornstein_uhlenbeck_op import (
    FdmExtendedOrnsteinUhlenbeckOp,
)
from pquantlib.experimental.processes.extended_ornstein_uhlenbeck_process import (
    ExtendedOrnsteinUhlenbeckProcess,
)
from pquantlib.methods.finitedifferences.schemes.fdm_scheme_desc import FdmSchemeDesc
from pquantlib.methods.finitedifferences.solvers.fdm_2dim_solver import Fdm2DimSolver
from pquantlib.methods.finitedifferences.solvers.fdm_solver_desc import FdmSolverDesc
from pquantlib.patterns.lazy_object import LazyObject
from pquantlib.termstructures.yield_term_structure import YieldTermStructure


@final
class FdmSimple2dExtOUSolver(LazyObject):
    """Backward FD solver for the extended OU operator and one more state.

    # C++ parity: ``class FdmSimple2dExtOUSolver : public LazyObject``.
    """

    def __init__(
        self,
        process: ExtendedOrnsteinUhlenbeckProcess,
        r_ts: YieldTermStructure,
        solver_desc: FdmSolverDesc,
        scheme_desc: FdmSchemeDesc | None = None,
    ) -> None:
        super().__init__()
        self._process: ExtendedOrnsteinUhlenbeckProcess = process
        self._r_ts: YieldTermStructure = r_ts
        self._solver_desc: FdmSolverDesc = solver_desc
        # C++ default argument: FdmSchemeDesc::Hundsdorfer().
        self._scheme_desc: FdmSchemeDesc = (
            scheme_desc if scheme_desc is not None else FdmSchemeDesc.hundsdorfer()
        )
        self._solver: Fdm2DimSolver | None = None
        # C++ registers with the process. Here it is an immutable value, not an Observable.

    def _perform_calculations(self) -> None:
        """# C++ parity: ``FdmSimple2dExtOUSolver::performCalculations``."""
        op = FdmExtendedOrnsteinUhlenbeckOp(self._solver_desc.mesher, self._process, self._r_ts)
        self._solver = Fdm2DimSolver(self._solver_desc, self._scheme_desc, op)

    def value_at(self, x: float, y: float) -> float:
        """Interpolate the rolled-back value at ``(x, y)``.

        # C++ parity: ``FdmSimple2dExtOUSolver::valueAt``.
        """
        self.calculate()
        assert self._solver is not None
        return self._solver.interpolate_at(x, y)


__all__ = ["FdmSimple2dExtOUSolver"]
