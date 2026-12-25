"""FdmSimple3dExtOUJumpSolver — solver for swing options on the Kluge process.

# C++ parity: ql/experimental/finitedifferences/fdmsimple3dextoujumpsolver.hpp (v1.43).

The first two directions are the process, the third one a state that only the step conditions change.
"""

from __future__ import annotations

from typing import final

from pquantlib.experimental.finitedifferences.fdm_ext_ou_jump_op import FdmExtOUJumpOp
from pquantlib.experimental.processes.ext_ou_with_jumps_process import (
    ExtOUWithJumpsProcess,
)
from pquantlib.methods.finitedifferences.schemes.fdm_scheme_desc import FdmSchemeDesc
from pquantlib.methods.finitedifferences.solvers.fdm_3dim_solver import Fdm3DimSolver
from pquantlib.methods.finitedifferences.solvers.fdm_solver_desc import FdmSolverDesc
from pquantlib.patterns.lazy_object import LazyObject
from pquantlib.termstructures.yield_term_structure import YieldTermStructure

#: # C++ parity: the literal 32 at fdmsimple3dextoujumpsolver.hpp:61.
_INTEGRO_INTEGRATION_ORDER = 32


@final
class FdmSimple3dExtOUJumpSolver(LazyObject):
    """Backward FD solver for the operator of the Kluge process and one more state.

    # C++ parity: ``class FdmSimple3dExtOUJumpSolver : public LazyObject``.
    """

    def __init__(
        self,
        process: ExtOUWithJumpsProcess,
        r_ts: YieldTermStructure,
        solver_desc: FdmSolverDesc,
        scheme_desc: FdmSchemeDesc | None = None,
    ) -> None:
        super().__init__()
        self._process: ExtOUWithJumpsProcess = process
        self._r_ts: YieldTermStructure = r_ts
        self._solver_desc: FdmSolverDesc = solver_desc
        # C++ default argument: FdmSchemeDesc::Hundsdorfer().
        self._scheme_desc: FdmSchemeDesc = (
            scheme_desc if scheme_desc is not None else FdmSchemeDesc.hundsdorfer()
        )
        self._solver: Fdm3DimSolver | None = None
        # C++ registers with the process. Here it is an immutable value, not an Observable.

    def _perform_calculations(self) -> None:
        """# C++ parity: ``FdmSimple3dExtOUJumpSolver::performCalculations``."""
        op = FdmExtOUJumpOp(
            self._solver_desc.mesher,
            self._process,
            self._r_ts,
            _INTEGRO_INTEGRATION_ORDER,
            self._solver_desc.bc_set,
        )
        self._solver = Fdm3DimSolver(self._solver_desc, self._scheme_desc, op)

    def value_at(self, x: float, y: float, z: float) -> float:
        """Interpolate the rolled-back value at ``(x, y, z)``.

        # C++ parity: ``FdmSimple3dExtOUJumpSolver::valueAt``.
        """
        self.calculate()
        assert self._solver is not None
        return self._solver.interpolate_at(x, y, z)


__all__ = ["FdmSimple3dExtOUJumpSolver"]
