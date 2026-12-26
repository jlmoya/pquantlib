"""FdmExtOUJumpOp — FD operator for the Kluge ExtOU + jump SDE.

# C++ parity: ql/experimental/finitedifferences/fdmextoujumpop.{hpp,cpp}
# (v1.42.1).

For the two-factor Kluge ExtOU + jump process

    dX_t = a(b(t) - X_t) dt + sigma dW_t
    dY_t = -beta Y_{t-} dt + J_t dN_t,    omega(J) = eta exp(-eta J)

the PDE features an integro-differential cross-coupling: jumps in
``Y`` translate continuous PDF over ``Y'`` via the partial integral

    integro(f)(y) = lambda * (integral f(y' + y) omega(y') dy' - f(y)).

The C++ implementation discretises this with Gauss-Laguerre
quadrature of order ``integroIntegrationOrder`` (rule for x in [0, inf)
weighted by exp(-x); we factor the weight back out and use ys = y +
yInt/eta as the shifted query points). It interpolates linearly
into the Y-mesh using ``upper_bound``.

The Python port does the same with its
:class:`~pquantlib.math.integrals.gaussian_quadrature.GaussLaguerreIntegration`.
"""

from __future__ import annotations

from bisect import bisect_right
from typing import final

import numpy as np
from scipy.sparse import (  # pyright: ignore[reportMissingTypeStubs, reportUnknownVariableType]
    csr_matrix,
    eye,  # pyright: ignore[reportUnknownVariableType]
    kron,  # pyright: ignore[reportUnknownVariableType]
    lil_matrix,
)

from pquantlib import qassert
from pquantlib.experimental.finitedifferences.fdm_extended_ornstein_uhlenbeck_op import (
    FdmExtendedOrnsteinUhlenbeckOp,
)
from pquantlib.experimental.processes.ext_ou_with_jumps_process import (
    ExtOUWithJumpsProcess,
)
from pquantlib.math import ieee
from pquantlib.math.array import Array
from pquantlib.math.integrals.gaussian_quadrature import GaussLaguerreIntegration
from pquantlib.math.matrixutilities.sparse_matrix import prod
from pquantlib.methods.finitedifferences.fdm_boundary_condition import FdmBoundaryConditionSet
from pquantlib.methods.finitedifferences.meshers.fdm_mesher import FdmMesher
from pquantlib.methods.finitedifferences.operators.fdm_linear_op_composite import MatrixDecomposition
from pquantlib.methods.finitedifferences.operators.first_derivative_op import (
    FirstDerivativeOp,
)
from pquantlib.methods.finitedifferences.operators.triple_band_linear_op import (
    TripleBandLinearOp,
)
from pquantlib.termstructures.yield_term_structure import YieldTermStructure


@final
class FdmExtOUJumpOp(MatrixDecomposition):
    """FD operator for the Kluge ExtOU + jump SDE (2-factor).

    # C++ parity: ``class FdmExtOUJumpOp : public FdmLinearOpComposite``.

    The operator is composed of three parts:

    * ``ouOp`` — pure ExtendedOU op along direction 0.
    * ``dyMap`` — first-derivative along direction 1 times ``-beta * y``
      (jump factor mean-reversion).
    * ``integroPart`` — sparse integro term for jumps (off-direction).
    """

    def __init__(
        self,
        mesher: FdmMesher,
        process: ExtOUWithJumpsProcess,
        r_ts: YieldTermStructure,
        integro_integration_order: int = 32,
        bc_set: FdmBoundaryConditionSet = (),
    ) -> None:
        """Build the operator.

        As in C++ the boundary conditions are not applied; they only make the
        operator refuse to give its matrix.
        """
        self._bc_set: FdmBoundaryConditionSet = bc_set
        self._mesher: FdmMesher = mesher
        self._process: ExtOUWithJumpsProcess = process
        self._r_ts: YieldTermStructure = r_ts
        self._integro_order: int = integro_integration_order

        # X (direction 0) op uses the embedded ExtendedOU process.
        self._ou_op: FdmExtendedOrnsteinUhlenbeckOp = FdmExtendedOrnsteinUhlenbeckOp(
            mesher,
            process.get_extended_ornstein_uhlenbeck_process(),
            r_ts,
            direction=0,
        )

        # Y-axis mean reversion drift: D_y times -beta * y.
        y_drift = -process.beta() * mesher.locations(1)
        self._dy_map: TripleBandLinearOp = FirstDerivativeOp(1, mesher).mult(y_drift)

        # Pre-build the sparse integro part.
        self._integro_part: csr_matrix = self._build_integro_part()

    def _build_integro_part(self) -> csr_matrix:
        """Build the sparse integro matrix.

        # C++ parity: constructor body in fdmextoujumpop.cpp:74-101.

        For each grid node `i` with y-coordinate `y`:
        * diag entry receives ``-lambda``.
        * for each Gauss-Laguerre node ``yInt[k]`` with weight ``w[k]``,
          we form ``ys = y + yInt[k] / eta`` and find its location
          ``l`` such that ``yLoc[l] < ys <= yLoc[l+1]`` (clamp at end).
          We split the weighted contribution
          ``exp(-yInt[k]) * w[k] * lambda``
          between the linear-interpolation neighbours.
        """
        eta = self._process.eta()
        lam = self._process.jump_intensity()

        gauss_laguerre = GaussLaguerreIntegration(self._integro_order)
        nodes = gauss_laguerre.x()
        weights = gauss_laguerre.weights()

        layout = self._mesher.layout()
        n = layout.size()
        dim_y = layout.dim()[1]

        # On a product grid all slices have identical jump weights. Build one
        # slice in quadrature order, then repeat it with the x index fastest.
        stride = layout.spacing()[1]
        locations = self._mesher.locations(1)
        slices = locations.reshape(-1, dim_y, stride)
        y_loc = slices[-1, :, -1]
        separable = bool(np.all(slices == y_loc[None, :, None]))
        if separable:
            locations = y_loc
        integro = lil_matrix((locations.size, locations.size))
        step = 1 if separable else stride
        points: list[float] = y_loc.tolist()
        for diag in range(locations.size):
            y = float(locations[diag])
            integro[diag, diag] -= lam
            y_index = diag // step % dim_y

            for k in range(nodes.size):
                weight = ieee.exp(-float(nodes[k])) * float(weights[k])

                ys = y + float(nodes[k]) / eta
                el = max(0, bisect_right(points, ys, 0, dim_y - 1) - 1)
                s = (ys - points[el]) / (points[el + 1] - points[el])

                lower_neigh = diag + step * (el - y_index)
                integro[diag, lower_neigh] += weight * lam * (1.0 - s)
                integro[diag, lower_neigh + step] += weight * lam * s

        if separable:
            block = kron(integro, eye(stride), format="csr")
            return csr_matrix(kron(eye(n // (stride * dim_y)), block, format="csr"))
        return csr_matrix(integro.tocsr())

    # --- composite interface --------------------------------------------

    def size(self) -> int:
        """Number of directions in the operator.

        # C++ parity: ``size`` returns count of mesh axes.
        """
        return len(self._mesher.layout().dim())

    def set_time(self, t1: float, t2: float) -> None:
        """Recompute time-dependent coefficients.

        # C++ parity: ``setTime`` only updates the inner ExtOU op
        # (the dyMap + integroPart are time-independent).
        """
        self._ou_op.set_time(t1, t2)

    def apply(self, r: Array) -> Array:
        """Full apply: ouOp.apply + dyMap.apply + integro(r).

        # C++ parity: ``apply``.
        """
        return self._ou_op.apply(r) + self._dy_map.apply(r) + self._integro(r)

    def apply_mixed(self, r: Array) -> Array:
        """Cross-direction apply = integro term (off-diagonal).

        # C++ parity: ``apply_mixed`` returns ``integro(r)``.
        """
        return self._integro(r)

    def apply_direction(self, direction: int, r: Array) -> Array:
        """Apply only the ``direction``-axis part.

        # C++ parity: direction==0 -> ouOp; ==1 -> dyMap; else 0.
        """
        if direction == 0:
            return self._ou_op.apply_direction(0, r)
        if direction == 1:
            return self._dy_map.apply(r)
        return np.zeros(r.size, dtype=np.float64)

    def solve_splitting(self, direction: int, r: Array, a: float) -> Array:
        """Solve ``(I + a * L_dir) x = r`` along the given direction.

        # C++ parity: direction==0 -> ouOp.solve_splitting;
        # ==1 -> dyMap.solve_splitting; else returns r unchanged.
        """
        if direction == 0:
            return self._ou_op.solve_splitting(0, r, a)
        if direction == 1:
            return self._dy_map.solve_splitting(r, a, 1.0)
        return r

    def preconditioner(self, r: Array, dt: float) -> Array:
        """Preconditioner via direction-0 splitting solve.

        # C++ parity: ``preconditioner`` always uses direction 0.
        """
        return self._ou_op.solve_splitting(0, r, dt)

    def _integro(self, r: Array) -> Array:
        """Sparse matrix-vector with the integro part."""
        return prod(self._integro_part, r)

    def to_matrix_decomp(self) -> list[csr_matrix]:
        """# C++ parity: ``FdmExtOUJumpOp::toMatrixDecomp``."""
        qassert.require(len(self._bc_set) == 0, "boundary conditions are not supported")
        return [self._ou_op.to_matrix_decomp()[0], self._dy_map.to_matrix(), self._integro_part]


__all__ = ["FdmExtOUJumpOp"]
