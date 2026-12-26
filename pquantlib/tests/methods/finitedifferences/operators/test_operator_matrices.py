"""Matrices of the composite operators, part by part, against C++."""

from __future__ import annotations

from typing import Any, Final, cast

import numpy as np
import pytest
from scipy.sparse import csr_matrix  # pyright: ignore[reportMissingTypeStubs, reportUnknownVariableType]

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.experimental.finitedifferences.fdm_dupire_1d_op import FdmDupire1dOp
from pquantlib.experimental.finitedifferences.fdm_ext_ou_jump_op import FdmExtOUJumpOp
from pquantlib.experimental.finitedifferences.fdm_extended_ornstein_uhlenbeck_op import (
    FdmExtendedOrnsteinUhlenbeckOp,
)
from pquantlib.experimental.finitedifferences.fdm_kluge_ext_ou_op import FdmKlugeExtOUOp
from pquantlib.experimental.finitedifferences.fdm_zabr_op import FdmZabrOp
from pquantlib.experimental.finitedifferences.glued_1d_mesher import Glued1dMesher
from pquantlib.experimental.processes.ext_ou_with_jumps_process import ExtOUWithJumpsProcess
from pquantlib.experimental.processes.extended_ornstein_uhlenbeck_process import (
    ExtendedOrnsteinUhlenbeckProcess,
)
from pquantlib.experimental.processes.kluge_ext_ou_process import KlugeExtOUProcess
from pquantlib.math import elementwise
from pquantlib.math.array import Array
from pquantlib.math.matrixutilities.sparse_matrix import prod
from pquantlib.methods.finitedifferences.fdm_boundary_condition import BoundaryConditionSide
from pquantlib.methods.finitedifferences.meshers.fdm_mesher_composite import FdmMesherComposite
from pquantlib.methods.finitedifferences.meshers.uniform_1d_mesher import Uniform1dMesher
from pquantlib.methods.finitedifferences.operators.fdm_2d_black_scholes_op import Fdm2dBlackScholesOp
from pquantlib.methods.finitedifferences.operators.fdm_black_scholes_op import FdmBlackScholesOp
from pquantlib.methods.finitedifferences.operators.fdm_linear_op_composite import (
    FdmLinearOpComposite,
    MatrixDecomposition,
)
from pquantlib.methods.finitedifferences.operators.fdm_ornstein_uhlenbeck_op import FdmOrnsteinUhlenbeckOp
from pquantlib.methods.finitedifferences.utilities.fdm_dirichlet_boundary import FdmDirichletBoundary
from pquantlib.processes.black_scholes_merton_process import BlackScholesMertonProcess
from pquantlib.processes.ornstein_uhlenbeck_process import OrnsteinUhlenbeckProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.black_constant_vol import BlackConstantVol
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.reference_reader import load
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from tests.outcomes import check, outcome

_EXPECTED: Final[dict[str, Any]] = {
    c["name"]: c["expected"]
    for c in load("java/methods/finitedifferences/operators/operator/matrices")["cases"]
}
_TODAY: Final = Date.from_ymd(16, Month.September, 2015)


def _flat(rate: float) -> FlatForward:
    return FlatForward(_TODAY, SimpleQuote(rate), Actual365Fixed())


def _process(spot: float, vol: float) -> BlackScholesMertonProcess:
    surface = BlackConstantVol(
        reference_date=_TODAY, calendar=NullCalendar(), volatility=vol, day_counter=Actual365Fixed()
    )
    return BlackScholesMertonProcess(
        x0=SimpleQuote(spot), dividend_ts=_flat(0.02), risk_free_ts=_flat(0.05), black_vol_ts=surface
    )


def _ou(speed: float, vol: float) -> ExtendedOrnsteinUhlenbeckProcess:
    return ExtendedOrnsteinUhlenbeckProcess(speed, vol, 0.0, lambda t: 0.1 * t)


def _kluge() -> ExtOUWithJumpsProcess:
    return ExtOUWithJumpsProcess(_ou(1.0, 0.3), y0=0.0, beta=4.0, jump_intensity=2.0, eta=4.0)


def _mesher(*grids: tuple[float, float, int]) -> FdmMesherComposite:
    return FdmMesherComposite(*[Uniform1dMesher(a, b, n) for a, b, n in grids])


def _jump_mesher() -> FdmMesherComposite:
    return _mesher((-1.0, 1.0, 4), (0.0, 1.5, 4))


def _operator(name: str) -> MatrixDecomposition:
    one = _mesher((4.0, 5.0, 5))
    rates = _flat(0.05)
    match name:
        case "Black-Scholes":
            return FdmBlackScholesOp(one, _process(100.0, 0.2), 100.0)
        case "Ornstein-Uhlenbeck":
            process = OrnsteinUhlenbeckProcess(speed=0.8, vol=0.3, x0=0.1, level=0.2)
            return FdmOrnsteinUhlenbeckOp(_jump_mesher(), process, rates, 1)
        case "two assets":
            mesher = _mesher((4.0, 5.0, 4), (3.0, 5.0, 3))
            return Fdm2dBlackScholesOp(mesher, _process(100.0, 0.2), _process(50.0, 0.3), 0.5, 1.0)
        case "Dupire":
            return FdmDupire1dOp(one, np.array([0.1 + 0.05 * i for i in range(5)]))
        case "ZABR":
            return FdmZabrOp(_mesher((0.01, 0.05, 4), (0.1, 0.4, 3)), 0.7, 0.4, -0.3, 0.8)
        case "extended Ornstein-Uhlenbeck":
            return FdmExtendedOrnsteinUhlenbeckOp(one, _ou(1.0, 0.3), rates)
        case "jumps":
            return FdmExtOUJumpOp(_jump_mesher(), _kluge(), rates, 8)
        case _:
            mesher = _mesher((-1.0, 1.0, 3), (0.0, 1.0, 3), (-0.5, 1.0, 3))
            return FdmKlugeExtOUOp(mesher, KlugeExtOUProcess(0.4, _kluge(), _ou(0.5, 0.25)), rates, 8)


def _dense(m: csr_matrix) -> Array:
    return np.asarray(cast("Any", m).toarray(), dtype=np.float64)


@pytest.mark.parametrize("name", [name for name in _EXPECTED if name != "messages"])
def test_matrices(name: str) -> None:
    op = _operator(name)
    composite = cast("FdmLinearOpComposite", op)
    composite.set_time(0.25, 0.5)
    parts, total = op.to_matrix_decomp(), op.to_matrix()
    check([_dense(m) for m in parts], _EXPECTED[name]["parts"], name)
    check(_dense(total), _EXPECTED[name]["sum"], name)
    x = elementwise.sin(np.arange(_dense(total).shape[0], dtype=np.float64))
    # rows add up to about zero from terms of the size of 20
    np.testing.assert_allclose(prod(total, x), composite.apply(x), rtol=1e-12, atol=1e-13)


def test_messages() -> None:
    mesher = _jump_mesher()
    boundary = FdmDirichletBoundary(mesher, 0.0, 0, BoundaryConditionSide.UPPER)
    wide = csr_matrix(np.array([[0.0, 2.0, 0.0], [0.0, 0.0, 3.0]]))
    left, right = Uniform1dMesher(0.0, 1.5, 4), Uniform1dMesher(1.25, 2.0, 4)
    actual = {
        "no matrix": outcome(lambda: MatrixDecomposition().to_matrix()),
        "boundary": outcome(lambda: FdmExtOUJumpOp(mesher, _kluge(), _flat(0.05), 8, [boundary]).to_matrix()),
        "product": outcome(lambda: prod(wide, np.ones(2))),
        "glued": outcome(lambda: Glued1dMesher(left, right)),
        "wide": prod(wide, np.ones(3)),
    }
    assert actual.keys() == _EXPECTED["messages"].keys()
    check(actual, _EXPECTED["messages"])
