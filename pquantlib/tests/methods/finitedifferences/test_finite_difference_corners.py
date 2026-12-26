"""Values and messages of the finite-difference classes at their limits.

References: ``migration-harness/cpp/probes/java/methods/finitedifferences/finite_difference_{values,messages}_probe.cpp``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Final

import numpy as np
import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.experimental.finitedifferences.fdm_extended_ornstein_uhlenbeck_op import (
    FdmExtendedOrnsteinUhlenbeckOp,
)
from pquantlib.experimental.processes.extended_ornstein_uhlenbeck_process import (
    ExtendedOrnsteinUhlenbeckProcess,
)
from pquantlib.math.array import Array
from pquantlib.methods.finitedifferences.meshers.concentrating_1d_mesher import Concentrating1dMesher
from pquantlib.methods.finitedifferences.meshers.fdm_heston_variance_mesher import (
    FdmHestonLocalVolatilityVarianceMesher,
    FdmHestonVarianceMesher,
)
from pquantlib.methods.finitedifferences.meshers.fdm_mesher_composite import FdmMesherComposite
from pquantlib.methods.finitedifferences.meshers.uniform_1d_mesher import Uniform1dMesher
from pquantlib.methods.finitedifferences.operators.fdm_2d_black_scholes_op import Fdm2dBlackScholesOp
from pquantlib.methods.finitedifferences.operators.fdm_bates_op import FdmBatesOp
from pquantlib.methods.finitedifferences.operators.fdm_cir_op import FdmCIROp
from pquantlib.methods.finitedifferences.operators.fdm_heston_fwd_op import FdmHestonFwdOp
from pquantlib.methods.finitedifferences.operators.fdm_heston_hull_white_op import FdmHestonHullWhiteOp
from pquantlib.methods.finitedifferences.operators.fdm_heston_op import FdmHestonOp
from pquantlib.methods.finitedifferences.operators.fdm_linear_op_composite import (
    FdmLinearOpComposite,
    MatrixDecomposition,
)
from pquantlib.methods.finitedifferences.operators.fdm_ornstein_uhlenbeck_op import FdmOrnsteinUhlenbeckOp
from pquantlib.methods.finitedifferences.operators.fdm_sabr_op import FdmSabrOp
from pquantlib.methods.finitedifferences.operators.fdm_square_root_fwd_op import FdmSquareRootFwdOp
from pquantlib.methods.finitedifferences.operators.nine_point_linear_op import NinePointLinearOp
from pquantlib.methods.finitedifferences.operators.triple_band_linear_op import TripleBandLinearOp
from pquantlib.methods.finitedifferences.tridiagonal_operator import TridiagonalOperator
from pquantlib.methods.finitedifferences.utilities.fdm_dirichlet_boundary import (
    BoundaryConditionSide,
    FdmDirichletBoundary,
)
from pquantlib.methods.finitedifferences.utilities.fdm_time_dep_dirichlet_boundary import (
    FdmTimeDepDirichletBoundary,
)
from pquantlib.methods.finitedifferences.utilities.gbsm_rnd_calculator import GBSMRNDCalculator
from pquantlib.methods.finitedifferences.utilities.smile_section_rnd_calculator import (
    SmileSectionRNDCalculator,
)
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.processes.bates_process import BatesProcess
from pquantlib.processes.cox_ingersoll_ross_process import CoxIngersollRossProcess
from pquantlib.processes.generalized_black_scholes_process import GeneralizedBlackScholesProcess
from pquantlib.processes.heston_process import HestonProcess
from pquantlib.processes.hull_white_process import HullWhiteProcess
from pquantlib.processes.ornstein_uhlenbeck_process import OrnsteinUhlenbeckProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.black_constant_vol import BlackConstantVol
from pquantlib.termstructures.volatility.equity_fx.black_variance_surface import (
    BlackVarianceSurface,
    Extrapolation,
)
from pquantlib.termstructures.volatility.equity_fx.black_vol_term_structure import BlackVolTermStructure
from pquantlib.termstructures.volatility.equity_fx.local_constant_vol import LocalConstantVol
from pquantlib.termstructures.volatility.flat_smile_section import FlatSmileSection
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.termstructures.yield_.interpolated_discount_curve import InterpolatedDiscountCurve
from pquantlib.testing.reference_reader import load
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from tests.outcomes import check, outcome

_ROOT: Final = "java/methods/finitedifferences/finite/difference/"
_VALUES: Final[dict[str, Any]] = {c["name"]: c["expected"] for c in load(_ROOT + "values")["cases"]}
_MESSAGES: Final[dict[str, Any]] = {c["name"]: c["expected"] for c in load(_ROOT + "messages")["cases"]}
_TODAY: Final = Date.from_ymd(16, Month.September, 2015)
_DC: Final = Actual365Fixed()
_LOWER: Final = BoundaryConditionSide.LOWER
_UPPER: Final = BoundaryConditionSide.UPPER


@pytest.fixture(autouse=True)
def _today() -> None:  # pyright: ignore[reportUnusedFunction]
    ObservableSettings().evaluation_date = _TODAY


def _flat(rate: float) -> FlatForward:
    return FlatForward.from_rate(_TODAY, rate, _DC)


def _process(
    vol: float | BlackVolTermStructure, q: float = 0.01, r: float = 0.03
) -> GeneralizedBlackScholesProcess:
    surface = (
        vol
        if isinstance(vol, BlackVolTermStructure)
        else BlackConstantVol(reference_date=_TODAY, calendar=NullCalendar(), volatility=vol, day_counter=_DC)
    )
    return GeneralizedBlackScholesProcess(
        x0=SimpleQuote(100.0), dividend_ts=_flat(q), risk_free_ts=_flat(r), black_vol_ts=surface
    )


def _heston(v0: float = 0.04, kappa: float = 1.5, theta: float = 0.05, sigma: float = 0.4, rho: float = -0.6) -> HestonProcess:
    return HestonProcess(
        risk_free_rate=_flat(0.03), dividend_yield=_flat(0.01), s0=SimpleQuote(100.0), v0=v0, kappa=kappa, theta=theta,
        sigma=sigma, rho=rho,
    )


def _bates() -> BatesProcess:
    return BatesProcess(
        risk_free_rate=_flat(0.03), dividend_yield=_flat(0.01), s0=SimpleQuote(100.0), v0=0.04, kappa=1.5, theta=0.05,
        sigma=0.4, rho=-0.6, lambda_=0.3, nu=-0.1, delta=0.2,
    )


def _grid(low: float, high: float) -> FdmMesherComposite:
    return FdmMesherComposite(Uniform1dMesher(4.0, 5.2, 5), Uniform1dMesher(low, high, 4))


def _surface(
    days: list[int], strikes: list[float], vols: list[list[float]], extrapolation: str, extrapolate: bool
) -> BlackVarianceSurface:
    policy = Extrapolation[extrapolation]
    surface = BlackVarianceSurface(
        reference_date=_TODAY, calendar=NullCalendar(), dates=[_TODAY + d for d in days], strikes=strikes,
        black_vol_matrix=np.array(vols), day_counter=_DC, lower_extrapolation=policy, upper_extrapolation=policy,
    )
    if extrapolate:
        surface.enable_extrapolation()
    return surface


@pytest.mark.parametrize(
    ("name", "v0", "kappa", "theta", "sigma", "maturity", "size", "steps", "epsilon", "mixing"),
    [
        ("usual", 0.04, 1.5, 0.05, 0.4, 1.0, 10, 10, 1.0e-4, 1.0),
        ("much volatility", 0.04, 3.0, 0.04, 1.2, 2.0, 25, 10, 1.0e-4, 0.9),
        ("little volatility", 0.09, 1.0, 0.09, 1.0e-2, 1.0, 10, 10, 1.0e-4, 1.0),
        ("hardly any volatility", 0.09, 1.0, 0.09, 1.0e-3, 1.0, 10, 10, 1.0e-4, 1.0),
        ("no volatility", 0.09, 1.0, 0.09, 1.0e-6, 8.0, 10, 10, 1.0e-4, 1.0),
        ("start above", 0.3, 5.0, 0.04, 0.3, 1.0, 15, 5, 1.0e-3, 1.0),
        ("start above, little volatility", 0.3, 5.0, 0.04, 0.02, 1.0, 15, 5, 1.0e-3, 1.0),
        ("start below, little volatility", 0.01, 5.0, 0.09, 0.02, 1.0, 15, 5, 1.0e-3, 1.0),
        ("start on the bound of two cells", 0.09, 1.0, 0.09, 1.0e-6, 8.0, 11, 10, 1.0e-4, 1.0),
    ],
)
def test_variance_meshers(
    name: str, v0: float, kappa: float, theta: float, sigma: float, maturity: float, size: int, steps: int,
    epsilon: float, mixing: float,
) -> None:
    process = _heston(v0, kappa, theta, sigma, -0.5)
    leverage = LocalConstantVol(reference_date=_TODAY, volatility=0.8, day_counter=_DC)
    plain = FdmHestonVarianceMesher(size, process, maturity, steps, epsilon, mixing)
    local = FdmHestonLocalVolatilityVarianceMesher(size, process, leverage, maturity, steps, epsilon, mixing)
    for kind, mesher in (("variance, ", plain), ("local variance, ", local)):
        seen = {"locations": mesher.locations(), "vola": mesher.vola_estimate()}
        check(seen, _VALUES[kind + name], kind + name)


def test_jumps_near_a_boundary() -> None:
    grid = _grid(0.01, 0.1)
    a = np.array([1.0 + 0.25 * i * (i % 3) for i in range(20)])
    free = FdmBatesOp(grid, _bates(), [], 12)
    free.set_time(0.1, 0.2)
    check(free.apply(a), _VALUES["Bates, no boundary"], "Bates, no boundary")
    both = [FdmDirichletBoundary(grid, 0.5, 0, _LOWER), FdmDirichletBoundary(grid, 2.5, 0, _UPPER)]
    bound = FdmBatesOp(grid, _bates(), both, 12)
    bound.set_time(0.1, 0.2)
    check(bound.apply(a), _VALUES["Bates, boundaries"], "Bates, boundaries")
    check(bound.apply_mixed(a), _VALUES["Bates, boundaries, mixed"], "Bates, boundaries, mixed")

    along = FdmTimeDepDirichletBoundary(
        grid, 0, _UPPER, values_on_boundary=lambda t: np.array([t * (i + 1) for i in range(4)])
    )
    along.set_time(0.75)
    b = a.copy()
    along.apply_after_applying(b)
    check(b, _VALUES["boundary, values along it"], "boundary, values along it")


def test_inverse_distribution() -> None:
    surface = _surface(
        [365], [50.0, 100.0, 150.0], [[0.35], [0.25], [0.2]], "InterpolatorDefaultExtrapolation", True
    )
    calculator = GBSMRNDCalculator(_process(surface))
    check([calculator.invcdf(q, 1.0) for q in (0.01, 0.1, 0.5, 0.75, 0.99)], _VALUES["inverse distribution"])


@pytest.mark.parametrize("extrapolate", [True, False])
def test_distributions_inside_and_outside_of_the_surface(extrapolate: bool) -> None:
    strikes = [40.0, 80.0, 100.0, 120.0, 200.0]
    vols = [[0.25 - 0.0006 * (k - 100.0) + 0.01 * j for j in range(3)] for k in strikes]
    surface = _surface([182, 365, 1095], strikes, vols, "ConstantExtrapolation", extrapolate)
    calculator = GBSMRNDCalculator(_process(surface, q=0.02, r=0.05))
    times = (0.0, 0.25, 1.0, 2.7, 4.0)
    levels = (40.02, 90.0, 100.0, 130.0, 199.9, 230.0)
    quantiles = (0.0, 0.05, 0.3, 0.5, 0.8, 0.97, 1.0)
    seen = {
        "pdf": [outcome(lambda: calculator.pdf(k, t)) for t in times for k in levels],  # noqa: B023
        "cdf": [outcome(lambda: calculator.cdf(k, t)) for t in times for k in levels],  # noqa: B023
        "invcdf": [outcome(lambda: calculator.invcdf(q, t)) for t in times for q in quantiles],  # noqa: B023
    }
    name = "distribution, " + ("extrapolated" if extrapolate else "not extrapolated")
    check(seen, _VALUES[name], name)


def test_tridiagonal_operators_have_numbers_of_their_own() -> None:
    mid = np.full(3, 4.0)
    op = TridiagonalOperator(low=np.full(2, 1.0), mid=mid, high=np.full(2, 2.0))
    copy = TridiagonalOperator(low=op.lower_diagonal(), mid=op.diagonal(), high=op.upper_diagonal())
    op.set_first_row(8.0, 0.5)
    seen = {"given": mid, "changed": op.diagonal(), "copied": copy.diagonal()}
    check(seen, _VALUES["tridiagonal, copies"])


def _tridiagonal(first: float, second: float) -> TridiagonalOperator:
    op = TridiagonalOperator(3)
    op.set_first_row(first, 1.0)
    op.set_mid_row(1, 1.0, second, 1.0)
    op.set_last_row(1.0, 4.0)
    return op


def _tridiagonal_operators() -> dict[str, Callable[[], object]]:
    def endless() -> object:
        """Rows that are equal, with values that are not: every iteration adds the same amount."""
        op = TridiagonalOperator(2)
        op.set_first_row(1.0, 1.0)
        op.set_last_row(1.0, 1.0)
        return op.sor(np.array([1.0, 0.0]), 1.0e-4)

    def array(size: int, value: float = 0.0) -> Array:
        return np.full(size, value)

    return {
        "one row": lambda: TridiagonalOperator(1),
        "low": lambda: TridiagonalOperator(low=array(3), mid=array(3), high=array(2)),
        "high": lambda: TridiagonalOperator(low=array(2), mid=array(3), high=array(1)),
        "middle row 0": lambda: _tridiagonal(4.0, 4.0).set_mid_row(0, 1.0, 1.0, 1.0),
        "middle row 2": lambda: _tridiagonal(4.0, 4.0).set_mid_row(2, 1.0, 1.0, 1.0),
        "apply without rows": lambda: TridiagonalOperator().apply_to(array(3)),
        "apply": lambda: _tridiagonal(4.0, 4.0).apply_to(array(4)),
        "solve without rows": lambda: TridiagonalOperator().solve_for(array(3)),
        "solve": lambda: _tridiagonal(4.0, 4.0).solve_for(array(2)),
        "first element": lambda: _tridiagonal(0.0, 4.0).solve_for(array(3, 1.0)),
        "first element almost zero": lambda: _tridiagonal(1.0e-30, 4.0).solve_for(array(3, 1.0)),
        "singular": lambda: _tridiagonal(2.0, 0.5).solve_for(array(3, 1.0)),
        "SOR without rows": lambda: TridiagonalOperator().sor(array(3), 1.0e-4),
        "SOR": lambda: _tridiagonal(4.0, 4.0).sor(array(2), 1.0e-4),
        "SOR, tolerance": endless,
    }


class _PlainOperator(MatrixDecomposition):
    """Nothing else than what has to be written."""

    def size(self) -> int:
        return 1

    def set_time(self, t1: float, t2: float) -> None:
        pass

    def apply(self, r: Array) -> Array:
        return r

    def apply_mixed(self, r: Array) -> Array:
        return r

    def apply_direction(self, direction: int, r: Array) -> Array:
        return r

    def solve_splitting(self, direction: int, r: Array, dt: float) -> Array:
        return r

    def preconditioner(self, r: Array, dt: float) -> Array:
        return r


def _operators() -> dict[str, Callable[[], object]]:
    variance = _grid(0.01, 0.1)
    three = FdmMesherComposite(
        Uniform1dMesher(4.0, 5.2, 5), Uniform1dMesher(0.01, 0.1, 4), Uniform1dMesher(-0.1, 0.1, 3)
    )
    hull_white = HullWhiteProcess(_flat(0.03), 0.1, 0.01)
    cir = CoxIngersollRossProcess(0.2, 0.1, 0.05, 0.04)
    composites: dict[str, tuple[FdmLinearOpComposite, int, int]] = {
        "Heston": (FdmHestonOp(variance, _heston()), 20, 2),
        "Heston forward": (FdmHestonFwdOp(variance, _heston()), 20, 2),
        "Heston Hull-White": (FdmHestonHullWhiteOp(three, _heston(), hull_white, 0.3), 60, 3),
        "SABR": (FdmSabrOp(_grid(-2.0, 0.0), _flat(0.03), 100.0, 0.3, 0.5, 0.4, -0.2), 20, 2),
        "two assets": (Fdm2dBlackScholesOp(_grid(4.0, 5.2), _process(0.2), _process(0.3), 0.4, 1.0), 20, 2),
        "CIR": (FdmCIROp(variance, cir, _process(0.2), 0.3, 100.0), 20, 2),
    }
    cases: dict[str, Callable[[], object]] = {}
    for name, (op, size, direction) in composites.items():
        op.set_time(0.1, 0.2)
        ones = np.ones(size)
        cases[name + ", apply"] = lambda op=op, d=direction, r=ones: op.apply_direction(d, r)
        cases[name + ", solve"] = lambda op=op, d=direction, r=ones: op.solve_splitting(d, r, 0.5)

    curve = InterpolatedDiscountCurve([_TODAY, _TODAY + 365], [1.0, 0.97], _DC)
    line = FdmMesherComposite(Uniform1dMesher(-0.5, 0.5, 5))
    extended = ExtendedOrnsteinUhlenbeckProcess(1.0, 0.2, 0.0, lambda x: x)
    bates = FdmBatesOp(variance, _bates(), [], 12)
    moving = FdmTimeDepDirichletBoundary(variance, 0, _UPPER, value_on_boundary=lambda _: 1.0)
    other = FdmBatesOp(variance, _bates(), [moving], 12)
    other.set_time(0.1, 0.2)
    root = FdmSquareRootFwdOp(FdmMesherComposite(Uniform1dMesher(0.01, 0.1, 5)), 1.5, 0.05, 0.4, 0)
    bands = TripleBandLinearOp(0, variance)
    return cases | {
        "Heston Hull-White, correlation": lambda: FdmHestonHullWhiteOp(three, _heston(), hull_white, 0.9),
        "Ornstein-Uhlenbeck, after the end of the curve": lambda: FdmOrnsteinUhlenbeckOp(
            line, OrnsteinUhlenbeckProcess(1.0, 0.2), curve
        ).set_time(1.5, 2.0),
        "extended Ornstein-Uhlenbeck, after the end of the curve": lambda: FdmExtendedOrnsteinUhlenbeckOp(
            line, extended, curve
        ).set_time(1.5, 2.0),
        "Bates, matrix": bates.to_matrix,
        "Bates, matrices": bates.to_matrix_decomp,
        "Bates, boundary that is not constant": lambda: other.apply(np.ones(20)),
        "matrices that nobody wrote": lambda: _PlainOperator().to_matrix_decomp(),
        "matrix that nobody wrote": lambda: _PlainOperator().to_matrix(),
        "square root, index": lambda: root.v(7),
        "nine points": lambda: NinePointLinearOp(0, 1, variance).apply(np.zeros(19)),
        "three bands": lambda: bands.apply(np.zeros(19)),
        "three bands, solve": lambda: bands.solve_splitting(np.zeros(19), 1.0, 1.0),
        "three bands, multiply": lambda: bands.mult_r(np.zeros(19)),
    }


def _meshers_and_utilities() -> dict[str, Callable[[], object]]:
    variance = _grid(0.01, 0.1)

    def boundary_of_another_size() -> object:
        boundary = FdmTimeDepDirichletBoundary(variance, 0, _LOWER, values_on_boundary=lambda _: np.ones(3))
        boundary.set_time(0.5)
        return boundary.apply_after_applying(np.zeros(20))

    def no_interval() -> object:
        """A smile that has arbitrage: every strike below the forward has a probability above the asked one."""
        surface = _surface(
            [365], [1.0e-6, 100.0, 1.0e6], [[5.0], [0.2], [0.2]], "InterpolatorDefaultExtrapolation", True
        )
        return GBSMRNDCalculator(_process(surface)).invcdf(1.0e-3, 1.0)

    flat_smile = FlatSmileSection(exercise_time=1.0, volatility=0.2, day_counter=_DC)
    return {
        "mesher, end": lambda: Concentrating1dMesher(1.0, 1.0, 10),
        "mesher, point": lambda: Concentrating1dMesher(0.0, 1.0, 10, (1.5, 0.1)),
        "mesher, density": lambda: Concentrating1dMesher(0.0, 1.0, 10, (0.5, -0.1)),
        "mesher, density without point": lambda: Concentrating1dMesher(0.0, 1.0, 10, (None, -0.1)),
        "mesher, no density": lambda: Concentrating1dMesher(0.0, 1.0, 10, (0.5, None)),
        "mesher, no point": lambda: Concentrating1dMesher(0.0, 1.0, 10, (None, None), True),
        "boundary, wrong size": boundary_of_another_size,
        "boundary, no values": lambda: FdmTimeDepDirichletBoundary(variance, 0, _LOWER).set_time(0.5),
        "smile without level": lambda: SmileSectionRNDCalculator(flat_smile).invcdf(0.5, 1.0),
        "no interval": no_interval,
    }


def test_messages() -> None:
    def raised(f: Callable[[], object]) -> str:
        result = outcome(f)
        return result if isinstance(result, str) else "no error"

    cases = {"tridiagonal, " + name: f for name, f in _tridiagonal_operators().items()}
    cases |= _operators() | _meshers_and_utilities()
    assert {name: raised(f) for name, f in cases.items()} == _MESSAGES
