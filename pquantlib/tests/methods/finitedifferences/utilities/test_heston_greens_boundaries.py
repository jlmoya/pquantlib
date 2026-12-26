"""QuantLib v1.44.1 fdmhestongreensfct.cpp:66-87, plain variance grid."""

import math

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.methods.finitedifferences.meshers.fdm_mesher_composite import FdmMesherComposite
from pquantlib.methods.finitedifferences.meshers.uniform_1d_mesher import Uniform1dMesher
from pquantlib.methods.finitedifferences.operators.fdm_square_root_fwd_op import TransformationType
from pquantlib.methods.finitedifferences.utilities.fdm_heston_greens_fct import FdmHestonGreensFct
from pquantlib.processes.heston_process import HestonProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.tolerance import tight
from pquantlib.time.date import Date
from pquantlib.time.month import Month


def _greens(leverage: float, sigma: float = 0.3) -> FdmHestonGreensFct:
    today = Date.from_ymd(2, Month.January, 2025)
    dc = Actual365Fixed()
    process = HestonProcess(
        risk_free_rate=FlatForward(today, 0.03, dc),
        dividend_yield=FlatForward(today, 0.0, dc),
        s0=SimpleQuote(100.0),
        v0=0.04,
        kappa=1.0,
        theta=0.04,
        sigma=sigma,
        rho=-0.5,
    )
    grid = FdmMesherComposite(Uniform1dMesher(4.0, 5.0, 3), Uniform1dMesher(0.01, 0.07, 3))
    return FdmHestonGreensFct(grid, process, TransformationType.Plain, leverage)


def test_greens_zero_leverage() -> None:
    values = _greens(0.0).get(1.0, FdmHestonGreensFct.Algorithm.ZeroCorrelation)
    assert math.isnan(values[0])


def test_greens_gaussian_one_year() -> None:
    values = _greens(1.0).get(1.0, FdmHestonGreensFct.Algorithm.Gaussian)
    tight(float(values[0]), 0.0084771836045628383)


def test_greens_gaussian_zero_time() -> None:
    values = _greens(1.0).get(0.0, FdmHestonGreensFct.Algorithm.Gaussian)
    assert math.isnan(values[0])


def test_greens_gaussian_zero_sigma() -> None:
    values = _greens(1.0, sigma=0.0).get(1.0, FdmHestonGreensFct.Algorithm.Gaussian)
    assert len(values) == 9
    assert all(math.isnan(value) for value in values)
