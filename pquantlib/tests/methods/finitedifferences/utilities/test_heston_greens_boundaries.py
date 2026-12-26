"""QuantLib v1.44.1 fdmhestongreensfct.cpp:63-105, including variance transforms."""

import math
from typing import cast

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.methods.finitedifferences.meshers.fdm_mesher_composite import FdmMesherComposite
from pquantlib.methods.finitedifferences.meshers.uniform_1d_mesher import Uniform1dMesher
from pquantlib.methods.finitedifferences.operators.fdm_square_root_fwd_op import TransformationType
from pquantlib.methods.finitedifferences.utilities.fdm_heston_greens_fct import (
    FdmHestonGreensFct,
    FdmHestonGreensFctAlgorithm,
)
from pquantlib.processes.heston_process import HestonProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.tolerance import tight
from pquantlib.time.date import Date
from pquantlib.time.month import Month


def _greens(
    leverage: float, sigma: float = 0.3, transform: TransformationType = TransformationType.Plain
) -> FdmHestonGreensFct:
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
    return FdmHestonGreensFct(grid, process, transform, leverage)


def test_greens_zero_leverage() -> None:
    values = _greens(0.0).get(1.0, FdmHestonGreensFct.Algorithm.ZeroCorrelation)
    assert math.isnan(values[0])


@pytest.mark.parametrize("transform", [TransformationType.Plain, TransformationType.Power, TransformationType.Log])
@pytest.mark.parametrize(
    ("sigma", "t", "diagnostic"),
    [
        (0.0, 1.0, "Degrees of freedom argument is inf, but must be > 0 !"),
        (0.3, 0.0, "Non centrality parameter is inf, but must be > 0, and a countable value such that x+1 != x"),
    ],
    ids=["zero-sigma", "zero-time"],
)
def test_greens_zero_correlation_rejects_infinite_parameters(
    transform: TransformationType, sigma: float, t: float, diagnostic: str
) -> None:
    # QuantLib v1.44.1 squarerootprocessrndcalculator.cpp:34-42 constructs the distribution before the PDF.
    greens = _greens(1.0, sigma=sigma, transform=transform)
    with pytest.raises(LibraryException) as error:
        greens.get(t, FdmHestonGreensFct.Algorithm.ZeroCorrelation)
    assert str(error.value) == (
        "Error in function boost::math::non_central_chi_squared_distribution<double>::"
        "non_central_chi_squared_distribution(double,double): " + diagnostic
    )


def test_greens_gaussian_one_year() -> None:
    values = _greens(1.0).get(1.0, FdmHestonGreensFct.Algorithm.Gaussian)
    tight(float(values[0]), 0.0084771836045628383)


def test_greens_gaussian_zero_time() -> None:
    values = _greens(1.0).get(0.0, FdmHestonGreensFct.Algorithm.Gaussian)
    assert math.isnan(values[0])


@pytest.mark.parametrize("transform", [TransformationType.Plain, TransformationType.Power, TransformationType.Log])
def test_greens_gaussian_zero_sigma(transform: TransformationType) -> None:
    values = _greens(1.0, sigma=0.0, transform=transform).get(1.0, FdmHestonGreensFct.Algorithm.Gaussian)
    assert len(values) == 9
    assert all(math.isnan(value) for value in values)


def test_greens_gaussian_power_underflowing_sigma_squared() -> None:
    greens = _greens(1.0, sigma=1e-200, transform=TransformationType.Power)
    values = greens.get(1.0, FdmHestonGreensFct.Algorithm.Gaussian)
    assert len(values) == 9
    assert all(math.isnan(value) for value in values[:3])
    assert all(value == math.inf for value in values[3:6])
    assert all(math.isnan(value) for value in values[6:])


def test_greens_zero_sigma_rejects_unknown_algorithm_before_power_transform() -> None:
    greens = _greens(1.0, sigma=0.0, transform=TransformationType.Power)
    with pytest.raises(LibraryException, match=r"^unknown algorithm$"):
        greens.get(1.0, cast(FdmHestonGreensFctAlgorithm, 3))


def test_greens_gaussian_zero_sigma_rejects_unknown_transform() -> None:
    greens = _greens(1.0, sigma=0.0, transform=cast(TransformationType, 3))
    with pytest.raises(LibraryException, match=r"^unknown transformation type$"):
        greens.get(1.0, FdmHestonGreensFct.Algorithm.Gaussian)
