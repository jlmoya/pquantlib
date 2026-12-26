"""Cross-validate FdmHestonGreensFct and LocalVolRNDCalculator against C++ v1.43.

Reference: ``migration-harness/references/v143/methods/greens.json``, emitted by
``v143_methods_greens_probe``.

``HestonProcess.pdf`` is compared first, because the ``SemiAnalytical`` algorithm of
``FdmHestonGreensFct`` only calls it. Its upper integration bound is a finite difference that rounding
decides in C++ too, so these tests take the bound of C++ from ``v143/processes/hestondensity.json``;
``tests/processes/test_heston_process_density.py`` compares the bound itself.
"""

# pyright: reportPrivateUsage=false

from __future__ import annotations

from typing import Any

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.math.array import Array
from pquantlib.methods.finitedifferences.meshers.fdm_mesher_composite import (
    FdmMesherComposite,
)
from pquantlib.methods.finitedifferences.meshers.uniform_1d_mesher import Uniform1dMesher
from pquantlib.methods.finitedifferences.operators.fdm_square_root_fwd_op import (
    TransformationType,
)
from pquantlib.methods.finitedifferences.utilities.fdm_heston_greens_fct import (
    FdmHestonGreensFct,
    FdmHestonGreensFctAlgorithm,
)
from pquantlib.methods.finitedifferences.utilities.local_vol_rnd_calculator import (
    LocalVolRNDCalculator,
)
from pquantlib.processes.heston_process import HestonProcess, _IntegratedVariance
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.local_constant_vol import (
    LocalConstantVol,
)
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing import reference_reader
from pquantlib.testing.tolerance import custom, tight
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.time_grid import TimeGrid

_REF_DATE = Date.from_ymd(15, Month.May, 2026)
_DC = Actual365Fixed()


@pytest.fixture(scope="module")
def cpp() -> dict[str, Any]:
    return reference_reader.load("v143/methods/greens")


def _fmt(x: float) -> str:
    """Reproduce the probe's ``%.17g`` key suffix."""
    return f"{x:.17g}"


@pytest.fixture(scope="module")
def spot() -> SimpleQuote:
    return SimpleQuote(100.0)


@pytest.fixture(scope="module")
def heston(spot: SimpleQuote) -> HestonProcess:
    return HestonProcess(
        risk_free_rate=FlatForward.from_rate(_REF_DATE, 0.05, _DC),
        dividend_yield=FlatForward.from_rate(_REF_DATE, 0.02, _DC),
        s0=spot,
        v0=0.09,
        kappa=1.0,
        theta=0.09,
        sigma=0.4,
        rho=-0.75,
    )


# ---------------------------------------------------------------------------
# HestonProcess.pdf
# ---------------------------------------------------------------------------

_PDF_XS = [4.3, 4.5, 4.60517, 4.75, 4.95]
_PDF_VS = [0.04, 0.09, 0.16]


@pytest.fixture
def bounds_of_cpp(monkeypatch: pytest.MonkeyPatch) -> None:
    cases = [
        c
        for c in reference_reader.load("v143/processes/hestondensity")["cases"]
        if c["process"] == "greens"
    ]

    def bound(self: _IntegratedVariance, eps: float) -> float:
        assert eps == 1e-3
        (found,) = (
            c["bound"]
            for c in cases
            if c["t"] == self._dt and __import__('tolspy3').under((c["v"]), (self._nu_t), (1e-14), False, 'pquantlib/tests/methods/finitedifferences/utilities/test_v143_greens_and_local_vol_rnd.py:102')
        )
        return found

    monkeypatch.setattr(_IntegratedVariance, "cornish_fisher_eps", bound)


@pytest.mark.usefixtures("bounds_of_cpp")
@pytest.mark.parametrize("t", [1.0, 2.0])
@pytest.mark.parametrize("v", _PDF_VS)
def test_heston_process_pdf_matches_cpp(
    cpp: dict[str, Any], heston: HestonProcess, t: float, v: float
) -> None:
    expected = cpp[f"heston_pdf_t{_fmt(t)}_v{_fmt(v)}"]
    for x, e in zip(_PDF_XS, expected, strict=True):
        tight(heston.pdf(x, v, t, 1e-4), float(e))


# ---------------------------------------------------------------------------
# FdmHestonGreensFct
# ---------------------------------------------------------------------------

_TRAFOS = {
    "plain": TransformationType.Plain,
    "log": TransformationType.Log,
    "power": TransformationType.Power,
}
_ALGOS = {
    "zerocorr": FdmHestonGreensFctAlgorithm.ZeroCorrelation,
    "gaussian": FdmHestonGreensFctAlgorithm.Gaussian,
    "semi": FdmHestonGreensFctAlgorithm.SemiAnalytical,
}


def _mesher_log() -> FdmMesherComposite:
    return FdmMesherComposite(Uniform1dMesher(4.2, 5.0, 5), Uniform1dMesher(-2.6, -1.4, 4))


def _mesher_pos() -> FdmMesherComposite:
    return FdmMesherComposite(Uniform1dMesher(4.2, 5.0, 5), Uniform1dMesher(0.02, 0.30, 4))


def _assert_greens(actual: Array, expected: list[float]) -> None:
    for a, e in zip(actual.tolist(), expected, strict=True):
        tight(float(a), float(e))


@pytest.mark.usefixtures("bounds_of_cpp")
@pytest.mark.parametrize("algo", sorted(_ALGOS))
@pytest.mark.parametrize("l0", [1.0, 1.3])
def test_greens_log_transform_matches_cpp(
    cpp: dict[str, Any], heston: HestonProcess, algo: str, l0: float
) -> None:
    g = FdmHestonGreensFct(_mesher_log(), heston, TransformationType.Log, l0)
    _assert_greens(
        g.get(1.0, _ALGOS[algo]),
        cpp[f"greens_log_{algo}_l0{_fmt(l0)}"],
    )


@pytest.mark.usefixtures("bounds_of_cpp")
@pytest.mark.parametrize("algo", sorted(_ALGOS))
@pytest.mark.parametrize("trafo", ["plain", "power"])
def test_greens_positive_variance_transforms_match_cpp(
    cpp: dict[str, Any], heston: HestonProcess, algo: str, trafo: str
) -> None:
    g = FdmHestonGreensFct(_mesher_pos(), heston, _TRAFOS[trafo], 1.0)
    _assert_greens(
        g.get(1.0, _ALGOS[algo]),
        cpp[f"greens_pos_{trafo}_{algo}"],
    )


# ---------------------------------------------------------------------------
# LocalVolRNDCalculator
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def lv_calc(spot: SimpleQuote) -> LocalVolRNDCalculator:
    return LocalVolRNDCalculator(
        spot,
        FlatForward.from_rate(_REF_DATE, 0.05, _DC),
        FlatForward.from_rate(_REF_DATE, 0.02, _DC),
        LocalConstantVol(reference_date=_REF_DATE, volatility=0.25, day_counter=_DC),
        x_grid=21,
        time_grid=TimeGrid.regular(1.0, 7),
    )


# Every LocalVolRNDCalculator number is downstream of seven Douglas steps of a
# forward PDE on a grid that is re-meshed and cubic-spline-re-interpolated
# whenever mass reaches the edge (four times in this fixture). Rounding is
# amplified by the sequence of solves and by the re-interpolations; 1e-8
# relative is the LOOSE tier and is what a rollback of this depth supports.
# The grids themselves are pinned TIGHT below, so a structural error cannot
# hide inside the loose end value.
_LV_REASON = (
    "seven Douglas steps of a forward PDE with four re-mesh + cubic-spline "
    "re-interpolation events; the grids that drive it are asserted TIGHT "
    "separately so only the accumulated rounding is loose here."
)


def test_local_vol_rnd_grid_structure_matches_cpp(
    cpp: dict[str, Any], lv_calc: LocalVolRNDCalculator
) -> None:
    """The time grid, the re-mesh schedule and the per-step meshers, at TIGHT."""
    assert lv_calc.rescale_time_steps() == cpp["lv_rescale_time_steps"]
    tight(lv_calc.time_grid().back(), float(cpp["lv_time_grid_back"]))
    assert lv_calc.time_grid().size() == int(cpp["lv_time_grid_size"])

    for i in (1, 3, 7):
        mesher = lv_calc.mesher(lv_calc.time_grid().at(i))
        expected = cpp[f"lv_mesher_{i}"]
        assert mesher.size() == len(expected)
        for j, e in enumerate(expected):
            custom(
                mesher.location(j),
                float(e),
                abs_tol=1e-10,
                rel_tol=1e-9,
                reason="mesher bounds after step i are functions of the solved "
                "density at step i-1, so they inherit its rollback rounding; "
                "the step-1 mesher, which is not, matches far more tightly.",
            )


@pytest.mark.parametrize("t", [0.0005, 0.05, 0.4, 1.0])
def test_local_vol_rnd_pdf_matches_cpp(
    cpp: dict[str, Any], lv_calc: LocalVolRNDCalculator, t: float
) -> None:
    mesher = lv_calc.mesher(lv_calc.time_grid().closest_time(t))
    locations = mesher.locations()
    lo = float(locations[0])
    hi = float(locations[-1])
    expected = cpp[f"lv_pdf_t{_fmt(t)}"]
    for k, e in enumerate(expected, start=1):
        x = lo + (hi - lo) * k / 8.0
        custom(lv_calc.pdf(x, t), float(e), abs_tol=1e-10, rel_tol=1e-8, reason=_LV_REASON)


@pytest.mark.parametrize("t", [0.4, 1.0])
def test_local_vol_rnd_cdf_and_invcdf_match_cpp(
    cpp: dict[str, Any], lv_calc: LocalVolRNDCalculator, t: float
) -> None:
    mesher = lv_calc.mesher(lv_calc.time_grid().closest_time(t))
    locations = mesher.locations()
    lo = float(locations[0])
    hi = float(locations[-1])

    for k, e in enumerate(cpp[f"lv_cdf_t{_fmt(t)}"], start=1):
        x = lo + (hi - lo) * k / 6.0
        custom(lv_calc.cdf(x, t), float(e), abs_tol=1e-10, rel_tol=1e-8, reason=_LV_REASON)

    for q, e in zip([0.1, 0.5, 0.9], cpp[f"lv_invcdf_t{_fmt(t)}"], strict=True):
        # invcdf is Brent on the above cdf, stopped at 0.1*localVolProbEps = 1e-7
        # absolute; with a density of order 1 in log-spot the root is located to
        # about that same order.
        custom(
            lv_calc.invcdf(q, t),
            float(e),
            abs_tol=1e-7,
            rel_tol=1e-7,
            reason="Brent to 1e-7 absolute on a cdf that is itself the "
            "adaptive integral of the rolled-back density.",
        )
