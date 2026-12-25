"""Every time scheme on two dimensions against C++: an American put, and a barrier option with its boundary conditions."""

from __future__ import annotations

from typing import Any, Final

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exercise import AmericanExercise, EuropeanExercise
from pquantlib.instruments.barrier_option import BarrierOption, BarrierType
from pquantlib.instruments.vanilla_option import VanillaOption
from pquantlib.methods.finitedifferences.schemes.fdm_scheme_desc import FdmSchemeDesc
from pquantlib.models.equity.heston_model import HestonModel
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.barrier.fd_heston_barrier_engine import FdHestonBarrierEngine
from pquantlib.pricingengines.vanilla.fd_heston_vanilla_engine import FdHestonVanillaEngine
from pquantlib.processes.heston_process import HestonProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.reference_reader import load
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from tests.outcomes import check

_CASES: Final[list[dict[str, Any]]] = load("java/methods/finitedifferences/schemes/schemes/with/barrier")["cases"]
_SCHEMES: Final = {
    "Hundsdorfer": FdmSchemeDesc.hundsdorfer(),
    "modified Hundsdorfer": FdmSchemeDesc.modified_hundsdorfer(),
    "Douglas": FdmSchemeDesc.douglas(),
    "Craig-Sneyd": FdmSchemeDesc.craig_sneyd(),
    "modified Craig-Sneyd": FdmSchemeDesc.modified_craig_sneyd(),
    "Crank-Nicolson": FdmSchemeDesc.crank_nicolson(),
    "implicit Euler": FdmSchemeDesc.implicit_euler(),
    "TR-BDF2": FdmSchemeDesc.tr_bdf2(),
    "method of lines": FdmSchemeDesc.method_of_lines(),
}


@pytest.mark.parametrize("case", _CASES, ids=lambda c: c["name"])
def test_scheme(case: dict[str, Any]) -> None:
    today, maturity = Date.from_ymd(21, Month.February, 2018), Date.from_ymd(21, Month.May, 2018)
    ObservableSettings().evaluation_date = today
    flat = FlatForward.from_rate(today, 0.0, Actual365Fixed())
    process = HestonProcess(
        risk_free_rate=flat,
        dividend_yield=flat,
        s0=SimpleQuote(100.0),
        v0=0.09,
        kappa=1.0,
        theta=0.09,
        sigma=0.4,
        rho=-0.75,
    )
    model = HestonModel(process)
    put = PlainVanillaPayoff(OptionType.Put, 100.0)
    american = VanillaOption(put, AmericanExercise(today, maturity))
    barrier = BarrierOption(BarrierType.DownOut, 85.0, 10.0, put, EuropeanExercise(maturity))
    scheme, damping = _SCHEMES[case["inputs"]["scheme"]], case["inputs"]["damping"]
    american.set_pricing_engine(
        FdHestonVanillaEngine(model, t_grid=10, x_grid=21, v_grid=7, damping_steps=damping, scheme_desc=scheme)
    )
    barrier.set_pricing_engine(
        FdHestonBarrierEngine(model, t_grid=100, x_grid=31, v_grid=11, damping_steps=damping, scheme_desc=scheme)
    )
    check(
        {
            "american": [american.npv(), american.delta(), american.gamma()],
            "barrier": [barrier.npv(), barrier.delta(), barrier.gamma()],
        },
        case["expected"],
    )
