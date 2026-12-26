"""Finite differences in the Black-Scholes model with a Cox-Ingersoll-Ross short rate.

# C++ parity: test-suite/fdcir.cpp (v1.44.1).
"""

from __future__ import annotations

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exercise import EuropeanExercise
from pquantlib.instruments.vanilla_option import VanillaOption
from pquantlib.methods.finitedifferences.schemes.fdm_scheme_desc import FdmSchemeDesc
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.vanilla.fd_cir_vanilla_engine import MakeFdCIRVanillaEngine
from pquantlib.processes.cox_ingersoll_ross_process import CoxIngersollRossProcess

from ..exotic_options._tools import Checks, evaluation_date
from ..utilities import flat_rate, flat_vol
from ._tools import bs_process


def test_fdm_cir_convergence() -> None:
    today = evaluation_date()
    dc = Actual365Fixed()
    process = bs_process(
        36, flat_rate(0.00, dc, today), flat_rate(0.06, dc, today), flat_vol(0.20, dc, today)
    )
    option = VanillaOption(PlainVanillaPayoff(OptionType.Put, 40), EuropeanExercise(today + 365))

    speed, cir_sigma, level, initial_rate, rho, lambda_ = 1.2188, 0.02438, 0.0183, 0.06, 0.00789, -0.5726
    new_speed = speed + (cir_sigma * lambda_)
    new_level = (level * speed) / (speed + (cir_sigma * lambda_))
    cir_process = CoxIngersollRossProcess(new_speed, cir_sigma, initial_rate, new_level)

    checks = Checks()
    for scheme in (
        FdmSchemeDesc.hundsdorfer(),
        FdmSchemeDesc.modified_craig_sneyd(),
        FdmSchemeDesc.modified_hundsdorfer(),
        FdmSchemeDesc.craig_sneyd(),
        FdmSchemeDesc.tr_bdf2(),
        FdmSchemeDesc.crank_nicolson(),
    ):
        option.set_pricing_engine(
            MakeFdCIRVanillaEngine(cir_process, process, rho).with_fdm_scheme_desc(scheme).engine()
        )
        checks.close(option.npv(), 4.275, 0.0003, scheme.type.name, scheme.theta)
    checks.done()
