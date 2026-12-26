"""The CEV and SABR engines, whose boundaries depend on the time, with every finite difference scheme, against C++.

``MethodOfLinesScheme`` never sets the time of the boundaries: they are zero, or stay at the value of the last
damping step.

Reference: ``migration-harness/cpp/probes/java/pricingengines/vanilla/fd_time_dependent_boundaries_probe.cpp``.
"""

from __future__ import annotations

from typing import Any

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exercise import EuropeanExercise
from pquantlib.instruments.vanilla_option import VanillaOption
from pquantlib.methods.finitedifferences.schemes.fdm_scheme_desc import FdmSchemeDesc
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.vanilla.fd_cev_vanilla_engine import FdCEVVanillaEngine
from pquantlib.pricingengines.vanilla.fd_sabr_vanilla_engine import FdSabrVanillaEngine
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing import reference_reader, tolerance
from pquantlib.time.date import Date
from pquantlib.time.month import Month

_CASES = reference_reader.load("java/pricingengines/vanilla/fd/time/dependent/boundaries")["cases"]
_TODAY = Date.from_ymd(16, Month.September, 2015)
_SCHEMES = {
    "MethodOfLines": FdmSchemeDesc.method_of_lines(),
    "Hundsdorfer": FdmSchemeDesc.hundsdorfer(),
    "CrankNicolson": FdmSchemeDesc.crank_nicolson(),
    "Douglas": FdmSchemeDesc.douglas(),
    "CraigSneyd": FdmSchemeDesc.craig_sneyd(),
    "ModifiedCraigSneyd": FdmSchemeDesc.modified_craig_sneyd(),
    "ImplicitEuler": FdmSchemeDesc.implicit_euler(),
    "TrBDF2": FdmSchemeDesc.tr_bdf2(),
}


@pytest.mark.parametrize("case", _CASES, ids=lambda c: c["name"])
def test_value(case: dict[str, Any]) -> None:
    inputs = case["inputs"]
    scheme, damping, call = _SCHEMES[inputs["scheme"]], inputs["damping"], inputs["call"]
    rate = FlatForward.from_rate(_TODAY, 0.05, Actual365Fixed())
    option = VanillaOption(
        PlainVanillaPayoff(OptionType.Call if call else OptionType.Put, 1.5 if call else 3.0),
        EuropeanExercise(_TODAY + 365),
    )
    if case["name"].startswith("cev"):
        option.set_pricing_engine(FdCEVVanillaEngine(2.0, 0.5, 0.6, rate, 10, 40, damping, 1.0, 1e-2, scheme))
    else:
        option.set_pricing_engine(
            FdSabrVanillaEngine(2.0, 0.5, 0.6, 0.4, -0.3, rate, 10, 40, 11, damping, 1.0, 1e-2, scheme)
        )
    tolerance.tight(option.npv(), case["expected"])
