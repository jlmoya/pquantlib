"""Explicit-parameter Gatheral calls against QuantLib v1.44.1."""

import math

import pytest

from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.vanilla.analytic_heston_engine import (
    AnalyticHestonEngine,
    ComplexLogFormula,
    Integration,
)
from pquantlib.testing.tolerance import custom, exact, tight

_ABOVE = math.nextafter(1e-5, 1.0)


# ql/pricingengines/vanilla/analytichestonengine.cpp:112-138 uses
# "if (sigma_ > 1e-5)" for the logarithm. Test both binary64 neighbors.
# C++ v1.44.1 prices from heston-params/cpp.1.tsv and quantlib/native-0.1.tsv.
@pytest.mark.parametrize(
    ("sigma", "mac", "linux"),
    [
        (0.3, 6.0446455230468104, 6.0446455230468104),
        (0.01, 6.64348336853147, 6.643483368531875),
        (0.001, 6.653478655840587, 6.6534786557894847),
        (0.0001, 6.6544483670008816, 6.6544483658076743),
        (0.00002, 6.6545343923020113, 6.6545343805346988),
        (1e-5, 6.6545450415756946, 6.6545450415756946),
        (math.nextafter(1e-5, 0.0), 6.6545450415756946, 6.6545450415756946),
        (_ABOVE, 6.6545448157966192, 6.6545446317609205),
    ],
)
def test_gatheral_centers(sigma: float, mac: float, linux: float) -> None:
    price, evaluations = AnalyticHestonEngine.do_calculation(
        0.97, 0.99, 100.0, 105.0, 1.0, 1.5, 0.04, sigma, 0.04, -0.7,
        PlainVanillaPayoff(OptionType.Call, 105.0),
        Integration.gauss_laguerre(128), ComplexLogFormula.Gatheral, None,
    )
    # doCalculation, lines 812-834, runs "evaluations += integration.numberOfEvaluations();" twice.
    assert evaluations == 256
    nearest = min((mac, linux), key=lambda center: abs(price - center))
    if mac == linux:
        exact(price, nearest)
    elif sigma == 0.0001 and nearest == mac and price < nearest:
        # steps.1.tsv: kappa one ULP down moves C++ by -6.288658482844767e-10.
        custom(price, nearest, abs_tol=5e-10, rel_tol=0.0, reason="C++ kappa sensitivity at sigma 1e-4")
    elif sigma == 0.00002 and nearest == linux and price < nearest:
        # The native centers differ by 1.1767312457777734e-8. Stay below half that spread.
        # native-1.1.tsv: kappa one ULP down moves C++ by -1.692634583605468e-7.
        custom(price, nearest, abs_tol=5e-9, rel_tol=0.0, reason="C++ native spread at sigma 2e-5")
    elif sigma == _ABOVE and nearest == linux and price > nearest:
        # native-1.1.tsv: kappa one ULP up moves C++ by +4.057442026805802e-8
        # (6.10e-9 relative) with sigma fixed. Stepping sigma down switches formulas.
        custom(price, nearest, abs_tol=0.0, rel_tol=3.5e-9, reason="C++ kappa sensitivity above 1e-5")
    else:
        tight(price, nearest)
