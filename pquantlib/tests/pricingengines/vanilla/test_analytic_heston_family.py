"""The semi-analytic engines around the Heston model against C++, one case per constructor.

Reference: migration-harness/references/java/pricingengines/vanilla/analytic/heston/family.json

Each case runs before and after the parameters of the model changed. The number of evaluations shows that both sides
use the same formula and the same integration.
"""

from __future__ import annotations

import math
from typing import Any

import pytest

from pquantlib.exceptions import LibraryException
from pquantlib.exercise import EuropeanExercise
from pquantlib.instruments.vanilla_option import VanillaOption
from pquantlib.models.equity.bates_det_jump_model import BatesDetJumpModel
from pquantlib.models.equity.bates_double_exp_det_jump_model import BatesDoubleExpDetJumpModel
from pquantlib.models.equity.bates_double_exp_model import BatesDoubleExpModel
from pquantlib.models.equity.bates_model import BatesModel
from pquantlib.models.equity.heston_model import HestonModel
from pquantlib.models.shortrate.onefactor.hull_white import HullWhite
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.pricing_engine import PricingEngine
from pquantlib.pricingengines.vanilla.analytic_h1_hw_engine import AnalyticH1HWEngine
from pquantlib.pricingengines.vanilla.analytic_heston_engine import (
    AnalyticHestonEngine,
    ComplexLogFormula,
    Integration,
)
from pquantlib.pricingengines.vanilla.analytic_heston_hull_white_engine import (
    AnalyticHestonHullWhiteEngine,
)
from pquantlib.pricingengines.vanilla.analytic_pdf_heston_engine import AnalyticPDFHestonEngine
from pquantlib.pricingengines.vanilla.bates_engine import (
    BatesDetJumpEngine,
    BatesDoubleExpDetJumpEngine,
    BatesDoubleExpEngine,
    BatesEngine,
)
from pquantlib.pricingengines.vanilla.cos_heston_engine import COSHestonEngine
from pquantlib.pricingengines.vanilla.heston_expansion_engine import (
    HestonExpansionEngine,
    HestonExpansionFormula,
)
from pquantlib.testing import reference_reader, tolerance
from tests.pricingengines.vanilla._heston_family import (
    TODAY,
    bates_process,
    calibrated,
    flat,
    heston_process,
)

_BY_FORMULA = {
    "laguerre": lambda: Integration.gauss_laguerre(144),
    "trapezoid": lambda: Integration.discrete_trapezoid(200),
    "exp_sinh": Integration.exp_sinh,
    "integration_discrete_simpson": lambda: Integration.discrete_simpson(200),
    "integration_discrete_simpson_odd": lambda: Integration.discrete_simpson(201),
    "integration_kronrod": lambda: Integration.gauss_kronrod(1e-8, 10000),
    "integration_simpson": lambda: Integration.simpson(1e-8, 100000),
    "integration_adaptive_trapezoid": lambda: Integration.trapezoid(1e-7, 100000),
    "integration_legendre": lambda: Integration.gauss_legendre(128),
    "integration_chebyshev": lambda: Integration.gauss_chebyshev(128),
    "integration_chebyshev2nd": lambda: Integration.gauss_chebyshev_2nd(128),
}


def _engine(name: str, changed: bool) -> PricingEngine:
    kind, variant = name.split("/")
    heston = calibrated(HestonModel(heston_process()), changed)
    if kind in _BY_FORMULA:
        return AnalyticHestonEngine.with_integration(
            heston, ComplexLogFormula[variant], _BY_FORMULA[kind]()
        )
    if kind == "lobatto":
        return AnalyticHestonEngine.with_integration(
            heston, ComplexLogFormula[variant], Integration.gauss_lobatto(None, 1e-10), 1e-12, -0.3
        )
    default = variant == "default"
    if kind == "bates":
        model = calibrated(BatesModel(bates_process()), changed)
        return BatesEngine(model) if default else BatesEngine.with_lobatto(model, 1e-8, 100000)
    if kind == "bates_det_jump":
        det_jump = calibrated(BatesDetJumpModel(bates_process(), 0.8, 0.2), changed)
        if default:
            return BatesDetJumpEngine(det_jump)
        return BatesDetJumpEngine.with_lobatto(det_jump, 1e-8, 100000)
    if kind == "bates_double_exp":
        double_exp = calibrated(BatesDoubleExpModel(heston_process(), 0.3, 0.1, 0.12, 0.4), changed)
        if default:
            return BatesDoubleExpEngine(double_exp)
        return BatesDoubleExpEngine.with_lobatto(double_exp, 1e-8, 100000)
    if kind == "bates_double_exp_det_jump":
        both = calibrated(
            BatesDoubleExpDetJumpModel(heston_process(), 0.3, 0.1, 0.12, 0.4, 0.8, 0.2), changed
        )
        if default:
            return BatesDoubleExpDetJumpEngine(both)
        return BatesDoubleExpDetJumpEngine.with_lobatto(both, 1e-8, 100000)
    hull_white = HullWhite(flat(0.05), 0.1, 0.01)
    return {
        "heston/default": lambda: AnalyticHestonEngine(heston),
        "heston/order": lambda: AnalyticHestonEngine(heston, 64),
        "heston/order_1": lambda: AnalyticHestonEngine(heston, 1),
        "heston/order_4": lambda: AnalyticHestonEngine(heston, 4),
        "heston/order_16": lambda: AnalyticHestonEngine(heston, 16),
        "heston/tolerance": lambda: AnalyticHestonEngine.with_lobatto(heston, 1e-8, 100000),
        "hull_white/default": lambda: AnalyticHestonHullWhiteEngine(heston, hull_white),
        "hull_white/tolerance": lambda: AnalyticHestonHullWhiteEngine.with_lobatto(
            heston, hull_white, 1e-8, 100000
        ),
        "h1hw/default": lambda: AnalyticH1HWEngine(heston, hull_white, 0.3),
        "h1hw/tolerance": lambda: AnalyticH1HWEngine.with_lobatto(
            heston, hull_white, 0.3, 1e-8, 100000
        ),
        "cos/default": lambda: COSHestonEngine(heston),
        "cos/terms": lambda: COSHestonEngine(heston, 12.0, 100),
        "expansion/LPP2": lambda: HestonExpansionEngine(heston, HestonExpansionFormula.LPP2),
        "expansion/LPP3": lambda: HestonExpansionEngine(heston, HestonExpansionFormula.LPP3),
        "expansion/Forde": lambda: HestonExpansionEngine(heston, HestonExpansionFormula.Forde),
        "pdf/default": lambda: AnalyticPDFHestonEngine(heston),
    }[name]()


@pytest.mark.parametrize(
    "case",
    reference_reader.load("java/pricingengines/vanilla/analytic/heston/family")["cases"],
    ids=lambda c: c["name"],
)
def test_prices_and_evaluations_match_cpp(case: dict[str, Any]) -> None:
    ObservableSettings().evaluation_date = TODAY
    engine = _engine(case["inputs"]["engine"], case["inputs"]["changed"])
    options = ((OptionType.Call, 110.0), (OptionType.Put, 85.0))
    for (option_type, strike), expected in zip(options, case["expected"], strict=True):
        option = VanillaOption(PlainVanillaPayoff(option_type, strike), EuropeanExercise(TODAY + 365))
        option.set_pricing_engine(engine)
        if "error" in expected:
            with pytest.raises(LibraryException, match=expected["error"]):
                option.npv()
            continue
        if expected["npv"] is None:  # NaN in C++
            assert math.isnan(option.npv())
        else:
            tolerance.tight(option.npv(), expected["npv"])
        if "evaluations" in expected:
            assert isinstance(engine, AnalyticHestonEngine)
            assert engine.number_of_evaluations() == expected["evaluations"]
