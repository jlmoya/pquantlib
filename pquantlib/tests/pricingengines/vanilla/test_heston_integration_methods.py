"""``testAllIntegrationMethods`` and ``testKahlJaeckelCase`` of test-suite/hestonmodel.cpp (v1.44.1).

Reference: migration-harness/references/java/pricingengines/vanilla/heston/integration/methods.json
Probe:     migration-harness/cpp/probes/java/pricingengines/vanilla/heston_integration_methods_probe.cpp

The probe has the digits of C++ for the same inputs, which the tests check besides the tolerances of the C++ suite.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Final

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.actual_actual import ActualActual, Convention
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.exercise import EuropeanExercise
from pquantlib.instruments.vanilla_option import VanillaOption
from pquantlib.math.integrals.fourier_integration import FourierIntegration
from pquantlib.math.randomnumbers.rng_traits import LowDiscrepancy, PseudoRandom
from pquantlib.models.equity.heston_model import HestonModel
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.vanilla.analytic_heston_engine import AnalyticHestonEngine, ComplexLogFormula
from pquantlib.pricingengines.vanilla.cos_heston_engine import COSHestonEngine
from pquantlib.pricingengines.vanilla.exponential_fitting_heston_engine import ExponentialFittingHestonEngine
from pquantlib.pricingengines.vanilla.fd_heston_vanilla_engine import FdHestonVanillaEngine
from pquantlib.pricingengines.vanilla.mc_european_heston_engine import MakeMCEuropeanHestonEngine
from pquantlib.processes.heston_process import Discretization, HestonProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing import reference_reader, tolerance
from pquantlib.time.date import Date
from pquantlib.time.month import Month

_CASES: Final[dict[str, Any]] = {
    c["name"]: c["expected"]
    for c in reference_reader.load("java/pricingengines/vanilla/heston/integration/methods")["cases"]
}
_TOL: Final[float] = 1e-8

#: name and formula in the order of the C++ test, then: adaptive, tolerance and number of evaluations there
_METHODS: Final[list[tuple[str, Callable[[], FourierIntegration], bool, float, int | None]]] = [
    ("gauss_laguerre", FourierIntegration.gauss_laguerre, False, _TOL, 256),
    ("gauss_laguerre", FourierIntegration.gauss_laguerre, False, _TOL, 256),
    ("gauss_laguerre", FourierIntegration.gauss_laguerre, False, _TOL, 128),
    ("gauss_legendre", FourierIntegration.gauss_legendre, False, _TOL, 256),
    ("gauss_legendre", FourierIntegration.gauss_legendre, False, _TOL, 256),
    ("gauss_legendre_256", lambda: FourierIntegration.gauss_legendre(256), False, 1e-4, 256),
    ("gauss_chebyshev_512", lambda: FourierIntegration.gauss_chebyshev(512), False, 1e-4, 1024),
    ("gauss_chebyshev_512", lambda: FourierIntegration.gauss_chebyshev(512), False, 1e-4, 1024),
    ("gauss_chebyshev_512", lambda: FourierIntegration.gauss_chebyshev(512), False, 1e-4, 512),
    ("gauss_chebyshev_2nd_512", lambda: FourierIntegration.gauss_chebyshev_2nd(512), False, 2e-4, 1024),
    ("gauss_chebyshev_2nd_512", lambda: FourierIntegration.gauss_chebyshev_2nd(512), False, 2e-4, 1024),
    ("gauss_chebyshev_2nd_512", lambda: FourierIntegration.gauss_chebyshev_2nd(512), False, 2e-4, 512),
    ("discrete_simpson_512", lambda: FourierIntegration.discrete_simpson(512), False, _TOL, 1024),
    ("discrete_simpson_64", lambda: FourierIntegration.discrete_simpson(64), False, _TOL, 64),
    ("discrete_trapezoid_512", lambda: FourierIntegration.discrete_trapezoid(512), False, 2e-4, 1024),
    ("discrete_trapezoid_64", lambda: FourierIntegration.discrete_trapezoid(64), False, _TOL, 64),
    ("gauss_lobatto", lambda: FourierIntegration.gauss_lobatto(_TOL, None), True, _TOL, None),
    ("gauss_lobatto", lambda: FourierIntegration.gauss_lobatto(_TOL, None), True, _TOL, None),
    ("gauss_kronrod", lambda: FourierIntegration.gauss_kronrod(_TOL), True, _TOL, None),
    ("gauss_kronrod", lambda: FourierIntegration.gauss_kronrod(_TOL), True, _TOL, None),
    ("simpson", lambda: FourierIntegration.simpson(_TOL), True, 1e-6, None),
    ("simpson", lambda: FourierIntegration.simpson(_TOL), True, 1e-6, None),
    ("trapezoid", lambda: FourierIntegration.trapezoid(_TOL), True, 1e-6, None),
    ("trapezoid", lambda: FourierIntegration.trapezoid(_TOL), True, 1e-6, None),
    ("gauss_laguerre", FourierIntegration.gauss_laguerre, False, _TOL, 128),
    ("gauss_laguerre_192", lambda: FourierIntegration.gauss_laguerre(192), False, _TOL, 192),
    ("exp_sinh", FourierIntegration.exp_sinh, True, 1e-8, None),
    ("tanh_sinh", FourierIntegration.tanh_sinh, True, 1e-8, None),
]


def _flat(today: Date, rate: float, day_counter: DayCounter) -> FlatForward:
    return FlatForward.from_rate(today, rate, day_counter)


@pytest.mark.parametrize("index", range(28))
def test_all_integration_methods(index: int) -> None:
    today = Date.from_ymd(7, Month.February, 2017)
    ObservableSettings().evaluation_date = today
    day_counter = Actual365Fixed()
    model = HestonModel(
        HestonProcess(
            risk_free_rate=_flat(today, 0.05, day_counter),
            dividend_yield=_flat(today, 0.075, day_counter),
            s0=SimpleQuote(100.0),
            v0=0.1,
            kappa=4.0,
            theta=0.05,
            sigma=0.4,
            rho=-0.75,
        )
    )
    option = VanillaOption(
        PlainVanillaPayoff(OptionType.Put, 100.0), EuropeanExercise(Date.from_ymd(7, Month.February, 2018))
    )
    name, formula, npv, evaluations = _CASES["all integration methods"][index]
    method, integration, adaptive, accuracy, valuations = _METHODS[index]
    assert method == name

    itg = integration()
    assert itg.is_adaptive_integration() is adaptive
    engine = AnalyticHestonEngine.with_integration(model, ComplexLogFormula(formula), itg, 1e-9)
    option.set_pricing_engine(engine)
    calculated = option.npv()
    assert __import__('tolspy3').under((calculated), (10.147041515497), (accuracy), False, 'pquantlib/tests/pricingengines/vanilla/test_heston_integration_methods.py:110')
    if valuations is not None:
        assert engine.number_of_evaluations() == valuations

    tolerance.tight(calculated, npv)
    assert engine.number_of_evaluations() == evaluations


def _kahl_jaeckel() -> tuple[VanillaOption, Callable[[Discretization], HestonProcess]]:
    today = Date.from_ymd(30, Month.March, 2007)
    ObservableSettings().evaluation_date = today
    zero = _flat(today, 0.0, ActualActual(Convention.ISDA))
    option = VanillaOption(
        PlainVanillaPayoff(OptionType.Call, 200.0), EuropeanExercise(Date.from_ymd(30, Month.March, 2017))
    )

    def process(scheme: Discretization) -> HestonProcess:
        return HestonProcess(
            risk_free_rate=zero,
            dividend_yield=zero,
            s0=SimpleQuote(100.0),
            v0=0.16,
            kappa=1.0,
            theta=0.16,
            sigma=2.0,
            rho=-0.8,
            discretization=scheme,
        )

    return option, process


_KAHL_JAECKEL: Final[float] = 4.95212


@pytest.mark.parametrize(
    ("scheme", "steps"),
    [(Discretization.NonCentralChiSquareVariance, 10), (Discretization.QuadraticExponentialMartingale, 100)],
)
def test_kahl_jaeckel_case_pseudo_random(scheme: Discretization, steps: int) -> None:
    option, process = _kahl_jaeckel()
    option.set_pricing_engine(
        MakeMCEuropeanHestonEngine(process(scheme), PseudoRandom)
        .with_steps(steps)
        .with_antithetic_variate()
        .with_absolute_tolerance(0.2)
        .with_seed(1234)
        .engine()
    )
    calculated, estimate = option.npv(), option.error_estimate()
    assert __import__('tolspy3').under((calculated), (_KAHL_JAECKEL), (2.34 * estimate), False, 'pquantlib/tests/pricingengines/vanilla/test_heston_integration_methods.py:160')
    assert estimate <= 0.2
    npv, error = _CASES["Kahl-Jaeckel"][scheme.name]
    tolerance.tight(calculated, npv)
    tolerance.tight(estimate, error)


@pytest.mark.parametrize(
    "scheme",
    [
        Discretization.BroadieKayaExactSchemeLaguerre,
        Discretization.BroadieKayaExactSchemeTrapezoidal,
        Discretization.BroadieKayaExactSchemeLobatto,
    ],
)
def test_kahl_jaeckel_case_low_discrepancy(scheme: Discretization) -> None:
    option, process = _kahl_jaeckel()
    option.set_pricing_engine(
        MakeMCEuropeanHestonEngine(process(scheme), LowDiscrepancy).with_steps(1).with_samples(1023).engine()
    )
    calculated = option.npv()
    assert __import__('tolspy3').under((calculated), (_KAHL_JAECKEL), (0.5 * 0.2), False, 'pquantlib/tests/pricingengines/vanilla/test_heston_integration_methods.py:181')
    expected = _CASES["Kahl-Jaeckel"][scheme.name]
    if scheme == Discretization.BroadieKayaExactSchemeLobatto:
        tolerance.custom(
            calculated,
            expected,
            abs_tol=1.6e-11,
            rel_tol=0.0,
            reason="the upper limit comes from fourth differences; C++ moves by 1.6e-11 when kappa changes in its last bit",
        )
    else:
        tolerance.tight(calculated, expected)


def test_kahl_jaeckel_case() -> None:
    """The engines without random numbers."""
    option, process = _kahl_jaeckel()
    model = HestonModel(process(Discretization.QuadraticExponentialMartingale))
    for name, engine, accuracy in (
        ("finite differences", FdHestonVanillaEngine(model, t_grid=200, x_grid=401, v_grid=101), 5.0e-2),
        ("analytic", AnalyticHestonEngine.with_lobatto(model, 1e-6, 1000), 0.00002),
        ("cosine", COSHestonEngine(model, 16, 400), 0.00002),
        ("exponential fitting", ExponentialFittingHestonEngine(model), 0.00002),
    ):
        option.set_pricing_engine(engine)
        calculated = option.npv()
        assert __import__('tolspy3').under((calculated), (_KAHL_JAECKEL), (accuracy), False, 'pquantlib/tests/pricingengines/vanilla/test_heston_integration_methods.py:207'), name
        tolerance.tight(calculated, _CASES["Kahl-Jaeckel"][name])
