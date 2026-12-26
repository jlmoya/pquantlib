"""AnalyticRoughHestonEngine against C++, and the cases of test-suite/roughhestonmodel.cpp (v1.44.1).

Reference: migration-harness/references/java/pricingengines/vanilla/rough/heston.json
Probe:     migration-harness/cpp/probes/java/pricingengines/vanilla/rough_heston_probe.cpp

The four cases of the C++ file about the fractional scheme and the kernel are in tests/math/ode/test_fractional.py.
"""

from __future__ import annotations

import cmath
import math
from collections.abc import Callable, Iterable
from typing import Any, Final

import numpy as np
import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.exercise import AmericanExercise, EuropeanExercise
from pquantlib.instruments.vanilla_option import VanillaOption
from pquantlib.math.constants import QL_MAX_REAL
from pquantlib.math.distributions.gamma_function import GammaFunction
from pquantlib.math.integrals.fourier_integration import FourierIntegration
from pquantlib.math.optimization.end_criteria import EndCriteria
from pquantlib.math.optimization.levenberg_marquardt import LevenbergMarquardt
from pquantlib.models.calibration_helper import CalibrationErrorType
from pquantlib.models.equity.heston_model import HestonModel
from pquantlib.models.equity.heston_model_helper import HestonModelHelper
from pquantlib.models.equity.rough_heston_model import RoughHestonModel
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import CashOrNothingPayoff, OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.black_formula import black_formula_implied_std_dev
from pquantlib.pricingengines.vanilla.analytic_heston_engine import AnalyticHestonEngine
from pquantlib.pricingengines.vanilla.analytic_rough_heston_engine import (
    AnalyticRoughHestonEngine,
    Approximation,
)
from pquantlib.processes.heston_process import HestonProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing import reference_reader, tolerance
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_CASES: Final[dict[str, Any]] = {
    c["name"]: c["expected"]
    for c in reference_reader.load("java/pricingengines/vanilla/rough/heston")["cases"]
}
_TODAY: Final[Date] = Date.from_ymd(2, Month.July, 2026)
_ROUTES: Final = tuple(Approximation)


@pytest.fixture(autouse=True)
def evaluation_date() -> None:
    ObservableSettings().evaluation_date = _TODAY


def _flat(rate: float) -> FlatForward:
    return FlatForward.from_rate(_TODAY, rate, Actual365Fixed())


def _process(
    v0: float = 0.04,
    kappa: float = 0.3,
    theta: float = 0.04,
    sigma: float = 0.4,
    rho: float = -0.7,
    *,
    r: float = 0.03,
    q: float = 0.01,
    spot: SimpleQuote | None = None,
) -> HestonProcess:
    return HestonProcess(
        risk_free_rate=_flat(r),
        dividend_yield=_flat(q),
        s0=spot or SimpleQuote(100.0),
        v0=v0,
        kappa=kappa,
        theta=theta,
        sigma=sigma,
        rho=rho,
    )


def _call(strike: float) -> PlainVanillaPayoff:
    return PlainVanillaPayoff(OptionType.Call, strike)


def _put(strike: float) -> PlainVanillaPayoff:
    return PlainVanillaPayoff(OptionType.Put, strike)


def _in_months(months: int) -> Date:
    return _TODAY + Period(months, TimeUnit.Months)


def _option(payoff: PlainVanillaPayoff, months: int) -> VanillaOption:
    return VanillaOption(payoff, EuropeanExercise(_in_months(months)))


def _tight(calculated: complex, expected: list[float]) -> None:
    tolerance.tight(calculated.real, expected[0])
    tolerance.tight(calculated.imag, expected[1])


def _price(calculated: float, expected: float) -> None:
    tolerance.custom(
        calculated,
        expected,
        abs_tol=4e-14,
        rel_tol=2e-12,
        reason="C++ moves by that much when half of its powers, exponentials and logarithms change in the last bit",
    )


# --- the digits of C++ -------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("index", range(24))
def test_routes_match_cpp(index: int) -> None:
    case = _CASES["routes"][index]
    model = RoughHestonModel(_process(rho=case["rho"]), case["hurst"])
    engine = AnalyticRoughHestonEngine(model, 128, 128, Approximation(case["route"]), 20)
    expected = iter(case["chf"])
    for z in (0j, -1j, 0.5 - 0.5j, 3.0 - 0.5j, 3.0 - 0.2j, -3.0 - 0.7j, -0.5j, 20.0 - 0.5j, 7.0 + 0j):
        for t in (0.01, 0.25, 2.0):
            solution, logarithm, value = next(expected)
            _tight(engine.riccati_solution(z, t), solution)
            _tight(engine.ln_ch_f(z, t), logarithm)
            _tight(engine.ch_f(z, t), value)
    prices = iter(case["prices"])
    for strike in (75.0, 100.0, 130.0):
        for t in (0.02, 0.25, 1.0, 2.0):
            _price(engine.price_vanilla_payoff(_call(strike), t), next(prices))
    _price(engine.price_vanilla_payoff(_put(90.0), 1.0), case["put"])
    assert engine.number_of_evaluations() == case["evaluations"]


def test_frequencies_beyond_the_time_grid() -> None:
    """The Adams scheme grows without bound there, and the integrand takes these values for 0."""
    engine = AnalyticRoughHestonEngine(RoughHestonModel(_process(), 0.1), 128, 32)
    expected = _CASES["coarse grid"]
    for u, value in zip((10.0, 30.0, 60.0, 100.0, 200.0, 1000.0), expected["chf"], strict=True):
        calculated = engine.ch_f(complex(u, -0.5), 2.0)
        if value[0] is None:
            assert not cmath.isfinite(calculated)
        else:
            _tight(calculated, value)
    for strike, price in zip((75.0, 100.0, 130.0), expected["prices"], strict=True):
        _price(engine.price_vanilla_payoff(_call(strike), 2.0), price)


_INTEGRATIONS: Final[dict[str, Callable[[], FourierIntegration]]] = {
    "gauss_laguerre": lambda: FourierIntegration.gauss_laguerre(64),
    "gauss_legendre": lambda: FourierIntegration.gauss_legendre(64),
    "gauss_chebyshev": lambda: FourierIntegration.gauss_chebyshev(64),
    "gauss_chebyshev_2nd": lambda: FourierIntegration.gauss_chebyshev_2nd(64),
    "discrete_simpson": lambda: FourierIntegration.discrete_simpson(200),
    "discrete_trapezoid": lambda: FourierIntegration.discrete_trapezoid(200),
    "gauss_lobatto": lambda: FourierIntegration.gauss_lobatto(1e-6, 1e-6, 10000),
    "gauss_kronrod": lambda: FourierIntegration.gauss_kronrod(1e-6),
    "simpson": lambda: FourierIntegration.simpson(1e-5),
    "trapezoid": lambda: FourierIntegration.trapezoid(1e-4),
    "exp_sinh": lambda: FourierIntegration.exp_sinh(1e-6),
    "tanh_sinh": lambda: FourierIntegration.tanh_sinh(1e-6),
}


@pytest.mark.parametrize("index", range(39))
def test_integrations_match_cpp(index: int) -> None:
    route, name, epsilon, alpha, price, evaluations = _CASES["integrations"][index]
    engine = AnalyticRoughHestonEngine.with_integration(
        RoughHestonModel(_process(q=0.0), 0.1), _INTEGRATIONS[name](), 64, epsilon, alpha, Approximation(route), 10
    )
    _price(engine.price_vanilla_payoff(_call(110.0), 0.5), price)
    assert engine.number_of_evaluations() == evaluations


@pytest.mark.parametrize("route", _ROUTES)
def test_changes_of_the_model_match_cpp(route: Approximation) -> None:
    spot = SimpleQuote(100.0)
    model = RoughHestonModel(_process(0.04, 1.5, 0.04, 0.3, spot=spot), 0.1)
    engine = AnalyticRoughHestonEngine(model, 128, 64, route)
    first, moved, other_spot = _CASES["changes of the model"][route]
    _price(engine.price_vanilla_payoff(_call(100.0), 1.0), first)
    params = model.params()
    params[5] = 0.3
    model.set_params(params)
    _price(engine.price_vanilla_payoff(_call(100.0), 1.0), moved)
    spot.set_value(107.0)
    _price(engine.price_vanilla_payoff(_call(100.0), 1.0), other_spot)


def test_option_is_priced_again_after_a_change_of_the_model() -> None:
    spot = SimpleQuote(100.0)
    model = RoughHestonModel(_process(spot=spot), 0.1)
    engine = AnalyticRoughHestonEngine(model, 32, 16, Approximation.Pade)
    option = _option(_call(100.0), 12)
    option.set_pricing_engine(engine)
    first = option.npv()
    spot.set_value(107.0)
    assert option.npv() > first + 1.0


# --- cases of the C++ suite --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("route", [Approximation.AdamsPredictorCorrector, Approximation.Pade])
def test_weight_cache_invalidation(route: Approximation) -> None:
    def model(hurst: float) -> RoughHestonModel:
        return RoughHestonModel(_process(0.04, 1.5, 0.04, 0.3), hurst)

    changing = model(0.1)
    engine = AnalyticRoughHestonEngine(changing, 128, 64, route)
    first = engine.price_vanilla_payoff(_call(100.0), 1.0)
    params = changing.params()
    params[5] = 0.3
    changing.set_params(params)
    moved = engine.price_vanilla_payoff(_call(100.0), 1.0)

    reference = AnalyticRoughHestonEngine(model(0.3), 128, 64, route).price_vanilla_payoff(_call(100.0), 1.0)
    assert __import__('tolspy3').under((moved), (reference), (1e-12), False, 'pquantlib/tests/pricingengines/vanilla/test_analytic_rough_heston_engine.py:227')
    assert abs(moved - first) >= 1e-6


_LIMITS: Final = ((0.05, 1.5, 0.04, 0.5, -0.75), (0.05, 1.5, 0.04, 0.5, 0.02), (0.05, 1.5, 0.04, 0.1, -0.75))


def _limit(index: int, route: Approximation, time_steps: int) -> tuple[AnalyticRoughHestonEngine, AnalyticHestonEngine]:
    """The engine for a Hurst exponent of 0.5, and that of the Heston model."""
    process = _process(*_LIMITS[index], r=0.05, q=0.02)
    return (
        AnalyticRoughHestonEngine(RoughHestonModel(process, 0.5), 128, time_steps, route),
        AnalyticHestonEngine(HestonModel(process), 192),
    )


@pytest.mark.parametrize("index", range(3))
def test_equivalence_with_heston_model(index: int) -> None:
    rough, heston = _limit(index, Approximation.AdamsPredictorCorrector, 512)
    for u in (0.5, 1.0, 5.0, 10.0, 25.0, 50.0):
        for t in (0.5, 2.0):
            z = complex(u, -0.5)
            assert __import__('tolspy3').under((rough.ch_f(z, t)), (heston.ch_f(z, t)), (1e-5), False, 'pquantlib/tests/pricingengines/vanilla/test_analytic_rough_heston_engine.py:249'), (u, t)

    expected = iter(_CASES["heston limit"][3 * index])
    for payoff in (_put, _call):
        for strike in (80.0, 90.0, 100.0, 110.0, 125.0):
            for months in (6, 12, 24):
                option = _option(payoff(strike), months)
                option.set_pricing_engine(rough)
                calculated = option.npv()
                option.set_pricing_engine(heston)
                assert __import__('tolspy3').under((calculated), (option.npv()), (5e-4), False, 'pquantlib/tests/pricingengines/vanilla/test_analytic_rough_heston_engine.py:259'), (strike, months)
                if payoff is _put:
                    _price(calculated, next(expected))


@pytest.mark.parametrize("months", [3, 12])
@pytest.mark.parametrize("strike", [75.0, 100.0, 130.0])
def test_integration_algorithm_consistency(strike: float, months: int) -> None:
    model = RoughHestonModel(_process(q=0.0), 0.1)
    option = _option(_call(strike), months)
    option.set_pricing_engine(AnalyticRoughHestonEngine(model, 128, 256))
    laguerre = option.npv()
    option.set_pricing_engine(
        AnalyticRoughHestonEngine.with_integration(
            model, FourierIntegration.gauss_lobatto(1e-10, 1e-10, 100000), 256
        )
    )
    lobatto = option.npv()
    assert __import__('tolspy3').under((laguerre), (lobatto), (1e-6), False, 'pquantlib/tests/pricingengines/vanilla/test_analytic_rough_heston_engine.py:277')

    index = [75.0, 100.0, 130.0].index(strike) * 2 + (months == 12)
    expected = _CASES["integration consistency"][index]
    _price(laguerre, expected[0])
    _price(lobatto, expected[1])


def test_known_reference_values() -> None:
    engine = AnalyticRoughHestonEngine(RoughHestonModel(_process(q=0.0), 0.1), 128, 512)
    # From an implementation that is independent of QuantLib. The order is by maturity, that of the probe by strike.
    references = {
        (75.0, 0.25): 25.762400,
        (100.0, 0.25): 3.793313,
        (130.0, 0.25): 0.001586,
        (75.0, 1.00): 28.394103,
        (100.0, 1.00): 8.336634,
        (130.0, 1.00): 0.202295,
        (75.0, 2.00): 31.520600,
        (100.0, 2.00): 12.722717,
        (130.0, 2.00): 1.285820,
    }
    expected = iter(_CASES["known values"])
    for strike in (75.0, 100.0, 130.0):
        for t in (0.25, 1.0, 2.0):
            calculated = engine.price_vanilla_payoff(_call(strike), t)
            assert __import__('tolspy3').under((calculated), (references[strike, t]), (5e-4), False, 'pquantlib/tests/pricingengines/vanilla/test_analytic_rough_heston_engine.py:303')
            _price(calculated, next(expected))


@pytest.mark.parametrize("hurst", [0.1, 0.3, 0.5])
def test_put_call_parity(hurst: float) -> None:
    process = _process()
    engine = AnalyticRoughHestonEngine(RoughHestonModel(process, hurst), 128, 256)
    for strike in (70.0, 100.0, 130.0):
        for t in (0.1, 1.0, 2.0):
            call = engine.price_vanilla_payoff(_call(strike), t)
            put = engine.price_vanilla_payoff(_put(strike), t)
            df = process.risk_free_rate().discount(t)
            fwd = 100.0 * process.dividend_yield().discount(t) / df
            assert __import__('tolspy3').under((call - put), ((fwd - strike) * df), (1e-6), False, 'pquantlib/tests/pricingengines/vanilla/test_analytic_rough_heston_engine.py:317')


def _check_monotonicity_and_bounds(engine: AnalyticRoughHestonEngine, process: HestonProcess, strikes: list[float]) -> None:
    df = process.risk_free_rate().discount(1.0)
    fwd = 100.0 * process.dividend_yield().discount(1.0) / df
    prices = [engine.price_vanilla_payoff(_call(k), 1.0) for k in strikes]
    for strike, price in zip(strikes, prices, strict=True):
        assert max(fwd - strike, 0.0) * df - 1e-8 <= price <= fwd * df + 1e-8
    differences = np.diff(prices)
    assert np.all(differences <= 1e-8)
    assert np.all(np.diff(differences) >= -1e-6)


def test_monotonicity_and_bounds() -> None:
    process = _process()
    engine = AnalyticRoughHestonEngine(RoughHestonModel(process, 0.15), 128, 256)
    _check_monotonicity_and_bounds(
        engine, process, [60.0, 70.0, 80.0, 90.0, 100.0, 110.0, 120.0, 130.0, 140.0]
    )


def test_pade_monotonicity_and_bounds() -> None:
    process = _process()
    engine = AnalyticRoughHestonEngine(RoughHestonModel(process, 0.1), 128, 256, Approximation.Pade)
    _check_monotonicity_and_bounds(engine, process, [70.0, 80.0, 90.0, 100.0, 110.0, 120.0, 130.0])


def _refused() -> dict[str, Callable[[], object]]:
    model = RoughHestonModel(_process(q=0.0), 0.15)
    integration = FourierIntegration.gauss_laguerre(16)
    engine = AnalyticRoughHestonEngine
    full = AnalyticRoughHestonEngine.with_integration
    call = _call(100.0)

    def price(option: VanillaOption) -> float:
        option.set_pricing_engine(engine(model, 16, 8))
        return option.npv()

    return {
        "integration order": lambda: engine(model, 193, 0),
        "time steps": lambda: engine(model, 128, 0, Approximation.Pade, 0),
        "factors": lambda: engine(model, 128, 8, Approximation.Pade, 0),
        "time steps with integration": lambda: full(model, integration, 0, 1e-25, 0.0, Approximation.Pade, 0),
        "alpha zero": lambda: full(model, integration, 256, 1e-25, 0.0, Approximation.Pade, 0),
        "alpha minus one": lambda: full(model, integration, 256, 1e-25, -1.0),
        "alpha": lambda: full(model, integration, 256, 1e-25, 0.5123456789),
        "factors with integration": lambda: full(model, integration, 256, 1e-25, -0.5, Approximation.Lifted, 0),
        "maturity zero": lambda: engine(model, 16, 8).price_vanilla_payoff(call, 0.0),
        "maturity negative": lambda: engine(model, 16, 8).price_vanilla_payoff(call, -1.0),
        "maturity today": lambda: engine(model, 16, 8).price_vanilla_payoff_at_date(call, _TODAY),
        "riccati maturity": lambda: engine(model, 16, 8).riccati_solution(1 + 0j, 0.0),
        "adams maturity": lambda: engine(model, 16, 8).ch_f(1 + 0j, -0.5),
        "lifted maturity": lambda: engine(model, 16, 8, Approximation.Lifted).ch_f(1 + 0j, -0.5),
        "spot": lambda: engine(
            RoughHestonModel(_process(spot=SimpleQuote(0.0)), 0.15), 16, 8
        ).price_vanilla_payoff(call, 1.0),
        "american": lambda: price(VanillaOption(call, AmericanExercise(_TODAY, _TODAY + 365))),
        "payoff": lambda: price(
            VanillaOption(CashOrNothingPayoff(OptionType.Call, 100.0, 1.0), EuropeanExercise(_TODAY + 365))
        ),
        "pade singular": lambda: engine(
            RoughHestonModel(_process(0.04, 0.46875, 0.04, 0.5, 0.0, q=0.0), 0.15), 16, 8, Approximation.Pade
        ).riccati_solution(0.5625j, 1.0),
        "pade denominator": lambda: engine(model, 16, 8, Approximation.Pade).ch_f(complex(1.23456789e-7, 2e-9), 1.0),
    }


@pytest.mark.parametrize("name", _refused())
def test_input_validation(name: str) -> None:
    with pytest.raises(LibraryException) as error:
        _refused()[name]()
    assert str(error.value) == _CASES[name]


def test_moment_of_a_scheme_without_bound() -> None:
    """The Adams scheme ends in infinite values. Then no control variate exists.

    A product of infinite complex numbers is infinite in C++ and may be NaN here. So the engine can refuse the moment itself
    where C++ goes on to the standard deviation, which is NaN.
    """
    refused = _CASES["moment"][0][2]
    assert refused.startswith("invalid characteristic function value")
    for hurst, steps, message in _CASES["moment"]:
        engine = AnalyticRoughHestonEngine(RoughHestonModel(_process(0.04, 50.0, 0.04, 5.0, q=0.0), hurst), 16, steps)
        with pytest.raises(LibraryException) as error:
            engine.price_vanilla_payoff(_call(100.0), 100.0)
        assert str(error.value) in (message, refused), (hurst, steps)


def test_short_maturity_skew_explosion() -> None:
    def skew_ratio(hurst: float) -> float:
        engine = AnalyticRoughHestonEngine(RoughHestonModel(_process(r=0.0, q=0.0), hurst), 128, 512)

        def skew(t: float) -> float:
            volatilities: list[float] = []
            for shift in (-0.02, 0.02):
                strike = 100.0 * math.exp(shift)
                price = engine.price_vanilla_payoff(_call(strike), t)
                volatilities.append(
                    black_formula_implied_std_dev(OptionType.Call, strike, 100.0, price) / math.sqrt(t)
                )
            return (volatilities[1] - volatilities[0]) / 0.04

        return skew(0.1) / skew(0.4)

    flat = skew_ratio(0.5)
    for hurst in (0.05, 0.1, 0.3):
        ratio = skew_ratio(hurst)
        expected = math.pow(0.1 / 0.4, hurst - 0.5)
        assert __import__('tolspy3').under((ratio), (expected), (0.15 * expected), False, 'pquantlib/tests/pricingengines/vanilla/test_analytic_rough_heston_engine.py:427')
        assert flat <= 0.5 * (ratio + 1.0)


@pytest.mark.parametrize("hurst", [0.1, 0.3])
def test_pade_riccati_asymptotics(hurst: float) -> None:
    kappa, sigma, rho = 0.3, 0.4, -0.7
    a = hurst + 0.5
    engine = AnalyticRoughHestonEngine(
        RoughHestonModel(_process(0.04, kappa, 0.04, sigma, rho, r=0.0, q=0.0), hurst), 128, 256, Approximation.Pade
    )
    for u in (0.5, 2.0, 5.0):
        z = complex(u, -0.5)
        b1 = -0.5 * z * (z + 1j) / GammaFunction.value(1.0 + a)
        ratio = engine.riccati_solution(z, 1e-7) / math.pow(1e-7, a)
        assert abs(ratio - b1) / abs(b1) <= 1e-3

        w = kappa / sigma - 1j * (rho * z)
        root = (w - cmath.sqrt(z * (z + 1j) + w * w)) / sigma
        assert abs(engine.riccati_solution(z, 1e8) - root) / abs(root) <= 1e-3


@pytest.mark.parametrize("hurst", [0.05, 0.2, 0.4])
def test_pade_trivial_contour(hurst: float) -> None:
    engine = AnalyticRoughHestonEngine(
        RoughHestonModel(_process(r=0.0, q=0.0), hurst), 128, 256, Approximation.Pade
    )
    for z in (0j, -1j):
        for t in (0.01, 1.0, 5.0):
            assert abs(engine.riccati_solution(z, t)) <= 1e-10


def _riccati_error(engine: AnalyticRoughHestonEngine, references: Iterable[tuple[complex, float, complex]]) -> float:
    return max(abs(engine.riccati_solution(z, t) - ref) / abs(ref) for z, t, ref in references)


@pytest.mark.parametrize("rho", [-0.7, 0.3])
@pytest.mark.parametrize("hurst", [0.05, 0.1, 0.2])
def test_pade_and_lifted_against_adams_riccati(hurst: float, rho: float) -> None:
    """``testPadeAgainstAdamsRiccati`` and ``testLiftedAgainstAdamsRiccati``, which have the same reference values."""
    model = RoughHestonModel(_process(rho=rho, r=0.0, q=0.0), hurst)
    adams = AnalyticRoughHestonEngine(model, 128, 1024)
    references = [
        (z, t, adams.riccati_solution(z, t))
        for z in (complex(u, -0.5) for u in (0.5, 1.0, 2.0, 5.0, 10.0, 20.0))
        for t in (0.25, 1.0, 2.0)
    ]
    assert _riccati_error(AnalyticRoughHestonEngine(model, 128, 256, Approximation.Pade), references) <= 2e-2

    previous = QL_MAX_REAL
    for n in (10, 40, 160):
        error = _riccati_error(AnalyticRoughHestonEngine(model, 128, 512, Approximation.Lifted, n), references)
        assert error <= previous / 6.0
        previous = error
    assert previous <= 5e-3


@pytest.mark.parametrize("rho", [-0.7, 0.3])
@pytest.mark.parametrize("hurst", [0.05, 0.1, 0.2])
def test_pade_against_adams_pricing(hurst: float, rho: float) -> None:
    model = RoughHestonModel(_process(rho=rho), hurst)
    adams = AnalyticRoughHestonEngine(model, 128, 512)
    pade = AnalyticRoughHestonEngine(model, 128, 256, Approximation.Pade)
    for payoff in (_call, _put):
        for strike in (80.0, 90.0, 100.0, 110.0, 120.0):
            for t in (0.25, 1.0, 2.0):
                difference = pade.price_vanilla_payoff(payoff(strike), t) - adams.price_vanilla_payoff(
                    payoff(strike), t
                )
                assert abs(difference) <= 5e-2


def test_pade_heston_limit() -> None:
    pade, heston = _limit(0, Approximation.Pade, 256)
    for payoff in (_call, _put):
        for strike in (80.0, 90.0, 100.0, 110.0, 125.0):
            for months in (6, 12, 24):
                option = _option(payoff(strike), months)
                option.set_pricing_engine(pade)
                calculated = option.npv()
                option.set_pricing_engine(heston)
                expected = option.npv()
                assert __import__('tolspy3').under((calculated), (expected), (max(0.05, 0.04 * expected)), False, 'pquantlib/tests/pricingengines/vanilla/test_analytic_rough_heston_engine.py:509')


def test_lifted_heston_limit() -> None:
    lifted, heston = _limit(0, Approximation.Lifted, 256)
    for strike in (80.0, 90.0, 100.0, 110.0, 125.0):
        for months in (6, 12, 24):
            option = _option(_call(strike), months)
            option.set_pricing_engine(heston)
            calculated = lifted.price_vanilla_payoff_at_date(_call(strike), _in_months(months))
            assert __import__('tolspy3').under((calculated), (option.npv()), (5e-4), False, 'pquantlib/tests/pricingengines/vanilla/test_analytic_rough_heston_engine.py:519')


@pytest.mark.parametrize("route", [Approximation.Pade, Approximation.Lifted])
@pytest.mark.parametrize("index", range(3))
def test_heston_limits_match_cpp(index: int, route: Approximation) -> None:
    engine, _ = _limit(index, route, 256)
    expected = iter(_CASES["heston limit"][3 * index + route])
    for strike in (80.0, 90.0, 100.0, 110.0, 125.0):
        for months in (6, 12, 24):
            _price(engine.price_vanilla_payoff_at_date(_put(strike), _in_months(months)), next(expected))


@pytest.mark.parametrize("rho", [-0.7, 0.3])
@pytest.mark.parametrize("hurst", [0.05, 0.1, 0.2])
def test_lifted_against_adams_pricing(hurst: float, rho: float) -> None:
    model = RoughHestonModel(_process(rho=rho), hurst)
    options = [(_call(strike), t) for strike in (80.0, 90.0, 100.0, 110.0, 120.0) for t in (0.25, 1.0, 2.0)]
    adams = AnalyticRoughHestonEngine(model, 128, 1024)
    references = [adams.price_vanilla_payoff(*option) for option in options]
    previous = QL_MAX_REAL
    for n in (10, 40, 160):
        lifted = AnalyticRoughHestonEngine(model, 128, 512, Approximation.Lifted, n)
        error = max(
            abs(lifted.price_vanilla_payoff(*option) - ref) for option, ref in zip(options, references, strict=True)
        )
        assert error <= previous / 4.0
        previous = error
    assert previous <= 3e-3


@pytest.mark.parametrize("route", _ROUTES)
def test_calibration(route: Approximation) -> None:
    """``testCalibration``, ``testPadeCalibration`` and ``testLiftedCalibration``."""
    process = _process(0.0225, 0.6, 0.04, 0.35, -0.65, r=0.02, q=0.0)
    risk_free, dividend = process.risk_free_rate(), process.dividend_yield()
    true_engine = AnalyticRoughHestonEngine(RoughHestonModel(process, 0.12), 64, 256, route, 20)
    start = HestonProcess(
        risk_free_rate=risk_free,
        dividend_yield=dividend,
        s0=process.s0(),
        v0=0.04,
        kappa=1.0,
        theta=0.02,
        sigma=0.25,
        rho=-0.4,
    )
    model = RoughHestonModel(start, 0.2)
    engine = AnalyticRoughHestonEngine(model, 64, 256, route, 20)

    reference = _CASES[f"calibration {int(route)}"]
    volatilities = iter(reference["vols"])
    helpers: list[HestonModelHelper] = []
    for months in (3, 6, 12, 24):
        maturity = _in_months(months)
        t = Actual365Fixed().year_fraction(_TODAY, maturity)
        df = risk_free.discount(maturity)
        fwd = 100.0 * dividend.discount(maturity) / df
        for strike in (80.0, 90.0, 100.0, 110.0, 120.0):
            price = true_engine.price_vanilla_payoff_at_date(_call(strike), maturity)
            volatility = black_formula_implied_std_dev(OptionType.Call, strike, fwd, price, df) / math.sqrt(t)
            tolerance.tight(volatility, next(volatilities))
            helper = HestonModelHelper(
                maturity=Period(months, TimeUnit.Months),
                calendar=NullCalendar(),
                s0=process.s0(),
                strike_price=strike,
                volatility=SimpleQuote(volatility),
                risk_free_rate=risk_free,
                dividend_yield=dividend,
                calibration_error_type=CalibrationErrorType.ImpliedVolError,
            )
            helper.set_pricing_engine(engine)
            helpers.append(helper)

    model.calibrate(helpers, LevenbergMarquardt(1e-8, 1e-8, 1e-8), EndCriteria(400, 40, 1e-8, 1e-8, 1e-8))
    sse = 0.0
    for helper in helpers:
        error = helper.calibration_error()
        sse += error * error
    assert sse <= 1e-8
    assert __import__('tolspy3').under((model.hurst()), (0.12), (0.02), False, 'pquantlib/tests/pricingengines/vanilla/test_analytic_rough_heston_engine.py:600')

    assert model.function_evaluation == reference["evaluations"]
    assert model.end_criteria == reference["end"]
    for calculated, expected in zip(model.params().tolist(), reference["params"], strict=True):
        tolerance.loose(calculated, expected, reason="the derivatives are differences over 1e-8")
