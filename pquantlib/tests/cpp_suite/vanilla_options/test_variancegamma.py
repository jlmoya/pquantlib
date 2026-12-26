"""The variance-gamma engines for European options.

# C++ parity: test-suite/variancegamma.cpp (v1.44.1).
"""

from __future__ import annotations

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.exercise import EuropeanExercise
from pquantlib.experimental.variancegamma.variance_gamma_process import VarianceGammaProcess
from pquantlib.instruments.european_option import EuropeanOption
from pquantlib.instruments.vanilla_option import VanillaOption
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.vanilla.analytic_variance_gamma_engine import VarianceGammaEngine
from pquantlib.pricingengines.vanilla.fft_variance_gamma_engine import FFTVarianceGammaEngine
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from tests.cpp_suite.utilities import flat_rate, time_to_days

# spot, q, r, sigma, nu, theta
_PROCESSES = [
    (6000.0, 0.00, 0.05, 0.20, 0.05, -0.50),
    (6000.0, 0.02, 0.05, 0.15, 0.01, -0.50),
]

# type, strike, time to maturity
_OPTIONS = [(OptionType.Call, 5550.0 + 50.0 * i, 1.0) for i in range(21)] + [(OptionType.Put, 5550.0, 1.0)]

# fmt: off
_RESULTS = [
    [
        955.1637, 922.7529, 890.9872, 859.8739, 829.4197, 799.6303, 770.5104, 742.0640,
        714.2943, 687.2032, 660.7921, 635.0613, 610.0103, 585.6379, 561.9416, 538.9186,
        516.5649, 494.8760, 473.8464, 453.4700, 433.7400, 234.4870,
    ],
    [
        732.8705, 698.5542, 665.1404, 632.6498, 601.1002, 570.5068, 540.8824, 512.2367,
        484.5766, 457.9064, 432.2273, 407.5381, 383.8346, 361.1102, 339.3559, 318.5599,
        298.7087, 279.7864, 261.7751, 244.6552, 228.4057, 130.9974,
    ],
]
# fmt: on


def test_variance_gamma() -> None:
    tolerance = 0.01
    day_counter = Actual360()
    today = ObservableSettings().evaluation_date_or_today()
    failures: list[str] = []
    for (s, q, r, sigma, nu, theta), results in zip(_PROCESSES, _RESULTS, strict=True):
        process = VarianceGammaProcess(
            SimpleQuote(s),
            flat_rate(SimpleQuote(q), day_counter, today),
            flat_rate(SimpleQuote(r), day_counter, today),
            sigma,
            nu,
            theta,
        )
        analytic_engine = VarianceGammaEngine(process)
        fft_engine = FFTVarianceGammaEngine(process)
        options: list[VanillaOption] = []

        def check(name: str, option: VanillaOption, expected: float, process_data: str) -> None:
            calculated = option.npv()
            if not abs(calculated - expected) <= tolerance:
                payoff = option.payoff()
                assert isinstance(payoff, PlainVanillaPayoff)
                failures.append(
                    f"{name} value of {payoff.option_type().name} {payoff.strike()}, {process_data}: "
                    f"{calculated}, expected {expected}"
                )

        process_data = f"spot {s}, q {q}, r {r}, sigma {sigma}, nu {nu}, theta {theta}"
        for (option_type, strike, t), expected in zip(_OPTIONS, results, strict=True):
            option = EuropeanOption(
                PlainVanillaPayoff(option_type, strike), EuropeanExercise(today + time_to_days(t))
            )
            option.set_pricing_engine(analytic_engine)
            check("analytic", option, expected, process_data)
            options.append(option)

        # The engine is extremely efficient when it is sent a list of options to calculate first.
        fft_engine.precalculate(options)
        for option, expected in zip(options, results, strict=True):
            option.set_pricing_engine(fft_engine)
            check("fft", option, expected, process_data)
    assert failures == []


def test_singularity_at_zero() -> None:
    """The integration ends although the density is singular around zero; C++ only checks that it does."""
    stock, strike = 100.0, 98.0
    sigma, mu, kappa = 0.12, -0.14, 0.2
    valuation = Date.from_ymd(1, Month.January, 2017)
    maturity = Date.from_ymd(10, Month.January, 2017)
    discount_counter = Thirty360(Convention.BondBasis)
    ObservableSettings().evaluation_date = valuation

    option = VanillaOption(PlainVanillaPayoff(OptionType.Call, strike), EuropeanExercise(maturity))
    process = VarianceGammaProcess(
        SimpleQuote(stock),
        flat_rate(0.0, discount_counter, valuation),
        flat_rate(0.05, discount_counter, valuation),
        sigma,
        kappa,
        mu,
    )
    option.set_pricing_engine(VarianceGammaEngine(process))
    option.npv()
