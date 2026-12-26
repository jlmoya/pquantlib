"""The GJR-GARCH engines and the calibration of the model to DAX volatilities.

# C++ parity: test-suite/gjrgarchmodel.cpp (v1.44.1).
"""

from __future__ import annotations

import math

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.actual_actual import ActualActual, Convention
from pquantlib.exercise import EuropeanExercise
from pquantlib.instruments.vanilla_option import VanillaOption
from pquantlib.math.distributions.cumulative_normal_distribution import CumulativeNormalDistribution
from pquantlib.math.optimization.end_criteria import EndCriteria
from pquantlib.math.optimization.simplex import Simplex
from pquantlib.models.calibration_helper import CalibrationErrorType
from pquantlib.models.equity.gjr_garch_model import GJRGARCHModel
from pquantlib.models.equity.heston_model_helper import HestonModelHelper
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.vanilla.analytic_gjr_garch_engine import AnalyticGJRGARCHEngine
from pquantlib.pricingengines.vanilla.mc_european_gjr_garch_engine import MakeMCEuropeanGJRGARCHEngine
from pquantlib.processes.gjr_garch_process import GJRGARCHProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.yield_.zero_curve import ZeroCurve
from pquantlib.termstructures.yield_term_structure import YieldTermStructure
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit
from tests.cpp_suite.utilities import flat_rate

_OMEGA, _ALPHA, _BETA, _GAMMA = 2.0e-6, 0.024, 0.93, 0.059
# number of trading days per year
_DAYS_PER_YEAR = 365.0


def _make_process(
    risk_free_ts: YieldTermStructure, dividend_ts: YieldTermStructure, s0: SimpleQuote, lambda_: float
) -> GJRGARCHProcess:
    """The process that starts at its stationary variance."""
    m1 = (
        _BETA
        + (_ALPHA + _GAMMA * CumulativeNormalDistribution()(lambda_)) * (1.0 + lambda_ * lambda_)
        + _GAMMA * lambda_ * math.exp(-lambda_ * lambda_ / 2.0) / math.sqrt(2.0 * math.pi)
    )
    return GJRGARCHProcess(
        risk_free_rate=risk_free_ts,
        dividend_yield=dividend_ts,
        s0=s0,
        v0=_OMEGA / (1.0 - m1),
        omega=_OMEGA,
        alpha=_ALPHA,
        beta=_BETA,
        gamma=_GAMMA,
        lambda_=lambda_,
        days_per_year=_DAYS_PER_YEAR,
    )


_LAMBDAS = (0.0, 0.1, 0.2)
_MATURITIES = (90, 180)
_STRIKES = (35.0, 40.0, 45.0, 50.0, 55.0, 60.0)

# correct values of the analytic approximation, by lambda, maturity and strike
_ANALYTIC = [
    [[15.4315, 10.5552, 5.9625, 2.3282, 0.5408, 0.0835], [15.8969, 11.2173, 6.9112, 3.4788, 1.3769, 0.4357]],
    [[15.4556, 10.6929, 6.2381, 2.6831, 0.7822, 0.1738], [16.0587, 11.5338, 7.3170, 3.9074, 1.7279, 0.6568]],
    [[15.8000, 11.2734, 7.0376, 3.6767, 1.5871, 0.5934], [16.9286, 12.3170, 8.0405, 4.6348, 2.3429, 1.0590]],
]

# correct values of Monte Carlo
_MC_VALUES = [
    [[15.4332, 10.5453, 5.9351, 2.3521, 0.5597, 0.0776], [15.8910, 11.1772, 6.8827, 3.5096, 1.4196, 0.4502]],
    [[15.4580, 10.6433, 6.2019, 2.7513, 0.8374, 0.1706], [15.9884, 11.4139, 7.3103, 4.0497, 1.8862, 0.7322]],
    [[15.6619, 11.1263, 7.0968, 3.9152, 1.8133, 0.7010], [16.5195, 12.3181, 8.6085, 5.5700, 3.3103, 1.8053]],
]


def test_engines() -> None:
    day_counter = ActualActual(Convention.ISDA)
    today = ObservableSettings().evaluation_date_or_today()
    risk_free_ts = flat_rate(0.05, day_counter, today)
    dividend_ts = flat_rate(0.0, day_counter, today)
    tolerance = 7.5e-2
    failures: list[str] = []
    for lambda_, analytic_values, mc_values in zip(_LAMBDAS, _ANALYTIC, _MC_VALUES, strict=True):
        process = _make_process(risk_free_ts, dividend_ts, SimpleQuote(50.0), lambda_)
        mc_engine = (
            MakeMCEuropeanGJRGARCHEngine(process)
            .with_steps_per_year(20)
            .with_absolute_tolerance(0.02)
            .with_seed(1234)
            .engine()
        )
        analytic_engine = AnalyticGJRGARCHEngine(GJRGARCHModel(process))
        for maturity, analytic_row, mc_row in zip(_MATURITIES, analytic_values, mc_values, strict=True):
            for strike, analytic, mc_value in zip(_STRIKES, analytic_row, mc_row, strict=True):
                option = VanillaOption(
                    PlainVanillaPayoff(OptionType.Call, strike), EuropeanExercise(today + maturity)
                )
                option.set_pricing_engine(mc_engine)
                calculated = option.npv()
                option.set_pricing_engine(analytic_engine)
                expected = option.npv()
                case = f"lambda {lambda_}, {maturity} days, strike {strike}"
                if not abs(expected - analytic) <= 2.0 * tolerance:
                    failures.append(f"analytic, {case}: {expected}, expected {analytic}")
                if not abs(calculated - mc_value) <= 2.0 * tolerance:
                    failures.append(f"Monte Carlo, {case}: {calculated}, expected {mc_value}")
    assert failures == []


# fmt: off
_DAX_VOLATILITIES = [
    0.6625, 0.4875, 0.4204, 0.3667, 0.3431, 0.3267, 0.3121, 0.3121,
    0.6007, 0.4543, 0.3967, 0.3511, 0.3279, 0.3154, 0.2984, 0.2921,
    0.5084, 0.4221, 0.3718, 0.3327, 0.3155, 0.3027, 0.2919, 0.2889,
    0.4541, 0.3869, 0.3492, 0.3149, 0.2963, 0.2926, 0.2819, 0.2800,
    0.4060, 0.3607, 0.3330, 0.2999, 0.2887, 0.2811, 0.2751, 0.2775,
    0.3726, 0.3396, 0.3108, 0.2781, 0.2788, 0.2722, 0.2661, 0.2686,
    0.3550, 0.3277, 0.3012, 0.2781, 0.2781, 0.2661, 0.2661, 0.2681,
    0.3428, 0.3209, 0.2958, 0.2740, 0.2688, 0.2627, 0.2580, 0.2620,
    0.3302, 0.3062, 0.2799, 0.2631, 0.2573, 0.2533, 0.2504, 0.2544,
    0.3343, 0.2959, 0.2705, 0.2540, 0.2504, 0.2464, 0.2448, 0.2462,
    0.3460, 0.2845, 0.2624, 0.2463, 0.2425, 0.2385, 0.2373, 0.2422,
    0.3857, 0.2860, 0.2578, 0.2399, 0.2357, 0.2327, 0.2312, 0.2351,
    0.3976, 0.2860, 0.2607, 0.2356, 0.2297, 0.2268, 0.2241, 0.2320,
]
# fmt: on


def test_dax_calibration() -> None:
    """The volatilities of A. Sepp, "Pricing European-Style Options under Jump Diffusion Processes with
    Stochstic Volatility: Applications of Fourier Transform",
    http://math.ut.ee/~spartak/papers/stochjumpvols.pdf.
    """
    settlement_date = Date.from_ymd(5, Month.July, 2002)
    ObservableSettings().evaluation_date = settlement_date
    day_counter = Actual365Fixed()
    calendar = TARGET()

    t = [13, 41, 75, 165, 256, 345, 524, 703]
    r = [0.0357, 0.0349, 0.0341, 0.0355, 0.0359, 0.0368, 0.0386, 0.0401]
    risk_free_ts = ZeroCurve(
        [settlement_date, *(settlement_date + days for days in t)], [0.0357, *r], day_counter
    )
    dividend_ts = flat_rate(0.0, day_counter, settlement_date)
    s0 = SimpleQuote(4468.17)
    strikes = [3400, 3600, 3800, 4000, 4200, 4400, 4500, 4600, 4800, 5000, 5200, 5400, 5600]

    model = GJRGARCHModel(_make_process(risk_free_ts, dividend_ts, s0, 0.1))
    engine = AnalyticGJRGARCHEngine(model)
    options: list[HestonModelHelper] = []
    for s in range(3, 10):
        for m in range(3):
            option = HestonModelHelper(
                # round to weeks
                maturity=Period(int((t[m] + 3) / 7.0), TimeUnit.Weeks),
                calendar=calendar,
                s0=SimpleQuote(s0.value()),
                strike_price=float(strikes[s]),
                volatility=SimpleQuote(_DAX_VOLATILITIES[s * 8 + m]),
                risk_free_rate=risk_free_ts,
                dividend_yield=dividend_ts,
                calibration_error_type=CalibrationErrorType.ImpliedVolError,
            )
            option.set_pricing_engine(engine)
            options.append(option)

    model.calibrate(options, Simplex(0.05), EndCriteria(400, 40, 1.0e-8, 1.0e-8, 1.0e-8))

    sse = sum((option.calibration_error() * 100.0) ** 2 for option in options)
    assert sse <= 15.0
