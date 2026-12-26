"""The volatility interpolation of Andreasen and Huge.

# C++ parity: test-suite/andreasenhugevolatilityinterpl.cpp (v1.44.1).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import NamedTuple

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exercise import EuropeanExercise
from pquantlib.instruments.barrier_option import BarrierOption, BarrierType
from pquantlib.instruments.vanilla_option import VanillaOption
from pquantlib.math.constants import QL_EPSILON
from pquantlib.math.integrals.fourier_integration import FourierIntegration
from pquantlib.math.interpolations.sabr_formula import sabr_volatility
from pquantlib.math.optimization.bfgs import BFGS
from pquantlib.math.optimization.levenberg_marquardt import LevenbergMarquardt
from pquantlib.math.optimization.simplex import Simplex
from pquantlib.methods.finitedifferences.schemes.fdm_scheme_desc import FdmSchemeDesc
from pquantlib.models.equity.heston_model import HestonModel
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.barrier.fd_black_scholes_barrier_engine import FdBlackScholesBarrierEngine
from pquantlib.pricingengines.black_formula import black_formula_implied_std_dev_li_rs
from pquantlib.pricingengines.vanilla.analytic_heston_engine import AnalyticHestonEngine, ComplexLogFormula
from pquantlib.pricingengines.vanilla.fd_black_scholes_vanilla_engine import FdBlackScholesVanillaEngine
from pquantlib.processes.generalized_black_scholes_process import GeneralizedBlackScholesProcess
from pquantlib.processes.heston_process import HestonProcess
from pquantlib.quotes.quote import Quote
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.andreasen_huge_local_vol_adapter import (
    AndreasenHugeLocalVolAdapter,
)
from pquantlib.termstructures.volatility.equity_fx.andreasen_huge_volatility_adapter import (
    AndreasenHugeVolatilityAdapter,
)
from pquantlib.termstructures.volatility.equity_fx.andreasen_huge_volatility_interpl import (
    AndreasenHugeVolatilityInterpl,
    CalibrationType,
    InterpolationType,
)
from pquantlib.termstructures.volatility.equity_fx.heston_black_vol_surface import HestonBlackVolSurface
from pquantlib.termstructures.yield_.interpolated_zero_curve import InterpolatedZeroCurve
from pquantlib.termstructures.yield_term_structure import YieldTermStructure
from pquantlib.testing import tolerance
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

from ..utilities import flat_rate

_DC = Actual365Fixed()

type _CalibrationSet = list[tuple[VanillaOption, Quote]]


class _CalibrationData(NamedTuple):
    spot: Quote
    r_ts: YieldTermStructure
    q_ts: YieldTermStructure
    calibration_set: _CalibrationSet


class _CalibrationResults(NamedTuple):
    calibration_type: CalibrationType
    interpolation_type: InterpolationType
    max_error: float
    avg_error: float
    lv_max_error: float
    lv_avg_error: float
    cpp_lv_avg_error: float | None = None


# the example market data of the original paper: Andreasen J., Huge B., 2010. Volatility Interpolation,
# https://ssrn.com/abstract=1694972. Moneyness and the volatility of each maturity, 0 where there is none
_MATURITY_TIMES = (0.025, 0.101, 0.197, 0.274, 0.523, 0.772, 1.769, 2.267, 2.784, 3.781, 4.778, 5.774)
_RAW = (
    (0.5131, 0, 0, 0, 0, 0, 0, 0, 0, 0.3366, 0.3291, 0, 0),
    (0.5864, 0, 0, 0, 0, 0, 0, 0, 0, 0.3178, 0.3129, 0.3008, 0),
    (0.6597, 0, 0, 0, 0, 0, 0, 0, 0, 0.3019, 0.2976, 0.2975, 0),
    (0.7330, 0, 0, 0, 0, 0, 0, 0, 0, 0.2863, 0.2848, 0.2848, 0),
    (0.7697, 0, 0, 0, 0.3262, 0.3079, 0.3001, 0.2843, 0, 0, 0, 0, 0),
    (0.8063, 0, 0, 0, 0.3058, 0.2936, 0.2876, 0.2753, 0.2713, 0.2711, 0.2711, 0.2722, 0.2809),
    (0.8430, 0, 0, 0, 0.2887, 0.2798, 0.2750, 0.2666, 0, 0, 0, 0, 0),
    (0.8613, 0.3365, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    (0.8796, 0.3216, 0.2906, 0.2764, 0.2717, 0.2663, 0.2637, 0.2575, 0.2555, 0.2580, 0.2585, 0.2611, 0.2693),
    (0.8979, 0.3043, 0.2797, 0.2672, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    (0.9163, 0.2880, 0.2690, 0.2578, 0.2557, 0.2531, 0.2519, 0.2497, 0, 0, 0, 0, 0),
    (0.9346, 0.2724, 0.2590, 0.2489, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    (0.9529, 0.2586, 0.2488, 0.2405, 0.2407, 0.2404, 0.2411, 0.2418, 0.2410, 0.2448, 0.2469, 0.2501, 0.2584),
    (0.9712, 0.2466, 0.2390, 0.2329, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    (0.9896, 0.2358, 0.2300, 0.2253, 0.2269, 0.2284, 0.2299, 0.2347, 0, 0, 0, 0, 0),
    (1.0079, 0.2247, 0.2213, 0.2184, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    (1.0262, 0.2159, 0.2140, 0.2123, 0.2142, 0.2173, 0.2198, 0.2283, 0.2275, 0.2322, 0.2384, 0.2392, 0.2486),
    (1.0445, 0.2091, 0.2076, 0.2069, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    (1.0629, 0.2056, 0.2024, 0.2025, 0.2039, 0.2074, 0.2104, 0.2213, 0, 0, 0, 0, 0),
    (1.0812, 0.2045, 0.1982, 0.1984, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    (1.0995, 0.2025, 0.1959, 0.1944, 0.1962, 0.1988, 0.2022, 0.2151, 0.2161, 0.2219, 0.2269, 0.2305, 0.2399),
    (1.1178, 0.1933, 0.1929, 0.1920, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    (1.1362, 0, 0, 0, 0.1902, 0.1914, 0.1950, 0.2091, 0, 0, 0, 0, 0),
    (1.1728, 0, 0, 0, 0.1885, 0.1854, 0.1888, 0.2039, 0.2058, 0.2122, 0.2186, 0.2223, 0.2321),
    (1.2095, 0, 0, 0, 0.1867, 0.1811, 0.1839, 0.1990, 0, 0, 0, 0, 0),
    (1.2461, 0, 0, 0, 0.1871, 0.1785, 0.1793, 0.1945, 0, 0.2054, 0.2103, 0.2164, 0.2251),
    (1.3194, 0, 0, 0, 0, 0, 0, 0, 0, 0.1988, 0.2054, 0.2105, 0.2190),
    (1.3927, 0, 0, 0, 0, 0, 0, 0, 0, 0.1930, 0.2002, 0.2054, 0.2135),
    (1.4660, 0, 0, 0, 0, 0, 0, 0, 0, 0.1849, 0.1964, 0.2012, 0),
)


def _option(option_type: OptionType, strike: float, maturity: Date) -> VanillaOption:
    return VanillaOption(PlainVanillaPayoff(option_type, strike), EuropeanExercise(maturity))


def _strike_and_type(option: VanillaOption) -> tuple[float, OptionType]:
    payoff = option.payoff()
    assert isinstance(payoff, PlainVanillaPayoff)
    return payoff.strike(), payoff.option_type()


def _andreasen_huge_example_data() -> _CalibrationData:
    spot = SimpleQuote(2772.7)
    today = Date.from_ymd(1, Month.March, 2010)
    calibration_set: _CalibrationSet = []
    for moneyness, *vols in _RAW:
        strike = spot.value() * moneyness
        for t, vol in zip(_MATURITY_TIMES, vols, strict=True):
            if vol > QL_EPSILON:
                maturity = today + Period(int(365 * t), TimeUnit.Days)
                option_type = OptionType.Put if strike < spot.value() else OptionType.Call
                calibration_set.append((_option(option_type, strike, maturity), SimpleQuote(vol)))
    return _CalibrationData(spot, flat_rate(0.0, _DC, today), flat_rate(0.0, _DC, today), calibration_set)


def _interpolation_failures(data: _CalibrationData, expected: _CalibrationResults) -> list[str]:
    """``testAndreasenHugeVolatilityInterpolation``.

    Keep the calibration average check at v1.44.1 line 253 and check the local volatility average separately.
    """
    spot, r_ts, q_ts, calibration_set = data
    dc = r_ts.day_counter()
    today = r_ts.reference_date()
    ObservableSettings().evaluation_date = today

    interpl = AndreasenHugeVolatilityInterpl(
        calibration_set, spot, r_ts, q_ts, expected.interpolation_type, expected.calibration_type
    )
    failures: list[str] = []
    _, max_error, avg_error = interpl.calibration_error()
    if not (max_error <= expected.max_error and avg_error <= expected.avg_error):
        failures.append(f"calibration errors {max_error} and {avg_error}, expected {expected}")

    volatility_adapter = AndreasenHugeVolatilityAdapter(interpl, 1e-12)
    local_vol_process = GeneralizedBlackScholesProcess(
        x0=spot,
        dividend_ts=q_ts,
        risk_free_ts=r_ts,
        black_vol_ts=volatility_adapter,
        local_vol_ts=AndreasenHugeLocalVolAdapter(interpl),
    )

    lv_avg_error = lv_max_error = 0.0
    for n, (option, quote) in enumerate(calibration_set):
        strike, option_type = _strike_and_type(option)
        t = dc.year_fraction(today, option.exercise().last_date())

        expected_vol = quote.value()
        calculated_vol = volatility_adapter.black_vol_at_time(t, strike, True)
        if not abs(expected_vol - calculated_vol) <= max(1e-10, 1.01 * max_error):
            failures.append(f"strike {strike}, t = {t}: volatility {calculated_vol}, not {expected_vol}")

        option.set_pricing_engine(
            FdBlackScholesVanillaEngine(
                local_vol_process, max(30, int(100 * t)), 200, 0, FdmSchemeDesc.douglas(), True
            )
        )
        discount = r_ts.discount(t)
        fwd = spot.value() * q_ts.discount(t) / discount
        std_dev = black_formula_implied_std_dev_li_rs(
            option_type, strike, fwd, option.npv(), discount, 0.0, None, 1.0, 1e-12
        )
        lv_error = abs(std_dev / math.sqrt(t) - expected_vol)
        lv_max_error = max(lv_error, lv_max_error)
        lv_avg_error = (n * lv_avg_error + lv_error) / (n + 1)

    if not (lv_max_error <= expected.lv_max_error and avg_error <= expected.lv_avg_error):
        failures.append(f"local volatility errors {lv_max_error} and {lv_avg_error}, expected {expected}")
    if expected.cpp_lv_avg_error is None:
        if not lv_avg_error <= expected.lv_avg_error:
            failures.append(f"average local volatility error {lv_avg_error}, expected at most {expected.lv_avg_error}")
    else:
        tolerance.custom(
            lv_avg_error, expected.cpp_lv_avg_error, rel_tol=0.0, abs_tol=1e-8,
            reason="one ulp below spot 2772.7 moves the C++ piecewise constant average by 3.302e-8",
        )
    return failures


def _borovkova_example_data() -> _CalibrationData:
    # see Svetlana Borovkova, Ferry J. Permana, Implied volatility in oil markets
    # http://www.researchgate.net/publication/46493859_Implied_volatility_in_oil_markets
    today = Date.from_ymd(4, Month.January, 2018)
    r_ts, q_ts = flat_rate(0.025, _DC, today), flat_rate(0.085, _DC, today)
    spot = SimpleQuote(100)
    b1, b2, b3, b4, b5 = 0.35, 0.03, 0.005, -0.02, -0.005
    calibration_set: _CalibrationSet = []
    for strike in (35, 50, 75, 100, 125, 150, 200, 300):
        for maturity_month in (1, 3, 6, 9, 12, 15, 18, 24):
            maturity_date = today + Period(maturity_month, TimeUnit.Months)
            t = _DC.year_fraction(today, maturity_date)
            fwd = spot.value() * q_ts.discount(t) / r_ts.discount(t)
            mn = math.log(fwd / strike) / math.sqrt(t)
            vol = b1 + b2 * mn + b3 * mn * mn + b4 * t + b5 * mn * t
            if abs(mn) < 3.71 * vol:
                calibration_set.append((_option(OptionType.Call, strike, maturity_date), SimpleQuote(vol)))
    return _CalibrationData(spot, r_ts, q_ts, calibration_set)


def _arbitrage_data() -> _CalibrationData:
    today = Date.from_ymd(4, Month.January, 2018)
    calibration_set: _CalibrationSet = [
        (_option(OptionType.Call, strike, today + Period(maturity, TimeUnit.Months)), SimpleQuote(vol))
        for strike, maturity, vol in ((100, 1, 0.25), (100, 3, 0.35), (100, 6, 0.05), (150, 6, 0.35))
    ]
    return _CalibrationData(
        SimpleQuote(100), flat_rate(0.13, _DC, today), flat_rate(0.03, _DC, today), calibration_set
    )


class _SabrData(NamedTuple):
    data: _CalibrationData
    parameters: tuple[float, float, float, float]
    forward: float
    maturity: float


def _sabr_data() -> _SabrData:
    today = Date.from_ymd(4, Month.January, 2018)
    alpha, beta, nu, rho = parameters = (0.15, 0.8, 0.5, -0.48)
    forward = 0.03
    maturity_date = today + Period(20, TimeUnit.Years)
    maturity = _DC.year_fraction(today, maturity_date)
    calibration_set: _CalibrationSet = [
        (
            _option(OptionType.Call, strike, maturity_date),
            SimpleQuote(sabr_volatility(strike, forward, maturity, alpha, beta, nu, rho)),
        )
        for strike in (0.02, 0.025, 0.03, 0.035, 0.04, 0.05, 0.06)
    ]
    r_ts, q_ts = flat_rate(forward, _DC, today), flat_rate(forward, _DC, today)
    return _SabrData(
        _CalibrationData(SimpleQuote(forward), r_ts, q_ts, calibration_set), parameters, forward, maturity
    )


def test_andreasen_huge_put() -> None:
    expected = _CalibrationResults(
        CalibrationType.Put, InterpolationType.CubicSpline, 0.0015, 0.00035, 0.0020, 0.00035
    )
    failures = _interpolation_failures(_andreasen_huge_example_data(), expected)
    assert not failures, "\n".join(failures)


def test_andreasen_huge_call() -> None:
    expected = _CalibrationResults(
        CalibrationType.Call, InterpolationType.CubicSpline, 0.0015, 0.00035, 0.0015, 0.00035
    )
    failures = _interpolation_failures(_andreasen_huge_example_data(), expected)
    assert not failures, "\n".join(failures)


def test_andreasen_huge_call_put() -> None:
    expected = _CalibrationResults(
        CalibrationType.CallPut, InterpolationType.CubicSpline, 0.0015, 0.00035, 0.0015, 0.00035
    )
    failures = _interpolation_failures(_andreasen_huge_example_data(), expected)
    assert not failures, "\n".join(failures)


def test_linear_interpolation() -> None:
    expected = _CalibrationResults(
        CalibrationType.CallPut, InterpolationType.Linear, 0.0020, 0.00015, 0.0040, 0.00035
    )
    failures = _interpolation_failures(_andreasen_huge_example_data(), expected)
    assert not failures, "\n".join(failures)


def test_piecewise_constant_interpolation() -> None:
    expected = _CalibrationResults(
        CalibrationType.CallPut, InterpolationType.PiecewiseConstant, 0.0025, 0.00025, 0.0040, 0.00035,
        # The actual C++ average exceeds the limit it applies to the calibration average.
        cpp_lv_avg_error=0.00048919470947925159,
    )
    failures = _interpolation_failures(_andreasen_huge_example_data(), expected)
    assert not failures, "\n".join(failures)


def test_time_dependent_interest_rates() -> None:
    """The volatilities are those of a Heston model with zero curves."""
    data = _andreasen_huge_example_data()
    spot = data.spot
    today = data.r_ts.reference_date()
    ObservableSettings().evaluation_date = today

    dates = [today, *(today + Period(n, TimeUnit.Days) for n in (41, 75, 165, 256, 345, 524, 2190))]
    r_ts = InterpolatedZeroCurve(dates, [0.0167, 0.023, 0.03234, 0.034, 0.038, 0.042, 0.047, 0.053], _DC)
    q_ts = InterpolatedZeroCurve(dates, [0.01, 0.011, 0.013, 0.014, 0.02, 0.025, 0.067, 0.072], _DC)
    heston_model = HestonModel(
        HestonProcess(
            risk_free_rate=r_ts, dividend_yield=q_ts, s0=spot, v0=0.09, kappa=2.0, theta=0.09, sigma=0.4, rho=-0.75
        )
    )
    heston_engine = AnalyticHestonEngine.with_integration(
        heston_model, ComplexLogFormula.AndersenPiterbarg, FourierIntegration.discrete_trapezoid(128)
    )

    calibration_set: _CalibrationSet = []
    for option, _ in data.calibration_set:
        strike, option_type = _strike_and_type(option)
        t = _DC.year_fraction(today, option.exercise().last_date())
        discount = r_ts.discount(t)
        fwd = spot.value() * q_ts.discount(t) / discount
        option.set_pricing_engine(heston_engine)
        std_dev = black_formula_implied_std_dev_li_rs(
            option_type, strike, fwd, option.npv(), discount, 0.0, None, 1.0, 1e-12
        )
        calibration_set.append((option, SimpleQuote(std_dev / math.sqrt(t))))

    expected = _CalibrationResults(
        CalibrationType.CallPut, InterpolationType.CubicSpline, 0.0020, 0.0003, 0.0020, 0.0004
    )
    failures = _interpolation_failures(_CalibrationData(spot, r_ts, q_ts, calibration_set), expected)
    assert not failures, "\n".join(failures)


def test_single_option_calibration() -> None:
    today = Date.from_ymd(4, Month.January, 2018)
    r_ts, q_ts = flat_rate(0.025, _DC, today), flat_rate(0.085, _DC, today)
    strike = 10.0
    vol = 0.3
    maturity = today + Period(1, TimeUnit.Years)
    spot = SimpleQuote(strike)
    calibration_set: _CalibrationSet = [(_option(OptionType.Call, strike, maturity), SimpleQuote(vol))]

    failures: list[str] = []
    for interpolation in (
        InterpolationType.Linear,
        InterpolationType.CubicSpline,
        InterpolationType.PiecewiseConstant,
    ):
        for calibration in (CalibrationType.Put, CalibrationType.Call, CalibrationType.CallPut):
            volatility_adapter = AndreasenHugeVolatilityAdapter(
                AndreasenHugeVolatilityInterpl(calibration_set, spot, r_ts, q_ts, interpolation, calibration, 50)
            )
            calculated = volatility_adapter.black_vol(maturity, strike)
            if not abs(calculated - vol) <= 1e-4:
                failures.append(f"{interpolation.name}, {calibration.name}: {calculated}, not {vol}")
    assert not failures, "\n".join(failures)


def test_arbitrage_free() -> None:
    failures: list[str] = []
    for spot, r_ts, q_ts, calibration_set in (_borovkova_example_data(), _arbitrage_data()):
        dc = r_ts.day_counter()
        today = r_ts.reference_date()
        volatility_adapter = AndreasenHugeVolatilityAdapter(
            AndreasenHugeVolatilityInterpl(
                calibration_set,
                spot,
                r_ts,
                q_ts,
                InterpolationType.CubicSpline,
                CalibrationType.CallPut,
                5000,
            )
        )
        m = -0.7
        while m < 0.7:
            for weeks in range(6, 52):
                t = dc.year_fraction(today, today + Period(weeks, TimeUnit.Weeks))
                fwd = spot.value() * q_ts.discount(t) / r_ts.discount(t)

                # J. Gatheral, Arbitrage-free SVI volatility surfaces
                # http://mfe.baruch.cuny.edu/wp-content/uploads/2013/01/OsakaSVI2012.pdf
                eps = 0.025
                k = fwd * math.exp(m)
                km = fwd * math.exp(m - eps)
                kp = fwd * math.exp(m + eps)
                w = volatility_adapter.black_variance_at_time(t, k, True)
                w_p = volatility_adapter.black_variance_at_time(t, kp, True)
                w_m = volatility_adapter.black_variance_at_time(t, km, True)
                w1 = (w_p - w_m) / (2 * eps)
                w2 = (w_p + w_m - 2 * w) / (eps * eps)
                a = 1 - m * w1 / (2 * w)
                g_k = a * a - w1 * w1 / 4 * (1 / w + 0.25) + 0.5 * w2
                if not g_k >= 0:
                    failures.append(f"strike {k}, forward {fwd}, t = {t}: g_k = {g_k}")

                delta_t = 1.0 / 365.0
                fwd_pt = spot.value() * q_ts.discount(t + delta_t) / r_ts.discount(t + delta_t)
                w_pt = volatility_adapter.black_variance_at_time(t + delta_t, fwd_pt * math.exp(m), True)
                w_t = (w_pt - w) / delta_t
                if not w_t >= -1e-8:
                    failures.append(f"strike {k}, forward {fwd}, t = {t}: w = {w}, w_t = {w_t}")
            m += 0.05
    assert not failures, "\n".join(failures)


def test_barrier_option_pricing() -> None:
    today = Date.from_ymd(4, Month.January, 2018)
    r_ts, q_ts = flat_rate(0.01, _DC, today), flat_rate(0.03, _DC, today)
    spot = SimpleQuote(100)
    heston_model = HestonModel(
        HestonProcess(
            risk_free_rate=r_ts, dividend_yield=q_ts, s0=spot, v0=0.04, kappa=2.0, theta=0.04, sigma=0.4, rho=-0.75
        )
    )
    heston_vol = HestonBlackVolSurface(heston_model)
    dupire_local_vol_process = GeneralizedBlackScholesProcess(
        x0=spot, dividend_ts=q_ts, risk_free_ts=r_ts, black_vol_ts=heston_vol
    )

    calibration_set: _CalibrationSet = []
    for strike in (25, 50, 75, 90, 100, 110, 125, 150, 200, 400):
        for maturity_month in (1, 3, 6, 9, 12):
            maturity_date = today + Period(maturity_month, TimeUnit.Months)
            t = _DC.year_fraction(today, maturity_date)
            vol = heston_vol.black_vol_at_time(t, strike)
            mn = math.log(spot.value() / strike) / math.sqrt(t)
            if abs(mn) < 3.07 * vol:
                calibration_set.append((_option(OptionType.Call, strike, maturity_date), SimpleQuote(vol)))

    interpl = AndreasenHugeVolatilityInterpl(calibration_set, spot, r_ts, q_ts)
    andreasen_huge_local_vol_process = GeneralizedBlackScholesProcess(
        x0=spot,
        dividend_ts=q_ts,
        risk_free_ts=r_ts,
        black_vol_ts=heston_vol,
        local_vol_ts=AndreasenHugeLocalVolAdapter(interpl),
    )

    barrier_option = BarrierOption(
        BarrierType.DownOut,
        80.0,
        0.0,
        PlainVanillaPayoff(OptionType.Put, 120.0),
        EuropeanExercise(today + Period(1, TimeUnit.Years)),
    )
    barrier_option.set_pricing_engine(
        FdBlackScholesBarrierEngine(dupire_local_vol_process, 50, 100, 0, FdmSchemeDesc.douglas(), True, 0.2)
    )
    dupire_npv = barrier_option.npv()
    barrier_option.set_pricing_engine(
        FdBlackScholesBarrierEngine(
            andreasen_huge_local_vol_process, 200, 400, 0, FdmSchemeDesc.douglas(), True, 0.25
        )
    )
    andreasen_huge_npv = barrier_option.npv()
    assert abs(andreasen_huge_npv - dupire_npv) <= 0.15, (andreasen_huge_npv, dupire_npv)


def test_peter_and_fabiens_example() -> None:
    # http://chasethedevil.github.io/post/andreasen-huge-extrapolation/
    (spot, r_ts, q_ts, calibration_set), (alpha, beta, nu, rho), forward, maturity = _sabr_data()
    vol_adapter = AndreasenHugeVolatilityAdapter(AndreasenHugeVolatilityInterpl(calibration_set, spot, r_ts, q_ts))
    failures: list[str] = []
    strike = 0.02
    while strike < 0.06:
        sabr_vol = sabr_volatility(strike, forward, maturity, alpha, beta, nu, rho)
        ah_vol = vol_adapter.black_vol_at_time(maturity, strike, True)
        if not abs(sabr_vol - ah_vol) <= 0.005:
            failures.append(f"strike {strike}: {ah_vol}, SABR {sabr_vol}")
        strike += 0.001
    assert not failures, "\n".join(failures)


def test_different_optimizers() -> None:
    spot, r_ts, q_ts, calibration_set = _sabr_data().data
    failures: list[str] = []
    for optimization_method in (LevenbergMarquardt(), BFGS(), Simplex(0.2)):
        _, _, avg_error = AndreasenHugeVolatilityInterpl(
            calibration_set,
            spot,
            r_ts,
            q_ts,
            InterpolationType.CubicSpline,
            CalibrationType.Call,
            400,
            None,
            None,
            optimization_method,
        ).calibration_error()
        if not avg_error <= 0.0001:
            failures.append(f"{type(optimization_method).__name__}: average error {avg_error}")
    assert not failures, "\n".join(failures)


def test_moving_reference_date() -> None:
    today = Date.from_ymd(4, Month.January, 2018)
    ObservableSettings().evaluation_date = today
    maturity = today + Period(1, TimeUnit.Months)
    ts = flat_rate(0.04, _DC)
    s0 = 100.0
    implied_vol = 0.2
    interpl = AndreasenHugeVolatilityInterpl(
        [(_option(OptionType.Call, s0, maturity), SimpleQuote(implied_vol))], SimpleQuote(s0), ts, ts
    )
    tol = 1e-8
    volatility_adapter = AndreasenHugeVolatilityAdapter(interpl, tol)
    local_vol_adapter = AndreasenHugeLocalVolAdapter(interpl)
    assert volatility_adapter.reference_date() == today
    assert local_vol_adapter.reference_date() == today

    mod_today = Date.from_ymd(15, Month.January, 2018)
    ObservableSettings().evaluation_date = mod_today
    assert volatility_adapter.reference_date() == mod_today
    assert local_vol_adapter.reference_date() == mod_today

    mod_implied_vol = volatility_adapter.black_vol(maturity, s0, True)
    assert abs(mod_implied_vol - implied_vol) <= 10 * tol, mod_implied_vol


def test_flat_vol_calibration() -> None:
    ref = Date.from_ymd(1, Month.November, 2019)
    ObservableSettings().evaluation_date = ref
    expiries: Sequence[Date] = [
        *(ref + Period(n, TimeUnit.Months) for n in (1, 3, 6, 9)),
        *(ref + Period(n, TimeUnit.Years) for n in (1, 2, 3, 4, 5, 7, 10)),
    ]
    spot = SimpleQuote(100.0)
    r_ts, q_ts = flat_rate(0.02, _DC, ref), flat_rate(0.0, _DC, ref)
    vol = SimpleQuote(0.18)

    calibration_set: _CalibrationSet = []
    for expiry in expiries:
        t = r_ts.time_from_reference(expiry)
        fwd = spot.value() / r_ts.discount(t) * q_ts.discount(t)
        for m in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5):
            strike = fwd * m
            mn = math.log(fwd / strike) / math.sqrt(t)
            if abs(mn) < 3.72 * vol.value():
                option_type = OptionType.Call if strike > fwd else OptionType.Put
                calibration_set.append((_option(option_type, strike, expiry), vol))

    expected = _CalibrationResults(
        CalibrationType.Put, InterpolationType.CubicSpline, 1e-10, 1e-10, 0.0006, 0.0002
    )
    failures = _interpolation_failures(_CalibrationData(spot, r_ts, q_ts, calibration_set), expected)
    assert not failures, "\n".join(failures)


def test_andreasen_huge_volatility_adapter_atm_level() -> None:
    today = Date.from_ymd(4, Month.March, 2026)
    ObservableSettings().evaluation_date = today
    s0 = 100.0
    r_ts, q_ts = flat_rate(0.05, _DC, today), flat_rate(0.02, _DC, today)
    vol = SimpleQuote(0.20)
    maturity = today + Period(1, TimeUnit.Years)
    calibration_set: _CalibrationSet = [
        (_option(OptionType.Call, strike, maturity), vol) for strike in (80.0, 100.0, 120.0)
    ]
    surface = AndreasenHugeVolatilityAdapter(
        AndreasenHugeVolatilityInterpl(calibration_set, SimpleQuote(s0), r_ts, q_ts)
    )
    failures: list[str] = []
    for t in (0.25, 0.5, 1.0):
        expected = s0 * q_ts.discount(t) / r_ts.discount(t)
        calculated = surface.atm_level(t)
        if not abs(calculated - expected) <= 1e-12:
            failures.append(f"t = {t}: {calculated}, not {expected}")
    assert not failures, "\n".join(failures)
