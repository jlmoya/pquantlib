"""The square-root CLV model.

# C++ parity: test-suite/squarerootclvmodel.cpp (v1.44.1).
"""

from __future__ import annotations

from collections.abc import Callable

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.actual_actual import ActualActual, Convention
from pquantlib.experimental.models.square_root_clv_model import SquareRootCLVModel
from pquantlib.experimental.volatility.sabr_vol_term_structure import SABRVolTermStructure
from pquantlib.math import ieee
from pquantlib.math.array import Array
from pquantlib.math.distributions.boost_non_central_chi_squared import BoostNonCentralChiSquared
from pquantlib.math.integrals.lobatto import GaussLobattoIntegral
from pquantlib.math.interpolations.lagrange_interpolation import LagrangeInterpolation
from pquantlib.payoffs import OptionType
from pquantlib.pricingengines.black_calculator import BlackCalculator
from pquantlib.processes.square_root_process import SquareRootProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.time.month import Month

from ..basics._tools import date, days, months, set_evaluation_date, weeks, years
from ..linear_algebra._tools import Failures
from ..utilities import flat_rate, flat_vol
from ._tools import CLVModelPayoff, bs_process


def _kernel_distribution(process: SquareRootProcess, t: float) -> BoostNonCentralChiSquared:
    kappa, theta, sigma = process.a(), process.b(), process.sigma()
    df = 4 * theta * kappa / (sigma * sigma)
    ncp = 4 * kappa * ieee.exp(-kappa * t) / (sigma * sigma * (1 - ieee.exp(-kappa * t))) * process.x0()
    return BoostNonCentralChiSquared(df, ncp)


def _undiscounted_price(
    option_type: OptionType,
    strike: float,
    g: Callable[[float], float],
    distribution: BoostNonCentralChiSquared,
    x: Array,
    accuracy: float,
) -> float:
    payoff = CLVModelPayoff(option_type, strike, g)
    return GaussLobattoIntegral(1000, accuracy)(lambda xi: payoff(xi) * distribution.pdf(xi), float(x[0]), float(x[-1]))


def test_square_root_clv_vanilla_pricing() -> None:
    todays_date = date(5, Month.October, 2016)
    set_evaluation_date(todays_date)
    dc = ActualActual(Convention.ISDA)
    maturity_date = todays_date + months(3)
    maturity = dc.year_fraction(todays_date, maturity_date)

    s0 = 100.0
    r_ts = flat_rate(0.08, dc)
    q_ts = flat_rate(0.03, dc)
    vol_ts = flat_vol(0.3, dc, todays_date)
    fwd = s0 * q_ts.discount(maturity) / r_ts.discount(maturity)
    process = bs_process(SimpleQuote(s0), q_ts, r_ts, vol_ts)
    sqrt_process = SquareRootProcess(0.06, 1.0, 0.2, 0.09)

    model = SquareRootCLVModel(process, sqrt_process, [maturity_date], 14, 1 - 1e-14, 1e-14)
    x = model.collocation_points_x(maturity_date)
    g = LagrangeInterpolation(x, model.collocation_points_y(maturity_date))
    distribution = _kernel_distribution(sqrt_process, maturity)

    failures = Failures()
    for strike in (50.0, 75.0, 100.0, 125.0, 150.0, 200.0):
        option_type = OptionType.Call if strike > fwd else OptionType.Put
        expected = BlackCalculator.from_type_strike(
            option_type,
            strike,
            fwd,
            ieee.sqrt(vol_ts.black_variance_at_time(maturity, strike)),
            r_ts.discount(maturity),
        ).value()
        calculated = _undiscounted_price(option_type, strike, g, distribution, x, 1e-6) * r_ts.discount(maturity)
        failures.within(calculated, expected, 5e-3, "strike", strike)
    failures.check()


def test_square_root_clv_mapping_function() -> None:
    todays_date = date(16, Month.October, 2016)
    set_evaluation_date(todays_date)
    maturity_date = todays_date + years(1)
    dc = Actual365Fixed()

    s0, r = 100.0, 0.05
    r_ts = flat_rate(r, dc)
    q_ts = flat_rate(0.02, dc)
    sabr_vol = SABRVolTermStructure(
        alpha=0.2, beta=0.95, gamma=0.8, rho=-0.9, s0=s0, r=r, reference_date=todays_date, day_counter=dc
    )
    process = bs_process(SimpleQuote(s0), q_ts, r_ts, sabr_vol)

    calibration_dates = [todays_date + months(3)]
    while calibration_dates[-1] < maturity_date:
        calibration_dates.append(calibration_dates[-1] + weeks(1))
    sqrt_process = SquareRootProcess(0.09, 1.0, 0.2, 0.09)
    model = SquareRootCLVModel(process, sqrt_process, calibration_dates, 14, 1 - 1e-10, 1e-10)
    g = model.g()

    failures = Failures()
    for offset in (92, 182, 183, 184, 185, 186, 365):
        m = todays_date + days(offset)
        t = dc.year_fraction(todays_date, m)
        distribution = _kernel_distribution(sqrt_process, t)
        fwd = s0 * q_ts.discount(m) / r_ts.discount(m)
        x = model.collocation_points_x(m)
        for strike in (80.0, 100.0, 120.0):
            option_type = OptionType.Call if strike > fwd else OptionType.Put
            expected = BlackCalculator.from_type_strike(
                option_type, strike, fwd, ieee.sqrt(sabr_vol.black_variance(m, strike)), r_ts.discount(m)
            ).value()
            calculated = _undiscounted_price(
                option_type, strike, lambda xi, t=t: g(t, xi), distribution, x, 1e-3
            ) * r_ts.discount(m)
            failures.expect(
                abs(expected) <= 0.01 or abs((calculated - expected) / calculated) <= 0.075,
                offset, strike, "calculated", calculated, "expected", expected,
            )  # fmt: skip
    failures.check()
