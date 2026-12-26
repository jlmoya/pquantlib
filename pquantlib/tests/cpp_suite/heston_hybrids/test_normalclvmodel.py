"""The normal CLV model.

# C++ parity: test-suite/normalclvmodel.cpp (v1.44.1).
"""

from __future__ import annotations

import numpy as np

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.actual_actual import ActualActual, Convention
from pquantlib.exercise import EuropeanExercise
from pquantlib.experimental.finitedifferences.fd_ornstein_uhlenbeck_vanilla_engine import (
    FdOrnsteinUhlenbeckVanillaEngine,
)
from pquantlib.experimental.models.normal_clv_model import NormalCLVModel
from pquantlib.experimental.volatility.sabr_vol_term_structure import SABRVolTermStructure
from pquantlib.instruments.double_barrier_option import DoubleBarrierOption, DoubleBarrierType
from pquantlib.instruments.vanilla_option import VanillaOption
from pquantlib.math import ieee
from pquantlib.math.array import Array
from pquantlib.math.constants import QL_EPSILON
from pquantlib.math.randomnumbers.rng_traits import LowDiscrepancy
from pquantlib.math.randomnumbers.sobol_brownian_bridge_rsg import SobolBrownianBridgeRsg
from pquantlib.math.statistics.general_statistics import GeneralStatistics
from pquantlib.methods.finitedifferences.utilities.bsm_rnd_calculator import BSMRNDCalculator
from pquantlib.methods.finitedifferences.utilities.heston_rnd_calculator import HestonRNDCalculator
from pquantlib.methods.montecarlo.path_generator import PathGenerator
from pquantlib.models.equity.heston_model import HestonModel
from pquantlib.payoffs import CashOrNothingPayoff, OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.barrier.analytic_double_barrier_binary_engine import (
    AnalyticDoubleBarrierBinaryEngine,
)
from pquantlib.pricingengines.vanilla.analytic_european_engine import AnalyticEuropeanEngine
from pquantlib.pricingengines.vanilla.analytic_heston_engine import AnalyticHestonEngine
from pquantlib.processes.ornstein_uhlenbeck_process import OrnsteinUhlenbeckProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.heston_black_vol_surface import HestonBlackVolSurface
from pquantlib.time.month import Month
from pquantlib.time.time_grid import TimeGrid

from ..basics._tools import date, days, months, set_evaluation_date, weeks, years
from ..heston._tools import european, heston_process, value
from ..linear_algebra._tools import Failures
from ..utilities import flat_rate, flat_vol
from ._tools import CLVModelPayoff, bs_process


def test_bs_cumlative_distribution_function() -> None:
    dc = Actual365Fixed()
    today = date(22, Month.June, 2016)
    maturity = today + months(6)
    process = bs_process(
        SimpleQuote(100.0), flat_rate(0.05, dc, today), flat_rate(0.1, dc, today), flat_vol(0.25, dc, today)
    )
    model = NormalCLVModel(process, None, [], 5)
    rnd_calculator = BSMRNDCalculator(process)

    t = dc.year_fraction(today, maturity)
    failures = Failures()
    for x in range(10, 400, 10):
        failures.within(model.cdf(maturity, float(x)), rnd_calculator.cdf(ieee.log(x), t), 1e5 * QL_EPSILON, x)
    failures.check()


def test_heston_cumlative_distribution_function() -> None:
    dc = Actual365Fixed()
    today = date(22, Month.June, 2016)
    maturity = today + years(1)
    spot = SimpleQuote(100.0)
    q_ts = flat_rate(0.05, dc, today)
    r_ts = flat_rate(0.1, dc, today)
    process = heston_process(r_ts, q_ts, 100.0, (0.01, 2.0, 0.09, 0.4, -0.75))
    model = NormalCLVModel(
        bs_process(spot, q_ts, r_ts, HestonBlackVolSurface(HestonModel(process))), None, [], 5
    )
    rnd_calculator = HestonRNDCalculator(process)

    t = dc.year_fraction(today, maturity)
    failures = Failures()
    for x in range(10, 400, 25):
        failures.within(model.cdf(maturity, float(x)), rnd_calculator.cdf(ieee.log(x), t), 1e-6, x)
    failures.check()


def test_illustrative_1d_example() -> None:
    """The example of A. Grzelak, 2015, The CLV Framework - A Fresh Look at Efficient Pricing with Smile."""
    dc = Actual360()
    today = date(22, Month.June, 2016)
    s0, r_rate = 1.0, 0.03
    sabr_vol = SABRVolTermStructure(
        alpha=0.2, beta=0.5, gamma=0.2, rho=-0.9, s0=s0, r=r_rate, reference_date=today, day_counter=dc
    )
    process = bs_process(
        SimpleQuote(s0), flat_rate(0.0, dc, today), flat_rate(r_rate, dc, today), sabr_vol
    )
    ou_process = OrnsteinUhlenbeckProcess(1.3, 0.25, 1.0, 0.1)

    maturity_dates = [today + days(n) for n in (18, 90, 180, 360, 720)]
    model = NormalCLVModel(process, ou_process, maturity_dates, 4)
    g = model.g()

    expected_x = ((1.070, 0.984, 0.903, 0.817), (0.879, 0.668, 0.472, 0.261), (0.528, 0.282, 0.052, -0.194))
    expected_s = ((1.104, 1.035, 0.969, 0.895), (1.328, 1.122, 0.911, 0.668), (1.657, 1.283, 0.854, 0.339))
    c = (2.3344, 0.7420, -0.7420, -2.3344)

    tol = 0.001
    failures = Failures()
    for maturity, xs, ss in zip((maturity_dates[0], maturity_dates[2], maturity_dates[4]), expected_x, expected_s, strict=True):
        t = dc.year_fraction(today, maturity)
        expectation = ou_process.expectation_1d(0.0, ou_process.x0(), t)
        std_deviation = ou_process.std_deviation_1d(0.0, ou_process.x0(), t)
        for j in range(4):
            failures.within(float(model.collocation_points_x(maturity)[j]), xs[j], tol, "x", t, j)
            failures.within(float(model.collocation_points_y(maturity)[j]), ss[j], tol, "s", t, j)
            failures.within(g(t, expectation + std_deviation * c[j]), ss[j], tol, "g", t, j)
    failures.check()


def test_monte_carlo_bs_option_pricing() -> None:
    dc = Actual365Fixed()
    today = date(22, Month.June, 2016)
    maturity = today + years(1)
    t = dc.year_fraction(today, maturity)
    strike = 110.0
    payoff = PlainVanillaPayoff(OptionType.Call, strike)
    exercise = EuropeanExercise(maturity)

    x0 = 100.0
    r_ts = flat_rate(0.10, dc, today)
    process = bs_process(
        SimpleQuote(x0), flat_rate(0.04, dc, today), r_ts, flat_vol(0.25, dc, today)
    )
    ou_process = OrnsteinUhlenbeckProcess(2.3, 0.35, x0, 100.0)
    model = NormalCLVModel(process, ou_process, [today + months(6), maturity], 8)
    g = model.g()

    ld = LowDiscrepancy.make_sequence_generator(1, 23455)
    stat = GeneralStatistics()
    for _ in range(32767):
        dw = float(ld.next_sequence().value[0])
        stat.add(payoff(g(t, ou_process.evolve_1d(0.0, x0, t, dw))))

    expected = value(VanillaOption(payoff, exercise), AnalyticEuropeanEngine(process))
    tol = 0.01
    failures = Failures()
    failures.within(stat.mean() * r_ts.discount(maturity), expected, tol, "Monte Carlo")

    fdm_option = VanillaOption(CLVModelPayoff(OptionType.Call, strike, lambda x: g(t, x)), exercise)
    calculated = value(fdm_option, FdOrnsteinUhlenbeckVanillaEngine(ou_process, r_ts, 50, 800))
    failures.within(calculated, expected, tol, "finite differences")
    failures.check()


def test_moustache_graph() -> None:
    """Double no-touch prices of Black-Scholes and of the normal CLV model.

    The comparison is derived from figure 8.8 in Iain J. Clark, Foreign Exchange Option Pricing: A Practitioner's Guide.
    """
    dc = ActualActual(Convention.ISDA)
    todays_date = date(5, Month.August, 2016)
    maturity_date = todays_date + years(1)
    maturity_time = dc.year_fraction(todays_date, maturity_date)
    set_evaluation_date(todays_date)

    s0 = 100.0
    spot = SimpleQuote(s0)
    r_ts = flat_rate(0.02, dc)
    q_ts = flat_rate(0.01, dc)
    theta = 0.06
    heston_model = HestonModel(heston_process(r_ts, q_ts, s0, (0.09, 1.0, theta, 0.8, -0.8)))
    process = bs_process(spot, q_ts, r_ts, HestonBlackVolSurface(heston_model))
    ou_process = OrnsteinUhlenbeckProcess(-0.80, 0.15, 100.0, 100.0)

    vanilla_option = european(OptionType.Call, s0, maturity_date)
    atm_vol = vanilla_option.implied_volatility(
        value(vanilla_option, AnalyticHestonEngine(heston_model)),
        bs_process(spot, q_ts, r_ts, flat_vol(ieee.sqrt(theta), dc)),
    )
    analytic_engine = AnalyticDoubleBarrierBinaryEngine(
        bs_process(spot, q_ts, r_ts, flat_vol(atm_vol, dc))
    )

    maturities = [todays_date + weeks(2)]
    while maturities[-1] < maturity_date:
        maturities.append(maturities[-1] + weeks(2))
    g = NormalCLVModel(process, ou_process, maturities, 8).g()

    payoff = CashOrNothingPayoff(OptionType.Call, 0.0, 1.0)
    distances = [10.0 + 5.0 * i for i in range(18)]
    barriers = [(max(s0 - distance, 1e-2), s0 + distance) for distance in distances]
    bs_npv: list[float] = []
    for low, high in barriers:
        option = DoubleBarrierOption(
            DoubleBarrierType.KnockOut, low, high, 0.0, payoff, EuropeanExercise(maturity_date)
        )
        option.set_pricing_engine(analytic_engine)
        bs_npv.append(option.npv())

    t_steps = 200
    grid = TimeGrid.regular(maturity_time, t_steps)
    path_generator = PathGenerator.with_time_grid(ou_process, grid, SobolBrownianBridgeRsg(1, t_steps))
    stats = [GeneralStatistics() for _ in barriers]
    df = r_ts.discount(maturity_date)

    paths_at_once = 1000
    for _ in range(100000 // paths_at_once):
        kernel: Array = np.array([path_generator.next().value.values.copy() for _ in range(paths_at_once)])
        touched = np.zeros((len(barriers), paths_at_once), dtype=np.bool_)
        s = kernel[:, 0]
        for j in range(1, t_steps + 1):
            s = g.at_points(grid[j], kernel[:, j])
            for u, (low, high) in enumerate(barriers):
                touched[u] |= (s <= low) | (s >= high)
        not_touched = [df * payoff(x) for x in s.tolist()]
        for stat, touch in zip(stats, touched.tolist(), strict=True):
            for is_touched, price in zip(touch, not_touched, strict=True):
                stat.add(0.0 if is_touched else price)

    expected = (
        0.0093023407, 0.090099067, 0.13903052, 0.11206888, 0.059511722, 0.016627484, -0.0091168814, -0.020725808,
        -0.022513829, -0.020280851, -0.015967361, -0.011476705, -0.0071604902, -0.003219595, -0.00014875974,
        0.0049910036, 0.0034770584, 0.0023821554,
    )  # fmt: skip
    failures = Failures()
    for u, barrier in enumerate(barriers):
        failures.within(stats[u].mean() - bs_npv[u], expected[u], 1e-5, "barriers", barrier)
    failures.check()
