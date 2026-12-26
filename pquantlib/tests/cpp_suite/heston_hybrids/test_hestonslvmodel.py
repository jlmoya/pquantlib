"""The Heston stochastic local volatility model: Fokker-Planck equations, calibrations and pricing.

# C++ parity: test-suite/hestonslvmodel.cpp (v1.44.1).
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from pquantlib import qassert
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.actual_actual import ActualActual, Convention
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.exceptions import LibraryException
from pquantlib.exercise import EuropeanExercise
from pquantlib.instruments.double_barrier_option import DoubleBarrierOption, DoubleBarrierType
from pquantlib.instruments.vanilla_option import VanillaOption
from pquantlib.math import elementwise, ieee
from pquantlib.math.array import Array
from pquantlib.math.closeness import close_enough
from pquantlib.math.constants import M_TWOPI, QL_EPSILON
from pquantlib.math.distributions.gamma_function import GammaFunction
from pquantlib.math.integrals.discrete_integrals import DiscreteSimpsonIntegral
from pquantlib.math.integrals.lobatto import GaussLobattoIntegral
from pquantlib.math.interpolations.bicubic_spline import Bicubic
from pquantlib.math.interpolations.cubic_interpolation import CubicNaturalSpline
from pquantlib.math.matrix import Matrix, matrix_product
from pquantlib.math.randomnumbers.sobol_brownian_bridge_rsg import SobolBrownianBridgeRsg
from pquantlib.math.randomnumbers.sobol_rsg import DirectionIntegers
from pquantlib.math.solvers1d.brent import Brent
from pquantlib.math.statistics.general_statistics import GeneralStatistics
from pquantlib.methods.finitedifferences.meshers.concentrating_1d_mesher import Concentrating1dMesher
from pquantlib.methods.finitedifferences.meshers.fdm_black_scholes_mesher import FdmBlackScholesMesher
from pquantlib.methods.finitedifferences.meshers.fdm_mesher import FdmMesher
from pquantlib.methods.finitedifferences.meshers.fdm_mesher_composite import FdmMesherComposite
from pquantlib.methods.finitedifferences.meshers.predefined_1d_mesher import Predefined1dMesher
from pquantlib.methods.finitedifferences.meshers.uniform_1d_mesher import Uniform1dMesher
from pquantlib.methods.finitedifferences.operators.fdm_black_scholes_fwd_op import FdmBlackScholesFwdOp
from pquantlib.methods.finitedifferences.operators.fdm_heston_fwd_op import FdmHestonFwdOp
from pquantlib.methods.finitedifferences.operators.fdm_linear_op_composite import FdmLinearOpComposite
from pquantlib.methods.finitedifferences.operators.fdm_local_vol_fwd_op import FdmLocalVolFwdOp
from pquantlib.methods.finitedifferences.operators.fdm_square_root_fwd_op import (
    FdmSquareRootFwdOp,
    TransformationType,
)
from pquantlib.methods.finitedifferences.schemes.douglas_scheme import DouglasScheme
from pquantlib.methods.finitedifferences.schemes.fdm_scheme_desc import FdmSchemeDesc
from pquantlib.methods.finitedifferences.schemes.hundsdorfer_scheme import HundsdorferScheme
from pquantlib.methods.finitedifferences.schemes.modified_craig_sneyd_scheme import ModifiedCraigSneydScheme
from pquantlib.methods.finitedifferences.utilities.fdm_heston_greens_fct import (
    FdmHestonGreensFct,
    FdmHestonGreensFctAlgorithm,
)
from pquantlib.methods.finitedifferences.utilities.fdm_mesher_integral import FdmMesherIntegral
from pquantlib.methods.finitedifferences.utilities.local_vol_rnd_calculator import LocalVolRNDCalculator
from pquantlib.methods.finitedifferences.utilities.square_root_process_rnd_calculator import (
    SquareRootProcessRNDCalculator,
)
from pquantlib.models.equity.heston_model import HestonModel
from pquantlib.models.equity.heston_slv_fdm_model import HestonSLVFDMModel, HestonSLVFokkerPlanckFdmParams
from pquantlib.models.equity.heston_slv_mc_model import HestonSLVMCModel
from pquantlib.models.marketmodels.browniangenerators.sobol_brownian_generator import (
    SobolBrownianGenerator,
    SobolBrownianGeneratorFactory,
)
from pquantlib.payoffs import CashOrNothingPayoff, OptionType, PlainVanillaPayoff, StrikedTypePayoff
from pquantlib.pricingengines.barrier.analytic_double_barrier_binary_engine import (
    AnalyticDoubleBarrierBinaryEngine,
)
from pquantlib.pricingengines.barrier.fd_heston_double_barrier_engine import FdHestonDoubleBarrierEngine
from pquantlib.pricingengines.vanilla.analytic_european_engine import AnalyticEuropeanEngine
from pquantlib.pricingengines.vanilla.analytic_heston_engine import (
    AnalyticHestonEngine,
    ComplexLogFormula,
    Integration,
)
from pquantlib.pricingengines.vanilla.analytic_pdf_heston_engine import AnalyticPDFHestonEngine
from pquantlib.pricingengines.vanilla.fd_black_scholes_vanilla_engine import FdBlackScholesVanillaEngine
from pquantlib.pricingengines.vanilla.fd_heston_vanilla_engine import FdHestonVanillaEngine
from pquantlib.pricingengines.vanilla.mc_european_heston_engine import MakeMCEuropeanHestonEngine
from pquantlib.processes.black_scholes_merton_process import BlackScholesMertonProcess
from pquantlib.processes.heston_slv_process import HestonSLVProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.black_variance_surface import (
    BlackVarianceSurface,
    Extrapolation,
)
from pquantlib.termstructures.volatility.equity_fx.fixed_local_vol_surface import FixedLocalVolSurface
from pquantlib.termstructures.volatility.equity_fx.heston_black_vol_surface import HestonBlackVolSurface
from pquantlib.termstructures.volatility.equity_fx.local_constant_vol import LocalConstantVol
from pquantlib.termstructures.volatility.equity_fx.local_vol_surface import LocalVolSurface
from pquantlib.termstructures.volatility.equity_fx.local_vol_term_structure import LocalVolTermStructure
from pquantlib.termstructures.volatility.equity_fx.no_except_local_vol_surface import NoExceptLocalVolSurface
from pquantlib.time.calendar import Calendar
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.time_grid import TimeGrid

from ..basics._tools import date, evaluation_date, months, set_evaluation_date, weeks, years
from ..heston._tools import european, heston_model, heston_process, value
from ..linear_algebra._tools import Failures
from ..utilities import flat_rate, flat_vol
from ._tools import bs_process


def _fokker_planck_price_1d(
    mesher: FdmMesher, op: FdmLinearOpComposite, payoff: StrikedTypePayoff, x0: float, maturity: float, t_grid: int
) -> float:
    x: list[float] = mesher.locations(0).tolist()
    p: Array = np.zeros(len(x), dtype=np.float64)
    qassert.require(len(x) > 3 and x[1] <= x0 and x[-2] >= x0, "insufficient mesher")

    upper = bisect_right(x, x0)
    lower = upper - 1
    if close_enough(x[upper], x0):
        p[upper] = 1.0 / ((x[upper + 1] - x[upper - 1]) / 2.0)
    elif close_enough(x[lower], x0):
        p[lower] = 1.0 / ((x[lower + 1] - x[lower - 1]) / 2.0)
    else:
        dx = x[upper] - x[lower]
        lower_p = (x[upper] - x0) / dx
        upper_p = (x0 - x[lower]) / dx
        p[lower] = lower_p / ((x[lower + 1] - x[lower - 1]) / 2.0)
        p[upper] = upper_p / ((x[upper + 1] - x[upper - 1]) / 2.0)

    evolver = DouglasScheme(FdmSchemeDesc.douglas().theta, op)
    dt = maturity / t_grid
    evolver.set_step(dt)
    t = dt
    while t <= maturity + 20 * QL_EPSILON:
        p = evolver.step(p, t)
        t += dt

    payoff_times_density = np.array([payoff(ieee.exp(x_i)) * p_i for x_i, p_i in zip(x, p.tolist(), strict=True)])
    f = CubicNaturalSpline(np.array(x), payoff_times_density)
    f.enable_extrapolation()
    return GaussLobattoIntegral(1000, 1e-6)(f, x[0], x[-1])


def _stationary_log_probability(kappa: float, theta: float, sigma: float, z: float) -> float:
    alpha = 2 * kappa * theta / (sigma * sigma)
    beta = alpha / theta
    return (
        ieee.power(beta, alpha)
        * ieee.exp(z * alpha)
        * ieee.exp(-beta * ieee.exp(z) - GammaFunction.log_value(alpha))
    )


def _stationary_distribution_mesher(kappa: float, theta: float, sigma: float, v_grid: int) -> FdmMesher:
    q_min = 0.01
    q_max = 0.99
    dq = (q_max - q_min) / (v_grid - 1)
    rnd = SquareRootProcessRNDCalculator(theta, kappa, theta, sigma)
    return FdmMesherComposite(Predefined1dMesher([rnd.stationary_invcdf(q_min + i * dq) for i in range(v_grid)]))


def _price_2d(payoff: StrikedTypePayoff, p: Array, mesher: FdmMesherComposite) -> float:
    """``fokkerPlanckPrice2D`` of the payoff times the density ``p``."""
    spots, variances = (m.locations() for m in mesher.get_fdm_1d_meshers())
    payoffs = np.array([payoff(s) for s in elementwise.exp(spots).tolist()])
    return FdmMesherIntegral(mesher, DiscreteSimpsonIntegral()).integrate(np.tile(payoffs, variances.size) * p)


def _heston_px_boundary(maturity: float, eps: float, model: HestonModel) -> float:
    pdf_engine = AnalyticPDFHestonEngine(model)
    s_init = model.process().s0().value()
    return Brent().solve(
        lambda x: pdf_engine.cdf(x, maturity) - eps, s_init * 1e-3, s_init, s_init * 0.001, 1000 * s_init
    )


@dataclass(frozen=True)
class _FokkerPlanckFwdTestCase:
    """``FokkerPlanckFwdTestCase``, without the scheme and the smallest number of steps: C++ does not read them."""

    sigma: float
    x_grid: int
    v_grid: int
    t_grid_per_year: int
    avg_eps: float
    eps: float
    trafo_type: TransformationType
    greens_algorithm: FdmHestonGreensFctAlgorithm
    s0: float = 100.0
    r: float = 0.01
    q: float = 0.02
    v0: float = 0.05
    kappa: float = 1.0
    theta: float = 0.05
    rho: float = -0.75


def _variance_mesher(case: _FokkerPlanckFwdTestCase) -> Concentrating1dMesher:
    rnd = SquareRootProcessRNDCalculator(case.v0, case.kappa, case.theta, case.sigma)
    upper = rnd.stationary_invcdf(0.9995)
    if case.trafo_type == TransformationType.Log:
        upper = ieee.log(upper)
        lower = ieee.log(0.00001)
        c_points = [(lower, 1.0, False), (ieee.log(case.v0), 10.0, True), (upper, 100.0, False)]
    elif case.trafo_type == TransformationType.Plain:
        lower = rnd.stationary_invcdf(1e-5)
        c_points = [(lower, 0.0001, False), (case.v0, 0.1, True)]
    else:
        lower = 0.000075
        c_points = [(lower, 0.005, False), (case.v0, 1.0, True)]
    return Concentrating1dMesher.from_critical_points(lower, upper, case.v_grid, c_points, 1e-12)


def _heston_fokker_planck_fwd_equation(case: _FokkerPlanckFwdTestCase, failures: Failures) -> None:
    dc = ActualActual(Convention.ISDA)
    todays_date = date(28, Month.December, 2014)
    set_evaluation_date(todays_date)
    maturities = [months(1), months(3), months(6), months(9), years(1), years(2), years(3)]
    maturity = dc.year_fraction(todays_date, todays_date + maturities[-1])

    x0 = ieee.log(case.s0)
    alpha = 1.0 - 2 * case.kappa * case.theta / (case.sigma * case.sigma)
    r_ts = flat_rate(case.r, dc)
    q_ts = flat_rate(case.q, dc)
    process = heston_process(r_ts, q_ts, case.s0, (case.v0, case.kappa, case.theta, case.sigma, case.rho))
    model = HestonModel(process)
    engine = AnalyticHestonEngine(model)

    s_eps = 1e-4
    s_lower_bound = ieee.log(_heston_px_boundary(maturity, s_eps, model))
    s_upper_bound = ieee.log(_heston_px_boundary(maturity, 1 - s_eps, model))
    spot_mesher = Concentrating1dMesher(s_lower_bound, s_upper_bound, case.x_grid, (x0, 0.1), True)
    mesher = FdmMesherComposite(spot_mesher, _variance_mesher(case))

    scheme = FdmSchemeDesc.modified_craig_sneyd()
    evolver = ModifiedCraigSneydScheme(scheme.theta, scheme.mu, FdmHestonFwdOp(mesher, process, case.trafo_type))

    # step one day with the process without correlation
    e_t = 1.0 / 365
    p = FdmHestonGreensFct(mesher, process, case.trafo_type).get(e_t, case.greens_algorithm)

    strikes = (50.0, 80.0, 90.0, 100.0, 110.0, 120.0, 150.0, 200.0)
    t = e_t
    for period in maturities:
        next_maturity_date = todays_date + period
        dt = (dc.year_fraction(todays_date, next_maturity_date) - t) / case.t_grid_per_year
        evolver.set_step(dt)
        for _ in range(case.t_grid_per_year):
            p = evolver.step(p, t + dt)
            t += dt

        density = p
        if case.trafo_type == TransformationType.Power:
            density = p * elementwise.power(mesher.locations(1), -alpha)

        avg = 0.0
        for strike in strikes:
            option_type = OptionType.Call if strike > case.s0 else OptionType.Put
            payoff = PlainVanillaPayoff(option_type, strike)
            calculated = _price_2d(payoff, density, mesher) * r_ts.discount(next_maturity_date)
            expected = value(VanillaOption(payoff, EuropeanExercise(next_maturity_date)), engine)
            abs_diff = abs(expected - calculated)
            diff = min(abs_diff, abs_diff / max(QL_EPSILON, expected))
            avg += diff
            failures.expect(diff <= case.eps, case, period, strike, "calculated", calculated, "expected", expected)
        avg /= len(strikes)
        failures.expect(avg <= case.avg_eps, case, period, "average difference", avg)


def _local_vol_matrix_from_process(
    process: BlackScholesMertonProcess, strikes: Sequence[float], dates: Sequence[Date]
) -> Matrix:
    local_vol = process.local_volatility()
    surface = np.empty((len(strikes), len(dates)), dtype=np.float64)
    for i, strike in enumerate(strikes):
        for j, d in enumerate(dates):
            try:
                surface[i, j] = local_vol.local_vol(d, strike, True)
            except LibraryException:
                surface[i, j] = 0.2
    return surface


_SURFACE_STRIKES = (
    2.222222222, 11.11111111, 44.44444444, 75.55555556, 80.0, 84.44444444, 88.88888889, 93.33333333, 97.77777778, 100.0,
    102.2222222, 106.6666667, 111.1111111, 115.5555556, 120.0, 124.4444444, 166.6666667, 222.2222222, 444.4444444,
    666.6666667,
)  # fmt: skip

_SURFACE_VOLS = (
    1.015873, 1.015873, 0.915873, 0.89729, 0.796493, 0.730914, 0.631335, 0.568895,
    0.851309, 0.821309, 0.781309, 0.641309, 0.635593, 0.583653, 0.508045, 0.463182,
    0.686034, 0.630534, 0.590534, 0.500534, 0.448706, 0.416661, 0.375470, 0.353442,
    0.526034, 0.482263, 0.447713, 0.387703, 0.355064, 0.337438, 0.316966, 0.306859,
    0.497587, 0.464373, 0.430764, 0.374052, 0.344336, 0.328607, 0.310619, 0.301865,
    0.479511, 0.446815, 0.414194, 0.361010, 0.334204, 0.320301, 0.304664, 0.297180,
    0.461866, 0.429645, 0.398092, 0.348638, 0.324680, 0.312512, 0.299082, 0.292785,
    0.444801, 0.413014, 0.382634, 0.337026, 0.315788, 0.305239, 0.293855, 0.288660,
    0.428604, 0.397219, 0.368109, 0.326282, 0.307555, 0.298483, 0.288972, 0.284791,
    0.420971, 0.389782, 0.361317, 0.321274, 0.303697, 0.295302, 0.286655, 0.282948,
    0.413749, 0.382754, 0.354917, 0.316532, 0.300016, 0.292251, 0.284420, 0.281164,
    0.400889, 0.370272, 0.343525, 0.307904, 0.293204, 0.286549, 0.280189, 0.277767,
    0.390685, 0.360399, 0.334344, 0.300507, 0.287149, 0.281380, 0.276271, 0.274588,
    0.383477, 0.353434, 0.327580, 0.294408, 0.281867, 0.276746, 0.272655, 0.271617,
    0.379106, 0.349214, 0.323160, 0.289618, 0.277362, 0.272641, 0.269332, 0.268846,
    0.377073, 0.347258, 0.320776, 0.286077, 0.273617, 0.269057, 0.266293, 0.266265,
    0.399925, 0.369232, 0.338895, 0.289042, 0.265509, 0.255589, 0.249308, 0.249665,
    0.423432, 0.406891, 0.373720, 0.314667, 0.281009, 0.263281, 0.246451, 0.242166,
    0.453704, 0.453704, 0.453704, 0.381255, 0.334578, 0.305527, 0.268909, 0.251367,
    0.517748, 0.517748, 0.517748, 0.416577, 0.364770, 0.331595, 0.287423, 0.264285,
)  # fmt: skip


def _smooth_implied_vol(dc: DayCounter, calendar: Calendar) -> tuple[list[Date], BlackVarianceSurface]:
    """``createSmoothImpliedVol``; the strikes are ``_SURFACE_STRIKES``."""
    todays_date = evaluation_date()
    dates = [todays_date + n for n in (13, 41, 75, 165, 256, 345, 524, 703)]
    vol_ts = BlackVarianceSurface(
        reference_date=todays_date,
        calendar=calendar,
        dates=dates,
        strikes=_SURFACE_STRIKES,
        black_vol_matrix=np.array(_SURFACE_VOLS).reshape(len(_SURFACE_STRIKES), len(dates)),
        day_counter=dc,
        lower_extrapolation=Extrapolation.ConstantExtrapolation,
        upper_extrapolation=Extrapolation.ConstantExtrapolation,
    )
    vol_ts.set_interpolation(Bicubic())
    return dates, vol_ts


def _fixed_local_vol_from_heston(model: HestonModel, time_grid: TimeGrid) -> FixedLocalVolSurface:
    process = model.process()
    implied_vol = HestonBlackVolSurface(model, ComplexLogFormula.AndersenPiterbarg, Integration.gauss_laguerre(32))
    r_ts, q_ts = process.risk_free_rate(), process.dividend_yield()
    local_vol = NoExceptLocalVolSurface(
        black_ts=implied_vol,
        risk_free_ts=r_ts,
        dividend_ts=q_ts,
        underlying=process.s0(),
        illegal_local_vol_overwrite=ieee.sqrt(process.theta),
    )
    local_vol_rnd = LocalVolRNDCalculator(process.s0(), r_ts, q_ts, local_vol, time_grid=time_grid)

    expiries = list(time_grid)[1:]
    strikes = [elementwise.exp(local_vol_rnd.mesher(t).locations()) for t in expiries]
    matrix = np.empty((strikes[0].size, len(expiries)), dtype=np.float64)
    for i, (t, strike_slice) in enumerate(zip(expiries, strikes, strict=True)):
        matrix[:, i] = [local_vol.local_vol_at_time(t, s, True) for s in strike_slice.tolist()]
    return FixedLocalVolSurface(
        reference_date=r_ts.reference_date(),
        times=expiries,
        strikes=[s.tolist() for s in strikes],
        local_vol_matrix=matrix,
        day_counter=r_ts.day_counter(),
    )


def test_black_scholes_fokker_planck_fwd_equation() -> None:
    dc = ActualActual(Convention.ISDA)
    todays_date = date(28, Month.December, 2012)
    set_evaluation_date(todays_date)
    maturity_date = todays_date + years(2)
    maturity = dc.year_fraction(todays_date, maturity_date)
    s0 = 100.0
    x0 = ieee.log(s0)
    x_grid = 2 * 100 + 1
    t_grid = 400

    r_ts = flat_rate(0.035, dc)
    process = bs_process(SimpleQuote(s0), flat_rate(0.01, dc), r_ts, flat_vol(0.35, dc))
    engine = AnalyticEuropeanEngine(process)
    meshers = {
        "uniform": FdmMesherComposite(FdmBlackScholesMesher(x_grid, process, maturity, s0)),
        "concentrated": FdmMesherComposite(
            FdmBlackScholesMesher(x_grid, process, maturity, s0, None, None, 0.0001, 1.5, (s0, 0.1))
        ),
        "shifted": FdmMesherComposite(
            FdmBlackScholesMesher(x_grid, process, maturity, s0, None, None, 0.0001, 1.5, (s0 * 1.1, 0.2))
        ),
    }
    operators = {name: FdmBlackScholesFwdOp(mesher, process, s0, False) for name, mesher in meshers.items()}

    failures = Failures()
    for strike in (50.0, 80.0, 100.0, 130.0, 150.0):
        payoff = PlainVanillaPayoff(OptionType.Call, strike)
        expected = value(VanillaOption(payoff, EuropeanExercise(maturity_date)), engine) / r_ts.discount(maturity_date)
        for name, mesher in meshers.items():
            calculated = _fokker_planck_price_1d(mesher, operators[name], payoff, x0, maturity, t_grid)
            failures.within(calculated, expected, 0.02, name, strike)
    failures.check()


def test_square_root_zero_flow_bc() -> None:
    kappa, theta, sigma = 1.0, 0.4, 0.8
    t = 1.0
    h = 0.0001
    expected = (
        (0.000548, -0.000245, -0.005657, -0.001167, -0.000024),
        (-0.000595, -0.000701, -0.003296, -0.000883, -0.000691),
        (-0.001277, -0.001320, -0.003128, -0.001399, -0.001318),
        (-0.001979, -0.002002, -0.003425, -0.002047, -0.002001),
        (-0.002715, -0.002730, -0.003920, -0.002760, -0.002730),
    )
    rnd = SquareRootProcessRNDCalculator(0.1, kappa, theta, sigma)
    failures = Failures()
    for i in range(5):
        v = 0.0005 + i * 0.001
        pm2, pm1, p0, p1, p2 = (rnd.pdf(x, t) for x in (v - 2 * h, v - h, v, v + h, v + 2 * h))
        rest = (kappa * (v - theta) + sigma * sigma / 2) * p0
        flows = (
            sigma * sigma * v / (4 * h) * (p1 - pm1) + rest,
            sigma * sigma * v / (24 * h) * (-p2 + 8 * p1 - 8 * pm1 + pm2) + rest,
            sigma * sigma * v / (2 * h) * (p1 - p0) + rest,
            sigma * sigma * v / (4 * h) * (4 * p1 - 3 * p0 - p2) + rest,
            sigma * sigma * v / (12 * h) * (-p2 + 6 * p1 - 3 * p0 - 2 * pm1) + rest,
        )
        for j, flow in enumerate(flows):
            failures.within(flow, expected[i][j], 0.000002, "v", v, "formula", j)
    failures.check()


def test_transformed_zero_flow_bc() -> None:
    kappa, theta, sigma = 1.0, 0.4, 2.0
    v_grid = 100
    v = _stationary_distribution_mesher(kappa, theta, sigma, v_grid).locations(0)
    rnd = SquareRootProcessRNDCalculator(theta, kappa, theta, sigma)
    p = np.array([rnd.stationary_pdf(x) for x in v.tolist()])
    alpha = 1.0 - 2 * kappa * theta / (sigma * sigma)
    q = elementwise.power(v, alpha) * p

    failures = Failures()
    for i in range(v_grid // 2):
        hm = float(v[i + 1] - v[i])
        hp = float(v[i + 2] - v[i + 1])
        eta = 1.0 / (hm * (hm + hp) * hp)
        a = -eta * ((hm + hp) * (hm + hp) - hm * hm)
        b = eta * ((hm + hp) * (hm + hp))
        c = -eta * hm * hm
        df = a * float(q[i]) + b * float(q[i + 1]) + c * float(q[i + 2])
        flow = 0.5 * sigma * sigma * float(v[i]) * df + kappa * float(v[i]) * float(q[i])
        failures.within(flow, 0.0, 1e-6, "v", float(v[i]))
    failures.check()


def _sigmas() -> list[float]:
    """``for (Real sigma = 0.2; sigma < 2.01; sigma += 0.1)``."""
    result: list[float] = []
    sigma = 0.2
    while sigma < 2.01:
        result.append(sigma)
        sigma += 0.1
    return result


def test_square_root_evolve_with_stationary_density() -> None:
    """See http://www.spanderen.de/2013/05/04/fokker-planck-equation-feller-constraint-and-boundary-conditions/."""
    kappa, theta = 2.5, 0.2
    eps = 1e-2
    failures = Failures()
    for sigma in _sigmas():
        alpha = 1.0 - 2 * kappa * theta / (sigma * sigma)
        rnd = SquareRootProcessRNDCalculator(theta, kappa, theta, sigma)
        mesher = FdmMesherComposite(Uniform1dMesher(rnd.stationary_invcdf(eps), rnd.stationary_invcdf(1 - eps), 100))
        v = mesher.locations(0)
        transform = TransformationType.Plain if sigma < 0.75 else TransformationType.Power
        vq = elementwise.power(v, alpha)
        vmq = 1.0 / vq
        p = np.array([rnd.stationary_pdf(x) for x in v.tolist()])
        if transform == TransformationType.Power:
            p *= vq

        dt = 0.01
        evolver = DouglasScheme(0.5, FdmSquareRootFwdOp(mesher, kappa, theta, sigma, 0, transform))
        evolver.set_step(dt)
        for i in range(1, 101):
            p = evolver.step(p, i * dt)
        if transform == TransformationType.Power:
            p = p * vmq

        # ``q_fct``
        spline = CubicNaturalSpline(v, elementwise.power(v, alpha) * p)

        def q_fct(x: float, spline: CubicNaturalSpline = spline, alpha: float = alpha) -> float:
            return spline(x, allow_extrapolation=True) * ieee.power(x, -alpha)

        calculated = GaussLobattoIntegral(1000000, 1e-6)(q_fct, float(v[0]), float(v[-1]))
        failures.within(calculated, 1 - 2 * eps, 0.005, "sigma", sigma)
    failures.check()


def test_square_root_log_evolve_with_stationary_density() -> None:
    kappa, theta = 2.5, 0.2
    eps = 1e-2
    # very large negative values make log and exp unstable, because the distribution gets flat with sigma
    lower_limit = 0.001
    failures = Failures()
    for sigma in _sigmas():
        rnd = SquareRootProcessRNDCalculator(theta, kappa, theta, sigma)
        v_min = max(lower_limit, rnd.stationary_invcdf(eps))
        low_eps = max(eps, rnd.stationary_cdf(lower_limit))
        v_max = rnd.stationary_invcdf(1 - eps)
        mesher = FdmMesherComposite(Uniform1dMesher(ieee.log(v_min), ieee.log(v_max), 1000))
        p = np.array([_stationary_log_probability(kappa, theta, sigma, z) for z in mesher.locations(0).tolist()])

        dt = 0.01
        evolver = DouglasScheme(0.5, FdmSquareRootFwdOp(mesher, kappa, theta, sigma, 0, TransformationType.Log))
        evolver.set_step(dt)
        for i in range(1, 101):
            p = evolver.step(p, i * dt)

        calculated = FdmMesherIntegral(mesher, DiscreteSimpsonIntegral()).integrate(p)
        failures.within(calculated, 1 - eps - low_eps, 0.005, "sigma", sigma)
    failures.check()


def test_square_root_fokker_planck_fwd_equation() -> None:
    kappa, theta, sigma = 1.2, 0.4, 0.7
    v0 = theta
    alpha = 1.0 - 2 * kappa * theta / (sigma * sigma)
    maturity = 1.0
    x_grid = 1001
    t_grid = 500

    vol = sigma * ieee.sqrt(theta / (2 * kappa))
    mesher = FdmMesherComposite(Uniform1dMesher(max(0.0002, theta - 6 * vol), theta + 6 * vol, x_grid))
    x = mesher.locations(0)
    dt = maturity / t_grid
    n = 5
    rnd = SquareRootProcessRNDCalculator(v0, kappa, theta, sigma)
    p = np.array([rnd.pdf(x_i, n * dt) for x_i in x.tolist()])
    q = elementwise.power(x, alpha) * p

    evolver = DouglasScheme(0.5, FdmSquareRootFwdOp(mesher, kappa, theta, sigma, 0))
    evolver.set_step(dt)
    t = (n + 1) * dt
    while t <= maturity + 20 * QL_EPSILON:
        p = evolver.step(p, t)
        q = evolver.step(q, t)
        t += dt

    failures = Failures()
    for x_i, calculated in zip(x.tolist(), p.tolist(), strict=True):
        failures.within(calculated, rnd.pdf(x_i, maturity), 0.002, "x", x_i)
    failures.check()


def test_heston_fokker_planck_fwd_equation() -> None:
    # 2 kappa theta / sigma^2 is 0.5 in the first three cases, which violates the Feller constraint, and 2 in the last
    high_vol_of_vol, low_vol_of_vol = ieee.sqrt(0.2), ieee.sqrt(0.05)
    gaussian, zero_correlation = FdmHestonGreensFctAlgorithm.Gaussian, FdmHestonGreensFctAlgorithm.ZeroCorrelation
    log, plain, power = TransformationType.Log, TransformationType.Plain, TransformationType.Power
    failures = Failures()
    for case in (
        _FokkerPlanckFwdTestCase(high_vol_of_vol, 101, 401, 25, 0.02, 0.05, power, gaussian),
        _FokkerPlanckFwdTestCase(high_vol_of_vol, 201, 501, 10, 0.005, 0.02, log, gaussian),
        _FokkerPlanckFwdTestCase(high_vol_of_vol, 201, 501, 25, 0.01, 0.03, log, zero_correlation),
        _FokkerPlanckFwdTestCase(low_vol_of_vol, 201, 401, 5, 0.01, 0.02, plain, gaussian),
    ):
        _heston_fokker_planck_fwd_equation(case, failures)
    failures.check()


def test_heston_fokker_planck_fwd_equation_log_lv_leverage() -> None:
    dc = ActualActual(Convention.ISDA)
    todays_date = date(28, Month.December, 2012)
    set_evaluation_date(todays_date)
    maturity_date = todays_date + years(1)
    maturity = dc.year_fraction(todays_date, maturity_date)

    s0 = 100.0
    x0 = ieee.log(s0)
    kappa, theta, rho, sigma = 1.0, 1.0, -0.75, 0.02
    v0 = theta
    day_counter = Actual365Fixed()
    spot = SimpleQuote(s0)
    r_ts = flat_rate(0.0, day_counter, todays_date)
    q_ts = flat_rate(0.0, day_counter, todays_date)
    process = heston_process(r_ts, q_ts, s0, (v0, kappa, theta, sigma, rho))

    t_grid = 25
    rnd = SquareRootProcessRNDCalculator(v0, kappa, theta, sigma)
    upper_bound = rnd.stationary_invcdf(0.99)
    lower_bound = rnd.stationary_invcdf(0.01)
    beta = 10.0
    variance_mesher = Concentrating1dMesher.from_critical_points(
        lower_bound, upper_bound, 401, [(lower_bound, beta, True), (v0, beta / 100, True), (upper_bound, beta, True)]
    )
    equity_mesher = Concentrating1dMesher(ieee.log(2.0), ieee.log(600.0), 201, (x0 + 0.005, 0.1), True)
    mesher = FdmMesherComposite(equity_mesher, variance_mesher)

    dates, smooth_surface = _smooth_implied_vol(day_counter, TARGET())
    lv_process = BlackScholesMertonProcess(
        x0=spot, dividend_ts=q_ts, risk_free_ts=r_ts, black_vol_ts=smooth_surface
    )

    # step two days with the process without correlation
    e_t = 2.0 / 365
    bs_vol = lv_process.black_volatility().black_vol_at_time(0.0, s0, True)
    bs_v0 = bs_vol * bs_vol
    # the extreme tail probabilities of the non-central chi-square distribution lead to exceptions on some platforms
    p_v = np.array(
        [
            rnd.pdf(v, e_t) if abs(v - v0) < 5 * sigma * ieee.sqrt(v0 * e_t) else 0.0
            for v in variance_mesher.locations().tolist()
        ]
    )
    distance = equity_mesher.locations() - x0
    p_x = 1.0 / ieee.sqrt(M_TWOPI * bs_v0 * e_t) * elementwise.exp(-0.5 * (distance * distance) / (bs_v0 * e_t))
    p: Array = np.outer(p_v, p_x).ravel()
    dt = (maturity - e_t) / t_grid

    dense_strikes = (
        2.222222222, 11.11111111, 20.0, 25.0, 30.0, 35.0, 40.0, 44.44444444, 50.0, 55.0, 60.0, 65.0, 70.0, 75.55555556,
        80.0, 84.44444444, 88.88888889, 93.33333333, 97.77777778, 100.0, 102.2222222, 106.6666667, 111.1111111,
        115.5555556, 120.0, 124.4444444, 166.6666667, 222.2222222, 444.4444444, 666.6666667,
    )  # fmt: skip
    leverage = FixedLocalVolSurface.from_dates(
        reference_date=todays_date,
        dates=dates,
        strikes=dense_strikes,
        local_vol_matrix=_local_vol_matrix_from_process(lv_process, dense_strikes, dates),
        day_counter=dc,
    )
    scheme = FdmSchemeDesc.hundsdorfer()
    evolver = HundsdorferScheme(
        scheme.theta, scheme.mu, FdmHestonFwdOp(mesher, process, TransformationType.Plain, leverage)
    )
    evolver.set_step(dt)
    t = dt
    for _ in range(t_grid):
        p = evolver.step(p, t)
        t += dt

    fdm_engine = FdBlackScholesVanillaEngine(lv_process, 50, 201, 0, FdmSchemeDesc.douglas(), True, 0.2)
    failures = Failures()
    for strike in range(5, 200, 10):
        payoff = CashOrNothingPayoff(OptionType.Put, float(strike), 1.0)
        calculated = _price_2d(payoff, p, mesher) * r_ts.discount(maturity_date)
        expected = value(VanillaOption(payoff, EuropeanExercise(maturity_date)), fdm_engine)
        failures.within(calculated, expected, 0.015, "strike", strike)
    failures.check()


def test_black_scholes_fokker_planck_fwd_equation_local_vol() -> None:
    dc = ActualActual(Convention.ISDA)
    todays_date = date(5, Month.July, 2014)
    set_evaluation_date(todays_date)
    s0 = 100.0
    x0 = ieee.log(s0)
    day_counter = Actual365Fixed()
    r_ts = flat_rate(0.035, day_counter, todays_date)
    q_ts = flat_rate(0.01, day_counter, todays_date)
    dates, vol_ts = _smooth_implied_vol(day_counter, TARGET())
    x_grid = 101
    t_grid = 51

    spot = SimpleQuote(s0)
    process = BlackScholesMertonProcess(x0=spot, dividend_ts=q_ts, risk_free_ts=r_ts, black_vol_ts=vol_ts)
    local_vol = NoExceptLocalVolSurface(
        black_ts=vol_ts, risk_free_ts=r_ts, dividend_ts=q_ts, underlying=spot, illegal_local_vol_overwrite=0.2
    )
    engine = AnalyticEuropeanEngine(process)

    failures = Failures()
    for maturity_date in dates[1::2]:
        maturity = dc.year_fraction(todays_date, maturity_date)
        discount = r_ts.discount(maturity_date)
        for strike in _SURFACE_STRIKES[3:-3:2]:
            payoff = PlainVanillaPayoff(OptionType.Call, strike)
            expected = value(VanillaOption(payoff, EuropeanExercise(maturity_date)), engine)
            for name, c_point in (("uniform", None), ("concentrated", (s0, 0.1)), ("shifted", (s0 * 1.1, 0.2))):
                mesher = FdmMesherComposite(
                    FdmBlackScholesMesher(x_grid, process, maturity, s0, None, None, 0.0001, 1.5, c_point)
                )
                op = FdmLocalVolFwdOp(mesher, spot, r_ts, q_ts, local_vol)
                calculated = _fokker_planck_price_1d(mesher, op, payoff, x0, maturity, t_grid) * discount
                failures.within(calculated, expected, 0.05, name, maturity_date, strike)
    failures.check()


def test_local_volsv_slv_prop_density() -> None:
    todays_date = date(5, Month.October, 2015)
    final_date = todays_date + years(1)
    set_evaluation_date(todays_date)
    s0 = 100.0
    day_counter = Actual365Fixed()
    r_ts = flat_rate(0.01, day_counter, todays_date)
    q_ts = flat_rate(0.02, day_counter, todays_date)
    _, vol_ts = _smooth_implied_vol(day_counter, TARGET())

    v0, kappa, theta, sigma, rho = 0.1974, 2.0, 0.074, 0.8, -0.51
    model = heston_model(r_ts, q_ts, s0, (v0, kappa, theta, sigma, rho))
    local_vol = NoExceptLocalVolSurface(
        black_ts=vol_ts,
        risk_free_ts=r_ts,
        dividend_ts=q_ts,
        underlying=SimpleQuote(s0),
        illegal_local_vol_overwrite=0.3,
    )
    local_vol.enable_extrapolation(True)

    x_grid = 51
    params = HestonSLVFokkerPlanckFdmParams(
        x_grid=x_grid,
        v_grid=151,
        t_max_steps_per_year=500,
        t_min_steps_per_year=50,
        t_step_number_decay=100.0,
        n_rannacher_time_steps=5,
        prediction_correction_steps=2,
        x0_density=0.1,
        local_vol_eps_prob=1e-4,
        max_integration_iterations=10000,
        v_lower_eps=1e-5,
        v_upper_eps=1e-5,
        v_min=0.0000025,
        v0_density=1.0,
        v_lower_bound_density=0.1,
        v_upper_bound_density=0.9,
        leverage_fct_prop_eps=1e-5,
        greens_algorithm=FdmHestonGreensFctAlgorithm.ZeroCorrelation,
        trafo_type=TransformationType.Log,
        scheme_desc=FdmSchemeDesc.modified_craig_sneyd(),
    )
    slv_model = HestonSLVFDMModel(local_vol, model, final_date, params, True)
    rnd = SquareRootProcessRNDCalculator(v0, kappa, theta, sigma)

    failures = Failures()
    entries = [entry for entry in slv_model.log_entries() if entry.t > 0.2]
    failures.expect(len(entries) > 0, "no log entries")
    for entry in entries:
        x, z = (m.locations() for m in entry.mesher.get_fdm_1d_meshers())
        for i, log_v in enumerate(z.tolist()):
            v = ieee.exp(log_v)
            p_calc = DiscreteSimpsonIntegral()(x, entry.prob[i * x_grid : (i + 1) * x_grid])
            expected = rnd.pdf(v, entry.t)
            calculated = p_calc / v
            failures.expect(
                abs(expected - calculated) <= 0.01 or abs((expected - calculated) / expected) <= 0.04,
                "v", v, "t", entry.t, "calculated", calculated, "expected", expected,
            )  # fmt: skip
    failures.check()


def test_barrier_pricing_via_heston_local_vol() -> None:
    dc = ActualActual(Convention.ISDA)
    todays_date = date(5, Month.November, 2015)
    set_evaluation_date(todays_date)
    s0 = 100.0
    spot = SimpleQuote(s0)
    r_ts = flat_rate(0.1, dc)
    q_ts = flat_rate(0.025, dc)
    model = heston_model(r_ts, q_ts, s0, (0.19, 2.0, 0.09, 0.8, -0.75))
    surf = HestonBlackVolSurface(model)
    # C++ makes this surface too and does not use it
    LocalVolSurface(black_ts=surf, risk_free_ts=r_ts, dividend_ts=q_ts, underlying=spot)
    heston_engine = AnalyticHestonEngine(model, 164)

    maturities = [months(n) for n in (1, 2, 3, 4, 5, 6, 9)] + [years(1), months(18), years(2), years(3), years(5)]
    tol = 1e-3
    failures = Failures()
    for strike in (50.0, 75.0, 100.0, 125.0, 150.0, 200.0, 400.0):
        for period in maturities:
            exercise_date = todays_date + period
            t = dc.year_fraction(todays_date, exercise_date)
            implied_vol = surf.black_vol_at_time(t, strike, True)
            process = bs_process(spot, q_ts, r_ts, flat_vol(implied_vol, dc))
            option = european(OptionType.Call if s0 < strike else OptionType.Put, strike, exercise_date)
            analytic_npv = value(option, AnalyticEuropeanEngine(process))
            failures.within(value(option, heston_engine), analytic_npv, tol, "Heston", strike, period)
            local_vol_engine = FdBlackScholesVanillaEngine(process, 201, 801, 0, FdmSchemeDesc.douglas(), True)
            failures.within(value(option, local_vol_engine), analytic_npv, tol, "local volatility", strike, period)
    failures.check()


def test_monte_carlo_vs_fdm_pricing() -> None:
    dc = ActualActual(Convention.ISDA)
    todays_date = date(5, Month.December, 2015)
    exercise_date = todays_date + years(1)
    set_evaluation_date(todays_date)
    s0 = 100.0
    r_ts = flat_rate(0.05, dc)
    q_ts = flat_rate(0.02, dc)
    v0, kappa, theta, sigma, rho = 0.19, 2.0, 0.18, 0.8, -0.75
    process = heston_process(r_ts, q_ts, s0, (v0, kappa, theta, sigma, rho))
    leverage_fct = LocalConstantVol(reference_date=todays_date, volatility=0.25, day_counter=dc)

    mc_engine = (
        MakeMCEuropeanHestonEngine(HestonSLVProcess(process, leverage_fct))
        .with_steps_per_year(100)
        .with_antithetic_variate()
        .with_samples(10000)
        .with_seed(1234)
        .engine()
    )

    def fd_engine(model: HestonModel, mixing_factor: float) -> FdHestonVanillaEngine:
        return FdHestonVanillaEngine(
            model,
            t_grid=51,
            x_grid=401,
            v_grid=101,
            damping_steps=0,
            scheme_desc=FdmSchemeDesc.modified_craig_sneyd(),
            leverage_fct=leverage_fct,
            mixing_factor=mixing_factor,
        )

    fdm_engine = fd_engine(HestonModel(process), 1.0)
    mixing_engine = fd_engine(heston_model(r_ts, q_ts, s0, (v0, kappa, theta, sigma * 10, rho)), 0.1)

    failures = Failures()
    for strike in (s0, 1.1 * s0):
        option = european(OptionType.Call, strike, exercise_date)
        price_fdm = value(option, fdm_engine)
        price_fdm_with_mix = value(option, mixing_engine)
        price_mc = value(option, mc_engine)
        price_error = option.error_estimate()
        failures.expect(price_error <= 0.1, strike, "Monte Carlo error", price_error)
        failures.within(price_mc, price_fdm, 2.3 * price_error, strike, "Monte Carlo")
        failures.expect(price_fdm == price_fdm_with_mix, strike, "mixing", price_fdm_with_mix, "without", price_fdm)
    failures.check()


def _sobol_generator_factory() -> SobolBrownianGeneratorFactory:
    return SobolBrownianGeneratorFactory(SobolBrownianGenerator.Ordering.DIAGONAL, 1234, DirectionIntegers.JoeKuoD7)


def test_monte_carlo_calibration() -> None:
    dc = ActualActual(Convention.ISDA)
    todays_date = date(5, Month.January, 2016)
    maturity_date = todays_date + years(1)
    set_evaluation_date(todays_date)
    s0 = 100.0
    r_ts = flat_rate(0.05, dc)
    q_ts = flat_rate(0.02, dc)
    local_vol = LocalConstantVol(reference_date=todays_date, volatility=0.3, day_counter=dc)
    model = heston_model(r_ts, q_ts, s0, (0.09, 1.0, 0.06, 0.4, -0.75))

    leverage_fct = HestonSLVMCModel(
        local_vol, model, _sobol_generator_factory(), maturity_date, 91, 400, 40000
    ).leverage_function()
    bs_engine = AnalyticEuropeanEngine(bs_process(SimpleQuote(s0), q_ts, r_ts, flat_vol(0.3, dc)))

    quality_factor = 0.0
    n_values = 0
    for period in (months(3), months(6), months(12)):
        maturity = todays_date + period
        maturity_time = dc.year_fraction(todays_date, maturity)
        fd_engine = FdHestonVanillaEngine(
            model,
            t_grid=max(26, int(maturity_time * 51)),
            x_grid=201,
            v_grid=51,
            damping_steps=0,
            scheme_desc=FdmSchemeDesc.modified_craig_sneyd(),
            leverage_fct=leverage_fct,
        )
        for strike in (50.0, 80.0, 100.0, 120.0, 150.0, 200.0):
            option = european(OptionType.Put if strike < s0 else OptionType.Call, strike, maturity)
            bs_npv = value(option, bs_engine)
            bs_vega = option.vega()
            if bs_npv > 0.02:
                quality_factor += abs(value(option, fd_engine) - bs_npv) / bs_vega * 1e4
                n_values += 1

    # C++ checks the average against the limit of the maximum too, 15 bp, which this includes
    average = quality_factor / n_values
    assert average <= 7.5, f"average calibration quality {average} bp"


def test_moustache_graph() -> None:
    """Double no-touch prices of Black-Scholes and of the Heston SLV model with a mixing factor.

    The comparison is derived from figure 8.8 in Iain J. Clark, Foreign Exchange Option Pricing: A Practitioner's Guide.
    See https://hpcquantlib.wordpress.com/2016/01/10/.
    """
    dc = ActualActual(Convention.ISDA)
    todays_date = date(5, Month.January, 2016)
    maturity_date = todays_date + years(1)
    set_evaluation_date(todays_date)
    s0 = 100.0
    spot = SimpleQuote(s0)
    r_ts = flat_rate(0.02, dc)
    q_ts = flat_rate(0.01, dc)
    v0, kappa, theta, sigma, rho = 0.09, 1.0, 0.06, 0.8, -0.8
    model = heston_model(r_ts, q_ts, s0, (v0, kappa, theta, sigma, rho))

    vanilla_option = european(OptionType.Call, s0, maturity_date)
    impl_vol = vanilla_option.implied_volatility(
        value(vanilla_option, AnalyticHestonEngine(model)),
        bs_process(spot, q_ts, r_ts, flat_vol(ieee.sqrt(theta), dc)),
    )
    analytic_engine = AnalyticDoubleBarrierBinaryEngine(bs_process(spot, q_ts, r_ts, flat_vol(impl_vol, dc)))

    expiries: list[float] = []
    expiry = todays_date + weeks(1)
    while expiry <= maturity_date:
        expiries.append(dc.year_fraction(todays_date, expiry))
        expiry = expiry + weeks(1)
    local_vol = _fixed_local_vol_from_heston(model, TimeGrid.with_mandatory(expiries))

    eta = 0.90
    mod_model = heston_model(r_ts, q_ts, s0, (v0, kappa, theta, eta * sigma, rho))
    leverage_fct: LocalVolTermStructure = HestonSLVMCModel(
        local_vol, mod_model, _sobol_generator_factory(), maturity_date, 182, 100, 20000
    ).leverage_function()
    fd_engine = FdHestonDoubleBarrierEngine(mod_model, 51, 101, 31, 0, FdmSchemeDesc.hundsdorfer(), leverage_fct)

    expected = (
        0.0334, 0.1141, 0.1319, 0.0957, 0.0464, 0.0058, -0.0192, -0.0293, -0.0297, -0.0251, -0.0192, -0.0134, -0.0084,
        -0.0045, -0.0015, 0.0005, 0.0017, 0.0020,
    )  # fmt: skip
    failures = Failures()
    for i, difference in enumerate(expected):
        dist = 10.0 + 5.0 * i
        option = DoubleBarrierOption(
            DoubleBarrierType.KnockOut,
            max(s0 - dist, 1e-2),
            s0 + dist,
            0.0,
            CashOrNothingPayoff(OptionType.Call, 0.0, 1.0),
            EuropeanExercise(maturity_date),
        )
        option.set_pricing_engine(analytic_engine)
        bs_npv = option.npv()
        option.set_pricing_engine(fd_engine)
        failures.within(option.npv() - bs_npv, difference, 1e-2, "distance", dist)
    failures.check()


def test_diffusion_and_drift_slv_process() -> None:
    todays_date = date(6, Month.June, 2020)
    set_evaluation_date(todays_date)
    dc = Actual365Fixed()
    maturity_date = todays_date + months(6)
    maturity = dc.year_fraction(todays_date, maturity_date)
    s0 = 100.0
    r_ts = flat_rate(-0.005, dc, todays_date)
    q_ts = flat_rate(0.04, dc, todays_date)
    local_vol = _fixed_local_vol_from_heston(
        heston_model(r_ts, q_ts, s0, (0.1, 1.0, 0.13, 0.8, 0.4)), TimeGrid.regular(maturity, 20)
    )

    v0 = 1.0
    process = heston_process(r_ts, q_ts, s0, (v0, 2.5, 1.0, 2.4, -0.75))
    slv_process = HestonSLVProcess(process, local_vol)
    payoff = PlainVanillaPayoff(OptionType.Call, s0)
    fd_engine = FdHestonVanillaEngine(
        HestonModel(process),
        t_grid=26,
        x_grid=201,
        v_grid=101,
        damping_steps=0,
        scheme_desc=FdmSchemeDesc.modified_craig_sneyd(),
        leverage_fct=local_vol,
    )
    expected = value(VanillaOption(payoff, EuropeanExercise(maturity_date)), fd_engine)

    n_time_steps = 40
    df = r_ts.discount(maturity)
    rsg = SobolBrownianBridgeRsg(
        2, n_time_steps, SobolBrownianGenerator.Ordering.DIAGONAL, 12345, DirectionIntegers.JoeKuoD7
    )
    stats = GeneralStatistics()
    dt = maturity / n_time_steps
    sqrt_dt = ieee.sqrt(dt)
    for _ in range(16733):
        t = 0.0
        x: Array = np.array([s0, v0])
        n = rsg.next_sequence()
        for j in range(n_time_steps):
            dw = np.array([n[j], n[j + n_time_steps]])
            xt = np.array([x[0], x[1] if x[1] > 0 else 0.0])
            x = slv_process.apply(
                x, matrix_product(slv_process.diffusion(t, xt) * sqrt_dt, dw) + slv_process.drift(t, xt) * dt
            )
            t += dt
        stats.add(df * payoff(float(x[0])))

    calculated = stats.mean()
    error_estimate = stats.error_estimate()
    assert abs(expected - calculated) <= 2.35 * error_estimate, (calculated, expected, error_estimate)
