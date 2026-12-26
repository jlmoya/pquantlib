"""The Libor forward model: its covariances, caplets, calibration and swaptions.

# C++ parity: test-suite/libormarketmodel.cpp (v1.44.1).
"""

from __future__ import annotations

import numpy as np
import pytest

from pquantlib.cashflows.ibor_coupon import IborCoupon
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.exercise import EuropeanExercise
from pquantlib.indexes.ibor.euribor import Euribor6M
from pquantlib.instruments.cap_floor import Cap
from pquantlib.instruments.swap import SwapType
from pquantlib.instruments.swaption import Swaption
from pquantlib.instruments.vanilla_swap import VanillaSwap
from pquantlib.legacy.libormarketmodels.lfm_covar_proxy import LfmCovarianceProxy
from pquantlib.legacy.libormarketmodels.lfm_hull_white_param import LfmHullWhiteParameterization
from pquantlib.legacy.libormarketmodels.lfm_process import LiborForwardModelProcess
from pquantlib.legacy.libormarketmodels.lfm_swaption_engine import LfmSwaptionEngine
from pquantlib.legacy.libormarketmodels.libor_forward_model import LiborForwardModel
from pquantlib.legacy.libormarketmodels.lm_exp_corr_model import LmExponentialCorrelationModel
from pquantlib.legacy.libormarketmodels.lm_ext_lin_exp_vol_model import LmExtLinearExponentialVolModel
from pquantlib.legacy.libormarketmodels.lm_fixed_vol_model import LmFixedVolatilityModel
from pquantlib.legacy.libormarketmodels.lm_lin_exp_corr_model import LmLinearExponentialCorrelationModel
from pquantlib.legacy.libormarketmodels.lm_lin_exp_vol_model import LmLinearExponentialVolatilityModel
from pquantlib.math import ieee
from pquantlib.math.matrix import Matrix, matrix_product
from pquantlib.math.optimization.end_criteria import EndCriteria
from pquantlib.math.optimization.levenberg_marquardt import LevenbergMarquardt
from pquantlib.math.randomnumbers.rng_traits import PseudoRandom
from pquantlib.math.statistics.general_statistics import GeneralStatistics
from pquantlib.methods.montecarlo.multi_path_generator import MultiPathGenerator
from pquantlib.models.calibration_helper import BlackCalibrationHelper, CalibrationErrorType
from pquantlib.models.cap_helper import CapHelper
from pquantlib.models.swaption_helper import SwaptionHelper
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.capfloor.analytic_capfloor_engine import AnalyticCapFloorEngine
from pquantlib.pricingengines.swap.discounting_swap_engine import DiscountingSwapEngine
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.optionlet.caplet_variance_curve import CapletVarianceCurve
from pquantlib.termstructures.yield_.interpolated_zero_curve import InterpolatedZeroCurve
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_grid import TimeGrid
from pquantlib.time.time_unit import TimeUnit

_both_coupon_settings = pytest.mark.parametrize("at_par", [True, False], ids=["at par", "indexed"])


def _use(at_par: bool) -> None:
    """C++ chooses this when it is built, and its limits depend on it."""
    if at_par:
        IborCoupon.Settings().create_at_par_coupons()
    else:
        IborCoupon.Settings().create_indexed_coupons()


def _make_index(last_year: int = 2018, rates: tuple[float, float] = (0.039, 0.041)) -> tuple[Euribor6M, InterpolatedZeroCurve]:
    """The index and its curve, which starts at the settlement date of the evaluation date set here."""
    index = Euribor6M()
    calendar = index.fixing_calendar()
    today = calendar.adjust(Date.from_ymd(4, Month.September, 2005))
    ObservableSettings().evaluation_date = today
    settlement = calendar.advance(today, index.fixing_days(), TimeUnit.Days)
    dates = [settlement, Date.from_ymd(4, Month.September, last_year)]
    curve = InterpolatedZeroCurve(dates, rates, Actual360())
    return Euribor6M(curve), curve


def _make_cap_vol_curve() -> CapletVarianceCurve:
    vols = [14.40, 17.15, 16.81, 16.64, 16.17, 15.78, 15.40, 15.21, 14.86]
    process = LiborForwardModelProcess(10, _make_index()[0])
    return CapletVarianceCurve(
        reference_date=TARGET().adjust(Date.from_ymd(4, Month.September, 2005)),
        dates=process.fixing_dates()[1:],
        caplet_vol_curve=[v / 100 for v in vols],
        day_counter=Actual360(),
    )


def _largest_error(matrix: Matrix, root: Matrix) -> float:
    return float(abs(matrix - matrix_product(root, root.T)).max())


def test_simple_covariance_models() -> None:
    size = 10
    tolerance = 1e-14
    correlation = LmExponentialCorrelationModel(size, 0.1)
    assert _largest_error(correlation.correlation(0.0), correlation.pseudo_sqrt(0.0)) <= tolerance

    fixing_times = [0.5 * i for i in range(size)]
    a, b, c, d = 0.2, 0.1, 2.1, 0.3
    volatility_model = LmLinearExponentialVolatilityModel(fixing_times, a, b, c, d)
    proxy = LfmCovarianceProxy(volatility_model, correlation)
    process = LiborForwardModelProcess(size, _make_index()[0])
    # C++ only makes it.
    LiborForwardModel(process, volatility_model, correlation)

    wrong: list[str] = []
    t = 0.0
    while t < 4.6:
        error = _largest_error(proxy.covariance(t), proxy.diffusion(t))
        if not error <= tolerance:
            wrong.append(f"time {t}: the covariance differs by {error} from the product of the diffusion")
        for k, volatility in enumerate(volatility_model.volatility(t).tolist()):
            tau = fixing_times[k] - t
            expected = (a * tau + d) * ieee.exp(-b * tau) + c if k > 2 * t else 0.0
            if not abs(expected - volatility) <= tolerance:
                wrong.append(f"time {t}, rate {k}: volatility {volatility} instead of {expected}")
        t += 0.31
    assert not wrong, "\n".join(wrong)


@_both_coupon_settings
def test_caplet_pricing(at_par: bool) -> None:
    _use(at_par)
    size = 10
    index, curve = _make_index()
    process = LiborForwardModelProcess(size, index)
    parameterization = LfmHullWhiteParameterization(process, _make_cap_vol_curve())
    variances = parameterization.covariance(0.0).diagonal()
    model = LiborForwardModel(
        process,
        LmFixedVolatilityModel(np.sqrt(variances), process.fixing_times()),
        LmExponentialCorrelationModel(size, 0.3),
    )
    cap = Cap(process.cash_flows(), [0.04] * size)
    cap.set_pricing_engine(AnalyticCapFloorEngine(model, curve))
    assert abs(cap.npv() - 0.015853935178) <= (1e-12 if at_par else 1e-5)


@pytest.mark.slow
def test_calibration() -> None:
    size = 14
    cap_vols = [
        0.145708, 0.158465, 0.166248, 0.168672, 0.169007, 0.167956, 0.166261, 0.164239, 0.162082, 0.159923,
        0.157781, 0.155745, 0.153776, 0.151950, 0.150189, 0.148582, 0.147034, 0.145598, 0.144248,
    ]  # fmt: skip
    swaption_vols = [
        0.170595, 0.166844, 0.158306, 0.147444, 0.136930, 0.126833, 0.118135,
        0.175963, 0.166359, 0.155203, 0.143712, 0.132769, 0.122947, 0.114310,
        0.174455, 0.162265, 0.150539, 0.138734, 0.128215, 0.118470, 0.110540,
        0.169780, 0.156860, 0.144821, 0.133537, 0.123167, 0.114363, 0.106500,
        0.164521, 0.151223, 0.139670, 0.128632, 0.119123, 0.110330, 0.103114,
        0.158956, 0.146036, 0.134555, 0.124393, 0.115038, 0.106996, 0.100064,
    ]  # fmt: skip
    index, curve = _make_index()
    process = LiborForwardModelProcess(size, index)
    model = LiborForwardModel(
        process,
        LmExtLinearExponentialVolModel(process.fixing_times(), 0.5, 0.6, 0.1, 0.1),
        LmLinearExponentialCorrelationModel(size, 0.5, 0.8),
    )

    helpers: list[BlackCalibrationHelper] = []
    next_swaption_vol = iter(swaption_vols)
    for i in range(2, size):
        maturity = i * index.tenor()
        cap_helper = CapHelper(
            maturity,
            SimpleQuote(cap_vols[i - 2]),
            index,
            Frequency.Annual,
            index.day_counter(),
            True,
            curve,
            CalibrationErrorType.ImpliedVolError,
        )
        cap_helper.set_pricing_engine(AnalyticCapFloorEngine(model, curve))
        helpers.append(cap_helper)
        if i <= size // 2:
            # add a few swaptions to test swaption calibration as well
            for j in range(1, size // 2 + 1):
                swaption_helper = SwaptionHelper(
                    maturity,
                    j * index.tenor(),
                    SimpleQuote(next(next_swaption_vol)),
                    index,
                    index.tenor(),
                    curve.day_counter(),
                    index.day_counter(),
                    curve,
                    CalibrationErrorType.ImpliedVolError,
                )
                swaption_helper.set_pricing_engine(LfmSwaptionEngine(model, curve))
                helpers.append(swaption_helper)

    model.calibrate(helpers, LevenbergMarquardt(1e-6, 1e-6, 1e-6), EndCriteria(2000, 100, 1e-6, 1e-6, 1e-6))

    squares = 0.0
    for helper in helpers:
        error = helper.calibration_error()
        squares += error * error
    assert ieee.sqrt(squares) <= 8e-3


@_both_coupon_settings
def test_swaption_pricing(at_par: bool) -> None:
    _use(at_par)
    size = 10
    index, curve = _make_index(2011, (0.04, 0.08))
    process = LiborForwardModelProcess(size, index)
    correlation = LmExponentialCorrelationModel(size, 0.5)
    volatility = LmLinearExponentialVolatilityModel(process.fixing_times(), 0.291, 1.483, 0.116, 0.00001)
    process.set_covar_param(LfmCovarianceProxy(volatility, correlation))

    # set-up a small Monte-Carlo simulation to price swations
    fixing_times = process.fixing_times()
    grid = TimeGrid.with_mandatory_and_steps(fixing_times, 8 * size)
    location = [grid.times.index(t) for t in fixing_times]
    trails = 5000
    generator = MultiPathGenerator(
        process, grid, PseudoRandom.make_sequence_generator(process.factors() * (len(grid) - 1), 42), False
    )
    accruals = [
        end - start for start, end in zip(process.accrual_start_times(), process.accrual_end_times(), strict=True)
    ]

    model = LiborForwardModel(process, volatility, correlation)
    convention = index.business_day_convention()
    settlement = curve.reference_date()

    def forward_swap(i: int, j: int, rate: float) -> VanillaSwap:
        start = settlement + Period(6 * i, TimeUnit.Months)
        maturity = start + Period(6 * j, TimeUnit.Months)
        schedule = Schedule.from_rule(
            start,
            maturity,
            index.tenor(),
            index.fixing_calendar(),
            convention,
            convention,
            DateGeneration.Forward,
            False,
        )
        swap = VanillaSwap(
            SwapType.Receiver, 1.0, schedule, rate, curve.day_counter(), schedule, index, 0.0, index.day_counter()
        )
        swap.set_pricing_engine(DiscountingSwapEngine(curve))
        return swap

    wrong: list[str] = []
    for i in range(1, size):
        for j in range(1, size - i + 1):
            # check forward pricing first
            swap_rate = forward_swap(i, j, 0.0404).fair_rate()
            calculated = model.s_0(i - 1, i + j - 1)
            if not abs(swap_rate - calculated) <= (1e-12 if at_par else 1e-6):
                wrong.append(f"swap from {i} for {j}: rate {calculated} instead of {swap_rate}")

            if i == j and i <= size // 2:
                swaption = Swaption(forward_swap(i, j, swap_rate), EuropeanExercise(process.fixing_dates()[i]))
                swaption.set_pricing_engine(LfmSwaptionEngine(model, curve))
                stats = GeneralStatistics()
                for n in range(trails):
                    path = (generator.antithetic() if n % 2 != 0 else generator.next()).value
                    rates = [float(path[k].values[location[i]]) for k in range(size)]
                    discounts = process.discount_bond(rates)
                    npv = 0.0
                    for m in range(i, i + j):
                        npv += (swap_rate - rates[m]) * accruals[m] * discounts[m]
                    stats.add(max(npv, 0.0))
                if not abs(swaption.npv() - stats.mean()) <= stats.error_estimate() * 2.35:
                    wrong.append(
                        f"swaption {i}: {stats.mean()} +- {stats.error_estimate()} instead of {swaption.npv()}"
                    )
    assert not wrong, "\n".join(wrong)
