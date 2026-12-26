"""What each option engine says to payoffs, exercises and other terms that it does not price, and the prices of the rest.

Where C++ uses the null pointer of a cast that failed or a number that nobody has set, the port only has to refuse the
option.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Final

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.exercise import AmericanExercise, BermudanExercise, EuropeanExercise, Exercise
from pquantlib.experimental.barrieroption.binomial_double_barrier_engine import BinomialDoubleBarrierEngine
from pquantlib.experimental.barrieroption.mc_double_barrier_engine import MCDoubleBarrierEngine
from pquantlib.experimental.barrieroption.partial_time_barrier_option import (
    PartialBarrierRange,
    PartialTimeBarrierOption,
)
from pquantlib.experimental.barrieroption.perturbative_barrier_option_engine import (
    PerturbativeBarrierOptionEngine,
)
from pquantlib.experimental.barrieroption.soft_barrier_option import SoftBarrierOption
from pquantlib.experimental.barrieroption.suo_wang_double_barrier_engine import SuoWangDoubleBarrierEngine
from pquantlib.experimental.finitedifferences.swing_exercise import SwingExercise
from pquantlib.experimental.finitedifferences.vanilla_swing_option import VanillaSwingOption
from pquantlib.experimental.variancegamma.variance_gamma_process import VarianceGammaProcess
from pquantlib.indexes.ibor.euribor import Euribor6M
from pquantlib.instruments.asian_option import ContinuousAveragingAsianOption, DiscreteAveragingAsianOption
from pquantlib.instruments.average_type import AverageType
from pquantlib.instruments.barrier_option import BarrierOption, BarrierType
from pquantlib.instruments.basket_option import (
    AverageBasketPayoff,
    BasketOption,
    BasketPayoff,
    MaxBasketPayoff,
    MinBasketPayoff,
    SpreadBasketPayoff,
)
from pquantlib.instruments.bonds.zero_coupon_bond import ZeroCouponBond
from pquantlib.instruments.cap_floor import CapFloorType
from pquantlib.instruments.cliquet_option import CliquetOption, CliquetOptionArguments
from pquantlib.instruments.compound_option import CompoundOption
from pquantlib.instruments.double_barrier_option import DoubleBarrierOption, DoubleBarrierType
from pquantlib.instruments.forward_vanilla_option import ForwardVanillaOption
from pquantlib.instruments.holder_extensible_option import HolderExtensibleOption
from pquantlib.instruments.instrument import Instrument
from pquantlib.instruments.lookback_option import (
    ContinuousFixedLookbackOption,
    ContinuousFloatingLookbackOption,
    ContinuousPartialFixedLookbackOption,
    ContinuousPartialFloatingLookbackOption,
)
from pquantlib.instruments.make_cap_floor import MakeCapFloor
from pquantlib.instruments.make_vanilla_swap import MakeVanillaSwap
from pquantlib.instruments.margrabe_option import MargrabeOption
from pquantlib.instruments.quanto_vanilla_option import QuantoVanillaOption
from pquantlib.instruments.swaption import Swaption
from pquantlib.instruments.two_asset_barrier_option import TwoAssetBarrierOption
from pquantlib.instruments.two_asset_correlation_option import TwoAssetCorrelationOption
from pquantlib.instruments.vanilla_option import VanillaOption
from pquantlib.instruments.variance_swap import VarianceSwap
from pquantlib.instruments.writer_extensible_option import WriterExtensibleOption
from pquantlib.math.optimization.constraint import BoundaryConstraint, PositiveConstraint
from pquantlib.methods.lattices.binomial_tree import CoxRossRubinstein
from pquantlib.models.equity.bates_model import BatesModel
from pquantlib.models.equity.gjr_garch_model import GJRGARCHModel
from pquantlib.models.equity.heston_model import HestonModel
from pquantlib.models.equity.piecewise_time_dependent_heston_model import PiecewiseTimeDependentHestonModel
from pquantlib.models.parameter import ConstantParameter
from pquantlib.models.shortrate.onefactor.hull_white import HullWhite
from pquantlib.models.shortrate.onefactor.vasicek import Vasicek
from pquantlib.option import OptionArguments
from pquantlib.payoffs import (
    AssetOrNothingPayoff,
    CashOrNothingPayoff,
    FloatingTypePayoff,
    OptionType,
    PercentageStrikePayoff,
    PlainVanillaPayoff,
    StrikedTypePayoff,
)
from pquantlib.position import PositionType
from pquantlib.pricingengines.asian.analytic_cont_geom_av_price_heston_engine import (
    AnalyticContinuousGeometricAveragePriceAsianHestonEngine,
)
from pquantlib.pricingengines.asian.analytic_continuous_geometric_average_price_engine import (
    AnalyticContinuousGeometricAveragePriceAsianEngine,
)
from pquantlib.pricingengines.asian.analytic_discr_geom_av_price_heston_engine import (
    AnalyticDiscreteGeometricAveragePriceAsianHestonEngine,
)
from pquantlib.pricingengines.asian.analytic_discrete_geometric_average_price_engine import (
    AnalyticDiscreteGeometricAveragePriceAsianEngine,
)
from pquantlib.pricingengines.asian.analytic_discrete_geometric_average_strike_engine import (
    AnalyticDiscreteGeometricAverageStrikeAsianEngine,
)
from pquantlib.pricingengines.asian.choi_asian_engine import ChoiAsianEngine
from pquantlib.pricingengines.asian.continuous_arithmetic_asian_levy_engine import (
    ContinuousArithmeticAsianLevyEngine,
)
from pquantlib.pricingengines.asian.continuous_arithmetic_asian_vecer_engine import (
    ContinuousArithmeticAsianVecerEngine,
)
from pquantlib.pricingengines.asian.fd_black_scholes_asian_engine import FdBlackScholesAsianEngine
from pquantlib.pricingengines.asian.mc_discr_arith_av_price import MCDiscreteArithmeticAPEngine
from pquantlib.pricingengines.asian.mc_discr_arith_av_price_heston import MCDiscreteArithmeticAPHestonEngine
from pquantlib.pricingengines.asian.mc_discr_arith_av_strike import MCDiscreteArithmeticASEngine
from pquantlib.pricingengines.asian.mc_discr_geom_av_price import MCDiscreteGeometricAPEngine
from pquantlib.pricingengines.asian.mc_discr_geom_av_price_heston import MCDiscreteGeometricAPHestonEngine
from pquantlib.pricingengines.asian.turnbull_wakeman_asian_engine import TurnbullWakemanAsianEngine
from pquantlib.pricingengines.barrier.analytic_barrier_engine import AnalyticBarrierEngine
from pquantlib.pricingengines.barrier.analytic_binary_barrier_engine import AnalyticBinaryBarrierEngine
from pquantlib.pricingengines.barrier.analytic_double_barrier_binary_engine import (
    AnalyticDoubleBarrierBinaryEngine,
)
from pquantlib.pricingengines.barrier.analytic_double_barrier_engine import AnalyticDoubleBarrierEngine
from pquantlib.pricingengines.barrier.analytic_partial_time_barrier_option_engine import (
    AnalyticPartialTimeBarrierOptionEngine,
)
from pquantlib.pricingengines.barrier.analytic_soft_barrier_engine import AnalyticSoftBarrierEngine
from pquantlib.pricingengines.barrier.binomial_barrier_engine import BinomialBarrierEngine
from pquantlib.pricingengines.barrier.discretized_barrier_option import DiscretizedBarrierOption
from pquantlib.pricingengines.barrier.fd_black_scholes_barrier_engine import FdBlackScholesBarrierEngine
from pquantlib.pricingengines.barrier.fd_black_scholes_rebate_engine import FdBlackScholesRebateEngine
from pquantlib.pricingengines.barrier.fd_heston_barrier_engine import FdHestonBarrierEngine
from pquantlib.pricingengines.barrier.fd_heston_double_barrier_engine import FdHestonDoubleBarrierEngine
from pquantlib.pricingengines.barrier.fd_heston_rebate_engine import FdHestonRebateEngine
from pquantlib.pricingengines.barrier.mc_barrier_engine import MCBarrierEngine
from pquantlib.pricingengines.barrier.vanna_volga_barrier_engine import VannaVolgaBarrierEngine
from pquantlib.pricingengines.barrier.vanna_volga_double_barrier_engine import VannaVolgaDoubleBarrierEngine
from pquantlib.pricingengines.basket.bjerksund_stensland_spread_engine import BjerksundStenslandSpreadEngine
from pquantlib.pricingengines.basket.choi_basket_engine import ChoiBasketEngine
from pquantlib.pricingengines.basket.deng_li_zhou_basket_engine import DengLiZhouBasketEngine
from pquantlib.pricingengines.basket.fd_2d_black_scholes_vanilla_engine import Fd2dBlackScholesVanillaEngine
from pquantlib.pricingengines.basket.fd_ndim_black_scholes_vanilla_engine import (
    FdndimBlackScholesVanillaEngine,
)
from pquantlib.pricingengines.basket.gaussian_copula_spread_engine import GaussianCopulaSpreadEngine
from pquantlib.pricingengines.basket.kirk_engine import KirkEngine
from pquantlib.pricingengines.basket.mc_american_basket_engine import MCAmericanBasketEngine
from pquantlib.pricingengines.basket.mc_european_basket_engine import MCEuropeanBasketEngine
from pquantlib.pricingengines.basket.operator_splitting_spread_engine import OperatorSplittingSpreadEngine
from pquantlib.pricingengines.basket.pearson_spread_engine import PearsonSpreadEngine
from pquantlib.pricingengines.basket.single_factor_bsm_basket_engine import SingleFactorBsmBasketEngine
from pquantlib.pricingengines.basket.stulz_engine import StulzEngine
from pquantlib.pricingengines.bond.discounting_bond_engine import DiscountingBondEngine
from pquantlib.pricingengines.capfloor.black_capfloor_engine import BlackCapFloorEngine
from pquantlib.pricingengines.cliquet.analytic_cliquet_engine import AnalyticCliquetEngine
from pquantlib.pricingengines.cliquet.analytic_performance_engine import AnalyticPerformanceEngine
from pquantlib.pricingengines.cliquet.mc_performance_engine import MCPerformanceEngine
from pquantlib.pricingengines.exotic.analytic_american_margrabe_engine import AnalyticAmericanMargrabeEngine
from pquantlib.pricingengines.exotic.analytic_compound_option_engine import AnalyticCompoundOptionEngine
from pquantlib.pricingengines.exotic.analytic_european_margrabe_engine import AnalyticEuropeanMargrabeEngine
from pquantlib.pricingengines.exotic.analytic_holder_extensible_option_engine import (
    AnalyticHolderExtensibleOptionEngine,
)
from pquantlib.pricingengines.exotic.analytic_writer_extensible_option_engine import (
    AnalyticWriterExtensibleOptionEngine,
)
from pquantlib.pricingengines.exoticoptions.analytic_two_asset_barrier_engine import (
    AnalyticTwoAssetBarrierEngine,
)
from pquantlib.pricingengines.exoticoptions.analytic_two_asset_correlation_engine import (
    AnalyticTwoAssetCorrelationEngine,
)
from pquantlib.pricingengines.forward.analytic_heston_forward_european_engine import (
    AnalyticHestonForwardEuropeanEngine,
)
from pquantlib.pricingengines.forward.forward_performance_vanilla_engine import (
    ForwardPerformanceVanillaEngine,
)
from pquantlib.pricingengines.forward.forward_vanilla_engine import ForwardVanillaEngine
from pquantlib.pricingengines.forward.mc_forward_european_bs_engine import MCForwardEuropeanBSEngine
from pquantlib.pricingengines.forward.mc_forward_european_heston_engine import MCForwardEuropeanHestonEngine
from pquantlib.pricingengines.forward.replicating_variance_swap_engine import ReplicatingVarianceSwapEngine
from pquantlib.pricingengines.lookback.analytic_continuous_fixed_lookback_engine import (
    AnalyticContinuousFixedLookbackEngine,
)
from pquantlib.pricingengines.lookback.analytic_continuous_floating_lookback_engine import (
    AnalyticContinuousFloatingLookbackEngine,
)
from pquantlib.pricingengines.lookback.analytic_continuous_partial_fixed_lookback_engine import (
    AnalyticContinuousPartialFixedLookbackEngine,
)
from pquantlib.pricingengines.lookback.analytic_continuous_partial_floating_lookback_engine import (
    AnalyticContinuousPartialFloatingLookbackEngine,
)
from pquantlib.pricingengines.lookback.mc_lookback_engine import MCLookbackEngine
from pquantlib.pricingengines.pricing_engine import PricingEngine, PricingEngineArguments
from pquantlib.pricingengines.quanto.quanto_engine import QuantoEngine
from pquantlib.pricingengines.swap.discounting_swap_engine import DiscountingSwapEngine
from pquantlib.pricingengines.swaption.black_swaption_engine import (
    BachelierSwaptionEngine,
    BlackSwaptionEngine,
)
from pquantlib.pricingengines.vanilla.analytic_bsm_hull_white_engine import AnalyticBSMHullWhiteEngine
from pquantlib.pricingengines.vanilla.analytic_cev_engine import AnalyticCEVEngine
from pquantlib.pricingengines.vanilla.analytic_digital_american_engine import (
    AnalyticDigitalAmericanEngine,
    AnalyticDigitalAmericanKOEngine,
)
from pquantlib.pricingengines.vanilla.analytic_dividend_european_engine import AnalyticDividendEuropeanEngine
from pquantlib.pricingengines.vanilla.analytic_european_engine import AnalyticEuropeanEngine
from pquantlib.pricingengines.vanilla.analytic_european_vasicek_engine import AnalyticBlackVasicekEngine
from pquantlib.pricingengines.vanilla.analytic_gjr_garch_engine import AnalyticGJRGARCHEngine
from pquantlib.pricingengines.vanilla.analytic_heston_engine import AnalyticHestonEngine
from pquantlib.pricingengines.vanilla.analytic_heston_hull_white_engine import AnalyticHestonHullWhiteEngine
from pquantlib.pricingengines.vanilla.analytic_pdf_heston_engine import AnalyticPDFHestonEngine
from pquantlib.pricingengines.vanilla.analytic_ptd_heston_engine import AnalyticPTDHestonEngine
from pquantlib.pricingengines.vanilla.analytic_variance_gamma_engine import VarianceGammaEngine
from pquantlib.pricingengines.vanilla.barone_adesi_whaley_engine import BaroneAdesiWhaleyApproximationEngine
from pquantlib.pricingengines.vanilla.bates_engine import BatesEngine
from pquantlib.pricingengines.vanilla.binomial_engine import BinomialVanillaEngine
from pquantlib.pricingengines.vanilla.bjerksund_stensland_engine import BjerksundStenslandApproximationEngine
from pquantlib.pricingengines.vanilla.cash_dividend_european_engine import CashDividendEuropeanEngine
from pquantlib.pricingengines.vanilla.cos_heston_engine import COSHestonEngine
from pquantlib.pricingengines.vanilla.exponential_fitting_heston_engine import ExponentialFittingHestonEngine
from pquantlib.pricingengines.vanilla.fd_black_scholes_shout_engine import FdBlackScholesShoutEngine
from pquantlib.pricingengines.vanilla.fd_black_scholes_vanilla_engine import FdBlackScholesVanillaEngine
from pquantlib.pricingengines.vanilla.fd_cev_vanilla_engine import FdCEVVanillaEngine
from pquantlib.pricingengines.vanilla.fd_cir_vanilla_engine import FdCIRVanillaEngine
from pquantlib.pricingengines.vanilla.fd_heston_hull_white_vanilla_engine import (
    FdHestonHullWhiteVanillaEngine,
)
from pquantlib.pricingengines.vanilla.fd_heston_vanilla_engine import FdHestonVanillaEngine
from pquantlib.pricingengines.vanilla.fd_sabr_vanilla_engine import FdSabrVanillaEngine
from pquantlib.pricingengines.vanilla.fd_simple_bs_swing_engine import FdSimpleBSSwingEngine
from pquantlib.pricingengines.vanilla.fft_vanilla_engine import FFTVanillaEngine
from pquantlib.pricingengines.vanilla.fft_variance_gamma_engine import FFTVarianceGammaEngine
from pquantlib.pricingengines.vanilla.heston_expansion_engine import (
    HestonExpansionEngine,
    HestonExpansionFormula,
)
from pquantlib.pricingengines.vanilla.integral_engine import IntegralEngine
from pquantlib.pricingengines.vanilla.ju_quadratic_engine import JuQuadraticApproximationEngine
from pquantlib.pricingengines.vanilla.jump_diffusion_engine import JumpDiffusionEngine
from pquantlib.pricingengines.vanilla.mc_american_engine import MCAmericanEngine
from pquantlib.pricingengines.vanilla.mc_digital_engine import MCDigitalEngine
from pquantlib.pricingengines.vanilla.mc_european_engine import MCEuropeanEngine
from pquantlib.pricingengines.vanilla.mc_european_gjr_garch_engine import MCEuropeanGJRGARCHEngine
from pquantlib.pricingengines.vanilla.mc_european_heston_engine import MCEuropeanHestonEngine
from pquantlib.pricingengines.vanilla.qd_fp_american_engine import QdFpAmericanEngine
from pquantlib.pricingengines.vanilla.qd_plus_american_engine import QdPlusAmericanEngine
from pquantlib.processes.bates_process import BatesProcess
from pquantlib.processes.black_scholes_merton_process import BlackScholesMertonProcess
from pquantlib.processes.cox_ingersoll_ross_process import CoxIngersollRossProcess
from pquantlib.processes.gjr_garch_process import GJRGARCHProcess
from pquantlib.processes.heston_process import HestonProcess
from pquantlib.processes.hull_white_process import HullWhiteProcess
from pquantlib.processes.merton76_process import Merton76Process
from pquantlib.processes.stochastic_process_array import StochasticProcessArray
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.black_constant_vol import BlackConstantVol
from pquantlib.termstructures.volatility.equity_fx.delta_vol_quote import AtmType, DeltaType, DeltaVolQuote
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.reference_reader import load
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_grid import TimeGrid
from pquantlib.time.time_unit import TimeUnit
from tests.outcomes import check

type _Option = Callable[[], Instrument]

_CASES: Final[list[dict[str, Any]]] = load("java/pricingengines/refused/options")["cases"]
_EXPECTED: Final[dict[str, dict[str, str]]] = {
    c["name"]: c["expected"] for c in _CASES if not c["name"].startswith("prices/")
}
_PRICES: Final[dict[str, dict[str, float | None]]] = {
    c["name"].removeprefix("prices/"): c["expected"] for c in _CASES if c["name"].startswith("prices/")
}
_INPUTS: Final[dict[str, dict[str, Any]]] = {c["name"]: c["inputs"] for c in _CASES}
_NULL_POINTER: Final = "Boost assertion failed: px != 0"
_DC: Final = Actual365Fixed()
_TODAY: Final = Date.from_ymd(16, Month.September, 2015)
_EXPIRY: Final = _TODAY + 365
_SOON: Final = _TODAY + 90
_CALL: Final = OptionType.Call

_PLAIN: Final = PlainVanillaPayoff(_CALL, 100.0)
_CASH: Final = CashOrNothingPayoff(_CALL, 100.0, 10.0)
_ASSET: Final = AssetOrNothingPayoff(_CALL, 100.0)
_PERCENTAGE: Final = PercentageStrikePayoff(_CALL, 1.1)
_FLOATING: Final = FloatingTypePayoff(_CALL)
_NOTHING: Final[Any] = None  # Barrier::Type(-1), PartialBarrier::Range(-1) and ComplexLogFormula(-1) of C++
_NO_OPTION_TYPE: Final[Any] = 0  # Option::Type(0) of C++
_NO_TYPE: Final = PlainVanillaPayoff(_NO_OPTION_TYPE, 100.0)
_CASH_OF_NO_TYPE: Final = CashOrNothingPayoff(_NO_OPTION_TYPE, 100.0, 10.0)
_FLOATING_OF_NO_TYPE: Final = FloatingTypePayoff(_NO_OPTION_TYPE)
_EUROPEAN: Final = EuropeanExercise(_EXPIRY)
_AMERICAN: Final = AmericanExercise(_TODAY, _EXPIRY)
_AT_EXPIRY: Final = AmericanExercise(_TODAY, _EXPIRY, True)
_BERMUDAN: Final = BermudanExercise([_TODAY + 180, _EXPIRY])


class _Market:
    def __init__(self) -> None:
        self.spot = SimpleQuote(100.0)
        self.half = SimpleQuote(0.5)
        self.rate = FlatForward.from_rate(_TODAY, 0.03, _DC)
        self.dividend = FlatForward.from_rate(_TODAY, 0.01, _DC)
        self.foreign = FlatForward.from_rate(_TODAY, 0.02, _DC)
        self.vol = BlackConstantVol(
            reference_date=_TODAY, calendar=NullCalendar(), day_counter=_DC, volatility=0.2
        )
        self.process = BlackScholesMertonProcess(
            x0=self.spot, dividend_ts=self.dividend, risk_free_ts=self.rate, black_vol_ts=self.vol
        )
        self.heston_process = HestonProcess(
            risk_free_rate=self.rate, dividend_yield=self.dividend, s0=self.spot,
            v0=0.04, kappa=1.0, theta=0.04, sigma=0.3, rho=-0.5,
        )
        self.heston = HestonModel(self.heston_process)
        self.hull_white = HullWhite(self.rate, 0.1, 0.01)
        self.gamma = VarianceGammaProcess(self.spot, self.dividend, self.rate, 0.2, 0.05, -0.5)
        self.garch = GJRGARCHProcess(
            risk_free_rate=self.rate, dividend_yield=self.dividend, s0=self.spot,
            v0=0.0001, omega=1e-6, alpha=0.9, beta=0.05, gamma=0.05, lambda_=0.0, days_per_year=252.0,
        )
        self.array = StochasticProcessArray([self.process, self.process], [[1.0, 0.5], [0.5, 1.0]])
        self.smile = (
            DeltaVolQuote.atm(SimpleQuote(0.2), DeltaType.Fwd, 1.0, AtmType.AtmDeltaNeutral),
            DeltaVolQuote(-0.25, SimpleQuote(0.22), 1.0, DeltaType.Fwd),
            DeltaVolQuote(0.25, SimpleQuote(0.21), 1.0, DeltaType.Fwd),
            self.spot, self.rate, self.dividend,
        )


def _terms(make: Callable[[StrikedTypePayoff, Exercise], Instrument]) -> dict[str, _Option]:
    return {
        "plain, european": lambda: make(_PLAIN, _EUROPEAN), "plain, american": lambda: make(_PLAIN, _AMERICAN),
        "plain, bermudan": lambda: make(_PLAIN, _BERMUDAN), "cash, european": lambda: make(_CASH, _EUROPEAN),
        "cash, american": lambda: make(_CASH, _AMERICAN), "cash, at expiry": lambda: make(_CASH, _AT_EXPIRY),
        "asset, european": lambda: make(_ASSET, _EUROPEAN), "asset, american": lambda: make(_ASSET, _AMERICAN),
        "percentage, european": lambda: make(_PERCENTAGE, _EUROPEAN),
        "percentage, american": lambda: make(_PERCENTAGE, _AMERICAN),
        "no type, european": lambda: make(_NO_TYPE, _EUROPEAN), "no type, american": lambda: make(_NO_TYPE, _AMERICAN),
        "cash of no type, european": lambda: make(_CASH_OF_NO_TYPE, _EUROPEAN),
        "cash of no type, american": lambda: make(_CASH_OF_NO_TYPE, _AMERICAN),
    }


def _floating_terms(make: Callable[[Any, Exercise], Instrument]) -> dict[str, _Option]:
    return {
        "floating, european": lambda: make(_FLOATING, _EUROPEAN),
        "floating, american": lambda: make(_FLOATING, _AMERICAN),
        "plain, european": lambda: make(_PLAIN, _EUROPEAN), "cash, european": lambda: make(_CASH, _EUROPEAN),
        "no type, european": lambda: make(_FLOATING_OF_NO_TYPE, _EUROPEAN),
    }


def _barrier(level: float, payoff: StrikedTypePayoff, exercise: Exercise) -> Instrument:
    return BarrierOption(BarrierType.DownOut if level < 100.0 else BarrierType.UpIn, level, 0.0, payoff, exercise)


def _double(
    kind: DoubleBarrierType, payoff: StrikedTypePayoff, exercise: Exercise, low: float = 80.0, high: float = 120.0
) -> _Option:
    return lambda: DoubleBarrierOption(kind, low, high, 0.0, payoff, exercise)


def _partial(
    kind: BarrierType, barrier_range: PartialBarrierRange, payoff: StrikedTypePayoff, exercise: Exercise
) -> _Option:
    return lambda: PartialTimeBarrierOption(kind, barrier_range, 80.0, 0.0, _SOON, payoff, exercise)


def _asian(kind: AverageType) -> dict[str, _Option]:
    accumulator = 1.0 if kind == AverageType.Geometric else 0.0
    dates = [_TODAY + 180, _EXPIRY]
    return _terms(lambda p, e: DiscreteAveragingAsianOption(kind, accumulator, 0, dates, p, e))


def _baskets() -> dict[str, _Option]:
    def option(payoff: BasketPayoff, exercise: Exercise) -> _Option:
        return lambda: BasketOption(payoff, exercise)

    options: dict[str, _Option] = {}
    for name, payoff in (("plain", _PLAIN), ("cash", _CASH)):
        options[f"spread of {name}"] = option(SpreadBasketPayoff(payoff), _EUROPEAN)
        options[f"minimum of {name}"] = option(MinBasketPayoff(payoff), _EUROPEAN)
        options[f"average of {name}"] = option(AverageBasketPayoff(payoff, n=2), _EUROPEAN)
    options["spread of no type"] = option(SpreadBasketPayoff(_NO_TYPE), _EUROPEAN)
    options["minimum of no type"] = option(MinBasketPayoff(_NO_TYPE), _EUROPEAN)
    options["maximum of no type"] = option(MaxBasketPayoff(_NO_TYPE), _EUROPEAN)
    options["average of no type"] = option(AverageBasketPayoff(_NO_TYPE, n=2), _EUROPEAN)
    options["spread, american"] = option(SpreadBasketPayoff(_PLAIN), _AMERICAN)
    options["minimum, american"] = option(MinBasketPayoff(_PLAIN), _AMERICAN)
    options["average, american"] = option(AverageBasketPayoff(_PLAIN, n=2), _AMERICAN)
    options["average, bermudan"] = option(AverageBasketPayoff(_PLAIN, n=2), _BERMUDAN)
    return options


class _Cliquet(CliquetOption):
    def __init__(self, local_cap: float | None = None, accrued: float | None = None) -> None:
        super().__init__(_PERCENTAGE, _EUROPEAN, [_TODAY + 180])
        self._cap, self._accrued = local_cap, accrued

    def setup_arguments(self, args: PricingEngineArguments) -> None:
        super().setup_arguments(args)
        assert isinstance(args, CliquetOptionArguments)
        args.local_cap, args.accrued_coupon = self._cap, self._accrued


def _compound(mother: StrikedTypePayoff, exercise: Exercise, daughter: StrikedTypePayoff, later: Exercise) -> _Option:
    return lambda: CompoundOption(mother, exercise, daughter, later)


def _options(m: _Market) -> dict[str, dict[str, _Option]]:
    euribor = Euribor6M(m.rate)
    swap = MakeVanillaSwap(Period(5, TimeUnit.Years), euribor, 0.03).with_effective_date(_EXPIRY + 2).build()
    cap = MakeCapFloor(CapFloorType.Cap, Period(3, TimeUnit.Years), euribor, 0.03).build()
    small = PlainVanillaPayoff(_CALL, 5.0)
    soon, soon_american = EuropeanExercise(_SOON), AmericanExercise(_TODAY, _SOON)
    swing = SwingExercise([_TODAY + 180, _EXPIRY])
    out, both, reverse = DoubleBarrierType.KnockOut, DoubleBarrierType.KIKO, DoubleBarrierType.KOKI
    return {
        "vanilla": _terms(VanillaOption),
        "quanto": _terms(QuantoVanillaOption),
        "forward": _terms(lambda p, e: ForwardVanillaOption(1.1, _SOON, p, e)),
        "barrier": {
            **_terms(lambda p, e: _barrier(80.0, p, e)),
            "knocked in": lambda: _barrier(120.0, _PLAIN, _EUROPEAN),
            "knocked in, cash": lambda: _barrier(120.0, _CASH, _AMERICAN),
            "no barrier type": lambda: BarrierOption(_NOTHING, 80.0, 0.0, _PLAIN, _EUROPEAN),
            "touched": lambda: BarrierOption(BarrierType.DownOut, 105.0, 0.0, _PLAIN, _EUROPEAN),
        },
        "double barrier": {
            **_terms(lambda p, e: _double(out, p, e)()),
            "KIKO": _double(both, _PLAIN, _EUROPEAN), "KIKO, cash": _double(both, _CASH, _AMERICAN),
            "KIKO, cash at expiry": _double(both, _CASH, _EUROPEAN), "KOKI": _double(reverse, _PLAIN, _EUROPEAN),
            "touched": _double(out, _PLAIN, _EUROPEAN, 101.0), "touched, cash": _double(out, _CASH, _EUROPEAN, 101.0),
            "crossed": _double(out, _PLAIN, _EUROPEAN, 120.0, 80.0),
            "no barrier type": _double(_NOTHING, _PLAIN, _EUROPEAN),
            "crossed, cash": _double(out, _CASH, _EUROPEAN, 120.0, 80.0),
        },
        "soft barrier": _terms(lambda p, e: SoftBarrierOption(BarrierType.DownOut, 70.0, 80.0, p, e)),
        "partial-time barrier": {
            **_terms(lambda p, e: _partial(BarrierType.DownOut, PartialBarrierRange.Start, p, e)()),
            "down-in, no range": _partial(BarrierType.DownIn, _NOTHING, _PLAIN, _EUROPEAN),
            "up-in, no range": _partial(BarrierType.UpIn, _NOTHING, _PLAIN, _EUROPEAN),
            "down-out, no range": _partial(BarrierType.DownOut, _NOTHING, _PLAIN, _EUROPEAN),
            "up-out, no range": _partial(BarrierType.UpOut, _NOTHING, _PLAIN, _EUROPEAN),
            "no barrier type": _partial(_NOTHING, PartialBarrierRange.Start, _PLAIN, _EUROPEAN),
        },
        "two-asset barrier": _terms(lambda p, e: TwoAssetBarrierOption(BarrierType.DownOut, 80.0, p, e)),
        "geometric asian": _asian(AverageType.Geometric),
        "arithmetic asian": _asian(AverageType.Arithmetic),
        "geometric continuous asian": _terms(
            lambda p, e: ContinuousAveragingAsianOption(AverageType.Geometric, p, e)
        ),
        "arithmetic continuous asian": _terms(
            lambda p, e: ContinuousAveragingAsianOption(AverageType.Arithmetic, p, e)
        ),
        "floating lookback": _floating_terms(lambda p, e: ContinuousFloatingLookbackOption(95.0, p, e)),
        "fixed lookback": _terms(lambda p, e: ContinuousFixedLookbackOption(105.0, p, e)),
        "partial floating lookback": _floating_terms(
            lambda p, e: ContinuousPartialFloatingLookbackOption(95.0, 1.0, _SOON, p, e)
        ),
        "partial fixed lookback": _terms(lambda p, e: ContinuousPartialFixedLookbackOption(_SOON, p, e)),
        "basket": _baskets(),
        "cliquet": {
            "plain": _Cliquet, "capped": lambda: _Cliquet(local_cap=0.1), "started": lambda: _Cliquet(accrued=0.1)
        },
        "two-asset correlation": {
            "european": lambda: TwoAssetCorrelationOption(_CALL, 100.0, 90.0, _EUROPEAN),
            "american": lambda: TwoAssetCorrelationOption(_CALL, 100.0, 90.0, _AMERICAN),
            "no type": lambda: TwoAssetCorrelationOption(_NO_OPTION_TYPE, 100.0, 90.0, _EUROPEAN),
        },
        "margrabe": {
            "european": lambda: MargrabeOption(1, 1, _EUROPEAN), "american": lambda: MargrabeOption(1, 1, _AMERICAN)
        },
        "compound": {
            "plain": _compound(small, soon, _PLAIN, _EUROPEAN), "cash": _compound(_CASH, soon, _PLAIN, _EUROPEAN),
            "american": _compound(small, soon_american, _PLAIN, _EUROPEAN),
            "on american": _compound(small, soon, _PLAIN, _AMERICAN),
            "on cash": _compound(small, soon, _CASH, _EUROPEAN),
            "no type": _compound(_NO_TYPE, soon, _PLAIN, _EUROPEAN),
            "on no type": _compound(small, soon, _NO_TYPE, _EUROPEAN),
        },
        "holder extensible": {
            "plain": lambda: HolderExtensibleOption(_CALL, 1.0, _EXPIRY, 105.0, _PLAIN, soon),
            "cash": lambda: HolderExtensibleOption(_CALL, 1.0, _EXPIRY, 105.0, _CASH, soon),
            "american": lambda: HolderExtensibleOption(_CALL, 1.0, _EXPIRY, 105.0, _PLAIN, soon_american),
            "no type": lambda: HolderExtensibleOption(_NO_OPTION_TYPE, 1.0, _EXPIRY, 105.0, _NO_TYPE, soon),
        },
        "writer extensible": {
            "plain": lambda: WriterExtensibleOption(_PLAIN, soon, _PLAIN, _EUROPEAN),
            "american": lambda: WriterExtensibleOption(_PLAIN, soon_american, _PLAIN, _EUROPEAN),
            "american later": lambda: WriterExtensibleOption(_PLAIN, soon, _PLAIN, _AMERICAN),
        },
        "swing": {
            "plain": lambda: VanillaSwingOption(_PLAIN, swing, 0, 1),
            "cash": lambda: VanillaSwingOption(_CASH, swing, 0, 1),
            "at least one": lambda: VanillaSwingOption(_PLAIN, swing, 1, 2),
        },
        "swap": {"plain": lambda: swap},
        "swaption": {"plain": lambda: Swaption(swap, _EUROPEAN), "bermudan": lambda: Swaption(swap, _BERMUDAN)},
        "cap": {"plain": lambda: cap},
        "bond": {"plain": lambda: ZeroCouponBond(0, NullCalendar(), 100.0, _EXPIRY)},
        "variance swap": {"plain": lambda: VarianceSwap(PositionType.Long, 0.04, 50000.0, _TODAY, _EXPIRY)},
    }


def _vanilla_engines(m: _Market) -> dict[str, Callable[[], PricingEngine]]:
    p, h, hp, rate = m.process, m.heston, m.heston_process, m.rate
    mc: dict[str, Any] = {"time_steps": 2, "required_samples": 10, "seed": 42}
    american: dict[str, Any] = {"time_steps": 4, "required_samples": 50, "calibration_samples": 64, "seed": 42}
    return {
        "analytic european": lambda: AnalyticEuropeanEngine(p),
        "integral": lambda: IntegralEngine(p),
        "barone-adesi whaley": lambda: BaroneAdesiWhaleyApproximationEngine(p),
        "bjerksund stensland": lambda: BjerksundStenslandApproximationEngine(p),
        "ju": lambda: JuQuadraticApproximationEngine(p),
        "digital american": lambda: AnalyticDigitalAmericanEngine(p),
        "digital american ko": lambda: AnalyticDigitalAmericanKOEngine(p),
        "qd plus": lambda: QdPlusAmericanEngine(p),
        "qd fp": lambda: QdFpAmericanEngine(p),
        "finite differences": lambda: FdBlackScholesVanillaEngine(p, 5, 10),
        "shout": lambda: FdBlackScholesShoutEngine(p, 5, 10),
        "binomial": lambda: BinomialVanillaEngine(p, 5),
        "cash dividend": lambda: CashDividendEuropeanEngine(p),
        "analytic dividend": lambda: AnalyticDividendEuropeanEngine(p),
        "fft": lambda: FFTVanillaEngine(p),
        "jump diffusion": lambda: JumpDiffusionEngine(
            Merton76Process(
                state_variable=m.spot, dividend_ts=m.dividend, risk_free_ts=rate, black_vol_ts=m.vol, jump_int=m.half,
                log_j_mean=SimpleQuote(-0.05), log_j_vol=SimpleQuote(0.1),
            )
        ),
        "mc european": lambda: MCEuropeanEngine(p, **mc),
        "mc american": lambda: MCAmericanEngine(p, **american),
        "mc american, control variate": lambda: MCAmericanEngine(p, control_variate=True, **american),
        "mc digital": lambda: MCDigitalEngine(p, **mc),
        "heston": lambda: AnalyticHestonEngine(h),
        "heston without a formula": lambda: AnalyticHestonEngine.with_integration(
            h, _NOTHING, AnalyticHestonEngine.Integration.gauss_laguerre()
        ),
        "cos heston": lambda: COSHestonEngine(h),
        "exponential fitting heston": lambda: ExponentialFittingHestonEngine(h),
        "heston expansion": lambda: HestonExpansionEngine(h, HestonExpansionFormula.LPP2),
        "heston density": lambda: AnalyticPDFHestonEngine(h, 1e-2, 1000),
        "fd heston": lambda: FdHestonVanillaEngine(h, t_grid=3, x_grid=10, v_grid=5),
        "mc heston": lambda: MCEuropeanHestonEngine(hp, **mc),
        "bates": lambda: BatesEngine(
            BatesModel(
                BatesProcess(
                    risk_free_rate=rate, dividend_yield=m.dividend, s0=m.spot, v0=0.04, kappa=1.0, theta=0.04,
                    sigma=0.3, rho=-0.5, lambda_=0.1, nu=0.0, delta=0.1,
                )
            )
        ),
        "time-dependent heston": lambda: AnalyticPTDHestonEngine(
            PiecewiseTimeDependentHestonModel(
                risk_free_rate=rate, dividend_yield=m.dividend, s0=m.spot, v0=0.04,
                theta=ConstantParameter(0.04, PositiveConstraint()), kappa=ConstantParameter(1.0, PositiveConstraint()),
                sigma=ConstantParameter(0.3, PositiveConstraint()),
                rho=ConstantParameter(-0.5, BoundaryConstraint(-1.0, 1.0)), time_grid=TimeGrid.regular(1.0, 2),
            )
        ),
        "heston hull-white": lambda: AnalyticHestonHullWhiteEngine(h, m.hull_white),
        "black-scholes hull-white": lambda: AnalyticBSMHullWhiteEngine(0.2, p, m.hull_white),
        "fd heston hull-white": lambda: FdHestonHullWhiteVanillaEngine(
            h, HullWhiteProcess(rate, 0.1, 0.01), 0.2, t_grid=3, x_grid=10, v_grid=5, r_grid=5
        ),
        "black vasicek": lambda: AnalyticBlackVasicekEngine(p, Vasicek(0.03, 0.1, 0.05, 0.01), 0.2),
        "cev": lambda: AnalyticCEVEngine(100.0, 0.2, 0.9, rate),
        "fd cev": lambda: FdCEVVanillaEngine(100.0, 0.2, 0.9, rate, 3, 20),
        "fd sabr": lambda: FdSabrVanillaEngine(100.0, 0.2, 0.9, 0.3, -0.4, rate, 3, 20, 5),
        "fd cir": lambda: FdCIRVanillaEngine(CoxIngersollRossProcess(0.2, 0.05, 0.03, 0.03), p, 3, 10, 5, 0, 0.1),
        "variance gamma": lambda: VarianceGammaEngine(m.gamma),
        "fft variance gamma": lambda: FFTVarianceGammaEngine(m.gamma),
        "garch": lambda: AnalyticGJRGARCHEngine(GJRGARCHModel(m.garch)),
        "mc garch": lambda: MCEuropeanGJRGARCHEngine(m.garch, **mc),
    }


def _barrier_engines(m: _Market) -> dict[str, dict[str, Callable[[], PricingEngine]]]:
    p, h = m.process, m.heston
    mc: dict[str, Any] = {"time_steps": 4, "required_samples": 10, "seed": 42}
    fd: dict[str, Any] = {"t_grid": 3, "x_grid": 10, "v_grid": 5}
    return {
        "barrier": {
            "analytic": lambda: AnalyticBarrierEngine(p),
            "binary": lambda: AnalyticBinaryBarrierEngine(p),
            "binomial": lambda: BinomialBarrierEngine(
                p, 5, tree=CoxRossRubinstein, discretization=DiscretizedBarrierOption
            ),
            "finite differences": lambda: FdBlackScholesBarrierEngine(p, 5, 10),
            "rebate": lambda: FdBlackScholesRebateEngine(p, 5, 10),
            "fd heston": lambda: FdHestonBarrierEngine(h, **fd),
            "fd heston rebate": lambda: FdHestonRebateEngine(h, **fd),
            "perturbative": lambda: PerturbativeBarrierOptionEngine(p, 0, False, 10, 10),
            "mc": lambda: MCBarrierEngine(p, **mc),
            "vanna volga": lambda: VannaVolgaBarrierEngine(*m.smile),
        },
        "double barrier": {
            "analytic": lambda: AnalyticDoubleBarrierEngine(p),
            "binary": lambda: AnalyticDoubleBarrierBinaryEngine(p),
            "suo wang": lambda: SuoWangDoubleBarrierEngine(p),
            "binomial": lambda: BinomialDoubleBarrierEngine(p, 5, tree=CoxRossRubinstein),
            "fd heston": lambda: FdHestonDoubleBarrierEngine(h, **fd),
            "mc": lambda: MCDoubleBarrierEngine(p, **mc),
            "vanna volga": lambda: VannaVolgaDoubleBarrierEngine(*m.smile),
        },
        "soft barrier": {"analytic": lambda: AnalyticSoftBarrierEngine(p)},
        "partial-time barrier": {"analytic": lambda: AnalyticPartialTimeBarrierOptionEngine(p)},
        "two-asset barrier": {"analytic": lambda: AnalyticTwoAssetBarrierEngine(p, p, m.half)},
    }


def _asian_engines(m: _Market) -> dict[str, dict[str, Callable[[], PricingEngine]]]:
    p, hp = m.process, m.heston_process
    mc: dict[str, Any] = {"required_samples": 10, "seed": 42}
    discrete: dict[str, Callable[[], PricingEngine]] = {
        "geometric price": lambda: AnalyticDiscreteGeometricAveragePriceAsianEngine(p),
        "geometric strike": lambda: AnalyticDiscreteGeometricAverageStrikeAsianEngine(p),
        "geometric price, heston": lambda: AnalyticDiscreteGeometricAveragePriceAsianHestonEngine(hp),
        "turnbull wakeman": lambda: TurnbullWakemanAsianEngine(p),
        "choi": lambda: ChoiAsianEngine(p),
        "finite differences": lambda: FdBlackScholesAsianEngine(p, 5, 10, 5),
        "mc arithmetic price": lambda: MCDiscreteArithmeticAPEngine(p, **mc),
        "mc arithmetic price, control variate": lambda: MCDiscreteArithmeticAPEngine(p, control_variate=True, **mc),
        "mc arithmetic strike": lambda: MCDiscreteArithmeticASEngine(p, **mc),
        "mc geometric price": lambda: MCDiscreteGeometricAPEngine(p, **mc),
        "mc arithmetic price, heston": lambda: MCDiscreteArithmeticAPHestonEngine(hp, **mc),
        "mc geometric price, heston": lambda: MCDiscreteGeometricAPHestonEngine(hp, **mc),
    }
    continuous: dict[str, Callable[[], PricingEngine]] = {
        "geometric price": lambda: AnalyticContinuousGeometricAveragePriceAsianEngine(p),
        "geometric price, heston": lambda: AnalyticContinuousGeometricAveragePriceAsianHestonEngine(hp),
        "levy": lambda: ContinuousArithmeticAsianLevyEngine(p, m.spot, _TODAY),
        "vecer": lambda: ContinuousArithmeticAsianVecerEngine(p, m.spot, _TODAY, 5, 10),
    }
    return {
        "geometric asian": discrete, "arithmetic asian": discrete,
        "geometric continuous asian": continuous, "arithmetic continuous asian": continuous,
    }


def _basket_engines(m: _Market) -> dict[str, Callable[[], PricingEngine]]:
    p, two, rho = m.process, [m.process, m.process], [[1.0, 0.5], [0.5, 1.0]]
    matrix: Any = m.array.correlation() if callable(getattr(m.array, "correlation", None)) else rho
    return {
        "stulz": lambda: StulzEngine(p, p, 0.5),
        "kirk": lambda: KirkEngine(p, p, 0.5),
        "bjerksund stensland": lambda: BjerksundStenslandSpreadEngine(p, p, 0.5),
        "operator splitting": lambda: OperatorSplittingSpreadEngine(p, p, 0.5),
        "gaussian copula": lambda: GaussianCopulaSpreadEngine(p, p, 0.5),
        "pearson": lambda: PearsonSpreadEngine(p, p, 0.5),
        "deng li zhou": lambda: DengLiZhouBasketEngine(two, matrix),
        "choi": lambda: ChoiBasketEngine(two, matrix),
        "single factor": lambda: SingleFactorBsmBasketEngine(two),
        "fd 2d": lambda: Fd2dBlackScholesVanillaEngine(p, p, 0.5, 5, 5, 3),
        "fd n-dim": lambda: FdndimBlackScholesVanillaEngine(two, matrix, 5, 3),
        "mc european": lambda: MCEuropeanBasketEngine(m.array, time_steps=2, required_samples=10, seed=42),
        "mc american": lambda: MCAmericanBasketEngine(
            m.array, time_steps=4, required_samples=50, calibration_samples=64, seed=42
        ),
    }


def _other_engines(m: _Market) -> dict[str, dict[str, Callable[[], PricingEngine]]]:
    p, hp = m.process, m.heston_process
    mc: dict[str, Any] = {"time_steps": 4, "required_samples": 10, "seed": 42}

    def lookback(analytic: Any, instrument: Any) -> dict[str, Callable[[], PricingEngine]]:
        return {"analytic": lambda: analytic(p), "mc": lambda: MCLookbackEngine(p, instrument, **mc)}

    return {
        "quanto": {
            "analytic european": lambda: QuantoEngine(
                p, m.foreign, m.vol, m.half, OptionArguments(), AnalyticEuropeanEngine
            )
        },
        "forward": {
            "analytic european": lambda: ForwardVanillaEngine(p, AnalyticEuropeanEngine),
            "performance": lambda: ForwardPerformanceVanillaEngine(p, AnalyticEuropeanEngine),
            "heston": lambda: AnalyticHestonForwardEuropeanEngine(hp),
            "mc": lambda: MCForwardEuropeanBSEngine(p, **mc),
            "mc heston": lambda: MCForwardEuropeanHestonEngine(hp, **mc),
        },
        "floating lookback": lookback(AnalyticContinuousFloatingLookbackEngine, ContinuousFloatingLookbackOption),
        "fixed lookback": lookback(AnalyticContinuousFixedLookbackEngine, ContinuousFixedLookbackOption),
        "partial floating lookback": lookback(
            AnalyticContinuousPartialFloatingLookbackEngine, ContinuousPartialFloatingLookbackOption
        ),
        "partial fixed lookback": lookback(
            AnalyticContinuousPartialFixedLookbackEngine, ContinuousPartialFixedLookbackOption
        ),
        "cliquet": {
            "analytic": lambda: AnalyticCliquetEngine(p),
            "performance": lambda: AnalyticPerformanceEngine(p),
            "mc performance": lambda: MCPerformanceEngine(p, required_samples=10, seed=42),
        },
        "two-asset correlation": {"analytic": lambda: AnalyticTwoAssetCorrelationEngine(p, p, m.half)},
        "margrabe": {
            "european": lambda: AnalyticEuropeanMargrabeEngine(p, p, 0.5),
            "american": lambda: AnalyticAmericanMargrabeEngine(p, p, 0.5),
        },
        "compound": {"analytic": lambda: AnalyticCompoundOptionEngine(p)},
        "holder extensible": {"analytic": lambda: AnalyticHolderExtensibleOptionEngine(p)},
        "writer extensible": {"analytic": lambda: AnalyticWriterExtensibleOptionEngine(p)},
        "swing": {"finite differences": lambda: FdSimpleBSSwingEngine(p, 5, 10)},
        "swap": {"discounting": lambda: DiscountingSwapEngine(m.rate)},
        "swaption": {
            "black": lambda: BlackSwaptionEngine(m.rate, 0.2), "bachelier": lambda: BachelierSwaptionEngine(m.rate, 0.01)
        },
        "cap": {"black": lambda: BlackCapFloorEngine(m.rate, 0.2)},
        "bond": {"discounting": lambda: DiscountingBondEngine(m.rate)},
        "variance swap": {
            "replicating": lambda: ReplicatingVarianceSwapEngine(p, 5.0, [100.0, 105.0, 110.0], [90.0, 95.0, 100.0])
        },
    }


def _engines(m: _Market) -> dict[str, dict[str, Callable[[], PricingEngine]]]:
    return {
        "vanilla": _vanilla_engines(m), "basket": _basket_engines(m),
        **_barrier_engines(m), **_asian_engines(m), **_other_engines(m),
    }


def _said(option: _Option, engine: Callable[[], PricingEngine]) -> str:
    try:
        instrument = option()
        instrument.set_pricing_engine(engine())
        instrument.npv()
    except LibraryException as e:
        return e.args[0]
    return "priced"


def _same(said: dict[str, str], expected: dict[str, str]) -> None:
    crashes = {option: text for option, text in expected.items() if text in (_NULL_POINTER, "undefined")}
    assert all(said[option] != "priced" for option in crashes)
    assert {**said, **crashes} == expected


@pytest.mark.parametrize("name", [name for name in _EXPECTED if not name.startswith("others/")])
def test_refused_options(name: str) -> None:
    family, engine = name.split("/")
    market = _Market()
    make = _engines(market)[family][engine]
    _same({name: _said(option, make) for name, option in _options(market)[family].items()}, _EXPECTED[name])


@pytest.mark.parametrize("name", _PRICES)
def test_prices(name: str) -> None:
    family, engine = name.split("/")
    market = _Market()
    make, options = _engines(market)[family][engine], _options(market)[family]
    prices: dict[str, float] = {}
    for option in _PRICES[name]:
        instrument = options[option]()
        instrument.set_pricing_engine(make())
        prices[option] = instrument.npv()
    check(prices, _PRICES[name])


@pytest.mark.parametrize("name", [name for name in _EXPECTED if name.startswith("others/")])
def test_engines_of_other_instruments(name: str) -> None:
    family, terms = name.split("/")[1], _INPUTS[name]
    market = _Market()
    make, options = _engines(market)[family][terms["engine"]], _options(market)
    _same({other: _said(options[other][option], make) for other, option in terms["options"].items()}, _EXPECTED[name])
