"""Every engine that prices with a Black-Scholes process, on a market with mixed day counters.

Reference: ``java/pricingengines/v143/mixed/daycounters``. Rates, dividend yields and volatilities are not flat and have
different day counters. C++ asks each curve by date; an engine that measures the time once and uses it for all curves
gives another price. The same options are priced where the rates or the volatilities end before the expiry; there C++
refuses nearly everywhere, and an engine that extrapolates on its own gives a price. With a smile an engine that takes
the volatility at another strike gives another price; the narrow smile ends before the strikes.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest

from pquantlib.cashflows.dividend import dividend_vector
from pquantlib.cashflows.equity_cashflow import EquityCashFlow, EquityQuantoCashFlowPricer
from pquantlib.currencies.europe import EURCurrency
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.business_252 import Business252
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.daycounters.thirty_360 import Convention as ThirtyConvention
from pquantlib.daycounters.thirty_360 import Thirty360
from pquantlib.exceptions import LibraryException
from pquantlib.exercise import AmericanExercise, EuropeanExercise
from pquantlib.experimental.barrieroption.binomial_double_barrier_engine import BinomialDoubleBarrierEngine
from pquantlib.experimental.barrieroption.partial_time_barrier_option import (
    PartialBarrierRange,
    PartialTimeBarrierOption,
)
from pquantlib.experimental.barrieroption.perturbative_barrier_option_engine import (
    PerturbativeBarrierOptionEngine,
)
from pquantlib.experimental.barrieroption.soft_barrier_option import SoftBarrierOption
from pquantlib.experimental.barrieroption.suo_wang_double_barrier_engine import SuoWangDoubleBarrierEngine
from pquantlib.indexes.equity_index import EquityIndex
from pquantlib.instruments.asian_option import ContinuousAveragingAsianOption, DiscreteAveragingAsianOption
from pquantlib.instruments.average_type import AverageType
from pquantlib.instruments.barrier_option import BarrierOption, BarrierType
from pquantlib.instruments.basket_option import (
    AverageBasketPayoff,
    BasketOption,
    MinBasketPayoff,
    SpreadBasketPayoff,
)
from pquantlib.instruments.cliquet_option import CliquetOption
from pquantlib.instruments.complex_chooser_option import ComplexChooserOption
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
from pquantlib.instruments.margrabe_option import MargrabeOption
from pquantlib.instruments.one_asset_option import OneAssetOption
from pquantlib.instruments.quanto_vanilla_option import QuantoVanillaOption
from pquantlib.instruments.simple_chooser_option import SimpleChooserOption
from pquantlib.instruments.two_asset_barrier_option import TwoAssetBarrierOption
from pquantlib.instruments.two_asset_correlation_option import TwoAssetCorrelationOption
from pquantlib.instruments.vanilla_option import VanillaOption
from pquantlib.instruments.variance_swap import VarianceSwap
from pquantlib.instruments.writer_extensible_option import WriterExtensibleOption
from pquantlib.methods.finitedifferences.meshers.fdm_black_scholes_multi_strike_mesher import (
    FdmBlackScholesMultiStrikeMesher,
)
from pquantlib.methods.finitedifferences.schemes.fdm_scheme_desc import FdmSchemeDesc
from pquantlib.methods.finitedifferences.utilities.fdm_quanto_helper import FdmQuantoHelper
from pquantlib.methods.lattices.binomial_tree import CoxRossRubinstein
from pquantlib.option import OptionArguments
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import (
    CashOrNothingPayoff,
    FloatingTypePayoff,
    OptionType,
    PercentageStrikePayoff,
    PlainVanillaPayoff,
)
from pquantlib.position import PositionType
from pquantlib.pricingengines.asian.analytic_continuous_geometric_average_price_engine import (
    AnalyticContinuousGeometricAveragePriceAsianEngine,
)
from pquantlib.pricingengines.asian.analytic_discr_geom_av_price import (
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
from pquantlib.pricingengines.basket.bjerksund_stensland_spread_engine import BjerksundStenslandSpreadEngine
from pquantlib.pricingengines.basket.choi_basket_engine import ChoiBasketEngine
from pquantlib.pricingengines.basket.deng_li_zhou_basket_engine import DengLiZhouBasketEngine
from pquantlib.pricingengines.basket.fd_2d_black_scholes_vanilla_engine import Fd2dBlackScholesVanillaEngine
from pquantlib.pricingengines.basket.kirk_engine import KirkEngine
from pquantlib.pricingengines.basket.operator_splitting_spread_engine import OperatorSplittingSpreadEngine
from pquantlib.pricingengines.basket.pearson_spread_engine import PearsonSpreadEngine
from pquantlib.pricingengines.basket.single_factor_bsm_basket_engine import SingleFactorBsmBasketEngine
from pquantlib.pricingengines.basket.stulz_engine import StulzEngine
from pquantlib.pricingengines.cliquet.analytic_cliquet_engine import AnalyticCliquetEngine
from pquantlib.pricingengines.cliquet.analytic_performance_engine import AnalyticPerformanceEngine
from pquantlib.pricingengines.exotic.analytic_american_margrabe_engine import AnalyticAmericanMargrabeEngine
from pquantlib.pricingengines.exotic.analytic_complex_chooser_engine import AnalyticComplexChooserEngine
from pquantlib.pricingengines.exotic.analytic_compound_option_engine import AnalyticCompoundOptionEngine
from pquantlib.pricingengines.exotic.analytic_european_margrabe_engine import AnalyticEuropeanMargrabeEngine
from pquantlib.pricingengines.exotic.analytic_holder_extensible_option_engine import (
    AnalyticHolderExtensibleOptionEngine,
)
from pquantlib.pricingengines.exotic.analytic_simple_chooser_engine import AnalyticSimpleChooserEngine
from pquantlib.pricingengines.exotic.analytic_writer_extensible_option_engine import (
    AnalyticWriterExtensibleOptionEngine,
)
from pquantlib.pricingengines.exoticoptions.analytic_two_asset_barrier_engine import (
    AnalyticTwoAssetBarrierEngine,
)
from pquantlib.pricingengines.exoticoptions.analytic_two_asset_correlation_engine import (
    AnalyticTwoAssetCorrelationEngine,
)
from pquantlib.pricingengines.forward.forward_performance_vanilla_engine import (
    ForwardPerformanceVanillaEngine,
)
from pquantlib.pricingengines.forward.forward_vanilla_engine import ForwardVanillaEngine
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
from pquantlib.pricingengines.quanto.quanto_engine import QuantoEngine
from pquantlib.pricingengines.vanilla.analytic_digital_american_engine import (
    AnalyticDigitalAmericanEngine,
    AnalyticDigitalAmericanKOEngine,
)
from pquantlib.pricingengines.vanilla.analytic_dividend_european_engine import AnalyticDividendEuropeanEngine
from pquantlib.pricingengines.vanilla.analytic_european_engine import AnalyticEuropeanEngine
from pquantlib.pricingengines.vanilla.barone_adesi_whaley_engine import BaroneAdesiWhaleyApproximationEngine
from pquantlib.pricingengines.vanilla.binomial_engine import BinomialVanillaEngine, TreeBuilder
from pquantlib.pricingengines.vanilla.bjerksund_stensland_engine import BjerksundStenslandApproximationEngine
from pquantlib.pricingengines.vanilla.cash_dividend_european_engine import CashDividendEuropeanEngine
from pquantlib.pricingengines.vanilla.fd_black_scholes_shout_engine import FdBlackScholesShoutEngine
from pquantlib.pricingengines.vanilla.fd_black_scholes_vanilla_engine import FdBlackScholesVanillaEngine
from pquantlib.pricingengines.vanilla.fd_cev_vanilla_engine import FdCEVVanillaEngine
from pquantlib.pricingengines.vanilla.fd_cir_vanilla_engine import FdCIRVanillaEngine
from pquantlib.pricingengines.vanilla.fd_sabr_vanilla_engine import FdSabrVanillaEngine
from pquantlib.pricingengines.vanilla.fft_vanilla_engine import FFTVanillaEngine
from pquantlib.pricingengines.vanilla.integral_engine import IntegralEngine
from pquantlib.pricingengines.vanilla.ju_quadratic_engine import JuQuadraticApproximationEngine
from pquantlib.pricingengines.vanilla.qd_fp_american_engine import QdFpAmericanEngine
from pquantlib.pricingengines.vanilla.qd_plus_american_engine import QdPlusAmericanEngine
from pquantlib.processes.cox_ingersoll_ross_process import CoxIngersollRossProcess
from pquantlib.processes.generalized_black_scholes_process import GeneralizedBlackScholesProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.black_variance_curve import BlackVarianceCurve
from pquantlib.termstructures.volatility.equity_fx.black_variance_surface import BlackVarianceSurface
from pquantlib.termstructures.volatility.equity_fx.black_vol_term_structure import (
    BlackVarianceTermStructure,
)
from pquantlib.termstructures.yield_.interpolated_zero_curve import InterpolatedZeroCurve
from pquantlib.testing import reference_reader, tolerance
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_REFERENCE: dict[str, dict[str, Any]] = {
    c["name"]: c["expected"]
    for c in reference_reader.load("java/pricingengines/v143/mixed/daycounters")["cases"]
}
_TODAY = Date.from_ymd(17, Month.May, 2023)


def _in(months: int) -> Date:
    return _TODAY + Period(months, TimeUnit.Months)


@dataclass(frozen=True)
class _Market:
    r: InterpolatedZeroCurve
    q2: InterpolatedZeroCurve
    vol2: BlackVarianceTermStructure
    p1: GeneralizedBlackScholesProcess
    p2: GeneralizedBlackScholesProcess


def _zero(dates: list[Date], day_counter: DayCounter, *rates: float) -> InterpolatedZeroCurve:
    return InterpolatedZeroCurve(dates, list(rates), day_counter)


def _vol(market: str, dates: list[Date], day_counter: DayCounter, *vols: float) -> BlackVarianceTermStructure:
    if not market.endswith("smile"):
        return BlackVarianceCurve(
            reference_date=_TODAY, dates=dates, black_vol_curve=list(vols), day_counter=day_counter
        )
    strikes, factors = [0.5, 40.0, 80.0, 100.0, 120.0, 250.0, 2000.0], [2.0, 1.5, 1.15, 1.0, 0.92, 1.1, 1.3]
    if market == "narrow_smile":
        strikes, factors = [99.0, 100.0, 101.0], [1.01, 1.0, 0.99]
    return BlackVarianceSurface(
        reference_date=_TODAY,
        calendar=TARGET(),
        dates=dates,
        strikes=strikes,
        black_vol_matrix=np.outer(factors, vols),
        day_counter=day_counter,
    )


def _market(name: str = "") -> _Market:
    """The options expire in 10 months; the short curves end after 8."""
    rate_dates = [_TODAY, *map(_in, (2, 5, 8) if name == "short_rates" else (6, 12, 36))]
    vol_dates = [*map(_in, (2, 5, 8) if name == "short_vols" else (3, 9, 24))]
    r = _zero(rate_dates, Actual360(), 0.02, 0.035, 0.045, 0.04)
    q1 = _zero(rate_dates, Actual365Fixed(), 0.01, 0.015, 0.025, 0.03)
    q2 = _zero(rate_dates, Thirty360(ThirtyConvention.European), 0.03, 0.02, 0.015, 0.01)
    c = {"tiny_vols": 1.0e-6, "zero_vols": 0.0}.get(name, 1.0)
    vol1 = _vol(name, vol_dates, Business252(TARGET()), 0.22 * c, 0.27 * c, 0.30 * c)
    vol2 = _vol(name, vol_dates, Actual360(), 0.30 * c, 0.28 * c, 0.33 * c)
    return _Market(
        r=r,
        q2=q2,
        vol2=vol2,
        p1=GeneralizedBlackScholesProcess(
            x0=SimpleQuote(100.0), dividend_ts=q1, risk_free_ts=r, black_vol_ts=vol1
        ),
        p2=GeneralizedBlackScholesProcess(
            x0=SimpleQuote(95.0), dividend_ts=q2, risk_free_ts=r, black_vol_ts=vol2
        ),
    )


_MATURITY = _in(10)

type _Case = tuple[Callable[[], Instrument], Callable[[_Market], Any]]


def _vanilla_cases() -> dict[str, _Case]:
    eu, am = EuropeanExercise(_in(10)), AmericanExercise(_TODAY, _in(10))
    at_expiry = AmericanExercise(_TODAY, _in(10), True)
    dividends = dividend_vector([_in(2), _in(7)], [1.5, 2.0])
    out: dict[str, _Case] = {}
    for side, payoff in (
        ("call", PlainVanillaPayoff(OptionType.Call, 105.0)),
        ("put", PlainVanillaPayoff(OptionType.Put, 98.0)),
    ):
        european = functools.partial(VanillaOption, payoff, eu)
        american = functools.partial(VanillaOption, payoff, am)
        out |= {
            f"european_{side}": (european, lambda m: AnalyticEuropeanEngine(m.p1)),
            f"dividend_european_{side}": (
                european,
                lambda m: AnalyticDividendEuropeanEngine(m.p1, dividends),
            ),
            f"cash_dividend_european_{side}": (
                european,
                lambda m: CashDividendEuropeanEngine(m.p1, dividends),
            ),
            f"integral_{side}": (european, lambda m: IntegralEngine(m.p1)),
            f"binomial_{side}": (
                american,
                lambda m: BinomialVanillaEngine(m.p1, 101, TreeBuilder.CoxRossRubinstein),
            ),
            f"fd_european_{side}": (european, lambda m: FdBlackScholesVanillaEngine(m.p1, 50, 100)),
            f"fd_dividend_{side}": (
                american,
                lambda m: FdBlackScholesVanillaEngine(m.p1, 50, 100, dividends=dividends),
            ),
            f"fd_american_{side}": (american, lambda m: FdBlackScholesVanillaEngine(m.p1, 50, 100)),
            f"fd_shout_{side}": (american, lambda m: FdBlackScholesShoutEngine(m.p1, 50, 100)),
            f"barone_adesi_whaley_{side}": (american, lambda m: BaroneAdesiWhaleyApproximationEngine(m.p1)),
            f"bjerksund_stensland_{side}": (american, lambda m: BjerksundStenslandApproximationEngine(m.p1)),
            f"ju_quadratic_{side}": (american, lambda m: JuQuadraticApproximationEngine(m.p1)),
            f"qd_plus_{side}": (american, lambda m: QdPlusAmericanEngine(m.p1)),
            f"qd_fp_{side}": (american, lambda m: QdFpAmericanEngine(m.p1)),
            f"fft_{side}": (european, lambda m: FFTVanillaEngine(m.p1)),
        }
    cash = CashOrNothingPayoff(OptionType.Call, 115.0, 10.0)
    out["digital_american_at_hit"] = (
        lambda: VanillaOption(cash, am),
        lambda m: AnalyticDigitalAmericanEngine(m.p1),
    )
    out["digital_american_at_expiry"] = (
        lambda: VanillaOption(cash, at_expiry),
        lambda m: AnalyticDigitalAmericanEngine(m.p1),
    )
    out["digital_american_ko"] = (
        lambda: VanillaOption(cash, at_expiry),
        lambda m: AnalyticDigitalAmericanKOEngine(m.p1),
    )
    return out


def _barrier_cases() -> dict[str, _Case]:
    eu, am = EuropeanExercise(_in(10)), AmericanExercise(_TODAY, _in(10))
    at_expiry = AmericanExercise(_TODAY, _in(10), True)
    call, put = PlainVanillaPayoff(OptionType.Call, 105.0), PlainVanillaPayoff(OptionType.Put, 98.0)
    cash = CashOrNothingPayoff(OptionType.Call, 115.0, 10.0)
    touch = CashOrNothingPayoff(OptionType.Call, 0.0, 10.0)
    out: dict[str, _Case] = {}
    for name, kind, level in (
        ("down_in", BarrierType.DownIn, 80.0),
        ("up_in", BarrierType.UpIn, 125.0),
        ("down_out", BarrierType.DownOut, 80.0),
        ("up_out", BarrierType.UpOut, 125.0),
    ):
        on_put = functools.partial(BarrierOption, kind, level, 3.0, put, eu)
        out |= {
            f"barrier_{name}_call": (
                functools.partial(BarrierOption, kind, level, 3.0, call, eu),
                lambda m: AnalyticBarrierEngine(m.p1),
            ),
            f"barrier_{name}_put": (on_put, lambda m: AnalyticBarrierEngine(m.p1)),
            f"fd_barrier_{name}": (on_put, lambda m: FdBlackScholesBarrierEngine(m.p1, 50, 100)),
            f"binomial_barrier_{name}": (
                on_put,
                lambda m: BinomialBarrierEngine(
                    m.p1, 100, tree=CoxRossRubinstein, discretization=DiscretizedBarrierOption
                ),
            ),
            f"binary_barrier_{name}": (
                functools.partial(BarrierOption, kind, level, 0.0, cash, at_expiry),
                lambda m: AnalyticBinaryBarrierEngine(m.p1),
            ),
        }
    for name, partial_range in (
        ("start", PartialBarrierRange.Start),
        ("end_b1", PartialBarrierRange.EndB1),
        ("end_b2", PartialBarrierRange.EndB2),
    ):
        out[f"partial_time_barrier_{name}"] = (
            functools.partial(
                PartialTimeBarrierOption, BarrierType.DownOut, partial_range, 85.0, 0.0, _in(4), call, eu
            ),
            lambda m: AnalyticPartialTimeBarrierOptionEngine(m.p1),
        )
    knock_out = functools.partial(DoubleBarrierOption, DoubleBarrierType.KnockOut, 75.0, 140.0, 0.0, call, eu)
    more: dict[str, _Case] = {
        "fd_rebate": (
            lambda: BarrierOption(BarrierType.DownOut, 80.0, 3.0, put, eu),
            lambda m: FdBlackScholesRebateEngine(m.p1, 50, 100),
        ),
        "soft_barrier_out": (
            lambda: SoftBarrierOption(BarrierType.DownOut, 75.0, 85.0, call, eu),
            lambda m: AnalyticSoftBarrierEngine(m.p1),
        ),
        "soft_barrier_in": (
            lambda: SoftBarrierOption(BarrierType.DownIn, 75.0, 85.0, call, eu),
            lambda m: AnalyticSoftBarrierEngine(m.p1),
        ),
        "two_asset_barrier": (
            lambda: TwoAssetBarrierOption(BarrierType.DownOut, 80.0, call, eu),
            lambda m: AnalyticTwoAssetBarrierEngine(m.p1, m.p2, SimpleQuote(0.4)),
        ),
        "double_barrier": (knock_out, lambda m: AnalyticDoubleBarrierEngine(m.p1)),
        "suo_wang_double_barrier": (knock_out, lambda m: SuoWangDoubleBarrierEngine(m.p1)),
        "binomial_double_barrier": (
            knock_out,
            lambda m: BinomialDoubleBarrierEngine(m.p1, 100, TreeBuilder.CoxRossRubinstein),
        ),
        "double_barrier_binary_out": (
            lambda: DoubleBarrierOption(DoubleBarrierType.KnockOut, 75.0, 140.0, 0.0, touch, eu),
            lambda m: AnalyticDoubleBarrierBinaryEngine(m.p1),
        ),
        "double_barrier_binary_kiko": (
            lambda: DoubleBarrierOption(DoubleBarrierType.KIKO, 75.0, 140.0, 0.0, touch, am),
            lambda m: AnalyticDoubleBarrierBinaryEngine(m.p1),
        ),
        "perturbative_barrier": (
            lambda: BarrierOption(BarrierType.UpOut, 125.0, 0.0, put, eu),
            lambda m: PerturbativeBarrierOptionEngine(m.p1, 1, False),
        ),
    }
    return out | more


def _asian_cases() -> dict[str, _Case]:
    eu, call = EuropeanExercise(_in(10)), PlainVanillaPayoff(OptionType.Call, 105.0)
    fixings = [_in(i) for i in range(1, 11)]
    geometric = functools.partial(
        DiscreteAveragingAsianOption, AverageType.Geometric, 1.0, 0, fixings, call, eu
    )
    arithmetic = functools.partial(
        DiscreteAveragingAsianOption, AverageType.Arithmetic, 0.0, 0, fixings, call, eu
    )
    average = SimpleQuote(101.0)
    return {
        "continuous_geometric_asian": (
            lambda: ContinuousAveragingAsianOption(AverageType.Geometric, call, eu),
            lambda m: AnalyticContinuousGeometricAveragePriceAsianEngine(m.p1),
        ),
        "discrete_geometric_asian": (
            geometric,
            lambda m: AnalyticDiscreteGeometricAveragePriceAsianEngine(m.p1),
        ),
        "discrete_geometric_strike_asian": (
            geometric,
            lambda m: AnalyticDiscreteGeometricAverageStrikeAsianEngine(m.p1),
        ),
        "choi_asian": (
            lambda: DiscreteAveragingAsianOption(
                AverageType.Arithmetic, 0.0, 0, [_in(3), _in(6), _in(10)], call, eu
            ),
            lambda m: ChoiAsianEngine(m.p1),
        ),
        "turnbull_wakeman_asian": (arithmetic, lambda m: TurnbullWakemanAsianEngine(m.p1)),
        "fd_asian": (arithmetic, lambda m: FdBlackScholesAsianEngine(m.p1, 40, 50, 20)),
        "levy_asian": (
            lambda: ContinuousAveragingAsianOption(AverageType.Arithmetic, call, eu, _TODAY - 30),
            lambda m: ContinuousArithmeticAsianLevyEngine(m.p1, average),
        ),
        "vecer_asian": (
            lambda: ContinuousAveragingAsianOption(AverageType.Arithmetic, call, eu),
            lambda m: ContinuousArithmeticAsianVecerEngine(m.p1, average, _TODAY, 50, 50),
        ),
    }


def _exotic_cases() -> dict[str, _Case]:
    maturity, reset = _in(10), _in(4)
    eu, am, at_reset = EuropeanExercise(maturity), AmericanExercise(_TODAY, maturity), EuropeanExercise(reset)
    call = PlainVanillaPayoff(OptionType.Call, 105.0)
    percent, floating = PercentageStrikePayoff(OptionType.Call, 1.02), FloatingTypePayoff(OptionType.Call)
    rho = SimpleQuote(0.4)
    cliquet = functools.partial(CliquetOption, percent, eu, [_in(3), _in(6)])
    forward = functools.partial(ForwardVanillaOption, 1.05, reset, call, eu)
    calls, puts = [100.0 + 5.0 * i for i in range(9)], [100.0 - 5.0 * i for i in range(9)]
    return {
        "cliquet": (cliquet, lambda m: AnalyticCliquetEngine(m.p1)),
        "performance": (cliquet, lambda m: AnalyticPerformanceEngine(m.p1)),
        "forward": (forward, lambda m: ForwardVanillaEngine(m.p1, AnalyticEuropeanEngine)),
        "forward_performance": (
            forward,
            lambda m: ForwardPerformanceVanillaEngine(m.p1, AnalyticEuropeanEngine),
        ),
        "quanto": (
            lambda: QuantoVanillaOption(call, eu),
            lambda m: QuantoEngine(m.p1, m.q2, m.vol2, rho, OptionArguments(), AnalyticEuropeanEngine),
        ),
        "margrabe_european": (
            lambda: MargrabeOption(1, 1, eu),
            lambda m: AnalyticEuropeanMargrabeEngine(m.p1, m.p2, 0.4),
        ),
        "margrabe_american": (
            lambda: MargrabeOption(1, 1, am),
            lambda m: AnalyticAmericanMargrabeEngine(m.p1, m.p2, 0.4),
        ),
        "simple_chooser": (
            lambda: SimpleChooserOption(reset, 102.0, eu),
            lambda m: AnalyticSimpleChooserEngine(m.p1),
        ),
        "complex_chooser": (
            lambda: ComplexChooserOption(reset, 105.0, 98.0, eu, EuropeanExercise(_in(14))),
            lambda m: AnalyticComplexChooserEngine(m.p1),
        ),
        "compound": (
            lambda: CompoundOption(PlainVanillaPayoff(OptionType.Call, 5.0), at_reset, call, eu),
            lambda m: AnalyticCompoundOptionEngine(m.p1),
        ),
        "holder_extensible": (
            lambda: HolderExtensibleOption(OptionType.Call, 1.0, maturity, 105.0, call, at_reset),
            lambda m: AnalyticHolderExtensibleOptionEngine(m.p1),
        ),
        "writer_extensible": (
            lambda: WriterExtensibleOption(PlainVanillaPayoff(OptionType.Call, 98.0), at_reset, call, eu),
            lambda m: AnalyticWriterExtensibleOptionEngine(m.p1),
        ),
        "two_asset_correlation": (
            lambda: TwoAssetCorrelationOption(OptionType.Call, 100.0, 96.0, eu),
            lambda m: AnalyticTwoAssetCorrelationEngine(m.p1, m.p2, rho),
        ),
        "fixed_lookback": (
            lambda: ContinuousFixedLookbackOption(104.0, call, eu),
            lambda m: AnalyticContinuousFixedLookbackEngine(m.p1),
        ),
        "floating_lookback": (
            lambda: ContinuousFloatingLookbackOption(96.0, floating, eu),
            lambda m: AnalyticContinuousFloatingLookbackEngine(m.p1),
        ),
        "partial_fixed_lookback": (
            lambda: ContinuousPartialFixedLookbackOption(reset, call, eu),
            lambda m: AnalyticContinuousPartialFixedLookbackEngine(m.p1),
        ),
        "partial_floating_lookback": (
            lambda: ContinuousPartialFloatingLookbackOption(96.0, 1.1, reset, floating, eu),
            lambda m: AnalyticContinuousPartialFloatingLookbackEngine(m.p1),
        ),
        "variance_swap": (
            lambda: VarianceSwap(PositionType.Long, 0.04, 50000.0, _TODAY, maturity),
            lambda m: ReplicatingVarianceSwapEngine(m.p1, 5.0, calls, puts),
        ),
    }


def _basket_cases() -> dict[str, _Case]:
    eu, am = EuropeanExercise(_in(10)), AmericanExercise(_TODAY, _in(10))
    call, put = PlainVanillaPayoff(OptionType.Call, 105.0), PlainVanillaPayoff(OptionType.Put, 98.0)
    on_four = PlainVanillaPayoff(OptionType.Call, 4.0)
    rho = 0.4
    matrix = np.array([[1.0, rho], [rho, 1.0]])
    spread = functools.partial(BasketOption, SpreadBasketPayoff(on_four), eu)
    mean = functools.partial(BasketOption, AverageBasketPayoff(call, [0.6, 0.4]), eu)
    order = OperatorSplittingSpreadEngine.Order
    return {
        "kirk": (spread, lambda m: KirkEngine(m.p1, m.p2, rho)),
        "bjerksund_stensland_spread": (spread, lambda m: BjerksundStenslandSpreadEngine(m.p1, m.p2, rho)),
        "operator_splitting_first": (
            spread,
            lambda m: OperatorSplittingSpreadEngine(m.p1, m.p2, rho, order.First),
        ),
        "operator_splitting_second": (
            spread,
            lambda m: OperatorSplittingSpreadEngine(m.p1, m.p2, rho, order.Second),
        ),
        "pearson": (spread, lambda m: PearsonSpreadEngine(m.p1, m.p2, rho)),
        "stulz_min": (lambda: BasketOption(MinBasketPayoff(put), eu), lambda m: StulzEngine(m.p1, m.p2, rho)),
        "fd_2d": (
            lambda: BasketOption(MinBasketPayoff(put), am),
            lambda m: Fd2dBlackScholesVanillaEngine(m.p1, m.p2, rho, 30, 30, 20),
        ),
        "single_factor_basket": (mean, lambda m: SingleFactorBsmBasketEngine([m.p1, m.p2])),
        "choi_basket": (mean, lambda m: ChoiBasketEngine([m.p1, m.p2], matrix, 10.0)),
        "choi_zero_weight": (
            lambda: BasketOption(AverageBasketPayoff(call, [1.0, 0.0]), eu),
            lambda m: ChoiBasketEngine([m.p1, m.p2], matrix, 10.0),
        ),
        "deng_li_zhou_basket": (
            lambda: BasketOption(AverageBasketPayoff(on_four, [1.0, -1.0]), eu),
            lambda m: DengLiZhouBasketEngine([m.p1, m.p2], matrix),
        ),
    }


def _other_finite_difference_cases() -> dict[str, _Case]:
    eu = EuropeanExercise(_MATURITY)

    def option() -> VanillaOption:
        return VanillaOption(PlainVanillaPayoff(OptionType.Call, 105.0), eu)

    cir = CoxIngersollRossProcess(1.2188, 0.02438, 0.0183, 0.0183)
    return {
        "fd_cir": (
            option,
            lambda m: FdCIRVanillaEngine(
                cir, m.p1, 20, 40, 20, 0, 0.00789, FdmSchemeDesc.modified_hundsdorfer()
            ),
        ),
        "fd_cev": (option, lambda m: FdCEVVanillaEngine(100.0, 0.3, 0.9, m.r, 20, 60)),
        "fd_sabr": (option, lambda m: FdSabrVanillaEngine(100.0, 0.3, 0.9, 0.4, -0.3, m.r, 20, 60, 20)),
        "fd_quanto": (
            option,
            lambda m: FdBlackScholesVanillaEngine(
                m.p1,
                50,
                100,
                0,
                FdmSchemeDesc.douglas(),
                quanto_helper=FdmQuantoHelper(m.r, m.q2, m.vol2, 0.3, 95.0),
            ),
        ),
        "fd_local_vol": (
            option,
            lambda m: FdBlackScholesVanillaEngine(m.p1, 50, 100, 0, FdmSchemeDesc.douglas(), True, 0.25),
        ),
    }


def _equity_quanto(m: _Market, growth_only: bool) -> float:
    spot = SimpleQuote(100.0)
    index = EquityIndex("eq", TARGET(), EURCurrency(), m.r, m.p1.dividend_yield(), spot)
    flow = EquityCashFlow(1000.0, index, _in(2), _in(9), _MATURITY, growth_only)
    flow.set_pricer(EquityQuantoCashFlowPricer(m.q2, m.p1.black_volatility(), m.vol2, SimpleQuote(0.4)))
    return flow.amount()


_CASES = (
    _vanilla_cases()
    | _barrier_cases()
    | _asian_cases()
    | _exotic_cases()
    | _basket_cases()
    | _other_finite_difference_cases()
)
_VALUES: dict[str, Callable[[_Market], float]] = {
    "multi_strike_mesher": lambda m: float(
        FdmBlackScholesMultiStrikeMesher(21, m.p1, m.p1.time(_MATURITY), [90.0, 110.0]).locations()[0]
    ),
    "equity_quanto_growth": lambda m: _equity_quanto(m, True),
    "equity_quanto_total": lambda m: _equity_quanto(m, False),
}


@pytest.fixture(autouse=True)
def _evaluation_date() -> Iterator[None]:  # pyright: ignore[reportUnusedFunction]
    settings = ObservableSettings()
    saved = settings.evaluation_date
    settings.evaluation_date = _TODAY
    yield
    settings.evaluation_date = saved


def test_all_cases_of_the_probe() -> None:
    markets = ("", "smile/", "narrow_smile/", "short_rates/", "short_vols/", "tiny_vols/", "zero_vols/")
    every = {market + name for market in markets for name in [*_CASES, *_VALUES]}
    assert every - {"smile/fd_local_vol", "narrow_smile/fd_local_vol"} == set(_REFERENCE)


@pytest.mark.parametrize("name", sorted(n for n in _REFERENCE if n.rpartition("/")[2] in _VALUES))
def test_value_matches_cpp(name: str) -> None:
    market, _, value = name.rpartition("/")
    if "refused" in _REFERENCE[name]:
        with pytest.raises(LibraryException):
            _VALUES[value](_market(market))
    else:
        tolerance.tight(_VALUES[value](_market(market)), _REFERENCE[name]["npv"])


@pytest.mark.parametrize("name", sorted(n for n in _REFERENCE if n.rpartition("/")[2] in _CASES))
def test_engine_matches_cpp(name: str) -> None:
    market, _, option = name.rpartition("/")
    make_instrument, make_engine = _CASES[option]
    expected = _REFERENCE[name]
    instrument = make_instrument()
    if "refused" in expected:
        with pytest.raises(LibraryException):  # noqa: PT012 - some engines refuse when they are built
            instrument.set_pricing_engine(make_engine(_market(market)))
            instrument.npv()
        return
    instrument.set_pricing_engine(make_engine(_market(market)))
    actual = {"npv": instrument.npv}
    if isinstance(instrument, OneAssetOption):
        actual |= {
            "delta": instrument.delta,
            "gamma": instrument.gamma,
            "theta": instrument.theta,
            "vega": instrument.vega,
            "rho": instrument.rho,
            "dividendRho": instrument.dividend_rho,
        }
    for key, value in expected.items():
        if value is None:
            assert not math.isfinite(actual[key]()), f"C++ gives NaN or an infinity for {key}"
        elif option.startswith("fd_") and key in ("gamma", "theta"):
            tolerance.custom(
                actual[key](),
                value,
                abs_tol=1e-14,
                rel_tol=1e-10,
                reason="difference of almost equal values; moves by up to 2.2e-11 in C++ when the inputs change in their last bits",
            )
        else:
            tolerance.tight(actual[key](), value)
