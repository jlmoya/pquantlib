"""EquityOptions sample: a European, a Bermudan and an American put, with every method that can price them.

# C++ parity: Examples/EquityOption/EquityOption.cpp (v1.44.1).
"""

from __future__ import annotations

from typing import Final

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exercise import AmericanExercise, BermudanExercise, EuropeanExercise
from pquantlib.instruments.vanilla_option import VanillaOption
from pquantlib.math.randomnumbers.rng_traits import LowDiscrepancy
from pquantlib.models.equity.bates_model import BatesModel
from pquantlib.models.equity.heston_model import HestonModel
from pquantlib.models.shortrate.onefactor.vasicek import Vasicek
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.pricing_engine import PricingEngine
from pquantlib.pricingengines.vanilla.analytic_european_engine import AnalyticEuropeanEngine
from pquantlib.pricingengines.vanilla.analytic_european_vasicek_engine import AnalyticBlackVasicekEngine
from pquantlib.pricingengines.vanilla.analytic_heston_engine import AnalyticHestonEngine
from pquantlib.pricingengines.vanilla.barone_adesi_whaley_engine import BaroneAdesiWhaleyApproximationEngine
from pquantlib.pricingengines.vanilla.bates_engine import BatesEngine
from pquantlib.pricingengines.vanilla.binomial_engine import BinomialVanillaEngine, TreeBuilder
from pquantlib.pricingengines.vanilla.bjerksund_stensland_engine import BjerksundStenslandApproximationEngine
from pquantlib.pricingengines.vanilla.fd_black_scholes_vanilla_engine import FdBlackScholesVanillaEngine
from pquantlib.pricingengines.vanilla.integral_engine import IntegralEngine
from pquantlib.pricingengines.vanilla.mc_american_engine import MakeMCAmericanEngine
from pquantlib.pricingengines.vanilla.mc_european_engine import MakeMCEuropeanEngine
from pquantlib.pricingengines.vanilla.qd_fp_american_engine import QdFpAmericanEngine
from pquantlib.processes.bates_process import BatesProcess
from pquantlib.processes.black_scholes_merton_process import BlackScholesMertonProcess
from pquantlib.processes.heston_process import HestonProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.black_constant_vol import BlackConstantVol
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit
from pquantlib.utilities.data_formatters import rate

_TREES: Final = (
    ("Binomial Jarrow-Rudd", TreeBuilder.JarrowRudd),
    ("Binomial Cox-Ross-Rubinstein", TreeBuilder.CoxRossRubinstein),
    ("Additive equiprobabilities", TreeBuilder.AdditiveEQPBinomialTree),
    ("Binomial Trigeorgis", TreeBuilder.Trigeorgis),
    ("Binomial Tian", TreeBuilder.Tian),
    ("Binomial Leisen-Reimer", TreeBuilder.LeisenReimer),
    ("Binomial Joshi", TreeBuilder.Joshi4),
)


def _row(method: str, european: str, bermudan: str, american: str) -> None:
    print(f"{method:<35}{european:<14}{bermudan:<14}{american:<14}")


def _value(option: VanillaOption, engine: PricingEngine) -> str:
    option.set_pricing_engine(engine)
    return f"{option.npv():.6f}"


def _stochastic_volatility_engines(
    spot: SimpleQuote, risk_free_curve: FlatForward, dividend_curve: FlatForward, variance: float
) -> tuple[AnalyticHestonEngine, BatesEngine]:
    """The variance hardly moves and there are nearly no jumps: the values are close to that of Black-Scholes."""
    heston = HestonProcess(
        risk_free_rate=risk_free_curve,
        dividend_yield=dividend_curve,
        s0=spot,
        v0=variance,
        kappa=1.0,
        theta=variance,
        sigma=0.001,
        rho=0.0,
    )
    bates = BatesProcess(
        risk_free_rate=risk_free_curve,
        dividend_yield=dividend_curve,
        s0=spot,
        v0=variance,
        kappa=1.0,
        theta=variance,
        sigma=0.001,
        rho=0.0,
        lambda_=1e-14,
        nu=1e-14,
        delta=1e-14,
    )
    return AnalyticHestonEngine(HestonModel(heston)), BatesEngine(BatesModel(bates))


def run() -> None:
    print()
    calendar = TARGET()
    settlement_date = Date.from_ymd(17, Month.May, 1998)
    ObservableSettings().evaluation_date = Date.from_ymd(15, Month.May, 1998)

    option_type = OptionType.Put
    underlying = 36.0
    strike = 40.0
    dividend_yield = 0.00
    risk_free_rate = 0.06
    volatility = 0.20
    maturity = Date.from_ymd(17, Month.May, 1999)
    day_counter = Actual365Fixed()

    for line in (
        f"Option type = {option_type}",
        f"Maturity = {maturity}",
        f"Underlying price = {underlying:g}",
        f"Strike = {strike:g}",
        f"Risk-free interest rate = {rate(risk_free_rate)}",
        f"Dividend yield = {rate(dividend_yield)}",
        f"Volatility = {rate(volatility)}",
        "",
        "",
    ):
        print(line)
    _row("Method", "European", "Bermudan", "American")

    quote = SimpleQuote(underlying)
    risk_free_curve = FlatForward.from_rate(settlement_date, risk_free_rate, day_counter)
    dividend_curve = FlatForward.from_rate(settlement_date, dividend_yield, day_counter)
    process = BlackScholesMertonProcess(
        x0=quote,
        dividend_ts=dividend_curve,
        risk_free_ts=risk_free_curve,
        black_vol_ts=BlackConstantVol(
            reference_date=settlement_date, calendar=calendar, volatility=volatility, day_counter=day_counter
        ),
    )

    payoff = PlainVanillaPayoff(option_type, strike)
    european_option = VanillaOption(payoff, EuropeanExercise(maturity))
    bermudan_option = VanillaOption(
        payoff, BermudanExercise([settlement_date + Period(3 * i, TimeUnit.Months) for i in range(1, 5)])
    )
    american_option = VanillaOption(payoff, AmericanExercise(settlement_date, maturity))

    def european(method: str, engine: PricingEngine) -> None:
        _row(method, _value(european_option, engine), "N/A", "N/A")

    def american(method: str, engine: PricingEngine) -> None:
        _row(method, "N/A", "N/A", _value(american_option, engine))

    def each(method: str, engine: PricingEngine) -> None:
        _row(method, *(_value(option, engine) for option in (european_option, bermudan_option, american_option)))

    european("Black-Scholes", AnalyticEuropeanEngine(process))
    vasicek = Vasicek(risk_free_rate, 0.3, 0.3, 0.15, 0.0)
    european("Black Vasicek Model", AnalyticBlackVasicekEngine(process, vasicek, 0.5))

    heston, bates = _stochastic_volatility_engines(quote, risk_free_curve, dividend_curve, volatility * volatility)
    european("Heston semi-analytic", heston)
    european("Bates semi-analytic", bates)

    american("Barone-Adesi/Whaley", BaroneAdesiWhaleyApproximationEngine(process))
    american("Bjerksund/Stensland", BjerksundStenslandApproximationEngine(process))
    american("QD+ fixed-point (fast)", QdFpAmericanEngine(process, QdFpAmericanEngine.fast_scheme()))
    american("QD+ fixed-point (accurate)", QdFpAmericanEngine(process, QdFpAmericanEngine.accurate_scheme()))
    american(
        "QD+ fixed-point (high precision)",
        QdFpAmericanEngine(process, QdFpAmericanEngine.high_precision_scheme()),
    )

    european("Integral", IntegralEngine(process))

    time_steps = 801
    each("Finite differences", FdBlackScholesVanillaEngine(process, time_steps, time_steps - 1))
    for method, tree in _TREES:
        each(method, BinomialVanillaEngine(process, time_steps, tree))

    seed = 42
    european(
        "MC (crude)",
        MakeMCEuropeanEngine(process).with_steps(1).with_absolute_tolerance(0.02).with_seed(seed).engine(),
    )
    european(
        "QMC (Sobol)",
        MakeMCEuropeanEngine(process, LowDiscrepancy).with_steps(1).with_samples(32768).engine(),
    )
    american(
        "MC (Longstaff Schwartz)",
        MakeMCAmericanEngine(process)
        .with_steps(100)
        .with_antithetic_variate()
        .with_calibration_samples(4096)
        .with_absolute_tolerance(0.02)
        .with_seed(seed)
        .engine(),
    )


if __name__ == "__main__":
    run()
