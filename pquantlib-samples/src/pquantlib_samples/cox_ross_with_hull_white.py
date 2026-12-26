"""CoxRossWithHullWhite sample: equity options on an extended binomial tree, and with a stochastic short rate.

The steps of the extended Cox-Ross-Rubinstein tree follow the drift and the volatility of the process at their own times.
The short rate of the second row follows the Hull-White model.

A sample of JQuantLib, ``org.jquantlib.samples.CoxRossWithHullWhite``; C++ has no such example.
"""

from __future__ import annotations

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exercise import AmericanExercise, BermudanExercise, EuropeanExercise
from pquantlib.instruments.vanilla_option import VanillaOption
from pquantlib.models.shortrate.onefactor.hull_white import HullWhite
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.vanilla.analytic_bsm_hull_white_engine import AnalyticBSMHullWhiteEngine
from pquantlib.pricingengines.vanilla.binomial_engine import BinomialVanillaEngine, TreeBuilder
from pquantlib.processes.black_scholes_merton_process import BlackScholesMertonProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.black_constant_vol import BlackConstantVol
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit


def run() -> None:
    settlement_date = Date.from_ymd(17, Month.May, 1998)
    ObservableSettings().evaluation_date = Date.from_ymd(15, Month.May, 1998)
    maturity = Date.from_ymd(17, Month.May, 1999)
    day_counter = Actual365Fixed()
    risk_free_curve = FlatForward.from_rate(settlement_date, 0.06, day_counter)
    process = BlackScholesMertonProcess(
        x0=SimpleQuote(36.0),
        dividend_ts=FlatForward.from_rate(settlement_date, 0.00, day_counter),
        risk_free_ts=risk_free_curve,
        black_vol_ts=BlackConstantVol(
            reference_date=settlement_date, calendar=TARGET(), volatility=0.20, day_counter=day_counter
        ),
    )

    payoff = PlainVanillaPayoff(OptionType.Put, 40.0)
    european_option = VanillaOption(payoff, EuropeanExercise(maturity))
    bermudan_option = VanillaOption(
        payoff, BermudanExercise([settlement_date + Period(3 * i, TimeUnit.Months) for i in range(1, 5)])
    )
    american_option = VanillaOption(payoff, AmericanExercise(settlement_date, maturity))

    print(f"{'Method':>34} {'European':>13} {'Bermudan':>13} {'American':>13}")
    print(" ".join("=" * width for width in (34, 13, 13, 13)))

    options = (european_option, bermudan_option, american_option)
    tree = BinomialVanillaEngine(process, 801, TreeBuilder.ExtendedCoxRossRubinstein)
    for option in options:
        option.set_pricing_engine(tree)
    values = " ".join(f"{option.npv():13.9f}" for option in options)
    print(f"{'Extended Cox-Ross-Rubinstein':>34} {values}")

    # The stock and the short rate are not correlated. There is a formula for the European option only.
    model = HullWhite(risk_free_curve, 0.1, 0.01)
    european_option.set_pricing_engine(AnalyticBSMHullWhiteEngine(0.0, process, model))
    print(f"{'Black-Scholes with Hull-White':>34} {european_option.npv():13.9f} {'N/A':>13} {'N/A':>13}")


if __name__ == "__main__":
    run()
