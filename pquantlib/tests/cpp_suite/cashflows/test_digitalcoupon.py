"""Digital coupons, whose options are replicated, against closed formulas and limits.

# C++ parity: test-suite/digitalcoupon.cpp (v1.44.1).
"""

from __future__ import annotations

import math
from collections.abc import Iterator

from pquantlib.cashflows.coupon_pricer import BlackIborCouponPricer
from pquantlib.cashflows.digital_coupon import DigitalCoupon
from pquantlib.cashflows.floating_rate_coupon import FloatingRateCoupon
from pquantlib.cashflows.ibor_coupon import IborCoupon
from pquantlib.cashflows.replication import DigitalReplication, Replication
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exercise import EuropeanExercise
from pquantlib.indexes.ibor.euribor import Euribor6M
from pquantlib.instruments.vanilla_option import VanillaOption
from pquantlib.math.distributions.cumulative_normal_distribution import CumulativeNormalDistribution
from pquantlib.payoffs import AssetOrNothingPayoff, CashOrNothingPayoff, OptionType, StrikedTypePayoff
from pquantlib.position import PositionType
from pquantlib.pricingengines.black_formula import black_formula_cash_itm_probability
from pquantlib.pricingengines.vanilla.analytic_european_engine import AnalyticEuropeanEngine
from pquantlib.processes.black_scholes_merton_process import BlackScholesMertonProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.optionlet.constant_optionlet_vol import ConstantOptionletVolatility
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.time_unit import TimeUnit

from ..utilities import flat_rate, flat_vol
from ._tools import Checks, evaluation_date, set_evaluation_date, years

_VOLATILITIES = (0.05, 0.15, 0.30)
_STRIKES = (0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07)
_LONG, _SHORT = PositionType.Long, PositionType.Short

# strike, position, and what the option pays: None for the rate of the coupon
type _Option = tuple[float, PositionType, float | None]


class _CommonVars:
    nominal = 1000000.0
    option_tolerance = 1.0e-04
    black_tolerance = 1e-10

    def __init__(self) -> None:
        self.calendar = Euribor6M().fixing_calendar()
        self.today = self.calendar.adjust(evaluation_date())
        set_evaluation_date(self.today)
        self.settlement = self.calendar.advance(self.today, 2, TimeUnit.Days)
        self.curve = flat_rate(0.05, Actual365Fixed(), self.settlement)
        self.index = Euribor6M(self.curve)

    def pricer(self, volatility: float) -> BlackIborCouponPricer:
        return BlackIborCouponPricer(self.volatility(volatility))

    def volatility(self, volatility: float) -> ConstantOptionletVolatility:
        return ConstantOptionletVolatility(
            reference_date=self.today,
            calendar=self.calendar,
            business_day_convention=BusinessDayConvention.Following,
            volatility=volatility,
            day_counter=Actual360(),
        )

    def underlying(self, k: int, gearing: float = 1.0, spread: float = 0.0) -> IborCoupon:
        """A coupon over the year after k+1 years."""
        start = self.calendar.advance_period(self.settlement, years(k + 1))
        end = self.calendar.advance_period(self.settlement, years(k + 2))
        return IborCoupon(end, self.nominal, start, end, 2, self.index, gearing, spread)

    def value_of_rate(self, underlying: FloatingRateCoupon) -> float:
        """The value today of a rate of one that is paid with the coupon."""
        return self.nominal * underlying.accrual_period() * self.curve.discount(underlying.date())

    def vanilla_option_value(
        self, payoff: StrikedTypePayoff, underlying: FloatingRateCoupon, forward: float, volatility: float
    ) -> float:
        """The option on the forward rate as a vanilla option, which is paid with the coupon."""
        exercise_date = underlying.fixing_date()
        discount_at_fixing = self.curve.discount(exercise_date)
        process = BlackScholesMertonProcess(
            x0=SimpleQuote(forward * discount_at_fixing),
            dividend_ts=flat_rate(0.0, Actual360(), self.today),
            risk_free_ts=self.curve,
            black_vol_ts=flat_vol(volatility, Actual360(), self.today),
        )
        option = VanillaOption(payoff, EuropeanExercise(exercise_date))
        option.set_pricing_engine(AnalyticEuropeanEngine(process))
        return self.value_of_rate(underlying) * option.npv() / discount_at_fixing


def _digital(
    underlying: FloatingRateCoupon,
    pricer: BlackIborCouponPricer,
    *,
    call: _Option | None = None,
    put: _Option | None = None,
    replication: DigitalReplication | None = None,
) -> DigitalCoupon:
    call_strike, call_position, call_payoff = call or (None, _LONG, None)
    put_strike, put_position, put_payoff = put or (None, _LONG, None)
    coupon = DigitalCoupon(
        underlying, call_strike, call_position, False, call_payoff, put_strike, put_position, False, put_payoff,
        replication,
    )
    coupon.set_pricer(pricer)
    return coupon


def test_asset_or_nothing() -> None:
    """Options that pay the rate against the Cox-Rubinstein formula and against a vanilla option.

    The call pays (aL+b) Heaviside(aL+b-X) = a Max[L-X'] + (b+aX') Heaviside(L-X') and is worth a F N(d1') + b N(d2').
    The put pays (aL+b) Heaviside(X-aL-b) = -a Max[X-L'] + (b+aX') Heaviside(X'-L) and is worth
    a F N(-d1') + b N(-d2'), with d1' = ln(F/X')/stdDev + 0.5*stdDev.
    """
    common = _CommonVars()
    # low, in order to compare the option values with those of Black's formula
    replication = DigitalReplication(Replication.Central, 1e-7)
    phi = CumulativeNormalDistribution()
    checks = Checks()
    k = 9
    for vol in _VOLATILITIES:
        pricer, volatility = common.pricer(vol), common.volatility(vol)
        for strike in _STRIKES:
            for gearing, spread in ((1.0, 0.0), (2.8, 0.005)):
                underlying = common.underlying(k, gearing, spread)
                capped = _digital(underlying, pricer, call=(strike, _SHORT, None), replication=replication)
                floored = _digital(underlying, pricer, put=(strike, _LONG, None), replication=replication)

                value_of_rate = common.value_of_rate(underlying)
                forward = underlying.rate()
                eff_fwd, eff_strike = (forward - spread) / gearing, (strike - spread) / gearing
                std_dev = math.sqrt(volatility.black_variance(underlying.fixing_date(), eff_strike))
                d1 = math.log(eff_fwd / eff_strike) / std_dev + 0.5 * std_dev
                d2 = d1 - std_dev
                for option_type, sign, rate in (
                    (OptionType.Call, 1.0, capped.call_option_rate()),
                    (OptionType.Put, -1.0, floored.put_option_rate()),
                ):
                    context = (option_type.name, "volatility", vol, "strike", strike, "gearing", gearing)
                    expected = (gearing * eff_fwd * phi(sign * d1) + spread * phi(sign * d2)) * value_of_rate
                    checks.close(rate * value_of_rate, expected, common.option_tolerance, "replication:", *context)
                    if spread == 0.0:
                        payoff = AssetOrNothingPayoff(option_type, eff_strike)
                        vanilla = common.vanilla_option_value(payoff, underlying, eff_fwd, vol)
                        vanilla *= gearing * forward / eff_fwd
                        checks.close(vanilla, expected, common.black_tolerance, "vanilla option:", *context)
    checks.done()


def test_asset_or_nothing_deep_in_the_money() -> None:
    common = _CommonVars()
    pricer = common.pricer(0.0001)
    checks = Checks()
    for k in range(10):
        underlying = common.underlying(k)
        capped = _digital(underlying, pricer, call=(0.001, _SHORT, None))
        value_of_rate = common.value_of_rate(underlying)
        option_price = underlying.price(common.curve)
        checks.close(capped.price(common.curve), 0.0, 1e-08, "coupon without the call,", k + 1, "years")
        checks.close(capped.call_option_rate() * value_of_rate, option_price, 1e-08, "call,", k + 1, "years")

        floored = _digital(underlying, pricer, put=(0.99, _LONG, None))
        option_price = underlying.price(common.curve)
        price = underlying.price(common.curve) + option_price
        checks.close(floored.price(common.curve), price, 2.5e-06, "coupon with the put,", k + 1, "years")
        checks.close(floored.put_option_rate() * value_of_rate, option_price, 2.5e-06, "put,", k + 1, "years")
    checks.done()


def test_asset_or_nothing_deep_out_the_money() -> None:
    common = _CommonVars()
    pricer = common.pricer(0.0001)
    checks = Checks()
    for k in range(10):
        underlying = common.underlying(k)
        capped = _digital(underlying, pricer, call=(0.99, _SHORT, None))
        value_of_rate = common.value_of_rate(underlying)
        price = underlying.price(common.curve)
        checks.close(capped.price(common.curve), price, 1e-10, "coupon without the call,", k + 1, "years")
        checks.close(capped.call_option_rate() * value_of_rate, 0.0, 1e-08, "call,", k + 1, "years")

        floored = _digital(underlying, pricer, put=(0.01, _LONG, None))
        price = underlying.price(common.curve)
        checks.close(floored.price(common.curve), price, 1e-08, "coupon with the put,", k + 1, "years")
        checks.close(floored.put_option_rate() * value_of_rate, 0.0, 1e-08, "put,", k + 1, "years")
    checks.done()


def test_cash_or_nothing() -> None:
    """Options that pay a fixed rate R against the Reiner-Rubinstein formula and against a vanilla option.

    The call pays R Heaviside(aL+b-X) and is worth R N(d2'), the put pays R Heaviside(X-aL-b) and is worth R N(-d2'),
    with d2' = ln(F/X')/stdDev - 0.5*stdDev.
    """
    common = _CommonVars()
    gearing, spread, cash_rate = 3.0, -0.0002, 0.01
    # very low, in order to compare the option values with those of Black's formula
    replication = DigitalReplication(Replication.Central, 1e-08)
    checks = Checks()
    for vol in _VOLATILITIES:
        pricer, volatility = common.pricer(vol), common.volatility(vol)
        for strike in _STRIKES:
            for k in range(10):
                underlying = common.underlying(k, gearing, spread)
                capped = _digital(underlying, pricer, call=(strike, _SHORT, cash_rate), replication=replication)
                floored = _digital(underlying, pricer, put=(strike, _LONG, cash_rate), replication=replication)

                value_of_rate = common.value_of_rate(underlying)
                eff_fwd, eff_strike = (underlying.rate() - spread) / gearing, (strike - spread) / gearing
                std_dev = math.sqrt(volatility.black_variance(underlying.fixing_date(), eff_strike))
                for option_type, rate in (
                    (OptionType.Call, capped.call_option_rate()),
                    (OptionType.Put, floored.put_option_rate()),
                ):
                    context = (option_type.name, "volatility", vol, "strike", strike, k + 1, "years")
                    itm = black_formula_cash_itm_probability(option_type, eff_strike, eff_fwd, std_dev)
                    expected = itm * value_of_rate * cash_rate
                    checks.close(rate * value_of_rate, expected, common.option_tolerance, "replication:", *context)
                    payoff = CashOrNothingPayoff(option_type, eff_strike, cash_rate)
                    vanilla = common.vanilla_option_value(payoff, underlying, eff_fwd, vol)
                    checks.close(vanilla, expected, common.black_tolerance, "vanilla option:", *context)
    checks.done()


def test_cash_or_nothing_deep_in_the_money() -> None:
    common = _CommonVars()
    pricer = common.pricer(0.0001)
    cash_rate = 0.01
    checks = Checks()
    for k in range(10):
        underlying = common.underlying(k)
        capped = _digital(underlying, pricer, call=(0.001, _SHORT, cash_rate))
        value_of_rate = common.value_of_rate(underlying)
        option_price = cash_rate * value_of_rate
        price = underlying.price(common.curve) - option_price
        checks.close(capped.price(common.curve), price, 1e-07, "coupon without the call,", k + 1, "years")
        checks.close(capped.call_option_rate() * value_of_rate, option_price, 1e-07, "call,", k + 1, "years")

        floored = _digital(underlying, pricer, put=(0.99, _LONG, cash_rate))
        price = underlying.price(common.curve) + option_price
        checks.close(floored.price(common.curve), price, 1e-07, "coupon with the put,", k + 1, "years")
        checks.close(floored.put_option_rate() * value_of_rate, option_price, 1e-07, "put,", k + 1, "years")
    checks.done()


def test_cash_or_nothing_deep_out_the_money() -> None:
    common = _CommonVars()
    pricer = common.pricer(0.0001)
    cash_rate = 0.01
    checks = Checks()
    for k in range(10):
        underlying = common.underlying(k)
        capped = _digital(underlying, pricer, call=(0.99, _SHORT, cash_rate))
        value_of_rate = common.value_of_rate(underlying)
        price = underlying.price(common.curve)
        checks.close(capped.price(common.curve), price, 1e-10, "coupon without the call,", k + 1, "years")
        checks.close(capped.call_option_rate() * value_of_rate, 0.0, 1e-10, "call,", k + 1, "years")

        floored = _digital(underlying, pricer, put=(0.01, _LONG, cash_rate))
        price = underlying.price(common.curve)
        checks.close(floored.price(common.curve), price, 1e-09, "coupon with the put,", k + 1, "years")
        checks.close(floored.put_option_rate() * value_of_rate, 0.0, 1e-10, "put,", k + 1, "years")
    checks.done()


def _cases(common: _CommonVars) -> Iterator[tuple[IborCoupon, BlackIborCouponPricer, float, tuple[object, ...]]]:
    """A coupon, its pricer and a strike for each volatility, strike and exercise."""
    for vol in _VOLATILITIES:
        pricer = common.pricer(vol)
        for strike in _STRIKES:
            for k in range(10):
                yield common.underlying(k), pricer, strike, ("volatility", vol, "strike", strike, k + 1, "years")


def test_call_put_parity() -> None:
    common = _CommonVars()
    curve = common.curve
    cash_rate = 0.01
    checks = Checks()
    for underlying, pricer, strike, context in _cases(common):
        with_call = _digital(underlying, pricer, call=(strike, _LONG, cash_rate))
        without_put = _digital(underlying, pricer, put=(strike, _SHORT, cash_rate))
        value_of_rate = common.value_of_rate(underlying)
        price = with_call.price(curve) - without_put.price(curve)
        checks.close(price, value_of_rate * cash_rate, 1.0e-08, "cash or nothing,", *context)

        with_call = _digital(underlying, pricer, call=(strike, _LONG, None))
        without_put = _digital(underlying, pricer, put=(strike, _SHORT, None))
        price = with_call.price(curve) - without_put.price(curve)
        checks.close(price, value_of_rate * underlying.rate(), 1.0e-07, "asset or nothing,", *context)
    checks.done()


def test_replication_type() -> None:
    """Sub-replication is worth no more than central replication, and that no more than super-replication."""
    common = _CommonVars()
    replications = [DigitalReplication(t, 1e-04) for t in (Replication.Sub, Replication.Central, Replication.Super)]
    cash_rate, tolerance = 0.005, 1.0e-09
    checks = Checks()
    for underlying, pricer, strike, context in _cases(common):
        for position in (_LONG, _SHORT):
            option = (strike, position, cash_rate)
            for name, coupons in (
                ("call", [_digital(underlying, pricer, call=option, replication=r) for r in replications]),
                ("put", [_digital(underlying, pricer, put=option, replication=r) for r in replications]),
            ):
                sub, central, over = (coupon.price(common.curve) for coupon in coupons)
                in_order = sub - central <= tolerance and central - over <= tolerance
                checks.that(in_order, position.name, name, *context, "sub, central, super:", sub, central, over)
    checks.done()
