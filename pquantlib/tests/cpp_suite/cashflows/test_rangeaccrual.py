"""Coupons that accrue while a rate is in a range: with an infinite range, and by lower and upper strike.

# C++ parity: test-suite/rangeaccrual.cpp (v1.44.1).

``CommonVars`` of C++ also builds swaption volatilities, which no case uses.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator

from pquantlib.cashflows.range_accrual import RangeAccrualFloatersCoupon, RangeAccrualPricerByBgm
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.indexes.ibor.euribor import Euribor6M
from pquantlib.math.interpolations.linear import Linear
from pquantlib.termstructures.volatility.flat_smile_section import FlatSmileSection
from pquantlib.termstructures.volatility.interpolated_smile_section import InterpolatedSmileSection
from pquantlib.termstructures.yield_.zero_curve import ZeroCurve
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.frequency import Frequency
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule

from ._range_accrual_std_devs import STD_DEVS_ON_EXPIRY, STD_DEVS_ON_PAYMENT
from ._tools import Checks, set_evaluation_date

_CURVE_DATES = (
    39147, 39148, 39151, 39153, 39159, 39166, 39183, 39294, 39384, 39474, 39567, 39658, 39748, 39839, 39931, 40250,
    40614, 40978, 41344, 41709, 42074, 42441, 42805, 43170, 43535, 43900, 44268, 44632, 44996, 45361, 45727, 46092,
    46459, 46823, 47188, 47553, 47918, 48283, 48650, 49014, 49379, 49744, 50110, 53762, 57415, 61068,
)
_ZERO_RATES = (
    0.02676568527, 0.02676568527, 0.02676333038, 0.02682286201, 0.02682038347, 0.02683030208, 0.02700136766,
    0.02932526033, 0.03085568949, 0.03216370631, 0.03321234116, 0.03404978072, 0.03471117149, 0.03527141916,
    0.03574660393, 0.03691715582, 0.03796468718, 0.03876457629, 0.03942029708, 0.03999925325, 0.04056663618,
    0.04108743922, 0.04156156761, 0.0419979179, 0.04239486483, 0.04273799032, 0.04305531203, 0.04336417578,
    0.04364017665, 0.04388153459, 0.04408005012, 0.04424764425, 0.04437504759, 0.04447696334, 0.04456212318,
    0.04464090072, 0.0447068707, 0.04475921774, 0.04477418345, 0.04477880755, 0.04476692489, 0.04473779454,
    0.04468646066, 0.04430951558, 0.04363922313, 0.04363601992,
)


class _CommonVars:
    infinite_lower_strike = 1.0e-9
    infinite_upper_strike = 1.0
    start_date = Date(42800)
    end_date = Date(42984)

    def __init__(self) -> None:
        set_evaluation_date(Date(39147))
        self.curve = ZeroCurve([Date(serial) for serial in _CURVE_DATES], list(_ZERO_RATES), Actual365Fixed())
        self.index = Euribor6M(self.curve)
        self.observation_schedule = Schedule.from_rule(
            self.start_date,
            self.end_date,
            Period.from_frequency(Frequency.Daily),
            TARGET(),
            BusinessDayConvention.ModifiedFollowing,
            BusinessDayConvention.ModifiedFollowing,
            DateGeneration.Forward,
            end_of_month=False,
        )

    def pricers(self) -> Iterator[tuple[RangeAccrualPricerByBgm, str]]:
        day_counter = self.index.day_counter()
        flat_expiry, flat_payment = (
            FlatSmileSection(exercise_date=date, volatility=0.1, day_counter=day_counter)
            for date in (self.start_date, self.end_date)
        )
        strikes = [0.003 + i / 1000.0 for i in range(1000)]
        smile_expiry, smile_payment = (
            InterpolatedSmileSection(
                exercise_date=date,
                strikes=strikes,
                std_devs=std_devs,
                atm_level=0.0,
                day_counter=day_counter,
                interpolator=Linear().interpolate,
            )
            for date, std_devs in ((self.start_date, STD_DEVS_ON_EXPIRY), (self.end_date, STD_DEVS_ON_PAYMENT))
        )
        for name, on_expiry, on_payment in (
            ("flat smile", flat_expiry, flat_payment),
            ("interpolated smile", smile_expiry, smile_payment),
        ):
            for by_call_spread in (True, False):
                pricer = RangeAccrualPricerByBgm(1.0, on_expiry, on_payment, True, by_call_spread)
                yield pricer, f"{name}, {'by call spread' if by_call_spread else 'analytic'},"

    def coupon(self, lower_strike: float, upper_strike: float) -> RangeAccrualFloatersCoupon:
        return RangeAccrualFloatersCoupon(
            self.end_date,
            1.0,
            self.index,
            self.start_date,
            self.end_date,
            2,
            self.index.day_counter(),
            1.0,
            0.0,
            self.start_date,
            self.end_date,
            self.observation_schedule,
            lower_strike,
            upper_strike,
        )


def test_infinite_range() -> None:
    common = _CommonVars()
    coupon = common.coupon(common.infinite_lower_strike, common.infinite_upper_strike)
    checks = Checks()
    for pricer, name in common.pricers():
        coupon.set_pricer(pricer)
        checks.close(coupon.rate(), common.index.fixing(coupon.fixing_date()), 2.0e-8, name, "rate")
    checks.done()


def _prices(
    common: _CommonVars, pricer: RangeAccrualPricerByBgm, coupon_of: Callable[[int], RangeAccrualFloatersCoupon], n: int
) -> list[float]:
    prices: list[float] = []
    for k in range(1, n):
        coupon = coupon_of(k)
        coupon.set_pricer(pricer)
        prices.append(coupon.price(common.curve))
    return prices


def test_price_monotonicity_with_respect_to_lower_strike() -> None:
    common = _CommonVars()
    checks = Checks()
    for pricer, name in common.pricers():
        prices = _prices(
            common, pricer, lambda k: common.coupon(0.005 + k * 0.001, common.infinite_upper_strike), 100
        )
        for k, (previous, price) in enumerate(zip([100.0, *prices], prices, strict=False), start=1):
            checks.that(previous > price, name, "lower strike", 0.005 + k * 0.001, "price", price, "after", previous)
    checks.done()


def test_price_monotonicity_with_respect_to_upper_strike() -> None:
    common = _CommonVars()
    checks = Checks()
    for pricer, name in common.pricers():
        prices = _prices(common, pricer, lambda k: common.coupon(0.004, 0.006 + k * 0.001), 95)
        for k, (previous, price) in enumerate(zip([0.0, *prices], prices, strict=False), start=1):
            checks.that(previous <= price, name, "upper strike", 0.006 + k * 0.001, "price", price, "after", previous)
    checks.done()
