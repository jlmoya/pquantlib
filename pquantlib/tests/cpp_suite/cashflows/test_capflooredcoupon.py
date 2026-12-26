"""Legs with caps and floors against the plain leg and a cap, floor or collar.

# C++ parity: test-suite/capflooredcoupon.cpp (v1.44.1).
"""

from __future__ import annotations

from pquantlib.cashflows.cash_flow import CashFlow
from pquantlib.cashflows.coupon_pricer import BlackIborCouponPricer, set_coupon_pricer
from pquantlib.cashflows.fixed_rate_coupon import FixedRateLeg
from pquantlib.cashflows.ibor_coupon import IborLeg
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.actual_actual import ActualActual, Convention
from pquantlib.daycounters.thirty_360 import Convention as Thirty360Convention
from pquantlib.daycounters.thirty_360 import Thirty360
from pquantlib.indexes.ibor.euribor import Euribor1Y
from pquantlib.instruments.cap_floor import Cap, CapFloor, Collar, Floor
from pquantlib.instruments.swap import Swap
from pquantlib.pricingengines.capfloor.black_capfloor_engine import BlackCapFloorEngine
from pquantlib.pricingengines.swap.discounting_swap_engine import DiscountingSwapEngine
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.optionlet.constant_optionlet_vol import ConstantOptionletVolatility
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.frequency import Frequency
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit

from ..utilities import flat_rate
from ._tools import Checks, evaluation_date, set_evaluation_date

_MODIFIED = BusinessDayConvention.ModifiedFollowing


class _CommonVars:
    length = 20
    volatility = 0.20
    nominals = [100.0] * length

    def __init__(self) -> None:
        self.calendar = Euribor1Y().fixing_calendar()
        today = self.calendar.adjust(evaluation_date())
        set_evaluation_date(today)
        self.start_date = self.calendar.advance(today, 2, TimeUnit.Days)
        self.curve = flat_rate(0.05, ActualActual(Convention.ISDA), self.start_date)
        self.index = Euribor1Y(self.curve)
        self.fixed_leg = (
            FixedRateLeg(self._schedule())
            .with_notionals(self.nominals)
            .with_coupon_rates([0.0] * self.length, Thirty360(Thirty360Convention.BondBasis))
            .build()
        )

    def _schedule(self) -> Schedule:
        end_date = self.calendar.advance(self.start_date, self.length, TimeUnit.Years, _MODIFIED)
        return Schedule.from_rule(
            self.start_date,
            end_date,
            Period.from_frequency(Frequency.Annual),
            self.calendar,
            _MODIFIED,
            _MODIFIED,
            DateGeneration.Forward,
            end_of_month=False,
        )

    def _ibor_leg(self, gearing: float, spread: float) -> IborLeg:
        return (
            IborLeg(self._schedule(), self.index)
            .with_notionals(self.nominals)
            .with_payment_day_counter(self.index.day_counter())
            .with_payment_adjustment(_MODIFIED)
            .with_fixing_days(2)
            .with_gearings([gearing] * self.length)
            .with_spreads([spread] * self.length)
        )

    def floating_leg(self, gearing: float = 1.0, spread: float = 0.0) -> list[CashFlow]:
        return self._ibor_leg(gearing, spread).build()

    def cap_floored_leg(
        self, cap: float | None, floor: float | None, gearing: float = 1.0, spread: float = 0.0
    ) -> list[CashFlow]:
        volatility = ConstantOptionletVolatility(
            settlement_days=0,
            calendar=self.calendar,
            business_day_convention=BusinessDayConvention.Following,
            volatility=self.volatility,
            day_counter=Actual365Fixed(),
        )
        caps = [] if cap is None else [cap] * self.length
        floors = [] if floor is None else [floor] * self.length
        leg = self._ibor_leg(gearing, spread).with_caps(caps).with_floors(floors).build()
        set_coupon_pricer(leg, BlackIborCouponPricer(volatility))
        return leg

    def swap_value(self, leg: list[CashFlow]) -> float:
        """The value of a swap of the leg against a fixed leg with a zero rate."""
        swap = Swap.from_legs(self.fixed_leg, leg)
        swap.set_pricing_engine(DiscountingSwapEngine(self.curve))
        return swap.npv()

    def option_value(self, option: CapFloor) -> float:
        option.set_pricing_engine(BlackCapFloorEngine(self.curve, SimpleQuote(self.volatility)))
        return option.npv()


def test_large_rates() -> None:
    """With a cap at 100 and a floor at zero the leg is worth (about) as much as without them."""
    common = _CommonVars()
    checks = Checks()
    collared = common.swap_value(common.cap_floored_leg(100.0, 0.0))
    checks.close(collared, common.swap_value(common.floating_leg()), 1e-10, "collared leg")
    checks.done()


def test_decomposition() -> None:
    """The capped rate is a*L+b less a call on it, the floored rate is a*L+b and a put, the collared rate both.

    With a < 0 these are a put and a call on L with the strike (X-b)/a.
    """
    common = _CommonVars()
    tolerance = 1e-12
    cap, floor = 0.10, 0.05
    checks = Checks()

    for gearing, spread in ((1.0, 0.0), (0.5, 0.002)):
        context = (f"with gearing {gearing}, spread {spread}",)
        leg = common.floating_leg(gearing, spread)
        vanilla = common.swap_value(leg)
        capped = common.swap_value(common.cap_floored_leg(cap, None, gearing, spread))
        expected = vanilla - common.option_value(Cap(leg, [cap]))
        checks.close(capped, expected, tolerance, "capped leg", *context)
        floored = common.swap_value(common.cap_floored_leg(None, floor, gearing, spread))
        expected = vanilla + common.option_value(Floor(leg, [floor]))
        checks.close(floored, expected, tolerance, "floored leg", *context)
        collared = common.swap_value(common.cap_floored_leg(cap, floor, gearing, spread))
        expected = vanilla - common.option_value(Collar(leg, [cap], [floor]))
        checks.close(collared, expected, tolerance, "collared leg", *context)

    gearing, spread = -1.5, 0.12
    context = (f"with gearing {gearing}, spread {spread}",)
    plain_leg = common.floating_leg()
    eff_cap, eff_floor = (cap - spread) / gearing, (floor - spread) / gearing
    vanilla = common.swap_value(common.floating_leg(gearing, spread))
    capped = common.swap_value(common.cap_floored_leg(cap, None, gearing, spread))
    expected = vanilla + gearing * common.option_value(Floor(plain_leg, [eff_cap]))
    checks.close(capped, expected, tolerance, "capped leg", *context)
    floored = common.swap_value(common.cap_floored_leg(None, floor, gearing, spread))
    expected = vanilla - gearing * common.option_value(Cap(plain_leg, [eff_floor]))
    checks.close(floored, expected, tolerance, "floored leg", *context)
    collared = common.swap_value(common.cap_floored_leg(cap, floor, gearing, spread))
    expected = vanilla - gearing * common.option_value(Collar(plain_leg, [eff_floor], [eff_cap]))
    checks.close(collared, expected, tolerance, "collared leg", *context)
    checks.done()
