"""What cms.cpp and cms_normal.cpp share: the coupons and the comparisons, on a market of either file."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from pquantlib.cashflows.capped_floored_coupon import CappedFlooredCmsCoupon
from pquantlib.cashflows.cms_coupon_pricer import CmsCouponPricer
from pquantlib.cashflows.coupon_pricer import set_coupon_pricer
from pquantlib.indexes.ibor.euribor import Euribor6M
from pquantlib.indexes.swap_index import SwapIndex
from pquantlib.instruments.make_cms import MakeCms
from pquantlib.termstructures.volatility.swaption.swaption_volatility_structure import (
    SwaptionVolatilityStructure,
)
from pquantlib.termstructures.yield_term_structure import YieldTermStructure
from pquantlib.time.period import Period

from ._tools import Checks, days, years

_AT_SPOT = days(0)


@dataclass
class PricerPair:
    """A pricer that integrates, and the analytic one for the same model."""

    model: str
    numerical: CmsCouponPricer
    analytic: CmsCouponPricer

    def set_volatility(self, volatility: SwaptionVolatilityStructure) -> None:
        self.numerical.set_swaption_volatility(volatility)
        self.analytic.set_swaption_volatility(volatility)


@dataclass
class CmsMarket:
    curve: YieldTermStructure
    ibor_index: Euribor6M
    atm_vol: SwaptionVolatilityStructure
    sabr_cube: SwaptionVolatilityStructure
    linear_cube: SwaptionVolatilityStructure
    pricers: Sequence[PricerPair]

    def coupon(
        self, swap_index: SwapIndex, cap: float | None = None, floor: float | None = None
    ) -> CappedFlooredCmsCoupon:
        """A coupon over the year after 20 years."""
        start = self.curve.reference_date() + years(20)
        end = start + years(1)
        return CappedFlooredCmsCoupon(
            end, 1.0, start, end, swap_index.fixing_days(), swap_index, 1.0, 0.0, cap, floor, start, end,
            self.ibor_index.day_counter(),
        )

    def check_fair_rate(self, swap_index: SwapIndex, tolerance: float) -> None:
        coupon = self.coupon(swap_index)
        checks = Checks()
        for pair in self.pricers:
            pair.set_volatility(self.atm_vol)
            coupon.set_pricer(pair.numerical)
            numerical = coupon.rate()
            coupon.set_pricer(pair.analytic)
            checks.close(coupon.rate(), numerical, tolerance, pair.model, "rate")
        checks.done()

    def check_cms_swap(self, swap_index: SwapIndex, tolerance: float, forward_start: Period = _AT_SPOT) -> None:
        swaps = {
            length: MakeCms(years(length), swap_index, self.ibor_index, forward_start=forward_start)
            .with_ibor_spread(0.0)
            .build()
            for length in (1, 5, 6, 10)
        }
        checks = Checks()
        for pair in self.pricers:
            pair.set_volatility(self.atm_vol)
            for length, swap in swaps.items():
                set_coupon_pricer(swap.leg(0), pair.numerical)
                numerical = swap.npv()
                set_coupon_pricer(swap.leg(0), pair.analytic)
                checks.close(swap.npv(), numerical, tolerance, pair.model, "swap over", length, "years")
        checks.done()

    def parity_errors(
        self, swap_index: SwapIndex, strikes: Sequence[float]
    ) -> Iterator[tuple[float, bool, PricerPair, tuple[object, ...]]]:
        """Capped and floored coupon less the plain one and the strike, and whether the numerical pricer gave it."""
        plain = self.coupon(swap_index)
        for strike in strikes:
            capped = self.coupon(swap_index, cap=strike)
            floored = self.coupon(swap_index, floor=strike)
            paid_strike = plain.accrual_period() * strike * self.curve.discount(plain.date())
            for name, volatility in (("atm", self.atm_vol), ("sabr", self.sabr_cube), ("linear", self.linear_cube)):
                for pair in self.pricers:
                    pair.set_volatility(volatility)
                    for is_numerical, pricer in ((True, pair.numerical), (False, pair.analytic)):
                        for coupon in (plain, capped, floored):
                            coupon.set_pricer(pricer)
                        error = capped.price(self.curve) + floored.price(self.curve)
                        error -= plain.price(self.curve) + paid_strike
                        kind = "numerical" if is_numerical else "analytic"
                        yield error, is_numerical, pair, ("strike", strike, name, "volatility,", kind, pair.model)
