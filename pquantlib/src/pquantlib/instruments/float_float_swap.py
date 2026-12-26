"""FloatFloatSwap — a swap of two floating legs, each on an Ibor, a CMS or a CMS spread index.

# C++ parity: ql/instruments/floatfloatswap.{hpp,cpp}.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from pquantlib import qassert
from pquantlib.cashflows.capped_floored_coupon import CappedFlooredCoupon
from pquantlib.cashflows.cms_coupon import CmsLeg
from pquantlib.cashflows.floating_rate_coupon import FloatingRateCoupon
from pquantlib.cashflows.ibor_coupon import IborLeg
from pquantlib.exceptions import LibraryException
from pquantlib.experimental.coupons.cms_spread_coupon import CmsSpreadLeg
from pquantlib.indexes.ibor_index import IborIndex
from pquantlib.indexes.swap_index import SwapIndex
from pquantlib.indexes.swap_spread_index import SwapSpreadIndex
from pquantlib.instruments.capital_exchange import add_capital_exchanges, coupon_of_redemption
from pquantlib.instruments.swap import Swap, SwapArguments, SwapResults, SwapType
from pquantlib.math.closeness import close
from pquantlib.math.constants import QL_EPSILON
from pquantlib.patterns.observer import observe
from pquantlib.pricingengines.pricing_engine import PricingEngineArguments, PricingEngineResults
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.date import Date

if TYPE_CHECKING:
    from pquantlib.cashflows.cash_flow import CashFlow
    from pquantlib.daycounters.day_counter import DayCounter
    from pquantlib.indexes.interest_rate_index import InterestRateIndex
    from pquantlib.time.schedule import Schedule


class FloatFloatSwapArguments(SwapArguments):
    """What an engine needs of each flow of both legs.

    # C++ parity: ``FloatFloatSwap::arguments`` (floatfloatswap.hpp:156-177). A rate or an amount that is not
    # known (C++ ``Null<Real>()``) is ``None``.
    """

    def __init__(self) -> None:
        super().__init__()
        self.type: SwapType = SwapType.Receiver
        self.nominal1: list[float] = []
        self.nominal2: list[float] = []
        self.leg1_reset_dates: list[Date] = []
        self.leg1_fixing_dates: list[Date] = []
        self.leg1_pay_dates: list[Date] = []
        self.leg2_reset_dates: list[Date] = []
        self.leg2_fixing_dates: list[Date] = []
        self.leg2_pay_dates: list[Date] = []
        self.leg1_spreads: list[float] = []
        self.leg2_spreads: list[float] = []
        self.leg1_gearings: list[float] = []
        self.leg2_gearings: list[float] = []
        self.leg1_capped_rates: list[float | None] = []
        self.leg1_floored_rates: list[float | None] = []
        self.leg2_capped_rates: list[float | None] = []
        self.leg2_floored_rates: list[float | None] = []
        self.leg1_coupons: list[float | None] = []
        self.leg2_coupons: list[float | None] = []
        self.leg1_accrual_times: list[float] = []
        self.leg2_accrual_times: list[float] = []
        self.index1: InterestRateIndex | None = None
        self.index2: InterestRateIndex | None = None
        self.leg1_is_redemption_flow: list[bool] = []
        self.leg2_is_redemption_flow: list[bool] = []

    def validate(self) -> None:
        """# C++ parity: ``FloatFloatSwap::arguments::validate`` (floatfloatswap.cpp:573-621)."""
        super().validate()
        checks: tuple[tuple[str, Sequence[float], tuple[tuple[str, Sequence[object]], ...]], ...] = (
            (
                "1",
                self.nominal1,
                (
                    ("resetDates", self.leg1_reset_dates),
                    ("fixingDates", self.leg1_fixing_dates),
                    ("payDates", self.leg1_pay_dates),
                    ("spreads", self.leg1_spreads),
                    ("gearings", self.leg1_gearings),
                    ("cappedRates", self.leg1_capped_rates),
                    ("flooredRates", self.leg1_floored_rates),
                    ("coupons", self.leg1_coupons),
                    ("accrualTimes", self.leg1_accrual_times),
                    ("redemption", self.leg1_is_redemption_flow),
                ),
            ),
            (
                "2",
                self.nominal2,
                (
                    ("resetDates", self.leg2_reset_dates),
                    ("fixingDates", self.leg2_fixing_dates),
                    ("payDates", self.leg2_pay_dates),
                    ("spreads", self.leg2_spreads),
                    ("gearings", self.leg2_gearings),
                    ("cappedRates", self.leg2_capped_rates),
                    ("flooredRates", self.leg2_floored_rates),
                    ("coupons", self.leg2_coupons),
                    ("accrualTimes", self.leg2_accrual_times),
                    ("redemption", self.leg2_is_redemption_flow),
                ),
            ),
        )
        for leg, nominal, fields in checks:
            for name, values in fields:
                qassert.require(
                    len(nominal) == len(values),
                    f"nominal{leg} size is different from {name}{leg} size",
                )
        qassert.require(self.index1 is not None, "index1 is null")
        qassert.require(self.index2 is not None, "index2 is null")


class FloatFloatSwapResults(SwapResults):
    """# C++ parity: ``FloatFloatSwap::results`` (floatfloatswap.hpp:180-185)."""

    def __init__(self) -> None:
        super().__init__()
        self.fair_spread1: float | None = None
        self.fair_spread2: float | None = None

    def reset(self) -> None:
        super().reset()
        self.fair_spread1 = None
        self.fair_spread2 = None


@dataclass(slots=True)
class _Flows:
    """The arguments of one leg, one entry for each flow."""

    reset_dates: list[Date] = field(default_factory=list[Date])
    fixing_dates: list[Date] = field(default_factory=list[Date])
    pay_dates: list[Date] = field(default_factory=list[Date])
    accrual_times: list[float] = field(default_factory=list[float])
    spreads: list[float] = field(default_factory=list[float])
    gearings: list[float] = field(default_factory=list[float])
    coupons: list[float | None] = field(default_factory=lambda: [])
    capped_rates: list[float | None] = field(default_factory=lambda: [])
    floored_rates: list[float | None] = field(default_factory=lambda: [])
    is_redemption_flow: list[bool] = field(default_factory=list[bool])


class FloatFloatSwap(Swap):
    """A swap of two floating legs.

    # C++ parity: ``class FloatFloatSwap`` (floatfloatswap.hpp:43-153).

    Each term of a leg is one number for all its periods or one for each period; an empty sequence stands
    for the default. A cap or floor of ``None`` is none at all, and a leg has it in every period or in none.
    """

    def __init__(
        self,
        type_: SwapType,
        nominal1: float | Sequence[float],
        nominal2: float | Sequence[float],
        schedule1: Schedule,
        index1: InterestRateIndex,
        day_count1: DayCounter,
        schedule2: Schedule,
        index2: InterestRateIndex,
        day_count2: DayCounter,
        intermediate_capital_exchange: bool = False,
        final_capital_exchange: bool = False,
        gearing1: float | Sequence[float] = 1.0,
        spread1: float | Sequence[float] = 0.0,
        capped_rate1: float | Sequence[float | None] | None = None,
        floored_rate1: float | Sequence[float | None] | None = None,
        gearing2: float | Sequence[float] = 1.0,
        spread2: float | Sequence[float] = 0.0,
        capped_rate2: float | Sequence[float | None] | None = None,
        floored_rate2: float | Sequence[float | None] | None = None,
        payment_convention1: BusinessDayConvention | None = None,
        payment_convention2: BusinessDayConvention | None = None,
    ) -> None:
        """# C++ parity: both constructors and ``init`` (floatfloatswap.cpp:36-389)."""
        super().__init__(n_legs=2)
        periods1, periods2 = len(schedule1) - 1, len(schedule2) - 1
        self._type: SwapType = type_
        self._schedule1: Schedule = schedule1
        self._schedule2: Schedule = schedule2
        self._index1: InterestRateIndex = index1
        self._index2: InterestRateIndex = index2
        self._day_count1: DayCounter = day_count1
        self._day_count2: DayCounter = day_count2
        self._nominal1: list[float] = _each(nominal1, periods1)
        self._nominal2: list[float] = _each(nominal2, periods2)
        self._gearing1: list[float] = _each(gearing1, periods1)
        self._gearing2: list[float] = _each(gearing2, periods2)
        self._spread1: list[float] = _each(spread1, periods1)
        self._spread2: list[float] = _each(spread2, periods2)
        self._capped_rate1: list[float | None] = _each_bound(capped_rate1, periods1)
        self._capped_rate2: list[float | None] = _each_bound(capped_rate2, periods2)
        self._floored_rate1: list[float | None] = _each_bound(floored_rate1, periods1)
        self._floored_rate2: list[float | None] = _each_bound(floored_rate2, periods2)

        n1, n2 = len(self._nominal1), len(self._nominal2)
        qassert.require(
            n1 == periods1, f"nominal1 size ({n1}) does not match schedule1 size ({len(schedule1)})"
        )
        qassert.require(n2 == periods2, f"nominal2 size ({n2}) does not match schedule2 size ({n2})")
        for name1, name2, values1, values2 in (
            ("gearing1", "gearing2", self._gearing1, self._gearing2),
            ("cappedRate1", "cappedRate2", self._capped_rate1, self._capped_rate2),
            ("flooredRate1", "flooredRate2", self._floored_rate1, self._floored_rate2),
        ):
            for nominal, n, name, values in (("nominal1", n1, name1, values1), ("nominal2", n2, name2, values2)):
                qassert.require(
                    len(values) in (0, n),
                    f"{nominal} size ({n}) does not match {name} size ({len(values)})",
                )

        self._payment_convention1: BusinessDayConvention = (
            payment_convention1 if payment_convention1 is not None else schedule1.business_day_convention
        )
        self._payment_convention2: BusinessDayConvention = (
            payment_convention2 if payment_convention2 is not None else schedule2.business_day_convention
        )

        self._gearing1 = self._gearing1 or [1.0] * n1
        self._gearing2 = self._gearing2 or [1.0] * n2
        self._spread1 = self._spread1 or [0.0] * n1
        self._spread2 = self._spread2 or [0.0] * n2
        self._capped_rate1 = self._capped_rate1 or [None] * n1
        self._capped_rate2 = self._capped_rate2 or [None] * n2
        self._floored_rate1 = self._floored_rate1 or [None] * n1
        self._floored_rate2 = self._floored_rate2 or [None] * n2

        _all_or_none("cappedRate1", "cappedRate 1", self._capped_rate1)
        _all_or_none("cappedRate2", "cappedRate2", self._capped_rate2)
        _all_or_none("flooredRate1", "flooredRate 1", self._floored_rate1)
        _all_or_none("flooredRate2", "flooredRate2", self._floored_rate2)

        # With a gearing of zero the leg would have fixed coupons, which have no index to look at.
        self._gearing1 = [QL_EPSILON if close(g, 0.0) else g for g in self._gearing1]
        self._gearing2 = [QL_EPSILON if close(g, 0.0) else g for g in self._gearing2]

        floating = (IborIndex, SwapIndex, SwapSpreadIndex)
        qassert.require(isinstance(index1, floating), "index1 must be ibor or cms or cms spread")
        qassert.require(isinstance(index2, floating), "index2 must be ibor or cms")

        self._legs[0] = _floating_leg(
            schedule1,
            index1,
            day_count1,
            self._payment_convention1,
            self._nominal1,
            self._gearing1,
            self._spread1,
            self._capped_rate1,
            self._floored_rate1,
        )
        self._legs[1] = _floating_leg(
            schedule2,
            index2,
            day_count2,
            self._payment_convention2,
            self._nominal2,
            self._gearing2,
            self._spread2,
            self._capped_rate2,
            self._floored_rate2,
        )
        for leg, nominals in zip(self._legs, (self._nominal1, self._nominal2), strict=True):
            add_capital_exchanges(leg, nominals, intermediate_capital_exchange, final_capital_exchange)

        for leg in self._legs:
            for flow in leg:
                observe(self, flow)

        self._payer = [-1.0, 1.0] if type_ == SwapType.Payer else [1.0, -1.0]

        self._fair_spread1: float | None = None
        self._fair_spread2: float | None = None

    # --- inspectors ------------------------------------------------------

    def type(self) -> SwapType:
        return self._type

    def nominal1(self) -> list[float]:
        """The nominal of each flow of the first leg, redemptions included."""
        return list(self._nominal1)

    def nominal2(self) -> list[float]:
        """The nominal of each flow of the second leg, redemptions included."""
        return list(self._nominal2)

    def schedule1(self) -> Schedule:
        return self._schedule1

    def schedule2(self) -> Schedule:
        return self._schedule2

    def index1(self) -> InterestRateIndex:
        return self._index1

    def index2(self) -> InterestRateIndex:
        return self._index2

    def spread1(self) -> list[float]:
        return list(self._spread1)

    def spread2(self) -> list[float]:
        return list(self._spread2)

    def gearing1(self) -> list[float]:
        return list(self._gearing1)

    def gearing2(self) -> list[float]:
        return list(self._gearing2)

    def capped_rate1(self) -> list[float | None]:
        return list(self._capped_rate1)

    def floored_rate1(self) -> list[float | None]:
        return list(self._floored_rate1)

    def capped_rate2(self) -> list[float | None]:
        return list(self._capped_rate2)

    def floored_rate2(self) -> list[float | None]:
        return list(self._floored_rate2)

    def day_count1(self) -> DayCounter:
        return self._day_count1

    def day_count2(self) -> DayCounter:
        return self._day_count2

    def payment_convention1(self) -> BusinessDayConvention:
        return self._payment_convention1

    def payment_convention2(self) -> BusinessDayConvention:
        return self._payment_convention2

    def leg1(self) -> list[CashFlow]:
        return list(self._legs[0])

    def leg2(self) -> list[CashFlow]:
        return list(self._legs[1])

    # --- results ----------------------------------------------------------

    def fair_spread1(self) -> float:
        """The spread of the first leg for which the NPV is zero, if all its spreads are equal.

        # C++ parity: ``FloatFloatSwap::fairSpread1`` (floatfloatswap.cpp:527-531).
        """
        self.calculate()
        qassert.require(self._fair_spread1 is not None, "fair spread 1 not available")
        assert self._fair_spread1 is not None
        return self._fair_spread1

    def fair_spread2(self) -> float:
        """# C++ parity: ``FloatFloatSwap::fairSpread2`` (floatfloatswap.cpp:533-537)."""
        self.calculate()
        qassert.require(self._fair_spread2 is not None, "fair spread 2 not available")
        assert self._fair_spread2 is not None
        return self._fair_spread2

    # --- Instrument interface -------------------------------------------

    def setup_expired(self) -> None:
        """# C++ parity: ``FloatFloatSwap::setupExpired`` (floatfloatswap.cpp:539-543)."""
        super().setup_expired()
        self._fair_spread1 = None
        self._fair_spread2 = None

    def fetch_results(self, results: PricingEngineResults) -> None:
        """# C++ parity: ``FloatFloatSwap::fetchResults`` (floatfloatswap.cpp:545-571)."""
        super().fetch_results(results)
        if isinstance(results, FloatFloatSwapResults):
            self._fair_spread1 = results.fair_spread1
            self._fair_spread2 = results.fair_spread2
        else:
            self._fair_spread1 = None
            self._fair_spread2 = None
        if self._fair_spread1 is None:
            self._fair_spread1 = self._fair_value_if_sensitive(self._spread1[0], 0)
        if self._fair_spread2 is None:
            self._fair_spread2 = self._fair_value_if_sensitive(self._spread2[0], 1)

    def setup_arguments(self, args: PricingEngineArguments) -> None:
        """# C++ parity: ``FloatFloatSwap::setupArguments`` (floatfloatswap.cpp:391-525)."""
        super().setup_arguments(args)
        if not isinstance(args, FloatFloatSwapArguments):
            return  # the engine of any swap
        args.type = self._type
        args.nominal1 = list(self._nominal1)
        args.nominal2 = list(self._nominal2)
        args.index1 = self._index1
        args.index2 = self._index2

        flows = _flows(self._legs[0])
        args.leg1_reset_dates = flows.reset_dates
        args.leg1_fixing_dates = flows.fixing_dates
        args.leg1_pay_dates = flows.pay_dates
        args.leg1_accrual_times = flows.accrual_times
        args.leg1_spreads = flows.spreads
        args.leg1_gearings = flows.gearings
        args.leg1_coupons = flows.coupons
        args.leg1_capped_rates = flows.capped_rates
        args.leg1_floored_rates = flows.floored_rates
        args.leg1_is_redemption_flow = flows.is_redemption_flow

        flows = _flows(self._legs[1])
        args.leg2_reset_dates = flows.reset_dates
        args.leg2_fixing_dates = flows.fixing_dates
        args.leg2_pay_dates = flows.pay_dates
        args.leg2_accrual_times = flows.accrual_times
        args.leg2_spreads = flows.spreads
        args.leg2_gearings = flows.gearings
        args.leg2_coupons = flows.coupons
        args.leg2_capped_rates = flows.capped_rates
        args.leg2_floored_rates = flows.floored_rates
        args.leg2_is_redemption_flow = flows.is_redemption_flow


def _each(value: float | Sequence[float], periods: int) -> list[float]:
    """The same number for each period, or the given ones."""
    return [float(value)] * periods if isinstance(value, (int, float)) else [float(v) for v in value]


def _each_bound(value: float | Sequence[float | None] | None, periods: int) -> list[float | None]:
    """The same cap or floor for each period, or the given ones."""
    return [value] * periods if value is None or isinstance(value, (int, float)) else list(value)


def _all_or_none(name: str, name_after_first: str, rates: list[float | None]) -> None:
    """Refuse caps or floors for some periods only (floatfloatswap.cpp:186-236)."""
    first = rates[0]
    for i, rate in enumerate(rates):
        if first is None:
            qassert.require(
                rate is None,
                f"{name} must be null for all or none entry ({i + 1}th is {rate or 0.0:g})",
            )
        else:
            qassert.require(
                rate is not None,
                f"{name_after_first} must be null for all or none entry (1st is {first:g})",
            )


def _floating_leg(
    schedule: Schedule,
    index: InterestRateIndex,
    day_count: DayCounter,
    payment_convention: BusinessDayConvention,
    nominals: list[float],
    gearings: list[float],
    spreads: list[float],
    capped_rates: list[float | None],
    floored_rates: list[float | None],
) -> list[CashFlow]:
    """The coupons on an index of any of the three kinds (floatfloatswap.cpp:249-328)."""
    if isinstance(index, IborIndex):
        leg = IborLeg(schedule, index)
    elif isinstance(index, SwapIndex):
        leg = CmsLeg(schedule, index)
    else:
        assert isinstance(index, SwapSpreadIndex)
        leg = CmsSpreadLeg(schedule, index)
    leg.with_notionals(nominals)
    leg.with_payment_day_counter(day_count)
    leg.with_payment_adjustment(payment_convention)
    leg.with_spreads(spreads)
    leg.with_gearings(gearings)
    caps = [c for c in capped_rates if c is not None]
    floors = [f for f in floored_rates if f is not None]
    if caps:
        leg.with_caps(caps)
    if floors:
        leg.with_floors(floors)
    return leg.leg() if isinstance(leg, CmsSpreadLeg) else leg.build()


def _flows(leg: list[CashFlow]) -> _Flows:
    """What the engines need of each flow; a redemption has the dates of the coupon paid with it."""
    flows = _Flows()
    for flow in leg:
        if isinstance(flow, FloatingRateCoupon):
            flows.accrual_times.append(flow.accrual_period())
            flows.reset_dates.append(flow.accrual_start_date())
            flows.fixing_dates.append(flow.fixing_date())
            flows.spreads.append(flow.spread())
            flows.gearings.append(flow.gearing())
            try:
                flows.coupons.append(flow.amount())
            except LibraryException:
                flows.coupons.append(None)
            bounded = isinstance(flow, CappedFlooredCoupon)
            flows.capped_rates.append(flow.cap() if bounded else None)
            flows.floored_rates.append(flow.floor() if bounded else None)
            flows.is_redemption_flow.append(False)
        else:
            coupon = coupon_of_redemption(flows.pay_dates, flow.date())
            flows.accrual_times.append(0.0)
            flows.reset_dates.append(flows.reset_dates[coupon])
            flows.fixing_dates.append(flows.fixing_dates[coupon])
            flows.spreads.append(0.0)
            flows.gearings.append(1.0)
            flows.coupons.append(flow.amount())
            flows.capped_rates.append(None)
            flows.floored_rates.append(None)
            flows.is_redemption_flow.append(True)
        flows.pay_dates.append(flow.date())
    return flows


__all__ = [
    "FloatFloatSwap",
    "FloatFloatSwapArguments",
    "FloatFloatSwapResults",
]
