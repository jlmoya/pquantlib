"""Convertible bonds — base + fixed-coupon / zero-coupon / floating variants.

# C++ parity: ql/instruments/bonds/convertiblebonds.{hpp,cpp} (v1.43).

A :class:`ConvertibleBond` is a :class:`~pquantlib.instruments.bond.Bond`
carrying an embedded conversion right (``conversion_ratio``) plus an optional
call/put schedule (:class:`CallabilitySchedule`). It is priced on a
Tsiveriotis-Fernandes credit-adjusted binomial lattice by the
:class:`~pquantlib.pricingengines.bond.binomial_convertible_engine.BinomialConvertibleEngine`.

Per the C++ warning, all the yield-based ``Bond`` methods (clean/dirty price,
yield) refer to the *underlying plain-vanilla bond* and ignore convertibility
+ callability — only the engine NPV accounts for the optionality.

Variants:

* :class:`ConvertibleZeroCouponBond` — single redemption, notional forced to
  100.
* :class:`ConvertibleFixedCouponBond` — fixed-rate coupon leg, notional forced
  to 100.
* :class:`ConvertibleFloatingRateBond` — IBOR-indexed coupon leg, notional
  forced to 100.

# C++ parity divergence — notional:
# the C++ ctors force the notional to 100 (the conversion ratio + redemption
# are quoted per-100), independent of any face amount. The Python port keeps
# the same forced-100 behaviour.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from pquantlib import qassert
from pquantlib.cashflows.fixed_rate_coupon import FixedRateLeg
from pquantlib.cashflows.ibor_coupon import IborLeg
from pquantlib.instruments.bond import (
    Bond,
    BondArguments,
    BondPriceType,
    BondResults,
)
from pquantlib.instruments.bonds.ex_coupon import with_ex_coupon
from pquantlib.instruments.callability import CallabilityType
from pquantlib.instruments.soft_callability import SoftCallability
from pquantlib.patterns.observer import observe
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.date import Date

if TYPE_CHECKING:
    from pquantlib.daycounters.day_counter import DayCounter
    from pquantlib.exercise import Exercise
    from pquantlib.instruments.callability import Callability
    from pquantlib.pricingengines.pricing_engine import (
        PricingEngineArguments,
        PricingEngineResults,
    )
    from pquantlib.termstructures.protocols import IborIndexProtocol
    from pquantlib.time.calendar import Calendar
    from pquantlib.time.period import Period
    from pquantlib.time.schedule import Schedule

_NULL_DATE: Date = Date()


class ConvertibleBondArguments(BondArguments):
    """Engine-arguments carrier for a convertible bond.

    # C++ parity: ``ConvertibleBond::arguments`` (convertiblebonds.hpp:148-166).
    """

    def __init__(self) -> None:
        super().__init__()
        self.exercise: Exercise | None = None
        self.conversion_ratio: float | None = None
        self.callability_dates: list[Date] = []
        self.callability_types: list[CallabilityType] = []
        self.callability_prices: list[float] = []
        self.callability_triggers: list[float | None] = []
        self.issue_date: Date = _NULL_DATE
        self.settlement_days: int | None = None
        self.redemption: float | None = None

    def validate(self) -> None:
        # C++ parity: convertiblebonds.cpp:197-220.
        qassert.require(self.exercise is not None, "no exercise given")
        qassert.require(self.conversion_ratio is not None, "null conversion ratio")
        assert self.conversion_ratio is not None
        qassert.require(
            self.conversion_ratio > 0.0,
            f"positive conversion ratio required: {self.conversion_ratio:g} not allowed",
        )
        qassert.require(self.redemption is not None, "null redemption")
        assert self.redemption is not None
        qassert.require(
            self.redemption >= 0.0,
            f"positive redemption required: {self.redemption:g} not allowed",
        )
        qassert.require(self.settlement_date != _NULL_DATE, "null settlement date")
        qassert.require(self.settlement_days is not None, "null settlement days")
        qassert.require(
            len(self.callability_dates) == len(self.callability_types),
            "different number of callability dates and types",
        )
        qassert.require(
            len(self.callability_dates) == len(self.callability_prices),
            "different number of callability dates and prices",
        )
        qassert.require(
            len(self.callability_dates) == len(self.callability_triggers),
            "different number of callability dates and triggers",
        )
        qassert.require(len(self.cashflows) > 0, "no cashflows given")


class ConvertibleBondResults(BondResults):
    """Engine-results carrier for a convertible bond.

    # C++ parity: ``ConvertibleBond::results`` (== ``Bond::results``).
    """


class ConvertibleBond(Bond):
    """Base class for convertible bonds.

    # C++ parity: ``class ConvertibleBond : public Bond``
    # (convertiblebonds.{hpp,cpp}).
    """

    def __init__(
        self,
        exercise: Exercise,
        conversion_ratio: float,
        callability: Sequence[Callability],
        issue_date: Date | None,
        settlement_days: int,
        schedule: Schedule,
        redemption: float,
    ) -> None:
        # C++ parity: convertiblebonds.cpp:32-50.
        super().__init__(settlement_days, schedule.calendar, issue_date)
        self._exercise: Exercise = exercise
        self._conversion_ratio: float = conversion_ratio
        self._callability: list[Callability] = list(callability)
        self._redemption_amount: float = redemption

        self._maturity_date = schedule.end_date

        if self._callability:
            qassert.require(
                self._callability[-1].date() <= self._maturity_date,
                f"last callability date ({self._callability[-1].date()}) later "
                f"than maturity ({self._maturity_date})",
            )

    # -- inspectors -------------------------------------------------------

    def conversion_ratio(self) -> float:
        """C++ parity: ``ConvertibleBond::conversionRatio`` (hpp:58)."""
        return self._conversion_ratio

    def callability(self) -> list[Callability]:
        """C++ parity: ``ConvertibleBond::callability`` (hpp:59)."""
        return list(self._callability)

    # -- engine plumbing --------------------------------------------------

    def setup_arguments(self, args: PricingEngineArguments) -> None:
        # C++ parity: convertiblebonds.cpp:153-194.
        qassert.require(
            isinstance(args, ConvertibleBondArguments), "wrong argument type"
        )
        assert isinstance(args, ConvertibleBondArguments)

        args.exercise = self._exercise
        args.conversion_ratio = self._conversion_ratio

        settlement = self.settlement_date()

        args.callability_dates = []
        args.callability_types = []
        args.callability_prices = []
        args.callability_triggers = []
        for c in self._callability:
            if not c.has_occurred(settlement, False):
                args.callability_types.append(c.type())
                args.callability_dates.append(c.date())
                price = c.price().amount()
                if c.price().type() == BondPriceType.Clean:
                    price += self.accrued_amount(c.date())
                args.callability_prices.append(price)
                if isinstance(c, SoftCallability):
                    args.callability_triggers.append(c.trigger())
                else:
                    args.callability_triggers.append(None)

        args.cashflows = self.cashflows()
        args.issue_date = self._issue_date
        args.settlement_date = settlement
        args.settlement_days = self._settlement_days
        args.redemption = self._redemption_amount

    def fetch_results(self, results: PricingEngineResults) -> None:
        # Convertible results are Bond results (NPV + settlement value).
        super().fetch_results(results)


class ConvertibleZeroCouponBond(ConvertibleBond):
    """Convertible zero-coupon bond.

    # C++ parity: ``ConvertibleZeroCouponBond`` (convertiblebonds.cpp:53-73).
    """

    def __init__(
        self,
        exercise: Exercise,
        conversion_ratio: float,
        callability: Sequence[Callability],
        issue_date: Date | None,
        settlement_days: int,
        day_counter: DayCounter,
        schedule: Schedule,
        redemption: float = 100.0,
    ) -> None:
        super().__init__(
            exercise,
            conversion_ratio,
            callability,
            issue_date,
            settlement_days,
            schedule,
            redemption,
        )
        # !!! notional forcibly set to 100 (C++ convertiblebonds.cpp:69-72).
        self._cashflows = []
        self._set_single_redemption(100.0, redemption, self._maturity_date)


class ConvertibleFixedCouponBond(ConvertibleBond):
    """Convertible fixed-coupon bond.

    # C++ parity: ``ConvertibleFixedCouponBond`` (convertiblebonds.cpp:76-109).
    """

    def __init__(
        self,
        exercise: Exercise,
        conversion_ratio: float,
        callability: Sequence[Callability],
        issue_date: Date | None,
        settlement_days: int,
        coupons: Sequence[float],
        day_counter: DayCounter,
        schedule: Schedule,
        redemption: float = 100.0,
        ex_coupon_period: Period | None = None,
        ex_coupon_calendar: Calendar | None = None,
        ex_coupon_convention: BusinessDayConvention = BusinessDayConvention.Unadjusted,
        ex_coupon_end_of_month: bool = False,
    ) -> None:
        super().__init__(
            exercise,
            conversion_ratio,
            callability,
            issue_date,
            settlement_days,
            schedule,
            redemption,
        )

        # !!! notional forcibly set to 100
        self._cashflows = with_ex_coupon(
            FixedRateLeg(schedule)
            .with_notionals(100.0)
            .with_coupon_rates(coupons, day_counter)
            .with_payment_adjustment(schedule.business_day_convention),
            ex_coupon_period,
            ex_coupon_calendar,
            ex_coupon_convention,
            ex_coupon_end_of_month,
        ).build()

        self._add_redemptions_to_cashflows([redemption])

        qassert.require(len(self._redemptions) == 1, "multiple redemptions created")


class ConvertibleFloatingRateBond(ConvertibleBond):
    """Convertible floating-rate (IBOR-indexed) bond.

    # C++ parity: ``ConvertibleFloatingRateBond`` (convertiblebonds.hpp:128-142,
    # convertiblebonds.cpp:112-150) @ v1.43.
    """

    def __init__(
        self,
        exercise: Exercise,
        conversion_ratio: float,
        callability: Sequence[Callability],
        issue_date: Date | None,
        settlement_days: int,
        index: IborIndexProtocol,
        fixing_days: int,
        spreads: Sequence[float],
        day_counter: DayCounter,
        schedule: Schedule,
        redemption: float = 100.0,
        ex_coupon_period: Period | None = None,
        ex_coupon_calendar: Calendar | None = None,
        ex_coupon_convention: BusinessDayConvention = BusinessDayConvention.Unadjusted,
        ex_coupon_end_of_month: bool = False,
    ) -> None:
        super().__init__(
            exercise,
            conversion_ratio,
            callability,
            issue_date,
            settlement_days,
            schedule,
            redemption,
        )

        # !!! notional forcibly set to 100 (convertiblebonds.cpp:137-145).
        # The chained ``IborLeg`` builder is used directly rather than the
        # ``ibor_leg`` keyword façade, because the façade does not expose
        # ``with_ex_coupon_period``.
        builder = (
            IborLeg(schedule, index)
            .with_payment_day_counter(day_counter)
            .with_notionals([100.0])
            .with_payment_adjustment(schedule.business_day_convention)
            .with_fixing_days(fixing_days)
            .with_spreads(list(spreads))
        )
        self._cashflows = with_ex_coupon(
            builder,
            ex_coupon_period,
            ex_coupon_calendar,
            ex_coupon_convention,
            ex_coupon_end_of_month,
            default_calendar=schedule.calendar,
        ).build()

        self._add_redemptions_to_cashflows([redemption])

        qassert.require(len(self._redemptions) == 1, "multiple redemptions created")

        observe(self, index)


__all__ = [
    "ConvertibleBond",
    "ConvertibleBondArguments",
    "ConvertibleBondResults",
    "ConvertibleFixedCouponBond",
    "ConvertibleFloatingRateBond",
    "ConvertibleZeroCouponBond",
]
