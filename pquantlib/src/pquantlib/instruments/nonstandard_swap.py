"""NonstandardSwap — fixed against floating with a nominal, rate, gearing and spread for each period.

# C++ parity: ql/instruments/nonstandardswap.{hpp,cpp} (v1.44.1).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from pquantlib import qassert
from pquantlib.cashflows.fixed_rate_coupon import FixedRateCoupon, FixedRateLeg
from pquantlib.cashflows.floating_rate_coupon import FloatingRateCoupon
from pquantlib.cashflows.ibor_coupon import IborLeg
from pquantlib.cashflows.overnight_leg import overnight_leg
from pquantlib.cashflows.rate_averaging import RateAveraging
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.overnight_index import OvernightIndex
from pquantlib.instruments.capital_exchange import add_capital_exchanges, coupon_of_redemption
from pquantlib.instruments.fixed_vs_floating_swap import FixedVsFloatingSwap
from pquantlib.instruments.overnight_indexed_swap import OvernightIndexedSwap
from pquantlib.instruments.swap import Swap, SwapArguments, SwapResults, SwapType
from pquantlib.math.closeness import close
from pquantlib.math.constants import QL_EPSILON
from pquantlib.patterns.observer import observe
from pquantlib.pricingengines.pricing_engine import PricingEngineArguments
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.date import Date

if TYPE_CHECKING:
    from pquantlib.cashflows.cash_flow import CashFlow
    from pquantlib.daycounters.day_counter import DayCounter
    from pquantlib.indexes.ibor_index import IborIndex
    from pquantlib.time.calendar import Calendar
    from pquantlib.time.schedule import Schedule


class NonstandardSwapArguments(SwapArguments):
    """What an engine needs of each flow of both legs.

    # C++ parity: ``NonstandardSwap::arguments`` (nonstandardswap.hpp:142-167). The amount of a coupon that
    # is not known (C++ ``Null<Real>()``) is ``None``.
    """

    def __init__(self) -> None:
        super().__init__()
        self.type: SwapType = SwapType.Receiver
        self.fixed_nominal: list[float] = []
        self.floating_nominal: list[float] = []
        self.fixed_reset_dates: list[Date] = []
        self.fixed_pay_dates: list[Date] = []
        self.floating_accrual_times: list[float] = []
        self.floating_reset_dates: list[Date] = []
        self.floating_fixing_dates: list[Date] = []
        self.floating_pay_dates: list[Date] = []
        self.fixed_coupons: list[float] = []
        self.fixed_rate: list[float] = []
        self.floating_spreads: list[float] = []
        self.floating_gearings: list[float] = []
        self.floating_coupons: list[float | None] = []
        self.ibor_index: IborIndex | None = None
        self.fixed_is_redemption_flow: list[bool] = []
        self.floating_is_redemption_flow: list[bool] = []

    def validate(self) -> None:
        """# C++ parity: ``NonstandardSwap::arguments::validate`` (nonstandardswap.cpp:387-419)."""
        super().validate()
        fixed, floating = len(self.fixed_pay_dates), len(self.floating_pay_dates)
        qassert.require(
            len(self.fixed_nominal) == fixed,
            "number of fixed leg nominals plus redemption flows different from number of payment dates",
        )
        qassert.require(
            len(self.fixed_rate) == fixed,
            "number of fixed rates plus redemption flows different from number of payment dates",
        )
        qassert.require(
            len(self.floating_nominal) == floating,
            "number of float leg nominals different from number of payment dates",
        )
        qassert.require(
            len(self.fixed_reset_dates) == fixed,
            "number of fixed start dates different from number of fixed payment dates",
        )
        qassert.require(
            fixed == len(self.fixed_coupons),
            "number of fixed payment dates different from number of fixed coupon amounts",
        )
        qassert.require(
            len(self.floating_reset_dates) == floating,
            "number of floating start dates different from number of floating payment dates",
        )
        qassert.require(
            len(self.floating_fixing_dates) == floating,
            "number of floating fixing dates different from number of floating payment dates",
        )
        qassert.require(
            len(self.floating_accrual_times) == floating,
            "number of floating accrual Times different from number of floating payment dates",
        )
        qassert.require(
            len(self.floating_spreads) == floating,
            "number of floating spreads different from number of floating payment dates",
        )
        qassert.require(
            floating == len(self.floating_coupons),
            "number of floating payment dates different from number of floating coupon amounts",
        )


class NonstandardSwapResults(SwapResults):
    """# C++ parity: ``NonstandardSwap::results`` (nonstandardswap.hpp:170-173)."""


@dataclass(frozen=True, slots=True)
class _OvernightConventions:
    """What a swap converted from an overnight one keeps of it; the rounding of the rate is not kept.

    # C++ parity: nonstandardswap.hpp:131-135, nonstandardswap.cpp:60-66.
    """

    telescopic_value_dates: bool = False
    averaging_method: RateAveraging = RateAveraging.Compound
    lookback_days: int | None = None
    lockout_days: int = 0
    apply_observation_shift: bool = False


class NonstandardSwap(Swap):
    """Fixed against floating, with the terms given for each period.

    # C++ parity: ``class NonstandardSwap`` (nonstandardswap.hpp:43-139).

    ``gearing`` and ``spread`` are one number for all the periods or one for each. Without a
    ``payment_convention`` both legs take that of the floating schedule, and without a
    ``payment_calendar`` each takes that of its own. The coupons on an overnight index are compounded.
    """

    def __init__(
        self,
        type_: SwapType,
        fixed_nominal: Sequence[float],
        floating_nominal: Sequence[float],
        fixed_schedule: Schedule,
        fixed_rate: Sequence[float],
        fixed_day_count: DayCounter,
        floating_schedule: Schedule,
        ibor_index: IborIndex,
        gearing: float | Sequence[float] = 1.0,
        spread: float | Sequence[float] = 0.0,
        floating_day_count: DayCounter | None = None,
        intermediate_capital_exchange: bool = False,
        final_capital_exchange: bool = False,
        payment_convention: BusinessDayConvention | None = None,
        payment_lag: int = 0,
        payment_calendar: Calendar | None = None,
        *,
        _overnight: _OvernightConventions | None = None,
    ) -> None:
        """# C++ parity: the constructors and ``init`` (nonstandardswap.cpp:70-271)."""
        super().__init__(n_legs=2)
        periods = len(floating_nominal)
        self._type: SwapType = type_
        self._fixed_nominal: list[float] = [float(n) for n in fixed_nominal]
        self._floating_nominal: list[float] = [float(n) for n in floating_nominal]
        self._fixed_schedule: Schedule = fixed_schedule
        self._fixed_rate: list[float] = [float(r) for r in fixed_rate]
        self._fixed_day_count: DayCounter = fixed_day_count
        self._floating_schedule: Schedule = floating_schedule
        self._ibor_index: IborIndex = ibor_index
        self._single_spread_and_gearing: bool = isinstance(gearing, (int, float)) and isinstance(
            spread, (int, float)
        )
        self._gearing: list[float] = (
            [float(gearing)] * periods if isinstance(gearing, (int, float)) else [float(g) for g in gearing]
        )
        self._spread: list[float] = (
            [float(spread)] * periods if isinstance(spread, (int, float)) else [float(s) for s in spread]
        )
        self._floating_day_count: DayCounter = (
            floating_day_count if floating_day_count is not None else ibor_index.day_counter()
        )
        self._payment_convention: BusinessDayConvention = (
            payment_convention if payment_convention is not None else floating_schedule.business_day_convention
        )
        self._payment_lag: int = payment_lag
        self._payment_calendar: Calendar | None = payment_calendar

        n_fixed = len(self._fixed_nominal)
        qassert.require(
            n_fixed == len(self._fixed_rate),
            f"Fixed nominal size ({n_fixed}) does not match fixed rate size ({len(self._fixed_rate)})",
        )
        qassert.require(
            n_fixed == len(fixed_schedule) - 1,
            f"Fixed nominal size ({n_fixed}) does not match schedule size ({len(fixed_schedule)}) - 1",
        )
        qassert.require(
            periods == len(floating_schedule) - 1,
            f"Floating nominal size ({periods}) does not match schedule size ({len(floating_schedule)}) - 1",
        )
        qassert.require(
            periods == len(self._spread),
            f"Floating nominal size ({periods}) does not match spread size ({len(self._spread)})",
        )
        qassert.require(
            periods == len(self._gearing),
            f"Floating nominal size ({periods}) does not match gearing size ({len(self._gearing)})",
        )

        # With a gearing of zero the leg would have fixed coupons, which have no index to look at.
        self._gearing = [QL_EPSILON if close(g, 0.0) else g for g in self._gearing]

        fixed_leg_calendar = (
            payment_calendar
            if payment_calendar is not None and not payment_calendar.empty()
            else fixed_schedule.calendar
        )
        self._legs[0] = (
            FixedRateLeg(fixed_schedule)
            .with_notionals(self._fixed_nominal)
            .with_coupon_rates(self._fixed_rate, fixed_day_count)
            .with_payment_adjustment(self._payment_convention)
            .with_payment_lag(payment_lag)
            .with_payment_calendar(fixed_leg_calendar)
            .build()
        )
        if isinstance(ibor_index, OvernightIndex):
            overnight = _overnight if _overnight is not None else _OvernightConventions()
            self._legs[1] = overnight_leg(
                floating_schedule,
                ibor_index,
                self._floating_nominal,
                payment_day_counter=self._floating_day_count,
                payment_adjustment=self._payment_convention,
                payment_calendar=payment_calendar,
                payment_lag=payment_lag,
                gearings=self._gearing,
                spreads=self._spread,
                telescopic_value_dates=overnight.telescopic_value_dates,
                averaging_method=overnight.averaging_method,
                lookback_days=overnight.lookback_days,
                lockout_days=overnight.lockout_days,
                apply_observation_shift=overnight.apply_observation_shift,
            )
        else:
            ibor_leg = (
                IborLeg(floating_schedule, ibor_index)
                .with_notionals(self._floating_nominal)
                .with_payment_day_counter(self._floating_day_count)
                .with_payment_adjustment(self._payment_convention)
                .with_payment_lag(payment_lag)
                .with_spreads(self._spread)
                .with_gearings(self._gearing)
            )
            if payment_calendar is not None:
                ibor_leg.with_payment_calendar(payment_calendar)
            self._legs[1] = ibor_leg.build()
        add_capital_exchanges(
            self._legs[0],
            self._fixed_nominal,
            intermediate_capital_exchange,
            final_capital_exchange,
            self._fixed_rate,
        )
        add_capital_exchanges(
            self._legs[1], self._floating_nominal, intermediate_capital_exchange, final_capital_exchange
        )

        for flow in self._legs[1]:
            observe(self, flow)

        self._payer = [-1.0, 1.0] if type_ == SwapType.Payer else [1.0, -1.0]

    @classmethod
    def from_swap(cls, swap: FixedVsFloatingSwap) -> NonstandardSwap:
        """The same swap as ``swap``, with its terms repeated for each period.

        # C++ parity: ``NonstandardSwap(const FixedVsFloatingSwap&)`` (nonstandardswap.cpp:39-68).
        """
        overnight = None
        if isinstance(swap, OvernightIndexedSwap):
            overnight = _OvernightConventions(
                swap.telescopic_value_dates(),
                swap.averaging_method(),
                swap.lookback_days(),
                swap.lockout_days(),
                swap.apply_observation_shift(),
            )
        fixed, floating = len(swap.fixed_leg()), len(swap.floating_leg())
        return cls(
            swap.swap_type(),
            [swap.nominal()] * fixed,
            [swap.nominal()] * floating,
            swap.fixed_schedule(),
            [swap.fixed_rate()] * fixed,
            swap.fixed_day_count(),
            swap.floating_schedule(),
            swap.ibor_index(),  # type: ignore[arg-type]
            1.0,
            swap.spread(),
            swap.floating_day_count(),
            payment_convention=swap.payment_convention(),
            payment_lag=swap.payment_lag(),
            payment_calendar=swap.payment_calendar(),
            _overnight=overnight,
        )

    # --- inspectors ------------------------------------------------------

    def type(self) -> SwapType:
        return self._type

    def fixed_nominal(self) -> list[float]:
        """The nominal of each flow of the fixed leg, redemptions included."""
        return list(self._fixed_nominal)

    def floating_nominal(self) -> list[float]:
        """The nominal of each flow of the floating leg, redemptions included."""
        return list(self._floating_nominal)

    def fixed_schedule(self) -> Schedule:
        return self._fixed_schedule

    def fixed_rate(self) -> list[float]:
        """The rate of each flow of the fixed leg; that of a redemption is zero."""
        return list(self._fixed_rate)

    def fixed_day_count(self) -> DayCounter:
        return self._fixed_day_count

    def floating_schedule(self) -> Schedule:
        return self._floating_schedule

    def ibor_index(self) -> IborIndex:
        return self._ibor_index

    def spread(self) -> float:
        """The spread, if it was given as one number.

        # C++ parity: ``NonstandardSwap::spread`` (nonstandardswap.hpp:212-216).
        """
        qassert.require(
            self._single_spread_and_gearing, "spread is a vector, use spreads inspector instead"
        )
        return self._spread[0]

    def gearing(self) -> float:
        """The gearing, if it was given as one number.

        # C++ parity: ``NonstandardSwap::gearing`` (nonstandardswap.hpp:218-222).
        """
        qassert.require(
            self._single_spread_and_gearing, "gearing is a vector, use gearings inspector instead"
        )
        return self._gearing[0]

    def spreads(self) -> list[float]:
        return list(self._spread)

    def gearings(self) -> list[float]:
        return list(self._gearing)

    def floating_day_count(self) -> DayCounter:
        return self._floating_day_count

    def payment_convention(self) -> BusinessDayConvention:
        return self._payment_convention

    def payment_lag(self) -> int:
        return self._payment_lag

    def payment_calendar(self) -> Calendar | None:
        """The calendar given to the constructor, or ``None``."""
        return self._payment_calendar

    def fixed_leg(self) -> list[CashFlow]:
        return list(self._legs[0])

    def floating_leg(self) -> list[CashFlow]:
        return list(self._legs[1])

    # --- Instrument interface -------------------------------------------

    def setup_arguments(self, args: PricingEngineArguments) -> None:
        """# C++ parity: ``NonstandardSwap::setupArguments`` (nonstandardswap.cpp:273-378)."""
        super().setup_arguments(args)
        if not isinstance(args, NonstandardSwapArguments):
            return  # the engine of any swap
        args.type = self._type
        args.fixed_nominal = list(self._fixed_nominal)
        args.floating_nominal = list(self._floating_nominal)
        args.fixed_rate = list(self._fixed_rate)

        args.fixed_reset_dates = []
        args.fixed_pay_dates = []
        args.fixed_coupons = []
        args.fixed_is_redemption_flow = []
        for flow in self._legs[0]:
            coupon = isinstance(flow, FixedRateCoupon)
            args.fixed_reset_dates.append(
                flow.accrual_start_date()
                if coupon
                else args.fixed_reset_dates[coupon_of_redemption(args.fixed_pay_dates, flow.date())]
            )
            args.fixed_pay_dates.append(flow.date())
            args.fixed_coupons.append(flow.amount())
            args.fixed_is_redemption_flow.append(not coupon)

        args.floating_reset_dates = []
        args.floating_fixing_dates = []
        args.floating_pay_dates = []
        args.floating_accrual_times = []
        args.floating_spreads = []
        args.floating_gearings = []
        args.floating_coupons = []
        args.floating_is_redemption_flow = []
        for flow in self._legs[1]:
            if isinstance(flow, FloatingRateCoupon):
                args.floating_reset_dates.append(flow.accrual_start_date())
                args.floating_fixing_dates.append(flow.fixing_date())
                args.floating_accrual_times.append(flow.accrual_period())
                args.floating_spreads.append(flow.spread())
                args.floating_gearings.append(flow.gearing())
                try:
                    args.floating_coupons.append(flow.amount())
                except LibraryException:
                    args.floating_coupons.append(None)
                args.floating_is_redemption_flow.append(False)
            else:
                index = coupon_of_redemption(args.floating_pay_dates, flow.date())
                args.floating_reset_dates.append(args.floating_reset_dates[index])
                args.floating_fixing_dates.append(args.floating_fixing_dates[index])
                args.floating_accrual_times.append(0.0)
                args.floating_spreads.append(0.0)
                args.floating_gearings.append(1.0)
                args.floating_coupons.append(flow.amount())
                args.floating_is_redemption_flow.append(True)
            args.floating_pay_dates.append(flow.date())

        args.ibor_index = self._ibor_index


__all__ = [
    "NonstandardSwap",
    "NonstandardSwapArguments",
    "NonstandardSwapResults",
]
