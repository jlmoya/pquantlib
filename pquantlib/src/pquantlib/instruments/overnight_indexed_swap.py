"""OvernightIndexedSwap — fixed vs overnight rate.

# C++ parity: ql/instruments/overnightindexedswap.{hpp,cpp} (v1.44.1).

OIS swap: fixed leg vs overnight-rate leg (Sofr, Eonia, Sonia, etc.), either
compounded or averaged. Mirrors ``FixedVsFloatingSwap`` design but builds the
floating leg from ``OvernightLeg`` instead of ``IborLeg``.
"""

from __future__ import annotations

from typing import cast

from pquantlib import qassert
from pquantlib.cashflows.overnight_indexed_coupon import OvernightIndexedCoupon
from pquantlib.cashflows.overnight_leg import overnight_leg
from pquantlib.cashflows.rate_averaging import RateAveraging
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.exceptions import LibraryException
from pquantlib.instruments.fixed_vs_floating_swap import (
    FixedVsFloatingSwap,
    FixedVsFloatingSwapArguments,
)
from pquantlib.instruments.swap import SwapType
from pquantlib.termstructures.protocols import IborIndexProtocol, OvernightIndexProtocol
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendar import Calendar
from pquantlib.time.date import Date
from pquantlib.time.frequency import Frequency
from pquantlib.time.schedule import Schedule

_MAX_ROUNDING_PRECISION = 16


class OvernightIndexedSwap(FixedVsFloatingSwap):
    """OIS — fixed-rate leg vs overnight-rate leg.

    The arguments are those of the C++ constructor with one schedule and one
    set of nominals. ``overnight_nominals`` and ``overnight_schedule`` stand for
    the constructor that takes them separately; left out, the overnight leg
    shares those of the fixed leg.

    ``lookback_days=None`` stands for the index's own fixing days, and
    ``rounding_precision=None`` for a compounded rate that is not rounded.
    """

    def __init__(
        self,
        swap_type: SwapType,
        nominal: float | list[float],
        schedule: Schedule,
        fixed_rate: float,
        fixed_day_count: DayCounter | None,
        overnight_index: OvernightIndexProtocol,
        spread: float = 0.0,
        payment_lag: int = 0,
        payment_adjustment: BusinessDayConvention = BusinessDayConvention.Following,
        payment_calendar: Calendar | None = None,
        telescopic_value_dates: bool = False,
        averaging_method: RateAveraging = RateAveraging.Compound,
        lookback_days: int | None = None,
        lockout_days: int = 0,
        apply_observation_shift: bool = False,
        rounding_precision: int | None = None,
        *,
        overnight_nominals: list[float] | None = None,
        overnight_schedule: Schedule | None = None,
    ) -> None:
        # Normalize nominals: accept scalar or list.
        nominals_list = (
            [float(nominal)] if isinstance(nominal, int | float) else list(nominal)
        )

        ov_nominals = nominals_list if overnight_nominals is None else list(overnight_nominals)
        ov_sched = overnight_schedule if overnight_schedule is not None else schedule

        super().__init__(
            swap_type=swap_type,
            fixed_nominals=nominals_list,
            fixed_schedule=schedule,
            fixed_rate=fixed_rate,
            fixed_day_count=fixed_day_count,
            floating_nominals=ov_nominals,
            floating_schedule=ov_sched,
            # The base class wants an IborIndexProtocol — overnight indexes
            # satisfy the same call surface (``fixing_calendar``, ``day_counter``,
            # ``business_day_convention``, ``end_of_month``, ``fixing``).
            ibor_index=cast(IborIndexProtocol, overnight_index),
            spread=spread,
            floating_day_count=overnight_index.day_counter(),
            payment_convention=payment_adjustment,
            payment_calendar=payment_calendar,
            payment_lag=payment_lag,
        )
        self._overnight_index: OvernightIndexProtocol = overnight_index
        self._telescopic_value_dates: bool = telescopic_value_dates
        self._averaging_method: RateAveraging = averaging_method
        self._lookback_days: int | None = lookback_days
        self._lockout_days: int = lockout_days
        self._apply_observation_shift: bool = apply_observation_shift
        self._rounding_precision: int | None = rounding_precision
        if rounding_precision is not None:
            qassert.require(
                0 <= rounding_precision <= _MAX_ROUNDING_PRECISION,
                f"rounding precision ({rounding_precision}) must be between 0 and {_MAX_ROUNDING_PRECISION}",
            )

        self._legs[1] = overnight_leg(
            ov_sched,
            overnight_index,
            ov_nominals,
            payment_adjustment=payment_adjustment,
            payment_calendar=(
                payment_calendar
                if payment_calendar is not None and not payment_calendar.empty()
                else ov_sched.calendar
            ),
            payment_lag=payment_lag,
            spreads=spread,
            telescopic_value_dates=telescopic_value_dates,
            averaging_method=averaging_method,
            lookback_days=lookback_days,
            lockout_days=lockout_days,
            apply_observation_shift=apply_observation_shift,
            rounding_precision=rounding_precision,
        )
        for cf in self._legs[1]:
            cf.register_with(self)

    # --- FixedVsFloatingSwap hook ------------------------------------------

    def _setup_floating_arguments(self, args: FixedVsFloatingSwapArguments) -> None:
        """Fill floating-leg fields in the engine argument carrier.

        # C++ parity: ``OvernightIndexedSwap::setupFloatingArguments``
        # (overnightindexedswap.cpp:188-213).
        """
        leg = self._legs[1]
        n = len(leg)
        args.floating_reset_dates = [Date()] * n
        args.floating_pay_dates = [Date()] * n
        args.floating_fixing_dates = [Date()] * n
        args.floating_accrual_times = [0.0] * n
        args.floating_spreads = [0.0] * n
        args.floating_coupons = [None] * n
        args.floating_nominals = [0.0] * n
        for i, cf in enumerate(leg):
            assert isinstance(cf, OvernightIndexedCoupon)
            args.floating_reset_dates[i] = cf.accrual_start_date()
            args.floating_pay_dates[i] = cf.date()
            args.floating_nominals[i] = cf.nominal()
            args.floating_fixing_dates[i] = cf.fixing_date()
            args.floating_accrual_times[i] = cf.accrual_period()
            args.floating_spreads[i] = cf.spread()
            try:
                args.floating_coupons[i] = cf.amount()
            except LibraryException:
                args.floating_coupons[i] = None

    # --- inspectors ---------------------------------------------------------

    def payment_frequency(self) -> Frequency:
        """The higher of the two legs' frequencies.

        # C++ parity: ``paymentFrequency()`` (overnightindexedswap.hpp:119-122).
        """
        return max(self.fixed_schedule().tenor.frequency(), self.floating_schedule().tenor.frequency())

    def overnight_nominals(self) -> list[float]:
        return self.floating_nominals()

    def overnight_schedule(self) -> Schedule:
        return self.floating_schedule()

    def overnight_index(self) -> OvernightIndexProtocol:
        return self._overnight_index

    def overnight_leg(self):  # type: ignore[no-untyped-def]
        return self.floating_leg()

    def payment_lag(self) -> int:
        return self._payment_lag

    def payment_calendar(self) -> Calendar | None:
        """The calendar given to the constructor, or ``None``."""
        return self._payment_calendar

    def telescopic_value_dates(self) -> bool:
        return self._telescopic_value_dates

    def averaging_method(self) -> RateAveraging:
        return self._averaging_method

    def lookback_days(self) -> int | None:
        return self._lookback_days

    def lockout_days(self) -> int:
        return self._lockout_days

    def apply_observation_shift(self) -> bool:
        return self._apply_observation_shift

    def rounding_precision(self) -> int | None:
        return self._rounding_precision

    # --- results ------------------------------------------------------------

    def overnight_leg_bps(self) -> float:
        return self.floating_leg_bps()

    def overnight_leg_npv(self) -> float:
        return self.floating_leg_npv()


__all__ = ["OvernightIndexedSwap"]
