"""YearOnYearInflationSwap — periodic YoY-rate vs fixed-rate inflation swap.

# C++ parity: ql/instruments/yearonyearinflationswap.{hpp,cpp} (v1.43).

The swap exchanges a periodic fixed leg (annual or other tenor) against a
YoY-rate leg whose coupons pay ``N * accrual * (YoY(T_i) + spread)``.
"""

from __future__ import annotations

from typing import cast

from pquantlib import qassert
from pquantlib.cashflows.cash_flow import CashFlow
from pquantlib.cashflows.fixed_rate_leg import fixed_rate_leg
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.indexes.inflation.cpi import InterpolationType
from pquantlib.indexes.inflation.inflation_index import YoYInflationIndex
from pquantlib.instruments.make_yoy_inflation_cap_floor import yoy_inflation_leg
from pquantlib.instruments.swap import Swap, SwapType
from pquantlib.pricingengines.pricing_engine import PricingEngineResults
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendar import Calendar
from pquantlib.time.compounding import Compounding
from pquantlib.time.frequency import Frequency
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule


class YearOnYearInflationSwap(Swap):
    """Year-on-year inflation-indexed swap.

    # C++ parity: ``YearOnYearInflationSwap`` (yearonyearinflationswap.hpp:47-115).

    Both legs are built from their schedules. ``payment_calendar`` moves the
    payments of the year-on-year leg only; those of the fixed leg are moved by
    the calendar of its schedule.

    ``Type`` (Payer / Receiver) refers to the fixed leg.
    """

    def __init__(
        self,
        *,
        type_: SwapType,
        nominal: float,
        fixed_schedule: Schedule,
        fixed_rate: float,
        fixed_day_count: DayCounter,
        yoy_schedule: Schedule,
        yoy_index: YoYInflationIndex,
        observation_lag: Period,
        interpolation: InterpolationType,
        spread: float,
        yoy_day_count: DayCounter,
        payment_calendar: Calendar,
        payment_convention: BusinessDayConvention = BusinessDayConvention.ModifiedFollowing,
    ) -> None:
        # # C++ parity: YearOnYearInflationSwap::YearOnYearInflationSwap
        # # (yearonyearinflationswap.cpp:34-78).
        super().__init__(n_legs=2)
        self._type: SwapType = type_
        self._nominal: float = nominal
        self._fixed_schedule: Schedule = fixed_schedule
        self._fixed_rate: float = fixed_rate
        self._fixed_day_count: DayCounter = fixed_day_count
        self._yoy_schedule: Schedule = yoy_schedule
        self._yoy_index: YoYInflationIndex = yoy_index
        self._observation_lag: Period = observation_lag
        self._interpolation: InterpolationType = interpolation
        self._spread: float = spread
        self._yoy_day_count: DayCounter = yoy_day_count
        self._payment_calendar: Calendar = payment_calendar
        self._payment_convention: BusinessDayConvention = payment_convention

        fixed_leg = fixed_rate_leg(
            fixed_schedule,
            nominals=[nominal],
            rates=[fixed_rate],
            day_counter=fixed_day_count,
            compounding=Compounding.Simple,
            frequency=Frequency.Annual,
            payment_adjustment=payment_convention,
        )
        yoy_leg = cast(
            list[CashFlow],
            yoy_inflation_leg(
                yoy_schedule,
                payment_calendar,
                yoy_index,
                observation_lag,
                interpolation,
                notional=nominal,
                payment_day_counter=yoy_day_count,
                payment_adjustment=payment_convention,
                spread=spread,
            ),
        )

        self._legs = [fixed_leg, yoy_leg]
        # # C++ parity: payer multipliers (yearonyearinflationswap.cpp:71-77).
        if type_ == SwapType.Payer:
            self._payer = [-1.0, +1.0]
        else:
            self._payer = [+1.0, -1.0]

        for cf in yoy_leg:
            cf.register_with(self)

        self._fair_rate: float | None = None
        self._fair_spread: float | None = None

    # ---- inspectors --------------------------------------------------

    def type(self) -> SwapType:
        return self._type

    def nominal(self) -> float:
        return self._nominal

    def fixed_schedule(self) -> Schedule:
        return self._fixed_schedule

    def fixed_rate(self) -> float:
        return self._fixed_rate

    def fixed_day_count(self) -> DayCounter:
        return self._fixed_day_count

    def yoy_schedule(self) -> Schedule:
        return self._yoy_schedule

    def yoy_inflation_index(self) -> YoYInflationIndex:
        return self._yoy_index

    def observation_lag(self) -> Period:
        return self._observation_lag

    def interpolation(self) -> InterpolationType:
        return self._interpolation

    def spread(self) -> float:
        return self._spread

    def yoy_day_count(self) -> DayCounter:
        return self._yoy_day_count

    def payment_calendar(self) -> Calendar:
        return self._payment_calendar

    def payment_convention(self) -> BusinessDayConvention:
        return self._payment_convention

    def fixed_leg(self) -> list[CashFlow]:
        return self._legs[0]

    def yoy_leg(self) -> list[CashFlow]:
        return self._legs[1]

    # ---- results -----------------------------------------------------

    def fixed_leg_npv(self) -> float:
        self.calculate()
        qassert.require(self._leg_npv[0] is not None, "result not available")
        assert self._leg_npv[0] is not None
        return self._leg_npv[0]

    def yoy_leg_npv(self) -> float:
        self.calculate()
        qassert.require(self._leg_npv[1] is not None, "result not available")
        assert self._leg_npv[1] is not None
        return self._leg_npv[1]

    def fair_rate(self) -> float:
        """# C++ parity: ``YearOnYearInflationSwap::fairRate``."""
        self.calculate()
        qassert.require(self._fair_rate is not None, "result not available")
        assert self._fair_rate is not None
        return self._fair_rate

    def fair_spread(self) -> float:
        """# C++ parity: ``YearOnYearInflationSwap::fairSpread``."""
        self.calculate()
        qassert.require(self._fair_spread is not None, "result not available")
        assert self._fair_spread is not None
        return self._fair_spread

    # ---- Instrument interface ----------------------------------------

    def setup_expired(self) -> None:
        """# C++ parity: ``YearOnYearInflationSwap::setupExpired``."""
        super().setup_expired()
        self._fair_rate = None
        self._fair_spread = None

    def fetch_results(self, results: PricingEngineResults) -> None:
        """No engine gives the fair rate or spread itself: they come from the results of the legs.

        # C++ parity: ``YearOnYearInflationSwap::fetchResults``.
        """
        super().fetch_results(results)
        self._fair_rate = self._fair_value(self._fixed_rate, 0)
        self._fair_spread = self._fair_value(self._spread, 1)


__all__ = ["YearOnYearInflationSwap"]
