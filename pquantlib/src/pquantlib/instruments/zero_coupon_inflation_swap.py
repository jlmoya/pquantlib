"""ZeroCouponInflationSwap — single-payment inflation-indexed swap.

# C++ parity: ql/instruments/zerocouponinflationswap.{hpp,cpp} (v1.43).

A ZCIIS exchanges two single cashflows at maturity:

* **Fixed leg** — pays ``N * ((1 + K)^T - 1)`` where ``K`` is the quoted
  fixed rate and ``T`` is the year-fraction from start to maturity.
* **Inflation leg** — pays ``N * (I(T) / I(0) - 1)`` where ``I(T)`` is the
  inflation-index observation at the maturity-lag date and ``I(0)`` is
  the base-date observation.

In this swap, ``Type`` (Payer / Receiver) refers to the *inflation* leg.
"""

from __future__ import annotations

import math

from pquantlib import qassert
from pquantlib.cashflows.cash_flow import CashFlow
from pquantlib.cashflows.simple_cash_flow import SimpleCashFlow
from pquantlib.cashflows.zero_inflation_cashflow import ZeroInflationCashFlow
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.indexes.inflation.cpi import (
    InterpolationType,
    effective_interpolation_type,
)
from pquantlib.indexes.inflation.inflation_index import (
    ZeroInflationIndex,
)
from pquantlib.instruments.swap import BASIS_POINT, Swap, SwapType
from pquantlib.math.ieee import divide, power
from pquantlib.pricingengines.pricing_engine import PricingEngineArguments
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendar import Calendar
from pquantlib.time.date import Date
from pquantlib.time.period import Period


class ZeroCouponInflationSwapArguments(PricingEngineArguments):
    """Engine arguments carrier for ZCIIS.

    # C++ parity: ``ZeroCouponInflationSwap::arguments`` (zerocouponinflationswap.hpp:146-149).
    Carries the fixed rate on top of the inherited Swap::arguments.
    """

    def __init__(self) -> None:
        self.fixed_rate: float = math.nan
        # Inherit-on-demand: Swap.setup_arguments writes legs + payer
        # before the inflation-specific data via super().setup_arguments.
        self.legs: list[list[CashFlow]] = []
        self.payer: list[float] = []


class ZeroCouponInflationSwap(Swap):
    """Zero-coupon inflation-indexed swap.

    # C++ parity: ``ZeroCouponInflationSwap`` (zerocouponinflationswap.{hpp,cpp}).

    Constructor builds the two single-cashflow legs internally and
    populates the Swap-base ``_legs`` / ``_payer`` lists.
    """

    def __init__(
        self,
        *,
        type_: SwapType,
        nominal: float,
        start_date: Date,
        maturity: Date,
        fix_calendar: Calendar,
        fix_convention: BusinessDayConvention,
        day_counter: DayCounter,
        fixed_rate: float,
        index: ZeroInflationIndex,
        observation_lag: Period,
        observation_interpolation: InterpolationType = InterpolationType.Flat,
        adjust_inflation_obs_dates: bool = False,
        inf_calendar: Calendar | None = None,
        inf_convention: BusinessDayConvention | None = None,
    ) -> None:
        # # C++ parity: ZeroCouponInflationSwap::ZeroCouponInflationSwap
        # # (zerocouponinflationswap.cpp:35-115).
        super().__init__(n_legs=2)

        self._type: SwapType = type_
        self._nominal: float = nominal
        self._start_date: Date = start_date
        self._maturity_date: Date = maturity
        self._fix_calendar: Calendar = fix_calendar
        self._fix_convention: BusinessDayConvention = fix_convention
        self._day_counter: DayCounter = day_counter
        self._fixed_rate: float = fixed_rate
        self._index: ZeroInflationIndex = index
        self._observation_lag: Period = observation_lag
        self._observation_interpolation: InterpolationType = observation_interpolation
        self._adjust_inf_obs_dates: bool = adjust_inflation_obs_dates
        self._inf_calendar: Calendar = inf_calendar if inf_calendar is not None else fix_calendar
        self._inf_convention: BusinessDayConvention = (
            inf_convention if inf_convention is not None else fix_convention
        )

        availability_lag = index.availability_lag()
        if effective_interpolation_type(observation_interpolation) == InterpolationType.Linear:
            index_period = Period.from_frequency(index.frequency())
            qassert.require(
                observation_lag - index_period >= availability_lag,
                f"inconsistency between swap observation lag {observation_lag}, interpolated index period "
                f"{index_period} and index availability {availability_lag}: need (obsLag-index period) >= availLag",
            )
        else:
            qassert.require(
                availability_lag <= observation_lag,
                "index tries to observe inflation fixings that do not yet exist:  availability lag "
                f"{availability_lag} versus obs lag = {observation_lag}",
            )

        inf_pay_date = self._inf_calendar.adjust(maturity, self._inf_convention)
        fixed_pay_date = self._fix_calendar.adjust(maturity, self._fix_convention)

        # # C++ parity: the inflation leg is a single ZeroInflationCashFlow
        # # with growthOnly=true (swaps exchange growth, not notionals).
        inflation_cf = ZeroInflationCashFlow(
            nominal,
            index,
            observation_interpolation,
            start_date,
            maturity,
            observation_lag,
            inf_pay_date,
            growth_only=True,
        )
        self._base_date: Date = inflation_cf.base_date()
        self._obs_date: Date = inflation_cf.fixing_date()

        # # Fixed leg: a SimpleCashFlow paying N * ((1+K)^T - 1) at the
        # # fixed-leg payment date.
        t = day_counter.year_fraction(start_date, maturity)
        fixed_amount = nominal * (power(1.0 + fixed_rate, t) - 1.0)
        fixed_cf = SimpleCashFlow(fixed_amount, fixed_pay_date)

        self._legs = [[fixed_cf], [inflation_cf]]
        # # C++ parity: payer multipliers (zerocouponinflationswap.cpp:103-114).
        if type_ == SwapType.Payer:
            self._payer = [+1.0, -1.0]
        else:
            self._payer = [-1.0, +1.0]

        # Register the inflation cashflow (the fixed amount is static; the
        # inflation cashflow's amount depends on the index forecast curve).
        inflation_cf.register_with(self)

    # ---- inspectors --------------------------------------------------

    def type(self) -> SwapType:
        """``Payer``/``Receiver`` refers to the inflation leg."""
        return self._type

    def nominal(self) -> float:
        return self._nominal

    def start_date(self) -> Date:
        return self._start_date

    def maturity_date(self) -> Date:
        return self._maturity_date

    def fixed_calendar(self) -> Calendar:
        return self._fix_calendar

    def fixed_convention(self) -> BusinessDayConvention:
        return self._fix_convention

    def day_counter(self) -> DayCounter:
        return self._day_counter

    def fixed_rate(self) -> float:
        return self._fixed_rate

    def inflation_index(self) -> ZeroInflationIndex:
        return self._index

    def observation_lag(self) -> Period:
        return self._observation_lag

    def observation_interpolation(self) -> InterpolationType:
        return self._observation_interpolation

    def adjust_observation_dates(self) -> bool:
        return self._adjust_inf_obs_dates

    def inflation_calendar(self) -> Calendar:
        return self._inf_calendar

    def inflation_convention(self) -> BusinessDayConvention:
        return self._inf_convention

    def fixed_leg(self) -> list[CashFlow]:
        return self._legs[0]

    def inflation_leg(self) -> list[CashFlow]:
        return self._legs[1]

    # ---- results -----------------------------------------------------

    def fixed_leg_bps(self) -> float:
        """Change of the fixed leg's value for a basis point more in the fixed rate.

        ``leg_bps(0)`` is zero: the fixed leg is a simple cash flow, whose amount compounds the rate.

        # C++ parity: ``ZeroCouponInflationSwap::fixedLegBPS`` (zerocouponinflationswap.cpp:140-157).
        """
        self.calculate()
        end_discount = self._end_discounts[0]
        qassert.require(
            end_discount is not None, "cannot calculate fixedLegBPS because end discount is not populated"
        )
        assert end_discount is not None
        t = self._day_counter.year_fraction(self._start_date, self._maturity_date)
        growth = power(1.0 + self._fixed_rate + BASIS_POINT, t) - power(1.0 + self._fixed_rate, t)
        return self._payer[0] * end_discount * self._nominal * growth

    def fixed_leg_npv(self) -> float:
        self.calculate()
        qassert.require(self._leg_npv[0] is not None, "result not available")
        assert self._leg_npv[0] is not None
        return self._leg_npv[0]

    def inflation_leg_npv(self) -> float:
        self.calculate()
        qassert.require(self._leg_npv[1] is not None, "result not available")
        assert self._leg_npv[1] is not None
        return self._leg_npv[1]

    def fair_rate(self) -> float:
        """``K`` such that NPV is zero for this instrument given current curves.

        # C++ parity: ``ZeroCouponInflationSwap::fairRate``
        # (zerocouponinflationswap.cpp:118-138). Needs no pricing engine:
        # it comes from the inflation cashflow's growth amount only,
        #   growth = inflation_cf.amount / nominal + 1.0
        #   fair_rate = growth^(1/T) - 1
        """
        inflation_cf = self._legs[1][0]
        growth = inflation_cf.amount() / self._nominal + 1.0
        t = self._day_counter.year_fraction(self._start_date, self._maturity_date)
        return power(growth, divide(1.0, t)) - 1.0


__all__ = [
    "ZeroCouponInflationSwap",
    "ZeroCouponInflationSwapArguments",
]
