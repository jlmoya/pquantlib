"""CPISwap — zero-inflation-indexed-ratio-with-base vs floating+spread swap.

# C++ parity: ql/instruments/cpiswap.{hpp,cpp} (v1.43).

A CPISwap has two legs:

* **CPI leg** — ``fixed_rate * CPI(i) / CPI(base)`` coupons and the inflated notional, or
  only its growth with ``subtract_inflation_nominal``.
* **Float leg** — Ibor coupons plus a spread, and the notional or its difference to the
  inflation notional.

``Type`` (Payer/Receiver) refers to the *floating* leg.
"""

from __future__ import annotations

import math

from pquantlib import qassert
from pquantlib.cashflows.cash_flow import CashFlow
from pquantlib.cashflows.cpi_coupon import CPILeg
from pquantlib.cashflows.ibor_coupon import IborLeg
from pquantlib.cashflows.simple_cash_flow import SimpleCashFlow
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.indexes.inflation.cpi import InterpolationType
from pquantlib.indexes.inflation.inflation_index import ZeroInflationIndex
from pquantlib.instruments.swap import Swap, SwapArguments, SwapResults, SwapType
from pquantlib.pricingengines.pricing_engine import PricingEngineResults
from pquantlib.termstructures.protocols import IborIndexProtocol
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule


class CPISwapArguments(SwapArguments):
    """# C++ parity: ``CPISwap::arguments``; ``CPISwap::setupArguments`` leaves both as they are."""

    def __init__(self) -> None:
        super().__init__()
        self.type: SwapType = SwapType.Receiver
        self.nominal: float | None = None


class CPISwapResults(SwapResults):
    """# C++ parity: ``CPISwap::results``."""

    def __init__(self) -> None:
        super().__init__()
        self.fair_rate: float | None = None
        self.fair_spread: float | None = None

    def reset(self) -> None:
        super().reset()
        self.fair_rate = None
        self.fair_spread = None


class CPISwap(Swap):
    """Zero-inflation-indexed swap (fixed*CPI/base) vs floating+spread.

    # C++ parity: ``CPISwap`` (cpiswap.{hpp,cpp}).
    """

    def __init__(
        self,
        *,
        type_: SwapType,
        nominal: float,
        subtract_inflation_nominal: bool,
        # Float leg parameters (carried for inspectors)
        spread: float,
        float_day_count: DayCounter,
        float_schedule: Schedule,
        float_payment_roll: BusinessDayConvention,
        fixing_days: int,
        float_index: IborIndexProtocol,
        # Fixed leg parameters
        fixed_rate: float,
        base_cpi: float,
        fixed_day_count: DayCounter,
        fixed_schedule: Schedule,
        fixed_payment_roll: BusinessDayConvention,
        observation_lag: Period,
        fixed_index: ZeroInflationIndex,
        observation_interpolation: InterpolationType = InterpolationType.Flat,
        inflation_nominal: float | None = None,
    ) -> None:
        # # C++ parity: CPISwap::CPISwap (cpiswap.cpp:37-130).
        super().__init__(n_legs=2)
        self._type: SwapType = type_
        self._nominal: float = nominal
        self._subtract_inflation_nominal: bool = subtract_inflation_nominal
        self._spread: float = spread
        self._float_day_count: DayCounter = float_day_count
        self._float_schedule: Schedule = float_schedule
        self._float_payment_roll: BusinessDayConvention = float_payment_roll
        self._fixing_days: int = fixing_days
        self._float_index: IborIndexProtocol = float_index
        self._fixed_rate: float = fixed_rate
        self._base_cpi: float = base_cpi
        self._fixed_day_count: DayCounter = fixed_day_count
        self._fixed_schedule: Schedule = fixed_schedule
        self._fixed_payment_roll: BusinessDayConvention = fixed_payment_roll
        self._fixed_index: ZeroInflationIndex = fixed_index
        self._observation_lag: Period = observation_lag
        self._observation_interpolation: InterpolationType = observation_interpolation
        self._inflation_nominal: float = (
            inflation_nominal if inflation_nominal is not None else nominal
        )

        qassert.require(len(float_schedule) > 0, "empty float schedule")
        qassert.require(len(fixed_schedule) > 0, "empty fixed schedule")

        floating_leg: list[CashFlow] = []
        if len(float_schedule) > 1:
            floating_leg = (
                IborLeg(float_schedule, float_index)
                .with_notionals(nominal)
                .with_spreads(spread)
                .with_payment_day_counter(float_day_count)
                .with_payment_adjustment(float_payment_roll)
                .with_fixing_days(fixing_days)
                .build()
            )

        if (
            len(float_schedule) == 1
            or not subtract_inflation_nominal
            or math.fabs(nominal - self._inflation_nominal) > 0.00001
        ):
            if len(float_schedule) == 1:  # no coupons
                pay_notional = float_schedule.calendar.adjust(float_schedule.date(0), float_payment_roll)
            else:
                pay_notional = floating_leg[-1].date()
            float_amount = nominal - self._inflation_nominal if subtract_inflation_nominal else nominal
            floating_leg.append(SimpleCashFlow(float_amount, pay_notional))

        # a CPILeg knows about zero legs and the inflation notional
        cpi_leg = (
            CPILeg(fixed_schedule, fixed_index, base_cpi, observation_lag)
            .with_notionals(self._inflation_nominal)
            .with_fixed_rates(fixed_rate)
            .with_payment_day_counter(fixed_day_count)
            .with_payment_adjustment(fixed_payment_roll)
            .with_observation_interpolation(observation_interpolation)
            .with_subtract_inflation_nominal(subtract_inflation_nominal)
            .build()
        )
        self._legs = [cpi_leg, floating_leg]
        # # C++ parity: payer multipliers (cpiswap.cpp:123-129). Note the
        # # inversion vs ZCIIS — here Payer means *floating leg* is paid.
        if type_ == SwapType.Payer:
            self._payer = [+1.0, -1.0]
        else:
            self._payer = [-1.0, +1.0]

        for cf in self._legs[0]:
            cf.register_with(self)
        for cf in self._legs[1]:
            cf.register_with(self)

        self._fair_rate: float | None = None
        self._fair_spread: float | None = None

    # ---- inspectors --------------------------------------------------

    def type(self) -> SwapType:
        return self._type

    def nominal(self) -> float:
        return self._nominal

    def subtract_inflation_nominal(self) -> bool:
        return self._subtract_inflation_nominal

    # Float-side
    def spread(self) -> float:
        return self._spread

    def float_day_count(self) -> DayCounter:
        return self._float_day_count

    def float_schedule(self) -> Schedule:
        return self._float_schedule

    def float_payment_roll(self) -> BusinessDayConvention:
        return self._float_payment_roll

    def fixing_days(self) -> int:
        return self._fixing_days

    def float_index(self) -> IborIndexProtocol:
        return self._float_index

    # Fixed-side
    def fixed_rate(self) -> float:
        return self._fixed_rate

    def base_cpi(self) -> float:
        return self._base_cpi

    def fixed_day_count(self) -> DayCounter:
        return self._fixed_day_count

    def fixed_schedule(self) -> Schedule:
        return self._fixed_schedule

    def fixed_payment_roll(self) -> BusinessDayConvention:
        return self._fixed_payment_roll

    def observation_lag(self) -> Period:
        return self._observation_lag

    def fixed_index(self) -> ZeroInflationIndex:
        return self._fixed_index

    def observation_interpolation(self) -> InterpolationType:
        return self._observation_interpolation

    def inflation_nominal(self) -> float:
        return self._inflation_nominal

    # legs
    def cpi_leg(self) -> list[CashFlow]:
        return self._legs[0]

    def float_leg(self) -> list[CashFlow]:
        return self._legs[1]

    # ---- results -----------------------------------------------------

    def fixed_leg_npv(self) -> float:
        self.calculate()
        qassert.require(self._leg_npv[0] is not None, "result not available")
        assert self._leg_npv[0] is not None
        return self._leg_npv[0]

    def float_leg_npv(self) -> float:
        self.calculate()
        qassert.require(self._leg_npv[1] is not None, "result not available")
        assert self._leg_npv[1] is not None
        return self._leg_npv[1]

    def fair_rate(self) -> float:
        """# C++ parity: ``CPISwap::fairRate``."""
        self.calculate()
        qassert.require(self._fair_rate is not None, "result not available")
        assert self._fair_rate is not None
        return self._fair_rate

    def fair_spread(self) -> float:
        """# C++ parity: ``CPISwap::fairSpread``."""
        self.calculate()
        qassert.require(self._fair_spread is not None, "result not available")
        assert self._fair_spread is not None
        return self._fair_spread

    # ---- Instrument interface ----------------------------------------

    def setup_expired(self) -> None:
        """# C++ parity: ``CPISwap::setupExpired``."""
        super().setup_expired()
        self._fair_rate = None
        self._fair_spread = None

    def fetch_results(self, results: PricingEngineResults) -> None:
        """A fair rate or spread that the engine does not give comes from the results of the legs.

        # C++ parity: ``CPISwap::fetchResults``.
        """
        super().fetch_results(results)
        given = isinstance(results, CPISwapResults)
        self._fair_rate = results.fair_rate if given else None
        self._fair_spread = results.fair_spread if given else None
        if self._fair_rate is None:
            self._fair_rate = self._fair_value_if_sensitive(self._fixed_rate, 0)
        if self._fair_spread is None:
            self._fair_spread = self._fair_value_if_sensitive(self._spread, 1)


__all__ = ["CPISwap", "CPISwapArguments", "CPISwapResults"]
