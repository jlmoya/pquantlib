"""YoYInflationCapFloor — YoY inflation cap / floor / collar instrument.

# C++ parity: ql/instruments/inflationcapfloor.{hpp,cpp} (v1.42.1).

Three concrete shapes (mirroring C++):

- ``YoYInflationCap`` — pays ``max(YoY(T_i) - K_cap, 0) * nominal * gearing
  * accrual_period`` discounted on a nominal curve.
- ``YoYInflationFloor`` — pays ``max(K_floor - YoY(T_i), 0) * ...``.
- ``YoYInflationCollar`` — long cap + short floor, with two strike vectors.

``YoYInflationCapFloor`` takes a leg of YoY-inflation cashflows + cap/floor
strike vectors. Each strike vector is repeated up to leg length if shorter
(matches C++).
"""

from __future__ import annotations

from collections.abc import Sequence
from enum import IntEnum
from typing import TYPE_CHECKING

from pquantlib import qassert
from pquantlib.cashflows.cash_flow import CashFlow
from pquantlib.cashflows.cash_flows import CashFlows
from pquantlib.cashflows.yoy_inflation_coupon import YoYInflationCoupon
from pquantlib.instruments.cap_floor import check_lengths, repeat_last
from pquantlib.instruments.instrument import Instrument, InstrumentResults
from pquantlib.math import ieee
from pquantlib.pricingengines.pricing_engine import PricingEngineArguments
from pquantlib.time.date import Date
from pquantlib.utilities.data_formatters import ordinal

if TYPE_CHECKING:
    from pquantlib.termstructures.inflation.yoy_inflation_term_structure import YoYInflationTermStructure
    from pquantlib.termstructures.protocols import YieldTermStructureProtocol

# Sentinel for "not applicable" cap/floor rates (mirrors CapFloor.NULL_RATE
# from L4-E). Engines compare against this via math.isnan.
NULL_RATE: float = float("nan")


class YoYInflationCapFloorType(IntEnum):
    """Cap / Floor / Collar.

    # C++ parity: ``YoYInflationCapFloor::Type`` (inflationcapfloor.hpp:57).
    """

    Cap = 0
    Floor = 1
    Collar = 2

    def __str__(self) -> str:
        return f"YoYInflation{self.name}"


class YoYInflationCapFloorArguments(PricingEngineArguments):
    """Engine arguments carrier for YoY cap/floor.

    # C++ parity: ``YoYInflationCapFloor::arguments`` (inflationcapfloor.hpp:133-149).
    """

    def __init__(self) -> None:
        self.type: YoYInflationCapFloorType = YoYInflationCapFloorType.Cap
        self.start_dates: list[Date] = []
        self.fixing_dates: list[Date] = []
        self.pay_dates: list[Date] = []
        self.accrual_times: list[float] = []
        self.cap_rates: list[float] = []
        self.floor_rates: list[float] = []
        self.gearings: list[float] = []
        self.spreads: list[float] = []
        self.nominals: list[float] = []

    def validate(self) -> None:
        # # C++ parity: YoYInflationCapFloor::arguments::validate (inflationcapfloor.cpp:181-212).
        check_lengths(
            len(self.start_dates),
            {
                "pay dates": len(self.pay_dates),
                "accrual times": len(self.accrual_times),
                "cap rates": (
                    None if self.type == YoYInflationCapFloorType.Floor else len(self.cap_rates)
                ),
                "floor rates": (
                    None if self.type == YoYInflationCapFloorType.Cap else len(self.floor_rates)
                ),
                "gearings": len(self.gearings),
                "spreads": len(self.spreads),
                "nominals": len(self.nominals),
            },
        )


class YoYInflationCapFloorResults(InstrumentResults):
    """Results carrier for YoY cap/floor.

    # C++ parity: ``YoYInflationCapFloor::results`` is just the standard
    # ``Instrument::results`` plus the engine's ``additionalResults``.
    """


class YoYInflationCapFloor(Instrument):
    """Abstract YoY cap/floor instrument.

    # C++ parity: ``class YoYInflationCapFloor : public Instrument``
    # (inflationcapfloor.hpp:55-98).
    """

    def __init__(
        self,
        type_: YoYInflationCapFloorType,
        yoy_leg: Sequence[CashFlow],
        cap_rates: Sequence[float] | None = None,
        floor_rates: Sequence[float] | None = None,
    ) -> None:
        # # C++ parity: YoYInflationCapFloor::YoYInflationCapFloor
        # # (inflationcapfloor.cpp:44-67).
        super().__init__()
        self._type: YoYInflationCapFloorType = type_
        self._yoy_leg: list[CashFlow] = list(yoy_leg)
        n = len(self._yoy_leg)
        self._cap_rates: list[float] = (
            list(cap_rates or [])
            if type_ == YoYInflationCapFloorType.Floor
            else repeat_last(cap_rates, n, "no cap rates given")
        )
        self._floor_rates: list[float] = (
            list(floor_rates or [])
            if type_ == YoYInflationCapFloorType.Cap
            else repeat_last(floor_rates, n, "no floor rates given")
        )

        # # C++ parity: registerWith every leg cashflow.
        for cf in self._yoy_leg:
            cf.register_with(self)

    @classmethod
    def from_strikes(
        cls,
        type_: YoYInflationCapFloorType,
        yoy_leg: Sequence[CashFlow],
        strikes: Sequence[float],
    ) -> YoYInflationCapFloor:
        """Single-strike-vector constructor (Cap or Floor only).

        # C++ parity: ``YoYInflationCapFloor::YoYInflationCapFloor(Type, Leg,
        # const std::vector<Rate>&)`` (inflationcapfloor.cpp:69-92).
        """
        qassert.require(len(strikes) > 0, "no strikes given")
        if type_ == YoYInflationCapFloorType.Cap:
            return cls(type_, yoy_leg, cap_rates=list(strikes), floor_rates=None)
        if type_ == YoYInflationCapFloorType.Floor:
            return cls(type_, yoy_leg, cap_rates=None, floor_rates=list(strikes))
        qassert.fail("only Cap/Floor types allowed in this constructor")

    # --- Instrument interface ------------------------------------------

    def is_expired(self) -> bool:
        """Expired iff every cashflow has occurred.

        # C++ parity: YoYInflationCapFloor::isExpired (inflationcapfloor.cpp:94-99).
        """
        return all(cf.has_occurred() for cf in self._yoy_leg)

    def setup_arguments(self, args: PricingEngineArguments) -> None:
        """Fill the YoY cap/floor argument carrier.

        # C++ parity: YoYInflationCapFloor::setupArguments
        # (inflationcapfloor.cpp:133-179).
        """
        qassert.require(
            isinstance(args, YoYInflationCapFloorArguments),
            "wrong argument type",
        )
        assert isinstance(args, YoYInflationCapFloorArguments)

        n = len(self._yoy_leg)
        args.type = self._type
        args.start_dates = [Date()] * n
        args.fixing_dates = [Date()] * n
        args.pay_dates = [Date()] * n
        args.accrual_times = [0.0] * n
        args.nominals = [0.0] * n
        args.gearings = [0.0] * n
        args.spreads = [0.0] * n
        args.cap_rates = [NULL_RATE] * n
        args.floor_rates = [NULL_RATE] * n

        for i, coupon in enumerate(self._yoy_leg):
            qassert.require(isinstance(coupon, YoYInflationCoupon), "non-YoYInflationCoupon given")
            assert isinstance(coupon, YoYInflationCoupon)
            args.start_dates[i] = coupon.accrual_start_date()
            args.fixing_dates[i] = coupon.fixing_date()
            args.pay_dates[i] = coupon.date()
            args.accrual_times[i] = coupon.accrual_period()
            args.nominals[i] = coupon.nominal()
            gearing = coupon.gearing()
            spread = coupon.spread()
            args.gearings[i] = gearing
            args.spreads[i] = spread
            if self._type in (
                YoYInflationCapFloorType.Cap,
                YoYInflationCapFloorType.Collar,
            ):
                args.cap_rates[i] = ieee.divide(self._cap_rates[i] - spread, gearing)
            if self._type in (
                YoYInflationCapFloorType.Floor,
                YoYInflationCapFloorType.Collar,
            ):
                args.floor_rates[i] = ieee.divide(self._floor_rates[i] - spread, gearing)

    # --- inspectors ----------------------------------------------------

    def type(self) -> YoYInflationCapFloorType:
        return self._type

    def cap_rates(self) -> list[float]:
        return list(self._cap_rates)

    def floor_rates(self) -> list[float]:
        return list(self._floor_rates)

    def yoy_leg(self) -> list[CashFlow]:
        return list(self._yoy_leg)

    def start_date(self) -> Date:
        """The first accrual start date of the leg.

        # C++ parity: YoYInflationCapFloor::startDate (inflationcapfloor.cpp:101-103).
        """
        return CashFlows.start_date(self._yoy_leg)

    def maturity_date(self) -> Date:
        """The last accrual end date of the leg.

        # C++ parity: YoYInflationCapFloor::maturityDate (inflationcapfloor.cpp:105-107).
        """
        return CashFlows.maturity_date(self._yoy_leg)

    def last_yoy_inflation_coupon(self) -> YoYInflationCoupon | None:
        """The last cash flow if it is a year-on-year inflation coupon.

        # C++ parity: YoYInflationCapFloor::lastYoYInflationCoupon (inflationcapfloor.cpp:109-115).
        """
        last = self._yoy_leg[-1] if self._yoy_leg else None
        return last if isinstance(last, YoYInflationCoupon) else None

    def atm_rate(self, discount_curve: YieldTermStructureProtocol) -> float:
        """The strike at which the leg is worth the same as a fixed one.

        # C++ parity: YoYInflationCapFloor::atmRate (inflationcapfloor.cpp:214-217).
        """
        return CashFlows.atm_rate(
            self._yoy_leg, discount_curve, False, discount_curve.reference_date()
        )

    def implied_volatility(
        self,
        price: float,
        yoy_curve: YoYInflationTermStructure,
        guess: float,
        accuracy: float = 1.0e-4,
        max_evaluations: int = 100,
        min_vol: float = 1.0e-7,
        max_vol: float = 4.0,
    ) -> float:
        """Always refused, as in C++."""
        qassert.fail("not implemented yet")

    def optionlet(self, n: int) -> YoYInflationCapFloor:
        """Return the n-th period as a new YoYInflationCapFloor.

        # C++ parity: YoYInflationCapFloor::optionlet (inflationcapfloor.cpp:117-131).
        """
        qassert.require(
            0 <= n < len(self._yoy_leg),
            f"{ordinal(n + 1)} optionlet does not exist, only {len(self._yoy_leg)}",
        )
        single = [self._yoy_leg[n]]
        cap: list[float] | None = None
        floor: list[float] | None = None
        if self._type in (YoYInflationCapFloorType.Cap, YoYInflationCapFloorType.Collar):
            cap = [self._cap_rates[n]]
        if self._type in (YoYInflationCapFloorType.Floor, YoYInflationCapFloorType.Collar):
            floor = [self._floor_rates[n]]
        return YoYInflationCapFloor(self._type, single, cap_rates=cap, floor_rates=floor)


class YoYInflationCap(YoYInflationCapFloor):
    """Concrete YoY cap. # C++ parity: inflationcapfloor.hpp:102-108."""

    def __init__(
        self,
        yoy_leg: Sequence[CashFlow],
        strikes: Sequence[float],
    ) -> None:
        super().__init__(
            YoYInflationCapFloorType.Cap,
            yoy_leg,
            cap_rates=list(strikes),
            floor_rates=None,
        )


class YoYInflationFloor(YoYInflationCapFloor):
    """Concrete YoY floor. # C++ parity: inflationcapfloor.hpp:112-118."""

    def __init__(
        self,
        yoy_leg: Sequence[CashFlow],
        strikes: Sequence[float],
    ) -> None:
        super().__init__(
            YoYInflationCapFloorType.Floor,
            yoy_leg,
            cap_rates=None,
            floor_rates=list(strikes),
        )


class YoYInflationCollar(YoYInflationCapFloor):
    """Concrete YoY collar (long cap + short floor).

    # C++ parity: inflationcapfloor.hpp:122-129.
    """

    def __init__(
        self,
        yoy_leg: Sequence[CashFlow],
        cap_rates: Sequence[float],
        floor_rates: Sequence[float],
    ) -> None:
        super().__init__(
            YoYInflationCapFloorType.Collar,
            yoy_leg,
            cap_rates=list(cap_rates),
            floor_rates=list(floor_rates),
        )


__all__ = [
    "NULL_RATE",
    "YoYInflationCap",
    "YoYInflationCapFloor",
    "YoYInflationCapFloorArguments",
    "YoYInflationCapFloorResults",
    "YoYInflationCapFloorType",
    "YoYInflationCollar",
    "YoYInflationFloor",
]
