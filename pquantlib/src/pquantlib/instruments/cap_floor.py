"""CapFloor — interest-rate caps, floors, and collars.

# C++ parity: ql/instruments/capfloor.{hpp,cpp} (v1.42.1).

Three concrete shapes:

- ``Cap`` — pays ``max(L_i - K_cap, 0)`` per coupon period.
- ``Floor`` — pays ``max(K_floor - L_i, 0)`` per coupon period.
- ``Collar`` — long cap + short floor (or vice versa) — built via the
  multi-strike base constructor.

The C++ class uses a single multi-strike constructor with two rate
vectors (``capRates`` and ``floorRates``) and an enum to disambiguate.
The two-strike constructor extends the strikes vector to leg length
if it's shorter (per-coupon repeating with the last element). The
Python port mirrors the same semantics.

``optionlet(i)`` returns a ``CapFloor`` of a single cash flow.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from enum import IntEnum
from typing import TYPE_CHECKING

from pquantlib import qassert
from pquantlib.cashflows.cash_flows import CashFlows
from pquantlib.cashflows.floating_rate_coupon import FloatingRateCoupon
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.instruments.instrument import Instrument, InstrumentResults
from pquantlib.math import ieee
from pquantlib.math.solvers1d.newton_safe import NewtonSafe
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.pricing_engine import PricingEngineArguments
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.volatility_type import VolatilityType
from pquantlib.time.date import Date
from pquantlib.utilities.data_formatters import ordinal

if TYPE_CHECKING:
    from pquantlib.cashflows.cash_flow import CashFlow
    from pquantlib.termstructures.protocols import (
        IborIndexProtocol,
        OvernightIndexProtocol,
        YieldTermStructureProtocol,
    )


# Sentinel used in the CapFloor argument carrier to signal "not
# applicable" (e.g. ``cap_rates`` on a Floor). C++ uses
# ``Null<Rate>()`` which is ``std::numeric_limits<Real>::max()``.
NULL_RATE: float = float("nan")


def check_lengths(start_dates: int, others: Mapping[str, int | None]) -> None:
    """Every list of the arguments needs an entry for each start date; ``None`` stands for one that is not used."""
    for name, size in others.items():
        qassert.require(
            size is None or size == start_dates,
            f"number of start dates ({start_dates}) different from that of {name} ({size})",
        )


def repeat_last(rates: Sequence[float] | None, count: int, none_given: str) -> list[float]:
    """The rates, the last one repeated until there are ``count``."""
    result = list(rates or [])
    qassert.require(len(result) > 0, none_given)
    return result + result[-1:] * (count - len(result))


class CapFloorType(IntEnum):
    """Cap / Floor / Collar.

    # C++ parity: ``CapFloor::Type`` in capfloor.hpp:57 (v1.42.1).
    """

    Cap = 0
    Floor = 1
    Collar = 2

    def __str__(self) -> str:
        return self.name


class CapFloorArguments(PricingEngineArguments):
    """Engine arguments carrier.

    # C++ parity: ``CapFloor::arguments`` in capfloor.hpp:138-154.

    Engines (Black, Bachelier, AnalyticCapFloor) read these to compute
    per-optionlet prices and accumulate the total NPV.
    """

    def __init__(self) -> None:
        self.type: CapFloorType = CapFloorType.Cap
        self.start_dates: list[Date] = []
        self.fixing_dates: list[Date] = []
        self.end_dates: list[Date] = []
        self.accrual_times: list[float] = []
        self.cap_rates: list[float] = []
        self.floor_rates: list[float] = []
        self.forwards: list[float] = []
        self.gearings: list[float] = []
        self.spreads: list[float] = []
        self.nominals: list[float] = []
        # IborIndex pointer per coupon (used by Gaussian1d-type engines;
        # plain Black/Bachelier ignore it).
        self.indexes: list[IborIndexProtocol | OvernightIndexProtocol | None] = []

    def validate(self) -> None:
        # # C++ parity: CapFloor::arguments::validate (capfloor.cpp:278-313).
        check_lengths(
            len(self.start_dates),
            {
                "end dates": len(self.end_dates),
                "accrual times": len(self.accrual_times),
                "cap rates": None if self.type == CapFloorType.Floor else len(self.cap_rates),
                "floor rates": None if self.type == CapFloorType.Cap else len(self.floor_rates),
                "gearings": len(self.gearings),
                "spreads": len(self.spreads),
                "nominals": len(self.nominals),
                "forwards": len(self.forwards),
            },
        )


class CapFloorResults(InstrumentResults):
    """Engine results carrier for CapFloor.

    # C++ parity: ``CapFloor::results`` is just the standard
    # ``Instrument::results`` plus the engine's ``additionalResults``
    # map — both already provided by ``InstrumentResults``.
    """


class CapFloor(Instrument):
    """Abstract base for cap-like instruments.

    # C++ parity: ``class CapFloor : public Instrument`` (capfloor.hpp:55-104).

    Instantiable: C++ exposes a public 2-arg + 3-arg constructor;
    PQuantLib follows the same — see :class:`Cap`, :class:`Floor`,
    :class:`Collar` for the type-specialised convenience subclasses.
    """

    def __init__(
        self,
        type_: CapFloorType,
        floating_leg: Sequence[CashFlow],
        cap_rates: Sequence[float] | None = None,
        floor_rates: Sequence[float] | None = None,
    ) -> None:
        # # C++ parity: CapFloor::CapFloor (capfloor.cpp:124-147).
        super().__init__()
        self._type: CapFloorType = type_
        self._floating_leg: list[CashFlow] = list(floating_leg)
        n = len(self._floating_leg)
        self._cap_rates: list[float] = (
            list(cap_rates or [])
            if type_ == CapFloorType.Floor
            else repeat_last(cap_rates, n, "no cap rates given")
        )
        self._floor_rates: list[float] = (
            list(floor_rates or [])
            if type_ == CapFloorType.Cap
            else repeat_last(floor_rates, n, "no floor rates given")
        )

        # # C++ parity: registerWith every leg cashflow.
        for cf in self._floating_leg:
            cf.register_with(self)
        ObservableSettings().register_with(self)

    @classmethod
    def from_strikes(
        cls,
        type_: CapFloorType,
        floating_leg: Sequence[CashFlow],
        strikes: Sequence[float],
    ) -> CapFloor:
        """Construct a Cap or Floor (not Collar) from a single strike vector.

        # C++ parity: ``CapFloor::CapFloor(Type, Leg, const std::vector<Rate>&)``
        # in capfloor.cpp:149-170. Disallows Collar (which needs two vectors).
        """
        qassert.require(len(strikes) > 0, "no strikes given")
        if type_ == CapFloorType.Cap:
            return cls(type_, floating_leg, cap_rates=list(strikes), floor_rates=None)
        if type_ == CapFloorType.Floor:
            return cls(type_, floating_leg, cap_rates=None, floor_rates=list(strikes))
        qassert.fail("only Cap/Floor types allowed in this constructor")

    # --- Instrument interface ---------------------------------------------

    def is_expired(self) -> bool:
        """Expired iff every cashflow has occurred.

        # C++ parity: CapFloor::isExpired (capfloor.cpp:172-177).
        """
        return all(cf.has_occurred() for cf in self._floating_leg)

    def setup_arguments(self, args: PricingEngineArguments) -> None:
        """Fill the engine argument carrier from leg + strike vectors.

        # C++ parity: CapFloor::setupArguments (capfloor.cpp:210-269).
        """
        qassert.require(
            isinstance(args, CapFloorArguments),
            "wrong argument type",
        )
        assert isinstance(args, CapFloorArguments)

        n = len(self._floating_leg)
        args.type = self._type
        args.start_dates = [Date()] * n
        args.fixing_dates = [Date()] * n
        args.end_dates = [Date()] * n
        args.accrual_times = [0.0] * n
        args.forwards = [0.0] * n
        args.nominals = [0.0] * n
        args.gearings = [0.0] * n
        args.cap_rates = [NULL_RATE] * n
        args.floor_rates = [NULL_RATE] * n
        args.spreads = [0.0] * n
        args.indexes = [None] * n

        today = ObservableSettings().evaluation_date_or_today()
        for i, cf in enumerate(self._floating_leg):
            qassert.require(
                isinstance(cf, FloatingRateCoupon),
                "non-FloatingRateCoupon given",
            )
            assert isinstance(cf, FloatingRateCoupon)
            coupon = cf
            args.start_dates[i] = coupon.accrual_start_date()
            args.fixing_dates[i] = coupon.fixing_date()
            args.end_dates[i] = coupon.date()
            args.accrual_times[i] = coupon.accrual_period()

            # A coupon that is already paid may have no fixing on record.
            args.forwards[i] = (
                coupon.adjusted_fixing() if args.end_dates[i] >= today else NULL_RATE
            )

            args.nominals[i] = coupon.nominal()
            gearing = coupon.gearing()
            spread = coupon.spread()
            args.gearings[i] = gearing
            args.spreads[i] = spread

            if self._type in (CapFloorType.Cap, CapFloorType.Collar):
                args.cap_rates[i] = ieee.divide(self._cap_rates[i] - spread, gearing)
            if self._type in (CapFloorType.Floor, CapFloorType.Collar):
                args.floor_rates[i] = ieee.divide(self._floor_rates[i] - spread, gearing)

            args.indexes[i] = coupon.index()

    def deep_update(self) -> None:
        """Forward deep-update through the leg, then notify observers.

        # C++ parity: CapFloor::deepUpdate (capfloor.cpp:271-276).
        """
        for flow in self._floating_leg:
            flow.deep_update()
        self.update()

    # --- inspectors -------------------------------------------------------

    def type(self) -> CapFloorType:
        return self._type

    def cap_rates(self) -> list[float]:
        return list(self._cap_rates)

    def floor_rates(self) -> list[float]:
        return list(self._floor_rates)

    def floating_leg(self) -> list[CashFlow]:
        return list(self._floating_leg)

    def start_date(self) -> Date:
        """The first accrual start date of the leg.

        # C++ parity: CapFloor::startDate (capfloor.cpp:179-181).
        """
        return CashFlows.start_date(self._floating_leg)

    def maturity_date(self) -> Date:
        """The last accrual end date of the leg.

        # C++ parity: CapFloor::maturityDate (capfloor.cpp:183-185).
        """
        return CashFlows.maturity_date(self._floating_leg)

    def last_floating_rate_coupon(self) -> FloatingRateCoupon | None:
        """The last cashflow if it's a FloatingRateCoupon.

        # C++ parity: CapFloor::lastFloatingRateCoupon (capfloor.cpp:187-193).
        """
        if not self._floating_leg:
            return None
        last = self._floating_leg[-1]
        if isinstance(last, FloatingRateCoupon):
            return last
        return None

    def optionlet(self, n: int) -> CapFloor:
        """Return the n-th period as a new CapFloor with a single cashflow.

        # C++ parity: CapFloor::optionlet (capfloor.cpp:195-208).
        """
        qassert.require(
            0 <= n < len(self._floating_leg),
            f"{ordinal(n + 1)} optionlet does not exist, only {len(self._floating_leg)}",
        )
        single = [self._floating_leg[n]]
        cap: list[float] | None = None
        floor: list[float] | None = None
        if self._type in (CapFloorType.Cap, CapFloorType.Collar):
            cap = [self._cap_rates[n]]
        if self._type in (CapFloorType.Floor, CapFloorType.Collar):
            floor = [self._floor_rates[n]]
        return CapFloor(self._type, single, cap_rates=cap, floor_rates=floor)

    # --- rate and volatility of the market --------------------------------

    def atm_rate(self, discount_curve: YieldTermStructureProtocol) -> float:
        """The strike at which the leg is worth the same as a fixed one.

        # C++ parity: CapFloor::atmRate (capfloor.cpp:315-321).
        """
        return CashFlows.atm_rate(
            self._floating_leg, discount_curve, False, discount_curve.reference_date()
        )

    def implied_volatility(
        self,
        target_value: float,
        discount_curve: YieldTermStructureProtocol,
        guess: float,
        accuracy: float = 1.0e-4,
        max_evaluations: int = 100,
        min_vol: float = 1.0e-7,
        max_vol: float = 4.0,
        volatility_type: VolatilityType = VolatilityType.ShiftedLognormal,
        displacement: float = 0.0,
    ) -> float:
        """The flat volatility at which the instrument is worth ``target_value``.

        # C++ parity: CapFloor::impliedVolatility (capfloor.cpp:323-343).
        """
        qassert.require(not self.is_expired(), "instrument expired")
        f = _ImpliedCapVolHelper(self, discount_curve, target_value, displacement, volatility_type)
        solver = NewtonSafe()
        solver.set_max_evaluations(max_evaluations)
        return solver.solve(f, accuracy, guess, min_vol, max_vol)


class _ImpliedCapVolHelper:
    """The difference to the target price by volatility.

    # C++ parity: ``ImpliedCapVolHelper`` (capfloor.cpp:37-107).
    """

    def __init__(
        self,
        cap: CapFloor,
        discount_curve: YieldTermStructureProtocol,
        target_value: float,
        displacement: float,
        volatility_type: VolatilityType,
    ) -> None:
        # The engines import this module
        from pquantlib.pricingengines.capfloor.black_capfloor_engine import (  # noqa: PLC0415
            BlackStyleCapFloorEngine,
        )

        self._target_value: float = target_value
        # An implausible value, so that the first call calculates
        self._vol: SimpleQuote = SimpleQuote(-1.0)
        self._engine: BlackStyleCapFloorEngine = BlackStyleCapFloorEngine(
            discount_curve,
            self._vol,
            volatility_type,
            Actual365Fixed(),
            displacement if volatility_type == VolatilityType.ShiftedLognormal else None,
        )
        cap.setup_arguments(self._engine.get_arguments())

    def _calculate(self, x: float) -> CapFloorResults:
        if x != self._vol.value():
            self._vol.set_value(x)
            self._engine.calculate()
        return self._engine.get_results()

    def __call__(self, x: float, /) -> float:
        value = self._calculate(x).value
        assert value is not None
        return value - self._target_value

    def derivative(self, x: float) -> float:
        results = self._calculate(x).additional_results
        qassert.require("vega" in results, "vega not provided")
        return results["vega"]


class Cap(CapFloor):
    """Concrete cap.

    # C++ parity: ``class Cap : public CapFloor`` (capfloor.hpp:108-114).
    """

    def __init__(self, floating_leg: Sequence[CashFlow], strikes: Sequence[float]) -> None:
        super().__init__(
            CapFloorType.Cap, floating_leg, cap_rates=list(strikes), floor_rates=None
        )


class Floor(CapFloor):
    """Concrete floor.

    # C++ parity: ``class Floor : public CapFloor`` (capfloor.hpp:118-124).
    """

    def __init__(self, floating_leg: Sequence[CashFlow], strikes: Sequence[float]) -> None:
        super().__init__(
            CapFloorType.Floor, floating_leg, cap_rates=None, floor_rates=list(strikes)
        )


class Collar(CapFloor):
    """Long-cap + short-floor (or vice versa) combination.

    # C++ parity: ``class Collar : public CapFloor`` (capfloor.hpp:128-134).
    """

    def __init__(
        self,
        floating_leg: Sequence[CashFlow],
        cap_rates: Sequence[float],
        floor_rates: Sequence[float],
    ) -> None:
        super().__init__(
            CapFloorType.Collar,
            floating_leg,
            cap_rates=list(cap_rates),
            floor_rates=list(floor_rates),
        )


__all__ = [
    "NULL_RATE",
    "Cap",
    "CapFloor",
    "CapFloorArguments",
    "CapFloorResults",
    "CapFloorType",
    "Collar",
    "Floor",
    "check_lengths",
    "repeat_last",
]
