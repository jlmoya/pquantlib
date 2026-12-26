"""OptionletStripper — abstract intermediate holding the shared stripper state.

# C++ parity: ql/termstructures/volatility/optionlet/optionletstripper.{hpp,cpp}
# (v1.44.1).

``StrippedOptionletBase`` specialization sitting between that interface and
the two concrete strippers. It owns every shared member, implements the
whole read interface and makes the legs and the engines of the caps;
subclasses supply only ``_perform_calculations``
(C++ ``LazyObject::performCalculations``).

Split of responsibility, exactly as in C++ — read
``optionletstripper.cpp`` before changing anything here:

* The **constructor** (optionletstripper.cpp:38-107) computes
  ``optionletTenors_``, ``capFloorLengths_``, ``nStrikes_`` and
  ``nOptionletTenors_`` by walking from ``indexTenor`` up to the term-vol
  surface's longest option tenor. The first coupon of an Ibor index is
  already fixed and has no optionlet, that of an overnight index has one. It
  only *sizes* ``optionletDates_``,
  ``optionletTimes_``, ``optionletPaymentDates_``,
  ``optionletAccrualPeriods_``, ``atmOptionletRate_``,
  ``optionletStrikes_`` and ``optionletVolatilities_``.
* The **date grid** (fixing dates, payment dates, accrual periods, fixing
  times, ATM rates) is NOT built here. ``OptionletStripper1`` derives it from
  the last floating coupon of a per-tenor cap
  (optionletstripper1.cpp:64-104); ``OptionletStripper2`` copies it wholesale
  from its stripper1 (optionletstripper2.cpp:59-68).
* Every accessor that reads a mutable vector calls ``calculate()`` first
  (optionletstripper.cpp:109-159). ``optionletFixingTenors()`` and
  ``optionletMaturities()`` do not — they are constructor-time state.

The tenor walk is driven by ``optionletFrequency_`` when supplied, otherwise
by ``iborIndex_->tenor()`` (optionletstripper.cpp:68). ``optionletFrequency_``
is a ``std::optional<Period>``: ``nullopt`` is NOT a zero ``Period``, so the
Python port models it as ``Period | None`` and never coerces one to the other.

Cross-validated by ``migration-harness/references/v143/ts/optionletstripper.json``
(probe ``migration-harness/cpp/probes/v143_ts_optionletstripper/probe.cpp``).
"""

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING

from pquantlib import qassert
from pquantlib.cashflows.ibor_coupon import IborLeg
from pquantlib.cashflows.overnight_indexed_coupon import OvernightLeg
from pquantlib.cashflows.overnight_indexed_coupon_pricer import CompoundingOvernightIndexedCouponPricer
from pquantlib.indexes.overnight_index import OvernightIndex
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.patterns.observer import Observable
from pquantlib.pricingengines.capfloor.black_capfloor_engine import (
    BachelierCapFloorEngine,
    BlackCapFloorEngine,
    BlackStyleCapFloorEngine,
)
from pquantlib.quotes.quote import Quote
from pquantlib.termstructures.relinkable_yield_term_structure import linked
from pquantlib.termstructures.volatility.capfloor.cap_floor_term_vol_surface import (
    CapFloorTermVolSurface,
)
from pquantlib.termstructures.volatility.optionlet.constant_optionlet_vol import (
    ConstantOptionletVolatility,
)
from pquantlib.termstructures.volatility.optionlet.optionlet_volatility_structure import (
    OptionletVolatilityStructure,
)
from pquantlib.termstructures.volatility.optionlet.stripped_optionlet_base import (
    StrippedOptionletBase,
)
from pquantlib.termstructures.volatility.volatility_type import VolatilityType
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendar import Calendar
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule

if TYPE_CHECKING:
    from pquantlib.cashflows.cash_flow import CashFlow
    from pquantlib.daycounters.day_counter import DayCounter
    from pquantlib.indexes.ibor_index import IborIndex
    from pquantlib.termstructures.protocols import YieldTermStructureProtocol


class OptionletStripper(StrippedOptionletBase):
    """Abstract ``StrippedOptionletBase`` holding the shared stripper state."""

    def __init__(
        self,
        term_vol_surface: CapFloorTermVolSurface,
        ibor_index: IborIndex,
        discount_curve: YieldTermStructureProtocol | None = None,
        volatility_type: VolatilityType = VolatilityType.ShiftedLognormal,
        displacement: float = 0.0,
        optionlet_frequency: Period | None = None,
        payment_lag: int = 0,
    ) -> None:
        # # C++ parity: OptionletStripper::OptionletStripper
        # (optionletstripper.cpp:38-107).
        super().__init__()
        self._term_vol_surface: CapFloorTermVolSurface = term_vol_surface
        self._ibor_index: IborIndex = ibor_index
        self._discount_curve: YieldTermStructureProtocol | None = discount_curve
        self._volatility_type: VolatilityType = volatility_type
        self._displacement: float = displacement
        self._optionlet_frequency: Period | None = optionlet_frequency
        self._payment_lag: int = payment_lag
        self._n_strikes: int = len(term_vol_surface.strikes())

        # # C++ parity: optionletstripper.cpp:53-56.
        if volatility_type == VolatilityType.Normal:
            qassert.require(
                displacement == 0.0,
                "non-null displacement is not allowed with Normal model",
            )

        # # C++ parity: optionletstripper.cpp:58-61 — an overnight index has a
        # 1-day tenor, so without an explicit frequency the walk below would
        # emit one optionlet per day.
        if isinstance(ibor_index, OvernightIndex):
            qassert.require(
                optionlet_frequency is not None,
                "an optionlet frequency is required when using an overnight index",
            )

        # an index does not pass on the changes of its curve, so that one is observed too
        for source in (term_vol_surface, ibor_index, ibor_index.forecast_term_structure(), discount_curve):
            if isinstance(source, Observable):
                source.register_with(self)
        ObservableSettings().register_with(self)

        # # C++ parity: optionletstripper.cpp:68-94 — optionlet tenors and
        # cap/floor lengths. Each successive cap adds exactly one new
        # optionlet, and the walk stops at the surface's longest option tenor.
        # For an Ibor index ``capFloorLengths_`` runs one tenor ahead of
        # ``optionletTenors_``, because the first coupon has no optionlet.
        index_tenor = (
            optionlet_frequency if optionlet_frequency is not None else ibor_index.tenor()
        )
        max_cap_floor_tenor = term_vol_surface.option_tenors()[-1]
        length = index_tenor if self._is_overnight_index() else index_tenor + index_tenor
        qassert.require(
            max_cap_floor_tenor >= length,
            f"too short ({max_cap_floor_tenor}) capfloor term vol termVolSurface",
        )
        self._cap_lengths: list[Period] = []
        while length <= max_cap_floor_tenor:
            self._cap_lengths.append(length)
            length = length + index_tenor
        self._optionlet_tenors: list[Period] = (
            list(self._cap_lengths)
            if self._is_overnight_index()
            else [index_tenor, *self._cap_lengths[:-1]]
        )
        self._n_option_tenors: int = len(self._optionlet_tenors)

        # # C++ parity: optionletstripper.cpp:97-106 — sized here, filled by
        # ``_perform_calculations``. ``optionletStrikes_`` starts as
        # ``nOptionletTenors_`` copies of the surface's strike vector; only
        # OptionletStripper2 ever mutates the rows apart.
        surface_strikes = list(term_vol_surface.strikes())
        self._optionlet_volatilities: list[list[float]] = [
            [0.0] * self._n_strikes for _ in range(self._n_option_tenors)
        ]
        self._optionlet_strikes: list[list[float]] = [
            list(surface_strikes) for _ in range(self._n_option_tenors)
        ]
        self._optionlet_dates: list[Date] = [Date()] * self._n_option_tenors
        self._optionlet_times: list[float] = [0.0] * self._n_option_tenors
        self._atm_optionlet_rate: list[float] = [0.0] * self._n_option_tenors
        self._optionlet_payment_dates: list[Date] = [Date()] * self._n_option_tenors
        self._optionlet_accrual_periods: list[float] = [0.0] * self._n_option_tenors

    # --- LazyObject ------------------------------------------------------

    @abstractmethod
    def _perform_calculations(self) -> None:
        """Fill the mutable grid. # C++ parity: ``LazyObject::performCalculations``."""

    def _discount_handle(self) -> YieldTermStructureProtocol:
        """The discount curve, defaulting to the index's forwarding curve.

        # C++ parity: ``discount_.empty() ? iborIndex_->forwardingTermStructure()
        # : discount_`` (optionletstripper1.cpp:114-117). C++ keeps the choice at
        # each use site; the Python port hoists it here because both subclasses
        # make it identically.
        """
        given = linked(self._discount_curve)
        if given is not None:
            return given
        ts = self._ibor_index.forecast_term_structure()
        qassert.require(
            ts is not None,
            "no discount curve and IBOR index has no forecasting curve",
        )
        assert ts is not None
        return ts

    # --- caps of the strippers --------------------------------------------

    def _is_overnight_index(self) -> bool:
        """# C++ parity: optionletstripper.cpp:203-205."""
        return isinstance(self._ibor_index, OvernightIndex)

    def _make_cap_floor_leg(self, cap_floor_length: Period) -> list[CashFlow]:
        """The coupons of a cap: compounded ones from the reference date, or Ibor ones from spot without the first.

        # C++ parity: ``makeCapFloorLeg`` (optionletstripper.cpp:207-242).
        """
        index = self._ibor_index
        if isinstance(index, OvernightIndex):
            assert self._optionlet_frequency is not None
            surface = self._term_vol_surface
            calendar, convention = surface.calendar(), surface.business_day_convention()
            start = surface.reference_date()
            schedule = Schedule.from_rule(
                start,
                calendar.advance_period(start, cap_floor_length, convention),
                self._optionlet_frequency,
                calendar,
                convention,
                convention,
                DateGeneration.Forward,
                False,
            )
            return (
                OvernightLeg(schedule, index)
                .with_notionals(1.0)
                .with_payment_calendar(calendar)
                .with_payment_adjustment(convention)
                .with_payment_lag(self._payment_lag)
                .with_coupon_pricer(CompoundingOvernightIndexedCouponPricer())
                .build()
            )

        calendar, convention = index.fixing_calendar(), index.business_day_convention()
        start = index.value_date(calendar.adjust(ObservableSettings().evaluation_date_or_today()))
        schedule = Schedule.from_rule(
            start,
            start + cap_floor_length,
            index.tenor(),
            calendar,
            convention,
            convention,
            DateGeneration.Backward,
            False,
        )
        leg = (
            IborLeg(schedule, index)
            .with_notionals(1.0)
            .with_payment_day_counter(index.day_counter())
            .with_payment_adjustment(convention)
            .with_payment_lag(self._payment_lag)
            .build()
        )
        # the first caplet of a cap that starts at spot is already fixed
        del leg[0]
        qassert.require(
            len(leg) > 0, f"cap/floor length {cap_floor_length} does not contain any optionlets"
        )
        return leg

    def _constant_optionlet_volatility(self, volatility: Quote) -> ConstantOptionletVolatility:
        """# C++ parity: ``constantOptionletVolatility`` (optionletstripper.cpp:244-251)."""
        surface = self._term_vol_surface
        return ConstantOptionletVolatility(
            reference_date=surface.reference_date(),
            calendar=surface.calendar(),
            business_day_convention=surface.business_day_convention(),
            volatility=volatility,
            day_counter=surface.day_counter(),
            volatility_type=self._volatility_type,
            displacement=self._displacement,
        )

    def _make_cap_floor_pricing_engine(
        self,
        discount_curve: YieldTermStructureProtocol,
        volatility: Quote | OptionletVolatilityStructure,
    ) -> BlackStyleCapFloorEngine:
        """The Black or Bachelier engine for the volatility type.

        With a quote, the time to the fixings of an Ibor index runs from the evaluation date, and that to those
        of an overnight index from the reference date of the surface.

        # C++ parity: both overloads of ``makeCapFloorPricingEngine`` (optionletstripper.cpp:253-284).
        """
        if isinstance(volatility, Quote) and self._is_overnight_index():
            volatility = self._constant_optionlet_volatility(volatility)
        day_counter = self.day_counter() if isinstance(volatility, Quote) else None
        if self._volatility_type == VolatilityType.Normal:
            return BachelierCapFloorEngine(discount_curve, volatility, day_counter)
        return BlackCapFloorEngine(discount_curve, volatility, day_counter, self._displacement)

    # --- StrippedOptionletBase interface ---------------------------------

    def optionlet_strikes(self, i: int) -> list[float]:
        # # C++ parity: optionletstripper.cpp:109-116.
        self.calculate()
        qassert.require(
            i < len(self._optionlet_strikes),
            f"index ({i}) must be less than optionletStrikes size "
            f"({len(self._optionlet_strikes)})",
        )
        return list(self._optionlet_strikes[i])

    def optionlet_volatilities(self, i: int) -> list[float]:
        # # C++ parity: optionletstripper.cpp:118-126.
        self.calculate()
        qassert.require(
            i < len(self._optionlet_volatilities),
            f"index ({i}) must be less than optionletVolatilities size "
            f"({len(self._optionlet_volatilities)})",
        )
        return list(self._optionlet_volatilities[i])

    def optionlet_fixing_dates(self) -> list[Date]:
        # # C++ parity: optionletstripper.cpp:132-135.
        self.calculate()
        return list(self._optionlet_dates)

    def optionlet_fixing_times(self) -> list[float]:
        # # C++ parity: optionletstripper.cpp:137-140.
        self.calculate()
        return list(self._optionlet_times)

    def optionlet_maturities(self) -> int:
        # # C++ parity: optionletstripper.cpp:142-144 — constructor-time
        # state, so NO calculate() here.
        return len(self._optionlet_tenors)

    def atm_optionlet_rates(self) -> list[float]:
        # # C++ parity: optionletstripper.cpp:156-159.
        self.calculate()
        return list(self._atm_optionlet_rate)

    def day_counter(self) -> DayCounter:
        # # C++ parity: optionletstripper.cpp:162-164.
        return self._term_vol_surface.day_counter()

    def calendar(self) -> Calendar:
        # # C++ parity: optionletstripper.cpp:166-168.
        return self._term_vol_surface.calendar()

    def settlement_days(self) -> int:
        """Settlement days of the term-vol surface; raises if it has a fixed reference date.

        # C++ parity: optionletstripper.cpp:170-172, ql/termstructure.hpp:127-131.
        """
        return self._term_vol_surface.settlement_days()

    def business_day_convention(self) -> BusinessDayConvention:
        # # C++ parity: optionletstripper.cpp:174-176.
        return self._term_vol_surface.business_day_convention()

    def displacement(self) -> float:
        # # C++ parity: optionletstripper.cpp:187-189.
        return self._displacement

    def volatility_type(self) -> VolatilityType:
        # # C++ parity: optionletstripper.cpp:191-193.
        return self._volatility_type

    # --- OptionletStripper's own accessors -------------------------------

    def optionlet_fixing_tenors(self) -> list[Period]:
        # # C++ parity: optionletstripper.cpp:128-130 — constructor-time
        # state, so NO calculate() here.
        return list(self._optionlet_tenors)

    def optionlet_payment_dates(self) -> list[Date]:
        # # C++ parity: optionletstripper.cpp:146-149.
        self.calculate()
        return list(self._optionlet_payment_dates)

    def optionlet_accrual_periods(self) -> list[float]:
        # # C++ parity: optionletstripper.cpp:151-154.
        self.calculate()
        return list(self._optionlet_accrual_periods)

    def term_vol_surface(self) -> CapFloorTermVolSurface:
        # # C++ parity: optionletstripper.cpp:178-181.
        return self._term_vol_surface

    def ibor_index(self) -> IborIndex:
        # # C++ parity: optionletstripper.cpp:183-185.
        return self._ibor_index

    def optionlet_frequency(self) -> Period | None:
        """The explicit optionlet frequency, or ``None`` for the index tenor.

        # C++ parity: optionletstripper.cpp:195-197, returning
        # ``std::optional<Period>``. ``None`` is the ``std::nullopt`` branch
        # and is NOT interchangeable with ``Period(0, Days)``.
        """
        return self._optionlet_frequency

    def payment_lag(self) -> int:
        """Business days between the end of a coupon and its payment.

        # C++ parity: optionletstripper.cpp:199-201.
        """
        return self._payment_lag

    def cap_floor_lengths(self) -> list[Period]:
        """The per-optionlet cap tenors used to build the stripping caps.

        # C++ parity: ``capFloorLengths_`` (optionletstripper.hpp:109) is a
        # protected member with no C++ accessor; exposed read-only here
        # because Python has no ``protected`` and the subclasses' tests need it.
        """
        return list(self._cap_lengths)
