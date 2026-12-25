"""SwaptionHelper — BlackCalibrationHelper concrete for swaptions.

# C++ parity: ql/models/shortrate/calibrationhelpers/swaptionhelper.{hpp,cpp}
# (v1.42.1).

Used during model calibration to fit a short-rate (or other) model to
liquid market swaptions. Holds a vol Quote, a target swap maturity +
length, an underlying IborIndex + term structure, and pricing
parameters; on ``calculate()`` it builds the underlying VanillaSwap +
European Swaption from those inputs. The ``model_value`` path runs
the user-attached model-dependent engine; ``black_price(sigma)`` runs
a fresh BlackSwaptionEngine on the same vol so that
``market_value == black_price(vol_quote.value())`` becomes the
calibration target.

The three constructors of C++ are one here: ``maturity`` is a ``Period`` or the
``Date`` of exercise, and ``length`` a ``Period`` or the ``Date`` of the end.

An overnight index gives an overnight-indexed swap, but the engines of the
models treat it as a vanilla one. This is a proxy, to be used with caution.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from pquantlib import qassert
from pquantlib.cashflows.rate_averaging import RateAveraging
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exercise import EuropeanExercise
from pquantlib.indexes.overnight_index import OvernightIndex
from pquantlib.instruments.fixed_vs_floating_swap import FixedVsFloatingSwap
from pquantlib.instruments.overnight_indexed_swap import OvernightIndexedSwap
from pquantlib.instruments.swap import SwapType
from pquantlib.instruments.swaption import Swaption, SwaptionArguments
from pquantlib.instruments.vanilla_swap import VanillaSwap
from pquantlib.methods.lattices.discretized_swaption import DiscretizedSwaption
from pquantlib.models.calibration_helper import (
    BlackCalibrationHelper,
    CalibrationErrorType,
)
from pquantlib.pricingengines.swap.discounting_swap_engine import DiscountingSwapEngine
from pquantlib.pricingengines.swaption.black_swaption_engine import (
    BachelierSwaptionEngine,
    BlackSwaptionEngine,
)
from pquantlib.termstructures.volatility.volatility_type import VolatilityType
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit

if TYPE_CHECKING:
    from pquantlib.daycounters.day_counter import DayCounter
    from pquantlib.indexes.ibor_index import IborIndex
    from pquantlib.quotes.quote import Quote
    from pquantlib.termstructures.protocols import YieldTermStructureProtocol
    from pquantlib.time.period import Period


class SwaptionHelper(BlackCalibrationHelper):
    """Calibration helper for European swaptions.

    # C++ parity: ``class SwaptionHelper : public BlackCalibrationHelper``
    # in swaptionhelper.hpp:42-119 (v1.42.1).
    """

    def __init__(
        self,
        maturity: Period | Date,
        length: Period | Date,
        volatility: Quote,
        index: IborIndex,
        fixed_leg_tenor: Period,
        fixed_leg_day_counter: DayCounter,
        floating_leg_day_counter: DayCounter,
        term_structure: YieldTermStructureProtocol,
        error_type: CalibrationErrorType = CalibrationErrorType.RelativePriceError,
        strike: float | None = None,
        nominal: float = 1.0,
        volatility_type: VolatilityType = VolatilityType.ShiftedLognormal,
        shift: float = 0.0,
        settlement_days: int | None = None,
        averaging_method: RateAveraging = RateAveraging.Compound,
    ) -> None:
        """Set up the helper.

        With ``settlement_days`` the swap starts the fixing days of the index
        after the exercise date, whatever number is given; without it on the
        value date of the index.
        """
        super().__init__(volatility, error_type, volatility_type, shift)
        # # C++ parity: swaptionhelper.cpp:35-107 — the Date-valued
        # # overloads store exerciseDate_ / endDate_ and set maturity_ /
        # # length_ to ``0 * Days``; here a Date lands in the dedicated
        # # slot and the Period slot stays None.
        self._exercise_date: Date | None = maturity if isinstance(maturity, Date) else None
        self._end_date: Date | None = length if isinstance(length, Date) else None
        self._maturity: Period | None = None if isinstance(maturity, Date) else maturity
        self._length: Period | None = None if isinstance(length, Date) else length
        self._fixed_leg_tenor: Period = fixed_leg_tenor
        self._index: IborIndex = index
        self._term_structure: YieldTermStructureProtocol = term_structure
        self._fixed_leg_day_counter: DayCounter = fixed_leg_day_counter
        self._floating_leg_day_counter: DayCounter = floating_leg_day_counter
        self._strike: float | None = strike
        self._nominal: float = nominal
        self._settlement_days: int | None = settlement_days
        self._averaging_method: RateAveraging = averaging_method
        # Filled in _perform_calculations.
        self._exercise_rate: float = 0.0
        self._swap: FixedVsFloatingSwap | None = None
        self._swaption: Swaption | None = None
        # C++ parity: swaptionhelper.cpp:56-57 — registerWith(index_) +
        # registerWith(termStructure_).
        self._index.register_with(self)
        # The protocol does not declare ``register_with``.
        register = getattr(term_structure, "register_with", None)
        if register is not None:
            register(self)

    # --- BlackCalibrationHelper hooks ---------------------------------

    def _perform_calculations(self) -> None:
        # # C++ parity: swaptionhelper.cpp:152-199 (v1.42.1).
        cal = self._index.fixing_calendar()
        ref_date = self._term_structure.reference_date()
        # Exercise date: explicit if given, else ref + maturity adjusted
        # with the index's BDC.
        if self._exercise_date is not None:
            exercise_date = self._exercise_date
        else:
            assert self._maturity is not None
            exercise_date = cal.advance(
                ref_date,
                self._maturity.length,
                self._maturity.units,
                self._index.business_day_convention(),
            )
        if self._settlement_days is None:
            start_date = self._index.value_date(cal.adjust(exercise_date, BusinessDayConvention.Following))
        else:
            start_date = cal.advance(
                exercise_date, self._index.fixing_days(), TimeUnit.Days, self._index.business_day_convention()
            )
        # Swap end: explicit if given, else start + length, adjusted.
        if self._end_date is not None:
            end_date = self._end_date
        else:
            assert self._length is not None
            end_date = cal.advance(
                start_date,
                self._length.length,
                self._length.units,
                self._index.business_day_convention(),
            )

        bdc = self._index.business_day_convention()
        fixed_schedule = Schedule.from_rule(
            start_date,
            end_date,
            self._fixed_leg_tenor,
            cal,
            bdc,
            bdc,
            DateGeneration.Forward,
            False,
        )
        float_schedule = Schedule.from_rule(
            start_date,
            end_date,
            self._index.tenor(),
            cal,
            bdc,
            bdc,
            DateGeneration.Forward,
            False,
        )

        swap_engine = DiscountingSwapEngine(self._term_structure, include_settlement_date_flows=False)

        # First build a swap with rate=0 to extract the fair rate; that
        # determines the strike (if not user-supplied) and the swap type
        # (Payer if strike > forward, Receiver otherwise).
        # C++ parity: swaptionhelper.cpp:184-194.
        sample = self._make_swap(fixed_schedule, float_schedule, 0.0, SwapType.Receiver)
        sample.set_pricing_engine(swap_engine)
        forward = sample.fair_rate()
        if self._strike is None:
            exercise_rate = forward
            swap_type = SwapType.Receiver
        else:
            exercise_rate = self._strike
            swap_type = SwapType.Receiver if self._strike <= forward else SwapType.Payer

        self._exercise_rate = exercise_rate
        self._swap = self._make_swap(
            fixed_schedule, float_schedule, exercise_rate, swap_type
        )
        self._swap.set_pricing_engine(swap_engine)

        exercise = EuropeanExercise(exercise_date)
        self._swaption = Swaption(self._swap, exercise)

        # Now that the swaption is built, populate the market_value
        # cache by delegating to the base class (uses black_price).
        super()._perform_calculations()

    def _make_swap(
        self,
        fixed_schedule: Schedule,
        float_schedule: Schedule,
        rate: float,
        swap_type: SwapType,
    ) -> FixedVsFloatingSwap:
        # # C++ parity: swaptionhelper.cpp:205-221.
        if isinstance(self._index, OvernightIndex):
            return OvernightIndexedSwap(
                swap_type,
                self._nominal,
                fixed_schedule,
                rate,
                self._fixed_leg_day_counter,
                self._index,
                telescopic_value_dates=True,
                averaging_method=self._averaging_method,
                overnight_schedule=float_schedule,
            )
        return VanillaSwap(
            swap_type,
            self._nominal,
            fixed_schedule,
            rate,
            self._fixed_leg_day_counter,
            float_schedule,
            self._index,
            0.0,
            self._floating_leg_day_counter,
        )

    # --- BlackCalibrationHelper abstract overrides --------------------

    def model_value(self) -> float:
        """NPV of the swaption under the user-attached engine.

        # C++ parity: swaptionhelper.cpp:123-127 (v1.42.1).
        """
        self.calculate()
        assert self._swaption is not None
        qassert.require(self._engine is not None, "null pricing engine")
        assert self._engine is not None
        self._swaption.set_pricing_engine(self._engine)
        return self._swaption.npv()

    def black_price(self, volatility: float) -> float:
        """Black (or Bachelier) price of the swaption at ``volatility``.

        # C++ parity: swaptionhelper.cpp:129-150 (v1.42.1).
        """
        self.calculate()
        assert self._swaption is not None
        # its own swaption, so that the one of the helper never keeps the Black engine
        swaption = Swaption(self._swaption.underlying_swap(), self._swaption.exercise())
        if self._volatility_type == VolatilityType.ShiftedLognormal:
            engine = BlackSwaptionEngine(
                self._term_structure,
                volatility,
                day_counter=Actual365Fixed(),
                displacement=self._shift,
            )
        elif self._volatility_type == VolatilityType.Normal:
            engine = cast(
                "BlackSwaptionEngine",
                BachelierSwaptionEngine(
                    self._term_structure,
                    volatility,
                    day_counter=Actual365Fixed(),
                ),
            )
        else:
            qassert.fail(f"can not construct engine: {self._volatility_type}")
        swaption.set_pricing_engine(engine)
        value = swaption.npv()
        if self._engine is not None:
            self._swaption.set_pricing_engine(self._engine)
        return value

    def add_times_to(self, times: list[float]) -> None:
        """Append the times a lattice needs to price the swaption.

        # C++ parity: swaptionhelper.cpp:111-121.
        """
        self.calculate()
        assert self._swaption is not None
        args = SwaptionArguments()
        self._swaption.setup_arguments(args)
        times += DiscretizedSwaption(
            args, self._term_structure.reference_date(), self._term_structure.day_counter()
        ).mandatory_times()

    # --- inspectors ---------------------------------------------------

    def underlying_swap(self) -> FixedVsFloatingSwap:
        """The underlying swap (built on first ``calculate``).

        # C++ parity: ``SwaptionHelper::underlying`` in
        # swaptionhelper.hpp:96-99 (v1.42.1).
        """
        self.calculate()
        assert self._swap is not None
        return self._swap

    def swaption(self) -> Swaption:
        """The wrapped swaption (built on first ``calculate``).

        # C++ parity: ``SwaptionHelper::swaption`` in
        # swaptionhelper.hpp:100 (v1.42.1).
        """
        self.calculate()
        assert self._swaption is not None
        return self._swaption


__all__ = ["SwaptionHelper"]
