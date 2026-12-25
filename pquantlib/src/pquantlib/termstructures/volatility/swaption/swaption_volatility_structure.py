"""SwaptionVolatilityStructure — abstract swaption vol surface.

# C++ parity: ql/termstructures/volatility/swaption/swaptionvolstructure.{hpp,cpp}
# (v1.42.1).

Volatility, variance, shift and smile as a function of the option, given as a tenor, a date or a time, and of the
swap, given as a tenor or as a length in years.

Subclasses implement ``max_date``, ``min_strike``, ``max_strike``, ``max_swap_tenor``, ``_volatility_impl`` and
``smile_section_impl``, which take times. ``_volatility_at_date``, ``_shift_at_date`` and
``smile_section_at_date`` answer for an option date with a swap tenor. As in C++ they go by the times unless a
subclass has something better.
"""

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING

from pquantlib import qassert
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.math.rounding import ClosestRounding
from pquantlib.termstructures.volatility.volatility_type import VolatilityType
from pquantlib.termstructures.volatility_term_structure import VolatilityTermStructure
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendar import Calendar
from pquantlib.time.date import Date
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

if TYPE_CHECKING:
    from pquantlib.termstructures.volatility.smile_section import SmileSection

_MONTHS_PER_YEAR: int = 12

# # C++ parity: swaptionvolstructure.cpp:65 — ``ClosestRounding(0)``.
_CLOSEST_ROUNDING: ClosestRounding = ClosestRounding(0)


class SwaptionVolatilityStructure(VolatilityTermStructure):
    """Abstract swaption-volatility structure."""

    def __init__(
        self,
        *,
        business_day_convention: BusinessDayConvention,
        reference_date: Date | None = None,
        calendar: Calendar | None = None,
        day_counter: DayCounter | None = None,
        settlement_days: int | None = None,
    ) -> None:
        super().__init__(
            business_day_convention=business_day_convention,
            reference_date=reference_date,
            calendar=calendar,
            day_counter=day_counter,
            settlement_days=settlement_days,
        )

    # --- swap-length helpers --------------------------------------------

    def swap_length(self, swap_tenor: Period | Date, end: Date | None = None) -> float:
        """Convert a swap tenor to a float year-fraction.

        Two C++ overloads collapse here:

        * ``swapLength(const Period&)`` — swaptionvolstructure.cpp:47-58.
          Only ``Months`` and ``Years`` units are accepted.
        * ``swapLength(const Date& start, const Date& end)`` —
          swaptionvolstructure.cpp:60-68. NOT a day-count year fraction:
          ``(end - start) / 365.25 * 12`` rounded to the CLOSEST whole
          month (``ClosestRounding(0)``, i.e. half away from zero) and
          then divided by 12.
        """
        if isinstance(swap_tenor, Date):
            start = swap_tenor
            qassert.require(end is not None, "swap end date must be given")
            assert end is not None
            qassert.require(
                end > start,
                f"swap end date ({end}) must be greater than start ({start})",
            )
            months = (end - start) / 365.25 * float(_MONTHS_PER_YEAR)
            return _CLOSEST_ROUNDING(months) / float(_MONTHS_PER_YEAR)

        qassert.require(
            swap_tenor.length > 0,
            f"non-positive swap tenor ({swap_tenor}) given",
        )
        if swap_tenor.units == TimeUnit.Months:
            return swap_tenor.length / float(_MONTHS_PER_YEAR)
        if swap_tenor.units == TimeUnit.Years:
            return float(swap_tenor.length)
        qassert.fail(f"invalid Time Unit ({swap_tenor.units.name}) for swap length")
        # Unreachable, satisfies type checker.
        return 0.0

    # --- subclass hooks --------------------------------------------------

    @abstractmethod
    def max_swap_tenor(self) -> Period:
        """Largest swap tenor for which vols are defined."""

    def max_swap_length(self) -> float:
        return self.swap_length(self.max_swap_tenor())

    @abstractmethod
    def _volatility_impl(
        self,
        option_time: float,
        swap_length: float,
        strike: float,
    ) -> float:
        """Subclass: return vol at (option_time, swap_length, strike).

        Range / strike checks have already been performed.
        """

    def volatility_type(self) -> VolatilityType:
        return VolatilityType.ShiftedLognormal

    def _shift_impl(self, option_time: float, swap_length: float) -> float:
        """Subclass: return the shift parameter; default 0 for non-shifted."""
        _ = option_time, swap_length
        qassert.require(
            self.volatility_type() == VolatilityType.ShiftedLognormal,
            "shift parameter only makes sense for lognormal volatilities",
        )
        return 0.0

    # --- range checks ----------------------------------------------------

    def check_swap_tenor(self, swap_tenor: Period | float, extrapolate: bool) -> None:
        if isinstance(swap_tenor, Period):
            qassert.require(
                swap_tenor.length > 0,
                f"non-positive swap tenor ({swap_tenor}) given",
            )
            qassert.require(
                extrapolate
                or self.allows_extrapolation()
                or swap_tenor <= self.max_swap_tenor(),
                f"swap tenor ({swap_tenor}) is past max tenor "
                f"({self.max_swap_tenor()})",
            )
        else:
            qassert.require(
                swap_tenor > 0.0,
                f"non-positive swap length ({swap_tenor:g}) given",
            )
            qassert.require(
                extrapolate
                or self.allows_extrapolation()
                or swap_tenor <= self.max_swap_length(),
                f"swap tenor ({swap_tenor:g}) is past max tenor "
                f"({self.max_swap_length():g})",
            )

    # --- answers for an option date and a swap tenor ---------------------

    def _volatility_at_date(self, option_date: Date, swap_tenor: Period, strike: float) -> float:
        """# C++ parity: ``volatilityImpl(const Date&, const Period&, Rate)``."""
        return self._volatility_impl(self.time_from_reference(option_date), self.swap_length(swap_tenor), strike)

    def _shift_at_date(self, option_date: Date, swap_tenor: Period) -> float:
        """# C++ parity: ``shiftImpl(const Date&, const Period&)``."""
        return self._shift_impl(self.time_from_reference(option_date), self.swap_length(swap_tenor))

    def smile_section_at_date(self, option_date: Date, swap_tenor: Period) -> SmileSection:
        """# C++ parity: ``smileSectionImpl(const Date&, const Period&)``."""
        return self.smile_section_impl(self.time_from_reference(option_date), self.swap_length(swap_tenor))

    def smile_section_impl(self, option_time: float, swap_length: float) -> SmileSection:
        """The smile at ``(option_time, swap_length)``. Subclasses must implement it.

        # C++ parity: ``smileSectionImpl(Time, Time)``.
        """
        raise NotImplementedError

    # --- public API ------------------------------------------------------

    def _option(self, option_expiry: Period | Date | float) -> Date | float:
        return self.option_date_from_tenor(option_expiry) if isinstance(option_expiry, Period) else option_expiry

    def _check(self, option: Date | float, swap_tenor: Period | float, extrapolate: bool) -> None:
        self.check_swap_tenor(swap_tenor, extrapolate)
        if isinstance(option, Date):
            self.check_range(option, extrapolate)
        else:
            self.check_time_range(option, extrapolate)

    def _times(self, option: Date | float, swap_tenor: Period | float) -> tuple[float, float]:
        return (
            self.time_from_reference(option) if isinstance(option, Date) else option,
            self.swap_length(swap_tenor) if isinstance(swap_tenor, Period) else swap_tenor,
        )

    def volatility(
        self,
        option_expiry: Period | Date | float,
        swap_tenor: Period | float,
        strike: float,
        extrapolate: bool = False,
    ) -> float:
        """# C++ parity: the overloads of ``volatility``."""
        option = self._option(option_expiry)
        self._check(option, swap_tenor, extrapolate)
        self.check_strike(strike, extrapolate)
        if isinstance(option, Date) and isinstance(swap_tenor, Period):
            return self._volatility_at_date(option, swap_tenor, strike)
        return self._volatility_impl(*self._times(option, swap_tenor), strike)

    def black_variance(
        self,
        option_expiry: Period | Date | float,
        swap_tenor: Period | float,
        strike: float,
        extrapolate: bool = False,
    ) -> float:
        """# C++ parity: the overloads of ``blackVariance``."""
        option = self._option(option_expiry)
        v = self.volatility(option, swap_tenor, strike, extrapolate)
        return v * v * (self.time_from_reference(option) if isinstance(option, Date) else option)

    def smile_section(
        self,
        option_expiry: Period | Date | float,
        swap_tenor: Period | float,
        extrapolate: bool = False,
    ) -> SmileSection:
        """# C++ parity: the overloads of ``smileSection``.

        As in C++ ``extrapolate`` has no effect if one of the two is given as a time and the other is not.
        """
        option = self._option(option_expiry)
        self._check(option, swap_tenor, extrapolate)
        if isinstance(option, Date) and isinstance(swap_tenor, Period):
            return self.smile_section_at_date(option, swap_tenor)
        option_time, swap_length = self._times(option, swap_tenor)
        if isinstance(option, Date) or isinstance(swap_tenor, Period):
            return self.smile_section(option_time, swap_length)
        return self.smile_section_impl(option_time, swap_length)

    def shift(
        self,
        option_expiry: Period | Date | float,
        swap_tenor: Period | float,
        extrapolate: bool = False,
    ) -> float:
        """# C++ parity: the overloads of ``shift``."""
        option = self._option(option_expiry)
        self._check(option, swap_tenor, extrapolate)
        if isinstance(option, Date) and isinstance(swap_tenor, Period):
            return self._shift_at_date(option, swap_tenor)
        return self._shift_impl(*self._times(option, swap_tenor))
