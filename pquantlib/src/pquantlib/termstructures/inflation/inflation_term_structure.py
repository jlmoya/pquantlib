"""InflationTermStructure — abstract base for inflation curves.

# C++ parity: ql/termstructures/inflationtermstructure.{hpp,cpp} (v1.44.1).

The curve has a fixed or moving reference date like any ``TermStructure``, and
in addition a base date, a frequency, an optional base rate and an optional
seasonality.

C++ v1.44.1 has neither an observation lag nor a nominal curve here. The port
has both, ``None`` unless they are given, because
``pquantlib.indexes.inflation.protocols.InflationTermStructureProtocol`` lists
them. No curve of the port uses them.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pquantlib import qassert
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.termstructures.term_structure import TermStructure
from pquantlib.time.calendar import Calendar
from pquantlib.time.date import Date
from pquantlib.time.frequency import Frequency
from pquantlib.time.period import Period

if TYPE_CHECKING:
    from pquantlib.termstructures.inflation.seasonality import Seasonality
    from pquantlib.termstructures.protocols import YieldTermStructureProtocol


class InflationTermStructure(TermStructure):
    """Abstract base for inflation term structures.

    # C++ parity: ``InflationTermStructure`` in inflationtermstructure.hpp.
    # See module docstring for divergences from v1.44.1.
    """

    def __init__(
        self,
        *,
        base_date: Date,
        frequency: Frequency,
        day_counter: DayCounter,
        observation_lag: Period | None = None,
        nominal_term_structure: YieldTermStructureProtocol | None = None,
        base_rate: float | None = None,
        seasonality: Seasonality | None = None,
        reference_date: Date | None = None,
        calendar: Calendar | None = None,
        settlement_days: int | None = None,
    ) -> None:
        super().__init__(
            reference_date=reference_date,
            calendar=calendar,
            day_counter=day_counter,
            settlement_days=settlement_days,
        )
        self._base_date: Date = base_date
        self._frequency: Frequency = frequency
        self._observation_lag: Period | None = observation_lag
        self._nominal_term_structure: YieldTermStructureProtocol | None = (
            nominal_term_structure
        )
        self._base_rate: float | None = base_rate
        self._seasonality: Seasonality | None = seasonality
        self._check_seasonality()

    # ---- inflation interface -----------------------------------------

    def frequency(self) -> Frequency:
        return self._frequency

    def base_date(self) -> Date:
        return self._base_date

    def observation_lag(self) -> Period | None:
        return self._observation_lag

    def nominal_term_structure(self) -> YieldTermStructureProtocol | None:
        return self._nominal_term_structure

    def base_rate(self) -> float:
        """Return the base rate.

        # C++ parity: ``baseRate()`` raises if no base rate is set; we
        # mirror that — clients that need an optional getter should
        # branch on ``has_base_rate()`` first.
        """
        qassert.require(self._base_rate is not None, "base rate not available")
        assert self._base_rate is not None
        return self._base_rate

    def has_base_rate(self) -> bool:
        return self._base_rate is not None

    # ---- seasonality --------------------------------------------------

    def seasonality(self) -> Seasonality | None:
        return self._seasonality

    def has_seasonality(self) -> bool:
        return self._seasonality is not None

    def set_seasonality(self, seasonality: Seasonality | None) -> None:
        """Install (or clear) the seasonality and re-validate consistency.

        # C++ parity: ``InflationTermStructure::setSeasonality`` always
        # resets and re-checks ``isConsistent``.
        """
        self._seasonality = seasonality
        self._check_seasonality()
        self.update()

    def _check_seasonality(self) -> None:
        qassert.require(
            self._seasonality is None or self._seasonality.is_consistent(self),
            "Seasonality inconsistent with inflation term structure",
        )

    # ---- range checks -------------------------------------------------

    def check_range(self, d: Date, extrapolate: bool) -> None:
        """C++ parity: ``InflationTermStructure::checkRange(Date, bool)``.

        Overrides ``TermStructure.check_range`` which checks against
        ``reference_date()``; inflation curves check against
        ``base_date()`` (which may sit earlier than the reference date).
        """
        qassert.require(
            d >= self.base_date(),
            f"date ({d}) is before base date ({self.base_date()})",
        )
        qassert.require(
            extrapolate or self.allows_extrapolation() or d <= self.max_date(),
            f"date ({d}) is past max curve date ({self.max_date()})",
        )

    def check_time_range(self, t: float, extrapolate: bool) -> None:
        """C++ parity: ``InflationTermStructure::checkRange(Time, bool)``."""
        base_t = self.day_counter().year_fraction(self.reference_date(), self.base_date())
        qassert.require(t >= base_t, f"time ({t:g}) is before base date")
        qassert.require(
            extrapolate or self.allows_extrapolation() or t <= self.max_time(),
            f"time ({t:g}) is past max curve time ({self.max_time():g})",
        )
