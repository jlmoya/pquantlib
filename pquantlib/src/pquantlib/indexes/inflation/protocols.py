"""Protocols for inflation indexes and inflation curves.

# C++ parity: none. C++ names the base classes themselves; here cash flows,
   instruments and engines can name an index or a curve without importing its
   module, which would close an import cycle.

``InflationIndex`` and its subclasses satisfy ``InflationIndexProtocol``, the
inflation curves ``InflationTermStructureProtocol``.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from pquantlib.indexes.inflation.region import Region
from pquantlib.time.calendar import Calendar
from pquantlib.time.date import Date
from pquantlib.time.frequency import Frequency
from pquantlib.time.period import Period


@runtime_checkable
class InflationIndexProtocol(Protocol):
    """Minimum API for an inflation-rate index (EUHICP, FRHICP, UKRPI, ...).

    Inflation coupons take this. The type of the currency is ``object``, which
    avoids an import cycle.
    """

    def name(self) -> str: ...
    def family_name(self) -> str: ...
    def region(self) -> Region: ...
    def frequency(self) -> Frequency: ...
    def availability_lag(self) -> Period: ...
    def interpolated(self) -> bool: ...
    def revised(self) -> bool: ...
    def currency(self) -> object: ...
    def fixing_calendar(self) -> Calendar: ...
    def fixing(self, fixing_date: Date, forecast_todays_fixing: bool = False) -> float: ...


@runtime_checkable
class InflationTermStructureProtocol(Protocol):
    """Minimum API for an inflation term structure (zero or YoY).

    The engines of inflation caps and floors take this.
    """

    def reference_date(self) -> Date: ...
    def max_date(self) -> Date: ...
    def base_date(self) -> Date: ...
    def frequency(self) -> Frequency: ...
    def base_rate(self) -> float: ...
