"""UK HICP zero-inflation index.

# C++ parity: ql/indexes/inflation/ukhicp.hpp (v1.42.1).

C++ has no year-on-year index next to it.
"""

from __future__ import annotations

from pquantlib.currencies.europe import GBPCurrency
from pquantlib.indexes.inflation.inflation_index import ZeroInflationIndex
from pquantlib.indexes.inflation.region import UKRegion
from pquantlib.time.frequency import Frequency
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit


class UKHICP(ZeroInflationIndex):
    """UK HICP zero-inflation index. # C++ parity: ``UKHICP`` in ukhicp.hpp."""

    def __init__(self, ts: object | None = None) -> None:
        super().__init__(
            family_name="HICP",
            region=UKRegion(),
            revised=False,
            frequency=Frequency.Monthly,
            availability_lag=Period(1, TimeUnit.Months),
            currency=GBPCurrency(),
            ts=ts,
        )
