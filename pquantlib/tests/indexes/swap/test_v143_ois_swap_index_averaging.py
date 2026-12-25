"""Averaging method and telescopic flag of OvernightIndexedSwapIndex.

Probe source: migration-harness/cpp/probes/v143_indexes_oisaveraging/probe.cpp
Reference:    migration-harness/references/v143/indexes/oisaveraging.json
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest

from pquantlib.cashflows.overnight_indexed_coupon import OvernightIndexedCoupon
from pquantlib.cashflows.rate_averaging import RateAveraging
from pquantlib.currencies.america import USDCurrency
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.indexes.ibor.sofr import Sofr
from pquantlib.indexes.overnight_indexed_swap_index import OvernightIndexedSwapIndex
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing import reference_reader
from pquantlib.testing.tolerance import tight
from pquantlib.time.date import Date
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_REF = reference_reader.load("v143/indexes/oisaveraging")
_TODAY = Date(_REF["fixing_serial"])


@pytest.fixture(autouse=True)
def evaluation_date() -> Iterator[None]:
    ObservableSettings().evaluation_date = _TODAY
    yield
    ObservableSettings().evaluation_date = None


@pytest.mark.parametrize("ref", _REF["cases"])
def test_underlying_swap_and_fixing(ref: dict[str, Any]) -> None:
    index = OvernightIndexedSwapIndex(
        "probe",
        Period(2, TimeUnit.Years),
        2,
        USDCurrency(),
        Sofr(FlatForward.from_rate(_TODAY, 0.0400, Actual365Fixed())),
        ref["telescopic"],
        RateAveraging.Simple if ref["simple"] else RateAveraging.Compound,
    )
    swap = index.underlying_swap(_TODAY)
    coupon = swap.overnight_leg()[0]
    assert isinstance(coupon, OvernightIndexedCoupon)
    assert len(coupon.fixing_dates()) == ref["n_fixings"]
    tight(swap.overnight_leg_npv(), ref["overnight_leg_npv"])
    tight(index.fixing(_TODAY), ref["fixing"])
