"""An overnight index future with and without a forecast curve, against C++.

C++ probe: migration-harness/cpp/probes/java/instruments/overnight_future_probe.cpp.
"""

from __future__ import annotations

from typing import Any

import pytest

from pquantlib.cashflows.rate_averaging import RateAveraging
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.indexes.ibor.sofr import Sofr
from pquantlib.instruments.overnight_index_future import OvernightIndexFuture
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.reference_reader import load
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from tests.outcomes import check, outcome

_CASES: list[dict[str, Any]] = load("java/instruments/overnight/future")["cases"]
_START, _END = Date.from_ymd(15, Month.August, 2015), Date.from_ymd(16, Month.September, 2015)
_FIRST_FIXING, _MISSING = Date.from_ymd(14, Month.August, 2015), Date.from_ymd(20, Month.August, 2015)


@pytest.mark.parametrize("case", _CASES, ids=lambda c: c["name"])
def test_values_match_cpp(case: dict[str, Any]) -> None:
    inputs = case["inputs"]
    today = Date(inputs["today"])
    ObservableSettings().evaluation_date = today
    curve = FlatForward.from_rate(Date.from_ymd(3, Month.August, 2015), 0.03, Actual365Fixed())
    sofr = Sofr(curve if inputs["curve"] else None)
    last = today - 1 if inputs["fixings"] == "until yesterday" else today
    for days in range(last - _FIRST_FIXING + 1):
        date = _FIRST_FIXING + days
        missing = inputs["fixings"] == "one is missing" and date == _MISSING
        if sofr.fixing_calendar().is_business_day(date) and not missing:
            sofr.add_fixing(date, 0.02 + 0.0001 * days)

    def value() -> dict[str, object]:
        future = OvernightIndexFuture(sofr, _START, _END, None, RateAveraging(inputs["averaging"]))
        return {"expired": future.is_expired(), "npv": future.npv()}

    check(outcome(value), case["expected"])
