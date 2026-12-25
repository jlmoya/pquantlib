"""The dates of a swap rate helper for every evaluation date of two years, against C++.

C++ probe: migration-harness/cpp/probes/java/termstructures/yield/swap_rate_helper_dates_probe.cpp. The probe builds a
new helper for every date; here one helper follows the evaluation date, which must come to the same.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest

from pquantlib.cashflows.ibor_coupon import IborCoupon
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.indexes.ibor.euribor import Euribor6M
from pquantlib.indexes.ibor.gbp_libor import GBPLibor
from pquantlib.indexes.ibor.usd_libor import USDLibor
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.termstructures.yield_.swap_rate_helper import SwapRateHelper
from pquantlib.testing.reference_reader import load
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.calendars.united_kingdom import UnitedKingdom
from pquantlib.time.calendars.united_states import UnitedStates
from pquantlib.time.date import Date
from pquantlib.time.frequency import Frequency
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_CASES: list[dict[str, Any]] = load("java/termstructures/yield/swap/rate/helper/dates")["cases"]
_INDEXES = {
    "Euribor6M": Euribor6M(),
    "USDLibor3M": USDLibor(Period(3, TimeUnit.Months)),
    "GBPLibor6M": GBPLibor(Period(6, TimeUnit.Months)),
}
_CALENDARS = {
    "TARGET": TARGET(),
    "USGovernmentBond": UnitedStates(UnitedStates.Market.GovernmentBond),
    "UKExchange": UnitedKingdom(UnitedKingdom.Market.Exchange),
}


@pytest.fixture(autouse=True)
def _coupon_settings() -> Iterator[None]:  # pyright: ignore[reportUnusedFunction]
    yield
    IborCoupon.Settings().create_at_par_coupons()


@pytest.mark.parametrize("case", _CASES, ids=lambda c: c["name"])
def test_dates(case: dict[str, Any]) -> None:
    inputs = case["inputs"]
    if inputs["par"]:
        IborCoupon.Settings().create_at_par_coupons()
    else:
        IborCoupon.Settings().create_indexed_coupons()
    helper: SwapRateHelper | None = None
    for row in case["expected"]["rows"]:
        today, *dates = map(int, row.split())
        ObservableSettings().evaluation_date = Date(today)
        if helper is None:
            helper = SwapRateHelper(
                0.03,
                Period(inputs["years"], TimeUnit.Years),
                _CALENDARS[inputs["calendar"]],
                Frequency.Annual,
                BusinessDayConvention.ModifiedFollowing,
                Thirty360(Convention.BondBasis),
                _INDEXES[inputs["index"]],
            )
        actual = [
            helper.earliest_date(),
            helper.maturity_date(),
            helper.latest_relevant_date(),
            helper.pillar_date(),
        ]
        assert [d.serial_number() for d in actual] == dates, today


def test_the_reference_is_complete() -> None:
    assert len(_CASES) == 12
    assert all(len(c["expected"]["rows"]) == 730 for c in _CASES)
