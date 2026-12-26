"""AnalyticCapFloorEngine cross-validation vs C++ probe."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import pytest

from pquantlib.cashflows.cash_flow import CashFlow
from pquantlib.cashflows.coupon_pricer import BlackIborCouponPricer, set_coupon_pricer
from pquantlib.cashflows.ibor_leg import ibor_leg
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.indexes.ibor.euribor import Euribor
from pquantlib.instruments.cap_floor import Cap
from pquantlib.models.shortrate.onefactor.hull_white import HullWhite
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.capfloor.analytic_capfloor_engine import (
    AnalyticCapFloorEngine,
)
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.termstructures.yield_term_structure import YieldTermStructure
from pquantlib.testing import tolerance
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.compounding import Compounding
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit

_REF_PATH = (
    Path(__file__).resolve().parents[4] / "migration-harness/references/cluster/l4e.json"
)

_QL_EPSILON = 1.0e-12


@pytest.fixture(autouse=True)
def _eval_date() -> Iterator[None]:  # pyright: ignore[reportUnusedFunction]
    """The probe's evaluation date (cluster_l4e/probe.cpp:71): it decides which coupons are paid."""
    ObservableSettings().evaluation_date = Date.from_ymd(17, Month.January, 2024)
    yield
    ObservableSettings().evaluation_date = None


@pytest.fixture(scope="module")
def cluster_refs() -> dict[str, dict[str, float]]:
    return json.loads(_REF_PATH.read_text())


def _five_year_cap_setup() -> tuple[list[CashFlow], YieldTermStructure]:
    eval_date = Date.from_ymd(17, Month.January, 2024)
    curve = FlatForward.from_rate(eval_date, 0.05, Actual360(), Compounding.Continuous, Frequency.Annual)
    cal = TARGET()
    start = cal.advance(eval_date, 2, TimeUnit.Days)
    end = cal.advance(start, 5, TimeUnit.Years)
    idx = Euribor(Period(3, TimeUnit.Months), curve)
    schedule = Schedule.from_rule(
        start, end, Period(3, TimeUnit.Months), cal,
        BusinessDayConvention.ModifiedFollowing,
        BusinessDayConvention.ModifiedFollowing,
        DateGeneration.Backward, False,
    )
    leg = ibor_leg(
        schedule, idx, [1_000_000.0],
        payment_adjustment=BusinessDayConvention.ModifiedFollowing,
        fixing_days=2,
    )
    set_coupon_pricer(leg, BlackIborCouponPricer())
    return leg, curve


def test_analytic_cap_engine_under_hw_matches_probe(
    cluster_refs: dict[str, dict[str, float]],
) -> None:
    expected = cluster_refs["analytic_cap_5y_4pct_hw"]
    leg, curve = _five_year_cap_setup()
    cap = Cap(leg, [0.04])
    hw = HullWhite(curve, expected["hw_a"], expected["hw_sigma"])
    cap.set_pricing_engine(AnalyticCapFloorEngine(hw))
    tolerance.loose(cap.npv(), expected["npv"])
