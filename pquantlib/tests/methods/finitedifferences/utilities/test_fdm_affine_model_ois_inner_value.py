"""FdmAffineModelSwapInnerValue on an overnight-indexed swap.

Probe source: migration-harness/cpp/probes/v143_methods_oisinnervalue/probe.cpp
Reference:    migration-harness/references/v143/methods/oisinnervalue.json
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest

from pquantlib.cashflows.rate_averaging import RateAveraging
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.indexes.ibor.sofr import Sofr
from pquantlib.instruments.overnight_indexed_swap import OvernightIndexedSwap
from pquantlib.instruments.swap import SwapType
from pquantlib.methods.finitedifferences.meshers.fdm_mesher_composite import FdmMesherComposite
from pquantlib.methods.finitedifferences.meshers.uniform_1d_mesher import Uniform1dMesher
from pquantlib.methods.finitedifferences.utilities.fdm_affine_model_swap_inner_value import (
    FdmAffineModelSwapInnerValue,
)
from pquantlib.models.shortrate.onefactor.hull_white import HullWhite
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing import reference_reader
from pquantlib.testing.tolerance import tight
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit

_REF = reference_reader.load("v143/methods/oisinnervalue")
_TODAY = Date.from_ymd(15, Month.January, 2024)
_START = Date.from_ymd(15, Month.January, 2025)
_END = Date.from_ymd(15, Month.January, 2027)

_CONVENTIONS: dict[str, dict[str, Any]] = {
    "default": {},
    "payment_lag": {"payment_lag": 2},
    "payment_calendar": {"payment_lag": 2, "payment_calendar": TARGET()},
    "averaged": {"averaging_method": RateAveraging.Simple},
    "averaged_telescopic": {"averaging_method": RateAveraging.Simple, "telescopic_value_dates": True},
    "lockout": {"lockout_days": 20},
}


@pytest.fixture(autouse=True)
def evaluation_date() -> Iterator[None]:
    ObservableSettings().evaluation_date = _TODAY
    yield
    ObservableSettings().evaluation_date = None


@pytest.mark.parametrize("key", list(_CONVENTIONS))
def test_the_swap_keeps_its_conventions(key: str) -> None:
    discount = FlatForward.from_rate(_TODAY, 0.045, Actual365Fixed())
    forward = FlatForward.from_rate(_TODAY, 0.050, Actual365Fixed())
    index = Sofr(forward)
    schedule = Schedule.from_rule(
        effective_date=_START,
        termination_date=_END,
        tenor=Period(1, TimeUnit.Years),
        calendar=index.fixing_calendar(),
        convention=BusinessDayConvention.ModifiedFollowing,
        termination_date_convention=BusinessDayConvention.ModifiedFollowing,
        rule=DateGeneration.Backward,
        end_of_month=False,
    )
    swap = OvernightIndexedSwap(
        SwapType.Payer,
        1000.0,
        schedule,
        0.0480,
        Actual365Fixed(),
        index,
        0.0010,
        payment_adjustment=BusinessDayConvention.ModifiedFollowing,
        **_CONVENTIONS[key],
    )
    t = Actual365Fixed().year_fraction(_TODAY, _START)
    tight(t, _REF["exercise_time"])
    mesher = FdmMesherComposite(Uniform1dMesher(-0.04, 0.04, 5))
    calculator = FdmAffineModelSwapInnerValue(
        HullWhite(discount, 0.05, 0.0075),
        HullWhite(forward, 0.05, 0.0075),
        swap,
        {t: _START},
        mesher,
        0,
    )
    for it, expected in zip(mesher.layout().iter(), _REF[key], strict=True):
        tight(calculator.inner_value(it, t), expected)
