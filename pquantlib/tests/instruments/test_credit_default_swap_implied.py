"""implied_hazard_rate and conventional_spread against C++.

Probe source: migration-harness/cpp/probes/v143_inst_cdsimplied/probe.cpp
Reference:    migration-harness/references/v143/inst/cdsimplied.json
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.instruments.credit_default_swap import (
    CreditDefaultSwap,
    PricingModel,
    ProtectionSide,
)
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing import reference_reader, tolerance
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.weekends_only import WeekendsOnly
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit

_REF: dict[str, Any] = reference_reader.load("v143/inst/cdsimplied")


def _results(case: dict[str, Any]) -> dict[str, Callable[[], float]]:
    schedule = Schedule.from_rule(
        Date(case["start"]), Date.from_ymd(20, Month.June, 2031), Period(3, TimeUnit.Months),
        WeekendsOnly(), BusinessDayConvention.Following, BusinessDayConvention.Unadjusted,
        DateGeneration.CDS, False,
    )
    cds = CreditDefaultSwap.with_upfront(
        ProtectionSide(case["side"]), 10_000_000.0, case["upfront"], case["spread"], schedule,
        BusinessDayConvention.Following, Actual360(),
        protection_start=Date(case["protection_start"]),
        last_period_day_counter=Actual360(include_last_day=True),
    )
    curve = FlatForward.from_rate(Date(case["curve_date"]), 0.03, Actual365Fixed())
    dc = Actual365Fixed() if case["day_counter"] == "act365" else Actual360()
    target, recovery, accuracy = case["target"], case["recovery"], case["accuracy"]
    midpoint, isda = PricingModel.Midpoint, PricingModel.ISDA
    # Positional on purpose: the argument order is part of the C++ signature.
    return {
        "hazard_default_arguments": lambda: cds.implied_hazard_rate(target, curve, dc),
        "hazard_midpoint": lambda: cds.implied_hazard_rate(
            target, curve, dc, recovery, accuracy, midpoint
        ),
        "hazard_isda": lambda: cds.implied_hazard_rate(
            target, curve, dc, recovery, accuracy, isda
        ),
        "spread_default_model": lambda: cds.conventional_spread(recovery, curve, dc),
        "spread_midpoint": lambda: cds.conventional_spread(recovery, curve, dc, midpoint),
        "spread_isda": lambda: cds.conventional_spread(recovery, curve, dc, isda),
    }


@pytest.mark.parametrize("key", list(_REF))
def test_implied_quotes_match_cpp(key: str) -> None:
    case = _REF[key]
    ObservableSettings().evaluation_date = Date(case["eval_date"])
    for name, result in _results(case).items():
        if case[name] is None:
            with pytest.raises(LibraryException):
                result()
        else:
            tolerance.tight(result(), case[name], reason=name)
