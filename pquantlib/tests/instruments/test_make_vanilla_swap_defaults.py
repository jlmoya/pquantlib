"""What MakeVanillaSwap and VanillaSwap do without a payment convention and without a fixed rate, against C++.

C++ probe: migration-harness/cpp/probes/java/instruments/make_vanilla_swap_defaults_probe.cpp.
"""

from __future__ import annotations

from typing import Any

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.indexes.ibor.euribor import Euribor6M
from pquantlib.instruments.make_vanilla_swap import MakeVanillaSwap
from pquantlib.instruments.swap import SwapType
from pquantlib.instruments.vanilla_swap import VanillaSwap
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.termstructures.yield_.interpolated_zero_curve import InterpolatedZeroCurve
from pquantlib.testing import tolerance
from pquantlib.testing.reference_reader import load
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_REFERENCE = load("java/instruments/make/vanilla/swap/defaults")
_CASES: dict[str, dict[str, Any]] = {c["name"]: c for c in _REFERENCE["cases"]}
_UNADJUSTED = BusinessDayConvention.Unadjusted


def _payments(swap: VanillaSwap) -> str:
    """The payment convention and the date of every payment, as the probe writes them."""
    names = {
        BusinessDayConvention.ModifiedFollowing: "Modified Following",
        BusinessDayConvention.Unadjusted: "Unadjusted",
    }
    dates = [cf.date().serial_number() for leg in (swap.fixed_leg(), swap.floating_leg()) for cf in leg]
    return " ".join([names[swap.payment_convention()], *map(str, dates)])


@pytest.mark.parametrize("name", [n for n in _CASES if n.startswith("payments/")])
def test_payment_dates(name: str) -> None:
    case = _CASES[name]
    index = Euribor6M()
    rows = zip(
        case["inputs"]["evaluation_days"], case["expected"]["make"], case["expected"]["constructor"], strict=True
    )
    for day, make, constructor in rows:
        ObservableSettings().evaluation_date = Date(day)
        swap = (
            MakeVanillaSwap(Period(case["inputs"]["years"], TimeUnit.Years), index, 0.03)
            .with_fixed_leg_convention(_UNADJUSTED)
            .with_fixed_leg_termination_date_convention(_UNADJUSTED)
            .build()
        )
        assert _payments(swap) == make, day
        direct = VanillaSwap(
            SwapType.Payer,
            100.0,
            swap.fixed_schedule(),
            0.03,
            Thirty360(Convention.BondBasis),
            swap.floating_schedule(),
            index,
            0.0,
            index.day_counter(),
        )
        assert _payments(direct) == constructor, day


@pytest.mark.parametrize("name", [n for n in _CASES if n.startswith("atm/")])
def test_at_the_money_rate(name: str) -> None:
    case = _CASES[name]
    today = Date.from_ymd(24, Month.December, 2026)
    ObservableSettings().evaluation_date = today
    dates = [today, today + Period(5, TimeUnit.Years), today + Period(40, TimeUnit.Years)]
    index = Euribor6M(InterpolatedZeroCurve(dates, [0.01, 0.03, 0.05], Actual365Fixed()))
    discount = FlatForward.from_rate(today, 0.08, Actual365Fixed())
    tenor = Period(case["inputs"]["years"], TimeUnit.Years)
    single = MakeVanillaSwap(tenor, index).build()
    dual = MakeVanillaSwap(tenor, index).with_discounting_term_structure(discount).build()
    expected = case["expected"]
    tolerance.tight(single.fixed_rate(), expected["single_curve"])
    tolerance.tight(dual.fixed_rate(), expected["discount_curve"])
    tolerance.tight(dual.npv(), expected["discount_curve_npv"])


def test_the_cases_are_all_used() -> None:
    assert len(_CASES) == 5
    assert all(n.startswith(("payments/", "atm/")) for n in _CASES)
